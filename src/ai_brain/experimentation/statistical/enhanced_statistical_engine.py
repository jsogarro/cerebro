"""Multi-armed bandit primitives for adaptive allocation."""

from dataclasses import dataclass
from enum import Enum
from typing import Any

import numpy as np


class BanditAlgorithm(Enum):
    """Multi-armed bandit algorithms."""

    EPSILON_GREEDY = "epsilon_greedy"
    THOMPSON_SAMPLING = "thompson_sampling"
    UPPER_CONFIDENCE_BOUND = "ucb"
    CONTEXTUAL_BANDIT = "contextual_bandit"


@dataclass
class BanditResult:
    """Results from multi-armed bandit algorithm."""

    algorithm: BanditAlgorithm
    selected_arm: int
    expected_reward: float
    confidence: float

    # Reward estimates are scores, not traffic propensities. One-draw Thompson
    # sampling does not expose an exact selection probability without a separate
    # estimation pass, so propensity is explicitly optional.
    arm_reward_estimates: list[float]
    selection_probability: float | None
    arm_rewards: list[float]
    arm_counts: list[int]

    regret: float
    cumulative_reward: float
    exploration_rate: float

    context_features: dict[str, Any] | None = None


class MultiBanditOptimizer:
    """Multi-armed bandit optimization for adaptive allocation."""

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        """Initialize bandit optimizer."""
        self.config = config or {}
        self.epsilon = self.config.get("epsilon", 0.1)
        self.exploration_rate = self.config.get("exploration_rate", 0.2)

        # Exploration decay (convergence lever)
        self.posterior_temp_enabled = self.config.get("posterior_temp_enabled", False)
        self.posterior_temp_threshold = self.config.get("posterior_temp_threshold", 150)
        self.posterior_temp_factor = self.config.get("posterior_temp_factor", 3.0)
        self.rng = self.config.get("rng", np.random)

        self.arm_counts: list[int] = []
        self.arm_rewards: list[list[float]] = []
        self.arm_reward_sums: list[float] = []
        self.arm_values: list[float] = []

    async def initialize_bandit(
        self,
        num_arms: int,
        algorithm: BanditAlgorithm,
        context_features: list[str] | None = None,
    ) -> None:
        """Initialize bandit algorithm with specified number of arms."""
        self.num_arms = num_arms
        self.algorithm = algorithm
        self.context_features = context_features or []

        self.arm_counts = [0] * num_arms
        self.arm_rewards = [[] for _ in range(num_arms)]
        self.arm_reward_sums = [0.0] * num_arms
        self.arm_values = [0.0] * num_arms

        if algorithm == BanditAlgorithm.THOMPSON_SAMPLING:
            self.alpha_params = [1.0] * num_arms
            self.beta_params = [1.0] * num_arms

    async def select_arm(self, context: dict[str, Any] | None = None) -> BanditResult:
        """Select arm using the configured bandit algorithm."""
        if self.algorithm == BanditAlgorithm.EPSILON_GREEDY:
            return await self._epsilon_greedy_selection()
        if self.algorithm == BanditAlgorithm.THOMPSON_SAMPLING:
            return await self._thompson_sampling_selection()
        if self.algorithm == BanditAlgorithm.UPPER_CONFIDENCE_BOUND:
            return await self._ucb_selection()
        if self.algorithm == BanditAlgorithm.CONTEXTUAL_BANDIT:
            return await self._epsilon_greedy_selection()
        return await self._epsilon_greedy_selection()

    async def _epsilon_greedy_selection(self) -> BanditResult:
        """Epsilon-greedy arm selection."""
        if self.rng.random() < self.epsilon or sum(self.arm_counts) == 0:
            if hasattr(self.rng, "integers"):
                selected_arm = int(self.rng.integers(0, self.num_arms))
            else:
                selected_arm = int(self.rng.randint(0, self.num_arms))
            confidence = 0.5
        else:
            selected_arm = int(np.argmax(self.arm_values))
            confidence = 0.8

        expected_reward = (
            self.arm_values[selected_arm] if self.arm_values[selected_arm] > 0 else 0.5
        )

        return BanditResult(
            algorithm=self.algorithm,
            selected_arm=selected_arm,
            expected_reward=expected_reward,
            confidence=confidence,
            arm_reward_estimates=self.arm_values.copy(),
            selection_probability=None,
            arm_rewards=self.arm_values.copy(),
            arm_counts=self.arm_counts.copy(),
            regret=self._calculate_regret(),
            cumulative_reward=sum(self.arm_reward_sums),
            exploration_rate=self.epsilon,
        )

    async def _thompson_sampling_selection(self) -> BanditResult:
        """Thompson sampling arm selection."""
        total_samples = sum(self.arm_counts)
        use_temp = (
            self.posterior_temp_enabled
            and total_samples >= self.posterior_temp_threshold
        )

        arm_samples = []
        for i in range(self.num_arms):
            alpha, beta = self.alpha_params[i], self.beta_params[i]

            # Exploration decay concentrates the Beta posterior around its mean
            # once enough samples accumulate.
            if use_temp:
                alpha = alpha * self.posterior_temp_factor
                beta = beta * self.posterior_temp_factor

            sample = self.rng.beta(alpha, beta)
            arm_samples.append(sample)

        selected_arm = int(np.argmax(arm_samples))
        expected_reward = arm_samples[selected_arm]

        alpha, beta = self.alpha_params[selected_arm], self.beta_params[selected_arm]
        variance = (alpha * beta) / ((alpha + beta) ** 2 * (alpha + beta + 1))
        confidence = max(0.1, 1.0 - variance)

        return BanditResult(
            algorithm=self.algorithm,
            selected_arm=selected_arm,
            expected_reward=expected_reward,
            confidence=confidence,
            arm_reward_estimates=[
                a / (a + b)
                for a, b in zip(self.alpha_params, self.beta_params, strict=True)
            ],
            selection_probability=None,
            arm_rewards=self.arm_values.copy(),
            arm_counts=self.arm_counts.copy(),
            regret=self._calculate_regret(),
            cumulative_reward=sum(self.arm_reward_sums),
            exploration_rate=1.0 / max(1, sum(self.arm_counts)),
        )

    async def _ucb_selection(self) -> BanditResult:
        """Upper Confidence Bound arm selection."""
        total_counts = sum(self.arm_counts)
        ucb_values = []

        for i in range(self.num_arms):
            if self.arm_counts[i] == 0:
                ucb_values.append(float("inf"))
            else:
                mean_reward = self.arm_values[i]
                confidence_bound = np.sqrt(
                    2 * np.log(total_counts) / self.arm_counts[i]
                )
                ucb_values.append(mean_reward + confidence_bound)

        selected_arm = int(np.argmax(ucb_values))
        expected_reward = (
            self.arm_values[selected_arm] if self.arm_counts[selected_arm] > 0 else 0.5
        )
        confidence = min(
            0.95, self.arm_counts[selected_arm] / max(100, sum(self.arm_counts))
        )

        return BanditResult(
            algorithm=self.algorithm,
            selected_arm=selected_arm,
            expected_reward=expected_reward,
            confidence=confidence,
            arm_reward_estimates=self.arm_values.copy(),
            selection_probability=None,
            arm_rewards=self.arm_values.copy(),
            arm_counts=self.arm_counts.copy(),
            regret=self._calculate_regret(),
            cumulative_reward=sum(self.arm_reward_sums),
            exploration_rate=np.sqrt(np.log(total_counts) / max(1, total_counts)),
        )

    async def update_bandit(self, arm: int, reward: float) -> None:
        """Update bandit with observed reward."""
        self.arm_counts[arm] += 1
        self.arm_reward_sums[arm] += reward
        self.arm_values[arm] = self.arm_reward_sums[arm] / self.arm_counts[arm]

        if self.algorithm == BanditAlgorithm.THOMPSON_SAMPLING:
            # Continuous Beta update avoids threshold collapse when rewards cluster
            # in a narrow high band (e.g. [0.6, 0.9]).
            self.alpha_params[arm] += reward
            self.beta_params[arm] += 1.0 - reward

    def _calculate_arm_probabilities(self) -> list[float]:
        """Calculate current arm selection probabilities."""
        if sum(self.arm_counts) == 0:
            return [1.0 / self.num_arms] * self.num_arms

        exp_values = np.exp(np.array(self.arm_values))
        return list(exp_values / np.sum(exp_values))

    def _calculate_regret(self) -> float:
        """Calculate cumulative regret."""
        if not self.arm_values or max(self.arm_values) == 0:
            return 0.0

        best_arm_value = max(self.arm_values)
        total_regret = 0.0
        for count, reward_sum in zip(
            self.arm_counts, self.arm_reward_sums, strict=True
        ):
            total_regret += best_arm_value * count - reward_sum

        return total_regret


__all__ = [
    "BanditAlgorithm",
    "BanditResult",
    "MultiBanditOptimizer",
]
