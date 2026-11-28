"""Statistics Tool for MCP.

Provides descriptive statistics, hypothesis testing, multi-pair correlation with
Holm-Bonferroni multiple-testing correction and confidence intervals, and plots.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any, Final

import numpy as np
import plotly.graph_objects as go
from scipy import stats
from structlog import get_logger

logger = get_logger()

MIN_CORRELATION_N: Final[int] = 10
CORRELATION_DISCLAIMER: Final[str] = "association, not causation"
SUPPORTED_CORRELATION_METHODS: Final[frozenset[str]] = frozenset(
    {"spearman", "pearson"}
)


def holm_bonferroni_adjust(p_values: Sequence[float]) -> list[float]:
    """Step-down Holm-Bonferroni adjustment preserving original pair order."""
    m = len(p_values)
    if m == 0:
        return []
    order = sorted(range(m), key=lambda idx: p_values[idx])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, idx in enumerate(order):
        candidate = min(1.0, (m - rank) * p_values[idx])
        running_max = max(running_max, candidate)
        adjusted[idx] = running_max
    return adjusted


def correlation_confidence_interval(
    r: float,
    n: int,
    *,
    method: str,
    confidence_level: float = 0.95,
) -> tuple[float, float, str]:
    """Compute a two-sided confidence interval on a correlation coefficient.

    Pearson uses exact Fisher z-transformation (SE = 1 / sqrt(n - 3)).
    Spearman uses Bonett-Wright (2000) Fisher-z SE = sqrt((1 + r^2 / 2) / (n - 3)).
    """
    if not 0.0 < confidence_level < 1.0:
        raise ValueError("confidence_level must lie strictly between 0 and 1")
    ci_method = "fisher_z_bonett_wright" if method == "spearman" else "fisher_z"
    if abs(r) >= 1.0 - 1e-15:
        clamped = float(max(-1.0, min(1.0, r)))
        return clamped, clamped, ci_method
    if n <= 3:
        return -1.0, 1.0, ci_method
    z = math.atanh(r)
    z_crit = float(stats.norm.ppf(1.0 - (1.0 - confidence_level) / 2.0))
    variance_factor = 1.0 + (r**2) / 2.0 if method == "spearman" else 1.0
    se = math.sqrt(variance_factor / (n - 3))
    low = max(-1.0, math.tanh(z - z_crit * se))
    high = min(1.0, math.tanh(z + z_crit * se))
    return low, high, ci_method


def _interpret_correlation(r: float, method: str) -> str:
    abs_r = abs(r)
    if abs_r >= 0.9:
        strength = "Very strong"
    elif abs_r >= 0.7:
        strength = "Strong"
    elif abs_r >= 0.5:
        strength = "Moderate"
    elif abs_r >= 0.3:
        strength = "Weak"
    else:
        strength = "Very weak"
    direction = "positive" if r >= 0 else "negative"
    label = "Spearman" if method == "spearman" else "Pearson"
    return f"{strength} {direction} {label} correlation ({CORRELATION_DISCLAIMER})"


def format_correlation_narrative(analysis: Mapping[str, Any]) -> str:
    """Render a concise narrative summary carrying r, CI, Holm p, and disclaimer."""
    pairs = analysis.get("pairs") or []
    if not pairs:
        return f"No correlation pairs computed ({CORRELATION_DISCLAIMER})."
    method = str(analysis.get("method", "spearman"))
    method_label = "Spearman" if method == "spearman" else "Pearson"
    ci_pct = round(float(analysis.get("confidence_level", 0.95)) * 100)
    lines = [
        f"{method_label} correlation across {len(pairs)} pair(s) with "
        f"Holm-Bonferroni correction (alpha={analysis.get('alpha', 0.05)}). "
        f"Note: {CORRELATION_DISCLAIMER}."
    ]
    for pair in pairs:
        sig = "significant" if pair["significant"] else "not significant"
        lines.append(
            f"- {pair['x_column']} vs {pair['y_column']} (n={pair['n']}): "
            f"r={pair['r']:.4f}, {ci_pct}% CI [{pair['ci_low']:.4f}, {pair['ci_high']:.4f}], "
            f"p={pair['p_value']:.4g}, Holm-adjusted p={pair['p_adjusted']:.4g} ({sig}); "
            f"{CORRELATION_DISCLAIMER}."
        )
    return "\n".join(lines)


def _aligned_finite_pair(
    xs: Sequence[float | int | None],
    ys: Sequence[float | int | None],
    *,
    x_name: str,
    y_name: str,
) -> tuple[np.ndarray, np.ndarray, int]:
    if len(xs) != len(ys):
        raise ValueError(f"Series {x_name!r} and {y_name!r} must have equal length")
    clean_x: list[float] = []
    clean_y: list[float] = []
    excluded = 0
    for vx, vy in zip(xs, ys, strict=True):
        if vx is None or vy is None:
            excluded += 1
            continue
        if isinstance(vx, bool) or isinstance(vy, bool):
            raise ValueError("Correlation series values must be numeric, not bool")
        fx, fy = float(vx), float(vy)
        if not (math.isfinite(fx) and math.isfinite(fy)):
            excluded += 1
            continue
        clean_x.append(fx)
        clean_y.append(fy)
    return np.array(clean_x, dtype=float), np.array(clean_y, dtype=float), excluded


def _compute_single_pair(
    arr_x: np.ndarray,
    arr_y: np.ndarray,
    *,
    method: str,
    confidence_level: float,
) -> tuple[float, float, float, float, str]:
    if np.ptp(arr_x) == 0.0 or np.ptp(arr_y) == 0.0:
        raise ValueError("Cannot compute correlation for a constant series")
    if method == "spearman":
        res = stats.spearmanr(arr_x, arr_y)
        r_val, p_val = float(res.statistic), float(res.pvalue)
    else:
        res = stats.pearsonr(arr_x, arr_y)
        r_val, p_val = float(res.statistic), float(res.pvalue)
    if not (math.isfinite(r_val) and math.isfinite(p_val)):
        raise ValueError("Correlation produced a non-finite statistic")
    ci_low, ci_high, ci_method = correlation_confidence_interval(
        r_val, len(arr_x), method=method, confidence_level=confidence_level
    )
    return r_val, p_val, ci_low, ci_high, ci_method


def compute_pairwise_correlations(
    series: Mapping[str, Sequence[float | int | None]],
    *,
    method: str = "spearman",
    alpha: float = 0.05,
    confidence_level: float = 0.95,
    min_n: int = MIN_CORRELATION_N,
) -> dict[str, Any]:
    """Compute pairwise correlations with CI and Holm-Bonferroni adjustment."""
    if method not in SUPPORTED_CORRELATION_METHODS:
        raise ValueError(
            f"Unsupported correlation method {method!r}; use 'spearman' or 'pearson'"
        )
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must lie strictly between 0 and 1")
    if not 0.0 < confidence_level < 1.0:
        raise ValueError("confidence_level must lie strictly between 0 and 1")
    if min_n < MIN_CORRELATION_N:
        raise ValueError(f"min_n must be at least {MIN_CORRELATION_N}")

    names = list(series.keys())
    if len(names) < 2:
        raise ValueError("At least two numeric series are required for correlation")

    raw_pairs: list[dict[str, Any]] = []
    raw_p_values: list[float] = []
    for idx_a in range(len(names)):
        for idx_b in range(idx_a + 1, len(names)):
            x_name, y_name = names[idx_a], names[idx_b]
            arr_x, arr_y, excluded = _aligned_finite_pair(
                series[x_name], series[y_name], x_name=x_name, y_name=y_name
            )
            n = len(arr_x)
            if n < min_n:
                raise ValueError(
                    f"Pair ({x_name!r}, {y_name!r}) has {n} paired observations; "
                    f"correlation requires at least {min_n}"
                )
            r_val, p_val, ci_low, ci_high, ci_method = _compute_single_pair(
                arr_x, arr_y, method=method, confidence_level=confidence_level
            )
            raw_p_values.append(p_val)
            raw_pairs.append(
                {
                    "x_column": x_name,
                    "y_column": y_name,
                    "n": n,
                    "excluded_pairs": excluded,
                    "method": method,
                    "r": r_val,
                    "p_value": p_val,
                    "ci_low": ci_low,
                    "ci_high": ci_high,
                    "confidence_level": confidence_level,
                    "ci_method": ci_method,
                    "alpha": alpha,
                    "disclaimer": CORRELATION_DISCLAIMER,
                    "interpretation": _interpret_correlation(r_val, method),
                }
            )

    adjusted_p = holm_bonferroni_adjust(raw_p_values)
    for pair, p_adj in zip(raw_pairs, adjusted_p, strict=True):
        pair["p_adjusted"] = p_adj
        pair["significant"] = bool(p_adj < alpha)

    result: dict[str, Any] = {
        "success": True,
        "method": method,
        "correction": "holm_bonferroni",
        "alpha": alpha,
        "confidence_level": confidence_level,
        "min_n": min_n,
        "pair_count": len(raw_pairs),
        "pairs": raw_pairs,
        "disclaimer": CORRELATION_DISCLAIMER,
    }
    if len(raw_pairs) == 1:
        only = raw_pairs[0]
        arr_x, arr_y, _ = _aligned_finite_pair(
            series[names[0]], series[names[1]], x_name=names[0], y_name=names[1]
        )
        pearson_res = stats.pearsonr(arr_x, arr_y)
        spearman_res = stats.spearmanr(arr_x, arr_y)
        result.update(
            {
                "correlation": only["r"],
                "r": only["r"],
                "p_value": only["p_value"],
                "p_adjusted": only["p_adjusted"],
                "ci_low": only["ci_low"],
                "ci_high": only["ci_high"],
                "ci_method": only["ci_method"],
                "n": only["n"],
                "significant": only["significant"],
                "pearson_r": float(pearson_res.statistic),
                "pearson_p": float(pearson_res.pvalue),
                "spearman_r": float(spearman_res.statistic),
                "spearman_p": float(spearman_res.pvalue),
                "interpretation": only["interpretation"],
            }
        )
    result["narrative"] = format_correlation_narrative(result)
    return result


class StatisticsTool:
    """Descriptive statistics, hypothesis testing, correlation, and plotting."""

    def __init__(self, config: dict[str, Any] | None = None):
        self.config = config or {}

    async def execute(self, **kwargs: Any) -> dict[str, Any]:
        operation = kwargs.get("operation", "")

        if operation == "descriptive":
            return self._descriptive_statistics(kwargs.get("data", []))
        if operation == "t_test":
            return self._t_test(kwargs.get("group1", []), kwargs.get("group2", []))
        if operation == "correlation":
            return self._correlation_analysis(
                kwargs.get("x", []),
                kwargs.get("y", []),
                series=kwargs.get("series"),
                method=kwargs.get("method", "spearman"),
                alpha=kwargs.get("alpha", 0.05),
                confidence_level=kwargs.get("confidence_level", 0.95),
                min_n=kwargs.get("min_n"),
            )
        if operation == "plot":
            return self._generate_plot(
                kwargs.get("data", []), kwargs.get("plot_type", "histogram")
            )
        return {"success": False, "error": f"Unknown operation: {operation}"}

    def _descriptive_statistics(self, data: list[float]) -> dict[str, Any]:
        """Calculate descriptive statistics."""
        if not data:
            return {"success": False, "error": "No data provided"}

        arr = np.array(data)

        return {
            "success": True,
            "mean": float(np.mean(arr)),
            "median": float(np.median(arr)),
            "std": float(np.std(arr)),
            "variance": float(np.var(arr)),
            "min": float(np.min(arr)),
            "max": float(np.max(arr)),
            "q1": float(np.percentile(arr, 25)),
            "q3": float(np.percentile(arr, 75)),
            "iqr": float(np.percentile(arr, 75) - np.percentile(arr, 25)),
            "count": len(data),
        }

    def _t_test(self, group1: list[float], group2: list[float]) -> dict[str, Any]:
        """Perform independent t-test."""
        if not group1 or not group2:
            return {"success": False, "error": "Both groups required for t-test"}

        arr1 = np.array(group1)
        arr2 = np.array(group2)

        t_stat, p_value = stats.ttest_ind(arr1, arr2)

        pooled_std = np.sqrt((np.var(arr1) + np.var(arr2)) / 2)
        cohens_d = (np.mean(arr1) - np.mean(arr2)) / pooled_std if pooled_std > 0 else 0

        return {
            "success": True,
            "t_statistic": float(t_stat),
            "p_value": float(p_value),
            "cohens_d": float(cohens_d),
            "group1_mean": float(np.mean(arr1)),
            "group2_mean": float(np.mean(arr2)),
            "significant": bool(p_value < 0.05),
            "interpretation": (
                "Significant difference"
                if p_value < 0.05
                else "No significant difference"
            ),
        }

    def _correlation_analysis(
        self,
        x: list[float],
        y: list[float],
        *,
        series: Mapping[str, Sequence[float | int | None]] | None = None,
        method: str = "spearman",
        alpha: float = 0.05,
        confidence_level: float = 0.95,
        min_n: int | None = None,
    ) -> dict[str, Any]:
        """Perform Spearman (default) or Pearson correlation with CI and Holm correction."""
        if series is not None:
            effective_min_n = MIN_CORRELATION_N if min_n is None else min_n
            try:
                return compute_pairwise_correlations(
                    series,
                    method=method,
                    alpha=alpha,
                    confidence_level=confidence_level,
                    min_n=effective_min_n,
                )
            except ValueError as error:
                return {"success": False, "error": str(error)}

        if not x or not y:
            return {
                "success": False,
                "error": "Both x and y data required for correlation",
            }
        if len(x) != len(y):
            return {"success": False, "error": "x and y must have same length"}
        if method not in SUPPORTED_CORRELATION_METHODS:
            return {
                "success": False,
                "error": f"Unsupported correlation method {method!r}",
            }
        if min_n is not None and len(x) < min_n:
            return {
                "success": False,
                "error": f"Correlation requires at least {min_n} paired observations, got {len(x)}",
            }

        try:
            arr_x, arr_y, excluded = _aligned_finite_pair(x, y, x_name="x", y_name="y")
            if min_n is not None and len(arr_x) < min_n:
                return {
                    "success": False,
                    "error": (
                        f"Correlation requires at least {min_n} finite paired "
                        f"observations, got {len(arr_x)}"
                    ),
                }
            r_val, p_val, ci_low, ci_high, ci_method = _compute_single_pair(
                arr_x, arr_y, method=method, confidence_level=confidence_level
            )
            pearson_res = stats.pearsonr(arr_x, arr_y)
            spearman_res = stats.spearmanr(arr_x, arr_y)
            slope, intercept, r_value, reg_p, std_err = stats.linregress(arr_x, arr_y)
        except ValueError as error:
            return {"success": False, "error": str(error)}

        p_adjusted = holm_bonferroni_adjust([p_val])[0]
        interpretation = _interpret_correlation(r_val, method)
        pair = {
            "x_column": "x",
            "y_column": "y",
            "n": len(arr_x),
            "excluded_pairs": excluded,
            "method": method,
            "r": r_val,
            "p_value": p_val,
            "p_adjusted": p_adjusted,
            "ci_low": ci_low,
            "ci_high": ci_high,
            "confidence_level": confidence_level,
            "ci_method": ci_method,
            "alpha": alpha,
            "significant": bool(p_adjusted < alpha),
            "disclaimer": CORRELATION_DISCLAIMER,
            "interpretation": interpretation,
        }
        payload: dict[str, Any] = {
            "success": True,
            "method": method,
            "correction": "holm_bonferroni",
            "alpha": alpha,
            "confidence_level": confidence_level,
            "correlation": r_val,
            "r": r_val,
            "p_value": p_val,
            "p_adjusted": p_adjusted,
            "ci_low": ci_low,
            "ci_high": ci_high,
            "ci_method": ci_method,
            "n": len(arr_x),
            "significant": bool(p_adjusted < alpha),
            "pearson_r": float(pearson_res.statistic),
            "pearson_p": float(pearson_res.pvalue),
            "spearman_r": float(spearman_res.statistic),
            "spearman_p": float(spearman_res.pvalue),
            "regression": {
                "slope": float(slope),
                "intercept": float(intercept),
                "r_squared": float(r_value**2),
                "p_value": float(reg_p),
                "std_error": float(std_err),
            },
            "pair_count": 1,
            "pairs": [pair],
            "disclaimer": CORRELATION_DISCLAIMER,
            "interpretation": interpretation,
        }
        payload["narrative"] = format_correlation_narrative(payload)
        return payload

    def _generate_plot(self, data: list[float], plot_type: str) -> dict[str, Any]:
        """Generate statistical plot."""
        if not data:
            return {"success": False, "error": "No data provided for plotting"}

        try:
            if plot_type == "histogram":
                fig = go.Figure(data=[go.Histogram(x=data)])
                fig.update_layout(
                    title="Histogram", xaxis_title="Value", yaxis_title="Frequency"
                )
            elif plot_type == "box":
                fig = go.Figure(data=[go.Box(y=data)])
                fig.update_layout(title="Box Plot", yaxis_title="Value")
            elif plot_type == "scatter":
                fig = go.Figure(
                    data=[go.Scatter(x=list(range(len(data))), y=data, mode="markers")]
                )
                fig.update_layout(
                    title="Scatter Plot", xaxis_title="Index", yaxis_title="Value"
                )
            else:
                fig = go.Figure(data=[go.Histogram(x=data)])

            plot_html = fig.to_html(include_plotlyjs="cdn")

            return {
                "success": True,
                "plot_html": plot_html,
                "plot_type": plot_type,
                "data_points": len(data),
            }

        except Exception as e:
            logger.error(f"Plot generation failed: {e!s}")
            return {"success": False, "error": str(e)}
