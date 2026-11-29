"""
Configuration settings for Cerebro AI Brain Platform.

This configuration supports both the legacy Research Platform functionality
and the new AI Brain capabilities including MASR routing, multi-tier memory,
foundation model providers, and hierarchical agent management.
"""

from ipaddress import ip_network
from pathlib import Path
from typing import Any

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from src.core.environment import load_environment

load_environment()


class Settings(BaseSettings):
    """Application settings."""

    model_config = SettingsConfigDict(
        case_sensitive=True,
        extra="ignore",  # Ignore extra environment variables
    )

    # Environment
    ENVIRONMENT: str = "development"
    DEBUG: bool = False

    # API Configuration
    API_HOST: str = "0.0.0.0"
    API_PORT: int = 8000
    API_WORKERS: int = 4
    SECRET_KEY: str = "MUST_SET_IN_ENV"  # Must be set via environment variable

    # CORS
    CORS_ORIGINS: list[str] = ["http://localhost:3000", "http://localhost:8000"]

    # Peers whose X-Forwarded-For header is believed (IPs or CIDRs). Empty means
    # the socket peer is always the client address.
    TRUSTED_PROXIES: list[str] = []

    # Per-account failed-login lockout: after this many failures the account
    # identifier is locked until the window (from the first failure) elapses.
    LOGIN_MAX_FAILED_ATTEMPTS: int = 5
    LOGIN_LOCKOUT_SECONDS: int = 900

    # Database
    DATABASE_URL: str = (
        "postgresql+asyncpg://research:research123@localhost:5432/research_db"
    )

    # Redis
    REDIS_URL: str = "redis://localhost:6379/0"

    # Temporal
    TEMPORAL_HOST: str = "localhost:7233"
    TEMPORAL_NAMESPACE: str = "default"

    # Gemini API
    GEMINI_API_KEY: str | None = None

    # Worker Configuration
    WORKER_CONCURRENCY: int = 10
    TASK_TIMEOUT_SECONDS: int = 300
    MAX_PARALLEL_WORKERS: int = 5

    # Per-organization run admission caps
    RUN_MAX_CONCURRENT_PER_ORG: int = Field(default=5, ge=1)
    RUN_MAX_DAILY_PER_ORG: int = Field(default=100, ge=1)

    # MCP Configuration
    MCP_SERVER_ENABLED: bool = False
    MCP_TOOL_PATH_ENABLED: bool = True
    # Evaluation runs write only here, never to DATABASE_URL.
    EVAL_RUN_DATABASE_URL: str | None = None
    # Role for the cross-tenant maintenance jobs (outbox relay, authority
    # warm-up, upload purge). Required in production; there is no fallback to
    # the application role because it sees no rows without a tenant context.
    MAINTENANCE_DATABASE_URL: str | None = None
    # Verbatim source snapshots; must be a persistent volume in deployment,
    # since evidence rows cite files here by digest.
    SOURCE_SNAPSHOT_DIR: str = "data/source_snapshots"

    # Monitoring
    ENABLE_METRICS: bool = True

    # Feature Flags
    ENABLE_CACHE: bool = True
    ENABLE_RATE_LIMITING: bool = True

    # Uploaded documents. The key has no default: a feature flag with a blank
    # key refuses to start, whatever ENVIRONMENT says. A comma-separated list
    # rotates keys (first encrypts, all decrypt).
    DOCUMENT_UPLOADS_ENABLED: bool = False
    DOCUMENT_ENCRYPTION_KEY: str = ""
    DOCUMENT_MAX_BYTES: int = 20 * 1024 * 1024
    DOCUMENT_MAX_PAGES: int = 300
    DOCUMENT_MAX_CHARS: int = 2_000_000
    DOCUMENT_EXTRACT_TIMEOUT_S: int = 60
    OPENALEX_API_KEY: str | None = None
    SIMILARITY_CHECKS_ENABLED: bool = False
    SIMILARITY_OPEN_SOURCES_ENABLED: bool = False
    # A search costs $0.001 and a free OpenAlex key gets $1/day (UTC reset), so
    # at most 20 searches per check allows 50 checks/day.
    SIMILARITY_OPEN_SOURCE_GLOBAL_DAILY: int = 50
    DOCUMENT_RETENTION_DAYS: int = 30
    DOCUMENT_UPLOADS_PER_DAY: int = 20
    DOCUMENT_PURGE_INTERVAL_S: int = 3600

    # Critique of an uploaded document. It sends the text to a third-party model, so
    # it stays dark until the owner records the date the provider's terms were checked.
    DOCUMENT_CRITIQUE_ENABLED: bool = False
    # Proposed revisions of a finished critique send windows of the text to the same provider.
    DOCUMENT_REVISION_ENABLED: bool = False
    PROVIDER_TERMS_VERIFIED_ON: str = ""
    # Self-hosted LanguageTool HTTP endpoint (empty string keeps grammar routes dark).
    GRAMMAR_CHECK_URL: str = ""
    GRAMMAR_MAX_CHARS: int = 400_000
    MAX_REQUESTS_PER_MINUTE: int = 100
    ENABLE_CONTEXT_COMPACTION_TELEMETRY: bool = False

    # Runs the registered evaluators over each succeeded run, off the outbox.
    EVALUATION_DISPATCH_ENABLED: bool = True
    # Per-call bound on outbox handlers; keep it well under the 60 s claim lease.
    OUTBOX_HANDLER_TIMEOUT_SECONDS: float = 20.0
    # A fixture deployment's expert-labelled claim-support manifest and its
    # SHA-256. Unset, no claim-support pass runs; a mismatched hash refuses to start.
    CLAIM_SUPPORT_FIXTURE_MANIFEST: str | None = None
    CLAIM_SUPPORT_FIXTURE_MANIFEST_SHA256: str | None = None
    # A pinned registry corpus for the citation checks, with its SHA-256.
    # Unset, the citation checks are not registered.
    CITATION_CORPUS: str | None = None
    CITATION_CORPUS_SHA256: str | None = None

    # Context Compaction Settings (Dark Launch)
    ENABLE_CONSTRAINT_PINNING: bool = (
        False  # Dark launch: extraction-only, no compaction
    )
    # Accepted env formats: JSON array (["routing","qa"]) or comma-separated (routing,qa).
    # The field_validator below normalises both forms and validates element values.
    # Note: an empty value (CONSTRAINT_TYPES="") is not permitted by the validator;
    # if ConstraintRegistry receives an empty list it falls back to all types and
    # emits a "constraint_registry_empty_types_fallback" structured warning log.
    CONSTRAINT_TYPES: str | list[str] = ["routing", "qa", "format", "security"]

    # Logging
    LOG_LEVEL: str = "INFO"

    # JWT Authentication
    JWT_ALGORITHM: str = "RS256"
    JWT_ACCESS_TOKEN_EXPIRE_MINUTES: int = 15
    # Scraper credential lifetime; rotate it before this elapses.
    METRICS_TOKEN_EXPIRE_DAYS: int = 90
    JWT_REFRESH_TOKEN_EXPIRE_DAYS: int = 7
    JWT_PRIVATE_KEY_PATH: str | None = "/secrets/jwt_private.pem"
    JWT_PUBLIC_KEY_PATH: str | None = "/secrets/jwt_public.pem"

    # Password Security
    BCRYPT_ROUNDS: int = 12
    PASSWORD_MIN_LENGTH: int = 12
    PASSWORD_HISTORY_LIMIT: int = 5
    CHECK_PASSWORD_BREACHES: bool = True

    # Session Configuration
    SESSION_SECRET_KEY: str | None = None
    SESSION_EXPIRE_HOURS: int = 24

    # Security Settings
    RATE_LIMIT_REQUESTS: int = 100
    RATE_LIMIT_PERIOD: int = 60
    ENABLE_MFA: bool = False
    MFA_ISSUER: str = "ResearchPlatform"

    # =====================================
    # AI BRAIN PLATFORM CONFIGURATION
    # =====================================

    # AI Brain General Settings
    AI_BRAIN_ENABLED: bool = True
    AI_BRAIN_MODE: str = "hybrid"  # hybrid, research_only, brain_only

    # MASR (Multi-Agent System Router) Configuration
    MASR_DEFAULT_STRATEGY: str = (
        "balanced"  # cost_efficient, quality_focused, speed_first, balanced, adaptive
    )
    MASR_ENABLE_CACHING: bool = True
    MASR_CACHE_MAX_SIZE: int = 1000
    MASR_CACHE_EVICTION_BATCH_SIZE: int = 100
    # Deprecated compatibility alias for the older history-based heuristic.
    # This flag never enables the Thompson-sampling bandit.
    MASR_ENABLE_ADAPTIVE: bool = True
    MASR_FAST_PATH_ENABLED: bool = True  # Bypass orchestration for trivial queries
    MASR_COMPLEXITY_WEIGHTS: dict[str, float] = {
        "linguistic": 0.15,
        "reasoning": 0.25,
        "domain": 0.20,
        "data": 0.15,
        "output": 0.15,
        "time": 0.05,
        "quality": 0.05,
    }
    MASR_COMPLEXITY_THRESHOLDS: dict[str, float] = {
        "simple": 0.12,
        "moderate": 0.22,
        "complex": 1.0,
    }

    # Langfuse Observability (opt-in distributed tracing for MASR routing +
    # provider calls). Keys are only required when LANGFUSE_ENABLED is true.
    LANGFUSE_ENABLED: bool = False
    LANGFUSE_PUBLIC_KEY: str | None = None
    LANGFUSE_SECRET_KEY: str | None = None
    LANGFUSE_HOST: str | None = None

    # OpenTelemetry distributed tracing (off by default). Setting
    # OTEL_EXPORTER_OTLP_ENDPOINT alone does not enable tracing unless
    # ENABLE_TRACING is true.
    ENABLE_TRACING: bool = False
    OTEL_EXPORTER_OTLP_ENDPOINT: str | None = None
    OTEL_SERVICE_NAME: str = "cerebro-api"

    # Foundation Model Providers Configuration
    MODEL_PROVIDERS_ENABLED: bool = True

    # DeepSeek Configuration
    DEEPSEEK_ENABLED: bool = False
    DEEPSEEK_API_KEY: str | None = None
    DEEPSEEK_ENDPOINT: str = "https://api.deepseek.com/v1"
    DEEPSEEK_DEFAULT_MODEL: str = "deepseek-v3"

    # Llama Configuration (via Ollama)
    LLAMA_ENABLED: bool = False
    LLAMA_ENDPOINT: str = "http://localhost:11434"
    LLAMA_DEFAULT_MODEL: str = "llama3.3:70b"
    LLAMA_KEEP_ALIVE: str = "5m"

    # Gemini Configuration (enhanced)
    GEMINI_ENABLED: bool = True  # Keep existing Gemini as default
    GEMINI_DEFAULT_MODEL: str = "gemini-pro"

    # OpenRouter Configuration (multi-provider routing via single API)
    OPENROUTER_ENABLED: bool = False
    OPENROUTER_API_KEY: str | None = None
    OPENROUTER_ENDPOINT: str = "https://openrouter.ai/api/v1/chat/completions"
    OPENROUTER_TIER_MAPPING: dict[str, str] = {
        "simple": "deepseek/deepseek-chat",  # Cost-minimized
        "balanced": "anthropic/claude-sonnet-4.6",  # Mid-tier quality
        "complex": "anthropic/claude-sonnet-4.6",  # Quality-focused
    }

    # Multi-Provider Routing Feature Flag
    MULTI_PROVIDER_ROUTING_ENABLED: bool = (
        False  # Default OFF - preserves current GeminiService behavior
    )

    # Model Router Configuration
    MODEL_ROUTER_HEALTH_CHECK_INTERVAL: int = 300  # 5 minutes
    MODEL_ROUTER_MAX_RETRIES: int = 1  # max attempts per governed model call
    MODEL_ROUTER_ENABLE_FALLBACK: bool = True

    # Multi-Tier Memory Configuration
    MEMORY_ENCRYPTION_KEY: str = ""
    MEMORY_ENABLE_CROSS_TIER: bool = True
    MEMORY_MAX_RECALL_ITEMS: int = 10
    MEMORY_CONSOLIDATION_INTERVAL: int = 3600  # 1 hour

    # Working Memory Configuration
    WORKING_MEMORY_ENABLED: bool = True
    WORKING_MEMORY_DEFAULT_TTL: int = 3600  # 1 hour
    WORKING_MEMORY_MAX_MEMORY_MB: int = 512
    WORKING_MEMORY_CLEANUP_INTERVAL: int = 300  # 5 minutes
    WORKING_MEMORY_CONVERSATION_TTL: int = 7200  # 2 hours
    WORKING_MEMORY_MAX_MESSAGES_IN_CONTEXT: int = 50

    # Episodic Memory Configuration
    EPISODIC_MEMORY_ENABLED: bool = True
    EPISODIC_MEMORY_RETENTION_DAYS: int = 90
    EPISODIC_MEMORY_MAX_SESSION_DURATION_HOURS: int = 24

    # Semantic Memory Configuration
    SEMANTIC_MEMORY_ENABLED: bool = True
    SEMANTIC_MEMORY_VECTOR_DB_URL: str = "http://localhost:6333"
    SEMANTIC_MEMORY_COLLECTION_NAME: str = "cerebro_semantic"
    SEMANTIC_MEMORY_EMBEDDING_MODEL: str = "all-MiniLM-L6-v2"
    SEMANTIC_MEMORY_EMBEDDING_DIMENSION: int = 384

    # Procedural Memory Configuration
    PROCEDURAL_MEMORY_ENABLED: bool = True
    PROCEDURAL_MEMORY_STORAGE_PATH: str = "data/procedural_memory.json"
    PROCEDURAL_MEMORY_MIN_CONFIDENCE: float = 0.7
    PROCEDURAL_MEMORY_MIN_USAGE_PROMOTION: int = 5

    # Memory-Informed Routing Configuration
    MEMORY_INFORMED_ROUTING_ENABLED: bool = (
        False  # Default OFF - preserves current behavior
    )
    MEMORY_ROUTING_MAX_WORKER_ADJUST: int = 2  # Max ±N from analytic baseline
    MEMORY_ROUTING_FRESHNESS_DAYS: int = 30  # Decay weight for older history
    MEMORY_PROMPT_MAX_PROCEDURES: int = 3  # Max procedural context items

    # Adaptive Routing Configuration (multi-armed bandit allocation optimization)
    ADAPTIVE_ROUTING_ENABLED: bool = False  # Default OFF - preserves current behavior
    ADAPTIVE_ROUTING_MIN_HISTORY: int = (
        # Hoeffding bound: ~450 samples across 15 mode-arm contexts for 95%
        # confidence; 300 is the practical floor before adaptation engages.
        300
    )
    ADAPTIVE_ROUTING_MAX_WORKER_ADJUST: int = (
        2  # Max ±N from (memory-adjusted) baseline
    )
    ADAPTIVE_ROUTING_UPDATE_INTERVAL_SECONDS: int = 300  # 5 minutes
    # Convergence lever: after N samples per experiment, Thompson posteriors are
    # sharpened (alpha,beta scaled by the factor) to shift exploration -> exploitation.
    ADAPTIVE_ROUTING_POSTERIOR_TEMP_ENABLED: bool = True
    ADAPTIVE_ROUTING_POSTERIOR_TEMP_THRESHOLD: int = 150
    ADAPTIVE_ROUTING_POSTERIOR_TEMP_FACTOR: float = 3.0
    ADAPTIVE_ROUTING_SCHEMA_VERSION: str = "1"
    ADAPTIVE_ROUTING_POLICY_VERSION: str = "masr-adaptive-v1"
    ADAPTIVE_ROUTING_ALLOWED_EVALUATORS: dict[str, list[str]] = Field(
        default_factory=dict
    )

    # Agent System Configuration
    AGENTS_MAX_CONCURRENT: int = 20
    AGENTS_MAX_SUPERVISORS: int = 5
    AGENTS_MAX_WORKERS_PER_SUPERVISOR: int = 10
    AGENTS_ENABLE_DYNAMIC_SPAWNING: bool = True
    AGENTS_DEFAULT_TIMEOUT: int = 300  # 5 minutes
    AGENTS_MAX_RETRIES: int = 3

    # Hierarchical Agent Configuration
    HIERARCHICAL_MAX_DEPTH: int = 3
    HIERARCHICAL_ENABLE_AUTO_SCALING: bool = True
    HIERARCHICAL_SCALE_UP_THRESHOLD: float = 0.8
    HIERARCHICAL_SCALE_DOWN_THRESHOLD: float = 0.3

    # Multi-Domain Merge Configuration
    MULTI_DOMAIN_MERGE_STRATEGY: str = "concat"  # concat | llm
    MULTI_DOMAIN_MERGE_PER_DOMAIN_CHAR_LIMIT: int = 4000

    # Self-Improvement Configuration
    SELF_IMPROVEMENT_REFLECTION_FREQUENCY: int = 100  # Every N queries
    SELF_IMPROVEMENT_PERFORMANCE_THRESHOLD: float = 0.8
    SELF_IMPROVEMENT_ENABLE_PROMPT_OPTIMIZATION: bool = True

    # Fine-Tuning Configuration
    FINE_TUNING_ENABLED: bool = False  # Disabled by default
    FINE_TUNING_MIN_EXAMPLES: int = 100
    FINE_TUNING_QUALITY_THRESHOLD: float = 0.9
    FINE_TUNING_AUTO_TRIGGER: bool = False

    # Google Cloud Run Configuration
    CLOUD_RUN_ENABLED: bool = False
    CLOUD_RUN_REGION: str = "us-central1"
    CLOUD_RUN_MAX_INSTANCES: int = 100
    CLOUD_RUN_MIN_INSTANCES: int = 1
    CLOUD_RUN_CPU_LIMIT: str = "2"
    CLOUD_RUN_MEMORY_LIMIT: str = "4Gi"

    # Advanced Performance Settings
    PERF_ENABLE_PROFILING: bool = False
    PERF_METRICS_RETENTION_DAYS: int = 30
    PERF_SLOW_QUERY_THRESHOLD_MS: int = 1000
    PERF_ENABLE_QUERY_OPTIMIZATION: bool = True

    # Cost Optimization Settings
    COST_OPTIMIZATION_ENABLED: bool = True
    COST_MAX_PER_REQUEST: float = 0.10  # USD
    COST_DAILY_BUDGET_LIMIT: float = 100.0  # USD
    COST_ENABLE_BUDGET_ALERTS: bool = True

    # Development and Debug Settings
    DEV_ENABLE_AI_BRAIN_DEBUG: bool = False
    DEV_ENABLE_MEMORY_DEBUG: bool = False
    DEV_ENABLE_ROUTING_DEBUG: bool = False
    DEV_MOCK_PROVIDERS: bool = False
    DEV_MOCK_MEMORY: bool = False

    @field_validator("MASR_COMPLEXITY_THRESHOLDS")
    @classmethod
    def validate_complexity_thresholds(cls, v: dict[str, float]) -> dict[str, float]:
        """The analyzer reads both cutoffs; a missing or inverted one would
        otherwise surface as a swallowed routing error."""
        if not {"simple", "moderate"} <= v.keys() or not v["simple"] < v["moderate"]:
            raise ValueError("MASR_COMPLEXITY_THRESHOLDS needs simple < moderate")
        return v

    @field_validator("TRUSTED_PROXIES")
    @classmethod
    def validate_trusted_proxies(cls, v: list[str]) -> list[str]:
        """Reject entries that are not IP addresses or networks."""
        for entry in v:
            ip_network(entry, strict=False)
        return v

    @model_validator(mode="after")
    def pinned_hashes_need_their_files(self) -> "Settings":
        """A hash with no file is a pin on nothing, so say so at startup."""
        for path, digest in (
            ("CLAIM_SUPPORT_FIXTURE_MANIFEST", "CLAIM_SUPPORT_FIXTURE_MANIFEST_SHA256"),
            ("CITATION_CORPUS", "CITATION_CORPUS_SHA256"),
        ):
            if getattr(self, digest) and not getattr(self, path):
                raise ValueError(f"{digest} is set but {path} is not")
        return self

    @field_validator("SOURCE_SNAPSHOT_DIR")
    @classmethod
    def absolutize_snapshot_dir(cls, v: str) -> str:
        """Pin a relative path to the working directory at startup."""
        return str(Path(v).expanduser().resolve())

    @field_validator("SECRET_KEY")
    @classmethod
    def validate_secret_key(cls, v: str, info: Any) -> str:
        """Ensure SECRET_KEY is set properly in production."""
        env = info.data.get("ENVIRONMENT", "development")

        if env == "production" and v == "MUST_SET_IN_ENV":
            raise ValueError(
                "SECRET_KEY must be set via environment variable in production. "
                "Generate a secure key with: python -c 'import secrets; print(secrets.token_urlsafe(32))'"
            )

        if len(v) < 32:
            raise ValueError(
                "SECRET_KEY must be at least 32 characters for security. "
                f"Current length: {len(v)}"
            )

        return v

    @field_validator("DATABASE_URL")
    @classmethod
    def validate_database_url(cls, v: str, info: Any) -> str:
        """Ensure database credentials are not defaults in production."""
        env = info.data.get("ENVIRONMENT", "development")

        if env == "production":
            dangerous_patterns = [
                "research:research123",
                "postgres:postgres",
                ":password@",
            ]
            for pattern in dangerous_patterns:
                if pattern in v:
                    raise ValueError(
                        f"DATABASE_URL contains default credentials ('{pattern}') in production. "
                        "Set secure credentials via environment variable."
                    )

        return v

    @field_validator("CONSTRAINT_TYPES", mode="before")
    @classmethod
    def validate_constraint_types(cls, v: Any) -> list[str]:
        """Accept JSON-array string or comma-separated string for CONSTRAINT_TYPES.

        Validates that every element is a known ConstraintType value.
        Raises at startup with a clear message if any element is invalid.
        """
        import json

        _valid = {"routing", "qa", "format", "security"}

        # Normalise: JSON array string or comma-separated string → list[str]
        if isinstance(v, str):
            stripped = v.strip()
            if stripped.startswith("["):
                try:
                    parsed = json.loads(stripped)
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        f"CONSTRAINT_TYPES: invalid JSON array string: {v!r}"
                    ) from exc
                if not isinstance(parsed, list):
                    raise ValueError(
                        f"CONSTRAINT_TYPES: JSON value must be an array, got {type(parsed).__name__}"
                    )
                v = [str(item) for item in parsed]
            else:
                v = [item.strip() for item in stripped.split(",") if item.strip()]

        # At this point v should be a list (either parsed above or already a list
        # from pydantic's own env-parsing for list[str] fields).
        if not isinstance(v, list):
            raise ValueError(
                f"CONSTRAINT_TYPES must be a list, JSON array, or comma-separated string; got {type(v).__name__}"
            )

        invalid = [item for item in v if item not in _valid]
        if invalid:
            raise ValueError(
                f"CONSTRAINT_TYPES contains unrecognised values: {invalid}. "
                f"Accepted values: {sorted(_valid)}"
            )

        return v

    def get_ai_brain_config(self) -> dict[str, Any]:
        """Get complete AI Brain configuration as a dictionary."""
        return {
            # MASR Configuration
            "masr": {
                "default_strategy": self.MASR_DEFAULT_STRATEGY,
                "enable_caching": self.MASR_ENABLE_CACHING,
                "adaptive_strategy_enabled": self.MASR_ENABLE_ADAPTIVE,
                "adaptive_routing_enabled": self.ADAPTIVE_ROUTING_ENABLED,
                "complexity_weights": self.MASR_COMPLEXITY_WEIGHTS,
                "complexity_thresholds": self.MASR_COMPLEXITY_THRESHOLDS,
            },
            # Model Providers Configuration
            "providers": {
                "enabled": self.MODEL_PROVIDERS_ENABLED,
                "deepseek": {
                    "enabled": self.DEEPSEEK_ENABLED,
                    "api_key": self.DEEPSEEK_API_KEY,
                    "endpoint": self.DEEPSEEK_ENDPOINT,
                    "default_model": self.DEEPSEEK_DEFAULT_MODEL,
                },
                "llama": {
                    "enabled": self.LLAMA_ENABLED,
                    "endpoint": self.LLAMA_ENDPOINT,
                    "default_model": self.LLAMA_DEFAULT_MODEL,
                    "keep_alive": self.LLAMA_KEEP_ALIVE,
                },
                "gemini": {
                    "enabled": self.GEMINI_ENABLED,
                    "api_key": self.GEMINI_API_KEY,
                    "default_model": self.GEMINI_DEFAULT_MODEL,
                },
                "openrouter": {
                    "enabled": self.OPENROUTER_ENABLED,
                    "api_key": self.OPENROUTER_API_KEY,
                    "endpoint": self.OPENROUTER_ENDPOINT,
                    "tier_mapping": self.OPENROUTER_TIER_MAPPING,
                },
            },
            # Model Router Configuration
            "model_router": {
                "health_check_interval": self.MODEL_ROUTER_HEALTH_CHECK_INTERVAL,
                "max_retries": self.MODEL_ROUTER_MAX_RETRIES,
                "enable_fallback": self.MODEL_ROUTER_ENABLE_FALLBACK,
            },
            # Memory System Configuration
            "memory": {
                "enable_cross_tier": self.MEMORY_ENABLE_CROSS_TIER,
                "max_recall_items": self.MEMORY_MAX_RECALL_ITEMS,
                "consolidation_interval": self.MEMORY_CONSOLIDATION_INTERVAL,
                "working_memory": {
                    "enabled": self.WORKING_MEMORY_ENABLED,
                    "redis_url": self.REDIS_URL,
                    "default_ttl": self.WORKING_MEMORY_DEFAULT_TTL,
                    "max_memory_mb": self.WORKING_MEMORY_MAX_MEMORY_MB,
                    "cleanup_interval": self.WORKING_MEMORY_CLEANUP_INTERVAL,
                    "conversation_ttl": self.WORKING_MEMORY_CONVERSATION_TTL,
                    "max_messages_in_context": self.WORKING_MEMORY_MAX_MESSAGES_IN_CONTEXT,
                },
                "episodic_memory": {
                    "enabled": self.EPISODIC_MEMORY_ENABLED,
                    "database_url": self.DATABASE_URL,
                    "retention_days": self.EPISODIC_MEMORY_RETENTION_DAYS,
                    "max_session_duration_hours": self.EPISODIC_MEMORY_MAX_SESSION_DURATION_HOURS,
                },
                "semantic_memory": {
                    "enabled": self.SEMANTIC_MEMORY_ENABLED,
                    "vector_db_url": self.SEMANTIC_MEMORY_VECTOR_DB_URL,
                    "collection_name": self.SEMANTIC_MEMORY_COLLECTION_NAME,
                    "embedding_model": self.SEMANTIC_MEMORY_EMBEDDING_MODEL,
                    "embedding_dimension": self.SEMANTIC_MEMORY_EMBEDDING_DIMENSION,
                },
                "procedural_memory": {
                    "enabled": self.PROCEDURAL_MEMORY_ENABLED,
                    "storage_path": self.PROCEDURAL_MEMORY_STORAGE_PATH,
                    "min_confidence": self.PROCEDURAL_MEMORY_MIN_CONFIDENCE,
                    "min_usage_promotion": self.PROCEDURAL_MEMORY_MIN_USAGE_PROMOTION,
                },
            },
            # Agent System Configuration
            "agents": {
                "max_concurrent": self.AGENTS_MAX_CONCURRENT,
                "max_supervisors": self.AGENTS_MAX_SUPERVISORS,
                "max_workers_per_supervisor": self.AGENTS_MAX_WORKERS_PER_SUPERVISOR,
                "enable_dynamic_spawning": self.AGENTS_ENABLE_DYNAMIC_SPAWNING,
                "default_timeout": self.AGENTS_DEFAULT_TIMEOUT,
                "max_retries": self.AGENTS_MAX_RETRIES,
                "hierarchical": {
                    "max_depth": self.HIERARCHICAL_MAX_DEPTH,
                    "enable_auto_scaling": self.HIERARCHICAL_ENABLE_AUTO_SCALING,
                    "scale_up_threshold": self.HIERARCHICAL_SCALE_UP_THRESHOLD,
                    "scale_down_threshold": self.HIERARCHICAL_SCALE_DOWN_THRESHOLD,
                },
            },
            # Learning and Improvement
            "learning": {
                "self_improvement": {
                    "reflection_frequency": self.SELF_IMPROVEMENT_REFLECTION_FREQUENCY,
                    "performance_threshold": self.SELF_IMPROVEMENT_PERFORMANCE_THRESHOLD,
                    "enable_prompt_optimization": self.SELF_IMPROVEMENT_ENABLE_PROMPT_OPTIMIZATION,
                },
                "fine_tuning": {
                    "enabled": self.FINE_TUNING_ENABLED,
                    "min_examples": self.FINE_TUNING_MIN_EXAMPLES,
                    "quality_threshold": self.FINE_TUNING_QUALITY_THRESHOLD,
                    "auto_trigger": self.FINE_TUNING_AUTO_TRIGGER,
                },
            },
            # Performance and Cost
            "performance": {
                "enable_profiling": self.PERF_ENABLE_PROFILING,
                "metrics_retention_days": self.PERF_METRICS_RETENTION_DAYS,
                "slow_query_threshold_ms": self.PERF_SLOW_QUERY_THRESHOLD_MS,
                "enable_query_optimization": self.PERF_ENABLE_QUERY_OPTIMIZATION,
            },
            "cost_optimization": {
                "enabled": self.COST_OPTIMIZATION_ENABLED,
                "max_per_request": self.COST_MAX_PER_REQUEST,
                "daily_budget_limit": self.COST_DAILY_BUDGET_LIMIT,
                "enable_budget_alerts": self.COST_ENABLE_BUDGET_ALERTS,
            },
            # Cloud Run Configuration
            "cloud_run": {
                "enabled": self.CLOUD_RUN_ENABLED,
                "region": self.CLOUD_RUN_REGION,
                "max_instances": self.CLOUD_RUN_MAX_INSTANCES,
                "min_instances": self.CLOUD_RUN_MIN_INSTANCES,
                "cpu_limit": self.CLOUD_RUN_CPU_LIMIT,
                "memory_limit": self.CLOUD_RUN_MEMORY_LIMIT,
            },
        }

    def get_research_platform_config(self) -> dict[str, Any]:
        """Get legacy research platform configuration for backward compatibility."""
        return {
            "database_url": self.DATABASE_URL,
            "redis_url": self.REDIS_URL,
            "gemini_api_key": self.GEMINI_API_KEY,
            "temporal_host": self.TEMPORAL_HOST,
            "temporal_namespace": self.TEMPORAL_NAMESPACE,
            "enable_cache": self.ENABLE_CACHE,
            "enable_rate_limiting": self.ENABLE_RATE_LIMITING,
            "max_requests_per_minute": self.MAX_REQUESTS_PER_MINUTE,
            "worker_concurrency": self.WORKER_CONCURRENCY,
            "task_timeout_seconds": self.TASK_TIMEOUT_SECONDS,
        }

    def is_ai_brain_mode(self) -> bool:
        """Check if running in AI Brain mode."""
        return self.AI_BRAIN_ENABLED and self.AI_BRAIN_MODE in ["hybrid", "brain_only"]

    def is_research_only_mode(self) -> bool:
        """Check if running in research-only mode."""
        return self.AI_BRAIN_MODE == "research_only"


settings = Settings()


def get_settings() -> Settings:
    """Get the settings instance."""
    return settings
