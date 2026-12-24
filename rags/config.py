"""Explicit settings; production fails closed without authentication."""
import json
import os
from dataclasses import dataclass, field
from pathlib import Path
import re
from urllib.parse import urlparse

from rags.auth import OAuth2Config, ROLES, TENANT
from rags.chunking import ChunkConfig
from rags.collections.models import CollectionConfig
from rags.features import FeatureFlags
from rags.embeddings.profiles import EmbeddingProfile, parse_embedding_profiles
from rags.tokenizer_artifacts import parse_tokenizer_artifacts
from rags.model_profiles import (
    MAX_EMBEDDING_DIMENSIONS, TINKER_BASE_URL, chat_profile, effort_from_env,
    validate_keyless_chat, validate_local_no_auth_endpoint, validate_model_auth_mode,
)
from rags.tokenization import TokenizerConfig


def secret(name: str) -> str:
    value = os.getenv(name, "")
    filename = os.getenv(name + "_FILE")
    if filename:
        if value:
            raise ValueError(f"Choose {name} or {name}_FILE, not both")
        value = Path(filename).read_text(encoding="utf-8").strip()
    return value


def endpoint(value: str, name: str) -> str:
    value = value.rstrip("/")
    parsed = urlparse(value)
    if (parsed.scheme not in {"http", "https"} or not parsed.hostname or parsed.username
            or parsed.password or parsed.query or parsed.fragment):
        raise ValueError(f"{name} must be an HTTP(S) endpoint without credentials or query parameters")
    return value


@dataclass(frozen=True)
class Settings:
    db_path: str
    keys: dict[str, str]
    embedding_provider: str
    model_provider: str
    openai_key: str
    openai_base_url: str
    embedding_model: str
    chat_model: str
    anthropic_key: str
    anthropic_model: str
    tokenizer_config: dict = field(default_factory=lambda: {"backend": "unicode"})
    chunking_config: dict = field(default_factory=lambda: {"strategy": "structure", "max_tokens": 850, "overlap_tokens": 120})
    context_budget: int = 16_000
    output_budget: int = 1024
    envelope_budget: int = 256
    max_iterations: int = 3
    federated_sources: dict = field(default_factory=dict)
    fastembed_model: str = "BAAI/bge-small-en-v1.5"
    generation_tokenizer_config: dict = field(default_factory=lambda: {"backend": "unicode"})
    admission_policy: str = "compatibility"
    admission_profile: str | None = None
    features: FeatureFlags = field(default_factory=FeatureFlags)
    embedding_base_url: str | None = None
    embedding_api_key: str | None = None
    generation_base_url: str | None = None
    generation_api_key: str | None = None
    auth_mode: str = "api_key"
    key_roles: dict[str, tuple[str, ...]] = field(default_factory=dict)
    oauth2: OAuth2Config | None = None
    admin_enabled: bool = False
    admin_dev_http: bool = False
    otel_enabled: bool = False
    otel_trust_traceparent: bool = False
    otel_endpoint: str = ""
    otel_allow_insecure: bool = False
    otel_service_name: str = "rags-platform"
    generation_protocol: str = "auto"
    reasoning_effort: str | float | None = None
    generation_auth_mode: str = "required"
    embedding_space_id: str = ""
    collection_config: CollectionConfig = field(default_factory=CollectionConfig)
    embedding_revision: str | None = None
    embedding_dimensions: int | None = None
    embedding_query_prefix: str = ""
    embedding_document_prefix: str = ""
    embedding_query_input_type: str | None = None
    embedding_document_input_type: str | None = None
    embedding_auth_mode: str = "required"
    embedding_tokenizer_config: dict | None = None
    embedding_max_tokens: int | None = None

    embedding_profiles: dict[str, EmbeddingProfile] = field(default_factory=dict, repr=False)
    tokenizer_artifacts: dict[str, dict] = field(default_factory=dict, repr=False)

    platform_mode: str = "standalone"
    hybrid_rerank: bool = False

    def _validate_model_settings(self, registry):
        for field_name in ("tokenizer_config", "generation_tokenizer_config", "embedding_tokenizer_config"):
            value = getattr(self, field_name)
            if isinstance(value, dict) and "artifact" in value:
                alias = value["artifact"]
                if set(value) != {"artifact"} or not isinstance(alias, str) or alias not in registry:
                    raise ValueError("Choose one registered tokenizer artifact")
                object.__setattr__(self, field_name, dict(registry[alias]))
        if not isinstance(self.collection_config, CollectionConfig):
            raise ValueError("Collection limits require validated CollectionConfig")
        if (not isinstance(self.embedding_space_id, str)
                or (self.embedding_space_id and not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.:/@+-]{0,159}", self.embedding_space_id))):
            raise ValueError("RAGS_EMBEDDING_SPACE_ID must be a bounded deployment/version identifier")
        if not isinstance(self.embedding_provider, str) or self.embedding_provider not in {"local", "openai", "fastembed", "router", "sentence_transformers", "ollama"}:
            raise ValueError("Unsupported embedding provider")
        if self.embedding_base_url is not None:
            if not isinstance(self.embedding_base_url, str):
                raise ValueError("Embedding endpoint must be a string")
            endpoint(self.embedding_base_url, "RAGS_EMBEDDING_BASE_URL")

    def _validate_embedding_auth(self):
        validate_model_auth_mode(self.embedding_auth_mode)
        if self.embedding_auth_mode == "none":
            if self.embedding_provider not in {"openai", "ollama"}:
                raise ValueError("Unauthenticated embeddings require the OpenAI-compatible or Ollama provider")
            validate_local_no_auth_endpoint(self.embedding_base_url)
            if self.embedding_api_key not in (None, ""):
                raise ValueError("Unauthenticated embeddings cannot configure an embedding credential")
        for name in ("embedding_query_prefix", "embedding_document_prefix"):
            value = getattr(self, name)
            if not isinstance(value, str) or len(value) > 1024:
                raise ValueError("Embedding prefixes must be strings of at most 1024 characters")
            try:
                value.encode("utf-8")
            except UnicodeError as exc:
                raise ValueError("Embedding prefixes must contain valid Unicode") from exc
        for name in ("embedding_revision", "embedding_query_input_type", "embedding_document_input_type"):
            value = getattr(self, name)
            if value is not None and (not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_./@+-]{0,159}", value)):
                raise ValueError("Embedding revision and input types must be bounded identifiers")

    def _validate_embedding_tokenization(self):
        if self.embedding_revision is not None and self.embedding_provider != "sentence_transformers":
            raise ValueError("Embedding revision applies to Sentence Transformers; use SPACE_ID for remote deployments")
        if self.embedding_dimensions is not None and (
            type(self.embedding_dimensions) is not int or not 1 <= self.embedding_dimensions <= MAX_EMBEDDING_DIMENSIONS
            or self.embedding_provider not in {"openai", "router", "sentence_transformers", "ollama"}
        ):
            raise ValueError("Embedding dimensions require a supported provider and an integer from 1 to 16384")
        if (self.embedding_query_input_type or self.embedding_document_input_type) and self.embedding_provider not in {"openai", "router"}:
            raise ValueError("Embedding input_type is supported only by remote providers")
        if (self.embedding_tokenizer_config is None) != (self.embedding_max_tokens is None):
            raise ValueError("Configure both RAGS_EMBEDDING_TOKENIZER_JSON and RAGS_EMBEDDING_MAX_TOKENS")
        if self.embedding_tokenizer_config is not None:
            if not isinstance(self.embedding_tokenizer_config, dict):
                raise ValueError("Embedding tokenizer must be a configuration object")
            try:
                tokenizer = TokenizerConfig(**self.embedding_tokenizer_config)
            except TypeError as exc:
                raise ValueError("Unknown embedding tokenizer configuration field") from exc
            if tokenizer.backend == "unicode":
                raise ValueError("Unicode codepoint counting is not an embedding model token contract")
            if type(self.embedding_max_tokens) is not int or not 1 <= self.embedding_max_tokens <= 100_000:
                raise ValueError("Embedding token window must be an integer from 1 to 100000")

    def __post_init__(self) -> None:
        if self.platform_mode not in ("standalone", "integrated"):
            raise ValueError("AI_PLATFORM_MODE must be standalone or integrated")
        if self.platform_mode == "integrated":
            overrides = dict(self.features.overrides, agents=False)
            object.__setattr__(self, "features", FeatureFlags(tuple(sorted(overrides.items()))))
        object.__setattr__(self, "embedding_profiles", parse_embedding_profiles(self.embedding_profiles))
        registry = parse_tokenizer_artifacts(self.tokenizer_artifacts)
        object.__setattr__(self, "tokenizer_artifacts", registry)
        self._validate_model_settings(registry)
        self._validate_embedding_auth()
        self._validate_embedding_tokenization()
        self._validate_generation_auth()

    def _validate_generation_auth(self) -> None:
        validate_model_auth_mode(self.generation_auth_mode)
        if self.generation_protocol == "fermion":
            if self.model_provider != "openai" or not self.generation_base_url:
                raise ValueError("Fermion requires an explicit OpenAI-compatible generation endpoint")
            chat_profile(self.chat_model, self.generation_protocol).parameters(
                max_output_tokens=self.output_budget, effort=self.reasoning_effort)
        if self.generation_auth_mode == "none" or self.generation_protocol == "fermion":
            validate_local_no_auth_endpoint(self.generation_base_url)
        if self.generation_auth_mode == "none":
            if self.model_provider != "openai":
                raise ValueError("Unauthenticated generation requires an OpenAI-compatible provider")
            validate_keyless_chat(self.generation_protocol, self.reasoning_effort)
            if self.generation_api_key is not None and self.generation_api_key != "":
                raise ValueError("Unauthenticated generation cannot configure a generation credential")

    @property
    def embedding_endpoint(self) -> str:
        if self.embedding_provider == "router":
            return "router"
        if self.embedding_provider == "ollama":
            return self.embedding_base_url or "http://127.0.0.1:11434"
        return (self.embedding_base_url or self.openai_base_url) if self.embedding_provider == "openai" else "local"

    @property
    def embedding_credential(self) -> str:
        if self.embedding_auth_mode == "none":
            return ""
        return self.embedding_api_key if self.embedding_api_key is not None else (
            self.openai_key if self.embedding_provider == "openai" else "")

    @property
    def generation_endpoint(self) -> str:
        if self.model_provider == "router":
            return "router"
        if (not self.generation_base_url and self.model_provider == "openai"
                and chat_profile(self.chat_model, self.generation_protocol).protocol == "tinker"):
            return TINKER_BASE_URL
        return self.generation_base_url or (self.openai_base_url if self.model_provider == "openai"
                                           else "https://api.anthropic.com/v1")

    @property
    def generation_credential(self) -> str:
        if self.generation_auth_mode == "none":
            return ""
        if (self.generation_api_key is None and self.model_provider == "openai"
                and chat_profile(self.chat_model, self.generation_protocol).protocol in ("tinker", "fermion")):
            return ""
        return self.generation_api_key if self.generation_api_key is not None else (
            self.openai_key if self.model_provider == "openai" else self.anthropic_key)

    @staticmethod
    def _database_path():
        database_url = os.getenv("RAGS_DATABASE_URL")
        if database_url and not database_url.startswith(("postgresql://", "postgres://")):
            raise ValueError("RAGS_DATABASE_URL must select PostgreSQL")
        return database_url or os.getenv("RAGS_DB_PATH") or str(Path("data") / "rags.db")

    @staticmethod
    def _provider_endpoints(model_provider):
        openai_base = endpoint(os.getenv("OPENAI_BASE_URL") or "https://api.openai.com/v1", "OPENAI_BASE_URL")
        embedding_base = os.getenv("RAGS_EMBEDDING_BASE_URL") or None
        generation_base = os.getenv("RAGS_GENERATION_BASE_URL") or (
            os.getenv("ANTHROPIC_BASE_URL") if model_provider == "anthropic" else None)
        if embedding_base:
            embedding_base = endpoint(embedding_base, "RAGS_EMBEDDING_BASE_URL")
        if generation_base:
            generation_base = endpoint(generation_base, "RAGS_GENERATION_BASE_URL")
        return openai_base, embedding_base, generation_base

    @staticmethod
    def _token_budgets():
        context_budget = int(os.getenv("RAGS_CONTEXT_BUDGET", "16000"))
        output_budget = int(os.getenv("RAGS_OUTPUT_BUDGET", "1024"))
        envelope_budget = int(os.getenv("RAGS_ENVELOPE_BUDGET", "256"))
        if not 512 <= context_budget <= 200_000 or not 1 <= output_budget <= 16_000:
            raise ValueError("Invalid context or output budget")
        if not 0 <= envelope_budget <= 4096 or output_budget + envelope_budget >= context_budget:
            raise ValueError("Output and envelope reserves must fit the context budget")
        return context_budget, output_budget, envelope_budget

    @staticmethod
    def _admission_policy(features):
        admission_policy = os.getenv("RAGS_ADMISSION_POLICY", "compatibility")
        if admission_policy not in {"compatibility", "calibrated_required"}:
            raise ValueError("RAGS_ADMISSION_POLICY must be compatibility or calibrated_required")
        if admission_policy == "calibrated_required" and not features.enabled("admission_scoring"):
            raise ValueError("Required evidence policy needs admission_scoring")
        return admission_policy

    @staticmethod
    def _provider_modes() -> tuple[str, str, str, str]:
        embedding_provider = os.getenv("RAGS_EMBEDDING_PROVIDER", "local").lower()
        model_provider = os.getenv("RAGS_MODEL_PROVIDER", "extractive").lower()
        if embedding_provider not in {"local", "openai", "fastembed", "router", "sentence_transformers", "ollama"}:
            raise ValueError("Unsupported embedding provider")
        if model_provider not in {"extractive", "openai", "anthropic", "router"}:
            raise ValueError("Unsupported model provider")
        embedding_auth_mode = validate_model_auth_mode(os.getenv("RAGS_EMBEDDING_AUTH_MODE", "required"))
        if embedding_auth_mode == "none" and any(os.getenv(name) for name in (
            "RAGS_EMBEDDING_API_KEY", "RAGS_EMBEDDING_API_KEY_FILE",
        )):
            raise ValueError("Unauthenticated embeddings cannot configure an embedding credential")
        generation_auth_mode = validate_model_auth_mode(os.getenv("RAGS_GENERATION_AUTH_MODE", "required"))
        if generation_auth_mode == "none" and any(os.getenv(name) for name in (
            "RAGS_GENERATION_API_KEY", "RAGS_GENERATION_API_KEY_FILE",
        )):
            raise ValueError("Unauthenticated generation cannot configure a generation credential")
        return embedding_provider, model_provider, embedding_auth_mode, generation_auth_mode

    @staticmethod
    def _text_processing(protocol: str, model_provider: str, chat_model: str) -> tuple[dict, dict, dict]:
        tokenizer = object_env("RAGS_TOKENIZER_JSON", '{"backend":"unicode"}')
        generation_default = (json.dumps({"backend": "utf8_bytes"})
                              if protocol in ("tinker", "fermion") else
                              json.dumps({"backend": "tiktoken", "model": chat_model})
                              if model_provider == "openai" else '{"backend":"unicode"}')
        generation_tokenizer = object_env("RAGS_GENERATION_TOKENIZER_JSON", generation_default)
        chunking = object_env("RAGS_CHUNKING_JSON", '{"strategy":"structure","max_tokens":850,"overlap_tokens":120}')
        try:
            for counter in (tokenizer, generation_tokenizer):
                if "artifact" not in counter:
                    TokenizerConfig(**counter)
            ChunkConfig(**chunking)
        except TypeError as exc:
            raise ValueError("Unknown tokenizer or chunking configuration field") from exc
        return tokenizer, generation_tokenizer, chunking

    @staticmethod
    def _provider_keys(embedding_auth_mode: str, embedding_provider: str, model_provider: str,
                       local_generation: bool) -> tuple[str | None, str]:
        """Only load fallback credentials when an enabled provider can use them."""
        embedding_key = ((secret("RAGS_EMBEDDING_API_KEY") or None)
                         if embedding_auth_mode != "none" and (not local_generation or embedding_provider in {"openai", "ollama"}) else None)
        openai_key = (secret("OPENAI_API_KEY")
                      if (embedding_auth_mode != "none" or model_provider == "openai")
                      and (not local_generation or (embedding_provider == "openai" and embedding_auth_mode != "none" and not embedding_key)) else "")
        return embedding_key, openai_key

    @staticmethod
    def _embedding_model(provider: str) -> str:
        defaults = {
            "router": "embeddings",
            "sentence_transformers": "sentence-transformers/all-MiniLM-L6-v2",
            "ollama": "nomic-embed-text",
        }
        return os.getenv("RAGS_EMBEDDING_MODEL") or defaults.get(provider) or (
            os.getenv("OPENAI_EMBEDDING_MODEL") or "text-embedding-3-small"
        )

    @classmethod
    def from_env(cls) -> "Settings":
        env = os.getenv("RAGS_ENV", "production").lower()
        admin_enabled = flag("RAGS_ADMIN_ENABLED")
        admin_dev_http = flag("RAGS_ADMIN_DEV_HTTP")
        if admin_enabled and admin_dev_http and env not in {"development", "test"}:
            raise ValueError("Insecure admin HTTP is only permitted in development/test")
        keys, auth_mode, key_roles, oauth2 = _load_access(env, admin_enabled)
        otel_enabled, otel_allow_insecure, otel_endpoint, otel_service_name = _telemetry_settings()
        embedding_provider, model_provider, embedding_auth_mode, generation_auth_mode = cls._provider_modes()
        db_path = cls._database_path()
        openai_base, embedding_base, generation_base = cls._provider_endpoints(model_provider)
        chat_model = os.getenv("RAGS_GENERATION_MODEL") or (
            "main" if model_provider == "router" else os.getenv("OPENAI_CHAT_MODEL") or "gpt-4.1-mini")
        generation_protocol = os.getenv("RAGS_GENERATION_PROTOCOL", "auto")
        selected_profile = chat_profile(chat_model, generation_protocol)
        effort = effort_from_env(os.getenv("RAGS_REASONING_EFFORT"))
        selected_profile.parameters(max_output_tokens=1, effort=effort)
        features = FeatureFlags.from_env()
        tokenizer, generation_tokenizer, chunking = cls._text_processing(
            selected_profile.protocol, model_provider, chat_model,
        )
        sources = _load_sources()
        context_budget, output_budget, envelope_budget = cls._token_budgets()
        iterations = int(os.getenv("RAGS_MAX_ITERATIONS", "3"))
        if not 1 <= iterations <= 3:
            raise ValueError("RAGS_MAX_ITERATIONS must be 1..3")
        admission_policy = cls._admission_policy(features)
        local_generation = generation_auth_mode == "none"
        isolated_generation = local_generation or generation_protocol == "fermion"
        embedding_key, openai_key = cls._provider_keys(
            embedding_auth_mode, embedding_provider, model_provider, isolated_generation,
        )
        return cls(
            db_path=db_path,
            keys=keys,
            embedding_provider=embedding_provider,
            model_provider=model_provider,
            openai_key=openai_key,
            openai_base_url=openai_base,
            embedding_model=cls._embedding_model(embedding_provider),
            chat_model=chat_model,
            anthropic_key=secret("ANTHROPIC_API_KEY") if not isolated_generation and (embedding_auth_mode != "none" or model_provider == "anthropic") else "",
            anthropic_model=os.getenv("RAGS_GENERATION_MODEL") or os.getenv("ANTHROPIC_CHAT_MODEL") or "claude-sonnet-4-5",
            tokenizer_config=tokenizer,
            embedding_profiles=os.getenv("RAGS_EMBEDDING_PROFILES_JSON") or "{}",
            tokenizer_artifacts=os.getenv("RAGS_TOKENIZER_ARTIFACTS_JSON") or "{}",
            chunking_config=chunking,
            context_budget=context_budget,
            output_budget=output_budget,
            envelope_budget=envelope_budget,
            max_iterations=iterations,
            federated_sources=sources,
            fastembed_model=os.getenv("RAGS_EMBEDDING_MODEL") or os.getenv("RAGS_FASTEMBED_MODEL") or "BAAI/bge-small-en-v1.5",
            generation_tokenizer_config=generation_tokenizer,
            admission_policy=admission_policy,
            hybrid_rerank=flag("RAGS_HYBRID_RERANK"),
            admission_profile=os.getenv("RAGS_ADMISSION_PROFILE") or None,
            features=features,
            platform_mode=os.getenv("AI_PLATFORM_MODE", "standalone"),
            embedding_base_url=embedding_base,
            embedding_api_key=embedding_key,
            embedding_space_id=os.getenv("RAGS_EMBEDDING_SPACE_ID", ""),
            generation_base_url=generation_base,
            generation_api_key=(secret("RAGS_GENERATION_API_KEY") or None) if not local_generation else None,
            auth_mode=auth_mode,
            key_roles=key_roles,
            oauth2=oauth2,
            admin_enabled=admin_enabled,
            admin_dev_http=admin_dev_http,
            otel_enabled=otel_enabled,
            otel_trust_traceparent=flag("RAGS_OTEL_TRUST_TRACEPARENT"),
            otel_endpoint=otel_endpoint,
            otel_allow_insecure=otel_allow_insecure,
            otel_service_name=otel_service_name,
            generation_protocol=generation_protocol,
            reasoning_effort=effort,
            generation_auth_mode=generation_auth_mode,
            collection_config=CollectionConfig.from_env(),
            embedding_revision=os.getenv("RAGS_EMBEDDING_REVISION") or None,
            embedding_dimensions=int(os.environ["RAGS_EMBEDDING_DIMENSIONS"]) if os.getenv("RAGS_EMBEDDING_DIMENSIONS") else None,
            embedding_query_prefix=os.getenv("RAGS_EMBEDDING_QUERY_PREFIX", ""),
            embedding_document_prefix=os.getenv("RAGS_EMBEDDING_DOCUMENT_PREFIX", ""),
            embedding_query_input_type=os.getenv("RAGS_EMBEDDING_QUERY_INPUT_TYPE") or None,
            embedding_document_input_type=os.getenv("RAGS_EMBEDDING_DOCUMENT_INPUT_TYPE") or None,
            embedding_auth_mode=embedding_auth_mode,
            embedding_tokenizer_config=object_env("RAGS_EMBEDDING_TOKENIZER_JSON", "{}") if os.getenv("RAGS_EMBEDDING_TOKENIZER_JSON") else None,
            embedding_max_tokens=int(os.environ["RAGS_EMBEDDING_MAX_TOKENS"]) if os.getenv("RAGS_EMBEDDING_MAX_TOKENS") else None,
        )


def flag(name: str, default: bool = False) -> bool:
    raw = os.getenv(name, "true" if default else "false").lower()
    if raw not in {"true", "false"}:
        raise ValueError(f"{name} must be true or false")
    return raw == "true"


def object_env(name: str, fallback: str) -> dict:
    try:
        value = json.loads(os.getenv(name) or fallback)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{name} must be a JSON object") from exc
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be a JSON object")
    return value


def _key_roles(keys):
    key_roles = {}
    roles_json = os.getenv("RAGS_KEY_ROLES_JSON", "")
    if roles_json:
        try:
            parsed_roles = json.loads(roles_json)
        except json.JSONDecodeError as exc:
            raise ValueError("RAGS_KEY_ROLES_JSON must be a JSON role mapping") from exc
        if (not isinstance(parsed_roles, dict) or set(parsed_roles) != set(keys)
                or any(not isinstance(v, list) or not v or len(v) > len(ROLES)
                       or any(not isinstance(role, str) or role not in ROLES for role in v)
                       or ("evidence" in v and len(v) != 1) or len(set(v)) != len(v) for v in parsed_roles.values())):
            raise ValueError("RAGS_KEY_ROLES_JSON must cover all configured keys with known roles")
        key_roles = {key: tuple(roles) for key, roles in parsed_roles.items()}
    return key_roles, roles_json


def _load_access(env: str, admin_enabled: bool):
    try:
        keys = json.loads(os.getenv("RAGS_KEYS_JSON") or "{}")
    except json.JSONDecodeError as exc:
        raise ValueError("RAGS_KEYS_JSON must be a JSON token-to-tenant mapping") from exc
    if not isinstance(keys, dict) or any(
        not isinstance(k, str) or not k or not isinstance(v, str) or not TENANT.fullmatch(v)
        for k, v in keys.items()
    ):
        raise ValueError("RAGS_KEYS_JSON must map non-empty API keys to bounded tenant identifiers")
    auth_mode = os.getenv("RAGS_AUTH_MODE", "api_key").lower()
    if auth_mode not in {"api_key", "oauth2_introspection"}:
        raise ValueError("RAGS_AUTH_MODE must be api_key or oauth2_introspection")
    key_roles, roles_json = _key_roles(keys)
    oauth2 = None
    if auth_mode == "api_key":
        if env in {"development", "test"} and not keys:
            keys = {os.getenv("RAGS_API_KEY", "local-development-key"): "local"}
        if not keys:
            raise ValueError("Configure RAGS_KEYS_JSON before starting in production")
        if env == "production" and any(len(key) < 24 for key in keys):
            raise ValueError("Production API keys must have at least 24 characters")
    else:
        if keys or roles_json:
            raise ValueError("OAuth2 mode cannot use static API keys or key roles")
        oauth2 = OAuth2Config(
            introspection_url=os.getenv("RAGS_OAUTH2_INTROSPECTION_URL", ""),
            issuer=os.getenv("RAGS_OAUTH2_ISSUER", ""),
            audience=os.getenv("RAGS_OAUTH2_AUDIENCE", ""),
            client_id=os.getenv("RAGS_OAUTH2_CLIENT_ID", ""),
            client_secret=secret("RAGS_OAUTH2_CLIENT_SECRET"),
            tenant_claim=os.getenv("RAGS_OAUTH2_TENANT_CLAIM", "tenant_id"),
            timeout_seconds=float(os.getenv("RAGS_OAUTH2_TIMEOUT_SECONDS", "3")),
        )
    if admin_enabled and env == "production" and auth_mode == "api_key" and not roles_json:
        raise ValueError("Production admin dashboard requires explicit RAGS_KEY_ROLES_JSON")
    return keys, auth_mode, key_roles, oauth2


def _load_sources() -> dict:
    sources = object_env("RAGS_SOURCES_JSON", "{}")
    if len(sources) > 8:
        raise ValueError("Configure at most eight federated sources")
    for source_id, source in sources.items():
        if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]{0,59}", source_id) or not isinstance(source, dict):
            raise ValueError("Federation requires named source objects")
        parsed = urlparse(source.get("url", ""))
        if parsed.scheme not in {"http", "https"} or not parsed.netloc or parsed.username or parsed.password:
            raise ValueError("Federated source requires an operator-configured HTTP(S) URL")
        tokens = source.get("tenant_keys", {})
        if not isinstance(tokens, dict) or not tokens or any(
            not isinstance(t, str) or not t or not isinstance(k, str) or not k
            for t, k in tokens.items()
        ):
            raise ValueError("Federated sources require tenant_keys mappings")
        if len(set(tokens.values())) != len(tokens):
            raise ValueError("Federated sources cannot share credentials between tenants")
    return sources


def _telemetry_settings():
    otel_enabled = flag("RAGS_OTEL_ENABLED")
    otel_allow_insecure = flag("RAGS_OTEL_ALLOW_INSECURE")
    otel_endpoint = os.getenv("RAGS_OTEL_ENDPOINT", "").strip().rstrip("/")
    otel_service_name = os.getenv("RAGS_OTEL_SERVICE_NAME", "rags-platform")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}", otel_service_name):
        raise ValueError("Invalid OTLP service name")
    if otel_enabled:
        parsed_otel = urlparse(otel_endpoint)
        if (not parsed_otel.hostname or parsed_otel.scheme not in {"https", "http"}
                or parsed_otel.username or parsed_otel.password
                or parsed_otel.query or parsed_otel.fragment
                or (parsed_otel.scheme == "http" and not otel_allow_insecure)):
            raise ValueError("OTLP endpoint requires clean HTTPS or explicit insecure HTTP")
    return otel_enabled, otel_allow_insecure, otel_endpoint, otel_service_name
