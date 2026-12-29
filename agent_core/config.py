from __future__ import annotations
import enum
import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Final

from .constants import (
    DEFAULT_LLM_CHAIN,
    DEFAULT_LEMONADE_API_BASE,
    DEFAULT_LLAMA_BASE_URL,
    DEFAULT_MAGNITUDE_API_BASE,
    DEFAULT_JEV_MODEL,
    DEFAULT_OPENCODE_API_BASE,
    DEFAULT_OPENCODE_MODEL,
    DEFAULT_OPENCODE_SERVER_URL,
    DEFAULT_OPENROUTER_API_BASE,
    DEFAULT_OPENROUTER_MODEL,
    load_model_json,
)
from .exceptions import ConfigurationError
from .timeout import COMPILATION_CHECK_TIMEOUT, SEARCH_COMMAND_TIMEOUT

logger = logging.getLogger(__name__)

#: Default LM Studio server port (OpenAI-compatible + management REST API).
DEFAULT_LMSTUDIO_PORT: Final[int] = 1234


def lmstudio_port() -> int:
    """LM Studio server port.

    Single source of truth: ``LMSTUDIO_PORT`` env var (or ``.env`` entry),
    falling back to :data:`DEFAULT_LMSTUDIO_PORT`.  Invalid values warn and
    use the default — settings resolution must never raise.
    """
    raw = os.environ.get("LMSTUDIO_PORT")
    if not raw:
        return DEFAULT_LMSTUDIO_PORT
    try:
        return int(raw.strip())
    except ValueError:
        logger.warning(
            "Invalid LMSTUDIO_PORT '%s', using default %d", raw, DEFAULT_LMSTUDIO_PORT
        )
        return DEFAULT_LMSTUDIO_PORT


def lmstudio_base_url() -> str:
    """LM Studio OpenAI-compatible base URL (e.g. ``http://localhost:1235/v1``).

    Resolution order:
      1. ``LMSTUDIO_URL`` — explicit full-URL override (backward compatible).
      2. ``LMSTUDIO_PORT`` via :func:`lmstudio_port` — port-only override.
      3. :data:`DEFAULT_LMSTUDIO_PORT`.
    """
    url = os.environ.get("LMSTUDIO_URL")
    if url:
        return url.strip().rstrip("/")
    return f"http://localhost:{lmstudio_port()}/v1"


class AgentDisplayMode(str, enum.Enum):
    """How much tool-call activity is printed to the end user during NLP turns.

    VERBOSE (default) — current behaviour: every call prints ``[tool] name(args)``
    and its full (truncated) result ``[result] ...``.
    NORMAL  — the opencode-style chat transcript: no tool names, no argument
    dumps, no raw results.  Each round shows the model's short thinking note,
    the actions in plain words ("reading agent_core/config.py"), and one
    evidence line per result ("agent_core/config.py — 611 lines"), so the user
    follows the reasoning and the proof it rests on.  A dim turn footer
    reports duration, steps and changed files.  ``normal_mode_system_suffix``
    asks the model to narrate each round and close with a conclusive answer.
    CLEAN   — a short human-readable reason precedes each call, results are
    summarized for display only; the model always receives the full payload.
    QUIET   — tool calls/results are hidden from stdout; only the final answer
    is printed (useful when piping output or running headless).  Because the
    user sees no tool activity, ``quiet_mode_system_suffix`` makes the model
    narrate its work as a plan instead: an upfront plain-language overall plan,
    a numbered task plan with a per-step HOW, and a closing Markdown summary.
    """

    VERBOSE = "verbose"
    NORMAL = "normal"
    CLEAN = "clean"
    QUIET = "quiet"
    #: Shows the model's intent (its narration + the planned calls) for EVERY
    #: LLM round before any tool runs, then the usual verbose call/result lines.
    INTENT = "intent"


@dataclass(frozen=True)
class AgentSettings:
    """Immutable configuration settings for the agent."""

    workspace_root: Path = field(default_factory=lambda: Path.cwd())
    llm_api_url: str = field(default_factory=lmstudio_base_url)
    max_concurrent_tools: int = 5
    search_command_timeout_sec: float = SEARCH_COMMAND_TIMEOUT
    compilation_check_timeout_sec: float = COMPILATION_CHECK_TIMEOUT
    display_mode: AgentDisplayMode = field(
        default_factory=lambda: _parse_display_mode(
            os.environ.get("AGENT_DISPLAY_MODE")
        )
    )
    #: Per-call visibility INSIDE the INTENT transcript (``display intent
    #: --calls``).  INTENT is human language only by design, so a tool name
    #: and its arguments are otherwise never printed; flipping this adds one
    #: ``[tool]`` line per planned call underneath the plain-language block.
    #: Default False keeps the transcript exactly as it was.  Set via
    #: ``AGENT_INTENT_CALLS`` (1/0, true/false, yes/no, on/off).
    intent_show_calls: bool = field(
        default_factory=lambda: _parse_bool(
            os.environ.get("AGENT_INTENT_CALLS"), False
        )
    )
    #: LLM provider selection (decision #009/#010): lmstudio (default) or
    #: opencode.  A model prefix ("opencode-go/...") overrides this.
    llm_provider: str = field(
        default_factory=lambda: (
            os.environ.get("AGENT_LLM_PROVIDER", "lmstudio").strip().lower()
        )
    )
    #: Ordered LLM provider fallback chain (decision #013).  When the active
    #: provider loses connectivity, the agent fails over to the next entry in
    #: this list (e.g. ``lmstudio,opencode`` -> local first, hosted on outage).
    #: Defaults to a single-element list built from ``AGENT_LLM_PROVIDER`` so
    #: existing single-provider setups keep working unchanged.  Set
    #: ``AGENT_LLM_PROVIDERS`` (comma-separated) to enable multi-provider
    #: failover.
    llm_providers: tuple[str, ...] = field(
        default_factory=lambda: _parse_provider_chain(
            os.environ.get("AGENT_LLM_PROVIDERS")
            or os.environ.get("AGENT_LLM_PROVIDER")
            or "lmstudio"
        )
    )
    #: Failover ordering strategy for multi-provider chains (decision #013).
    #: ``"ordered"`` (default) preserves the user's configured chain order;
    #: ``"cheapest"`` re-orders attempts by ascending per-token cost so free
    #: and local tiers are tried before paid cloud models.  Set via
    #: ``AGENT_FAILOVER_STRATEGY``.
    failover_strategy: str = field(
        default_factory=lambda: (
            os.environ.get("AGENT_FAILOVER_STRATEGY", "ordered").strip().lower()
        )
    )
    #: opencode server connection (decision #008 configured provider).
    opencode_server_url: str = field(
        default_factory=lambda: os.environ.get(
            "OPENCODE_SERVER_URL", DEFAULT_OPENCODE_SERVER_URL
        )
    )
    opencode_password: str = field(
        default_factory=lambda: os.environ.get("OPENCODE_SERVER_PASSWORD", "")
    )
    opencode_model: str = field(default_factory=lambda: DEFAULT_OPENCODE_MODEL)
    #: Direct hosted API mode (OpenAI-compatible, the opencode-go gateway).
    #: When a key is available (OPENCODE_API_KEY or opencode's auth.json
    #: store) the provider uses direct API mode with NATIVE tool calling
    #: instead of a local opencode server.
    opencode_api_url: str = field(
        default_factory=lambda: os.environ.get(
            "OPENCODE_API_URL", DEFAULT_OPENCODE_API_BASE
        )
    )
    opencode_api_key: str = field(
        default_factory=lambda: os.environ.get("OPENCODE_API_KEY", "")
    )
    #: llama.cpp (llama-server) OpenAI-compatible endpoint (decision #014).
    #: When AGENT_LLM_PROVIDER=llama the agent talks to a local llama.cpp
    #: ``llama-server`` over the standard /v1/chat/completions protocol
    #: instead of LM Studio.  Override with AGENT_LLAMA_URL.
    llama_base_url: str = field(
        default_factory=lambda: os.environ.get(
            "AGENT_LLAMA_URL", DEFAULT_LLAMA_BASE_URL
        )
    )
    #: Extra CLI args passed to ``llama-server`` when the agent auto-launches
    #: or relaunches it (e.g. "--gpu-layers 999 --ctx-size 262144").  These are
    #: appended verbatim after the agent's own --host/--port/--model/--alias
    #: flags so a manual launch's tuning survives a model switch.  Space-
    #: separated string; override with AGENT_LLAMA_EXTRA_ARGS.  Empty = none.
    llama_extra_args: str = field(
        default_factory=lambda: os.environ.get("AGENT_LLAMA_EXTRA_ARGS", "")
    )
    #: OpenRouter hosted gateway (OpenAI-compatible, native tool calling).
    #: When AGENT_LLM_PROVIDER=openrouter (or a model is prefixed openrouter/)
    #: the agent talks to OpenRouter over the standard /v1/chat/completions
    #: protocol instead of LM Studio / opencode / llama.cpp.  Override the base
    #: URL with OPENROUTER_API_URL (e.g. a proxy); the key resolves from
    #: OPENROUTER_API_KEY first, then the secure store.
    openrouter_api_url: str = field(
        default_factory=lambda: os.environ.get(
            "OPENROUTER_API_URL", DEFAULT_OPENROUTER_API_BASE
        )
    )
    openrouter_api_key: str = field(
        default_factory=lambda: (
            os.environ.get("OPENROUTER_API_KEY", "")
            or _store_secret("OPENROUTER_API_KEY")
        )
    )
    #: Default OpenRouter model (persisted model choice in model.json wins).
    #: The owner only uses the FREE tier, so the default is a free model; the
    #: user overrides it with `model openrouter/<vendor>/<model>` or the
    #: AGENT_OPENROUTER_MODEL env var.  (Free models carry a ``:free`` suffix —
    #: `model list` only shows free models by default.)
    openrouter_model: str = field(
        default_factory=lambda: os.environ.get(
            "AGENT_OPENROUTER_MODEL", DEFAULT_OPENROUTER_MODEL
        )
    )
    #: AMD Lemonade local server (OpenAI-compatible) — runs LLMs on the Ryzen
    #: AI NPU (XDNA) or iGPU.  When ``AGENT_LLM_PROVIDER=lemonade`` (or a model
    #: is namespaced ``lemonade/…``) the agent talks to it over the standard
    #: /v1/chat/completions protocol.  Override the base URL with
    #: ``LEMONADE_API_URL`` (Lemonade's default port varies by release).
    lemonade_api_url: str = field(
        default_factory=lambda: os.environ.get(
            "LEMONADE_API_URL", DEFAULT_LEMONADE_API_BASE
        )
    )
    #: Optional default Lemonade/NPU model (bare id, e.g. ``qwen3.5-4b-FLM``).
    #: Used only when the user switches to the lemonade provider without naming
    #: a model; the live catalog is preferred over this.  Override with
    #: ``AGENT_LEMONADE_MODEL``.
    lemonade_model: str = field(
        default_factory=lambda: os.environ.get("AGENT_LEMONADE_MODEL", "")
    )
    #: Magnitude local inference server (OpenAI-compatible) — an agent-first
    #: server over the same unified memory the NPU/iGPU share.  When
    #: ``AGENT_LLM_PROVIDER=magnitude`` (or a model is namespaced
    #: ``magnitude/…``) the agent talks to it over /chat/completions.  Override
    #: the base URL with ``MAGNITUDE_API_URL``.
    magnitude_api_url: str = field(
        default_factory=lambda: os.environ.get(
            "MAGNITUDE_API_URL", DEFAULT_MAGNITUDE_API_BASE
        )
    )
    #: Optional default Magnitude model (bare id, e.g.
    #: ``local:qwen4-35b-a3b-q8_0:0d7649e60240``).  Used only when the user
    #: switches to the magnitude provider without naming a model; the live
    #: catalog is preferred.  Override with ``AGENT_MAGNITUDE_MODEL``.
    magnitude_model: str = field(
        default_factory=lambda: os.environ.get("AGENT_MAGNITUDE_MODEL", "")
    )
    #: Default opencode-zen FREE model used for catalog listing / probing
    #: (keyless tier — no API key needed).  NO specific model is hardcoded (a
    #: machine/account may not have it); when unset we construct the keyless
    #: catalog probe with a generic zen-prefixed placeholder.  Override with
    #: AGENT_ZEN_FREE_DEFAULT.
    #:
    #: CAVEAT — the free tier is a dead end for third-party harnesses.  Its
    #: quota is ACCOUNT-wide (every ``-free`` model returns the same 429
    #: ``FreeUsageLimitError`` at the same moment), and the tier is gated to the
    #: OpenCode app, so it does not recover for us on retry.  Prefer a keyed
    #: provider (``opencode-go/...``) or a local model (LM Studio / llama);
    #: treat zen as an opt-in for OpenCode Go subscribers only.  The provider
    #: remembers an observed exhaustion in ``llm/quota_guard.py`` so a dead tier
    #: costs 0 s per turn instead of a retry cascade.
    zen_free_default: str = field(
        default_factory=lambda: os.environ.get("AGENT_ZEN_FREE_DEFAULT", "")
    )
    #: Ordered fallback models for the opencode-zen FREE tier, tried in order
    #: when the user's chosen free model is temporarily unavailable on the
    #: backend.  Comma-separated; override with AGENT_ZEN_FREE_FALLBACKS.  When
    #: unset the live catalog is discovered at retry time (no hardcoded list).
    zen_free_fallbacks: tuple[str, ...] = field(
        default_factory=lambda: _parse_zen_fallbacks(
            os.environ.get("AGENT_ZEN_FREE_FALLBACKS")
        )
    )
    #: File-size threshold (KB) above which .py files get an AST-based
    #: definition summary instead of full content when read via the NLP
    #: ``read`` tool.  Set via ``USE_CONTEXT_AST_STRATEGY`` (default 50).
    #: Unset or 0 disables the strategy (all files sent as-is).
    context_ast_strategy_kb: int = field(
        default_factory=lambda: int(os.environ.get("USE_CONTEXT_AST_STRATEGY", "50"))
    )
    #: Jev decision engine — a DEDICATED small model used ONLY for typed
    #: probabilistic micro-decisions (yesno/choice/score), never as the
    #: agent's main model.  ``jev_model`` defaults to the catalog
    #: ``_defaults.jev_model`` (env ``AGENT_JEV_MODEL``); ``jev_provider`` is
    #: an optional explicit provider, otherwise routing is inferred from the
    #: model name (the ``gemma`` prefix routes to LM Studio).
    jev_model: str = field(
        default_factory=lambda: os.environ.get("AGENT_JEV_MODEL") or DEFAULT_JEV_MODEL
    )
    jev_provider: str = field(
        default_factory=lambda: os.environ.get("AGENT_JEV_PROVIDER", "").strip().lower()
    )
    #: Number of independent samples per Jev vote (self-consistency).
    jev_samples: int = field(
        default_factory=lambda: _parse_int(os.environ.get("AGENT_JEV_SAMPLES"), 5)
    )
    #: Sampling temperature for Jev branches (>0 gives vote diversity).
    jev_temperature: float = field(
        default_factory=lambda: _parse_float(
            os.environ.get("AGENT_JEV_TEMPERATURE"), 0.7
        )
    )
    #: Output cap per Jev sample.  An upper bound: a non-thinking model (the
    #: default ``qwen2.5-coder-1.5b-instruct``) stops right after the verdict
    #: token, while a thinking model (e.g. ``google/gemma-4-e4b``) needs enough
    #: room to finish its reasoning before emitting the token — at 8 it is
    #: truncated mid-thought and the sample abstains.  512 covers both.
    jev_max_tokens: int = field(
        default_factory=lambda: _parse_int(os.environ.get("AGENT_JEV_MAX_TOKENS"), 512)
    )
    #: Per-sample socket timeout (seconds) for the Jev model.
    jev_timeout: float = field(
        default_factory=lambda: _parse_float(os.environ.get("AGENT_JEV_TIMEOUT"), 60.0)
    )
    #: Stream the forced-synthesis final answer token-by-token instead of
    #: blocking silently (plan #9).  OFF by default: streaming is a display
    #: optimisation, so an existing run must stay byte-identical unless the
    #: user opts in (same contract as the other display settings).  Ignored on
    #: a provider whose ``chat_stream`` prints nothing — see
    #: :func:`agent_core.llm.provider.provider_supports_streaming`.
    stream_final_answer: bool = field(
        default_factory=lambda: _parse_bool(
            os.environ.get("AGENT_STREAM_FINAL_ANSWER"), False
        )
    )
    #: Grade below which a finished plan raises a dashboard alert
    #: (Token-efficiency self-evaluation, Phase 3 t2).  The plan-finish
    #: evaluator records the score gauge only when the grade is under this
    #: threshold, so ``/api/alerts`` fires on bad plans and stays silent on
    #: good ones.  Set to 0.0 to disable the alert entirely.
    plan_grade_alert_threshold: float = field(
        default_factory=lambda: _parse_float(
            os.environ.get("AGENT_PLAN_GRADE_ALERT_THRESHOLD"), 0.5
        )
    )

    def __post_init__(self) -> None:
        # Enforce the invariant on every construction (not just at the two
        # load entry points) so misconfigured settings fail fast everywhere.
        _validate_settings(self)


_LLM_PROVIDERS = (
    "lmstudio",
    "opencode",
    "llama",
    "openrouter",
    "lemonade",
    "magnitude",
)

#: Special chain keyword: resolves at build time to the cheapest paid
#: ``opencode-go/<id>`` model from the price table (see
#: :func:`agent_core.llm.pricing.cheapest_opencode_go_model`).  Lets a user
#: express "fail over to whatever is currently the cheapest cloud model"
#: without naming a model.  Accepted in ``llm_providers`` / ``AGENT_LLM_PROVIDERS``.
_CHEAPEST_CLOUD_KEYWORD = "cheapest-cloud"


def _chain_entry_provider(entry: str) -> str:
    """Resolve a chain entry's provider part.

    Maps the ``cheapest-cloud`` keyword to ``opencode`` (its resolved tier),
    so validation and the active-provider derivation treat a ``cheapest-cloud``
    lead entry exactly like an ``opencode`` lead entry.
    """
    part = entry.split(":", 1)[0].strip()
    return "opencode" if part == _CHEAPEST_CLOUD_KEYWORD else part


def _parse_provider_chain(raw: str | tuple[str, ...] | None) -> tuple[str, ...]:
    """Parse a provider list into a clean ordered tuple.

    Accepts either a comma-separated string (env vars) or a pre-parsed tuple
    (the catalog default chain).  Strips whitespace, lowercases each entry,
    and drops empties so ``"lmstudio, opencode"`` and ``"lmstudio,,opencode,"``
    both yield ``("lmstudio", "opencode")``.  Falls back to ``("lmstudio",)``
    when the input is empty/None.  Validation against :data:`_LLM_PROVIDERS`
    happens later in :func:`_validate_settings`.
    """
    if not raw:
        return ("lmstudio",)
    parts = raw if isinstance(raw, tuple) else raw.split(",")
    cleaned = tuple(part.strip().lower() for part in parts if part.strip())
    return cleaned or ("lmstudio",)


def _parse_zen_fallbacks(raw: str | None) -> tuple[str, ...]:
    """Parse a comma-separated opencode-zen FREE fallback list.

    Strips whitespace and drops empties so ``"opencode-zen/hy3-free,
    opencode-zen/laguna-s-2.1-free"`` yields a clean ordered tuple.  Returns
    an empty tuple when the input is empty/None — no model is assumed to
    exist; the retry path discovers the live catalog instead.
    """
    if not raw:
        return ()
    cleaned = tuple(part.strip() for part in raw.split(",") if part.strip())
    return cleaned


def _store_secret(name: str) -> str:
    """Secure-store lookup (OS keyring / encrypted file) without env fallback.

    Used as the last tier in secret resolution: env var -> .env -> store
    (plan OPS item 4).  Never raises — settings load must not break.
    """
    try:
        from agent_core.security.secrets import get_secret

        return get_secret(name, "")
    except Exception as exc:  # noqa: BLE001
        logger.debug("Secret store lookup failed for %s: %s", name, exc)
        return ""


def _persisted_jev_model() -> str:
    """Jev model persisted by ``model jev <name>`` (model.json ``jev_model``).

    Sits between the env/.env tier and the catalog default, so a one-time
    ``model jev`` choice survives restarts without hand-editing .env.  Never
    raises — settings load must not break.
    """
    try:
        return str(load_model_json().get("jev_model") or "")
    except Exception as exc:  # noqa: BLE001
        logger.debug("Persisted Jev model lookup failed: %s", exc)
        return ""


def _validate_settings(settings: AgentSettings) -> None:
    """Validate the given settings and raise ConfigurationError if invalid."""

    if not isinstance(settings.workspace_root, Path):
        raise ConfigurationError(
            f"workspace_root must be a Path instance, "
            f"got {type(settings.workspace_root).__name__}"
        )

    if not settings.workspace_root.exists():
        raise ConfigurationError(
            f"Workspace root does not exist: {settings.workspace_root}"
        )

    if settings.max_concurrent_tools <= 0:
        raise ConfigurationError("max_concurrent_tools must be positive")

    if settings.jev_provider and settings.jev_provider not in _LLM_PROVIDERS:
        raise ConfigurationError(
            "jev_provider must be one of "
            f"{', '.join(_LLM_PROVIDERS)} or empty (inferred from the model), "
            f"got '{settings.jev_provider}'"
        )

    if settings.jev_samples <= 0:
        raise ConfigurationError("jev_samples must be positive")

    if settings.jev_max_tokens <= 0:
        raise ConfigurationError("jev_max_tokens must be positive")

    if settings.jev_timeout <= 0:
        raise ConfigurationError("jev_timeout must be positive")

    if settings.llm_provider not in _LLM_PROVIDERS:
        raise ConfigurationError(
            f"llm_provider must be one of {', '.join(_LLM_PROVIDERS)}, "
            f"got '{settings.llm_provider}'"
        )

    invalid_providers = tuple(
        _chain_entry_provider(p)
        for p in settings.llm_providers
        if _chain_entry_provider(p) not in _LLM_PROVIDERS
    )
    if invalid_providers:
        raise ConfigurationError(
            f"llm_providers must contain only {', '.join(_LLM_PROVIDERS)} "
            f"(optionally 'provider:model' per entry; '{_CHEAPEST_CLOUD_KEYWORD}' "
            f"is also allowed), "
            f"got {', '.join(settings.llm_providers)} "
            f"(invalid: {', '.join(invalid_providers)})"
        )

    # The single-provider setting must match the first entry in the chain (the
    # provider part of a possible 'provider:model' entry) so the "active"
    # provider and the failover order agree.  The ``cheapest-cloud`` keyword
    # resolves to ``opencode`` (its resolved tier).
    if settings.llm_providers:
        first_provider = _chain_entry_provider(settings.llm_providers[0])
        if settings.llm_provider != first_provider:
            raise ConfigurationError(
                f"llm_provider ('{settings.llm_provider}') must match the first "
                f"entry of llm_providers ({settings.llm_providers[0]})"
            )


def _load_env_file(env_path: Path | None = None) -> dict[str, str]:
    """Load environment variables from a .env file into a dictionary."""
    env_vars: dict[str, str] = {}

    if env_path is None:
        search_dir = Path.cwd()
        while True:
            candidate = search_dir / ".env"
            if candidate.is_file():
                env_path = candidate
                break
            parent = search_dir.parent
            if parent == search_dir:
                break
            search_dir = parent

    if env_path and env_path.is_file():
        try:
            with open(env_path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line or line.startswith("#"):
                        continue
                    if "=" in line:
                        key, _, value = line.partition("=")
                        key = key.strip()
                        value = value.strip().strip("\"'")
                        if key:
                            env_vars[key] = value
        except OSError as exc:
            logger.warning("Failed to read .env file %s: %s", env_path, exc)

    return env_vars


def _parse_int(value: str | None, default: int) -> int:
    """Safely parse an integer from a string."""
    if value is None:
        return default
    try:
        return int(value.strip())
    except ValueError:
        logger.warning("Invalid integer value '%s', using default %d", value, default)
        return default


def _parse_float(value: str | None, default: float) -> float:
    """Safely parse a float from a string."""
    if value is None:
        return default
    try:
        return float(value.strip())
    except ValueError:
        logger.warning("Invalid float value '%s', using default %f", value, default)
        return default


def _parse_bool(value: str | None, default: bool = False) -> bool:
    """Safely parse a boolean from a string.

    Accepts the usual spellings (1/0, true/false, yes/no, on/off).  Anything
    else — including ``None`` — falls back to *default* rather than raising, so
    a typo in an env var can never stop the agent from starting.
    """
    if value is None:
        return default
    normalised = value.strip().lower()
    if normalised in ("1", "true", "yes", "on"):
        return True
    if normalised in ("0", "false", "no", "off"):
        return False
    return default


def _parse_display_mode(
    value: str | None, default: AgentDisplayMode = AgentDisplayMode.VERBOSE
) -> AgentDisplayMode:
    """Safely parse the display mode from a string."""
    if value is None:
        return default
    try:
        return AgentDisplayMode(value.strip().lower())
    except ValueError:
        logger.warning(
            "Invalid AGENT_DISPLAY_MODE '%s', using default %s", value, default.value
        )
        return default


def load_agent_settings(env_path: Path | None = None) -> AgentSettings:
    """Load agent settings from environment variables with type-safe defaults.

    Environment variable mapping:
        AGENT_WORKSPACE_ROOT -> workspace_root (Path)
        AGENT_LLM_API_URL -> llm_api_url (str)
        AGENT_MAX_CONCURRENT_TOOLS -> max_concurrent_tools (int)
        AGENT_SEARCH_COMMAND_TIMEOUT_SEC -> search_command_timeout_sec (float)
        AGENT_COMPILATION_CHECK_TIMEOUT_SEC -> compilation_check_timeout_sec (float)
        AGENT_DISPLAY_MODE -> display_mode
        (AgentDisplayMode: verbose|normal|clean|quiet|intent, default verbose)
        AGENT_INTENT_CALLS -> intent_show_calls (bool, default false)
        (print a [tool] line per call inside the INTENT transcript)
        AGENT_STREAM_FINAL_ANSWER -> stream_final_answer (bool, default false)
    """
    env_vars = _load_env_file(env_path)

    merged: dict[str, str] = {**env_vars}
    for key in (
        "AGENT_WORKSPACE_ROOT",
        "AGENT_LLM_API_URL",
        "AGENT_MAX_CONCURRENT_TOOLS",
        "AGENT_SEARCH_COMMAND_TIMEOUT_SEC",
        "AGENT_COMPILATION_CHECK_TIMEOUT_SEC",
    ):
        if key in os.environ:
            merged[key] = os.environ[key]

    # AGENT_DISPLAY_MODE may also live in the .env file (merged already covers it).
    display_mode_raw = os.environ.get("AGENT_DISPLAY_MODE") or env_vars.get(
        "AGENT_DISPLAY_MODE"
    )
    # Same .env-or-process-env resolution for the INTENT per-call toggle.
    intent_calls_raw = os.environ.get("AGENT_INTENT_CALLS") or env_vars.get(
        "AGENT_INTENT_CALLS"
    )

    workspace_root_str = merged.get("AGENT_WORKSPACE_ROOT")
    # One resolver for the whole process: this used to be a bare
    # ``Path.cwd()`` fallback that nothing read, so ``AGENT_WORKSPACE_ROOT``
    # was a documented setting with no effect on where tools actually ran.
    from agent_core.workspace import resolve_workspace

    workspace_root = Path(resolve_workspace(workspace_root_str))

    # The failover chain drives the active provider: its first entry IS the
    # active provider, so llm_provider is derived from it (never diverges).
    # AGENT_LLM_PROVIDERS wins; otherwise fall back to the single-provider
    # AGENT_LLM_PROVIDER setting; finally the default cloud-first / local-
    # fallback chain (decision #013 variant) — loaded from
    # model_catalog.json ``_defaults.llm_chain`` (no model names in code).
    # Per-entry "provider:model" overrides let the same provider appear
    # twice in different modes (zen vs go).
    raw_chain = (
        os.environ.get("AGENT_LLM_PROVIDERS")
        or env_vars.get("AGENT_LLM_PROVIDERS")
        or os.environ.get("AGENT_LLM_PROVIDER")
        or env_vars.get("AGENT_LLM_PROVIDER")
        or DEFAULT_LLM_CHAIN
    )
    llm_providers = _parse_provider_chain(raw_chain)
    llm_provider = _chain_entry_provider(llm_providers[0])

    settings = AgentSettings(
        workspace_root=workspace_root,
        llm_api_url=merged.get("AGENT_LLM_API_URL") or lmstudio_base_url(),
        max_concurrent_tools=_parse_int(merged.get("AGENT_MAX_CONCURRENT_TOOLS"), 5),
        search_command_timeout_sec=_parse_float(
            merged.get("AGENT_SEARCH_COMMAND_TIMEOUT_SEC"),
            SEARCH_COMMAND_TIMEOUT,
        ),
        compilation_check_timeout_sec=_parse_float(
            merged.get("AGENT_COMPILATION_CHECK_TIMEOUT_SEC"),
            COMPILATION_CHECK_TIMEOUT,
        ),
        display_mode=_parse_display_mode(display_mode_raw, AgentDisplayMode.VERBOSE),
        intent_show_calls=_parse_bool(intent_calls_raw, False),
        llm_provider=llm_provider,
        llm_providers=llm_providers,
        opencode_server_url=(
            os.environ.get("OPENCODE_SERVER_URL")
            or env_vars.get("OPENCODE_SERVER_URL")
            or DEFAULT_OPENCODE_SERVER_URL
        ),
        opencode_password=(
            os.environ.get("OPENCODE_SERVER_PASSWORD")
            or env_vars.get("OPENCODE_SERVER_PASSWORD")
            or _store_secret("OPENCODE_SERVER_PASSWORD")
        ),
        opencode_model=(
            os.environ.get("AGENT_OPENCODE_MODEL")
            or env_vars.get("AGENT_OPENCODE_MODEL")
            or DEFAULT_OPENCODE_MODEL
        ),
        opencode_api_url=(
            os.environ.get("OPENCODE_API_URL")
            or env_vars.get("OPENCODE_API_URL")
            or DEFAULT_OPENCODE_API_BASE
        ),
        opencode_api_key=(
            os.environ.get("OPENCODE_API_KEY")
            or env_vars.get("OPENCODE_API_KEY")
            or _store_secret("OPENCODE_API_KEY")
        ),
        llama_base_url=(
            os.environ.get("AGENT_LLAMA_URL")
            or env_vars.get("AGENT_LLAMA_URL")
            or DEFAULT_LLAMA_BASE_URL
        ),
        llama_extra_args=(
            os.environ.get("AGENT_LLAMA_EXTRA_ARGS")
            or env_vars.get("AGENT_LLAMA_EXTRA_ARGS")
            or ""
        ),
        openrouter_api_url=(
            os.environ.get("OPENROUTER_API_URL")
            or env_vars.get("OPENROUTER_API_URL")
            or DEFAULT_OPENROUTER_API_BASE
        ),
        openrouter_api_key=(
            os.environ.get("OPENROUTER_API_KEY")
            or env_vars.get("OPENROUTER_API_KEY")
            or _store_secret("OPENROUTER_API_KEY")
        ),
        openrouter_model=(
            os.environ.get("AGENT_OPENROUTER_MODEL")
            or env_vars.get("AGENT_OPENROUTER_MODEL")
            or DEFAULT_OPENROUTER_MODEL
        ),
        lemonade_api_url=(
            os.environ.get("LEMONADE_API_URL")
            or env_vars.get("LEMONADE_API_URL")
            or DEFAULT_LEMONADE_API_BASE
        ),
        lemonade_model=(
            os.environ.get("AGENT_LEMONADE_MODEL")
            or env_vars.get("AGENT_LEMONADE_MODEL")
            or ""
        ),
        magnitude_api_url=(
            os.environ.get("MAGNITUDE_API_URL")
            or env_vars.get("MAGNITUDE_API_URL")
            or DEFAULT_MAGNITUDE_API_BASE
        ),
        magnitude_model=(
            os.environ.get("AGENT_MAGNITUDE_MODEL")
            or env_vars.get("AGENT_MAGNITUDE_MODEL")
            or ""
        ),
        failover_strategy=(
            os.environ.get("AGENT_FAILOVER_STRATEGY", "ordered").strip().lower()
        ),
        jev_model=(
            os.environ.get("AGENT_JEV_MODEL")
            or env_vars.get("AGENT_JEV_MODEL")
            or _persisted_jev_model()
            or DEFAULT_JEV_MODEL
        ),
        jev_provider=(
            os.environ.get("AGENT_JEV_PROVIDER")
            or env_vars.get("AGENT_JEV_PROVIDER")
            or ""
        )
        .strip()
        .lower(),
        jev_samples=_parse_int(
            os.environ.get("AGENT_JEV_SAMPLES") or env_vars.get("AGENT_JEV_SAMPLES"),
            5,
        ),
        jev_temperature=_parse_float(
            os.environ.get("AGENT_JEV_TEMPERATURE")
            or env_vars.get("AGENT_JEV_TEMPERATURE"),
            0.7,
        ),
        jev_max_tokens=_parse_int(
            os.environ.get("AGENT_JEV_MAX_TOKENS")
            or env_vars.get("AGENT_JEV_MAX_TOKENS"),
            512,
        ),
        jev_timeout=_parse_float(
            os.environ.get("AGENT_JEV_TIMEOUT") or env_vars.get("AGENT_JEV_TIMEOUT"),
            60.0,
        ),
        stream_final_answer=_parse_bool(
            os.environ.get("AGENT_STREAM_FINAL_ANSWER")
            or env_vars.get("AGENT_STREAM_FINAL_ANSWER"),
            False,
        ),
        plan_grade_alert_threshold=_parse_float(
            os.environ.get("AGENT_PLAN_GRADE_ALERT_THRESHOLD")
            or env_vars.get("AGENT_PLAN_GRADE_ALERT_THRESHOLD"),
            0.5,
        ),
    )

    _validate_settings(settings)
    return settings


DEFAULT_SETTINGS: Final[AgentSettings] = AgentSettings()

try:
    _validate_settings(DEFAULT_SETTINGS)
except ConfigurationError as exc:
    logger.error("Default agent settings validation failed: %s", exc)
    raise


__all__: list[str] = [
    "AgentDisplayMode",
    "AgentSettings",
    "DEFAULT_LMSTUDIO_PORT",
    "DEFAULT_SETTINGS",
    "load_agent_settings",
    "lmstudio_base_url",
    "lmstudio_port",
]
