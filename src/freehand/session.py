"""Sessions on disk, user settings, and the context the first message carries (environment, AGENTS.md).

A session is a runtime directory under $FREEHAND_HOME/sessions/<id>/ with the runtime's usual layout (prompt.md,
config.json, transcript.json, log/, .state/) plus session.json (cwd, created, mode).
"""
from __future__ import annotations

import contextlib
import json
import os
import platform
import re
import subprocess
import threading
import time
import uuid
from functools import lru_cache
from pathlib import Path
from typing import Any, BinaryIO, Callable, Iterator

from freehand import modelmetadata, rewinds, safepath
from freehand.runtime import auth, imagefiles, osutil, providers
from freehand.runtime.agent import DEFAULT_CONFIG, Agent, base_model, supports_persistent

PROMPT = Path(__file__).resolve().parent / "prompt.md"
DEFAULT_MODEL = "gpt-6.1-sol"
DEFAULT_MODELS = {providers.RESPONSES: DEFAULT_MODEL, providers.ANTHROPIC: "claude-opus-5-5", providers.CHAT: None,
                  providers.COPILOT: "auto"}
DEFAULT_CATALOG_URL = "https://models.dev/api.json"
TRASHED_AT = ".trashed-at"
# Appended to the system prompt in web and desktop sessions only, the interfaces that render Markdown images; the
# terminal interface and headless runs keep prompt.md as the paper gives it.
DISPLAY_NOTE = ("\n## Displaying images\n\n"
                "In the web and desktop interfaces, show a local image in your reply with "
                "`![description](path/to/image.png)`.\n"
                "Paths can be absolute or relative to the working directory. Images must be in the working directory, "
                "session directory,\n"
                "or system temporary directory. Adding an image to your transcript lets you inspect it; it does not "
                "display it in your\nreply.\n")
# Appended to the system prompt in interactive sessions only; headless runs use prompt.md unchanged.
INTERACTIVE_NOTE = ("\nThis is an interactive session with a person. A reply without a tool call ends your turn and is "
                    "shown to them; their next message continues the session.\n")
USER_SETTINGS = ("model", "reasoning_effort", "api_base", "auth", "api_key_env", "bash_timeout_s", "request_extra",
                 "shell_environment_policy", "retry_budget_s", "max_retry_after_s", "request_max_retries",
                 "stream_max_retries", "unbounded_connection_retries", "stream_idle_timeout_ms", "compaction",
                 "progress_updates", "request_user_input", "next_question", "send_reasoning", "image_max_bytes",
                 "context_window", "max_output_tokens", "model_options", "service_tier",
                 "cache_keepalive_s", "cache_keepalive_max")
RETRY_BUDGET_S = None
PROVIDER_SETTINGS = ("model", "api_base", "auth", "api_key_env", "request_extra", "context_window",
                     "max_output_tokens", "image_max_bytes", "model_options", "service_tier")
INSTRUCTION_FALLBACKS = ["CLAUDE.md"]          # setting `instruction_fallbacks`: read when a directory has no AGENTS.md
# Context windows reported by GET /v1/models on the ChatGPT plan, 2026-10-11; the cache in models.json is preferred.
# Built-in service presets for `freehand login <service>` (label, provider, api_key_env, api_base, default_model).
SERVICES: dict[str, dict[str, Any]] = {
    "openai": {"label": "OpenAI", "provider": providers.RESPONSES, "api_key_env": "OPENAI_API_KEY"},
    "anthropic": {"label": "Anthropic", "provider": providers.ANTHROPIC, "api_key_env": "ANTHROPIC_API_KEY"},
    "openrouter": {"label": "OpenRouter", "provider": providers.CHAT, "api_key_env": "OPENROUTER_API_KEY",
                   "api_base": "https://openrouter.ai/api/v1", "model": "anthropic/claude-opus-5.5"},
    "aimlapi": {"label": "AI/ML API", "provider": providers.CHAT, "api_key_env": "AIMLAPI_API_KEY",
                "api_base": "https://api.aimlapi.com/v1", "model": "anthropic/claude-opus-5.5"},
    "gemini": {"label": "Google Gemini", "provider": providers.CHAT, "api_key_env": "GEMINI_API_KEY",
               "api_base": "https://generativelanguage.googleapis.com/v1beta/openai",
               "model": "gemini-4-neon"},
    "deepseek": {"label": "DeepSeek", "provider": providers.CHAT, "api_key_env": "DEEPSEEK_API_KEY",
                 "api_base": "https://api.deepseek.com/v1", "model": "deepseek-v4-pro"},
    "kimi": {"label": "Moonshot Kimi", "provider": providers.CHAT, "api_key_env": "MOONSHOT_API_KEY",
             "api_base": "https://api.moonshot.ai/v1", "model": "kimi-k3.1-pro"},
    "kimi-cn": {"label": "Moonshot Kimi (CN)", "provider": providers.CHAT, "api_key_env": "MOONSHOT_API_KEY",
                "api_base": "https://api.moonshot.cn/v1", "model": "kimi-k3.1-pro"},
    "qwen": {"label": "Alibaba Qwen", "provider": providers.CHAT, "api_key_env": "DASHSCOPE_API_KEY",
             "api_base": "https://dashscope-intl.aliyuncs.com/compatible-mode/v1", "model": "qwen3.8-max"},
    "qwen-cn": {"label": "Alibaba Qwen (CN)", "provider": providers.CHAT, "api_key_env": "DASHSCOPE_API_KEY",
                "api_base": "https://dashscope.aliyuncs.com/compatible-mode/v1", "model": "qwen3.8-max"},
    "zai": {"label": "Z.ai GLM", "provider": providers.CHAT, "api_key_env": "ZAI_API_KEY",
            "api_base": "https://api.z.ai/api/paas/v4", "model": "glm-5.3"},
    "zhipu": {"label": "Zhipu GLM (CN)", "provider": providers.CHAT, "api_key_env": "ZHIPU_API_KEY",
              "api_base": "https://open.bigmodel.cn/api/paas/v4", "model": "glm-5.3"},
    "minimax": {"label": "MiniMax", "provider": providers.CHAT, "api_key_env": "MINIMAX_API_KEY",
                "api_base": "https://api.minimax.io/v1", "model": "MiniMax-M3"},
    "minimax-cn": {"label": "MiniMax (CN)", "provider": providers.CHAT, "api_key_env": "MINIMAX_API_KEY",
                   "api_base": "https://api.minimax.cn/v1", "model": "MiniMax-M3"},
    "xai": {"label": "xAI", "provider": providers.CHAT, "api_key_env": "XAI_API_KEY",
            "api_base": "https://api.x.ai/v1", "model": "grok-4.7"},
    "groq": {"label": "Groq", "provider": providers.CHAT, "api_key_env": "GROQ_API_KEY",
             "api_base": "https://api.groq.com/openai/v1", "model": "openai/gpt-oss-120b"},
    "mistral": {"label": "Mistral", "provider": providers.CHAT, "api_key_env": "MISTRAL_API_KEY",
                "api_base": "https://api.mistral.ai/v1", "model": "mistral-large-4"},
    # A Bedrock API key is sent as the Anthropic SDK's key or a bearer token; both routes have no GET /models, and
    # which models an account may call depends on the account and its region, so the model is only a starting point.
    "bedrock": {"label": "Amazon Bedrock", "provider": providers.ANTHROPIC, "api_key_env": "AWS_BEARER_TOKEN_BEDROCK",
                "api_base": "https://bedrock-runtime.{region}.amazonaws.com/anthropic", "region": "us-east-1",
                "model": "global.anthropic.claude-opus-5-5"},
    "bedrock-openai": {"label": "Bedrock (OpenAI API)", "provider": providers.CHAT,
                       "api_key_env": "AWS_BEARER_TOKEN_BEDROCK",
                       "api_base": "https://bedrock-runtime.{region}.amazonaws.com/openai/v1", "region": "us-east-1",
                       "model": "openai.gpt-oss-120b-1:0"},
    # Azure names a model by the deployment the person made of it, so the model is asked for ("deployment") and the
    # preset's is only the name offered first. Each key variable is the one its vendor's own SDK reads.
    "azure": {"label": "Azure OpenAI", "provider": providers.RESPONSES, "api_key_env": "AZURE_OPENAI_API_KEY",
              "api_base": "https://{resource}.openai.azure.com/openai/v1", "model": DEFAULT_MODEL, "deployment": True},
    "azure-claude": {"label": "Azure Foundry Claude", "provider": providers.ANTHROPIC,
                     "api_key_env": "ANTHROPIC_FOUNDRY_API_KEY",
                     "api_base": "https://{resource}.services.ai.azure.com/anthropic", "model": "claude-opus-5-5",
                     "deployment": True},
    # Vertex AI signs requests with the person's Google Cloud sign-in instead of a key (auth "google"), in their
    # project; the global location, which Google recommends for its newest models, so the project is all that is asked
    "vertex": {"label": "Google Vertex AI", "provider": providers.CHAT, "auth": "google",
               "api_base": "https://aiplatform.googleapis.com/v1/projects/{project}/locations/global/endpoints/openapi",
               "model": "google/gemini-4-neon"},
    "vertex-claude": {"label": "Vertex AI Claude", "provider": providers.ANTHROPIC, "auth": "google",
                      "api_base": "https://aiplatform.googleapis.com/v1/projects/{project}/locations/global",
                      "model": "claude-opus-5-5"},
}
# What a preset's address leaves open ("{region}"), filled in at sign-in: the pattern a value must match, so that no
# value can move the address to another host, and how one is described.
PLACES = {"region": (re.compile(r"[a-z]{2}(?:-[a-z]+)+-\d{1,2}"), "a region name like us-east-1"),
          "resource": (re.compile(r"[a-z0-9](?:[a-z0-9-]{0,62}[a-z0-9])?"), "a resource name like my-resource"),
          "project": (re.compile(r"[a-z][a-z0-9-]{4,28}[a-z0-9]"), "a Google Cloud project ID like my-project")}
# Context windows reported by GET /v1/models on the ChatGPT plan, 2026-10-11; the cache in models.json is preferred.
CONTEXT_WINDOWS = {"gpt-6.2-astra": 1050000, "gpt-6.2-sol": 1050000, "gpt-6.1-terra": 1050000,
                   "gpt-6.1-sol": 500000, "gpt-6-astra": 272000, "gpt-6-sol": 272000, "gpt-6-luna": 272000,
                   "gpt-5.6-sol": 272000, "gpt-5.6-terra": 272000, "gpt-5.6-luna": 272000,
                   # Anthropic documented model context windows, 2026-11
                   "claude-fable-5-2": 1000000, "claude-fable-5-1": 1000000, "claude-fable-5": 1000000,
                   "claude-mythos-5-2": 1000000,
                   "claude-opus-5-5": 1000000,
                   "claude-opus-5": 1000000, "claude-opus-4-8": 1000000, "claude-opus-4-7": 1000000,
                   "claude-opus-4-6": 1000000, "claude-sonnet-4-6": 1000000, "claude-sonnet-5-5": 1000000,
                   "claude-sonnet-5": 1000000, "claude-haiku-5-5": 1000000, "claude-haiku-4-5": 200000,
                   "claude-sonnet-4-5": 200000, "claude-opus-4-5": 200000,
                   # Mainstream third-party models when GET /models omits a context window.
                   "gemini-4-neon": 1048576, "gemini-4-hydrogen": 1048576, "gemini-4-carbon": 1048576,
                   "gemini-4-argon": 1048576, "gemini-3.8-flash": 1048576, "gemini-3.1-pro-preview": 1048576,
                   "gemini-2.5-pro": 1048576, "gemini-2.5-flash": 1048576,
                   "deepseek-v4-pro": 1048576, "deepseek-v4.1-flash": 1048576, "deepseek-v4-flash": 1048576,
                   "deepseek-chat": 128000, "deepseek-reasoner": 128000,
                   "kimi-k3.1-pro": 1048576, "kimi-k3": 1048576, "kimi-k2.7-code": 262144, "kimi-k2.6": 262144,
                   "qwen4-max": 1000000, "qwen3.8-max": 1000000, "qwen3.8-flash": 1000000,
                   "glm-5.3": 1048576, "glm-5.3-flash": 1048576, "glm-5": 200000, "glm-4.7": 200000,
                   "MiniMax-M3": 1000000, "MiniMax-M3.1-Flash": 1048576, "minimax-m3": 1000000,
                   "minimax-m3.1-flash": 1048576, "mistral-large-4": 1048576, "mistral-large-4-0": 1048576,
                   "devstral-2512": 262144, "gpt-oss-120b": 131072,
                   "grok-4.7": 500000, "grok-4.6": 500000, "grok-4.5": 500000, "grok-4": 256000}
MODELS_TTL_S = 24 * 3600


def sessions_dir() -> Path:
    return auth.home() / "sessions"


class SettingsError(ValueError):
    """config.json is there but cannot be used; the message says where and why."""


def settings_path() -> Path:
    return auth.home() / "config.json"


def read_settings() -> dict[str, Any]:
    """The person's settings; {} when there is no file. A file that is not a JSON object raises SettingsError, so
    that nothing goes on as if the settings were the defaults (and nothing writes over what is in the file)."""
    path = settings_path()
    try:
        text = osutil.read_text(path)
    except FileNotFoundError:
        return {}
    except (OSError, UnicodeDecodeError) as exc:
        raise SettingsError(f"{path} cannot be read ({exc}).") from None
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise SettingsError(f"{path} is not valid JSON (line {exc.lineno}, column {exc.colno}: {exc.msg}). Fix it, or "
                            "move the file away to start from the defaults.") from None
    if not isinstance(data, dict):
        raise SettingsError(f"{path} must hold a JSON object ({{...}}), not {type(data).__name__}. Fix it, or move "
                            "the file away to start from the defaults.")
    from freehand.runtime.compaction import validate
    try:
        validate(data.get("compaction"))
    except ValueError as exc:
        raise SettingsError(f"{path}: {exc}") from None
    return data


def load_settings() -> dict[str, Any]:
    """The settings, or {} when the file cannot be used: the command line refuses to start with such a file
    (cli.main), so this only happens when it breaks while a session is open."""
    try:
        return read_settings()
    except SettingsError:
        return {}


CONVERSATION_DEFAULTS = {"progress_updates": True, "request_user_input": True, "next_question": False}


def apply_conversation_settings(agent: Agent) -> bool:
    """Overlay preferences between interactive turns without rewriting any session's config.json."""
    try:
        settings = read_settings()
    except SettingsError:
        return False  # Keep the last good choices while the user repairs the file.
    changes = {}
    for key, default in CONVERSATION_DEFAULTS.items():
        value = settings.get(key, default)
        if type(value) is bool and agent.cfg.get(key) is not value:
            changes[key] = value
    agent.cfg.update(changes)
    if "progress_updates" in changes or "request_user_input" in changes:
        agent.load_prompt()
    return bool(changes)


def gateway() -> dict[str, Any] | None:
    """The "gateway" setting: one service that serves GPT through the Responses API and Claude through the Messages
    API with one key (such as LiteLLM), e.g. {"api_base": "http://127.0.0.1:4000/v1", "api_key_env": "..."}.
    With it, the model's name picks the API, for new sessions and for /model."""
    gw = load_settings().get("gateway")
    return gw if isinstance(gw, dict) and gw.get("api_base") else None


def validate_model_providers(rules: Any) -> None:
    if not isinstance(rules, dict) or not all(
        isinstance(pattern, str) and 0 < len(pattern) <= 1000 and pattern.strip() == pattern
        and "*" not in pattern[:-1] and provider in (providers.RESPONSES, providers.CHAT, providers.ANTHROPIC)
        for pattern, provider in rules.items()
    ):
        raise SettingsError("gateway.model_providers must map model IDs or prefixes ending in * to "
                            "openai-responses, openai-chat or anthropic.")


# A gateway can prefix a model with a deployment name. Match whole family names, including versions like Qwen3.
_GATEWAY_CHAT_FAMILY = re.compile(
    r"(?:^|[-._])(?:deepseek|kimi|moonshot|qwen|qwq|glm|chatglm|minimax|grok|gpt-oss|llama|gemma|phi|"
    r"mistral|mixtral|codestral|devstral|ministral|pixtral)(?=$|[-._:]|[0-9])", re.I)


def gateway_provider(model: str, gw: dict[str, Any]) -> str:
    """Match the picker ID before account pinning. JSON key order must not decide between overlapping prefixes."""
    rules = gw.get("model_providers", {})
    validate_model_providers(rules)
    if model in rules:
        return rules[model]
    prefixes = (key for key in rules if key.endswith("*") and model.startswith(key[:-1]))
    match = max(prefixes, key=len, default=None)
    if match is not None:
        return rules[match]
    # Keep the original Claude and Gemini routes. For other families ignore the namespace and pinned account.
    if "claude-" in model.lower():
        return providers.ANTHROPIC
    slug = model.split("@", 1)[0].rsplit("/", 1)[-1]
    if "gemini-" in model.lower() or _GATEWAY_CHAT_FAMILY.search(slug):
        return providers.CHAT
    return providers.RESPONSES


def gateway_route(model: str, gw: dict[str, Any]) -> dict[str, Any]:
    """Keep the gateway key and account pins across protocols. The Anthropic SDK adds /v1 itself."""
    provider = gateway_provider(model, gw)
    base = str(gw["api_base"]).rstrip("/")
    if provider == providers.ANTHROPIC:
        base = gw.get("anthropic_api_base") or base.removesuffix("/v1")
    return {"provider": provider, "api_base": base, "api_key_env": gw.get("api_key_env"),
            "auth": "api_key", "accounts": gw.get("accounts")}


@contextlib.contextmanager
def _settings_lock() -> Iterator[None]:
    """Serialize config.json / models.json read-modify-write across concurrent CLI and Web processes."""
    home = auth.home()
    home.mkdir(parents=True, exist_ok=True)
    with open(home / "config.lock", "a+") as f:
        osutil.lock(f)
        try:
            yield
        finally:
            osutil.unlock(f)


def _atomic_write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex[:6]}.tmp")
    tmp.write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    osutil.replace(tmp, path)


def write_settings(data: dict[str, Any]) -> None:
    """Through a temporary file, so that an interrupted write leaves the old settings."""
    _atomic_write_json(settings_path(), data)


CONNECTION_SETTINGS = ("provider", "gateway", "reasoning_effort", *PROVIDER_SETTINGS)


def sync_connection(data: dict[str, Any]) -> None:
    """Keep the active profile in step with older CLI and Advanced settings writers."""
    cid = data.get("active_connection")
    profiles = data.get("connections", {})
    if cid and isinstance(profiles, dict) and isinstance(profiles.get(cid), dict):
        profiles[cid]["config"] = {k: data[k] for k in CONNECTION_SETTINGS if k in data}


def synced_efforts() -> dict[str, dict[str, str]]:
    """The levels a catalog sync stored, validated once per version of the catalog."""
    return models_cache().get("efforts", {})


def model_efforts(config: dict[str, Any], model: str | None = None, *,
                  synced: dict[str, dict[str, str]] | None = None) -> list[str]:
    """The reasoning efforts to offer for *model* (default: the config's) at the config's service: those the service
    publishes, [] when it cannot be set, and every level but "none" when nothing is known (a gateway, say).
    *synced* is synced_efforts() read beforehand."""
    name = str(model if model is not None else config.get("model") or "")
    cached = synced_efforts() if synced is None else synced
    found = modelmetadata.efforts([cached, modelmetadata.bundled_efforts()], config.get("api_base"), name)
    levels = list(modelmetadata.DEFAULT_EFFORTS) if found is None else found
    if supports_persistent({**config, "model": name}):
        return [*levels, "persistent"]
    return levels


def fit_effort(effort: Any, efforts: list[str]) -> Any:
    """The offered level nearest to *effort*, a higher one on a tie; thinking is never turned off in its place."""
    if not efforts or effort in efforts:
        return effort
    levels = modelmetadata.LEVELS
    at = levels.index(effort) if effort in levels else levels.index(DEFAULT_CONFIG["reasoning_effort"])
    # A long-running mode is never a nearby level of fixed effort.
    choices = [e for e in efforts if e not in ("none", "persistent")]
    if not choices:
        return "none" if "none" in efforts else effort
    return min(choices, key=lambda e: (abs(levels.index(e) - at), -levels.index(e)))


def model_changes(config: dict[str, Any], model: str) -> dict[str, Any]:
    """Only explicitly configured per-model options override connection defaults. An effort the model does not take
    becomes the nearest one it does."""
    # Copilot auto is a router, not the unrelated model named "auto" in a shared catalog.
    routed = config.get("provider") == providers.COPILOT and model == "auto"
    options = config.get("model_options") or {}
    if not options:
        window = (config.get("model_defaults") or {}).get("context_window")
        changed: dict[str, Any] = {"context_window": window or (None if routed else context_window(model))}
    else:
        defaults = config.get("model_defaults") or {}
        changed = {k: defaults.get(k) for k in ("context_window", "max_output_tokens", "image_max_bytes",
                                                "request_extra", "service_tier")}
        changed["reasoning_effort"] = defaults.get("reasoning_effort", DEFAULT_CONFIG["reasoning_effort"])
        changed.update({k: v for k, v in (options.get(model) or {}).items() if v is not None})
        if not routed and not changed.get("context_window"):
            changed["context_window"] = context_window(model)
    effort = changed.get("reasoning_effort", config.get("reasoning_effort"))
    # A deliberate model switch can refit the effort. Reopening the same configuration must not
    # silently downgrade Persistent if the connection no longer supports it.
    if effort == "persistent" and model == config.get("model"):
        return changed
    fitted = fit_effort(effort, model_efforts({**config, **changed}, model))
    if fitted != effort:
        changed["reasoning_effort"] = fitted
    return changed


def apply_run_overrides(config: dict[str, Any], overrides: dict[str, Any]) -> None:
    """Apply --model and --effort to a resumed session's config for this run. A new model brings its own context
    window and output limits, as /model and a new session give it, so the context meter and compaction follow the
    model in use rather than the one the session was saved with."""
    if not overrides:
        return
    model = overrides.get("model")
    # Repeating the saved model is not a model switch; keep the session's saved settings (such as explicit effort).
    if model and str(model) != config.get("model"):
        config.update(model_changes({**config, **overrides}, str(model)))
    # Only inherited settings should be fitted to the model, not an explicit --effort.
    config.update(overrides)


def save_setting(key: str, value: Any) -> None:
    """Set one key. Raises SettingsError rather than replace a file it could not read."""
    with _settings_lock():
        data = read_settings()
        data[key] = value
        sync_connection(data)
        write_settings(data)


def additional_directories(project: Path, settings: dict[str, Any] | None = None) -> list[Path]:
    """Folders the person added for file completion in this project, including any now missing."""
    saved = (load_settings() if settings is None else settings).get("additional_directories")
    paths = saved.get(str(project.resolve())) if isinstance(saved, dict) else None
    if not isinstance(paths, list):
        return []
    return list(dict.fromkeys(Path(p) for p in paths if isinstance(p, str) and Path(p).is_absolute()))


def local_path(raw: str) -> Path:
    """Expand only the current user's home, without looking up other accounts."""
    if not raw.startswith("~"):
        return Path(raw)
    if raw != "~" and not raw.startswith(("~/", "~" + os.sep)):
        raise ValueError("Use ~ for only your own home directory, or give an explicit path.")
    return Path(str(Path.home()) + raw[1:])


def set_additional_directory(project: Path, cwd: Path, raw: str, *, remove: bool = False) -> list[Path]:
    """Change the person's file picker without loading configuration from the added folder."""
    raw = raw.strip()
    if len(raw) >= 2 and raw[0] == raw[-1] and raw[0] in "\"'":
        raw = raw[1:-1]
    if not raw:
        raise ValueError("Which folder?")
    try:
        path = Path(os.path.abspath(cwd / local_path(raw)))
    except (OSError, RuntimeError, ValueError) as exc:
        raise ValueError(f"Cannot resolve {raw}: {exc}") from None
    try:
        target = path.resolve()
        if not remove and not target.is_dir():
            raise ValueError(f"{target} is not a folder.")
    except (OSError, RuntimeError) as exc:
        if not remove:
            raise ValueError(f"Cannot resolve {raw}: {exc}") from None
        target = path
    if not remove and target == project.resolve():
        raise ValueError("That is already the project folder.")
    with _settings_lock():
        data = read_settings()
        saved = data.get("additional_directories")
        saved = dict(saved) if isinstance(saved, dict) else {}
        paths = additional_directories(project, data)
        if remove:
            # A saved folder may now be a link to another entry. Prefer the exact saved path.
            entry = path if path in paths else target
            if entry in paths:
                paths.remove(entry)
        elif target not in paths:
            paths.append(target)
        key = str(project.resolve())
        if paths:
            saved[key] = [str(p) for p in paths]
        else:
            saved.pop(key, None)
        data["additional_directories"] = saved
        write_settings(data)
    return paths


def file_search_roots(cwd: Path, project: Path | None) -> list[Path]:
    roots = [cwd]
    for path in additional_directories(project) if project is not None else []:
        try:
            # A deleted folder or one replaced with a symlink should not silently point the picker elsewhere.
            if path not in roots and path.is_dir() and path.resolve() == path:
                roots.append(path)
        except (OSError, RuntimeError, ValueError):
            pass
    return roots


def save_session_setting(config: dict[str, Any], key: str, value: Any) -> None:
    """A model selected in an older connection must not overwrite a different new-session default."""
    with _settings_lock():
        data = read_settings()
        if data.get("active_connection") and config.get("connection_id") != data["active_connection"]:
            return
        if config.get("gateway") != data.get("gateway"):
            return
        if not config.get("gateway"):
            from freehand.connections import identity
            if identity(config) != identity(data):
                return
        data[key] = value
        sync_connection(data)
        write_settings(data)


def service_places(service: str) -> dict[str, str]:
    """What *service*'s address leaves open, each with the value offered first: a region or a project from the
    setting the vendor's own tools read, else the preset's; nothing for a resource, whose name only the person
    knows."""
    preset = SERVICES.get(service) or {}
    places = {}
    for place in re.findall(r"\{(\w+)\}", str(preset.get("api_base") or "")):
        names = {"region": ("AWS_REGION", "AWS_DEFAULT_REGION"),
                 "project": ("GOOGLE_CLOUD_PROJECT", "CLOUDSDK_CORE_PROJECT", "GCLOUD_PROJECT")}.get(place, ())
        value = next((os.environ[name].strip() for name in names
                      if PLACES[place][0].fullmatch(os.environ.get(name, "").strip())), "")
        places[place] = value or str(preset.get(place) or "")
    return places


def place_problem(place: str, value: str) -> str | None:
    """What is wrong with *value* for an address's *place*, in words for the person; None when nothing is."""
    pattern, what = PLACES[place]
    if not value:
        return f"Enter {what}."
    return None if pattern.fullmatch(value) else f"{value!r} is not {what}."


def service_settings(service: str, places: dict[str, str] | None = None, model: str | None = None) -> dict[str, Any]:
    """What a key service sets besides its provider: its address (with *places* filled in), the variable its key is
    saved under and its model (*model*, an Azure deployment's name, else the preset's). Nothing for the two whose
    provider is the service. ValueError when a place is missing or malformed."""
    preset = SERVICES.get(service) or {}
    if not preset.get("api_base"):
        return {}
    base = str(preset["api_base"])
    for place, offered in service_places(service).items():
        value = str((places or {}).get(place) or offered).strip()
        problem = place_problem(place, value)
        if problem:
            raise ValueError(problem)
        base = base.replace("{" + place + "}", value)
    return {"api_base": base, **{k: preset[k] for k in ("api_key_env", "model", "auth") if k in preset},
            **({"model": model} if model else {})}


def service_of(provider: str, api_base: str) -> str | None:
    """The preset an address belongs to, in whichever region it names; None for an address of the person's own."""
    base = str(api_base or "").rstrip("/")
    for name, spec in SERVICES.items():
        own = str(spec.get("api_base") or providers.get(spec["provider"]).api_base).rstrip("/")
        pattern = re.escape(own)
        for place, (allowed, _) in PLACES.items():
            pattern = pattern.replace(re.escape("{" + place + "}"), allowed.pattern)
        if spec["provider"] == provider and re.fullmatch(pattern, base):
            return name
    return None


def set_default_provider(name: str, extra: dict[str, Any] | None = None) -> list[str]:
    """Make *name* the provider of new sessions (with optional preset keys like api_base / api_key_env / model).
    Prior connections are retained as profiles; removed active keys are returned for the CLI notice."""
    from freehand import connections
    with _settings_lock():
        data = read_settings()
        updated, dropped = connections.switch_provider(data, name, extra or {})
        write_settings(updated)
        return dropped


def credentials_problem(cfg: dict[str, Any]) -> str | None:
    """Why a session with this config has nothing to sign its requests with, in words for the person. None when it
    has, and for any service but the two public ones: a gateway or a local server may need no key at all."""
    name = str(cfg.get("provider") or providers.RESPONSES)
    prov = providers.get(name)
    if name == providers.COPILOT:
        from freehand.runtime import copilot
        if not copilot.available():
            return copilot.install_hint()
        return None if copilot.ready() else "Not signed in with GitHub Copilot. Run `freehand login copilot`."
    mode = str(cfg.get("auth") or "auto")
    env = str(providers.key_env(cfg, prov) or "")
    if mode == "google":
        return auth.google_problem()
    if mode == "none" or name == providers.CHAT:
        return None
    if str(cfg.get("api_base") or prov.api_base).rstrip("/") != prov.api_base.rstrip("/"):
        return None
    if name == providers.RESPONSES and mode in ("auto", "chatgpt") and auth.Store().has_login():
        return None                         # (only OpenAI's own address gets the sign-in: agent.plan_signs)
    if mode in ("auto", "api_key") and providers.api_key(env):
        return None
    # A custom setting is user input, not necessarily a variable name. Show only the documented defaults.
    if name == providers.ANTHROPIC:
        hint = "ANTHROPIC_API_KEY" if env == "ANTHROPIC_API_KEY" else "the configured key variable"
        return (f"No Anthropic API key. Save one with `freehand login anthropic`, or set {hint}.\n"
                "(Claude subscriptions cannot be used; Claude models need an API key.)")
    if mode == "chatgpt":
        return "Not signed in with ChatGPT. Run `freehand login`."
    hint = "OPENAI_API_KEY" if env == "OPENAI_API_KEY" else "the configured key variable"
    return ("Not signed in. One of these sets Freehand up:\n"
            "  freehand login             sign in with ChatGPT (uses your Plus or Pro plan)\n"
            f"  freehand login openai      save an OpenAI API key (or set {hint})\n"
            "  freehand login anthropic   save an Anthropic API key and use Claude models")


def _read_models(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(osutil.read_text(path))
        return data if isinstance(data, dict) else {}
    except (FileNotFoundError, ValueError):
        return {}


_models_lock = threading.Lock()


@lru_cache(maxsize=1)
def _models_at(path: Path, stamp: tuple[int, ...]) -> dict[str, Any]:
    data = _read_models(path)
    if "efforts" in data:
        data["efforts"] = modelmetadata.clean_efforts(data["efforts"])
    return data


def models_cache() -> dict[str, Any]:
    """Read-only snapshot. Writers read their own copy under the settings lock, never editing this one."""
    path = auth.home() / "models.json"
    # Creation, history and the live greeting all need the same multi-megabyte catalog. Serialize cache
    # misses too: a sidebar refresh can be reading it at the same time as a new conversation.
    with _models_lock:
        stamp = _stamp(path)
        return _models_at(path, stamp) if stamp is not None else {}


def refresh_models(token: str, api_base: str, provider: str = providers.RESPONSES,
                   timeout: float = 60) -> list[dict[str, Any]]:
    """Fetch the model list with its metadata (context windows) and cache it in $FREEHAND_HOME/models.json."""
    if provider == providers.ANTHROPIC:
        with providers.anthropic_client(token, api_base, max_retries=0, timeout=timeout) as client:
            # One page is enough for discovery; iterating the SDK pager can issue unbounded requests.
            models = [{"slug": m.id, "display_name": m.display_name, "context_window": m.max_input_tokens,
                       "visibility": "list"} for m in client.models.list(limit=1000).data]
    else:
        data = auth.get_json(f"{api_base.rstrip('/')}/models", token, timeout=timeout)
        models = data.get("models") or [
            {"slug": m.get("id"), "display_name": m.get("name") or m.get("display_name"),
             "context_window": (m.get("context_window") or m.get("context_length") or m.get("max_model_len")
                                or m.get("input_token_limit") or (m.get("top_provider") or {}).get("context_length"))}
            for m in data.get("data") or [] if isinstance(m, dict)
        ]
    with _settings_lock():
        previous = _read_models(auth.home() / "models.json")
        known = previous.get("models") or {}               # one cache for every provider: keep the others' entries
        for m in models:
            if not m.get("slug"):
                continue
            prev = known.get(m["slug"]) if isinstance(known.get(m["slug"]), dict) else {}
            merged = {**prev, **{k: m.get(k) for k in ("display_name", "context_window", "visibility",
                                                       "input_modalities") if m.get(k) is not None}}
            known[m["slug"]] = merged
        cache = {"fetched": time.time(), "models": known}
        for key in ("efforts", "catalog_synced", "catalog_tried"):   # of the catalog, not of a service's list
            if previous.get(key):
                cache[key] = previous[key]
        _atomic_write_json(auth.home() / "models.json", cache)
    return models


def _catalog_price(cost: Any, tiers: bool = True) -> dict[str, Any] | None:
    if not (isinstance(cost, dict) and isinstance(cost.get("input"), (int, float))
            and isinstance(cost.get("output"), (int, float))):
        return None
    inp = float(cost["input"]) / 1e6
    read, write = cost.get("cache_read"), cost.get("cache_write")
    price: dict[str, Any] = {"input": inp, "cached_input": float(read) / 1e6 if isinstance(read, (int, float)) else 0.0,
                             "cache_write": float(write) / 1e6 if isinstance(write, (int, float)) else inp,
                             "output": float(cost["output"]) / 1e6}
    # A request over a context size is billed at another rate throughout, as the built-in table has it ("long").
    steps = [t for t in cost.get("tiers") or [] if isinstance(t, dict) and isinstance(t.get("tier"), dict)
             and t["tier"].get("type") == "context" and isinstance(t["tier"].get("size"), int)]
    long = _catalog_price(steps[0], tiers=False) if tiers and len(steps) == 1 else None
    if long:
        price.update(long=long, long_above=steps[0]["tier"]["size"])
    return price


def catalog_prices(raw: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """One price for each model name in the catalog. Hundreds of providers list the same name, resellers at prices
    of their own, so the last one read is not the answer: the maker's own listing is (the provider that the entry's
    `canonical_model_id` names), and where the maker lists no such name, the price most providers ask."""
    offers: dict[str, list[tuple[bool, str]]] = {}
    for pid, prov in raw.items():
        models = prov.get("models") if isinstance(prov, dict) else None
        for slug, info in (models.items() if isinstance(models, dict) else ()):
            price = _catalog_price(info.get("cost")) if isinstance(info, dict) else None
            if not price:
                continue
            maker = str(info.get("canonical_model_id") or "").partition("/")[0] == str(pid)
            for key in dict.fromkeys((str(slug), str(slug).rsplit("/", 1)[-1])):
                offers.setdefault(key, []).append((maker, json.dumps(price, sort_keys=True)))
    prices = {}
    for key, found in offers.items():
        asked = [price for maker, price in found if maker] or [price for _, price in found]
        prices[key] = json.loads(max(dict.fromkeys(asked), key=asked.count))   # the first of those asked most
    return prices


def sync_catalog(url: str | None = None, timeout: float = 15.0) -> int:
    """Sync model context windows and per-token pricing from an external JSON catalog (default: models.dev/api.json)
    into models.json, including output limits and capabilities. Returns the number of updated model entries;
    returns 0 if catalog sync is disabled."""
    settings = load_settings()
    target = url if url is not None else settings.get("model_catalog_url", DEFAULT_CATALOG_URL)
    if not target:
        return 0
    raw = auth.get_json(str(target), timeout=timeout)
    if not isinstance(raw, dict):
        return 0
    updates: dict[str, dict[str, Any]] = modelmetadata.build(raw)
    efforts = modelmetadata.build_efforts(raw)
    for prov in raw.values():
        models = prov.get("models") if isinstance(prov, dict) else None
        if not isinstance(models, dict):
            continue
        for slug, info in models.items():
            if isinstance(info, dict) and info.get("name"):
                for key in dict.fromkeys((str(slug), str(slug).rsplit("/", 1)[-1])):
                    updates.setdefault(key, {})["display_name"] = str(info["name"])
    for key, price in catalog_prices(raw).items():
        updates.setdefault(key, {})["pricing"] = price
    if not updates:
        return 0
    with _settings_lock():
        cache = _read_models(auth.home() / "models.json")
        known = cache.get("models") if isinstance(cache.get("models"), dict) else {}
        for slug, entry in updates.items():
            prev = known.get(slug) if isinstance(known.get(slug), dict) else {}
            known[slug] = {**prev, **entry}
        # "fetched" is when a service last listed its models: the catalog does not stand in for that list.
        kept = {"fetched": cache["fetched"]} if cache.get("fetched") else {}
        _atomic_write_json(auth.home() / "models.json", {**kept, "catalog_synced": time.time(), "models": known,
                                                          "efforts": efforts or cache.get("efforts") or {}})
    return len(updates)


CATALOG_TTL_S = 24 * 3600                            # prices and windows of new models arrive within a day
CATALOG_RETRY_S = 3600                               # offline or blocked: not asked again at every start
CATALOG_AUTO = True                                  # off in tests: nothing there may reach the network
_catalog_lock = threading.Lock()
_catalog_job: threading.Thread | None = None


def catalog_due() -> bool:
    """Whether the catalog is to be read again: it is set (`model_catalog_url` null turns it off), the copy is a
    day old, and the last attempt that failed is an hour ago."""
    if not load_settings().get("model_catalog_url", DEFAULT_CATALOG_URL):
        return False
    cache, now = models_cache(), time.time()

    def since(key: str) -> float:
        return now - float(cache.get(key) or 0) if isinstance(cache.get(key), (int, float)) else now

    return since("catalog_synced") > CATALOG_TTL_S and since("catalog_tried") > CATALOG_RETRY_S


def sync_catalog_later() -> threading.Thread | None:
    """Sync the catalog in the background where it is due, so that a model newer than this release has its price
    and context window without `freehand models --sync`. It never holds up a start, and a failure is silent:
    the built-in table and the last copy stay in use."""
    global _catalog_job
    with _catalog_lock:
        if not CATALOG_AUTO or (_catalog_job and _catalog_job.is_alive()) or not catalog_due():
            return None

        def work() -> None:
            try:
                done = sync_catalog(timeout=10)
            except Exception:  # noqa: BLE001  (offline, blocked or not JSON)
                done = 0
            if not done:
                try:
                    with _settings_lock():
                        _atomic_write_json(auth.home() / "models.json",
                                           {**models_cache(), "catalog_tried": time.time()})
                except OSError:
                    pass

        _catalog_job = threading.Thread(target=work, name="freehand-catalog", daemon=True)
        _catalog_job.start()
        return _catalog_job


def models_stale() -> bool:
    return time.time() - float(models_cache().get("fetched") or 0) > MODELS_TTL_S


def context_window(model: str, *, cache: dict[str, Any] | None = None) -> int | None:
    known = (models_cache().get("models") or {}) if cache is None else cache
    cached = modelmetadata.clean(known.get(model))
    bm = base_model(model)
    return (cached.get("context_window") or CONTEXT_WINDOWS.get(model)
            or CONTEXT_WINDOWS.get(bm) or CONTEXT_WINDOWS.get(bm.lower())
            or modelmetadata.lookup(model).get("context_window") or modelmetadata.lookup(bm).get("context_window"))


def model_metadata(model: str, *, cache: dict[str, Any] | None = None) -> dict[str, Any]:
    known = (models_cache().get("models") or {}) if cache is None else cache
    metadata = modelmetadata.lookup(model) or modelmetadata.lookup(base_model(model))
    metadata.update(modelmetadata.clean(known.get(model)))
    window = context_window(model, cache=known)
    if window:
        metadata["context_window"] = window
    return modelmetadata.clean(metadata)


def new_config(cwd: Path, *, interactive: bool, overrides: dict[str, Any] | None = None,
               settings: dict[str, Any] | None = None) -> dict[str, Any]:
    """The config.json a session started in *cwd* now would get: the settings, the gateway's route, the overrides."""
    if settings is None:
        settings = load_settings()
    gw = settings.get("gateway")
    gw = gw if isinstance(gw, dict) and gw.get("api_base") else None
    if (overrides or {}).get("provider"):
        gw = None
    route = None
    if gw:
        model = str((overrides or {}).get("model") or settings.get("model") or DEFAULT_MODEL)
        route = {"model": model, **gateway_route(model, gw)}
    name = ((route or {}).get("provider") or (overrides or {}).get("provider")
            or settings.get("provider") or providers.RESPONSES)
    prov = providers.get(name)
    config: dict[str, Any] = {"provider": name, "model": DEFAULT_MODELS.get(name),
                              "reasoning_effort": DEFAULT_CONFIG["reasoning_effort"], "workdir": str(cwd),
                              "auth": "auto",
                              "api_key_env": None, "retry_budget_s": RETRY_BUDGET_S}
    if prov.api_base:
        config["api_base"] = prov.api_base
    same = bool(route) or (settings.get("provider") or providers.RESPONSES) == name
    config.update({k: v for k, v in settings.items() if k in USER_SETTINGS and (same or k not in PROVIDER_SETTINGS)})
    config.update(route or {})
    if interactive:
        config.update(max_turns=None, reasoning_summary="auto")   # no turn cap: the person can interrupt any time
        # Someone is watching: tell them what is happening unless they said no. Headless runs keep the runtime's off.
        config.setdefault("progress_updates", True)
    config["gateway"] = gw
    config["connection_id"] = settings.get("active_connection") or "current"
    config["model_defaults"] = {k: (overrides or {}).get(k, config.get(k)) for k in
                                ("reasoning_effort", "context_window", "max_output_tokens", "image_max_bytes",
                                 "request_extra", "service_tier")}
    model = str((overrides or {}).get("model") or config.get("model") or "")
    config.update(model_changes(config, model))
    config.update(overrides or {})
    if "context_window" not in config:              # setdefault would read the model catalogue to offer a value
        config["context_window"] = context_window(str(config["model"])) if config.get("model") else None
    if config.get("reasoning_effort") != "persistent":
        config["reasoning_effort"] = fit_effort(config.get("reasoning_effort"), model_efforts(config))
    # Last, once the address is settled: the provider's own key only goes to the provider's own address.
    config["api_key_env"] = providers.key_env(config, providers.get(config.get("provider")))
    return config


def create(cwd: Path | None, *, interactive: bool, overrides: dict[str, Any] | None = None,
           project: bool = True, worktree: dict[str, Any] | None = None, web: bool = False,
           config: dict[str, Any] | None = None) -> Path:
    sid = time.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:6]
    d = sessions_dir() / sid
    d.mkdir(parents=True)
    if cwd is None:
        project = False
        # Outside the session: trashing its conversation must not remove files a branch still works on.
        cwd = (auth.home() / "workspaces" / sid).resolve()
        cwd.mkdir(parents=True)
    prompt = PROMPT.read_text(encoding="utf-8")
    prompt += DISPLAY_NOTE if web else ""
    (d / "prompt.md").write_text(prompt + (INTERACTIVE_NOTE if interactive else ""), encoding="utf-8", newline="\n")
    if config is None:
        config = new_config(cwd, interactive=interactive, overrides=overrides)
    else:
        config = dict(config, workdir=str(cwd))  # the worktree or scratch folder now exists
    # Decided once, when the session starts: a folder the person has not said they trust keeps its AGENTS.md and
    # project skills out of the context, wherever the session was started from.
    # a worktree of a project (its own branch and folder) is trusted as the project's main folder is
    trusted_in = Path(worktree["project"]) if worktree else cwd
    config.setdefault("project_instructions", trust(trusted_in) is True if project else False)
    if not project:
        config.update(workdir=str(cwd), project_instructions=False)
    (d / "config.json").write_text(json.dumps(config, indent=1) + "\n", encoding="utf-8")
    info = {"id": sid, "cwd": str(cwd), "project": str(cwd) if project else None,
            "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "interactive": interactive}
    if worktree and project:
        info.update(project=str(worktree["project"]), worktree={k: str(worktree.get(k) or "")
                                                                 for k in ("branch", "base")})
    (d / "session.json").write_text(json.dumps(info, indent=1) + "\n", encoding="utf-8")
    return d


def project_path(info: dict[str, Any]) -> str | None:
    """The selected folder, not the working directory; older sessions were always started in a project."""
    return info.get("project", info.get("cwd"))


def _header(d: Path) -> dict[str, Any]:
    try:
        data = json.loads(osutil.read_text((d / "session.json")))
    except (FileNotFoundError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def info(d: Path, *, include: Callable[[dict[str, Any]], bool] | None = None) -> dict[str, Any]:
    data = _header(d)
    return _details(d, data) if data and (not include or include(data)) else {}


def _details(d: Path, data: dict[str, Any]) -> dict[str, Any]:
    try:
        meta = json.loads(osutil.read_text((d / ".state" / "meta.json")))
    except (FileNotFoundError, ValueError):
        meta = {}
    if not isinstance(meta, dict):
        meta = {}
    data["turns"] = meta.get("turn", 0)
    data["updated"] = (d / ".state" / "meta.json").stat().st_mtime if meta else (d / "session.json").stat().st_mtime
    # when the person last sent a message: what lists are ordered by, so a session does not move while it works
    try:
        records = json.loads(osutil.read_text((d / "messages.json")))
        data["asked"] = float(records[-1]["time"]) if records else 0.0
        data["has_messages"] = bool(records)
    except (FileNotFoundError, ValueError, KeyError, TypeError, IndexError):
        data["asked"], data["has_messages"] = 0.0, False
    data["asked"] = data["asked"] or data["updated"]
    data["title"] = data.get("title") or first_user_text(d)
    data["path"] = d
    data["meta"] = meta
    return data


def _transcript_items(d: Path) -> list[dict[str, Any]]:
    """Read transcript.json whether wrapped in {"items": [...]} or edited as a bare list."""
    try:
        data = json.loads(osutil.read_text((d / "transcript.json")))
    except (FileNotFoundError, ValueError, OSError):
        return []
    items = data.get("items") if isinstance(data, dict) else data
    if not isinstance(items, list):
        return []
    return [it for it in items if isinstance(it, dict)]


def first_user_text(d: Path) -> str:
    """The person's first words in the session, without the context block that precedes them."""
    for it in _transcript_items(d):
        if it.get("role") == "user":
            content = it.get("content") or []
            # Chat Completions keeps a message without images as a bare string, the other APIs as a list of parts
            if isinstance(content, str):
                text = content
            elif isinstance(content, list):
                text = "".join(c["text"] for c in content if isinstance(c, dict) and isinstance(c.get("text"), str))
            else:
                text = ""
            text = text.rsplit("</context>", 1)[-1].strip()
            return clip_title(text.splitlines()[0]) if text else ""
    return ""


def clip_title(line: str, limit: int = 80) -> str:
    """A first line too long to be a title, ended at a word with an ellipsis: cut mid-word, it reads as a fault."""
    if len(line) <= limit:
        return line
    cut = line[:limit - 1]
    space = cut.rfind(" ")
    if space > limit // 2:                            # text without spaces (Chinese, a path) is cut where it is
        cut = cut[:space]
    return cut.rstrip(" ,;:-") + "…"


def all_sessions() -> list[dict[str, Any]]:
    """Every session the person has sent a message in, or that has run a model call; the one they wrote to last
    first."""
    root = sessions_dir()
    if not root.is_dir():
        return []
    found = [info(d) for d in root.iterdir() if d.is_dir() and (d / "session.json").exists()]
    return sorted((s for s in found if s.get("turns") or s.get("has_messages")), key=lambda s: s["asked"],
                  reverse=True)


def _stamp(path: Path) -> tuple[int, int, int, int] | None:
    try:
        st = path.stat()
    except FileNotFoundError:
        return None
    # A rename can replace a file even within one tick of the filesystem clock.
    return st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns


class _SidebarEntry:
    def __init__(self, d: Path, stamp: tuple[int, ...]) -> None:
        self.stamp = stamp
        self.header = _header(d)
        self.files: tuple[Any, ...] = ()
        self.summary: dict[str, Any] = {}

    def read(self, d: Path) -> dict[str, Any]:
        files = (_stamp(d / ".state" / "meta.json"), _stamp(d / "messages.json"),
                 None if self.header.get("title") else _stamp(d / "transcript.json"))
        if files != self.files:
            summary = _details(d, self.header.copy())
            # Activity needs progress from other windows, but not the full run metadata.
            meta = summary.pop("meta")
            summary["progress"] = {k: meta[k] for k in ("status", "model_calls", "bash_calls") if k in meta}
            self.summary, self.files = summary, files
        return self.summary


class SidebarIndex:
    """Per server. Check files even on a hit: another window, the CLI or trash can change them outside the hub."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._entries: dict[Path, _SidebarEntry] = {}

    def read(self, include: Callable[[dict[str, Any]], bool]) -> list[dict[str, Any]]:
        root = sessions_dir()
        found = []
        with self._lock:              # share cold reads without holding the hub's controller lock
            entries = {}
            if not root.is_dir():
                self._entries.clear()
                return []
            with os.scandir(root) as dirs:
                paths = [Path(item.path) for item in dirs if item.is_dir()]
            for d in paths:
                stamp = _stamp(d / "session.json")
                if not stamp:
                    continue
                entry = self._entries.get(d)
                if not entry or entry.stamp != stamp:
                    entry = _SidebarEntry(d, stamp)
                entries[d] = entry
                if not include(entry.header):
                    continue
                try:
                    s = entry.read(d)
                except FileNotFoundError:        # moved to trash during this scan
                    continue
                if s.get("turns") or s.get("has_messages"):
                    found.append(s)
            self._entries = entries
        return found


def matching_sessions(prefix: str) -> list[Path]:
    root = sessions_dir()
    return [d for d in root.iterdir() if d.is_dir() and d.name.startswith(prefix)] if root.is_dir() else []


def find(prefix: str) -> Path | None:
    matches = matching_sessions(prefix)
    return matches[0] if len(matches) == 1 else None


def copy_journal(src: Path, new: Path) -> None:
    """*src*'s journal into *new*, whole lines only and written in one step: another process may be appending to
    it, and a trailing line caught mid-write would otherwise join the next record written here onto itself."""
    try:
        data = (src / "log" / "journal.jsonl").read_bytes()
    except FileNotFoundError:
        return
    end = data.rfind(b"\n") + 1                    # a line without its newline is one still being written
    if not end:
        return
    target = new / "log" / "journal.jsonl"
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f".{target.name}.{os.getpid()}.{uuid.uuid4().hex[:6]}.tmp")
    tmp.write_bytes(data[:end])
    os.replace(tmp, target)


def fork(d: Path, items: list[dict[str, Any]] | None = None, messages: list[dict[str, Any]] | None = None,
         rewind_users: int | None = None, cwd: Path | None = None) -> Path:
    """A new session holding *d*'s conversation: the transcript (or *items*, the part of it kept), the journal it is
    shown from (with a rewind of every message from number *rewind_users* on), the message records (or *messages*),
    the images, and (when staying in *d*'s directory) the file snapshots; titled "… (branch)". *d* is left as it is,
    and so are the files in the folder: both sessions work on them. When *cwd* differs from *d*'s working directory
    (e.g. a new worktree), config.json's workdir and project trust follow *cwd* and snapshots are not copied."""
    import shutil

    from freehand.runtime.agent import Agent
    if items is None:
        items = _transcript_items(d)
    src = info(d)
    parent_workdir: str | None = None
    try:
        src_cfg = json.loads((d / "config.json").read_text(encoding="utf-8"))
        if isinstance(src_cfg, dict) and isinstance(src_cfg.get("workdir"), str):
            parent_workdir = src_cfg["workdir"]
    except (FileNotFoundError, ValueError, OSError):
        pass
    parent_raw = parent_workdir or src.get("cwd")
    if cwd is None:
        target_cwd = Path(src.get("cwd") or Path.cwd())
        same_cwd = True
    else:
        target_cwd = cwd.resolve()
        same_cwd = parent_raw is not None and Path(parent_raw).resolve() == target_cwd
    new = create(target_cwd, interactive=bool(src.get("interactive", True)),
                 project=True if not same_cwd else (project_path(src) is not None))
    copy_files = ("config.json", "prompt.md", "snapshots.json") if same_cwd else ("config.json", "prompt.md")
    for name in copy_files:
        if (d / name).exists():
            shutil.copy2(d / name, new / name)
    if not same_cwd and (new / "config.json").exists():
        cfg = json.loads((new / "config.json").read_text(encoding="utf-8"))
        if isinstance(cfg, dict):
            cfg["workdir"] = str(target_cwd)
            cfg["project_instructions"] = trust(target_cwd) is True
            _atomic_write_json(new / "config.json", cfg)
    copy_dirs = (("images", imagefiles.DIRECTORY, "snapshots.git") if same_cwd
                 else ("images", imagefiles.DIRECTORY))
    for name in copy_dirs:
        if (d / name).is_dir():
            shutil.copytree(d / name, new / name)
    (new / "log").mkdir(exist_ok=True)
    copy_journal(d, new)
    rewinds.copy(d, new)
    meta = {}
    try:
        loaded_meta = json.loads(osutil.read_text(d / ".state" / "meta.json"))
        if isinstance(loaded_meta, dict):
            meta = loaded_meta
    except (FileNotFoundError, ValueError):
        pass
    if rewind_users is not None:                    # what came after, taken back as a rewind takes it back
        with open(new / "log" / "journal.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps({"ts": round(time.time(), 3), "turn": meta.get("turn", 0), "kind": "rewind",
                                "users": rewind_users}) + "\n")
    if messages is None:
        try:
            messages = json.loads(osutil.read_text((d / "messages.json")))
        except (FileNotFoundError, ValueError):
            messages = []
    if not same_cwd and isinstance(messages, list):
        messages = [{**m, "commit": None} if isinstance(m, dict) else m for m in messages]
    _atomic_write_json(new / "messages.json", messages)
    (new / ".state").mkdir(exist_ok=True)
    meta = {**meta, "status": "idle", "finish_summary": None}
    _atomic_write_json(new / ".state" / "meta.json", meta)
    copy = Agent(new)                               # writes the transcript with its hash and last good copy
    copy.log_to_stderr = False
    copy.start()
    copy.items = list(items)
    copy.save_transcript()
    copy.save_meta()
    title = src.get("title") or "Untitled"
    set_title(new, title if title.endswith("(branch)") else f"{title} (branch)")
    return new


@contextlib.contextmanager
def _file_lock(d: Path, name: str, *, shared: bool = False) -> Iterator[None]:
    if not osutil.can_lock():
        yield
        return
    # Validate the session itself even when Windows keeps the locks outside the directory being moved.
    lock = safepath.check_within(sessions_dir(), d / ".state" / name)
    if osutil.WINDOWS:
        lock = session_lock_path(d)
        if name == "checkpoint.lock":
            lock = lock.with_suffix(".checkpoint.lock")
        lock = safepath.check_within(auth.home(), lock)
        if osutil.is_link(lock):
            raise safepath.OutsideRoot(f"{lock} is a link")
    lock.parent.mkdir(exist_ok=True)
    flags = os.O_CREAT | os.O_RDWR | getattr(os, "O_NOFOLLOW", 0)
    with os.fdopen(os.open(lock, flags, 0o600), "r+") as f:
        try:
            osutil.lock(f, exclusive=not shared, blocking=False)
        except BlockingIOError:
            if name == "checkpoint.lock":
                raise RuntimeError("A file checkpoint or deletion is in progress. Try again shortly.") from None
            raise RuntimeError("the model is working in that session in another Freehand; stop it there "
                               "first") from None
        yield


def checkpointing(d: Path) -> contextlib.AbstractContextManager[None]:
    # Several text turns can finish before their checkpoints. Don't block the next model call.
    return _file_lock(d, "checkpoint.lock", shared=True)


@contextlib.contextmanager
def locked(d: Path) -> Iterator[None]:
    """Keep the session idle, including checkpoint callbacks still writing after a text reply."""
    with _file_lock(d, "session.lock"), _file_lock(d, "checkpoint.lock"):
        yield


def session_lock_path(d: Path) -> Path:
    """The file a turn in session *d* holds locked while it runs (see osutil.session_lock_path)."""
    return osutil.session_lock_path(d, auth.home())


def trash(d: Path) -> Path:
    """Take a session out of every list by moving it to trash/ under Freehand's home (as the web's delete does):
    not deleted, so a mistake can be undone by moving it back. Refused while a turn runs in it elsewhere."""
    with locked(d):
        return _move_to_trash(d)


def _move_to_trash(d: Path) -> Path:
    import shutil
    target = auth.home() / "trash" / d.name
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        target = target.with_name(f"{d.name}-{int(time.time())}")
    # Write the timestamp before the session becomes visible to gc.
    (d / TRASHED_AT).touch()
    shutil.move(str(d), str(target))
    return target


def set_title(d: Path, title: str) -> None:
    path = d / "session.json"
    data = json.loads(osutil.read_text(path))
    data["title"] = title
    _atomic_write_json(path, data)


TITLE_PROMPT = ("You name conversations. Given the start of one, reply with a title for it and nothing else: at most "
                "six words, in the language the person writes in, without quotes, Markdown or a full stop. Do not "
                "call a tool.")


def auto_titles() -> bool:
    return load_settings().get("session_titles", "auto") != "off"


def auto_title(d: Path) -> str | None:
    """Name a session after its first exchange, with one small call to its own model, and keep the name. Nothing is
    done when the person named it already, or when the call fails: the first line of their message stays the name.
    The model of the session never sees this call, and its tokens are not in the session's cost."""
    import tempfile

    from freehand import export
    from freehand.runtime.agent import Agent
    if json.loads(osutil.read_text((d / "session.json"))).get("title"):
        return None
    entries = list(export.timeline(d))
    asked = next((e["text"] for e in entries if e["kind"] == "user" and not e.get("queued")), "").strip()
    said = next((e["text"] for e in entries if e["kind"] == "assistant"), "").strip()
    if not asked:
        return None
    cfg = json.loads(osutil.read_text((d / "config.json")))
    with tempfile.TemporaryDirectory(prefix="freehand-title-") as td:
        h = Path(td) / "title"
        h.mkdir()
        cfg.update({"workdir": td, "reasoning_effort": "low", "max_turns": 1, "status_line": False,
                    "progress_updates": False})
        (h / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
        (h / "prompt.md").write_text(TITLE_PROMPT, encoding="utf-8", newline="\n")
        agent = Agent(h)
        agent.log_to_stderr = False
        try:
            agent.start()
            text = f"The person wrote:\n{asked[:2000]}" + (f"\n\nThe reply began:\n{said[:1000]}" if said else "")
            agent.items = [agent.provider.user([{"type": "input_text", "text": text}])]
            _, calls, reply = agent.provider.digest(agent.call_model(), False)
        except Exception:  # noqa: BLE001  -- a name is a nicety: any failure leaves the session as it was
            return None
    title = clean_title(reply)
    if not title or calls or json.loads(osutil.read_text((d / "session.json"))).get("title"):
        return None                                   # named by the person meanwhile: theirs stays
    set_title(d, title)
    return title


def clean_title(reply: str) -> str:
    line = next((x for x in (reply or "").strip().splitlines() if x.strip()), "")
    for _ in range(2):                                # **Title: "x"**: the wrapping, the label, the wrapping again
        line = line.strip().lstrip("#").strip().strip("*_`\"'“”‘’「」『』").strip()
        line = re.sub(r"^(title|标题)\s*[:：]\s*", "", line, flags=re.I)
    return line.rstrip(".。!！").strip()[:80]


def export_markdown(d: Path, max_output_lines: int = 60) -> str:
    """The conversation after rewinds as Markdown: every message, command, output, patch and context edit,
    including what the model later removed from its own context."""
    s = info(d)
    meta = s.get("meta") or {}
    cfg: dict[str, Any] = {}
    try:
        cfg = json.loads(osutil.read_text((d / "config.json")))
    except (FileNotFoundError, ValueError):
        pass
    out = [f"# {s.get('title') or d.name}", "",
           f"Freehand session `{d.name}` · {s.get('cwd')} · {cfg.get('provider', 'openai-responses')} "
           f"{cfg.get('model')} · started {s.get('created')}", ""]
    fence = "````"
    open_console = False
    from freehand import export
    known = export._known_calls(d)
    for ev in export.after_rewinds(export.journal(d)):
        kind = ev.get("kind")
        if open_console and kind in ("user", "assistant", "tool_call", "transcript_edit", "interrupt"):
            out += [fence, ""]
            open_console = False
        if kind == "user" and not ev.get("context_only"):
            text = export.user_text(str(ev.get("text", "")))
            out += ["## You" + (" (queued while the model worked)" if ev.get("queued") else ""), "", text, ""]
        elif kind == "user":
            out += ["## You (shared)", "", f"{fence}text", str(ev.get("text", "")), fence, ""]
        elif kind == "assistant" and ev.get("text"):
            out += ["## Model", "", str(ev["text"]), ""]
        elif kind == "tool_call":
            args = export._args(str(ev.get("args") or ""), known)
            if ev.get("tool") == "bash":
                out += [f"{fence}console", f"$ {args.get('command', '')}"]
                open_console = True
            elif ev.get("tool") == "apply_patch":
                out += [f"{fence}diff", str(args.get("patch", "")).strip(), fence, ""]
            elif ev.get("tool") == "finish":
                out += [f"**Finished:** {args.get('summary', '')}", ""]
            else:
                out += [f"`{ev.get('tool')}` {json.dumps(args)}", ""]
        elif kind == "tool_result" and ev.get("tool") == "bash":
            if not open_console:
                out += [f"{fence}console"]
            text = ""
            try:
                text = Path(str(ev.get("output"))).read_text(encoding="utf-8", errors="replace").split("\n", 1)[-1]
            except (OSError, ValueError):
                pass
            body = text.rstrip("\n").splitlines()
            if len(body) > max_output_lines:
                body = body[: max_output_lines // 2] + [f"… {len(body) - max_output_lines} lines …"] + body[-max_output_lines // 2:]
            status = "killed (timeout)" if ev.get("killed") else f"exit {ev.get('exit_code')}"
            out += [*body, f"[{status}, {ev.get('duration_s')}s]", fence, ""]
            open_console = False
        elif kind == "transcript_edit" and ev.get("viewed"):
            from freehand.ui import viewed_note
            out += [f"> ◉ The model viewed {viewed_note(ev['viewed'])}", ""]
        elif kind == "transcript_edit":
            who = "You edited" if ev.get("when") == "between turns" else "The model edited"
            from freehand.ui import edit_note
            note = edit_note({**ev, "before": ev.get("items_before"), "after": ev.get("items_after")})
            out += [f"> ↺ {who} the context: {note}", ""]
        elif kind == "interrupt":
            out += ["> ⏹ interrupted", ""]
    if open_console:
        out += [fence, ""]
    m = meta
    if m:
        cached = 100 * m.get("cached_tokens", 0) / m["input_tokens"] if m.get("input_tokens") else 0
        out += ["---", "", f"{m.get('model_calls', 0)} model calls · {m.get('tool_calls', 0)} tool calls · input "
                f"{m.get('input_tokens', 0):,} tokens ({cached:.0f}% cached) · output {m.get('output_tokens', 0):,} · "
                + (f"${m.get('cost_usd', 0):.2f} at API prices" if m.get("cost_known", True) else "cost unknown"), ""]
    return "\n".join(out)


def for_cwd(cwd: Path, interactive_only: bool = True) -> list[dict[str, Any]]:
    """Sessions started in *cwd* (the interactive ones, unless told otherwise), most recently used first."""
    root = sessions_dir()
    if not root.is_dir():
        return []
    found = [info(d) for d in root.iterdir() if d.is_dir()]
    return sorted((s for s in found if s.get("cwd") == str(cwd) and (s.get("turns") or s.get("has_messages"))
                   and (s.get("interactive") or not interactive_only)), key=lambda s: s["asked"], reverse=True)


# ---- context for the first message ------------------------------------------------------------------------------- #
# Git run by Freehand itself in a folder nobody has looked at yet: a repository's own .git/config can name a command
# (core.fsmonitor) that `git ls-files` or `git status` would run, so opening a folder would run code from it.
GIT = ("git", "-c", "core.fsmonitor=false")


def git_root(cwd: Path) -> Path | None:
    try:
        # Git writes paths as UTF-8 whatever the Windows code page is, so that is how they are read.
        out = subprocess.run([*GIT, "rev-parse", "--show-toplevel"], cwd=cwd, capture_output=True, text=True,
                             encoding="utf-8", timeout=5)
    except (OSError, subprocess.SubprocessError):
        return None
    return Path(out.stdout.strip()) if out.returncode == 0 and out.stdout.strip() else None


def project_key(cwd: Path) -> str:
    """What a trust decision is recorded for: the repository a folder is in, or the folder itself."""
    return str(git_root(cwd.resolve()) or cwd.resolve())


def trust(cwd: Path, key: str | None = None) -> bool | None:
    """True or False once the person has said whether they trust this folder (`projects` in config.json), else None.
    `key` is project_key(cwd) from a caller that has it already: finding it starts a git process."""
    projects = load_settings().get("projects")
    level = projects.get(key or project_key(cwd)) if isinstance(projects, dict) else None
    # a value edited by hand into something else is asked about again, rather than stopping every session
    return {"trusted": True, "untrusted": False}.get(level) if isinstance(level, str) else None


def set_trust(cwd: Path, trusted: bool) -> None:
    with _settings_lock():
        data = read_settings()
        projects = dict(data["projects"]) if isinstance(data.get("projects"), dict) else {}
        projects[project_key(cwd)] = "trusted" if trusted else "untrusted"
        data["projects"] = projects
        write_settings(data)


def project_files(cwd: Path) -> list[Path]:
    """AGENTS.md (or CLAUDE.md) from the repository root down to cwd, outermost first."""
    cwd = cwd.resolve()
    root = git_root(cwd) or cwd
    dirs = [cwd] + [p for p in cwd.parents if root == p or root in p.parents]
    found = []
    try:
        fallbacks = read_settings().get("instruction_fallbacks", INSTRUCTION_FALLBACKS)
    except SettingsError:
        # An unreadable setting may have disabled optional instructions. AGENTS.md still applies.
        fallbacks = []
    if not isinstance(fallbacks, list):
        fallbacks = INSTRUCTION_FALLBACKS
    names = ["AGENTS.md"]
    for n in fallbacks:
        # plain, visible file names only: no separators, `.`/`..`, hidden names or absolute paths
        if isinstance(n, str) and n and Path(n).name == n and not n.startswith(".") and "\\" not in n and n not in names:
            names.append(n)
    for d in reversed(dirs):
        for name in names:
            if (d / name).is_file():
                found.append(d / name)
                break
    return found


def environment(cwd: Path) -> str:
    system = platform.system()
    os_name = f"macOS {platform.mac_ver()[0]}" if system == "Darwin" else f"{system} {platform.release()}"
    shell = Path(os.environ.get("SHELL") or "sh").name
    lines = [f"cwd: {cwd}", f"os: {os_name} ({platform.machine()})", f"shell: {shell} (commands run in bash -lc)",
             f"date: {time.strftime('%Y-%m-%d')}"]
    root = git_root(cwd)
    if root:
        lines.append(f"git repository: {root}")
    return "\n".join(lines)


def user_file() -> Path | None:
    """The person's own instructions for every session: AGENTS.md in $FREEHAND_HOME."""
    f = auth.home() / "AGENTS.md"
    return f if f.is_file() else None


def front_matter(text: str) -> dict[str, str]:
    """The `key: value` lines between the two `---` lines that open a SKILL.md; a value may be quoted, or run over
    indented lines after `>` or `|`. Nothing else of YAML is read: a skill needs its name and description only."""
    return _parse_header(iter(text.splitlines()))[0]


def _parse_header(lines: Iterator[str]) -> tuple[dict[str, str], bool]:
    """Return the fields and whether we saw a complete header (or no header at all)."""
    if next(lines, "").strip() != "---":
        return {}, True
    out: dict[str, str] = {}
    key = None
    for line in lines:
        if line.rstrip() == "---":
            return out, True
        if key and line[:1] in (" ", "\t"):
            out[key] = (out[key] + " " + line.strip()).strip()
            continue
        name, sep, value = line.partition(":")
        if not sep or not name.strip() or name.lstrip().startswith("#"):
            continue
        key, value = name.strip(), value.strip()
        if value in (">", "|", ">-", "|-"):
            value = ""
        elif len(value) >= 2 and value[0] in "\"'" and value[-1] == value[0]:
            value = value[1:-1]
        out[key] = value
    # A later disable-model-invocation may be outside the scan budget. Keep the slash command only.
    return out, False


def skill_dirs(cwd: Path, project: bool = True) -> dict[Path, str]:
    """Skill roots in increasing order of precedence, with their source for Settings."""
    home = Path.home()
    managed = auth.home().absolute()
    dirs = {}
    if managed == home / ".freehand":
        dirs[home / ".agents" / "skills"] = "shared"
    dirs[managed / "skills"] = "freehand"
    if project:
        cwd = cwd.resolve()
        for base in dict.fromkeys([git_root(cwd) or cwd, cwd]):
            # A trusted home is not a project override, even when using an isolated profile.
            if base == home.resolve():
                continue
            for folder in (".agents", ".freehand"):
                dirs.setdefault(base / folder / "skills", "project")
    return dirs


def _skill_lines(source: BinaryIO) -> Iterator[str]:
    remaining = 64 * 1024
    encoding = "utf-8-sig"
    while remaining:
        # Limit readline itself so a single long line cannot exceed the scan budget.
        line = source.readline(remaining)
        if not line:
            return
        remaining -= len(line)
        if not remaining and not line.endswith(b"\n"):
            return  # A truncated field could give the skill a different name.
        yield line.decode(encoding, errors="replace")
        encoding = "utf-8"


def skills(cwd: Path, project: bool = True) -> list[dict[str, Any]]:
    """Skills as the Agent Skills format has them: a directory with a SKILL.md that opens with a name and a
    description. One entry per name; a later directory (the project's) replaces an earlier one (the person's)."""
    found: dict[str, dict[str, Any]] = {}
    for root, source in skill_dirs(cwd, project).items():
        try:
            entries = sorted(root.iterdir())
        except OSError:
            continue
        for entry in entries:
            f = entry / "SKILL.md"
            try:
                if not f.is_file():
                    continue
                with f.open("rb") as stream:
                    meta, complete = _parse_header(_skill_lines(stream))
            except OSError:
                continue
            name = meta.get("name") or f.parent.name
            found[name] = {
                "name": name, "description": " ".join((meta.get("description") or "").split())[:500],
                "path": str(f), "source": source,
                "model_invocation": complete and _model_invocation(meta.get("disable-model-invocation")),
            }
    return list(found.values())


def _model_invocation(value: str | None) -> bool:
    """Whether a skill may be offered to the model. `disable-model-invocation: true` (or yes) in a SKILL.md's
    frontmatter keeps it out of the model's context while leaving it available to the person as a slash command."""
    return (value or "").strip().lower() not in ("true", "yes", "1")


def context_block(cwd: Path, max_chars: int = 40000, project: bool = True,
                  mcp_names: list[str] | None = None) -> str:
    """Environment and instructions, sent once at the start of a session as part of the first message: the person's
    own AGENTS.md, the project's, where the skills are, and which MCP servers there are. *project* is False in a
    folder the person does not trust, whose AGENTS.md and skills are then left out.
    Nothing is added for what is not there, so a session without these files starts as it always did."""
    parts = [f"<environment>\n{environment(cwd)}\n</environment>"]
    mine = user_file()
    for f, tag in ([(mine, "user_instructions")] if mine else []) + [
            (f, "project_instructions") for f in (project_files(cwd) if project else [])]:
        text = f.read_text(encoding="utf-8", errors="replace")
        if len(text) > max_chars:
            text = text[:max_chars] + f"\n…[truncated; full file: {f}]"
        parts.append(f'<{tag} path="{f}">\n{text.strip()}\n</{tag}>')
    listed = [s for s in skills(cwd, project) if s["model_invocation"]]
    if listed:
        rows = "\n".join(f"- {s['name']}: {s['description']} ({s['path']})" for s in listed)
        parts.append("<skills>\nInstructions the person keeps for particular kinds of task, one file each. Read a "
                     f"file when your task matches its description.\n{rows}\n</skills>")
    from freehand import mcp
    names = list(mcp.servers(load_settings())) if mcp_names is None else mcp_names
    if names:
        parts.append(mcp.note(names, own_command() + " mcp"))
    return "<context>\n" + "\n".join(parts) + "\n</context>\n\n"


def own_command() -> str:
    """How a command the model runs reaches this Freehand: `freehand` when that name on PATH is this installation,
    else this interpreter (a source checkout, or a PATH without the installation's directory). The desktop app's
    bundled CLI is the program itself, not a Python that takes `-m`."""
    import shlex
    import shutil
    import sys
    found = shutil.which("freehand")
    if found and Path(found).resolve().parent == Path(sys.executable).parent:
        return "freehand"
    if getattr(sys, "frozen", False):
        return shlex.quote(sys.executable)
    return f"{shlex.quote(sys.executable)} -m freehand"
