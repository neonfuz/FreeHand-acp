"""Named, human-managed model connections. Flat settings remain the active connection for CLI compatibility."""
from __future__ import annotations

from copy import deepcopy
import json
import os
from pathlib import Path
import re
from typing import Any
import uuid
import urllib.error

from freehand import session
from freehand.runtime import auth, osutil, providers
from freehand.workbench import WorkbenchError, endpoint, require, validate_advanced


def valid_icon(icon: Any) -> bool:
    if not isinstance(icon, dict) or icon.keys() != {"text", "color"}:
        return False
    text, color = icon["text"], icon["color"]
    return (isinstance(text, str) and 1 <= len(text) <= 2 and text.strip() == text and text.isprintable()
            and isinstance(color, str) and bool(re.fullmatch(r"#[0-9a-fA-F]{6}", color)))


def config_of(settings: dict) -> dict:
    return {k: deepcopy(settings[k]) for k in session.CONNECTION_SETTINGS if k in settings}


def label(config: dict) -> str:
    if config.get("provider") == providers.COPILOT:
        return "GitHub Copilot"
    if config.get("gateway"):
        return "Gateway"
    name, base, env = identity(config)[:3]
    found = session.service_of(name, base)
    if found and env == identity(session.SERVICES[found])[2]:
        return session.SERVICES[found]["label"]
    return "Current connection"


def identity(config: dict) -> tuple:
    name = config.get("provider") or providers.RESPONSES
    prov = providers.get(name)
    base = str(config.get("api_base") or prov.api_base).rstrip("/")
    mode = config.get("auth") or "auto"
    if mode == "auto" and (name != providers.RESPONSES or base != prov.api_base.rstrip("/")):
        mode = "api_key"
    return (name, base, providers.key_env(config, prov) or "", mode,
            config.get("gateway"))


def materialize(settings: dict) -> dict:
    """Migration happens only on an explicit write; merely opening Settings changes no files."""
    data = deepcopy(settings)
    profiles = data.setdefault("connections", {})
    require(isinstance(profiles, dict) and len(profiles) <= 100, "Invalid connection profiles.")
    require(all(isinstance(cid, str) and isinstance(p, dict) and isinstance(p.get("name"), str)
                and isinstance(p.get("config"), dict) for cid, p in profiles.items()),
            "Each saved connection needs an ID, a name and a configuration object.")
    cid = data.get("active_connection")
    if not cid or cid not in profiles:
        require(len(profiles) < 100, "Choose an active connection in config.json before adding another.")
        cid = "current" if "current" not in profiles else uuid.uuid4().hex[:12]
        profiles[cid] = {"name": label(config_of(data)), "config": config_of(data)}
        data["active_connection"] = cid
    session.sync_connection(data)
    return data


def activate(data: dict, cid: str) -> None:
    require(cid in data["connections"], "Connection not found.", 404)
    # Only the outgoing active connection's profile is brought in step with the flat settings; the incoming one
    # already was (materialize), and copying the flat settings over it would drop a model mutate just wrote.
    if cid != data.get("active_connection"):
        session.sync_connection(data)
    for key in session.CONNECTION_SETTINGS:
        data.pop(key, None)
    data.update(deepcopy(data["connections"][cid]["config"]))
    data.setdefault("provider", providers.RESPONSES)
    data["active_connection"] = cid


def switch_provider(settings: dict, name: str, extra: dict) -> tuple[dict, list[str]]:
    data = materialize(settings)
    config = {"provider": name, **{k: v for k, v in extra.items() if v is not None}}
    changed = identity(config) != identity(config_of(data))
    dropped = [k for k in session.PROVIDER_SETTINGS if k in data and k not in extra] if changed else []
    found = next((cid for cid, p in data["connections"].items()
                  if identity(p["config"]) == identity(config)), None)
    if found:
        activate(data, found)
    else:
        cid = uuid.uuid4().hex[:12]
        data["connections"][cid] = {"name": label(config), "config": config}
        activate(data, cid)
    return data, dropped


def credential(config: dict) -> dict:
    prov = providers.get(config.get("provider") or providers.RESPONSES)
    if prov.name == providers.COPILOT:
        from freehand.runtime import copilot
        return {"source": "sign-in" if copilot.ready() else "", "variable": "COPILOT_GITHUB_TOKEN",
                "ready": copilot.ready(), "saved": False}
    mode = config.get("auth") or "auto"
    if mode == "google":                                    # Vertex AI: the Google Cloud sign-in, never a saved key
        ready = auth.google_problem() is None
        return {"source": "sign-in" if ready else "", "variable": "", "ready": ready, "saved": False}
    env = (config.get("gateway") or {}).get("api_key_env") or providers.key_env(config, prov) or ""
    source = ""
    if mode == "none":
        source = "none"
    else:
        from freehand.runtime.agent import plan_signs
        if plan_signs(config):
            source = "sign-in" if auth.Store().has_login() else ""
        elif os.environ.get(env):
            source = "environment"
        elif auth.Store().api_keys().get(env):
            source = "saved"
    return {"source": source, "variable": env, "ready": bool(source),
            "saved": bool(auth.Store().api_keys().get(env))}


def service_preset(name: str, spec: dict) -> dict:
    """A built-in service as the page offers it. An address that leaves places open ("{region}") comes with them,
    their patterns and the template, filled in with what is known so far; the page asks for the rest and fills the
    template itself (validate() refuses an address left open)."""
    config = {k: v for k, v in spec.items() if k not in ("label", "region", "deployment")}
    try:
        config.update(session.service_settings(name))
    except ValueError:                                  # an Azure resource: only the person knows its name
        pass
    places = {place: {"value": value, "pattern": session.PLACES[place][0].pattern, "what": session.PLACES[place][1]}
              for place, value in session.service_places(name).items()}
    return {"id": name, "name": spec["label"], "config": {**config, "auth": spec.get("auth", "api_key")},
            **({"places": places, "address": spec["api_base"]} if places else {}),
            **({"deployment": True} if spec.get("deployment") else {}),
            **({"signin": auth.google_problem() or ""} if spec.get("auth") == "google" else {})}


def overview() -> dict:
    data = materialize(session.read_settings())
    presets = [service_preset(name, spec) for name, spec in session.SERVICES.items()]
    items = [{"id": cid, "name": p["name"], "config": p["config"], "credential": credential(p["config"]),
              "default_model": session.DEFAULT_MODELS.get(p["config"].get("provider") or providers.RESPONSES),
              "icon": p.get("icon") if valid_icon(p.get("icon")) else None,
              "models": p.get("models") if isinstance(p.get("models"), list) else None}
             for cid, p in data["connections"].items()]
    presets[:0] = [
        {"id": "custom", "name": "Custom compatible service", "config": {"provider": providers.CHAT,
         "auth": "api_key"}},
        {"id": "copilot", "name": "GitHub Copilot", "config": {"provider": providers.COPILOT, "auth": "auto"}},
        {"id": "chatgpt", "name": "ChatGPT sign-in", "config": {"provider": providers.RESPONSES,
         "auth": "chatgpt"}},
        {"id": "ollama", "name": "Ollama (local)", "config": {"provider": providers.CHAT,
         "api_base": "http://localhost:11434/v1", "auth": "none"}},
        {"id": "lmstudio", "name": "LM Studio (local)", "config": {"provider": providers.CHAT,
         "api_base": "http://localhost:1234/v1", "auth": "none"}},
    ]
    return {"active": data["active_connection"], "items": items, "presets": presets}


def validate(config: Any) -> dict:
    require(isinstance(config, dict) and set(config) <= set(session.CONNECTION_SETTINGS),
            "Unknown connection setting.")
    require(len(json.dumps(config)) <= 100_000, "Connection is too large.")
    validate_advanced(config)
    config = {k: deepcopy(v) for k, v in config.items() if v is not None}
    config.setdefault("provider", providers.RESPONSES)
    require(config.get("auth") != "none" or config["provider"] != providers.ANTHROPIC,
            "Anthropic Messages currently requires an API key; use an API-key connection.")
    if config["provider"] == providers.COPILOT:
        require(config.get("auth") in (None, "auto") and not config.get("gateway")
                and not config.get("request_extra") and not config.get("max_output_tokens")
                and (config.get("api_base") or providers.Copilot.api_base)
                .rstrip("/") == providers.Copilot.api_base, "Copilot uses the official SDK sign-in, not a custom API.")
    if config.get("auth") == "google":
        require(config["provider"] in (providers.CHAT, providers.ANTHROPIC) and not config.get("gateway"),
                "The Google Cloud sign-in is for Vertex AI's Chat Completions or Claude.")
        require(config["provider"] != providers.ANTHROPIC or providers.VERTEX.fullmatch(str(config.get("api_base"))),
                "Claude on Vertex AI is reached at https://aiplatform.googleapis.com/v1/projects/<project>/locations/"
                "<location>.")
    if config.get("auth") == "chatgpt":
        require(config["provider"] == providers.RESPONSES and not config.get("gateway")
                and (config.get("api_base") or "https://api.openai.com/v1").rstrip("/")
                == "https://api.openai.com/v1", "ChatGPT sign-in requires the official OpenAI Responses endpoint.")
    if config.get("api_base"):
        require("{" not in str(config["api_base"]), "Fill in the region, resource or project in the service's address.")
        config["api_base"] = endpoint(config["api_base"])
    return config


def clean_models(models: Any) -> list[str]:
    """The model list a connection saves: nonempty IDs without control characters, de-duplicated in order,
    within the same bounds as the rest of a connection. The error names the limit and the offending count."""
    require(isinstance(models, list), "models is a list of model IDs.")
    clean = []
    seen: set[str] = set()
    for name in models:
        require(isinstance(name, str), "models is a list of model IDs.")
        name = name.strip()
        if not name:
            continue
        require(len(name) <= 1000, f"Each model ID is 1-1000 characters (got {len(name)}).")
        require(not any(ord(c) < 32 or ord(c) == 127 for c in name),
                "Each model ID must be a single line without control characters.")
        if name not in seen:
            seen.add(name)
            clean.append(name)
    require(len(clean) <= 1000, f"models is a list of up to 1000 model IDs (got {len(clean)}).")
    require(len(json.dumps(clean)) <= 100_000,
            f"models is a list whose JSON is up to 100000 characters (got {len(json.dumps(clean))}).")
    return clean


def saved_models(cfg: dict) -> list[str] | None:
    """The model list saved for the connection a config names, when the profile still describes the same
    service: an old session whose profile's endpoint was edited keeps discovering, as does a config without
    a connection or with a gateway that changed."""
    profiles = session.load_settings().get("connections")
    profile = profiles.get(cfg.get("connection_id")) if isinstance(profiles, dict) else None
    models = profile.get("models") if isinstance(profile, dict) else None
    if not isinstance(models, list) or not models or not all(isinstance(m, str) and m for m in models):
        return None
    config = profile.get("config") if isinstance(profile, dict) else None
    if not isinstance(config, dict):
        return None
    if cfg.get("gateway") != config.get("gateway"):
        return None
    if not cfg.get("gateway") and identity(cfg) != identity(config):
        return None
    return list(models)


def mutate(request: dict) -> dict:
    operation = request.get("operation", "save")
    require(operation in ("save", "activate", "delete", "models", "icon"), "Unknown connection operation.")
    for flag in ("default", "remove_key", "confirm"):
        require(flag not in request or type(request[flag]) is bool, f"{flag} must be true or false.")
    cid = request.get("id")
    require(cid is None or isinstance(cid, str) and re.fullmatch(r"[A-Za-z0-9_-]{1,80}", cid),
            "Invalid connection ID.")
    config = validate(request.get("config")) if operation == "save" else None
    if operation == "save":
        name = request.get("name")
        require(isinstance(name, str) and 0 < len(name.strip()) <= 80, "Name the connection (1–80 characters).")
        key = request.get("key")
        require(key is None or isinstance(key, str) and 0 < len(key.strip()) <= 20000, "Invalid API key.")
        require(not (key and request.get("remove_key")), "Choose either replacing or removing the key.")
    models = clean_models(request.get("models")) if operation == "models" else None
    if operation in ("models", "icon"):
        require(cid is not None, "Choose a connection.")
    if operation == "icon":
        require("icon" in request and (request["icon"] is None or valid_icon(request["icon"])),
                "Choose one or two characters and a background color.")
    check_required = False
    with session._settings_lock():
        data = materialize(session.read_settings())
        profiles = data["connections"]
        if cid:
            require(cid in profiles, "Connection not found.", 404)
        if operation == "save":
            if "preset" in request:
                # Add connection can finish an existing profile long after the form opened. Apply the preset
                # to the current profile, keeping edits made in the meantime, before writing any key.
                preset = request["preset"]
                require(cid and isinstance(preset, dict), "Choose an existing connection and a service preset.")
                current = profiles[cid]["config"]
                require(identity(current) == identity(config), "Connection changed. Reopen Models and try again.", 409)
                name = profiles[cid]["name"]
                changes = {k: v for k, v in preset.items() if current.get(k) == config.get(k)}
                config = validate({**current, **changes})
            require(not (key or request.get("remove_key")) or config["provider"] != providers.COPILOT,
                    "Use GitHub Copilot sign-in instead of saving an API key.")
            if cid == data["active_connection"] or request.get("default") is True:
                require(config.get("model") or session.DEFAULT_MODELS.get(config["provider"]),
                        "Choose a default model before using this connection for new conversations.")
            require(cid or len(profiles) < 100, "At most 100 connections may be saved.")
            cid = cid or uuid.uuid4().hex[:12]
            # Custom connections get isolated credentials unless the person explicitly shares a variable (and those
            # signed by a sign-in, Copilot's or Google's, take none).
            if (not config.get("api_key_env") and not config.get("gateway") and cid != "current"
                    and config["provider"] != providers.COPILOT and config.get("auth") != "google"):
                config["api_key_env"] = f"FREEHAND_CONNECTION_{cid.upper()}_API_KEY"
            previous = profiles.get(cid)
            check_required = (previous is None or identity(previous["config"]) != identity(config)
                              or bool(key) or request.get("remove_key", False))
            if key or request.get("remove_key"):
                env = (config.get("gateway") or {}).get("api_key_env")
                env = env or providers.key_env(config, providers.get(config["provider"]))
                # never under the provider's own name for another address: that would replace the provider's key
                require(env, "Name the environment variable that holds the key for this address.")
                auth.Store().set_api_key(env, key.strip() if key else None)
            if cid == data["active_connection"]:
                for setting in session.CONNECTION_SETTINGS:
                    data.pop(setting, None)
                data.update(deepcopy(config))
            profile = {"name": name.strip(), "config": config}
            # a rename or model save keeps a saved list; any other hand-edited value is dropped here
            if previous and isinstance(previous.get("models"), list) and previous["models"]:
                profile["models"] = list(previous["models"])
            if previous and valid_icon(previous.get("icon")):
                profile["icon"] = previous["icon"]
            profiles[cid] = profile
            if request.get("default") is True:
                activate(data, cid)
        elif operation == "activate":
            require(cid is not None, "Choose a connection.")
            config = profiles[cid]["config"]
            if request.get("model") is not None:
                # A pick from the grouped picker for a connection without a default model: only the model is
                # set on the stored profile, never a config snapshot from the client (edits made elsewhere survive).
                models = clean_models([request["model"]])
                require(bool(models), "Choose a model (1–1000 characters).")
                config = deepcopy(config)
                config["model"] = models[0]
                profiles[cid]["config"] = config
            require(config.get("model") or session.DEFAULT_MODELS.get(config.get("provider") or providers.RESPONSES),
                    "Choose a default model before using this connection for new conversations.")
            activate(data, cid)
        elif operation == "icon":
            if request["icon"] is None:
                profiles[cid].pop("icon", None)
            else:
                profiles[cid]["icon"] = request["icon"]
        elif operation == "models":
            # Saving none removes the key: with a list and without one are the only two states.
            if models:
                profiles[cid]["models"] = models
            else:
                profiles[cid].pop("models", None)
        else:
            require(cid is not None and cid != data["active_connection"],
                    "Choose another default connection before deleting this one.", 409)
            require(request.get("confirm") is True, "Confirm connection removal.")
            del profiles[cid]
        # Removing a connection never removes a shared key or changes existing sessions.
        try:
            session.write_settings(data)
        except OSError:
            require(False, "Could not save the connection. A submitted credential change may already be saved; "
                    "check disk permissions and try again.", 500)
    return {"id": cid, "ok": True, "check_required": check_required}


def resolve_session_config(cid: str, profile: dict[str, Any]) -> dict[str, Any]:
    """Resolve a saved connection profile into the connection keys for a session's config.json."""
    config = deepcopy(profile["config"])
    gw = config.get("gateway")
    gw = gw if isinstance(gw, dict) and gw.get("api_base") else None
    raw_model = config.get("model")
    if not raw_model:
        raw_model = session.DEFAULT_MODELS.get(config.get("provider") or providers.RESPONSES)
    if not raw_model:
        saved = profile.get("models")
        if isinstance(saved, list) and saved and isinstance(saved[0], str) and saved[0]:
            raw_model = saved[0]
    if not raw_model and gw:
        raw_model = session.DEFAULT_MODEL
    require(bool(raw_model), "Choose a default model before using this connection.")
    route = session.gateway_route(str(raw_model), gw) if gw else None
    name = (route or {}).get("provider") or config.get("provider") or providers.RESPONSES
    prov = providers.get(name)
    resolved: dict[str, Any] = {
        "provider": name,
        "model": str(raw_model),
        "reasoning_effort": session.DEFAULT_CONFIG["reasoning_effort"],
        "auth": "auto",
        "api_key_env": None,
    }
    if prov.api_base:
        resolved["api_base"] = prov.api_base
    resolved.update({k: v for k, v in config.items() if k in session.CONNECTION_SETTINGS})
    resolved.update(route or {})
    resolved["model"] = str(raw_model)
    resolved["provider"] = name
    resolved["gateway"] = gw
    resolved["connection_id"] = cid
    resolved["model_defaults"] = {k: resolved.get(k) for k in
                                  ("reasoning_effort", "context_window", "max_output_tokens",
                                   "request_extra", "service_tier")}
    resolved.update(session.model_changes(resolved, resolved["model"]))
    resolved.setdefault("context_window", session.context_window(resolved["model"]))
    resolved["reasoning_effort"] = session.fit_effort(resolved.get("reasoning_effort"),
                                                      session.model_efforts(resolved))
    resolved["api_key_env"] = providers.key_env(resolved, providers.get(resolved.get("provider")))
    return resolved


def picker_config(cid: str | None, cwd: Path) -> dict:
    """The config a new session would get were *cid* active: the models route answers what a saved connection's
    picker shows without activating it. The active connection's gateway and overrides must not leak into it."""
    data = materialize(session.read_settings())
    require(isinstance(cid, str) and cid in data["connections"], "Connection not found.", 404)
    config = data["connections"][cid]["config"]
    cfg = session.new_config(cwd, interactive=True, overrides={"provider": config.get("provider")
                                                              or providers.RESPONSES})
    # Do not let the active connection's gateway or model overrides leak into the selected connection.
    for key in (*session.CONNECTION_SETTINGS, "accounts", "model_defaults", "connection_id"):
        cfg.pop(key, None)
    prov = providers.get(config.get("provider") or providers.RESPONSES)
    cfg.update(provider=prov.name, api_base=prov.api_base, api_key_env=None, auth="auto", gateway=None)
    cfg.update(config)
    cfg["api_key_env"] = providers.key_env(cfg, prov)       # the provider's own key only at the provider's own address
    # A profile without an explicit model runs the provider's default (new_config sets it); current answers it.
    cfg.setdefault("model", session.DEFAULT_MODELS.get(prov.name))
    gw = config.get("gateway")
    if gw:
        cfg.update(session.gateway_route(str(config.get("model") or session.DEFAULT_MODEL), gw))
    cfg["connection_id"] = cid
    return cfg


def session_route(cid: Any, model: Any, cwd: Path, effort: Any = None) -> tuple[dict, list[str]]:
    """What moves a running session to saved connection *cid* with *model*: the settings a new session there would
    get, and the connection settings to drop because that connection does not set them. The session keeps its
    reasoning *effort* where the model takes it."""
    cfg = picker_config(cid, cwd)
    profile = materialize(session.read_settings())["connections"][cid]
    names = clean_models([model])
    require(bool(names), "Choose a model (1–1000 characters).")
    # A compatible endpoint may run without a key; every other service fails its first call when not signed in.
    require(cfg.get("provider") == providers.CHAT or credential(profile["config"])["ready"],
            f"Sign in to {profile['name']} in Settings before using its models.", 409)
    cfg["model"] = names[0]
    if cfg.get("gateway"):
        cfg.update(session.gateway_route(names[0], cfg["gateway"]))
    cfg["model_defaults"] = {k: cfg.get(k) for k in ("reasoning_effort", "context_window", "max_output_tokens",
                                                     "image_max_bytes", "request_extra", "service_tier")}
    if effort and not cfg.get("model_options"):
        cfg["reasoning_effort"] = effort
    cfg.update(session.model_changes(cfg, names[0]))
    # Persistent, say, is one service's mode: what the session had becomes the nearest level this model takes.
    cfg["reasoning_effort"] = session.fit_effort(cfg.get("reasoning_effort"), session.model_efforts(cfg, names[0]))
    keys = (*session.CONNECTION_SETTINGS, "accounts", "model_defaults", "connection_id")
    return {k: cfg[k] for k in keys if cfg.get(k) is not None}, [k for k in keys if cfg.get(k) is None]


def move_session(agent: Any, changes: dict, removed: list[str]) -> bool:
    """Point a running session at another saved connection, between turns. Another API format converts the
    transcript, as a gateway's /model switch does. The same format only changes where requests go: reasoning the new
    service rejects is removed by the runtime's own recovery. Returns whether the transcript was converted."""
    before, provider = agent.cfg.get("connection_id"), changes["provider"]
    converted = provider != agent.provider.name
    if converted:
        agent.switch_api(changes["model"], provider,
                         **{k: v for k, v in changes.items() if k not in ("model", "provider")})
    else:
        if hasattr(agent.provider, "close"):
            agent.provider.close()                       # a connection kept open belongs to the old address
        agent.provider = providers.get(provider)
        agent.cfg.update(changes)
        agent.request_ends = []                          # cache points of the old service
        agent._last_wire, agent._keepalive_off = None, False
    for key in removed:
        agent.cfg.pop(key, None)
    agent.journal("connection_switch", model=changes["model"], before=before, after=changes["connection_id"])
    return converted


def write_session_route(path: Path, changes: dict, removed: list[str]) -> None:
    cfg = json.loads(osutil.read_text(path))
    cfg.update(changes)
    for key in removed:
        cfg.pop(key, None)
    session._atomic_write_json(path, cfg)


def models(request: dict, cwd: Path) -> dict:
    from freehand import ui
    cfg = picker_config(request.get("id"), cwd)
    try:
        names = ui.list_models(cfg)
        cache = session.models_cache().get("models") or {}
        return {"models": names, "current": cfg.get("model"),
                "metadata": {name: session.model_metadata(name, cache=cache) for name in names}}
    except Exception as exc:
        code, message = discovery_error(exc)
        raise WorkbenchError(message, 502, code="discovery_" + code) from None


class DiscoveryGuidance(LookupError):
    """Freehand's own model-discovery advice, rather than an untrusted service error."""


def discovery_error(exc: Exception) -> tuple[str, str]:
    if isinstance(exc, DiscoveryGuidance):
        return "credentials", str(exc)
    # Only known categories and numeric status codes leave the server: third-party text can contain credentials.
    status = exc.code if isinstance(exc, urllib.error.HTTPError) else getattr(exc, "status_code", None)
    if type(status) is int:
        if status == 401:
            return "unauthorized", "Authentication failed (HTTP 401). Check the API key or sign in again."
        if status == 403:
            return "forbidden", "Access denied (HTTP 403). Check this credential's permissions."
        if status in (404, 405):
            return "unsupported", (f"Model list endpoint not found or unsupported (HTTP {status}). "
                                   "Check the address; a model ID can still be entered manually.")
        if status in (408, 504):
            return "timeout", "Connection check timed out. Try again later."
        return "http", f"The service could not list models (HTTP {status}). Try again later."
    reason = exc.reason if isinstance(exc, urllib.error.URLError) else exc
    if isinstance(reason, TimeoutError) or type(reason).__name__ == "APITimeoutError":
        return "timeout", "Connection check timed out. Try again later."
    if isinstance(exc, (auth.NeedLogin, LookupError)):
        return "credentials", "Credentials are unavailable. Check the key variable or sign in again."
    if isinstance(exc, auth.AuthError):
        return "signin", "Could not refresh the sign-in. Check the network or sign in again."
    if isinstance(exc, (urllib.error.URLError, ConnectionError, OSError)) or type(exc).__name__ == "APIConnectionError":
        return "network", "Could not reach the service. Check the address, network and TLS certificates."
    return "unknown", ("Could not load models. This service may not support model discovery; "
                       "a model ID can still be entered manually.")
