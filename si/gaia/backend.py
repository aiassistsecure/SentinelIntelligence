"""Gaia BACKEND-1: the configurable OpenAI-compatible
backend adapter (SI-133; Phase 2 "Roadmap Completion",
2026-11-23 roadmap improvement #4 — the Ollama/backend
adapter item).

Until this slice, every place in Gaia that talked to a
model endpoint carried its endpoint assumptions inline:
the proposer takes a ``gateway_base_url`` argument its
callers must supply, the Hearth gateway client takes a
``base_url`` its callers must supply, and the live path
*discovers* the inference port from node logs precisely
because the serving port varies per environment. There
was no single place an operator could say "the model
lives THERE" and have the codebase believe them.

This module is that place:

- :class:`BackendConfig` — the ONE config surface:
  ``base_url``, ``model``, ``api_key_env`` (the NAME of
  an environment variable holding a key — never the key
  itself), and ``timeout_seconds``. Resolution order is
  fixed: explicit argument > environment
  (``SI_GAIA_BACKEND_URL`` / ``SI_GAIA_BACKEND_MODEL`` /
  ``SI_GAIA_BACKEND_API_KEY_ENV`` /
  ``SI_GAIA_BACKEND_TIMEOUT``) > default. The default
  base URL is ``http://127.0.0.1:11434/v1`` — Ollama's
  conventional local endpoint — and it is a DEFAULT,
  labelled as such everywhere it surfaces; no other port
  in the codebase is load-bearing for reaching a model
  backend after this slice (the consumers that keep
  their own bases are named in docs/SI-133-backend.md,
  with reasons).
- :class:`BackendClient` — a stdlib-only (``urllib``)
  client for the OpenAI-compatible wire surface:
  ``list_models()`` (``GET /models``) and
  ``chat_completion()`` (``POST /chat/completions``,
  non-streaming). Errors are distinct and honest:
  :class:`BackendUnreachableError` (refused / timed
  out / DNS — the backend is not there),
  :class:`BackendHTTPError` (the backend answered with
  a non-200 status), :class:`BackendProtocolError`
  (the backend answered but not in the wire format).
  Every request is bounded by the configured timeout —
  a hung backend fails, it never hangs the caller.

Honest scope: this client speaks the ``/v1`` wire
format and nothing vendor-specific. Compatibility with
any particular server (llama.cpp's server, Ollama,
vLLM, a hosted API) is claimed only to the extent that
the server implements that surface; the tests prove the
format against a local fixture server, NOT against real
vendor servers. Streaming is NOT in v1. The API key
value is read from the named environment variable at
request time only, sent as a bearer header, and never
logged, printed, journaled, or stored on the config —
the config carries only the variable's NAME.

Usage (also wired into the main CLI as
``si gaia-backend-probe``)::

    si gaia-backend-probe [--url URL] [--model M]
                          [--timeout S] [--json]

CPU only; no secrets; the probe contacts only the
configured backend.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.request
from dataclasses import dataclass, field

#: Environment variables consulted by BackendConfig.resolve,
#: in field order.
ENV_URL = "SI_GAIA_BACKEND_URL"
ENV_MODEL = "SI_GAIA_BACKEND_MODEL"
ENV_API_KEY_ENV = "SI_GAIA_BACKEND_API_KEY_ENV"
ENV_TIMEOUT = "SI_GAIA_BACKEND_TIMEOUT"

#: Defaults. DEFAULT_BASE_URL is Ollama's conventional
#: local endpoint — a default, not an assumption: any
#: layer above it (argument, environment) overrides it.
DEFAULT_BASE_URL = "http://127.0.0.1:11434/v1"
DEFAULT_MODEL: str | None = None
DEFAULT_API_KEY_ENV: str | None = None
DEFAULT_TIMEOUT_S = 30.0

#: Scope label printed with the probe's output.
BACKEND_LABEL: str = (
    "backend adapter (SI-133/BACKEND-1): one config "
    "surface for any OpenAI-compatible /v1 endpoint — "
    "base URL, model, API-key env var NAME, timeout; "
    "wire format only, no vendor-specific behaviour; "
    "streaming NOT in v1")


# ---------------------------------------------------------------------------
# Errors: distinct, honest, never a hang
# ---------------------------------------------------------------------------

class BackendError(Exception):
    """Base class for backend adapter failures."""


class BackendUnreachableError(BackendError):
    """The backend could not be reached at all: connection
    refused, timeout, DNS failure. Distinct from an HTTP
    error — no HTTP answer ever arrived."""


class BackendHTTPError(BackendError):
    """The backend answered with a non-200 HTTP status."""

    def __init__(self, status: int, body_text: str = ""):
        self.status = status
        snippet = body_text[:500] if body_text else ""
        super().__init__(
            f"backend returned HTTP {status}"
            + (f" — {snippet}" if snippet else ""))


class BackendProtocolError(BackendError):
    """The backend answered, but not in the OpenAI-compatible
    wire format (malformed JSON, unexpected shape), or the
    request cannot be built from the resolved config."""


# ---------------------------------------------------------------------------
# Config: one surface, fixed resolution order
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class BackendConfig:
    """The resolved backend configuration.

    ``api_key_env`` is the NAME of an environment variable
    that holds the API key — never the key itself. The key
    value is read at request time by the client and never
    stored on this object, printed, or journaled.
    ``sources`` records, per field, which layer supplied
    the value (``argument`` / ``environment`` /
    ``default``) so a probe can show its working.
    """

    base_url: str
    model: str | None
    api_key_env: str | None
    timeout_seconds: float
    sources: dict = field(default_factory=dict)

    @classmethod
    def resolve(cls, *, base_url: str | None = None,
                model: str | None = None,
                api_key_env: str | None = None,
                timeout_seconds: float | None = None,
                env: dict | None = None) -> "BackendConfig":
        """Resolve the config: explicit argument >
        environment > default, per field. ``env`` defaults
        to ``os.environ`` and is injectable for tests."""
        environ = os.environ if env is None else env

        def pick(name, argument, env_var, default):
            if argument is not None:
                return argument, "argument"
            value = environ.get(env_var)
            if value:
                return value, "environment"
            return default, "default"

        url, url_src = pick("base_url", base_url, ENV_URL,
                            DEFAULT_BASE_URL)
        mdl, mdl_src = pick("model", model, ENV_MODEL,
                            DEFAULT_MODEL)
        key_env, key_src = pick("api_key_env", api_key_env,
                                ENV_API_KEY_ENV,
                                DEFAULT_API_KEY_ENV)
        if timeout_seconds is not None:
            timeout, timeout_src = float(timeout_seconds), \
                "argument"
        elif environ.get(ENV_TIMEOUT):
            raw = environ[ENV_TIMEOUT]
            try:
                timeout = float(raw)
            except (TypeError, ValueError):
                raise ValueError(
                    f"{ENV_TIMEOUT}={raw!r} is not a number "
                    "of seconds — refusing to guess a "
                    "timeout") from None
            timeout_src = "environment"
        else:
            timeout, timeout_src = DEFAULT_TIMEOUT_S, "default"
        if timeout <= 0:
            raise ValueError(
                f"backend timeout must be positive, got "
                f"{timeout!r}")
        return cls(
            base_url=str(url).rstrip("/"),
            model=mdl, api_key_env=key_env,
            timeout_seconds=timeout,
            sources={"base_url": url_src, "model": mdl_src,
                     "api_key_env": key_src,
                     "timeout_seconds": timeout_src})

    def api_key_is_set(self, env: dict | None = None) -> bool:
        """Whether the named API-key variable is present and
        non-empty. Returns a boolean only — the value never
        leaves this check."""
        if not self.api_key_env:
            return False
        environ = os.environ if env is None else env
        return bool(environ.get(self.api_key_env))

    def describe(self, env: dict | None = None) -> dict:
        """A printable description of the resolved config.
        Contains the key variable's NAME and whether it is
        set — never the key value."""
        return {
            "base_url": self.base_url,
            "model": self.model,
            "api_key_env": self.api_key_env,
            "api_key_set": self.api_key_is_set(env),
            "timeout_seconds": self.timeout_seconds,
            "sources": dict(self.sources),
        }


# ---------------------------------------------------------------------------
# Client: the /v1 wire surface, stdlib only
# ---------------------------------------------------------------------------

class BackendClient:
    """A client for one resolved :class:`BackendConfig`.

    ``list_models`` and ``chat_completion`` are the whole
    v1 surface. The API key (when ``api_key_env`` names a
    set variable) is read from the environment at request
    time and sent as ``Authorization: Bearer``; it is
    never stored on the client.
    """

    def __init__(self, config: BackendConfig):
        self.config = config

    # -- transport -------------------------------------------------

    def _request(self, method: str, path: str,
                 json_body: dict | None = None) -> object:
        url = self.config.base_url + path
        headers = {"Accept": "application/json"}
        data = None
        if json_body is not None:
            data = json.dumps(json_body).encode("utf-8")
            headers["Content-Type"] = "application/json"
        if self.config.api_key_env:
            key = os.environ.get(self.config.api_key_env)
            if key:
                headers["Authorization"] = f"Bearer {key}"
        req = urllib.request.Request(url, data=data,
                                     headers=headers,
                                     method=method)
        try:
            with urllib.request.urlopen(
                    req,
                    timeout=self.config.timeout_seconds) as resp:
                raw = resp.read()
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", "replace") \
                if e.fp is not None else ""
            raise BackendHTTPError(e.code, body) from None
        except (urllib.error.URLError, TimeoutError,
                ConnectionError, OSError) as e:
            raise BackendUnreachableError(
                f"backend at {self.config.base_url} could "
                f"not be reached ({type(e).__name__}: {e})"
            ) from None
        try:
            return json.loads(raw.decode("utf-8"))
        except (ValueError, UnicodeDecodeError) as e:
            raise BackendProtocolError(
                f"backend at {self.config.base_url} answered "
                f"with a body that is not JSON "
                f"({type(e).__name__}: {e})") from None

    # -- the v1 surface ---------------------------------------------

    def list_models(self) -> list:
        """``GET /models`` — returns the payload's ``data``
        list (a bare-list payload is accepted as-is)."""
        payload = self._request("GET", "/models")
        if isinstance(payload, list):
            return payload
        if isinstance(payload, dict) \
                and isinstance(payload.get("data"), list):
            return payload["data"]
        raise BackendProtocolError(
            "GET /models answered JSON without a 'data' "
            f"list — unexpected wire shape: "
            f"{type(payload).__name__}")

    def chat_completion(self, messages: list, *,
                        model: str | None = None,
                        **params) -> dict:
        """``POST /chat/completions`` (non-streaming) —
        returns the parsed response payload as-is. The
        request body is exactly ``model`` + ``messages`` +
        ``stream: False`` plus any caller-supplied
        ``params`` (e.g. ``temperature``). A model must be
        resolved (argument > config) or the request cannot
        be built — that is a protocol error, stated before
        any network contact."""
        resolved_model = model or self.config.model
        if not resolved_model:
            raise BackendProtocolError(
                "no model resolved for chat_completion: pass "
                "model= or set SI_GAIA_BACKEND_MODEL — the "
                "adapter has no default model because "
                "backends name their models differently")
        body = {"model": resolved_model, "messages": messages,
                "stream": False}
        body.update(params)
        payload = self._request("POST", "/chat/completions",
                                json_body=body)
        if not isinstance(payload, dict):
            raise BackendProtocolError(
                "POST /chat/completions answered JSON that "
                f"is not an object — unexpected wire shape: "
                f"{type(payload).__name__}")
        return payload


# ---------------------------------------------------------------------------
# Probe: resolve, describe, and honestly test reachability
# ---------------------------------------------------------------------------

def probe(config: BackendConfig) -> dict:
    """Resolve + reachability report. ``reachable`` is True
    only when list_models actually answered in format; the
    failure otherwise carries the distinct error type and
    message. The API key value never appears."""
    report = {"label": BACKEND_LABEL,
              "config": config.describe(),
              "reachable": False, "models": None,
              "error": None, "error_type": None}
    try:
        models = BackendClient(config).list_models()
    except BackendError as e:
        report["error"] = str(e)
        report["error_type"] = type(e).__name__
        return report
    report["reachable"] = True
    report["models"] = [
        m.get("id") if isinstance(m, dict) else m
        for m in models]
    return report


def render_text(report: dict) -> str:
    cfg = report["config"]
    lines = [
        f"base_url: {cfg['base_url']} "
        f"(from {cfg['sources'].get('base_url')})",
        f"model: {cfg['model']} "
        f"(from {cfg['sources'].get('model')})",
        f"api_key_env: {cfg['api_key_env']} "
        f"(set: {cfg['api_key_set']})",
        f"timeout_seconds: {cfg['timeout_seconds']} "
        f"(from {cfg['sources'].get('timeout_seconds')})",
    ]
    if report["reachable"]:
        lines.append(f"reachable: yes — models: "
                     f"{report['models']}")
    else:
        lines.append(f"reachable: NO — "
                     f"{report['error_type']}: "
                     f"{report['error']}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI front-ends (module main + the si.cli wiring share `execute`)
# ---------------------------------------------------------------------------

def execute(args) -> int:
    """Run one parsed ``gaia-backend-probe`` command.
    Returns 0 when the backend answered in format, 1 when
    it did not (unreachable / HTTP / protocol)."""
    print(f"# {BACKEND_LABEL}")
    try:
        config = BackendConfig.resolve(
            base_url=getattr(args, "url", None),
            model=getattr(args, "model", None),
            timeout_seconds=getattr(args, "timeout", None))
    except ValueError as e:
        print(f"si: error: {e}", file=sys.stderr)
        return 1
    report = probe(config)
    if getattr(args, "json", False):
        print(json.dumps(report, indent=2, default=str))
    else:
        print(render_text(report))
    return 0 if report["reachable"] else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="si.gaia.backend",
        description="SI-133/BACKEND-1: resolve the Gaia "
                    "backend config (argument > environment "
                    "> default) and probe the configured "
                    "OpenAI-compatible endpoint's "
                    "reachability via GET /models. The API "
                    "key value is never printed — only "
                    "whether the named env var is set.")
    parser.add_argument("--url", default=None,
                        help="backend base URL override "
                             "(default: SI_GAIA_BACKEND_URL "
                             "or http://127.0.0.1:11434/v1)")
    parser.add_argument("--model", default=None,
                        help="model name override (default: "
                             "SI_GAIA_BACKEND_MODEL or none)")
    parser.add_argument("--timeout", type=float, default=None,
                        help="request timeout in seconds "
                             "(default: SI_GAIA_BACKEND_TIMEOUT "
                             "or 30)")
    parser.add_argument("--json", action="store_true",
                        help="print the report as JSON")
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return execute(args)
    except Exception as e:  # config etc: fail closed, loud
        print(f"si: FAILED: {type(e).__name__}: {e}",
              file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
