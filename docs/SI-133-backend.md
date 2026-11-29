# SI-133 — BACKEND-1: the configurable OpenAI-compatible backend adapter

Phase 2 ("Roadmap Completion"), 2026-11-23 roadmap improvement #4
(the Ollama/backend adapter item). Implementation:
`si/gaia/backend.py`; CLI: `si gaia-backend-probe`.

## Why

Every place in Gaia that talked to a model endpoint carried its
endpoint assumptions inline, and this project's serving port has
repeatedly varied per environment (the live path *discovers* the
inference port from node logs for exactly that reason). BACKEND-1
removes the hard-coded endpoint assumptions behind ONE config
surface that can point at any OpenAI-compatible endpoint —
llama.cpp's server, Ollama's `/v1`, vLLM, a hosted API — without
code changes.

## The config surface

| Field | Argument | Environment | Default |
|---|---|---|---|
| `base_url` | `BackendConfig.resolve(base_url=…)` / probe `--url` | `SI_GAIA_BACKEND_URL` | `http://127.0.0.1:11434/v1` |
| `model` | `model=` / `--model` | `SI_GAIA_BACKEND_MODEL` | none |
| `api_key_env` | `api_key_env=` | `SI_GAIA_BACKEND_API_KEY_ENV` | none |
| `timeout_seconds` | `timeout_seconds=` / `--timeout` | `SI_GAIA_BACKEND_TIMEOUT` | `30.0` |

Resolution order is fixed, per field: **explicit argument >
environment > default**. The default base URL is Ollama's
conventional local endpoint and is labelled a DEFAULT everywhere
it surfaces; the resolved config records which layer supplied
each field (`sources`), and the probe prints it.

There is deliberately **no default model**: backends name their
models differently, so `chat_completion` without a resolved model
fails as a protocol error *before* any network contact rather
than guessing.

### The API key rule

`api_key_env` holds the **name** of an environment variable,
never the key. The key value is read from the environment at
request time only, sent as `Authorization: Bearer …`, and is
never stored on the config, logged, printed, or journaled. The
probe reports the variable's name and whether it is set —
nothing more. A test pins this: the fixture server receives the
bearer header while `describe()`/probe output provably does not
contain the key value.

## The client

`BackendClient` (stdlib `urllib` only):

- `list_models()` — `GET /models`, returns the payload's `data`
  list (a bare-list payload is accepted).
- `chat_completion(messages, model=None, **params)` —
  `POST /chat/completions`, non-streaming (`stream: False` is
  sent explicitly); returns the parsed payload as-is.

Errors are distinct and honest, and every request is bounded by
the configured timeout — a hung backend fails, never hangs:

- `BackendUnreachableError` — refused / timed out / DNS: no HTTP
  answer ever arrived.
- `BackendHTTPError` — non-200 status (carries the status and a
  bounded body snippet).
- `BackendProtocolError` — answered, but not in the wire format
  (malformed JSON, unexpected shape), or the request cannot be
  built from the config (no model resolved).

## The probe

```
si gaia-backend-probe [--url URL] [--model M] [--timeout S] [--json]
```

Resolves the config, prints it (with per-field sources and the
key-set boolean), calls `list_models`, and reports reachability
honestly: exit 0 only when the backend answered in format.

## What was rewired

Study findings — every model-endpoint assumption found in `si/`
(file:line at base b1574a8):

| Site | Assumption | Disposition |
|---|---|---|
| `si/gaia/hearth.py:636` `HearthGatewayClient.__init__` | `base_url` a required caller-supplied argument; `timeout_s=30.0` inline | **Rewired.** Explicit arguments still win exactly as before (pinned by test, hostile env present). A supplied `BackendConfig` fills unset fields; a missing `base_url` — previously a `TypeError` — now resolves via `BackendConfig.resolve()`. Without a config, `model`/`timeout_s` keep their exact pre-SI-133 defaults, so the environment can never silently change an existing caller. |
| `si/gaia/proposer.py:3101` (call site) | POSTs to `gateway_base_url + /v1/chat/completions`; the base is a required caller argument, `None` = §16.2 precondition failure by design | **Not rewired — by design.** The proposer's no-default is a safety property (no base, no call). Callers can now supply `BackendConfig.resolve().base_url`; the live caller below already supplies a discovered base. |
| `si/gaia/live.py:587` | proposer constructed with `gateway_base_url=inference_base`, where `inference_base` is *discovered* from node logs (`live.py:145,177`) because the port varies | **Not rewired.** Discovery is this path's answer to the varying port and it works; `BackendConfig` is the answer where an operator, not a node log, is the source of truth. |
| `si/gaia/conformance_capture.py`, `si/gaia/eval_harness.py` | `inference_base` taken from the operator's run spec | **Not rewired.** Already operator configuration per run; no hard-coded port exists there (the `11435`/`PORT` strings are doc examples). |
| `si/gaia/propose_measure.py:93,233` | `replay://…` pseudo-URLs | **Not endpoints.** Replay-transport labels for measurement fixtures; no network is contacted. |

Not model backends (out of this slice's scope, unchanged):
`si/gaia/live.py:78` `DEFAULT_RESIDENCY_BASE`
(`http://127.0.0.1:11435` — the Gaia fork's *residency* API, stable
node configuration per its own docstring, with an env override in
`residency_base()`), `si/gaia/seam_spend.py:128`
`DEFAULT_FORK_WORK_URL` (the fork work API),
`si/gaia/agent_card.py:68` (the Gaia service's own advertised
URL), and the `si gaia-serve` bind defaults in `si/cli.py`. None
of these reach a model; folding them into a *backend* config
would blur what the surface means. They are follow-up candidates
if a general node-config surface is ever wanted — not claimed
here.

## Honest scope — what is NOT in v1

- **Streaming.** `chat_completion` is non-streaming only.
- **Vendor-specific behaviour.** The client speaks the `/v1` wire
  format and nothing else. Compatibility with any particular
  server is claimed only to the extent that server implements
  that surface; the tests prove the format against a local
  fixture server (a real HTTP round trip via stdlib
  `http.server`), NOT against real vendor servers.
- **The proposer's transport.** The proposer keeps its own
  journaled call path and transport seam; BACKEND-1 gives its
  callers a config surface, it does not replace the proposer's
  §10.3 machinery.
- **Retries / failover / multiple backends.** One config, one
  backend, bounded failure. Nothing retries silently.

## Tests

`tests/test_gaia_si133_backend.py` — real local HTTP fixture
(`http.server` in a thread) implementing `/v1/models` and
`/v1/chat/completions`: config precedence (argument > env >
default), invalid env timeout fails loud, `list_models` parse,
chat-completion request shape (model, messages, `stream: False`,
extra params) and response parse, no-model protocol error with
zero network contact, bounded timeout against a sleeping
handler, connection-refused → unreachable, garbage body →
protocol, HTTP 500 → HTTP error with status, API key sent as
header and absent from all printed output, probe reports
(reachable and not), and the rewired consumer's pinned defaults.
