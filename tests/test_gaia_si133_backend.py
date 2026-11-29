"""SI-133 BACKEND-1 tests: the configurable
OpenAI-compatible backend adapter.

The wire-format tests run against a REAL local HTTP
fixture (stdlib http.server in a thread) implementing
/v1/models and /v1/chat/completions — the format is
proven against an actual HTTP round trip, not a mock of
the client. No real vendor server is contacted anywhere
in this file; compatibility is claimed only for the /v1
wire format the fixture speaks.
"""
from __future__ import annotations

import json
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from si.gaia.backend import (
    BackendClient,
    BackendConfig,
    BackendHTTPError,
    BackendProtocolError,
    BackendUnreachableError,
    probe,
)
from si.gaia.hearth import HearthGatewayClient, ReplayTransport


# ---------------------------------------------------------------------------
# Fixture server
# ---------------------------------------------------------------------------

class _FixtureHandler(BaseHTTPRequestHandler):
    """Speaks the /v1 surface; behaviour driven by
    ``server.mode``: ok | garbage | http500 | sleep.
    Every request is recorded on ``server.requests``."""

    def log_message(self, *args):  # keep test output clean
        pass

    def _record(self, body: bytes):
        self.server.requests.append({
            "method": self.command,
            "path": self.path,
            "body": body,
            "authorization": self.headers.get("Authorization"),
        })

    def _send(self, status: int, payload: bytes):
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def _handle(self):
        length = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(length) if length else b""
        self._record(body)
        if self.server.mode == "sleep":
            time.sleep(5)
        if self.server.mode == "garbage":
            return self._send(200, b"this is not json{")
        if self.server.mode == "http500":
            return self._send(500, b'{"error": "boom"}')
        if self.path == "/v1/models":
            return self._send(200, json.dumps({"data": [
                {"id": "fixture-model-1"},
                {"id": "fixture-model-2"}]}).encode())
        if self.path == "/v1/chat/completions":
            return self._send(200, json.dumps({
                "id": "chatcmpl-fixture",
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant",
                                "content": "fixture says hi"},
                    "finish_reason": "stop"}],
                "usage": {"total_tokens": 3}}).encode())
        return self._send(404, b'{"error": "no such path"}')

    do_GET = _handle
    do_POST = _handle


@pytest.fixture()
def fixture_server():
    server = ThreadingHTTPServer(("127.0.0.1", 0),
                                 _FixtureHandler)
    server.daemon_threads = True
    server.mode = "ok"
    server.requests = []
    thread = threading.Thread(target=server.serve_forever,
                              daemon=True)
    thread.start()
    yield server
    server.shutdown()
    server.server_close()


def _base(server) -> str:
    return f"http://127.0.0.1:{server.server_address[1]}/v1"


def _client(server, **kw) -> BackendClient:
    kw.setdefault("timeout_seconds", 5.0)
    return BackendClient(
        BackendConfig.resolve(base_url=_base(server), **kw))


def _refused_base() -> str:
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    return f"http://127.0.0.1:{port}/v1"


# ---------------------------------------------------------------------------
# Config resolution
# ---------------------------------------------------------------------------

def test_config_precedence_argument_over_env_over_default():
    env = {"SI_GAIA_BACKEND_URL": "http://env.example:9/v1",
           "SI_GAIA_BACKEND_MODEL": "env-model",
           "SI_GAIA_BACKEND_TIMEOUT": "12"}
    cfg = BackendConfig.resolve(
        base_url="http://arg.example:1/v1", env=env)
    assert cfg.base_url == "http://arg.example:1/v1"
    assert cfg.sources["base_url"] == "argument"
    assert cfg.model == "env-model"
    assert cfg.sources["model"] == "environment"
    assert cfg.timeout_seconds == 12.0
    assert cfg.sources["timeout_seconds"] == "environment"

    bare = BackendConfig.resolve(env={})
    assert bare.base_url == "http://127.0.0.1:11434/v1"
    assert bare.model is None
    assert bare.api_key_env is None
    assert bare.timeout_seconds == 30.0
    assert set(bare.sources.values()) == {"default"}


def test_config_env_timeout_not_a_number_fails_loud():
    with pytest.raises(ValueError, match="SI_GAIA_BACKEND_TIMEOUT"):
        BackendConfig.resolve(
            env={"SI_GAIA_BACKEND_TIMEOUT": "soon"})


# ---------------------------------------------------------------------------
# Wire format against the real fixture
# ---------------------------------------------------------------------------

def test_list_models_parses(fixture_server):
    models = _client(fixture_server).list_models()
    assert [m["id"] for m in models] == [
        "fixture-model-1", "fixture-model-2"]
    assert fixture_server.requests[0]["path"] == "/v1/models"


def test_chat_completion_request_shape_and_parse(fixture_server):
    client = _client(fixture_server, model="fixture-model-1")
    payload = client.chat_completion(
        [{"role": "user", "content": "hello"}],
        temperature=0.5)
    assert payload["choices"][0]["message"]["content"] == \
        "fixture says hi"
    sent = json.loads(fixture_server.requests[0]["body"])
    assert fixture_server.requests[0]["path"] == \
        "/v1/chat/completions"
    assert sent["model"] == "fixture-model-1"
    assert sent["messages"] == [
        {"role": "user", "content": "hello"}]
    assert sent["stream"] is False
    assert sent["temperature"] == 0.5


def test_chat_completion_without_model_is_protocol_error_no_network(
        fixture_server):
    client = _client(fixture_server)  # no model anywhere
    with pytest.raises(BackendProtocolError, match="no model"):
        client.chat_completion(
            [{"role": "user", "content": "hello"}])
    assert fixture_server.requests == []


# ---------------------------------------------------------------------------
# Distinct, bounded failures
# ---------------------------------------------------------------------------

def test_timeout_fails_bounded_never_hangs(fixture_server):
    fixture_server.mode = "sleep"
    client = _client(fixture_server, timeout_seconds=0.3)
    started = time.monotonic()
    with pytest.raises(BackendUnreachableError):
        client.list_models()
    assert time.monotonic() - started < 3.0


def test_connection_refused_is_unreachable_error():
    client = BackendClient(BackendConfig.resolve(
        base_url=_refused_base(), timeout_seconds=2.0))
    with pytest.raises(BackendUnreachableError):
        client.list_models()


def test_malformed_json_is_protocol_error(fixture_server):
    fixture_server.mode = "garbage"
    with pytest.raises(BackendProtocolError):
        _client(fixture_server).list_models()


def test_http_500_is_http_error_with_status(fixture_server):
    fixture_server.mode = "http500"
    with pytest.raises(BackendHTTPError) as excinfo:
        _client(fixture_server).list_models()
    assert excinfo.value.status == 500


# ---------------------------------------------------------------------------
# The API key: used as a header, never surfaced
# ---------------------------------------------------------------------------

def test_api_key_sent_as_header_never_in_describe(
        fixture_server, monkeypatch):
    monkeypatch.setenv("SI133_TEST_KEY", "secret-value-133")
    cfg = BackendConfig.resolve(
        base_url=_base(fixture_server),
        api_key_env="SI133_TEST_KEY", timeout_seconds=5.0)
    assert cfg.api_key_is_set()
    assert "secret-value-133" not in json.dumps(cfg.describe())
    BackendClient(cfg).list_models()
    assert fixture_server.requests[0]["authorization"] == \
        "Bearer secret-value-133"


def test_probe_unreachable_report_is_honest_and_key_free(
        monkeypatch):
    monkeypatch.setenv("SI133_TEST_KEY", "secret-value-133")
    cfg = BackendConfig.resolve(
        base_url=_refused_base(), api_key_env="SI133_TEST_KEY",
        timeout_seconds=2.0)
    report = probe(cfg)
    assert report["reachable"] is False
    assert report["error_type"] == "BackendUnreachableError"
    assert report["config"]["api_key_set"] is True
    assert "secret-value-133" not in json.dumps(report)


def test_probe_reachable_lists_models(fixture_server):
    cfg = BackendConfig.resolve(base_url=_base(fixture_server),
                                timeout_seconds=5.0)
    report = probe(cfg)
    assert report["reachable"] is True
    assert report["models"] == [
        "fixture-model-1", "fixture-model-2"]


# ---------------------------------------------------------------------------
# The rewired consumer: defaults pinned to pre-SI-133 behaviour
# ---------------------------------------------------------------------------

def test_hearth_gateway_client_explicit_args_unchanged_by_env(
        monkeypatch):
    # Hostile environment: must not leak into an explicitly
    # constructed client (pre-SI-133 behaviour, pinned).
    monkeypatch.setenv("SI_GAIA_BACKEND_URL",
                       "http://elsewhere.example:9/v1")
    monkeypatch.setenv("SI_GAIA_BACKEND_MODEL", "env-model")
    transport = ReplayTransport([])
    client = HearthGatewayClient(
        "http://127.0.0.1:9", model="m", transport=transport)
    assert client.base_url == "http://127.0.0.1:9"
    assert client.model == "m"
    assert client.timeout_s == 30.0


def test_hearth_gateway_client_config_fallback():
    cfg = BackendConfig.resolve(
        base_url="http://cfg.example:2/v1", model="cfg-model",
        timeout_seconds=7.0, env={})
    client = HearthGatewayClient(config=cfg,
                                 transport=ReplayTransport([]))
    assert client.base_url == "http://cfg.example:2/v1"
    assert client.model == "cfg-model"
    assert client.timeout_s == 7.0
    # An explicit argument still beats the config.
    client2 = HearthGatewayClient(
        "http://arg.example:3/v1", config=cfg,
        transport=ReplayTransport([]))
    assert client2.base_url == "http://arg.example:3/v1"
    assert client2.model == "cfg-model"


def test_hearth_gateway_client_missing_url_resolves_env(
        monkeypatch):
    monkeypatch.setenv("SI_GAIA_BACKEND_URL",
                       "http://env.example:4/v1")
    client = HearthGatewayClient(transport=ReplayTransport([]))
    assert client.base_url == "http://env.example:4/v1"
    # ...while model/timeout keep their pre-SI-133 defaults.
    assert client.model is None
    assert client.timeout_s == 30.0
