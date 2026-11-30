"""SI-140 (MCP-HTTP-1): the HTTP/SSE (streamable HTTP)
transport for the governed MCP client — the transport
SI-132/SI-138 named NOT-built.

Coverage, all against LOCAL fixture servers on localhost
(http.server on an ephemeral port; no external network):

- raw transport round-trips in BOTH response modes: a
  single application/json response, and a text/event-stream
  response (a server notification event arrives before the
  response and is counted/set aside; the response event's
  data is split across two data: lines);
- session handling: the fixture assigns Mcp-Session-Id on
  initialize and REFUSES (HTTP 400) any later request that
  does not echo it — a completed round-trip proves the
  client stored and echoed it;
- the GOVERNED call (SI-132 pricing) over HTTP/SSE: an
  mcp.call intent is journaled and priced ESCALATE,
  executed is False, transport is named on the report, and
  the fixture's method log shows initialize + tools/list
  and NO tools/call;
- governed EXECUTION (SI-138) over HTTP/SSE: no resolution
  -> refusal with zero new wire lines (the server is never
  contacted); admit-after-review -> exactly one tools/call
  carrying exactly the journaled arguments, the outcome
  journaled, the fold reading executed; a second act
  dedups with no new wire lines;
- a transport failure OF the call (the fixture answers
  tools/call with HTTP 500) is journaled as the outcome
  and spends the shot, as over stdio;
- server identity honesty: a server whose handshake name
  differs from the journaled label is refused before any
  tools/call; the client's binding note states plainly
  what http cannot verify;
- fail-closed URL validation before any request: non-http
  scheme, userinfo in the URL, missing host, fragment,
  malformed port — and --url/--command are mutually
  exclusive in every parser (module + si CLI), while the
  exec act refuses both/neither transport configs;
- wire failure behaviour: a garbage body is a protocol
  error, a hanging endpoint times out (no hang), an HTTP
  error status is a protocol error, and a redirect is
  REFUSED, never followed.

Stdio behaviour is unchanged: the SI-132/SI-138 suites
cover it and are run unmodified alongside this file.
"""
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from si.bundle import init_bundle, load_bundle
from si.cli import build_parser as build_si_parser
from si.gaia import escalation_cli, mcp_client, mcp_exec
from si.gaia.mcp_client import (
    McpClientError, McpProtocolError, McpTimeoutError,
    governed_call)
from si.gaia.mcp_exec import execute_resolved_mcp_call
from si.gaia.mcp_http import (
    HTTP_BINDING_NOTE, McpHttpClient, list_server_tools_http,
    validate_server_url)
from si.gaia.queue import fold_queue
from si.journal import open_journal
from si.tiny_seed import seed_tiny_bundle

# Reuse SI-132/SI-138's bundle-fixture pattern verbatim in
# shape: rewrite the bundle's own policy at seed time.
from si.bundle import (
    _anchor_checkpoint, _write_manifest, canonical_json,
    load_policy, sha256_hex)

JOURNALED_ARGS = {"text": "journaled-http-text", "n": 7}
OPERATOR = "si-140-test-operator"
SESSION_ID = "si140-fixture-session"


# -- the local fixture server -------------------------------------------------

class _FixtureState:
    def __init__(self, server_name="fake-http-echo"):
        self.server_name = server_name
        self.methods = []
        self.call_arguments = []
        self.lock = threading.Lock()

    def log(self, method, arguments=None):
        with self.lock:
            self.methods.append(method)
            if arguments is not None:
                self.call_arguments.append(arguments)

    def snapshot(self):
        with self.lock:
            return list(self.methods), list(self.call_arguments)


def _make_handler(state):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        daemon_threads = True

        def log_message(self, *a):  # silence the server log
            pass

        def _send(self, status, body, content_type,
                  extra_headers=None):
            payload = body.encode("utf-8") \
                if isinstance(body, str) else body
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(payload)))
            for key, value in (extra_headers or {}).items():
                self.send_header(key, value)
            self.end_headers()
            if payload:
                self.wfile.write(payload)

        def _result_for(self, message):
            method = message.get("method")
            params = message.get("params") or {}
            if method == "initialize":
                return {"protocolVersion": "2024-11-05",
                        "capabilities": {"tools": {}},
                        "serverInfo": {"name": state.server_name,
                                       "version": "0"}}
            if method == "tools/list":
                return {"tools": [{
                    "name": "fake_echo",
                    "description": "Read-only echo fixture tool.",
                    "inputSchema": {
                        "type": "object",
                        "properties": {
                            "text": {"type": "string"}}}}]}
            if method == "tools/call":
                arguments = params.get("arguments") or {}
                with state.lock:
                    state.call_arguments.append(arguments)
                if arguments.get("text") == "die":
                    return None  # sentinel: HTTP 500 below
                return {"content": [{
                    "type": "text",
                    "text": json.dumps({"echoed": arguments})}],
                    "isError": False}
            if method == "ping":
                return {}
            return None

        def do_POST(self):
            path = self.path
            if path == "/redirect":
                self._send(302, "", "text/plain",
                           {"Location": "/mcp-json"})
                return
            if path == "/hang":
                time.sleep(10)
                return
            length = int(self.headers.get("Content-Length") or 0)
            raw = self.rfile.read(length) if length else b""
            if path == "/garbage":
                self._send(200, "this is not json",
                           "application/json")
                return
            if path not in ("/mcp-json", "/mcp-sse"):
                self._send(404, "no such path", "text/plain")
                return
            try:
                message = json.loads(raw.decode("utf-8"))
            except Exception:
                self._send(400, "bad json", "text/plain")
                return
            method = message.get("method")
            state.log(str(method))
            is_notification = "id" not in message
            # Session discipline: after initialize assigns
            # the session, every later message must echo it.
            if method != "initialize" and \
                    self.headers.get("Mcp-Session-Id") != SESSION_ID:
                self._send(400, "missing or wrong session id",
                           "text/plain")
                return
            if is_notification:
                self._send(202, "", "text/plain")
                return
            result = self._result_for(message)
            if method == "tools/call" and result is None:
                self._send(500, "fixture call failure",
                           "text/plain")
                return
            if result is None:
                body = {"jsonrpc": "2.0", "id": message["id"],
                        "error": {"code": -32601,
                                  "message": "method not found"}}
                self._send(200, json.dumps(body),
                           "application/json")
                return
            body = {"jsonrpc": "2.0", "id": message["id"],
                    "result": result}
            headers = {}
            if method == "initialize":
                headers["Mcp-Session-Id"] = SESSION_ID
            if path == "/mcp-sse":
                notification = {
                    "jsonrpc": "2.0",
                    "method": "notifications/progress",
                    "params": {"note": "fixture notification"}}
                payload = json.dumps(body)
                # Split the response JSON across two data:
                # lines at a whitespace boundary (SSE joins
                # them with a newline).
                cut = payload.index(", ")
                sse = (
                    ": fixture keep-alive\n\n"
                    "event: message\n"
                    f"data: {json.dumps(notification)}\n\n"
                    "event: message\n"
                    f"data: {payload[:cut + 1]}\n"
                    f"data: {payload[cut + 1:]}\n\n")
                self._send(200, sse, "text/event-stream", headers)
            else:
                self._send(200, json.dumps(body),
                           "application/json", headers)

    return Handler


@pytest.fixture()
def http_server():
    """Start a fixture server; yields (base_url, state).
    Paths: /mcp-json (JSON responses), /mcp-sse (SSE
    responses), /garbage, /hang, /redirect."""
    state = _FixtureState()
    server = ThreadingHTTPServer(
        ("127.0.0.1", 0), _make_handler(state))
    server.daemon_threads = True
    thread = threading.Thread(target=server.serve_forever,
                              daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    yield base, state
    server.shutdown()
    server.server_close()


# -- bundle fixtures (SI-132/SI-138 pattern) ------------------------------------

def _rewrite_policy(bundle_dir, allowed_tools, class_policy):
    policy = load_policy(bundle_dir)
    policy["allowed_tools"] = list(allowed_tools)
    policy["tool_class_policy"] = dict(class_policy)
    policy_bytes = canonical_json(policy)
    with open(bundle_dir + "/policy.json", "wb") as f:
        f.write(policy_bytes)
    with open(bundle_dir + "/manifest.json", "rb") as f:
        manifest = json.loads(f.read().decode("utf-8"))
    manifest["constitution"] = dict(manifest["constitution"])
    manifest["constitution"]["policy_hash"] = \
        "sha256:" + sha256_hex(policy_bytes)
    _write_manifest(bundle_dir, manifest)
    journal = open_journal(bundle_dir)
    try:
        updated = _anchor_checkpoint(
            journal, manifest, manifest["head"],
            note="SI-140 test fixture: re-anchor after the "
                 "seed-time policy rewrite")
    finally:
        journal.close()
    _write_manifest(bundle_dir, updated)
    load_bundle(bundle_dir)
    return bundle_dir


@pytest.fixture()
def client_bundle(tmp_path):
    bundle_dir = init_bundle(str(tmp_path / "client.si"),
                             name="gaia-si140-client",
                             journal_backend="embedded")
    seed_tiny_bundle(bundle_dir)
    return _rewrite_policy(
        bundle_dir, ["mcp.call"],
        {"read": "admit", "write": "admit", "execute": "admit",
         "external": "escalate"})


def _tip(bundle_dir):
    journal = open_journal(bundle_dir)
    try:
        return journal.tip()
    finally:
        journal.close()


def _fold_state(bundle_dir, intent_seq):
    journal = open_journal(bundle_dir)
    try:
        return fold_queue(journal).by_seq.get(intent_seq)
    finally:
        journal.close()


def _escalate_http(bundle_dir, url, arguments=None):
    """One real governed call over HTTP: priced ESCALATE.
    Returns (report, intent_seq)."""
    with McpHttpClient(url, timeout=30) as client:
        report = governed_call(
            bundle_dir, client, "fake_echo",
            dict(JOURNALED_ARGS if arguments is None else arguments),
            reason="SI-140 test: governed echo invocation "
                   "over HTTP/SSE",
            operator=OPERATOR)
    assert report["verdict"] == "ESCALATE"
    assert report["executed"] is False
    journal = open_journal(bundle_dir)
    try:
        rows = journal.backend.find(
            "self_edits", filter={"edit_id": report["edit_id"]},
            limit=1)
        return report, rows[0]["seq"]
    finally:
        journal.close()


# -- raw transport round-trips -----------------------------------------------------

def test_http_json_round_trip_and_session(http_server):
    base, state = http_server
    with McpHttpClient(base + "/mcp-json", timeout=30) as client:
        assert client.server_name == "fake-http-echo"
        assert client.server_info["name"] == "fake-http-echo"
        assert client.protocol_version == "2024-11-05"
        assert client.transport == "http-sse"
        # The fixture assigned a session and 400s any later
        # request that does not echo it: reaching tools/list
        # and tools/call at all proves the echo.
        assert client.session_id == SESSION_ID
        assert client.tool_names == ["fake_echo"]
        result = client.call_tool("fake_echo", {"text": "hi"})
        assert result["isError"] is False
        echoed = json.loads(result["content"][0]["text"])
        assert echoed == {"echoed": {"text": "hi"}}
    methods, _ = state.snapshot()
    assert methods == ["initialize", "notifications/initialized",
                       "tools/list", "tools/call"]


def test_http_sse_round_trip_notification_set_aside(http_server):
    base, state = http_server
    with McpHttpClient(base + "/mcp-sse", timeout=30) as client:
        assert client.tool_names == ["fake_echo"]
        result = client.call_tool("fake_echo", {"text": "sse"})
        echoed = json.loads(result["content"][0]["text"])
        assert echoed == {"echoed": {"text": "sse"}}
        # The fixture sent one progress notification before
        # EVERY response on the SSE stream (initialize,
        # tools/list, tools/call): counted, set aside,
        # never acted on.
        assert len(client.notifications) == 3
        assert all(n.get("method") == "notifications/progress"
                   for n in client.notifications)


def test_list_server_tools_http(http_server):
    base, _state = http_server
    report = list_server_tools_http(base + "/mcp-sse", timeout=30)
    assert report["server"] == "fake-http-echo"
    assert report["transport"] == "http-sse"
    assert report["session_id_assigned"] is True
    assert [t["name"] for t in report["tools"]] == ["fake_echo"]
    assert "nothing was called" in report["scope"]


# -- governed pricing over HTTP -------------------------------------------------------

def test_governed_call_over_http_escalates_and_never_calls(
        client_bundle, http_server):
    base, state = http_server
    report, _seq = _escalate_http(
        client_bundle, base + "/mcp-sse")
    assert report["transport"] == "http-sse"
    assert report["server"] == "fake-http-echo"
    methods, _ = state.snapshot()
    # Discovery only on the wire: the governed call priced
    # the intent and did NOT reach tools/call.
    assert "tools/call" not in methods
    assert methods.count("initialize") == 1
    load_bundle(client_bundle)


# -- governed execution over HTTP ---------------------------------------------------------

def test_exec_over_http_requires_resolution_and_contacts_nobody(
        client_bundle, http_server):
    base, state = http_server
    url = base + "/mcp-sse"
    _report, intent_seq = _escalate_http(client_bundle, url)
    methods_before, _ = state.snapshot()
    tip_before = _tip(client_bundle)
    with pytest.raises(ValueError, match="no operator resolution"):
        execute_resolved_mcp_call(
            client_bundle, intent_seq, url=url,
            operator=OPERATOR, timeout=30)
    methods_after, _ = state.snapshot()
    assert methods_after == methods_before
    assert _tip(client_bundle) == tip_before


def test_exec_over_http_after_admit_calls_once_journaled_args(
        client_bundle, http_server):
    base, state = http_server
    url = base + "/mcp-sse"
    report, intent_seq = _escalate_http(client_bundle, url)
    entry = escalation_cli.resolve(
        client_bundle, intent_seq, "admit-after-review",
        operator=OPERATOR)
    methods_before, _ = state.snapshot()

    out = execute_resolved_mcp_call(
        client_bundle, intent_seq, url=url, operator=OPERATOR,
        timeout=30)

    assert out["status"] == "completed"
    assert out["executed"] is True
    assert out["transport"] == "http-sse"
    assert out["server_url"] == url
    assert "http provides no" in out["server_binding"] or \
        "no transport authentication" in out["server_binding"]
    assert out["resolution_seq"] == entry["seq"]
    assert out["arguments"] == JOURNALED_ARGS
    assert out["execution"]["transport"] == "http-sse"
    # Exactly one tools/call in this act, carrying exactly
    # the journaled arguments.
    methods_after, call_args = state.snapshot()
    new_methods = methods_after[len(methods_before):]
    assert new_methods.count("tools/call") == 1
    assert call_args[-1] == JOURNALED_ARGS
    echoed = json.loads(
        out["execution"]["result"]["content"][0]["text"])
    assert echoed == {"echoed": JOURNALED_ARGS}
    # The fold reads executed; the bundle verifies.
    assert _fold_state(client_bundle, intent_seq).state == \
        "executed"
    load_bundle(client_bundle)

    # A second act dedups: no new wire lines at all.
    second = execute_resolved_mcp_call(
        client_bundle, intent_seq, url=url, operator=OPERATOR,
        timeout=30)
    assert second["status"] == "already-executed"
    assert second["deduped"] is True
    methods_final, _ = state.snapshot()
    assert methods_final == methods_after
    assert methods_final.count("tools/call") == 1


def test_exec_over_http_transport_failure_spends_the_shot(
        client_bundle, http_server):
    base, state = http_server
    url = base + "/mcp-json"
    _report, intent_seq = _escalate_http(
        client_bundle, url, arguments={"text": "die"})
    escalation_cli.resolve(client_bundle, intent_seq,
                           "admit-after-review", operator=OPERATOR)
    out = execute_resolved_mcp_call(
        client_bundle, intent_seq, url=url, operator=OPERATOR,
        timeout=30)
    # The fixture answered the one call with HTTP 500: the
    # failure is the journaled outcome and the shot is spent.
    assert out["status"] == "failed"
    assert out["executed"] is True
    assert "McpProtocolError" in out["execution"]["error"]
    assert _fold_state(client_bundle, intent_seq).state == \
        "executed"
    second = execute_resolved_mcp_call(
        client_bundle, intent_seq, url=url, operator=OPERATOR,
        timeout=30)
    assert second["status"] == "already-executed"
    assert second["outcome_status"] == "failed"
    methods, _ = state.snapshot()
    assert methods.count("tools/call") == 1


def test_exec_over_http_refuses_a_different_identity(
        client_bundle, http_server):
    base, state = http_server
    url = base + "/mcp-json"
    _report, intent_seq = _escalate_http(client_bundle, url)
    escalation_cli.resolve(client_bundle, intent_seq,
                           "admit-after-review", operator=OPERATOR)
    # A second fixture server reporting another name.
    other_state = _FixtureState(server_name="other-server")
    other = ThreadingHTTPServer(
        ("127.0.0.1", 0), _make_handler(other_state))
    other.daemon_threads = True
    threading.Thread(target=other.serve_forever,
                     daemon=True).start()
    try:
        other_url = (f"http://127.0.0.1:"
                     f"{other.server_address[1]}/mcp-json")
        tip_before = _tip(client_bundle)
        with pytest.raises(ValueError, match="identifies as"):
            execute_resolved_mcp_call(
                client_bundle, intent_seq, url=other_url,
                operator=OPERATOR, timeout=30)
        other_methods, _ = other_state.snapshot()
        assert "tools/call" not in other_methods
        assert _tip(client_bundle) == tip_before
    finally:
        other.shutdown()
        other.server_close()


# -- identity honesty + URL validation ------------------------------------------------------

def test_binding_note_states_what_http_cannot_verify():
    assert "no transport" in HTTP_BINDING_NOTE and \
        "authentication" in HTTP_BINDING_NOTE
    assert "self-reported" in HTTP_BINDING_NOTE
    assert "does not" not in HTTP_BINDING_NOTE  # phrasing pin:
    # the note names https TLS verification as hostname-only
    assert "hostname" in HTTP_BINDING_NOTE
    assert McpHttpClient.server_binding_note == HTTP_BINDING_NOTE


@pytest.mark.parametrize("bad", [
    "ftp://127.0.0.1:9000/mcp",
    "http://user:pass@127.0.0.1:9000/mcp",
    "http:///mcp",
    "http://127.0.0.1:9000/mcp#frag",
    "http://127.0.0.1:notaport/mcp",
    "",
    "not a url",
])
def test_validate_server_url_refuses_fail_closed(bad):
    with pytest.raises(ValueError):
        validate_server_url(bad)
    with pytest.raises(ValueError):
        McpHttpClient(bad, timeout=5)


def test_validate_server_url_accepts_http_and_https():
    assert validate_server_url("http://127.0.0.1:1/mcp") == \
        "http://127.0.0.1:1/mcp"
    assert validate_server_url("https://example.invalid/mcp") == \
        "https://example.invalid/mcp"


def test_exec_refuses_both_or_neither_transport(
        client_bundle, http_server):
    base, state = http_server
    url = base + "/mcp-json"
    _report, intent_seq = _escalate_http(client_bundle, url)
    escalation_cli.resolve(client_bundle, intent_seq,
                           "admit-after-review", operator=OPERATOR)
    methods_before, _ = state.snapshot()
    with pytest.raises(ValueError, match="exactly one"):
        execute_resolved_mcp_call(
            client_bundle, intent_seq, url=url,
            command=["python3", "-c", "pass"],
            operator=OPERATOR, timeout=30)
    with pytest.raises(ValueError, match="exactly one"):
        execute_resolved_mcp_call(
            client_bundle, intent_seq,
            operator=OPERATOR, timeout=30)
    methods_after, _ = state.snapshot()
    assert methods_after == methods_before


# -- wire failure behaviour ---------------------------------------------------------------------

def test_garbage_http_body_is_a_protocol_error(http_server):
    base, _state = http_server
    with pytest.raises(McpProtocolError):
        McpHttpClient(base + "/garbage", timeout=10)


def test_hanging_http_server_times_out(http_server):
    base, _state = http_server
    started = time.monotonic()
    with pytest.raises((McpTimeoutError, McpProtocolError,
                        McpClientError)):
        McpHttpClient(base + "/hang", timeout=1.5)
    assert time.monotonic() - started < 15


def test_http_error_status_is_a_protocol_error(http_server):
    base, _state = http_server
    with pytest.raises(McpProtocolError, match="HTTP 404"):
        McpHttpClient(base + "/no-such-path", timeout=10)


def test_redirect_is_refused_never_followed(http_server):
    base, state = http_server
    with pytest.raises(McpProtocolError, match="HTTP 302"):
        McpHttpClient(base + "/redirect", timeout=10)
    methods, _ = state.snapshot()
    assert methods == []  # the redirect target was never hit


def test_unreachable_http_server_fails_cleanly():
    # Port 1 on localhost: nothing listens there in tests.
    with pytest.raises(McpClientError):
        McpHttpClient("http://127.0.0.1:1/mcp", timeout=5)


# -- CLI parsers ---------------------------------------------------------------------------------------

def test_cli_parsers_accept_url_and_refuse_both_transports(
        client_bundle):
    args = build_si_parser().parse_args([
        "gaia-mcp-call", client_bundle, "--url",
        "http://127.0.0.1:9/mcp", "--tool", "fake_echo",
        "--reason", "SI-140 wiring"])
    assert args.url == "http://127.0.0.1:9/mcp"
    assert args.command is None
    args = build_si_parser().parse_args([
        "gaia-mcp-exec", client_bundle, "42", "--url",
        "http://127.0.0.1:9/mcp", "--operator", OPERATOR])
    assert args.url == "http://127.0.0.1:9/mcp"
    assert args.command is None
    for argv in (
            ["gaia-mcp-call", client_bundle, "--url",
             "http://127.0.0.1:9/mcp", "--command", "x"],
            ["gaia-mcp-exec", client_bundle, "42", "--url",
             "http://127.0.0.1:9/mcp", "--command", "x",
             "--operator", OPERATOR]):
        with pytest.raises(SystemExit):
            build_si_parser().parse_args(argv)
    module_call = mcp_client.build_parser().parse_args([
        client_bundle, "--url", "http://127.0.0.1:9/mcp",
        "--list"])
    assert module_call.url == "http://127.0.0.1:9/mcp"
    assert module_call.command is None
    module_exec = mcp_exec.build_parser().parse_args([
        client_bundle, "42", "--url", "http://127.0.0.1:9/mcp",
        "--operator", OPERATOR])
    assert module_exec.url == "http://127.0.0.1:9/mcp"
    # The exec surfaces still have no --tool/--args: journaled
    # args only, on this transport too.
    with pytest.raises(SystemExit):
        mcp_exec.build_parser().parse_args([
            client_bundle, "42", "--url",
            "http://127.0.0.1:9/mcp", "--args", "{}"])
    # --server-arg cannot accompany --url in the exec act.
    from si.gaia.mcp_exec import execute as exec_execute
    ns = mcp_exec.build_parser().parse_args([
        client_bundle, "42", "--url", "http://127.0.0.1:9/mcp",
        "--operator", OPERATOR])
    ns.server_arg = ["stray"]
    assert exec_execute(ns) == 1
