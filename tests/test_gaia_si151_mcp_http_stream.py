"""SI-151 (MCP-HTTP-STREAM-1): the deferred SI-140
follow-ons for the governed MCP HTTP transport — a
standalone GET stream and session resumption — with the
SI-140 resolution discipline unchanged.

Coverage, all against LOCAL fixture servers on localhost
(http.server on an ephemeral port; no external network):

- POST-response SSE event ids are tracked as the client's
  Last-Event-ID resumption token;
- the standalone GET stream delivers server notifications
  AND a server-initiated request: both are counted and
  set aside in client.notifications, never answered (the
  fixture's POST log does not move during a stream read)
  and never executed;
- stream reads are bounded by an explicit event cap and
  can continue on the same stream;
- resumption: a stream reopened after a disconnect sends
  the tracked Last-Event-ID and the fixture replays only
  the events after it; an explicit token wins over the
  tracked one;
- a server offering no standalone stream (HTTP 405)
  fails closed as a protocol error;
- session resumption across client instances: a resumed
  client sends NO new initialize, re-runs tools/list,
  and continues the prior session; a session the server
  has forgotten fails closed; the resume arguments
  themselves are validated fail-closed;
- session termination: terminate_session() sends exactly
  one DELETE carrying the session header and closes the
  client; close() by default still sends NO DELETE (the
  SI-140 behaviour), termination on close is opt-in, and
  terminating a sessionless client is an honest False;
- governance is unchanged: governed pricing (SI-132)
  over a client that has used the GET stream still
  journals + ESCALATEs and never reaches tools/call, and
  governed execution (SI-138) after an admit-after-review
  resolution still performs exactly one tools/call with
  exactly the journaled arguments — resumption opens no
  parallel, weaker path.

The SI-140 suite passes unmodified alongside this file.
"""
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from si.bundle import init_bundle, load_bundle
from si.gaia import escalation_cli
from si.gaia.mcp_client import (
    McpClientError, McpProtocolError, McpTimeoutError,
    governed_call)
from si.gaia.mcp_exec import execute_resolved_mcp_call
from si.gaia.mcp_http import McpHttpClient
from si.gaia.queue import fold_queue
from si.journal import open_journal
from si.tiny_seed import seed_tiny_bundle

from si.bundle import (
    _anchor_checkpoint, _write_manifest, canonical_json,
    load_policy, sha256_hex)

JOURNALED_ARGS = {"text": "journaled-stream-text", "n": 3}
OPERATOR = "si-151-test-operator"
SESSION_ID = "si151-fixture-session"


# -- the local fixture server -------------------------------------------------

class _FixtureState:
    def __init__(self):
        self.methods = []
        self.get_last_event_ids = []
        self.delete_count = 0
        self.session_valid = True
        self.stream_events = []  # [(int id, dict message)]
        self._next_stream_id = 0
        self._next_post_id = 0
        self.lock = threading.Lock()

    def log(self, method):
        with self.lock:
            self.methods.append(method)

    def snapshot(self):
        with self.lock:
            return list(self.methods)

    def prime(self, message):
        with self.lock:
            self._next_stream_id += 1
            self.stream_events.append(
                (self._next_stream_id, message))
            return self._next_stream_id

    def next_post_id(self):
        with self.lock:
            self._next_post_id += 1
            return self._next_post_id

    def forget_session(self):
        with self.lock:
            self.session_valid = False


def _make_handler(state):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        daemon_threads = True

        def log_message(self, *a):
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
                        "serverInfo": {
                            "name": "fake-http-echo",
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
                return {"content": [{
                    "type": "text",
                    "text": json.dumps({"echoed": arguments})}],
                    "isError": False}
            return None

        def do_POST(self):
            path = self.path
            length = int(self.headers.get("Content-Length") or 0)
            raw = self.rfile.read(length) if length else b""
            if path not in ("/mcp-sse", "/mcp-json",
                            "/no-stream", "/mcp-nosession",
                            "/slow-stream"):
                self._send(404, "no such path", "text/plain")
                return
            try:
                message = json.loads(raw.decode("utf-8"))
            except Exception:
                self._send(400, "bad json", "text/plain")
                return
            method = message.get("method")
            state.log(str(method))
            if method == "initialize":
                with state.lock:
                    state.session_valid = True
            elif path != "/mcp-nosession" and (
                    not state.session_valid or
                    self.headers.get("Mcp-Session-Id")
                    != SESSION_ID):
                self._send(404, "unknown or forgotten session",
                           "text/plain")
                return
            if "id" not in message:
                self._send(202, "", "text/plain")
                return
            result = self._result_for(message)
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
            if method == "initialize" and \
                    path != "/mcp-nosession":
                headers["Mcp-Session-Id"] = SESSION_ID
            if path == "/mcp-sse":
                note = {"jsonrpc": "2.0",
                        "method": "notifications/progress",
                        "params": {"note": "fixture"}}
                sse = (
                    f"id: {state.next_post_id()}\n"
                    f"data: {json.dumps(note)}\n\n"
                    f"id: {state.next_post_id()}\n"
                    f"data: {json.dumps(body)}\n\n")
                self._send(200, sse, "text/event-stream", headers)
            else:
                self._send(200, json.dumps(body),
                           "application/json", headers)

        def do_GET(self):
            path = self.path
            if path == "/slow-stream":
                time.sleep(10)
                return
            if path == "/no-stream":
                self._send(405, "no standalone stream",
                           "text/plain")
                return
            if path != "/mcp-sse":
                self._send(404, "no such path", "text/plain")
                return
            if not state.session_valid or \
                    self.headers.get("Mcp-Session-Id") != SESSION_ID:
                self._send(400, "missing or wrong session id",
                           "text/plain")
                return
            last = self.headers.get("Last-Event-ID")
            with state.lock:
                state.get_last_event_ids.append(last)
                events = list(state.stream_events)
            after = int(last) if last else 0
            sse = "".join(
                f"id: {eid}\n"
                f"data: {json.dumps(message)}\n\n"
                for eid, message in events if eid > after)
            self._send(200, sse, "text/event-stream")

        def do_DELETE(self):
            if self.headers.get("Mcp-Session-Id") != SESSION_ID \
                    or not state.session_valid:
                self._send(404, "unknown session", "text/plain")
                return
            with state.lock:
                state.delete_count += 1
                state.session_valid = False
            self._send(200, "", "text/plain")

    return Handler


@pytest.fixture()
def http_server():
    state = _FixtureState()
    server = ThreadingHTTPServer(
        ("127.0.0.1", 0), _make_handler(state))
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever,
                     daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    yield base, state
    server.shutdown()
    server.server_close()


def _note(text):
    return {"jsonrpc": "2.0",
            "method": "notifications/progress",
            "params": {"note": text}}


# -- bundle fixtures (SI-132/SI-138 pattern, as in SI-140) ---------------------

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
            note="SI-151 test fixture: re-anchor after the "
                 "seed-time policy rewrite")
    finally:
        journal.close()
    _write_manifest(bundle_dir, updated)
    load_bundle(bundle_dir)
    return bundle_dir


@pytest.fixture()
def client_bundle(tmp_path):
    bundle_dir = init_bundle(str(tmp_path / "client.si"),
                             name="gaia-si151-client",
                             journal_backend="embedded")
    seed_tiny_bundle(bundle_dir)
    return _rewrite_policy(
        bundle_dir, ["mcp.call"],
        {"read": "admit", "write": "admit", "execute": "admit",
         "external": "escalate"})


# -- POST-stream event-id tracking ----------------------------------------------

def test_post_sse_event_ids_tracked_separately(http_server):
    base, _state = http_server
    with McpHttpClient(base + "/mcp-sse", timeout=30) as client:
        assert client.response_stream_last_event_id is not None
        after_handshake = int(
            client.response_stream_last_event_id)
        client.call_tool("fake_echo", {"text": "hi"})
        # Every POST SSE response carried ids for its
        # notification and its response: the tracker
        # advanced — and the GET-stream resumption token
        # was NOT polluted by POST-stream numbering.
        assert int(client.response_stream_last_event_id) \
            > after_handshake
        assert client.last_event_id is None


def test_last_event_id_starts_none_on_json_transport(http_server):
    base, _state = http_server
    with McpHttpClient(base + "/mcp-json", timeout=30) as client:
        assert client.last_event_id is None
        assert client.response_stream_last_event_id is None


# -- the standalone GET stream -----------------------------------------------------

def test_get_stream_set_aside_never_answered(http_server):
    base, state = http_server
    state.prime(_note("one"))
    state.prime({"jsonrpc": "2.0", "id": 99,
                 "method": "roots/list", "params": {}})
    state.prime(_note("three"))
    with McpHttpClient(base + "/mcp-sse", timeout=30) as client:
        posts_before = state.snapshot()
        notes_before = len(client.notifications)
        with client.open_stream() as stream:
            received = stream.read_events()
        assert [m.get("params", {}).get("note")
                for m in received
                if m.get("method") == "notifications/progress"] \
            == ["one", "three"]
        # The server-initiated request arrived and was set
        # aside like everything else.
        assert any(m.get("method") == "roots/list"
                   for m in received)
        assert len(client.notifications) == notes_before + 3
        assert stream.events_seen == 3
        assert client.last_event_id == "3"
        # Nothing was answered: no POST of any kind moved
        # while the stream was read.
        assert state.snapshot() == posts_before


def test_get_stream_reads_are_bounded_and_continue(http_server):
    base, state = http_server
    for i in range(5):
        state.prime(_note(f"n{i}"))
    with McpHttpClient(base + "/mcp-sse", timeout=30) as client:
        with client.open_stream() as stream:
            first = stream.read_events(max_events=2)
            assert len(first) == 2
            assert not stream.closed
            rest = stream.read_events()
            assert len(rest) == 3
            assert stream.closed  # EOF closed the stream
        assert client.last_event_id == "5"


def test_get_stream_resume_replays_only_missed(http_server):
    base, state = http_server
    state.prime(_note("a"))
    state.prime(_note("b"))
    with McpHttpClient(base + "/mcp-sse", timeout=30) as client:
        with client.open_stream() as stream:
            assert len(stream.read_events()) == 2
        assert client.last_event_id == "2"
        state.prime(_note("c"))
        state.prime(_note("d"))
        # Reopening sends the tracked token automatically;
        # the fixture replays only what came after it.
        with client.open_stream() as stream:
            received = stream.read_events()
        assert [m["params"]["note"] for m in received] == \
            ["c", "d"]
        assert state.get_last_event_ids[-1] == "2"
        assert client.last_event_id == "4"


def test_get_stream_explicit_token_wins(http_server):
    base, state = http_server
    for label in ("a", "b", "c"):
        state.prime(_note(label))
    with McpHttpClient(base + "/mcp-sse", timeout=30) as client:
        with client.open_stream(last_event_id="1") as stream:
            received = stream.read_events()
        assert [m["params"]["note"] for m in received] == \
            ["b", "c"]
        assert state.get_last_event_ids[-1] == "1"


def test_get_stream_not_offered_fails_closed(http_server):
    base, _state = http_server
    with McpHttpClient(base + "/no-stream", timeout=30) as client:
        with pytest.raises(McpProtocolError, match="405"):
            client.open_stream()


def test_get_stream_hang_times_out(http_server):
    base, _state = http_server
    with McpHttpClient(base + "/slow-stream", timeout=30) as client:
        started = time.monotonic()
        with pytest.raises((McpTimeoutError, McpProtocolError,
                            McpClientError)):
            client.open_stream(timeout=1.5)
        assert time.monotonic() - started < 15
        with pytest.raises(ValueError):
            client.open_stream(timeout=0)


# -- session resumption across instances ----------------------------------------------

def test_resume_session_continues_without_initialize(http_server):
    base, state = http_server
    url = base + "/mcp-sse"
    first = McpHttpClient(url, timeout=30)
    session_id = first.session_id
    assert session_id == SESSION_ID
    first.close()  # no DELETE by default: session survives
    methods_before = state.snapshot()
    with McpHttpClient(url, timeout=30, session_id=session_id,
                       resume_session=True,
                       protocol_version="2024-11-05") as client:
        assert client.session_id == SESSION_ID
        assert client.tool_names == ["fake_echo"]
        result = client.call_tool("fake_echo", {"text": "back"})
        echoed = json.loads(result["content"][0]["text"])
        assert echoed == {"echoed": {"text": "back"}}
    new_methods = state.snapshot()[len(methods_before):]
    # No second initialize, no initialized notification:
    # discovery and the call only.
    assert new_methods == ["tools/list", "tools/call"]


def test_resume_forgotten_session_fails_closed(http_server):
    base, state = http_server
    url = base + "/mcp-json"
    first = McpHttpClient(url, timeout=30)
    session_id = first.session_id
    first.close()
    state.forget_session()
    with pytest.raises(McpProtocolError):
        McpHttpClient(url, timeout=30, session_id=session_id,
                      resume_session=True)


@pytest.mark.parametrize("kwargs", [
    {"session_id": SESSION_ID},
    {"resume_session": True},
    {"protocol_version": "2024-11-05"},
])
def test_resume_arguments_validated_fail_closed(http_server, kwargs):
    base, _state = http_server
    with pytest.raises(ValueError):
        McpHttpClient(base + "/mcp-json", timeout=30, **kwargs)


# -- session termination ------------------------------------------------------------------

def test_terminate_session_deletes_once_and_closes(http_server):
    base, state = http_server
    client = McpHttpClient(base + "/mcp-json", timeout=30)
    assert client.terminate_session() is True
    assert client.session_terminated is True
    assert state.delete_count == 1
    # Already terminated: an honest False, no second DELETE.
    assert client.terminate_session() is False
    assert state.delete_count == 1
    with pytest.raises(McpProtocolError, match="closed"):
        client.call_tool("fake_echo", {"text": "x"})


def test_close_by_default_sends_no_delete(http_server):
    base, state = http_server
    with McpHttpClient(base + "/mcp-json", timeout=30):
        pass
    assert state.delete_count == 0
    assert state.session_valid is True


def test_terminate_on_close_is_opt_in(http_server):
    base, state = http_server
    client = McpHttpClient(base + "/mcp-json", timeout=30,
                           terminate_on_close=True)
    client.close()
    assert state.delete_count == 1
    assert client.session_terminated is True
    assert client.termination_error is None


def test_terminate_without_session_is_honest_false(http_server):
    base, state = http_server
    with McpHttpClient(base + "/mcp-nosession",
                       timeout=30) as client:
        assert client.session_id is None
        assert client.terminate_session() is False
    assert state.delete_count == 0


# -- governance unchanged (SI-132 pricing / SI-138 exec discipline) ----------------------

def _escalate(bundle_dir, client, arguments=None):
    report = governed_call(
        bundle_dir, client, "fake_echo",
        dict(JOURNALED_ARGS if arguments is None else arguments),
        reason="SI-151 test: governed echo invocation over "
               "HTTP/SSE with stream + resumption built",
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


def test_governed_pricing_after_stream_use_never_calls(
        client_bundle, http_server):
    base, state = http_server
    state.prime(_note("pre-pricing"))
    url = base + "/mcp-sse"
    with McpHttpClient(url, timeout=30) as client:
        with client.open_stream() as stream:
            stream.read_events()
        _report, _seq = _escalate(client_bundle, client)
    methods = state.snapshot()
    assert "tools/call" not in methods
    load_bundle(client_bundle)


def test_governed_exec_after_resolution_exactly_once(
        client_bundle, http_server):
    base, state = http_server
    url = base + "/mcp-sse"
    with McpHttpClient(url, timeout=30) as client:
        _report, intent_seq = _escalate(client_bundle, client)
    # No resolution yet: refusal, and the exec act contacts
    # nobody — resumption changes none of this.
    methods_before = state.snapshot()
    with pytest.raises(ValueError, match="no operator resolution"):
        execute_resolved_mcp_call(
            client_bundle, intent_seq, url=url,
            operator=OPERATOR, timeout=30)
    assert state.snapshot() == methods_before

    escalation_cli.resolve(client_bundle, intent_seq,
                           "admit-after-review", operator=OPERATOR)
    out = execute_resolved_mcp_call(
        client_bundle, intent_seq, url=url, operator=OPERATOR,
        timeout=30)
    assert out["status"] == "completed"
    assert out["executed"] is True
    assert out["transport"] == "http-sse"
    assert out["arguments"] == JOURNALED_ARGS
    methods = state.snapshot()
    assert methods.count("tools/call") == 1
    journal = open_journal(client_bundle)
    try:
        assert fold_queue(journal).by_seq[intent_seq].state == \
            "executed"
    finally:
        journal.close()
    second = execute_resolved_mcp_call(
        client_bundle, intent_seq, url=url, operator=OPERATOR,
        timeout=30)
    assert second["status"] == "already-executed"
    assert state.snapshot().count("tools/call") == 1
    load_bundle(client_bundle)
