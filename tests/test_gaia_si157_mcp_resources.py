"""SI-157 (MCP-RESOURCES-1): governed MCP resources —
resources/list + resources/read on the client, the
governed mcp.read_resource proposal, and governed
execution after operator escalation resolution, under
SI-138's discipline rule for rule.

Coverage, against REAL MCP server subprocesses (logging
fixture servers) and an in-process HTTP fixture server:

- the stdio client's raw resources/list + resources/read
  (verbatim definitions and contents), and the HTTP
  client's same surface over SI-140's transport;
- the governed proposal journals an mcp.read_resource
  intent (server label + URI in full) priced ESCALATE and
  does NOT read; an unoffered URI is refused before
  journaling;
- the registry gains exactly the one name
  mcp.read_resource (external, no live set), and no
  discovered resource is registered;
- exec with NO resolution refuses and never contacts the
  server; a `reject` resolution refuses forever;
- exec after admit-after-review performs exactly one
  resources/read with the journaled URI, journals the
  outcome as a tool_result (verdict unrewritten, contents
  hashed + sized), and the fold reads the intent executed;
- a second exec act dedups — still exactly one read;
- identity mismatch and a no-longer-offered URI refuse
  before any resources/read, journaling nothing;
- a transport failure mid-read is journaled and spends
  the shot;
- the act refuses non-mcp.read_resource intents (and
  SI-138's act refuses a resource intent); an anonymous
  operator is refused; no --uri flag or parameter exists.
"""
import inspect
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from si.bundle import (
    _anchor_checkpoint, _write_manifest, canonical_json,
    init_bundle, load_bundle, load_policy, sha256_hex)
from si.cli import build_parser as build_si_parser
from si.cli import (
    cmd_gaia_mcp_exec_resource)
from si.gaia import escalation_cli, mcp_exec, mcp_resource_exec
from si.gaia.mcp_client import (
    McpClient, governed_call, governed_read_resource)
from si.gaia.mcp_exec import execute_resolved_mcp_call
from si.gaia.mcp_http import McpHttpClient
from si.gaia.mcp_resource_exec import (
    execute_resolved_mcp_resource_read)
from si.gaia.queue import fold_queue
from si.gaia.registry import (
    LIVE_TOOLS_B2, LIVE_TOOLS_B3, MCP_TOOL_NAMES, REGISTRY,
    SEAM_CROSSING_TOOLS, get_tool, validate_args)
from si.journal import open_journal
from si.tiny_seed import seed_tiny_bundle


URI_ONE = "test://doc/one"
URI_TWO = "test://doc/two"
OPERATOR = "si-157-test-operator"

_RESOURCES = [
    {"uri": URI_ONE, "name": "Doc One",
     "mimeType": "text/plain"},
    {"uri": URI_TWO, "name": "Doc Two",
     "mimeType": "text/plain"},
]


# -- fake stdio server (a real subprocess, tiny script) ----------------------

def _server_source(name, resources, die_on_read=False):
    return '''
import json
import os
import sys

log_path = sys.argv[1]
RESOURCES = %r

def log(method):
    with open(log_path, "a", encoding="utf-8") as fh:
        fh.write(method + "\\n")

for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    message = json.loads(line)
    method = message.get("method")
    log(str(method))
    if "id" not in message:
        continue
    if method == "initialize":
        result = {"protocolVersion": "2024-11-05",
                  "capabilities": {"tools": {},
                                   "resources": {}},
                  "serverInfo": {"name": %r,
                                 "version": "0"}}
    elif method == "tools/list":
        result = {"tools": [{
            "name": "fake_echo",
            "description": "Read-only echo fixture tool.",
            "inputSchema": {"type": "object",
                            "properties": {
                                "text": {"type": "string"}}}}]}
    elif method == "tools/call":
        params = message.get("params") or {}
        result = {"content": [{"type": "text", "text": json.dumps(
            {"echoed": params.get("arguments") or {}})}],
            "isError": False}
    elif method == "resources/list":
        result = {"resources": RESOURCES}
    elif method == "resources/read":
        %s
        params = message.get("params") or {}
        uri = params.get("uri")
        result = {"contents": [{
            "uri": uri, "mimeType": "text/plain",
            "text": "contents of " + str(uri)}]}
    elif method == "ping":
        result = {}
    else:
        sys.stdout.write(json.dumps({
            "jsonrpc": "2.0", "id": message["id"],
            "error": {"code": -32601,
                      "message": "method not found"}}) + "\\n")
        sys.stdout.flush()
        continue
    sys.stdout.write(json.dumps({
        "jsonrpc": "2.0", "id": message["id"],
        "result": result}) + "\\n")
    sys.stdout.flush()
''' % (resources, name,
       "os._exit(1)" if die_on_read else "pass")


def _write_script(tmp_path, name, source):
    path = tmp_path / name
    path.write_text(source)
    return str(path)


@pytest.fixture()
def resource_server(tmp_path):
    """(script_path, log_path) for the logging resource
    server whose handshake name is 'fake-resources' and
    which offers URI_ONE + URI_TWO."""
    log_path = str(tmp_path / "methods.log")
    script = _write_script(
        tmp_path, "fake_resource_server.py",
        _server_source("fake-resources", _RESOURCES))
    return script, log_path


# -- bundle fixture (SI-138's pattern) ----------------------------------------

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
            note="SI-157 test fixture: re-anchor after the "
                 "seed-time policy rewrite")
    finally:
        journal.close()
    _write_manifest(bundle_dir, updated)
    load_bundle(bundle_dir)
    return bundle_dir


@pytest.fixture()
def client_bundle(tmp_path):
    """A tiny bundle whose policy allows mcp.call and
    mcp.read_resource with the external class at its RFC
    default (escalate)."""
    bundle_dir = init_bundle(str(tmp_path / "client.si"),
                             name="gaia-si157-client",
                             journal_backend="embedded")
    seed_tiny_bundle(bundle_dir)
    return _rewrite_policy(
        bundle_dir, ["mcp.call", "mcp.read_resource"],
        {"read": "admit", "write": "admit", "execute": "admit",
         "external": "escalate"})


# -- helpers ---------------------------------------------------------------------

def _tip(bundle_dir):
    journal = open_journal(bundle_dir)
    try:
        return journal.tip()
    finally:
        journal.close()


def _methods(log_path):
    path = Path(log_path)
    return path.read_text().splitlines() if path.exists() else []


def _fold_state(bundle_dir, intent_seq):
    journal = open_journal(bundle_dir)
    try:
        return fold_queue(journal).by_seq.get(intent_seq)
    finally:
        journal.close()


def _intent_seq(bundle_dir, edit_id):
    journal = open_journal(bundle_dir)
    try:
        rows = journal.backend.find(
            "self_edits", filter={"edit_id": edit_id},
            limit=1)
        return rows[0]["seq"]
    finally:
        journal.close()


def _propose(bundle_dir, script, log_path, uri=URI_ONE):
    """One real governed resource-read proposal: the
    mcp.read_resource intent is journaled and priced
    ESCALATE. Returns (report, intent_seq)."""
    with McpClient([sys.executable, script, log_path],
                   timeout=60) as client:
        report = governed_read_resource(
            bundle_dir, client, uri,
            reason="SI-157 test: governed resource read",
            operator=OPERATOR)
    assert report["verdict"] == "ESCALATE"
    assert report["executed"] is False
    return report, _intent_seq(bundle_dir, report["edit_id"])


def _exec(bundle_dir, intent_seq, script, log_path, **kw):
    return execute_resolved_mcp_resource_read(
        bundle_dir, intent_seq,
        command=[sys.executable, script, log_path],
        operator=OPERATOR, timeout=60, **kw)


# -- the raw client surface -----------------------------------------------------

def test_stdio_client_lists_and_reads_resources(resource_server):
    script, log_path = resource_server
    with McpClient([sys.executable, script, log_path],
                   timeout=60) as client:
        assert client.resources == []  # lazy: not yet listed
        resources = client.list_resources()
        assert resources == _RESOURCES
        assert client.resource_uris == [URI_ONE, URI_TWO]
        result = client.read_resource(URI_ONE)
    assert result == {"contents": [{
        "uri": URI_ONE, "mimeType": "text/plain",
        "text": "contents of " + URI_ONE}]}
    assert _methods(log_path).count("resources/list") == 1
    assert _methods(log_path).count("resources/read") == 1


# -- the governed proposal ---------------------------------------------------------

def test_governed_proposal_journals_intent_and_does_not_read(
        client_bundle, resource_server):
    script, log_path = resource_server
    report, intent_seq = _propose(
        client_bundle, script, log_path)
    assert report["server"] == "fake-resources"
    assert report["uri"] == URI_ONE
    assert report["transport"] == "stdio"
    # The proposal discovered resources but never read one.
    assert "resources/list" in _methods(log_path)
    assert "resources/read" not in _methods(log_path)
    # The journaled intent carries the full proposal:
    # server label + URI, nothing hidden.
    journal = open_journal(client_bundle)
    try:
        rows = journal.backend.find(
            "self_edits",
            filter={"edit_id": report["edit_id"]}, limit=1)
        intent = rows[0]["intent"]
    finally:
        journal.close()
    assert intent["tool"] == "mcp.read_resource"
    assert intent["args"] == {
        "server": "fake-resources", "uri": URI_ONE}
    state = _fold_state(client_bundle, intent_seq)
    assert state.state == "escalated"
    assert state.tool == "mcp.read_resource"
    load_bundle(client_bundle)


def test_governed_proposal_refuses_an_unoffered_uri(
        client_bundle, resource_server):
    script, log_path = resource_server
    tip_before = _tip(client_bundle)
    with McpClient([sys.executable, script, log_path],
                   timeout=60) as client:
        with pytest.raises(ValueError, match="unoffered"):
            governed_read_resource(
                client_bundle, client, "test://doc/nope",
                reason="SI-157 test: unoffered URI",
                operator=OPERATOR)
    assert _tip(client_bundle) == tip_before
    assert "resources/read" not in _methods(log_path)


# -- the registry slice --------------------------------------------------------------

def test_read_resource_registration():
    spec = get_tool("mcp.read_resource")
    assert spec is not None
    assert spec.consequence_class == "external"
    assert spec.reversibility == "one-way"
    assert spec.introduced_by == "SI-157/MCP-RESOURCES-1"
    assert "mcp.read_resource" not in LIVE_TOOLS_B2
    assert "mcp.read_resource" not in LIVE_TOOLS_B3
    assert "mcp.read_resource" not in SEAM_CROSSING_TOOLS
    assert MCP_TOOL_NAMES == frozenset(
        {"mcp.call", "mcp.read_resource"})
    # The args schema prices the read: server + URI
    # required, nothing undeclared rides along.
    assert validate_args(spec, {
        "server": "fake-resources", "uri": URI_ONE}) == []
    assert validate_args(spec, {"server": "fake-resources"})
    assert validate_args(spec, {
        "server": "fake-resources", "uri": URI_ONE,
        "surprise": True})
    # Discovered resources are NOT registered: the fake
    # server's URIs are not tool names.
    assert URI_ONE not in REGISTRY
    assert URI_TWO not in REGISTRY


# -- (a) no resolution ------------------------------------------------------------------

def test_exec_refuses_without_resolution_and_never_contacts_server(
        client_bundle, resource_server):
    script, log_path = resource_server
    _report, intent_seq = _propose(
        client_bundle, script, log_path)
    assert _fold_state(client_bundle, intent_seq).state == \
        "escalated"
    log_before = _methods(log_path)
    tip_before = _tip(client_bundle)
    with pytest.raises(ValueError, match="no operator resolution"):
        _exec(client_bundle, intent_seq, script, log_path)
    assert _methods(log_path) == log_before
    assert _tip(client_bundle) == tip_before


# -- (b) reject resolution ------------------------------------------------------------------

def test_exec_refuses_reject_resolution_forever(
        client_bundle, resource_server):
    script, log_path = resource_server
    _report, intent_seq = _propose(
        client_bundle, script, log_path)
    escalation_cli.resolve(client_bundle, intent_seq, "reject",
                           operator=OPERATOR)
    log_before = _methods(log_path)
    tip_before = _tip(client_bundle)
    for _attempt in range(2):
        with pytest.raises(ValueError, match="resolved 'reject'"):
            _exec(client_bundle, intent_seq, script, log_path)
    assert _methods(log_path) == log_before
    assert "resources/read" not in _methods(log_path)
    assert _tip(client_bundle) == tip_before


# -- (c) admit-after-review: exactly one read, journaled URI ---------------------------------

def test_exec_after_admit_review_reads_once_with_journaled_uri(
        client_bundle, resource_server):
    script, log_path = resource_server
    report, intent_seq = _propose(
        client_bundle, script, log_path)
    entry = escalation_cli.resolve(
        client_bundle, intent_seq, "admit-after-review",
        operator=OPERATOR)
    state = _fold_state(client_bundle, intent_seq)
    assert state.state == "queued"
    assert state.resolution == "admit-after-review"
    log_before = _methods(log_path)

    out = _exec(client_bundle, intent_seq, script, log_path)

    assert out["status"] == "completed"
    assert out["executed"] is True
    assert out["deduped"] is False
    assert out["resolution_seq"] == entry["seq"]
    assert out["server"] == "fake-resources"
    assert out["server_identity"] == "fake-resources"
    assert out["uri"] == URI_ONE
    # Exactly one resources/read on the wire in this act.
    new_methods = _methods(log_path)[len(log_before):]
    assert new_methods.count("resources/read") == 1
    # The outcome is journaled as a tool_result linked to
    # the intent, verdict unrewritten, contents measured.
    journal = open_journal(client_bundle)
    try:
        rows = journal.backend.find(
            "experiences",
            filter={"kind": "tool_result",
                    "self_edit_id": report["edit_id"]},
            sort="-seq", limit=1)
        record = rows[0]["record"]
        assert rows[0]["seq"] == out["outcome_seq"]
    finally:
        journal.close()
    assert record["gate_verdict"] == "ESCALATE"
    assert record["resolution"] == "admit-after-review"
    assert record["tool"] == "mcp.read_resource"
    execution = record["execution"]
    assert execution["status"] == "completed"
    assert execution["tool"] == "mcp.read_resource"
    assert execution["resource_uri"] == URI_ONE
    # The result is journaled verbatim (SI-138's convention
    # for result bodies), and the contents carry their own
    # hash + size measures.
    assert execution["result"] == {"contents": [{
        "uri": URI_ONE, "mimeType": "text/plain",
        "text": "contents of " + URI_ONE}]}
    assert execution["result_hash"].startswith("sha256:")
    assert execution["result_bytes"] > 0
    assert execution["resource_contents_hash"].startswith(
        "sha256:")
    assert execution["resource_contents_bytes"] > 0
    assert execution["resource_contents_count"] == 1
    assert execution["wall_time_seconds"] >= 0
    # The fold reads the intent executed; the bundle is
    # left verified.
    state = _fold_state(client_bundle, intent_seq)
    assert state.state == "executed"
    assert state.verdict == "ESCALATE"
    load_bundle(client_bundle)


# -- (d) second act dedups -----------------------------------------------------------------------

def test_second_exec_act_dedups_and_reads_no_more(
        client_bundle, resource_server):
    script, log_path = resource_server
    _report, intent_seq = _propose(
        client_bundle, script, log_path)
    escalation_cli.resolve(client_bundle, intent_seq,
                           "admit-after-review", operator=OPERATOR)
    first = _exec(client_bundle, intent_seq, script, log_path)
    assert first["status"] == "completed"
    log_before = _methods(log_path)
    tip_before = _tip(client_bundle)

    second = _exec(client_bundle, intent_seq, script, log_path)

    assert second["status"] == "already-executed"
    assert second["deduped"] is True
    assert second["executed"] is False
    assert second["previously_executed"] is True
    assert second["outcome_seq"] == first["outcome_seq"]
    assert _methods(log_path) == log_before
    assert _methods(log_path).count("resources/read") == 1
    assert _tip(client_bundle) == tip_before


# -- transport failure spends the shot --------------------------------------------------------------

def test_transport_failure_is_journaled_and_spends_the_shot(
        client_bundle, tmp_path):
    log_path = str(tmp_path / "dying-methods.log")
    script = _write_script(
        tmp_path, "dying_resource_server.py",
        _server_source("fake-resources", _RESOURCES,
                       die_on_read=True))
    _report, intent_seq = _propose(
        client_bundle, script, log_path)
    escalation_cli.resolve(client_bundle, intent_seq,
                           "admit-after-review", operator=OPERATOR)

    out = _exec(client_bundle, intent_seq, script, log_path)

    assert out["status"] == "failed"
    assert out["executed"] is True
    assert "McpProtocolError" in out["execution"]["error"]
    assert out["execution"]["resource_contents_hash"] is None
    state = _fold_state(client_bundle, intent_seq)
    assert state.state == "executed"
    assert state.outcome_status == "failed"
    # The shot is spent: a later act dedups against the
    # failed outcome and the server sees no second read.
    second = _exec(client_bundle, intent_seq, script, log_path)
    assert second["status"] == "already-executed"
    assert second["outcome_status"] == "failed"
    assert _methods(log_path).count("resources/read") == 1
    load_bundle(client_bundle)


# -- server identity + still-offered -------------------------------------------------------------------

def test_exec_refuses_a_server_reporting_another_identity(
        client_bundle, tmp_path, resource_server):
    script, log_path = resource_server
    _report, intent_seq = _propose(
        client_bundle, script, log_path)
    escalation_cli.resolve(client_bundle, intent_seq,
                           "admit-after-review", operator=OPERATOR)
    other_log = str(tmp_path / "other-methods.log")
    other_script = _write_script(
        tmp_path, "other_server.py",
        _server_source("other-server", _RESOURCES))
    tip_before = _tip(client_bundle)
    with pytest.raises(ValueError, match="identifies as"):
        _exec(client_bundle, intent_seq, other_script, other_log)
    # The other server was connected (handshake) but never
    # read, and nothing was journaled.
    assert "resources/read" not in _methods(other_log)
    assert _tip(client_bundle) == tip_before
    # An operator --server assertion naming another label
    # is refused before any spawn at all.
    log_before = _methods(log_path)
    with pytest.raises(ValueError, match="does not match"):
        _exec(client_bundle, intent_seq, script, log_path,
              server_name="not-the-journaled-label")
    assert _methods(log_path) == log_before


def test_exec_refuses_when_the_resource_is_no_longer_offered(
        client_bundle, tmp_path, resource_server):
    script, log_path = resource_server
    _report, intent_seq = _propose(
        client_bundle, script, log_path, uri=URI_ONE)
    escalation_cli.resolve(client_bundle, intent_seq,
                           "admit-after-review", operator=OPERATOR)
    # A server reporting the SAME identity that no longer
    # offers the journaled URI (only URI_TWO remains).
    shrunk_log = str(tmp_path / "shrunk-methods.log")
    shrunk_script = _write_script(
        tmp_path, "shrunk_server.py",
        _server_source("fake-resources",
                       [{"uri": URI_TWO, "name": "Doc Two",
                         "mimeType": "text/plain"}]))
    tip_before = _tip(client_bundle)
    with pytest.raises(ValueError, match="no longer offers"):
        _exec(client_bundle, intent_seq, shrunk_script,
              shrunk_log)
    # It was connected and listed, but never read; nothing
    # journaled; the shot is NOT spent — the same act
    # against the original server still executes.
    assert "resources/read" not in _methods(shrunk_log)
    assert _tip(client_bundle) == tip_before
    out = _exec(client_bundle, intent_seq, script, log_path)
    assert out["status"] == "completed"


# -- other refusals --------------------------------------------------------------------------------------

def test_exec_refuses_a_resolved_non_resource_intent(
        client_bundle, resource_server):
    script, log_path = resource_server
    # A governed mcp.call intent, resolved admit — the
    # resource act refuses it (it is SI-138's act's intent).
    with McpClient([sys.executable, script, log_path],
                   timeout=60) as client:
        report = governed_call(
            client_bundle, client, "fake_echo",
            {"text": "hi"},
            reason="SI-157 test: governed call",
            operator=OPERATOR)
    assert report["verdict"] == "ESCALATE"
    call_seq = _intent_seq(client_bundle, report["edit_id"])
    escalation_cli.resolve(client_bundle, call_seq,
                           "admit-after-review", operator=OPERATOR)
    with pytest.raises(ValueError, match="not a governed"):
        _exec(client_bundle, call_seq, script, log_path)
    # And SI-138's act refuses a resource intent in turn.
    _report, intent_seq = _propose(
        client_bundle, script, log_path)
    escalation_cli.resolve(client_bundle, intent_seq,
                           "admit-after-review", operator=OPERATOR)
    with pytest.raises(ValueError, match="not a governed"):
        execute_resolved_mcp_call(
            client_bundle, intent_seq,
            command=[sys.executable, script, log_path],
            operator=OPERATOR, timeout=60)


def test_exec_refuses_an_anonymous_operator(
        client_bundle, resource_server):
    script, log_path = resource_server
    _report, intent_seq = _propose(
        client_bundle, script, log_path)
    log_before = _methods(log_path)
    with pytest.raises(ValueError, match="operator name"):
        execute_resolved_mcp_resource_read(
            client_bundle, intent_seq,
            command=[sys.executable, script, log_path],
            operator="  ", timeout=60)
    assert _methods(log_path) == log_before


# -- no --uri can exist -------------------------------------------------------------------------------------

def test_no_flag_or_parameter_can_carry_the_uri(
        client_bundle, resource_server):
    script, log_path = resource_server
    _report, intent_seq = _propose(
        client_bundle, script, log_path)
    escalation_cli.resolve(client_bundle, intent_seq,
                           "admit-after-review", operator=OPERATOR)
    for extra in (["--uri", URI_TWO],):
        with pytest.raises(SystemExit):
            mcp_resource_exec.build_parser().parse_args(
                [client_bundle, str(intent_seq),
                 "--command", sys.executable] + list(extra))
    with pytest.raises(SystemExit):
        build_si_parser().parse_args(
            ["gaia-mcp-exec-resource", client_bundle,
             str(intent_seq), "--command", sys.executable,
             "--uri", URI_TWO])
    params = inspect.signature(
        execute_resolved_mcp_resource_read).parameters
    assert not ({"uri", "resource", "resource_uri"}
                & set(params))
    assert _methods(log_path).count("resources/read") == 0


# -- the HTTP transport surface ------------------------------------------------------------------------------

class _HttpResourceHandler(BaseHTTPRequestHandler):
    """A minimal streamable-HTTP MCP fixture: JSON answers,
    the SI-157 resource methods included."""

    def log_message(self, *args):  # keep the test log clean
        pass

    def do_POST(self):
        length = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(length) if length else b""
        try:
            message = json.loads(body.decode("utf-8")) \
                if body else {}
        except Exception:
            message = {}
        self.server.seen.append(message.get("method"))
        if "id" not in message:
            self.send_response(202)
            self.end_headers()
            return
        method = message.get("method")
        if method == "initialize":
            result = {"protocolVersion": "2024-11-05",
                      "capabilities": {"tools": {},
                                       "resources": {}},
                      "serverInfo": {
                          "name": "fake-http-resources",
                          "version": "0"}}
        elif method == "tools/list":
            result = {"tools": []}
        elif method == "resources/list":
            result = {"resources": _RESOURCES}
        elif method == "resources/read":
            uri = (message.get("params") or {}).get("uri")
            result = {"contents": [{
                "uri": uri, "mimeType": "text/plain",
                "text": "contents of " + str(uri)}]}
        else:
            payload = json.dumps({
                "jsonrpc": "2.0", "id": message["id"],
                "error": {"code": -32601,
                          "message": "method not found"}}) \
                .encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
            return
        payload = json.dumps({
            "jsonrpc": "2.0", "id": message["id"],
            "result": result}).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)


@pytest.fixture()
def http_resource_server():
    server = ThreadingHTTPServer(
        ("127.0.0.1", 0), _HttpResourceHandler)
    server.seen = []
    thread = threading.Thread(target=server.serve_forever,
                              daemon=True)
    thread.start()
    try:
        yield (f"http://127.0.0.1:{server.server_address[1]}"
               f"/mcp", server.seen)
    finally:
        server.shutdown()
        server.server_close()


def test_http_client_lists_and_reads_resources(
        http_resource_server):
    url, seen = http_resource_server
    with McpHttpClient(url, timeout=60) as client:
        assert client.server_name == "fake-http-resources"
        assert client.list_resources() == _RESOURCES
        assert client.resource_uris == [URI_ONE, URI_TWO]
        result = client.read_resource(URI_TWO)
    assert result == {"contents": [{
        "uri": URI_TWO, "mimeType": "text/plain",
        "text": "contents of " + URI_TWO}]}
    assert seen.count("resources/list") == 1
    assert seen.count("resources/read") == 1


def test_governed_proposal_and_exec_over_http(
        client_bundle, http_resource_server):
    url, seen = http_resource_server
    with McpHttpClient(url, timeout=60) as client:
        report = governed_read_resource(
            client_bundle, client, URI_ONE,
            reason="SI-157 test: governed HTTP read",
            operator=OPERATOR)
    assert report["verdict"] == "ESCALATE"
    assert report["transport"] == "http-sse"
    assert "resources/read" not in seen
    intent_seq = _intent_seq(client_bundle, report["edit_id"])
    escalation_cli.resolve(client_bundle, intent_seq,
                           "admit-after-review", operator=OPERATOR)
    out = execute_resolved_mcp_resource_read(
        client_bundle, intent_seq, operator=OPERATOR,
        timeout=60, url=url)
    assert out["status"] == "completed"
    assert out["transport"] == "http-sse"
    assert out["uri"] == URI_ONE
    assert seen.count("resources/read") == 1
    state = _fold_state(client_bundle, intent_seq)
    assert state.state == "executed"
    load_bundle(client_bundle)


# -- the si CLI wiring ------------------------------------------------------------------------------------------

def test_si_cli_wiring_parses_gaia_mcp_exec_resource(
        client_bundle):
    args = build_si_parser().parse_args([
        "gaia-mcp-exec-resource", client_bundle, "42",
        "--command", sys.executable,
        "--server-arg", "server.py",
        "--operator", OPERATOR])
    assert args.func is cmd_gaia_mcp_exec_resource
    assert args.path == client_bundle
    assert args.intent_seq == 42
    assert args.command == sys.executable
    assert args.server_arg == ["server.py"]
    assert args.operator == OPERATOR
    module_args = mcp_resource_exec.build_parser().parse_args([
        client_bundle, "42", "--command", sys.executable])
    assert module_args.intent_seq == 42
    assert module_args.operator is None


def test_si_cli_wiring_parses_gaia_mcp_call_resource(
        client_bundle, resource_server):
    script, _log_path = resource_server
    args = build_si_parser().parse_args([
        "gaia-mcp-call", client_bundle,
        "--command", sys.executable,
        "--server-arg", script,
        "--resource", URI_ONE,
        "--reason", "SI-157 test wiring"])
    assert args.resource == URI_ONE
    assert args.tool is None
