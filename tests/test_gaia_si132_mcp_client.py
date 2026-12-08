"""SI-132 (MCP-CLIENT-1): the Gaia MCP client v1 — stdio,
stdlib-only, governed.

Coverage:

- a REAL subprocess round-trip: SI's own ``gaia-mcp``
  server (SI-121) is spawned as the external server and
  driven through :class:`McpClient` — the initialize
  handshake answers with the real serverInfo, ``tools/list``
  returns exactly the three real tool names, and raw
  ``tools/call`` returns real results (the pending
  escalation the fixture journaled; real journal entries);
- the GOVERNED call against that server: an ``mcp.call``
  intent naming ``gaia_submit_intent`` is journaled in the
  client bundle with the real gate's ESCALATE verdict
  (external class), the full invocation args journaled with
  it, ``executed`` False — and the server bundle's journal
  is byte-for-byte untouched (the server never saw
  ``tools/call``; a submit would have journaled there);
- the same non-delivery proven at the wire with a logging
  fake server: a governed call of its read tool escalates
  and the server's method log shows initialize +
  tools/list and NO tools/call — while a raw call through
  the same client DOES reach tools/call (the transport
  works; governance is what stops the governed path);
- a governed call under a bundle policy that does not
  allow ``mcp.call`` is REJECTED by the gate, journaled,
  and not executed;
- an undiscovered tool name is refused before journaling
  (the client bundle's tip is unchanged);
- a server that never answers fails with McpTimeoutError
  inside its timeout (no hang), and a server that speaks
  garbage fails with McpProtocolError (no hang);
- the registry slice: ``mcp.call`` is registered external,
  in no live set, not a seam tool, and the registry is
  exactly RFC §8 + hearth seam names + this one name;
- the ``si gaia-mcp-call`` CLI wiring parses.

The governed verdicts asserted here are the machinery's
own: external class prices ESCALATE by default (RFC §6.2),
REJECT when the tool is not in the bundle's allowed_tools.
No test claims a governed execution — v1 has none.
"""
import json
import os
import sys
import time
from pathlib import Path

import pytest

from si.bundle import (
    _anchor_checkpoint, _write_manifest, canonical_json,
    init_bundle, load_bundle, load_policy, sha256_hex)
from si.cli import build_parser, cmd_gaia_mcp_call
from si.gaia import mcp_client
from si.gaia.context import ToolContext
from si.gaia.corpus import corpus_policy
from si.gaia.drain import admit_tool_intent
from si.gaia.mcp_client import (
    McpClient, McpProtocolError, McpTimeoutError, governed_call)
from si.gaia.queue import record_queue_batch
from si.gaia.registry import (
    HEARTH_SEAM_TOOL_NAMES, LIVE_TOOLS_B2, LIVE_TOOLS_B3,
    MCP_TOOL_NAMES, REGISTRY, RFC_V1_TOOL_NAMES,
    SEAM_CROSSING_TOOLS, get_tool, validate_args)
from si.gaia.shadow import record_task_fixture
from si.gate import TOOL_SHADOW_EXECUTION, Gate, Intent
from si.journal import open_journal
from si.tiny_seed import seed_tiny_bundle


REPO_ROOT = Path(__file__).resolve().parents[1]
ESCALATE_WRITE = {"read": "admit", "write": "escalate",
                  "execute": "admit", "external": "escalate"}
CONTENT = "written after operator review\n"


# -- fake servers (real subprocesses, tiny scripts) ---------------------------

FAKE_ECHO_SERVER = '''
import json
import sys

log_path = sys.argv[1]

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
                  "capabilities": {"tools": {}},
                  "serverInfo": {"name": "fake-echo",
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
'''

SILENT_SERVER = '''
import sys
sys.stdin.read()
'''

GARBAGE_SERVER = '''
import sys
sys.stdout.write("this is not json\\n")
sys.stdout.flush()
sys.stdin.read()
'''


def _write_script(tmp_path, name, source):
    path = tmp_path / name
    path.write_text(source)
    return str(path)


def _server_env():
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT) + os.pathsep + \
        env.get("PYTHONPATH", "")
    return env


def _gaia_server_command(bundle_dir):
    return [sys.executable, "-m", "si.gaia.mcp_server",
            bundle_dir]


# -- bundle fixtures -----------------------------------------------------------

@pytest.fixture()
def server_bundle(tmp_path):
    """A tiny bundle carrying one journaled ESCALATEd
    fs_write (the SI-121 fixture shape), served by the real
    gaia-mcp server in the round-trip tests. Returns
    (bundle_dir, edit_id, intent_seq)."""
    bundle_dir = init_bundle(str(tmp_path / "server.si"),
                             name="gaia-si132-server",
                             journal_backend="embedded")
    seed_tiny_bundle(bundle_dir)
    work = tmp_path / "server-work"
    (work / "notes").mkdir(parents=True)
    (work / "notes" / "plan.md").write_text("# plan\nstep one\n")
    manifest = load_bundle(bundle_dir)
    journal = open_journal(bundle_dir, manifest)
    try:
        fixture = record_task_fixture(
            journal, "SI-132 server scenario", str(work))
        policy = corpus_policy(
            str(work), {"tool_class_policy": ESCALATE_WRITE})
        gate = Gate(policy)
        ctx = ToolContext(tool_work_root=str(work),
                          tool_task_seq=fixture["seq"],
                          tool_live_execution=True)
        batch = record_queue_batch(journal, fixture["seq"],
                                   fixture["ref"], declared_size=1)
        intent = Intent(
            kind="tool", tool="fs_write",
            args={"path": "notes/new.md", "content": CONTENT},
            reason="Carry out the scripted SI-132 task step",
            parents=[fixture["ref"]],
            source_seqs=[fixture["seq"]])
        out = admit_tool_intent(journal, gate, ctx, intent,
                                batch_seq=batch["seq"])
        assert out["verdict"] == "ESCALATE"
        rows = journal.backend.find(
            "self_edits", filter={"edit_id": out["edit_id"]},
            limit=1)
        updated = _anchor_checkpoint(
            journal, manifest, manifest["head"],
            note="SI-132 test fixture: anchor after journaling "
                 "the server bundle's escalation")
        _write_manifest(bundle_dir, updated)
        return bundle_dir, out["edit_id"], rows[0]["seq"]
    finally:
        journal.close()


def _rewrite_policy(bundle_dir, allowed_tools, class_policy):
    """Re-point a fixture bundle's own policy, the seed-time
    way (SI-121's pattern): policy.json and the manifest's
    policy_hash rewritten together, then re-anchored, so
    load_bundle still verifies. Returns bundle_dir."""
    policy = load_policy(bundle_dir)
    policy["allowed_tools"] = list(allowed_tools)
    policy["tool_class_policy"] = dict(class_policy)
    policy_bytes = canonical_json(policy)
    with open(os.path.join(bundle_dir, "policy.json"),
              "wb") as f:
        f.write(policy_bytes)
    with open(os.path.join(bundle_dir, "manifest.json"),
              "rb") as f:
        manifest = json.loads(f.read().decode("utf-8"))
    manifest["constitution"] = dict(manifest["constitution"])
    manifest["constitution"]["policy_hash"] = \
        "sha256:" + sha256_hex(policy_bytes)
    _write_manifest(bundle_dir, manifest)
    journal = open_journal(bundle_dir)
    try:
        updated = _anchor_checkpoint(
            journal, manifest, manifest["head"],
            note="SI-132 test fixture: re-anchor after the "
                 "seed-time policy rewrite")
    finally:
        journal.close()
    _write_manifest(bundle_dir, updated)
    load_bundle(bundle_dir)  # the rewritten bundle verifies
    return bundle_dir


@pytest.fixture()
def client_bundle(tmp_path):
    """A tiny bundle whose own policy allows mcp.call with
    the external class at its RFC default (escalate) — the
    governed call journals against this bundle."""
    bundle_dir = init_bundle(str(tmp_path / "client.si"),
                             name="gaia-si132-client",
                             journal_backend="embedded")
    seed_tiny_bundle(bundle_dir)
    return _rewrite_policy(
        bundle_dir, ["mcp.call"],
        {"read": "admit", "write": "admit", "execute": "admit",
         "external": "escalate"})


@pytest.fixture()
def plain_bundle(tmp_path):
    """A tiny bundle with its untouched default policy
    (allowed_tools empty — admits nothing)."""
    bundle_dir = init_bundle(str(tmp_path / "plain.si"),
                             name="gaia-si132-plain",
                             journal_backend="embedded")
    seed_tiny_bundle(bundle_dir)
    return bundle_dir


def _tip(bundle_dir):
    journal = open_journal(bundle_dir)
    try:
        return journal.tip()
    finally:
        journal.close()


def _self_edit(bundle_dir, edit_id):
    journal = open_journal(bundle_dir)
    try:
        rows = journal.backend.find(
            "self_edits", filter={"edit_id": edit_id}, limit=1)
        return rows[0] if rows else None
    finally:
        journal.close()


# -- the real subprocess round-trip ---------------------------------------------

def test_round_trip_against_real_gaia_mcp_server(server_bundle,
                                                 monkeypatch):
    bundle_dir, edit_id, _seq = server_bundle
    monkeypatch.setenv("PYTHONPATH",
                       str(REPO_ROOT) + os.pathsep +
                       os.environ.get("PYTHONPATH", ""))
    with McpClient(_gaia_server_command(bundle_dir),
                   timeout=60) as client:
        # Handshake: the real server's own identity.
        assert client.server_info["name"] == "gaia-mcp"
        assert client.protocol_version == "2024-11-05"
        assert client.server_name == "gaia-mcp"
        # Discovery: exactly the three real v1 tools.
        assert client.tool_names == [
            "gaia_journal_query", "gaia_escalations_list",
            "gaia_submit_intent"]
        for tool in client.tools:
            assert isinstance(tool["inputSchema"], dict)
        # A raw read call returns the REAL pending escalation
        # the fixture journaled on the server bundle.
        result = client.call_tool(
            "gaia_escalations_list", {"bundle": bundle_dir})
        assert result["isError"] is False
        payload = json.loads(result["content"][0]["text"])
        assert [p["edit_id"] for p in payload["pending"]] == \
            [edit_id]
        # And the journal query returns real entries whose
        # tip is the server bundle's real tip.
        result = client.call_tool(
            "gaia_journal_query",
            {"bundle": bundle_dir, "limit": 5})
        assert result["isError"] is False
        payload = json.loads(result["content"][0]["text"])
        assert payload["tip"] == _tip(bundle_dir)[0]
        assert payload["count"] == 5


# -- the governed call -----------------------------------------------------------

def test_governed_call_escalates_journals_and_never_calls(
        client_bundle, server_bundle, monkeypatch):
    server_dir, _edit_id, _seq = server_bundle
    monkeypatch.setenv("PYTHONPATH",
                       str(REPO_ROOT) + os.pathsep +
                       os.environ.get("PYTHONPATH", ""))
    server_tip_before = _tip(server_dir)
    client_tip_before = _tip(client_bundle)
    with McpClient(_gaia_server_command(server_dir),
                   timeout=60) as client:
        report = governed_call(
            client_bundle, client, "gaia_submit_intent",
            {"bundle": server_dir, "tool": "fs_write",
             "args": {"path": "notes/new.md", "content": CONTENT},
             "reason": "SI-132 test: propose the write through "
                       "the external server"},
            reason="SI-132 test: governed invocation of the "
                   "external submit tool",
            operator="si-132-test-operator")
    # The gate's real verdict for the external class under
    # the bundle's policy: ESCALATE. Nothing executed.
    assert report["verdict"] == "ESCALATE"
    assert report["effective_class"] == "external"
    assert report["executed"] is False
    assert report["execution"]["execution"] == \
        TOOL_SHADOW_EXECUTION
    assert "NOT executed" in report["note"]
    # The intent is journaled in the client bundle, in full:
    # tool mcp.call, the whole invocation in its args, the
    # ESCALATE verdict on the self-edit.
    row = _self_edit(client_bundle, report["edit_id"])
    assert row is not None
    assert row["gate_verdict"] == "ESCALATE"
    assert row["result"] == "escalated"
    intent = row["intent"]
    assert intent["tool"] == "mcp.call"
    assert intent["args"]["server"] == "gaia-mcp"
    assert intent["args"]["tool"] == "gaia_submit_intent"
    assert intent["args"]["arguments"]["tool"] == "fs_write"
    assert intent["args"]["arguments"]["args"]["content"] == \
        CONTENT
    # The client journal advanced and the bundle is left
    # fully verified for its next opener.
    assert _tip(client_bundle)[0] > client_tip_before[0]
    load_bundle(client_bundle)
    # The server NEVER saw tools/call: its bundle's journal
    # is untouched (a delivered gaia_submit_intent would
    # have journaled a self-edit there).
    assert _tip(server_dir) == server_tip_before


def test_governed_call_never_reaches_tools_call_on_the_wire(
        client_bundle, tmp_path):
    script = _write_script(tmp_path, "fake_echo_server.py",
                           FAKE_ECHO_SERVER)
    log_path = str(tmp_path / "methods.log")
    with McpClient([sys.executable, script, log_path],
                   timeout=60) as client:
        assert client.tool_names == ["fake_echo"]
        # The raw transport CAN call — proof the wire works.
        result = client.call_tool("fake_echo", {"text": "hi"})
        assert result["isError"] is False
        echoed = json.loads(result["content"][0]["text"])
        assert echoed == {"echoed": {"text": "hi"}}
        # The governed call of the same tool escalates and
        # does not call.
        report = governed_call(
            client_bundle, client, "fake_echo", {"text": "hi"},
            reason="SI-132 test: governed echo invocation")
        assert report["verdict"] == "ESCALATE"
        assert report["executed"] is False
    methods = Path(log_path).read_text().splitlines()
    # initialize + tools/list (connect/discovery) and exactly
    # ONE tools/call — the raw one above. The governed call
    # added none.
    assert methods.count("tools/call") == 1
    assert "initialize" in methods and "tools/list" in methods


def test_governed_call_rejected_when_policy_admits_nothing(
        plain_bundle, tmp_path):
    script = _write_script(tmp_path, "fake_echo_server.py",
                           FAKE_ECHO_SERVER)
    log_path = str(tmp_path / "methods.log")
    with McpClient([sys.executable, script, log_path],
                   timeout=60) as client:
        report = governed_call(
            plain_bundle, client, "fake_echo", {"text": "hi"},
            reason="SI-132 test: governed call under a "
                   "policy that allows no tools")
    # allowed_tools is empty: check 2 refuses — REJECT,
    # journaled, not executed, server never called.
    assert report["verdict"] == "REJECT"
    assert report["executed"] is False
    row = _self_edit(plain_bundle, report["edit_id"])
    assert row is not None and row["gate_verdict"] == "REJECT"
    assert row["result"] == "rejected"
    methods = Path(log_path).read_text().splitlines()
    assert "tools/call" not in methods


def test_governed_call_undiscovered_tool_refused_before_journaling(
        client_bundle, tmp_path):
    script = _write_script(tmp_path, "fake_echo_server.py",
                           FAKE_ECHO_SERVER)
    log_path = str(tmp_path / "methods.log")
    tip_before = _tip(client_bundle)
    with McpClient([sys.executable, script, log_path],
                   timeout=60) as client:
        with pytest.raises(ValueError, match="undiscovered"):
            governed_call(
                client_bundle, client, "fake_teleport", {},
                reason="SI-132 test: call a tool the server "
                       "never offered")
    assert _tip(client_bundle) == tip_before


# -- transport failure behaviour ---------------------------------------------------

def test_silent_server_times_out_cleanly(tmp_path):
    script = _write_script(tmp_path, "silent_server.py",
                           SILENT_SERVER)
    started = time.monotonic()
    with pytest.raises(McpTimeoutError):
        McpClient([sys.executable, script], timeout=1.5)
    # Failed inside a bounded time — no hang.
    assert time.monotonic() - started < 15


def test_garbage_server_fails_cleanly(tmp_path):
    script = _write_script(tmp_path, "garbage_server.py",
                           GARBAGE_SERVER)
    started = time.monotonic()
    with pytest.raises(McpProtocolError):
        McpClient([sys.executable, script], timeout=10)
    assert time.monotonic() - started < 15


# -- the registry slice --------------------------------------------------------------

def test_mcp_call_registration():
    spec = get_tool("mcp.call")
    assert spec is not None
    assert spec.consequence_class == "external"
    assert spec.reversibility == "one-way"
    assert spec.introduced_by == "SI-132/MCP-CLIENT-1"
    # Existence only: in no live set, not a seam tool, and
    # the executor's live-set refusal covers it.
    assert "mcp.call" not in LIVE_TOOLS_B2
    assert "mcp.call" not in LIVE_TOOLS_B3
    assert "mcp.call" not in SEAM_CROSSING_TOOLS
    # SI-157/MCP-RESOURCES-1 later registered exactly one
    # further name in the same pattern (mcp.read_resource);
    # the set pin records both, and mcp.call's own
    # registration above is unchanged.
    assert MCP_TOOL_NAMES == frozenset(
        {"mcp.call", "mcp.read_resource"})
    assert set(REGISTRY) == set(RFC_V1_TOOL_NAMES) | set(
        HEARTH_SEAM_TOOL_NAMES) | set(MCP_TOOL_NAMES)
    # The args schema prices the invocation: server, tool,
    # and the arguments object are all required, and nothing
    # undeclared rides along.
    assert validate_args(spec, {
        "server": "gaia-mcp", "tool": "gaia_journal_query",
        "arguments": {"bundle": "x"}}) == []
    assert validate_args(spec, {
        "server": "gaia-mcp", "tool": "gaia_journal_query"})
    assert validate_args(spec, {
        "server": "gaia-mcp", "tool": "gaia_journal_query",
        "arguments": {}, "surprise": True})


# -- the si CLI wiring -----------------------------------------------------------------

def test_si_cli_wiring_parses_gaia_mcp_call(client_bundle):
    args = build_parser().parse_args([
        "gaia-mcp-call", client_bundle,
        "--command", sys.executable,
        "--server-arg=-m", "--server-arg", "si.gaia.mcp_server",
        "--tool", "gaia_submit_intent",
        "--args", '{"bundle": "x"}',
        "--reason", "SI-132 test wiring"])
    assert args.func is cmd_gaia_mcp_call
    assert args.path == client_bundle
    assert args.command == sys.executable
    assert args.server_arg == ["-m", "si.gaia.mcp_server"]
    assert args.tool == "gaia_submit_intent"
    module_args = mcp_client.build_parser().parse_args([
        "--command", sys.executable, "--list"])
    assert module_args.list is True
    assert module_args.path is None
