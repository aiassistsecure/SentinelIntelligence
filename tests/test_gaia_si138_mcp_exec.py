"""SI-138 (MCP-EXEC-1): governed MCP execution after
operator escalation resolution — the execution step SI-132
deliberately left NOT-in-v1.

Coverage, all against REAL MCP server subprocesses (logging
fixture servers) and SI-132's real governed call:

- (a) an ESCALATEd mcp.call with NO resolution: the exec act
  refuses, journals nothing, and the server's method log
  gains no lines at all — the server is never contacted
  (verification completes before any spawn);
- (b) a `reject` resolution: refusal, forever — a second
  attempt refuses identically, zero tools/call ever;
- (c) an `admit-after-review` resolution (through SI-113's
  real CLI act): exactly one tools/call carrying exactly
  the journaled arguments, the verbatim result journaled as
  a tool_result in the executor's shape (gate verdict still
  ESCALATE, resolution named), the queue fold reading the
  intent executed, the bundle left verified;
- (d) a second exec act: deduped against the journaled
  outcome — nothing executed, journaled, or contacted, and
  still exactly one tools/call in total;
- (e) tampered arguments cannot exist: the module parser
  and the si CLI both reject --tool/--args outright
  (SystemExit), and the act's signature has no parameter
  that could carry them;
- a transport failure mid-call (the server dies answering
  tools/call) is journaled as the outcome, spends the
  intent's one shot, and a later act dedups against it;
- a server whose handshake identity differs from the
  journaled label is refused before any tools/call, as is
  an operator --server assertion that names another label;
- a resolved non-mcp.call escalation (fs_write) is refused:
  this act executes governed MCP calls only;
- an anonymous operator is refused before anything is read
  or spawned;
- the `si gaia-mcp-exec` CLI wiring parses.
"""
import inspect
import json
import sys
from pathlib import Path

import pytest

from si.bundle import (
    _anchor_checkpoint, _write_manifest, canonical_json,
    init_bundle, load_bundle, load_policy, sha256_hex)
from si.cli import build_parser as build_si_parser
from si.cli import cmd_gaia_mcp_exec
from si.gaia import escalation_cli, mcp_exec
from si.gaia.context import ToolContext
from si.gaia.corpus import corpus_policy
from si.gaia.drain import admit_tool_intent
from si.gaia.mcp_client import McpClient, governed_call
from si.gaia.mcp_exec import execute_resolved_mcp_call
from si.gaia.queue import fold_queue, record_queue_batch
from si.gaia.shadow import record_task_fixture
from si.gate import Gate, Intent
from si.journal import open_journal
from si.tiny_seed import seed_tiny_bundle


JOURNALED_ARGS = {"text": "journaled-text", "n": 3}
OPERATOR = "si-138-test-operator"


# -- fake servers (real subprocesses, tiny scripts) ---------------------------

def _server_source(name, die_on_call=False):
    return '''
import json
import os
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
        %s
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
''' % (name, "os._exit(1)" if die_on_call else "pass")


def _write_script(tmp_path, name, source):
    path = tmp_path / name
    path.write_text(source)
    return str(path)


@pytest.fixture()
def echo_server(tmp_path):
    """(script_path, log_path) for the logging echo server
    whose handshake name is 'fake-echo'."""
    log_path = str(tmp_path / "methods.log")
    script = _write_script(
        tmp_path, "fake_echo_server.py", _server_source("fake-echo"))
    return script, log_path


# -- bundle fixtures (SI-132's patterns) ---------------------------------------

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
            note="SI-138 test fixture: re-anchor after the "
                 "seed-time policy rewrite")
    finally:
        journal.close()
    _write_manifest(bundle_dir, updated)
    load_bundle(bundle_dir)
    return bundle_dir


@pytest.fixture()
def client_bundle(tmp_path):
    """A tiny bundle whose policy allows mcp.call with the
    external class at its RFC default (escalate) — SI-132's
    governed call journals against this bundle."""
    bundle_dir = init_bundle(str(tmp_path / "client.si"),
                             name="gaia-si138-client",
                             journal_backend="embedded")
    seed_tiny_bundle(bundle_dir)
    return _rewrite_policy(
        bundle_dir, ["mcp.call"],
        {"read": "admit", "write": "admit", "execute": "admit",
         "external": "escalate"})


@pytest.fixture()
def tool_bundle(tmp_path):
    """A tiny bundle carrying one journaled ESCALATEd
    fs_write intent (a NON-mcp.call escalation). Returns
    (bundle_dir, intent_seq)."""
    bundle_dir = init_bundle(str(tmp_path / "tool.si"),
                             name="gaia-si138-tool",
                             journal_backend="embedded")
    seed_tiny_bundle(bundle_dir)
    work = tmp_path / "tool-work"
    (work / "notes").mkdir(parents=True)
    manifest = load_bundle(bundle_dir)
    journal = open_journal(bundle_dir, manifest)
    try:
        fixture = record_task_fixture(
            journal, "SI-138 non-mcp scenario", str(work))
        policy = corpus_policy(
            str(work), {"tool_class_policy": {
                "read": "admit", "write": "escalate",
                "execute": "admit", "external": "escalate"}})
        gate = Gate(policy)
        ctx = ToolContext(tool_work_root=str(work),
                          tool_task_seq=fixture["seq"],
                          tool_live_execution=True)
        batch = record_queue_batch(journal, fixture["seq"],
                                   fixture["ref"], declared_size=1)
        intent = Intent(
            kind="tool", tool="fs_write",
            args={"path": "notes/new.md", "content": "x\n"},
            reason="Carry out the scripted SI-138 task step",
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
            note="SI-138 test fixture: anchor after journaling "
                 "the fs_write escalation")
        _write_manifest(bundle_dir, updated)
        return bundle_dir, rows[0]["seq"]
    finally:
        journal.close()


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


def _escalate(bundle_dir, script, log_path, arguments=None):
    """One real governed call against the echo server: the
    mcp.call intent is journaled and priced ESCALATE.
    Returns (report, intent_seq)."""
    with McpClient([sys.executable, script, log_path],
                   timeout=60) as client:
        report = governed_call(
            bundle_dir, client, "fake_echo",
            dict(JOURNALED_ARGS if arguments is None else arguments),
            reason="SI-138 test: governed echo invocation",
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


def _exec(bundle_dir, intent_seq, script, log_path, **kw):
    return execute_resolved_mcp_call(
        bundle_dir, intent_seq,
        command=[sys.executable, script, log_path],
        operator=OPERATOR, timeout=60, **kw)


# -- (a) no resolution -------------------------------------------------------------

def test_exec_refuses_without_resolution_and_never_contacts_server(
        client_bundle, echo_server):
    script, log_path = echo_server
    _report, intent_seq = _escalate(client_bundle, script, log_path)
    assert _fold_state(client_bundle, intent_seq).state == \
        "escalated"
    log_before = _methods(log_path)
    tip_before = _tip(client_bundle)
    with pytest.raises(ValueError, match="no operator resolution"):
        _exec(client_bundle, intent_seq, script, log_path)
    # The server was never contacted by the act (not even a
    # spawn: no initialize), and nothing was journaled.
    assert _methods(log_path) == log_before
    assert _tip(client_bundle) == tip_before


# -- (b) reject resolution -----------------------------------------------------------

def test_exec_refuses_reject_resolution_forever(
        client_bundle, echo_server):
    script, log_path = echo_server
    _report, intent_seq = _escalate(client_bundle, script, log_path)
    escalation_cli.resolve(client_bundle, intent_seq, "reject",
                           operator=OPERATOR)
    log_before = _methods(log_path)
    tip_before = _tip(client_bundle)
    for _attempt in range(2):
        with pytest.raises(ValueError, match="resolved 'reject'"):
            _exec(client_bundle, intent_seq, script, log_path)
    assert _methods(log_path) == log_before
    assert "tools/call" not in _methods(log_path)
    assert _tip(client_bundle) == tip_before


# -- (c) admit-after-review: exactly one call, journaled args -------------------------

def test_exec_after_admit_review_calls_once_with_journaled_args(
        client_bundle, echo_server):
    script, log_path = echo_server
    report, intent_seq = _escalate(client_bundle, script, log_path)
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
    assert out["server"] == "fake-echo"
    assert out["server_identity"] == "fake-echo"
    assert out["tool"] == "fake_echo"
    assert out["arguments"] == JOURNALED_ARGS
    # Exactly one tools/call on the wire in this act, and the
    # server received exactly the journaled arguments.
    new_methods = _methods(log_path)[len(log_before):]
    assert new_methods.count("tools/call") == 1
    echoed = json.loads(
        out["execution"]["result"]["content"][0]["text"])
    assert echoed == {"echoed": JOURNALED_ARGS}
    assert out["execution"]["is_error"] is False
    # The outcome is journaled as a tool_result linked to the
    # intent, in the executor's shape, verdict unrewritten.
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
    assert record["resolution_seq"] == entry["seq"]
    execution = record["execution"]
    assert execution["status"] == "completed"
    assert execution["tool"] == "mcp.call"
    assert execution["mcp_tool"] == "fake_echo"
    assert execution["arguments"] == JOURNALED_ARGS
    assert execution["wall_time_seconds"] >= 0
    assert execution["result_bytes"] > 0
    assert execution["result_hash"].startswith("sha256:")
    # The fold reads the intent executed; the gate verdict on
    # the self-edit stands, and the bundle is left verified.
    state = _fold_state(client_bundle, intent_seq)
    assert state.state == "executed"
    assert state.verdict == "ESCALATE"
    load_bundle(client_bundle)


# -- (d) second act dedups --------------------------------------------------------------

def test_second_exec_act_dedups_and_calls_no_more(
        client_bundle, echo_server):
    script, log_path = echo_server
    _report, intent_seq = _escalate(client_bundle, script, log_path)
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
    # Nothing executed, journaled, or contacted by the
    # second act; still exactly one tools/call in total.
    assert _methods(log_path) == log_before
    assert _methods(log_path).count("tools/call") == 1
    assert _tip(client_bundle) == tip_before


# -- (e) tampered args cannot exist ---------------------------------------------------------

def test_no_flag_or_parameter_can_carry_tool_or_args(
        client_bundle, echo_server):
    script, log_path = echo_server
    _report, intent_seq = _escalate(client_bundle, script, log_path)
    escalation_cli.resolve(client_bundle, intent_seq,
                           "admit-after-review", operator=OPERATOR)
    # The module parser rejects --tool / --args outright.
    for extra in (["--tool", "fake_echo"],
                  ["--args", '{"text": "tampered"}']):
        with pytest.raises(SystemExit):
            mcp_exec.build_parser().parse_args(
                [client_bundle, str(intent_seq),
                 "--command", sys.executable] + extra)
    # So does the si CLI surface.
    with pytest.raises(SystemExit):
        build_si_parser().parse_args(
            ["gaia-mcp-exec", client_bundle, str(intent_seq),
             "--command", sys.executable,
             "--args", '{"text": "tampered"}'])
    # And the act itself has no parameter that could carry
    # a tool name or arguments — they exist only in the
    # journal.
    params = inspect.signature(
        execute_resolved_mcp_call).parameters
    assert not ({"tool", "args", "arguments", "tool_name"}
                & set(params))
    assert _methods(log_path).count("tools/call") == 0


# -- transport failure spends the shot -------------------------------------------------------

def test_transport_failure_is_journaled_and_spends_the_shot(
        client_bundle, tmp_path):
    log_path = str(tmp_path / "dying-methods.log")
    script = _write_script(
        tmp_path, "dying_server.py",
        _server_source("fake-echo", die_on_call=True))
    _report, intent_seq = _escalate(client_bundle, script, log_path)
    escalation_cli.resolve(client_bundle, intent_seq,
                           "admit-after-review", operator=OPERATOR)

    out = _exec(client_bundle, intent_seq, script, log_path)

    # The server died answering the one call: the failure is
    # the journaled outcome, not an exception and not a
    # silent retry.
    assert out["status"] == "failed"
    assert out["executed"] is True
    assert "McpProtocolError" in out["execution"]["error"]
    state = _fold_state(client_bundle, intent_seq)
    assert state.state == "executed"
    assert state.outcome_status == "failed"
    # The shot is spent: a later act dedups against the
    # failed outcome and the server sees no second call.
    second = _exec(client_bundle, intent_seq, script, log_path)
    assert second["status"] == "already-executed"
    assert second["outcome_status"] == "failed"
    assert _methods(log_path).count("tools/call") == 1
    load_bundle(client_bundle)


# -- server identity ----------------------------------------------------------------------------

def test_exec_refuses_a_server_reporting_another_identity(
        client_bundle, tmp_path, echo_server):
    script, log_path = echo_server
    _report, intent_seq = _escalate(client_bundle, script, log_path)
    escalation_cli.resolve(client_bundle, intent_seq,
                           "admit-after-review", operator=OPERATOR)
    other_log = str(tmp_path / "other-methods.log")
    other_script = _write_script(
        tmp_path, "other_server.py", _server_source("other-server"))
    tip_before = _tip(client_bundle)
    with pytest.raises(ValueError, match="identifies as"):
        _exec(client_bundle, intent_seq, other_script, other_log)
    # The other server was connected (handshake + discovery)
    # but never called, and nothing was journaled.
    assert "tools/call" not in _methods(other_log)
    assert _tip(client_bundle) == tip_before
    # An operator --server assertion naming another label is
    # refused before any spawn at all.
    log_before = _methods(log_path)
    with pytest.raises(ValueError, match="does not match"):
        _exec(client_bundle, intent_seq, script, log_path,
              server_name="not-the-journaled-label")
    assert _methods(log_path) == log_before


# -- other refusals --------------------------------------------------------------------------------

def test_exec_refuses_a_resolved_non_mcp_intent(tool_bundle):
    bundle_dir, intent_seq = tool_bundle
    escalation_cli.resolve(bundle_dir, intent_seq,
                           "admit-after-review", operator=OPERATOR)
    with pytest.raises(ValueError, match="not a governed"):
        execute_resolved_mcp_call(
            bundle_dir, intent_seq,
            command=[sys.executable, "-c", "pass"],
            operator=OPERATOR, timeout=60)


def test_exec_refuses_an_anonymous_operator(
        client_bundle, echo_server):
    script, log_path = echo_server
    _report, intent_seq = _escalate(client_bundle, script, log_path)
    log_before = _methods(log_path)
    with pytest.raises(ValueError, match="operator name"):
        execute_resolved_mcp_call(
            client_bundle, intent_seq,
            command=[sys.executable, script, log_path],
            operator="  ", timeout=60)
    assert _methods(log_path) == log_before


# -- the si CLI wiring --------------------------------------------------------------------------------

def test_si_cli_wiring_parses_gaia_mcp_exec(client_bundle):
    args = build_si_parser().parse_args([
        "gaia-mcp-exec", client_bundle, "42",
        "--command", sys.executable,
        "--server-arg", "server.py",
        "--operator", OPERATOR])
    assert args.func is cmd_gaia_mcp_exec
    assert args.path == client_bundle
    assert args.intent_seq == 42
    assert args.command == sys.executable
    assert args.server_arg == ["server.py"]
    assert args.operator == OPERATOR
    module_args = mcp_exec.build_parser().parse_args([
        client_bundle, "42", "--command", sys.executable])
    assert module_args.intent_seq == 42
    assert module_args.operator is None
