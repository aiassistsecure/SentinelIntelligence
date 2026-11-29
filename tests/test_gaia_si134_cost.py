"""SI-134 (COST-1): cost accounting from the journal.

Pins:

- the rollup reproduces, exactly, the quantities a fixture
  bundle's journal was built to contain — intent / verdict /
  state / outcome counts per task, per tool, and in total
  (from the existing queue fold); journaled claims;
  execution events with the executor's own wall_time_seconds
  and result_bytes summed as recorded (checked against an
  independent sum read straight from the journal rows); and
  the gateway-reported token usage + client-observed
  latency from gaia_proposal_response records, summed per
  key over only the responses that reported them (a key one
  response omitted is summed from the other alone — absent
  is never silently zero-filled per response, and a key no
  response reported is null, not 0);
- the not-recorded discipline: money is named NOT RECORDED
  in every report (no journal record carries a price, and
  no figure is ever computed); a bundle with executions but
  no model-call records names token usage NOT RECORDED and
  presents no token total and no dollar figure anywhere in
  its output;
- an empty bundle: all counts zero, every measured quantity
  null, the not-recorded entries still named;
- the read-only proof: a rollup leaves every byte of the
  bundle identical;
- chain refusal: a tampered journal is refused, nothing
  folded (fail closed);
- CLI wiring: ``si gaia-cost`` parses to the cost command.

Fixture bundles are built through the real machinery only:
task fixture + gate admission (admit_tool_intent), the
existing Drainer (via SI-131's resume --drain path) for
genuine executions, and the proposer's own gateway
attempt/response journaling writers for model calls. No
live node is touched.
"""
import hashlib
import json
import os
import sqlite3

import pytest

from si.bundle import init_bundle, load_bundle
from si.cli import build_parser as build_si_parser
from si.cli import cmd_gaia_cost
from si.gaia import cost as cost_mod
from si.gaia.context import ToolContext
from si.gaia.corpus import corpus_policy
from si.gaia.cost import cost_bundle, cost_report
from si.gaia.drain import admit_tool_intent
from si.gaia.proposer import (
    ATTEMPT_RECORD_KIND,
    TRANSPORT_FAILED,
    build_gateway_response_record,
    journal_gateway_attempt_record,
    journal_response_record,
)
from si.gaia.queue import fold_queue, record_queue_batch
from si.gaia.resume import resume_bundle
from si.gaia.shadow import record_task_fixture
from si.gate import Gate, Intent
from si.journal import open_journal
from si.tiny_seed import seed_tiny_bundle


# -- fixtures (the SI-131 mini fixture pattern) ------------------------------

@pytest.fixture()
def mini(tmp_path):
    bundle_dir = init_bundle(str(tmp_path / "mini.si"), name="gaia-si134",
                             journal_backend="embedded")
    seed_tiny_bundle(bundle_dir)
    work = tmp_path / "work"
    work.mkdir()
    return bundle_dir, str(work)


def _setup(journal, work):
    fixture = record_task_fixture(journal, "SI-134 cost scenario", work)
    gate = Gate(corpus_policy(work))
    ctx = ToolContext(tool_work_root=work,
                      tool_task_seq=fixture["seq"],
                      tool_live_execution=True)
    return fixture, gate, ctx


def _admit(journal, gate, ctx, fixture, tool, args, batch_seq=None):
    intent = Intent(kind="tool", tool=tool, args=args,
                    reason="Carry out the scripted SI-134 task step",
                    parents=[fixture["ref"]],
                    source_seqs=[fixture["seq"]])
    return admit_tool_intent(journal, gate, ctx, intent,
                             batch_seq=batch_seq)


def _gateway_call(journal, task_seq, *, usage, latency_ms,
                  outcome_kind="ok"):
    """One model call through the proposer's own journaling
    writers: an attempt record, then its gateway response
    record carrying the given usage / latency (or their
    labelled absences)."""
    attempt_seq = journal_gateway_attempt_record(
        journal,
        {"kind": ATTEMPT_RECORD_KIND, "task_seq": task_seq},
        is_replay=False)
    record = build_gateway_response_record(
        attempt_seq=attempt_seq, task_seq=task_seq,
        outcome_kind=outcome_kind,
        transport_label="test-gateway (fixture)",
        is_replay=False,
        http_status=200 if outcome_kind == "ok" else 502,
        latency_ms=latency_ms, usage=usage,
        response_text="{}")
    return journal_response_record(journal, record)


def _build_full(mini, tmp_path):
    """Journal the full scenario and CLOSE the journal:
    2 queued fs_writes (drained later -> genuine executions),
    1 gate-REJECTED intent, 1 ESCALATEd intent, and 3 model
    calls (usage 11/7/18 + latency 120; usage 3/2/no-total +
    no latency; no usage + latency 30 + transport-failed).
    Returns (bundle_dir, work, task_seq)."""
    bundle_dir, work = mini
    manifest = load_bundle(bundle_dir)
    journal = open_journal(bundle_dir, manifest)
    try:
        fixture, gate, ctx = _setup(journal, work)
        batch = record_queue_batch(journal, fixture["seq"],
                                   fixture["ref"],
                                   declared_size=4)
        for name in ("one.txt", "two.txt"):
            out = _admit(journal, gate, ctx, fixture, "fs_write",
                         {"path": name,
                          "content": f"content of {name}\n"},
                         batch_seq=batch["seq"])
            assert out["verdict"] == "ADMIT"
        rejected = _admit(journal, gate, ctx, fixture,
                          "fs_delete_everything", {"path": "."},
                          batch_seq=batch["seq"])
        escalated = _admit(
            journal, gate, ctx, fixture, "fs_write",
            {"path": str(tmp_path / "outside.txt"),
             "content": "never written\n"},
            batch_seq=batch["seq"])
        assert (rejected["verdict"], escalated["verdict"]) == \
            ("REJECT", "ESCALATE")
        _gateway_call(
            journal, fixture["seq"],
            usage={"prompt_tokens": 11, "completion_tokens": 7,
                   "total_tokens": 18},
            latency_ms=120)
        _gateway_call(
            journal, fixture["seq"],
            usage={"prompt_tokens": 3, "completion_tokens": 2},
            latency_ms=None)
        _gateway_call(
            journal, fixture["seq"], usage=None, latency_ms=30,
            outcome_kind=TRANSPORT_FAILED)
        return bundle_dir, work, fixture["seq"]
    finally:
        journal.close()


def _expected_execution_sums(bundle_dir):
    """Ground truth read straight from the journal rows,
    independently of the rollup: (genuine events, wall time
    sum, result bytes sum, non-execution records)."""
    manifest = load_bundle(bundle_dir)
    journal = open_journal(bundle_dir, manifest)
    try:
        events = 0
        wall = 0.0
        result_bytes = 0
        non_exec = 0
        for row in journal.backend.find("experiences") or []:
            record = row.get("record") or {}
            if (row.get("kind") or record.get("kind")) \
                    != "tool_result":
                continue
            execution = record.get("execution") or {}
            if execution.get("verdict") in ("ESCALATE", "REJECT"):
                non_exec += 1
                continue
            events += 1
            wall += execution["wall_time_seconds"]
            result_bytes += execution["result_bytes"]
        return events, wall, result_bytes, non_exec
    finally:
        journal.close()


def _bundle_bytes(bundle_dir):
    out = {}
    for root, _dirs, files in os.walk(bundle_dir):
        for name in files:
            path = os.path.join(root, name)
            with open(path, "rb") as f:
                out[os.path.relpath(path, bundle_dir)] = \
                    hashlib.sha256(f.read()).hexdigest()
    return out


# -- (1) the full rollup -------------------------------------------------------

def test_cost_rollup_reproduces_journaled_quantities(mini, tmp_path):
    bundle_dir, work, task_seq = _build_full(mini, tmp_path)
    drained = resume_bundle(bundle_dir, drain=True)
    assert drained["after"]["totals"]["executed"] == 2

    events, wall, result_bytes, non_exec = \
        _expected_execution_sums(bundle_dir)
    assert events == 2 and non_exec == 2 and wall > 0

    report = cost_bundle(bundle_dir)
    assert report["chain_verified"] is True
    totals = report["totals"]

    # Counts from the fold: 4 intents, priced 2/1/1, folded
    # executed/rejected/escalated, all 4 with outcomes.
    assert totals["intents"] == 4
    assert totals["intents_by_verdict"] == {
        "ADMIT": 2, "REJECT": 1, "ESCALATE": 1}
    assert totals["intents_by_state"] == {
        "executed": 2, "rejected": 1, "escalated": 1}
    assert totals["outcomes"] == 4
    assert totals["outcomes_by_status"]["completed"] == 2
    assert sum(totals["outcomes_by_status"].values()) == 4
    assert report["verdicts"] == [
        {"verdict": "ADMIT", "intents": 2},
        {"verdict": "ESCALATE", "intents": 1},
        {"verdict": "REJECT", "intents": 1}]

    # Claims: exactly the two queued intents were claimed by
    # the drain; nothing was re-claimed.
    assert totals["claims"] == 2
    assert totals["recovery_reclaims"] == 0

    # Executions: the genuine records, summed as recorded.
    assert totals["execution_events"] == events
    assert totals["non_execution_records"] == non_exec
    assert totals["execution_wall_time_seconds"] == wall
    assert totals["execution_result_bytes"] == result_bytes

    # Model calls: per-key sums over only the responses that
    # reported the key; latency over only its observations.
    model = totals["model_calls"]
    assert model["attempts"] == 3
    assert model["responses"] == 3
    assert model["responses_by_outcome"] == {
        "ok": 2, TRANSPORT_FAILED: 1}
    assert model["usage_reported_responses"] == 2
    assert model["usage_absent_responses"] == 1
    assert model["prompt_tokens"] == 14
    assert model["completion_tokens"] == 9
    assert model["total_tokens"] == 18
    assert model["latency_ms"] == 150
    assert model["latency_observations"] == 2

    # Per task: the one task carries everything above.
    assert len(report["tasks"]) == 1
    task = report["tasks"][0]
    assert task["task_seq"] == task_seq
    assert task["intents"] == 4
    assert task["claims"] == 2
    assert task["execution_events"] == 2
    assert task["execution_wall_time_seconds"] == wall
    assert task["model_calls"]["attempts"] == 3
    assert task["model_calls"]["prompt_tokens"] == 14
    assert task["model_calls"]["total_tokens"] == 18

    # Per tool: fs_write ran; the rejected tool never did.
    tools = {t["tool"]: t for t in report["tools"]}
    assert tools["fs_write"]["intents"] == 3
    assert tools["fs_write"]["execution_events"] == 2
    assert tools["fs_write"]["execution_wall_time_seconds"] == wall
    assert tools["fs_delete_everything"]["intents"] == 1
    assert tools["fs_delete_everything"]["execution_events"] == 0
    assert tools["fs_delete_everything"][
        "execution_wall_time_seconds"] is None

    # Sources + not-recorded: every measure names its journal
    # source; money is named NOT RECORDED; token usage is NOT
    # in the not-recorded list (this journal recorded it).
    assert report["measures"]
    assert all(m["source"] for m in report["measures"])
    not_recorded = {e["quantity"] for e in report["not_recorded"]}
    assert "monetary_cost" in not_recorded
    assert "model_token_usage" not in not_recorded
    assert "model_call_latency" not in not_recorded


def test_cost_report_is_read_only(mini, tmp_path):
    bundle_dir, work, _task_seq = _build_full(mini, tmp_path)
    resume_bundle(bundle_dir, drain=True)
    before = _bundle_bytes(bundle_dir)
    report = cost_bundle(bundle_dir)
    assert report["totals"]["intents"] == 4
    assert _bundle_bytes(bundle_dir) == before


# -- (2) empty bundle ------------------------------------------------------------

def test_cost_empty_bundle_names_not_recorded(mini):
    bundle_dir, _work = mini
    report = cost_bundle(bundle_dir)
    assert report["chain_verified"] is True
    totals = report["totals"]
    assert totals["intents"] == 0
    assert totals["outcomes"] == 0
    assert totals["claims"] == 0
    assert totals["execution_events"] == 0
    assert totals["execution_wall_time_seconds"] is None
    assert totals["execution_result_bytes"] is None
    model = totals["model_calls"]
    assert model["attempts"] == 0 and model["responses"] == 0
    assert model["prompt_tokens"] is None
    assert model["completion_tokens"] is None
    assert model["total_tokens"] is None
    assert model["latency_ms"] is None
    not_recorded = {e["quantity"] for e in report["not_recorded"]}
    assert "monetary_cost" in not_recorded
    assert "model_token_usage" in not_recorded
    assert "model_call_latency" in not_recorded
    text = cost_mod.render_text(report, bundle_dir=bundle_dir)
    assert "not recorded" in text
    assert "$" not in text
    assert "$" not in json.dumps(report)


# -- (3) executions, no model-call records ---------------------------------------

def test_cost_executions_without_model_records(mini):
    bundle_dir, work = mini
    manifest = load_bundle(bundle_dir)
    journal = open_journal(bundle_dir, manifest)
    try:
        fixture, gate, ctx = _setup(journal, work)
        batch = record_queue_batch(journal, fixture["seq"],
                                   fixture["ref"], declared_size=1)
        out = _admit(journal, gate, ctx, fixture, "fs_write",
                     {"path": "only.txt", "content": "x\n"},
                     batch_seq=batch["seq"])
        assert out["verdict"] == "ADMIT"
    finally:
        journal.close()
    resume_bundle(bundle_dir, drain=True)

    report = cost_bundle(bundle_dir)
    totals = report["totals"]
    assert totals["intents"] == 1
    assert totals["execution_events"] == 1
    assert totals["execution_wall_time_seconds"] is not None
    # No model call was journaled: tokens are absent (null),
    # named NOT RECORDED — never a 0 presented as measured,
    # and no dollar figure appears anywhere in the output.
    model = totals["model_calls"]
    assert model["responses"] == 0
    assert model["prompt_tokens"] is None
    assert model["completion_tokens"] is None
    assert model["total_tokens"] is None
    not_recorded = {e["quantity"] for e in report["not_recorded"]}
    assert "monetary_cost" in not_recorded
    assert "model_token_usage" in not_recorded
    text = cost_mod.render_text(report, bundle_dir=bundle_dir)
    assert "NOT RECORDED" in text
    assert "$" not in text
    assert "$" not in json.dumps(report)


# -- (4) broken chain --------------------------------------------------------------

def test_cost_refuses_broken_chain(mini):
    bundle_dir, work = mini
    manifest = load_bundle(bundle_dir)
    journal = open_journal(bundle_dir, manifest)
    try:
        fixture, gate, ctx = _setup(journal, work)
        out = _admit(journal, gate, ctx, fixture, "fs_write",
                     {"path": "inside.txt", "content": "x\n"})
        intent_seq = fold_queue(
            journal).intents[out["edit_id"]].intent_seq
    finally:
        journal.close()

    db = os.path.join(bundle_dir, "journal", "journal.sqlite3")
    conn = sqlite3.connect(db)
    conn.execute(
        "UPDATE self_edits SET doc = replace(doc, "
        "'ADMIT', 'REJECT') WHERE seq = ?", (intent_seq,))
    conn.commit()
    conn.close()

    with pytest.raises(ValueError, match="does not verify"):
        cost_bundle(bundle_dir)
    args = cost_mod.build_parser().parse_args([bundle_dir])
    assert cost_mod.execute(args) == 1


# -- (5) in-process report + CLI wiring ---------------------------------------------

def test_cost_report_in_process(mini):
    bundle_dir, work = mini
    manifest = load_bundle(bundle_dir)
    journal = open_journal(bundle_dir, manifest)
    try:
        fixture, gate, ctx = _setup(journal, work)
        _admit(journal, gate, ctx, fixture, "fs_write",
               {"path": "inside.txt", "content": "x\n"})
        report = cost_report(journal)
        assert report["chain_verified"] is True
        assert report["totals"]["intents"] == 1
        assert report["tasks"][0]["task_seq"] == fixture["seq"]
    finally:
        journal.close()


def test_cli_parser_wires_gaia_cost():
    parser = build_si_parser()
    args = parser.parse_args(["gaia-cost", "some.si"])
    assert args.func is cmd_gaia_cost
    assert args.path == "some.si"
    assert args.json is False
