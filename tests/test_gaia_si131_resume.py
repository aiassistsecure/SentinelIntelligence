"""SI-131 (RESUME-1): explicit cross-process resume-from-journal.

Pins:

- the fold report: a bundle with one queued ADMIT, one
  gate-REJECTED intent, and one ESCALATEd intent reports the
  journal tip (seq + hash), a verified chain, and per-task
  counts (queued / claimed / executed / terminal, full
  by-state) with the last activity seq — all from the
  existing queue fold, in-process;
- the read-only proof: a report-only ``gaia-resume`` run
  leaves every byte of the bundle identical;
- the cross-process property, as far as a test can prove
  it: the journal is closed, a FRESH interpreter is spawned
  with only the bundle path, and its JSON report matches
  the state the building process journaled;
- cross-process drain: a second fresh interpreter run with
  ``--drain`` executes the queued intents through the
  existing Drainer (files land with the journaled args),
  the queued intents reach their journaled terminal state
  (``executed``), and the bundle is left re-anchored so a
  plain verified ``load_bundle`` succeeds afterwards;
- CLI wiring: ``si gaia-resume`` parses to the resume
  command.

Honest scope (as in the module): single-node, same bundle.
No live node is touched: fixture bundles only.
"""
import hashlib
import json
import os
import subprocess
import sys

import pytest

from si.bundle import init_bundle, load_bundle
from si.cli import build_parser as build_si_parser
from si.cli import cmd_gaia_resume
from si.gaia.context import ToolContext
from si.gaia.corpus import corpus_policy
from si.gaia.drain import admit_tool_intent
from si.gaia.queue import fold_queue, record_queue_batch
from si.gaia.resume import resume_bundle, resume_report
from si.gaia.shadow import record_task_fixture
from si.gate import Gate, Intent
from si.journal import open_journal
from si.tiny_seed import seed_tiny_bundle

REPO_ROOT = os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))


# -- fixtures (the Q-1 mini fixture pattern) ---------------------------------

@pytest.fixture()
def mini(tmp_path):
    bundle_dir = init_bundle(str(tmp_path / "mini.si"), name="gaia-si131",
                             journal_backend="embedded")
    seed_tiny_bundle(bundle_dir)
    work = tmp_path / "work"
    work.mkdir()
    return bundle_dir, str(work)


def _setup(journal, work):
    fixture = record_task_fixture(journal, "SI-131 resume scenario", work)
    gate = Gate(corpus_policy(work))
    ctx = ToolContext(tool_work_root=work,
                      tool_task_seq=fixture["seq"],
                      tool_live_execution=True)
    return fixture, gate, ctx


def _admit(journal, gate, ctx, fixture, tool, args, batch_seq=None):
    intent = Intent(kind="tool", tool=tool, args=args,
                    reason="Carry out the scripted SI-131 task step",
                    parents=[fixture["ref"]],
                    source_seqs=[fixture["seq"]])
    return admit_tool_intent(journal, gate, ctx, intent,
                             batch_seq=batch_seq)


def _build_queued(mini, names=("one.txt", "two.txt")):
    """Journal a task with ``len(names)`` queued fs_writes and
    CLOSE the journal. Returns (bundle_dir, work, task_seq,
    edit_ids, tip) — everything the assertions need, with no
    process state carried over."""
    bundle_dir, work = mini
    manifest = load_bundle(bundle_dir)
    journal = open_journal(bundle_dir, manifest)
    try:
        fixture, gate, ctx = _setup(journal, work)
        batch = record_queue_batch(journal, fixture["seq"],
                                   fixture["ref"],
                                   declared_size=len(names))
        edit_ids = []
        for name in names:
            out = _admit(journal, gate, ctx, fixture, "fs_write",
                         {"path": name,
                          "content": f"content of {name}\n"},
                         batch_seq=batch["seq"])
            assert out["verdict"] == "ADMIT"
            assert out["execution"] is None
            edit_ids.append(out["edit_id"])
        tip = journal.tip()
        return bundle_dir, work, fixture["seq"], edit_ids, tip
    finally:
        journal.close()


def _run_resume_cli(bundle_dir, *extra):
    """Run ``si gaia-resume`` in a FRESH interpreter whose
    only input is the bundle path (plus CLI flags). Returns
    the parsed JSON report."""
    env = dict(os.environ)
    env["PYTHONPATH"] = REPO_ROOT + os.pathsep + \
        env.get("PYTHONPATH", "")
    proc = subprocess.run(
        [sys.executable, "-m", "si.cli", "gaia-resume",
         bundle_dir, "--json", *extra],
        capture_output=True, text=True, env=env, cwd=REPO_ROOT,
        timeout=300)
    assert proc.returncode == 0, proc.stderr
    start = proc.stdout.index("{")
    return json.loads(proc.stdout[start:])


def _bundle_bytes(bundle_dir):
    out = {}
    for root, _dirs, files in os.walk(bundle_dir):
        for name in files:
            path = os.path.join(root, name)
            with open(path, "rb") as f:
                out[os.path.relpath(path, bundle_dir)] = \
                    hashlib.sha256(f.read()).hexdigest()
    return out


# -- (1) the fold report -------------------------------------------------------

def test_resume_report_counts_tip_and_chain(mini, tmp_path):
    bundle_dir, work = mini
    manifest = load_bundle(bundle_dir)
    journal = open_journal(bundle_dir, manifest)
    try:
        fixture, gate, ctx = _setup(journal, work)
        batch = record_queue_batch(journal, fixture["seq"],
                                   fixture["ref"], declared_size=3)
        queued = _admit(journal, gate, ctx, fixture, "fs_write",
                        {"path": "inside.txt", "content": "x\n"},
                        batch_seq=batch["seq"])
        rejected = _admit(journal, gate, ctx, fixture,
                          "fs_delete_everything", {"path": "."},
                          batch_seq=batch["seq"])
        escalated = _admit(
            journal, gate, ctx, fixture, "fs_write",
            {"path": str(tmp_path / "outside.txt"),
             "content": "never written\n"}, batch_seq=batch["seq"])
        assert (queued["verdict"], rejected["verdict"],
                escalated["verdict"]) == ("ADMIT", "REJECT", "ESCALATE")
        tip = journal.tip()

        report = resume_report(journal)
        assert report["tip"] == {"seq": tip[0], "hash": tip[1]}
        assert report["chain_verified"] is True
        totals = report["totals"]
        assert totals["total"] == 3
        assert totals["queued"] == 1
        assert totals["claimed"] == 0
        assert totals["executed"] == 0
        # rejected + escalated are the terminal states here.
        assert totals["terminal"] == 2
        assert totals["by_state"] == {
            "queued": 1, "rejected": 1, "escalated": 1}
        # Last activity = the newest seq touching any intent
        # (here the escalated intent's journaled outcome,
        # which is newer than every intent seq).
        assert totals["last_activity_seq"] == max(
            max(state.intent_seq or 0, state.claim_seq or 0,
                state.outcome_seq or 0)
            for state in fold_queue(journal).by_seq.values())

        assert len(report["tasks"]) == 1
        task = report["tasks"][0]
        assert task["task_seq"] == fixture["seq"]
        assert task["queued"] == 1 and task["terminal"] == 2
        states = {i["edit_id"]: i["state"] for i in task["intents"]}
        assert states[queued["edit_id"]] == "queued"
        assert states[rejected["edit_id"]] == "rejected"
        assert states[escalated["edit_id"]] == "escalated"
    finally:
        journal.close()


def test_resume_report_only_writes_nothing(mini):
    bundle_dir, work, _task_seq, _edit_ids, _tip = _build_queued(mini)
    before = _bundle_bytes(bundle_dir)
    report = resume_bundle(bundle_dir)
    assert report["drained"] is False
    assert report["totals"]["queued"] == 2
    assert _bundle_bytes(bundle_dir) == before


# -- (2) cross-process: fresh interpreter, only the bundle path ----------------

def test_cross_process_report_matches_journaled_state(mini):
    bundle_dir, work, task_seq, edit_ids, tip = _build_queued(mini)
    report = _run_resume_cli(bundle_dir)
    assert report["chain_verified"] is True
    assert report["tip"]["seq"] == tip[0]
    assert report["tip"]["hash"] == tip[1]
    assert report["totals"]["queued"] == 2
    assert report["totals"]["executed"] == 0
    assert report["totals"]["terminal"] == 0
    assert len(report["tasks"]) == 1
    task = report["tasks"][0]
    assert task["task_seq"] == task_seq
    assert {i["edit_id"] for i in task["intents"]} == set(edit_ids)
    assert all(i["state"] == "queued" for i in task["intents"])
    # Nothing executed in the reporting process.
    for name in ("one.txt", "two.txt"):
        assert not os.path.exists(os.path.join(work, name))


def test_cross_process_drain_executes_queued_intents(mini):
    bundle_dir, work, task_seq, edit_ids, _tip = _build_queued(mini)
    report = _run_resume_cli(bundle_dir, "--drain")
    assert report["drained"] is True
    assert report["totals"]["queued"] == 2  # the pre-drain report
    assert len(report["drain_results"]) == 1
    drained = report["drain_results"][0]
    assert drained["task_seq"] == task_seq
    assert drained["sync_reason"] == "queue-empty"
    assert set(drained["executions"]) == set(edit_ids)
    assert set(drained["executions"].values()) == {"completed"}
    after = report["after"]["totals"]
    assert after["queued"] == 0
    assert after["executed"] == 2
    assert after["terminal"] == 2
    for name in ("one.txt", "two.txt"):
        with open(os.path.join(work, name)) as f:
            assert f.read() == f"content of {name}\n"

    # The journal itself, folded by THIS process afterwards,
    # shows the journaled terminal state — and the bundle was
    # left re-anchored, so a plain verified load succeeds.
    load_bundle(bundle_dir)
    manifest = load_bundle(bundle_dir)
    journal = open_journal(bundle_dir, manifest)
    try:
        fold = fold_queue(journal, task_seq=task_seq)
        for edit_id in edit_ids:
            state = fold.intents[edit_id]
            assert state.state == "executed"
            assert state.execution["status"] == "completed"
            assert state.intent_seq < state.claim_seq \
                < state.outcome_seq
    finally:
        journal.close()


# -- (3) CLI wiring --------------------------------------------------------------

def test_cli_parser_wires_gaia_resume():
    parser = build_si_parser()
    args = parser.parse_args(["gaia-resume", "some.si", "--drain"])
    assert args.func is cmd_gaia_resume
    assert args.path == "some.si"
    assert args.drain is True
    assert args.json is False
