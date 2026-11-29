"""Gaia RESUME-1: explicit cross-process resume-from-journal
(SI-131; 2026-11-23 roadmap gap #6).

The journal has always been the queue (SI-50 §4) and any
prefix of it folds to the state as of that prefix — but until
this slice there was no explicit *resume story*: no single
place a fresh process could go, given only a bundle, to learn
exactly where work stopped and pick it up.

This module is that place:

- :func:`resume_report` folds the journal with the existing
  fold (:func:`si.gaia.queue.fold_queue` — there is no second
  fold here) and reports the journal tip (seq + hash), the
  hash-chain verification result, and, per task, the folded
  state of every tool intent: counts of ``queued`` /
  ``claimed`` / ``executed`` intents, the terminal count
  (folded states in :data:`si.gaia.queue.TERMINAL_STATES` —
  ``executed``, ``rejected``, ``escalated``,
  ``refused-at-claim``, ``skipped``, ``outcome-unknown``),
  the full count by folded state, and the journal seq of the
  last activity touching the task. Read-only: it journals
  nothing, claims nothing, executes nothing.
- :func:`resume_bundle` is the bundle-level entry point.
  Without ``drain`` it is the read-only report above. With
  ``drain=True`` it additionally constructs the existing
  :class:`si.gaia.drain.Drainer` — one per task that still
  has queued or claimed intents, over that task's journaled
  work root — and drains exactly as the normal path does:
  same claims, same gate/journal semantics, same executor.
  Nothing is bypassed, re-priced by hand, or executed off
  the journal. The report then also carries what was drained
  and the folded state after the drain.

Honest scope: resume is **single-node, same bundle**. A
fresh process on this machine, given only the ``.si``
bundle, folds the journal and continues the journal's own
queue. It is NOT cross-machine resume, NOT a worker fleet,
NOT a checkpointer service, and it moves no state anywhere
the bundle itself does not already carry. The chain is
verified before anything is folded or drained; a broken
chain refuses (fail closed), exactly as the diff view's
reads refuse (SI-118). A bundle left mid-queue has a
journal tip ahead of its manifest anchor — that lag is the
resume case itself: the drain path accepts it only when
the chain verifies and manifest verification fails solely
on the anchor mismatch, and re-anchors the manifest after
draining (the SI-113 pattern), leaving the bundle fully
verified for its next opener.

Usage (also wired into the main CLI as ``si gaia-resume``)::

    si gaia-resume <bundle> [--drain] [--json]

CPU only; no network; no secrets.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

from si.gaia.queue import TERMINAL_STATES, fold_queue

#: Scope label printed with every command's output.
RESUME_LABEL: str = (
    "resume-from-journal (SI-131/RESUME-1): a fresh process "
    "folds the bundle's journal (the existing queue fold) "
    "and reports exactly where work stopped; with --drain "
    "it continues draining the journal's own queue through "
    "the existing Drainer. Single-node, same bundle — NOT "
    "cross-machine, NOT a fleet")

#: Folded-state fields whose seqs count as an intent's
#: "last activity" for the report.
_ACTIVITY_FIELDS = (
    "intent_seq", "claim_seq", "outcome_seq", "resolution_seq",
    "disposition_seq", "outcome_unknown_seq",
)


def _last_activity(state) -> int | None:
    seqs = [getattr(state, name, None) for name in _ACTIVITY_FIELDS]
    seqs = [seq for seq in seqs if isinstance(seq, int)
            and not isinstance(seq, bool)]
    return max(seqs) if seqs else None


def _intent_view(state) -> dict:
    return {
        "intent_seq": state.intent_seq,
        "edit_id": state.edit_id,
        "tool": state.tool,
        "task_seq": state.task_seq,
        "state": state.state,
        "terminal": state.state in TERMINAL_STATES,
        "verdict": state.verdict,
        "claim_seq": state.claim_seq,
        "outcome_seq": state.outcome_seq,
        "outcome_status": state.outcome_status,
        "last_activity_seq": _last_activity(state),
    }


def _summarise(states) -> dict:
    """Counts for one group of folded intents: the headline
    queued / claimed / executed / terminal counts, the full
    count by folded state, and the last activity seq."""
    by_state: dict = {}
    for state in states:
        by_state[state.state] = by_state.get(state.state, 0) + 1
    activities = [seq for seq in
                  (_last_activity(state) for state in states)
                  if seq is not None]
    return {
        "total": len(states),
        "queued": by_state.get("queued", 0),
        "claimed": by_state.get("claimed", 0),
        "executed": by_state.get("executed", 0),
        "terminal": sum(count for name, count in by_state.items()
                        if name in TERMINAL_STATES),
        "by_state": by_state,
        "last_activity_seq": max(activities) if activities else None,
    }


def resume_report(journal) -> dict:
    """The resume report over an already-open journal: tip,
    chain verification, and per-task folded queue state.

    The chain result is *reported* here (``chain_verified``);
    the bundle-level entry point (:func:`resume_bundle`)
    refuses to fold or drain when it does not verify. This
    function only reads — it journals nothing."""
    tip_seq, tip_hash = journal.tip()
    fold = fold_queue(journal)
    states = [fold.by_seq[seq] for seq in sorted(fold.by_seq)]
    by_task: dict = {}
    for state in states:
        by_task.setdefault(state.task_seq, []).append(state)
    tasks = []
    for task_seq in sorted(by_task, key=lambda s: (s is None, s or 0)):
        group = by_task[task_seq]
        tasks.append({
            "task_seq": task_seq,
            **_summarise(group),
            "intents": [_intent_view(state) for state in group],
        })
    return {
        "label": RESUME_LABEL,
        "tip": {"seq": tip_seq, "hash": tip_hash},
        "chain_verified": bool(journal.verify_chain()),
        "totals": _summarise(states),
        "tasks": tasks,
    }


def _task_work_roots(journal) -> dict:
    """task_seq -> the work root its journaled task entry
    names (SI-41 §10.1: the task entry carries it). Tasks
    whose entry names none are absent — the caller falls
    back to the bundle directory, the most restrictive
    scope."""
    roots = {}
    for row in journal.backend.find("experiences") or []:
        record = row.get("record") or {}
        if row.get("kind") != "task" \
                and record.get("kind") != "task":
            continue
        root = record.get("work_root")
        if isinstance(root, str) and root:
            roots[row.get("seq")] = root
    return roots


def _open_read(bundle_dir: str):
    """Open a bundle's journal for the report: directly (no
    manifest-anchor demand — the SI-58 lesson, as on the
    diff view's reads), but the hash chain must verify
    before anything is folded from it."""
    from si.journal import open_journal
    journal = open_journal(bundle_dir)
    if not journal.verify_chain():
        journal.close()
        raise ValueError(
            "journal hash chain does not verify: refusing "
            "to resume from an unverified journal (fail "
            "closed)")
    return journal


def resume_bundle(bundle_dir: str, drain: bool = False) -> dict:
    """Open ``bundle_dir``, verify its chain, and report
    where work stopped. With ``drain``, additionally drain
    every task that still has queued or claimed intents,
    through the existing :class:`~si.gaia.drain.Drainer`
    over each task's journaled work root, then re-fold and
    report the state after the drain.

    Without ``drain`` this writes nothing: no journaling, no
    re-anchor, no manifest touch."""
    journal = _open_read(bundle_dir)
    try:
        report = resume_report(journal)
    finally:
        journal.close()
    report["bundle"] = bundle_dir
    report["drained"] = False
    if not drain:
        return report

    from si.bundle import (
        _anchor_checkpoint, _write_manifest, load_bundle,
        load_policy)
    from si.gaia.drain import Drainer
    from si.journal import open_journal

    # A bundle left mid-queue by a stopped process has a
    # journal tip AHEAD of its manifest anchor — that lag is
    # the resume case itself, not tampering: the hash chain
    # (verified above, and again below) is the authority on
    # the journal. So: a fully verified load_bundle is used
    # when it succeeds; when it fails ONLY on the anchor
    # mismatch, the manifest is read raw and the journal is
    # opened without it (the SI-58 lesson). Any other
    # verification failure propagates, fail closed. After
    # the drain the manifest is re-anchored — the pattern
    # the escalation-resolution act uses after journaling
    # (SI-113) — so the bundle is left fully verified for
    # its next opener.
    try:
        manifest = load_bundle(bundle_dir)
        anchored = True
    except Exception as e:
        if "anchor does not match" not in str(e):
            raise
        with open(os.path.join(bundle_dir, "manifest.json"),
                  "rb") as f:
            manifest = json.loads(f.read().decode("utf-8"))
        anchored = False
    policy = load_policy(bundle_dir)
    journal = open_journal(bundle_dir, manifest) if anchored \
        else open_journal(bundle_dir)
    try:
        if not journal.verify_chain():
            raise ValueError(
                "journal hash chain does not verify: refusing "
                "to drain an unverified journal (fail closed)")
        roots = _task_work_roots(journal)
        results = []
        for task in report["tasks"]:
            task_seq = task["task_seq"]
            if task_seq is None:
                continue
            if not (task["queued"] or task["claimed"]
                    or task["by_state"].get("held")):
                continue
            work_root = roots.get(task_seq) or bundle_dir
            task_policy = dict(policy)
            task_policy["tool_work_root"] = work_root
            drainer = Drainer(journal, bundle_dir, manifest,
                              task_policy,
                              os.path.realpath(work_root))
            res = drainer.drain_task(task_seq)
            results.append({
                "task_seq": task_seq,
                "work_root": work_root,
                "sync_reason": res.get("sync_reason"),
                "claims": len(res.get("claims") or []),
                "executions": {
                    edit_id: (execution.get("status")
                              if isinstance(execution, dict)
                              else None)
                    for edit_id, execution
                    in (res.get("executions") or {}).items()},
                "skips": len(res.get("skips") or []),
                "summary": res.get("summary"),
            })
        if results:
            updated = _anchor_checkpoint(
                journal, manifest, manifest["head"],
                note="gaia resume drain (SI-131/RESUME-1): "
                     "manifest re-anchored after draining "
                     "the journal's queue")
            _write_manifest(bundle_dir, updated)
        after = resume_report(journal)
    finally:
        journal.close()
    report["drained"] = True
    report["drain_results"] = results
    report["after"] = {
        "tip": after["tip"],
        "chain_verified": after["chain_verified"],
        "totals": after["totals"],
        "tasks": after["tasks"],
    }
    return report


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------

def render_text(report: dict, bundle_dir: str = "-") -> str:
    tip = report["tip"]
    totals = report["totals"]
    lines = [
        f"bundle: {bundle_dir}",
        f"tip: seq={tip['seq']} hash={tip['hash']}",
        f"chain: {'verified' if report['chain_verified'] else 'FAILED'}",
        f"intents: total={totals['total']} "
        f"queued={totals['queued']} claimed={totals['claimed']} "
        f"executed={totals['executed']} "
        f"terminal={totals['terminal']} "
        f"last_activity_seq={totals['last_activity_seq']}",
    ]
    for task in report["tasks"]:
        lines.append(
            f"task {task['task_seq']}: total={task['total']} "
            f"queued={task['queued']} claimed={task['claimed']} "
            f"executed={task['executed']} "
            f"terminal={task['terminal']} "
            f"last_activity_seq={task['last_activity_seq']}")
        for intent in task["intents"]:
            lines.append(
                f"  seq {intent['intent_seq']}  "
                f"{intent['edit_id']}  tool={intent['tool']}  "
                f"state={intent['state']}"
                + (f"  outcome={intent['outcome_status']}"
                   if intent["outcome_status"] else ""))
    if report.get("drained"):
        for res in report.get("drain_results") or []:
            lines.append(
                f"drained task {res['task_seq']}: "
                f"sync_reason={res['sync_reason']} "
                f"claims={res['claims']} "
                f"executions={res['executions']}")
        after = report["after"]["totals"]
        lines.append(
            f"after drain: tip seq={report['after']['tip']['seq']} "
            f"queued={after['queued']} claimed={after['claimed']} "
            f"executed={after['executed']} "
            f"terminal={after['terminal']}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI front-ends (module main + the si.cli wiring share `execute`)
# ---------------------------------------------------------------------------

def execute(args) -> int:
    """Run one parsed ``gaia-resume`` command. Returns 0 on
    success, 1 on a refused resume (broken chain)."""
    print(f"# {RESUME_LABEL}")
    try:
        report = resume_bundle(args.path, drain=args.drain)
    except ValueError as e:
        print(f"si: error: {e}", file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(report, indent=2, default=str))
    else:
        print(render_text(report, bundle_dir=args.path))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="si.gaia.resume",
        description="SI-131/RESUME-1: fold a bundle's "
                    "journal in this (fresh) process and "
                    "report exactly where work stopped; "
                    "with --drain, continue draining the "
                    "journal's own queue through the "
                    "existing Drainer. Single-node, same "
                    "bundle — not cross-machine, not a "
                    "fleet.")
    parser.add_argument("path", help="bundle directory")
    parser.add_argument("--drain", action="store_true",
                        help="after reporting, drain claimable "
                             "queued intents through the "
                             "existing Drainer (same gate/"
                             "journal semantics; nothing "
                             "bypassed)")
    parser.add_argument("--json", action="store_true",
                        help="print the report as JSON")
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return execute(args)
    except Exception as e:  # bundle open etc: fail closed, loud
        print(f"si: FAILED: {type(e).__name__}: {e}",
              file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
