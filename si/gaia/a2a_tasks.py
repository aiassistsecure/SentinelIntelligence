"""Gaia A2A task endpoints (SI-135): the task surface behind
the SI-129 Agent Card.

SI-129 shipped the Agent Card as DISCOVERY ONLY: no task
endpoints existed, and the card said so. This module is the
smallest real task surface behind that card, served by the
existing Gaia service (:mod:`si.gaia.service`, the
``si gaia-serve`` HTTP server — same bind, same process, no
new server):

    POST /a2a/tasks            submit ONE tool intent as a task
    GET  /a2a/tasks/<seq>      that task's current folded state
    GET  /a2a/tasks            every task's folded state

**A2A here means agent-to-agent in the plain sense** (Mark's
standing definition). The Linux Foundation A2A specification
is NOT a dependency of this project: there is no JSON-RPC
``tasks/send`` / ``tasks/get`` surface, and **no spec
compliance is claimed**. What is borrowed is the task-state
*vocabulary* — submitted / working / completed / failed /
input-required style names — mapped onto Gaia's folded
journal states by :func:`a2a_state_for_states`, with the
mapping printed in docs/SI-135-a2a-tasks.md.

**The governance path is the existing one, unchanged.** A
submission is validated *before* anything is journaled
(unknown tool, invalid args, empty reason — the
:func:`si.gaia.mcp_client.governed_call` order), then:

1. a task entry is journaled
   (:func:`si.gaia.task.record_task_entry`, with the
   submitter as an asserted provenance field — NOT
   authentication, the B-5 discipline);
2. the single tool intent is gated and journaled by the
   existing admission act
   (:func:`si.gaia.drain.admit_tool_intent`): the gate prices
   it and the verdict lands in the journal before anything
   could run — exactly as every other Gaia intent;
3. the manifest checkpoint is re-anchored, as SI-121's
   submit does.

**There is no executor in this module and the submission
endpoint executes nothing.** On ADMIT the intent rests
``queued``: execution happens only through the existing
queue/drain machinery (the Q-1 Drainer) — driven by the task
loop, by an operator, or, since SI-143, by the explicit
execute act ``POST /a2a/tasks/<seq>/execute``
(:mod:`si.gaia.a2a_exec`), never as a side effect of a
submission. Since SI-158 a task resting queued can also be
concluded by the explicit cancel act
``POST /a2a/tasks/<seq>/cancel``
(:mod:`si.gaia.a2a_cancel`), which journals a
``queue_cancel`` entry and folds the intent ``cancelled`` —
a new journaled fact, never a rewrite of the admission. On ESCALATE
the task rests ``escalated`` — visible, unresolved, NOT
executed, awaiting the existing operator resolution path. On
REJECT the work is refused; the rejection itself is journaled
(gate verdicts always are) and the verdict is visible in the
response.

**Trust model — a limitation, stated plainly:** the Gaia
service has NO authentication and binds loopback by default.
These endpoints inherit that exactly: anyone who can reach
the port can submit. Do not expose the service beyond
localhost without your own controls in front of it.

Stdlib only. CPU only. No secrets.
"""
from __future__ import annotations

import os

#: The submitted-via value journaled on every A2A task entry.
A2A_SUBMITTED_VIA = "a2a-tasks (SI-135/A2A-TASK-1)"

#: The honest scope label, carried on every A2A task response.
A2A_TASKS_LABEL = (
    "a2a tasks (SI-135/A2A-TASK-1): agent-to-agent in the "
    "plain sense — NOT the Linux Foundation A2A spec and no "
    "spec compliance is claimed; the spec's task-state "
    "vocabulary is borrowed and mapped onto folded journal "
    "states. A submission is one tool intent, gated and "
    "journaled before anything runs; submission itself "
    "executes nothing — an ADMIT rests queued for the "
    "existing queue/drain machinery (or the explicit SI-143 "
    "execute act), an ESCALATE rests escalated and "
    "unexecuted, a REJECT is refused with its verdict "
    "journaled. No authentication: loopback bind only, do "
    "not expose beyond localhost")

#: One folded journal intent state -> the borrowed A2A-style
#: task state name. The mapping is the whole claim: every name
#: on the right is a reading of the folded state on the left,
#: never a second store. ``escalated`` and ``outcome-unknown``
#: map to ``input-required`` because both rest awaiting an
#: operator act (resolution / disposition) — input the agent
#: cannot supply itself.
INTENT_STATE_TO_A2A = {
    "proposed": "submitted",
    "queued": "working",
    "claimed": "working",
    "held": "working",
    "executed": "completed",
    "escalated": "input-required",
    "outcome-unknown": "input-required",
    "rejected": "rejected",
    "refused-at-claim": "failed",
    "skipped": "canceled",
    "cancelled": "canceled",
}

#: Folded states after which an intent never moves again
#: without an operator act (the fold's TERMINAL_STATES plus
#: the operator-gated outcome-unknown).
_TERMINAL_FOR_TASK = {
    "rejected", "escalated", "executed", "refused-at-claim",
    "skipped", "outcome-unknown", "cancelled",
}


def a2a_state_for_states(states) -> str:
    """One task's A2A-style state from its intents' folded
    states (a list of §5.2 state names).

    Deterministic aggregation: no intents -> ``submitted``
    (the task entry exists, nothing proposed under it yet);
    any intent still in flight (proposed / queued / claimed /
    held) -> ``working``; otherwise every intent is terminal
    and the task takes the strongest resting signal —
    ``input-required`` if any intent awaits an operator,
    ``failed`` if any was refused at claim, ``rejected`` if
    any was gate-rejected, ``completed`` if any executed,
    ``canceled`` when only skips / cancellations remain.
    """
    states = list(states or [])
    if not states:
        return "submitted"
    if any(s not in _TERMINAL_FOR_TASK for s in states):
        return "working"
    if any(s in ("escalated", "outcome-unknown") for s in states):
        return "input-required"
    if "refused-at-claim" in states:
        return "failed"
    if "rejected" in states:
        return "rejected"
    if "executed" in states:
        return "completed"
    return "canceled"


def a2a_state_for_view(view: dict) -> str:
    """The A2A-style state of one queue_state_view dict."""
    return a2a_state_for_states(
        intent.get("state") for intent in view.get("intents") or [])


# -- submission validation -----------------------------------------------------

def validate_a2a_submission(payload) -> tuple[dict | None, list]:
    """Validate one A2A task submission; fail closed, BEFORE
    any journaling (the governed-call order: a malformed
    proposal is refused, never gated).

    Returns ``(normalised, [])`` or ``(None, problems)`` with
    every problem itemised. Normalised: ``tool``, ``args``
    (object, schema-validated against the live registry),
    ``reason``, ``submitter`` (optional asserted identity,
    defaulting to ``"a2a-client"``), ``instruction``
    (optional; defaults to the reason), ``work_root``
    (optional string).
    """
    if not isinstance(payload, dict):
        return None, ["submission body must be a JSON object"]
    problems: list = []

    tool = payload.get("tool")
    spec = None
    if not isinstance(tool, str) or not tool.strip():
        problems.append(
            "tool is mandatory: a non-empty string naming one "
            "registered tool (si.gaia.registry)")
    else:
        from si.gaia.registry import get_tool
        spec = get_tool(tool)
        if spec is None:
            problems.append(
                f"unknown tool {tool!r}: not in si.gaia.registry "
                f"— refused before journaling")

    args = payload.get("args", {})
    if not isinstance(args, dict):
        problems.append(
            "args must be a JSON object of tool arguments")
    elif spec is not None:
        from si.gaia.registry import validate_args
        violations = validate_args(spec, args)
        if violations:
            problems.append(
                f"invalid args for tool {tool!r}: "
                + "; ".join(violations)
                + " — refused before journaling")

    reason = payload.get("reason")
    if not isinstance(reason, str) or not reason.strip():
        problems.append(
            "reason is mandatory: a non-empty string — the "
            "intent's journaled reason (no reason, no task)")

    submitter = payload.get("submitter", "a2a-client")
    if not isinstance(submitter, str) or not submitter.strip():
        problems.append(
            "submitter must be a non-empty string when given "
            "(an asserted provenance identity, never verified)")

    instruction = payload.get("instruction")
    if instruction is not None and (
            not isinstance(instruction, str)
            or not instruction.strip()):
        problems.append(
            "instruction must be a non-empty string when given")

    work_root = payload.get("work_root")
    if work_root is not None and not isinstance(work_root, str):
        problems.append("work_root must be a string path when given")

    if problems:
        return None, problems
    return {
        "tool": tool,
        "args": dict(args),
        "reason": reason,
        "submitter": submitter,
        "instruction": instruction or reason,
        "work_root": work_root,
    }, []


# -- the task surface ------------------------------------------------------------

def _task_view(journal, task_seq: int) -> dict:
    """One task's folded queue view; KeyError when no task
    entry exists at ``task_seq`` (an unknown task is reported
    as unknown, never fabricated — the trail's discipline)."""
    from si.gaia.queue import fold_queue, queue_state_view
    task_rows = journal.backend.find(
        "experiences", filter={"kind": "task", "seq": task_seq},
        limit=1)
    if not task_rows:
        raise KeyError(f"no task entry journaled at seq {task_seq}")
    return queue_state_view(fold_queue(journal, task_seq=task_seq),
                            task_seq)


def _a2a_task_record(journal, task_seq: int) -> dict:
    """The A2A-shaped reading of one journaled task: handle,
    borrowed-vocabulary state, the folded queue view, and the
    task entry's own provenance fields."""
    view = _task_view(journal, task_seq)
    rows = journal.backend.find(
        "experiences", filter={"kind": "task", "seq": task_seq},
        limit=1)
    record = (rows[0].get("record") or {}) if rows else {}
    verdicts = [intent.get("verdict") for intent in view["intents"]]
    return {
        "task_seq": task_seq,
        "task_ref": f"task@{task_seq}",
        "a2a_state": a2a_state_for_view(view),
        "verdict": verdicts[0] if len(verdicts) == 1 else None,
        "verdicts": verdicts,
        "submitter": record.get("submitter"),
        "submitted_via": record.get("submitted_via"),
        "instruction": record.get("instruction"),
        "queue": view,
        "label": A2A_TASKS_LABEL,
    }


def submit_a2a_task(bundle_dir: str, payload,
                    policy: dict | None = None) -> dict:
    """Validate, journal, and price one A2A task submission.

    A refused (invalid) submission returns ``{"status":
    "refused", "problems": [...], "journaled": False}`` and
    nothing is journaled — validation completes before the
    bundle is opened. A valid submission journals the task
    entry and the one tool intent through the existing gate
    path (:func:`si.gaia.drain.admit_tool_intent`), re-anchors
    the manifest, and returns the task handle (the journal
    task seq), the gate verdict, and the folded state. The
    intent is NOT executed here on any verdict: ADMIT rests
    queued, ESCALATE rests escalated, REJECT rests rejected
    (the service maps that outcome to HTTP 422 — refused work,
    verdict visible, rejection journaled).
    """
    normalised, problems = validate_a2a_submission(payload)
    if normalised is None:
        return {
            "status": "refused",
            "problems": problems,
            "journaled": False,
            "label": A2A_TASKS_LABEL,
        }

    from si.bundle import (
        _anchor_checkpoint, _write_manifest, load_bundle,
        load_policy)
    from si.gaia.drain import admit_tool_intent
    from si.gaia.task import record_task_entry
    from si.gate import Gate, Intent
    from si.journal import open_journal
    from si.probes import is_miniature_probe_bundle

    bundle_dir = os.path.abspath(bundle_dir)
    manifest = load_bundle(bundle_dir)
    if policy is None:
        policy = load_policy(bundle_dir)
    gate = Gate(policy)
    journal = open_journal(bundle_dir, manifest)
    try:
        work_root = normalised["work_root"] \
            or policy.get("tool_work_root") or bundle_dir
        task = record_task_entry(
            journal, normalised["instruction"], work_root,
            submitter=normalised["submitter"],
            submitted_via=A2A_SUBMITTED_VIA)
        # The gate context is built exactly as the B-3 task
        # loop builds it (si.gaia.task.run_task): a miniature
        # bundle is priced LIVE through ProbeContext, any
        # other bundle through the non-live ToolContext
        # (shadow pricing — the B-2 live set escalates there,
        # as it does for every non-loop surface).
        if is_miniature_probe_bundle(manifest):
            from si.probes import ProbeContext
            ctx = ProbeContext(bundle_dir, manifest, policy=policy)
        else:
            from si.gaia.context import ToolContext
            ctx = ToolContext(bundle_dir=bundle_dir)
        ctx.tool_work_root = work_root
        ctx.tool_task_seq = task["seq"]
        intent = Intent(
            kind="tool", tool=normalised["tool"],
            args=normalised["args"], reason=normalised["reason"],
            parents=[task["ref"]], source_seqs=[task["seq"]])
        outcome = admit_tool_intent(journal, gate, ctx, intent)
        record = _a2a_task_record(journal, task["seq"])
        updated = _anchor_checkpoint(
            journal, manifest, manifest["head"],
            note=f"a2a task {task['ref']} {normalised['tool']} "
                 f"{outcome['verdict'].lower()} (SI-135/"
                 f"A2A-TASK-1: journaled via the existing gate "
                 f"path, not executed by this surface)")
        _write_manifest(bundle_dir, updated)
    finally:
        journal.close()
    record.update({
        "status": "rejected" if outcome["verdict"] == "REJECT"
                  else "submitted",
        "verdict": outcome["verdict"],
        "edit_id": outcome["edit_id"],
        "effective_class": outcome["effective_class"],
        "execution": outcome["execution"],
        "journaled": True,
    })
    return record


def get_a2a_task(bundle_dir: str, task_seq: int) -> dict:
    """One task's current A2A reading, folded fresh from the
    journal. Raises KeyError for an unknown task. Read-only:
    journals nothing (the SI-58 read pattern — open the
    journal directly; the bundle was verified at service
    startup, and the chain is verified here before folding).
    """
    from si.journal import open_journal
    bundle_dir = os.path.abspath(bundle_dir)
    journal = open_journal(bundle_dir)
    try:
        if not journal.verify_chain():
            raise ValueError(
                "journal hash chain does not verify — refusing "
                "to report an unverified task state (fail closed)")
        return _a2a_task_record(journal, task_seq)
    finally:
        journal.close()


def list_a2a_tasks(bundle_dir: str) -> dict:
    """Every journaled task's A2A reading, in task-seq order.
    Read-only, same fail-closed chain discipline as
    :func:`get_a2a_task`."""
    from si.journal import open_journal
    bundle_dir = os.path.abspath(bundle_dir)
    journal = open_journal(bundle_dir)
    try:
        if not journal.verify_chain():
            raise ValueError(
                "journal hash chain does not verify — refusing "
                "to report unverified task states (fail closed)")
        rows = journal.backend.find(
            "experiences", filter={"kind": "task"})
        seqs = sorted({row.get("seq") for row in rows
                       if isinstance(row.get("seq"), int)})
        tasks = [_a2a_task_record(journal, seq) for seq in seqs]
    finally:
        journal.close()
    return {"tasks": tasks, "count": len(tasks),
            "label": A2A_TASKS_LABEL}


__all__ = [
    "A2A_SUBMITTED_VIA",
    "A2A_TASKS_LABEL",
    "INTENT_STATE_TO_A2A",
    "a2a_state_for_states",
    "a2a_state_for_view",
    "get_a2a_task",
    "list_a2a_tasks",
    "submit_a2a_task",
    "validate_a2a_submission",
]
