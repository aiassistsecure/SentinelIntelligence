"""Gaia A2A task execution (SI-143): the explicit execute act
behind the SI-135 task surface.

SI-135 shipped the A2A task endpoints with **no executor in
the surface**: a submission is gated and journaled, an ADMIT
rests ``queued``, an ESCALATE rests ``escalated`` and
unexecuted, a REJECT rests rejected. Execution, when it
happened at all, happened only through the queue/drain
machinery driven from elsewhere (the B-3 task loop, or an
operator's ``gaia-resume --drain``). This module closes that
gap with ONE new act:

    POST /a2a/tasks/<seq>/execute

backed by :func:`execute_a2a_task` here, which drains exactly
that one task through the existing :class:`si.gaia.drain.Drainer`
— the same claim → ``execute_journaled`` → outcome path every
other Gaia execution takes. **No new executor exists in this
module**, and nothing here gates, prices, or re-derives an
intent: the executor runs exactly the intent the gate
journaled at submission (tool + args read back from the
journal by the drainer/executor machinery, never from this
request — the execute request carries no tool, no args, and
any body sent with it is ignored).

**Why an explicit act, not drain-on-submit.** The gate /
execute boundary is the design's load-bearing wall: SI-135's
submission act *prices and journals*; it never runs. Folding
execution into the submission POST would make every
submission a potential execution trigger and blur that
boundary. A separate, explicit execute act — the service-side
sibling of ``gaia-resume --drain`` (SI-131), scoped to one
task — keeps admission and execution as two distinct
journaled acts: a client (or operator) submits, reads the
verdict back, and only then asks for execution. It also keeps
the SI-135 responses byte-stable: a submission still returns
with the intent resting queued.

**What the act does, by folded state** (the fold is read
fresh, chain verified, fail closed — the SI-135 read
discipline):

- any intent ``executed`` -> ``already-executed``: the
  journaled outcome is reported, nothing is journaled, no
  server-side work is contacted again. Exactly-once is a
  fold fact, not a lock: a repeat trigger, a service restart,
  or a second drainer all read the same fold and stop here.
- no intent ``queued`` / ``claimed`` / ``held`` (the task
  rests ``escalated`` or ``rejected``, or concluded some
  other way) -> ``not-executable``: the resting states are
  named, nothing is journaled, and the Drainer is never
  constructed. An ESCALATE rests for the existing operator
  resolution path; this act is not a resolution and never
  spends one. A REJECT never executes, here or anywhere.
- otherwise -> the task is drained through the existing
  Drainer over the task's *journaled* work root (the task
  entry's own ``work_root``, the SI-131 reading; absent one,
  the policy's ``tool_work_root``, then the bundle directory
  — the most restrictive scope). The drain journals the
  claim and the outcome exactly as any drain does; the
  manifest is re-anchored afterwards (the SI-113 pattern).
  The reply carries the drain summary and the task's fresh
  folded reading: ``executed`` when the intent now folds
  executed, ``concluded`` when the drain concluded it any
  other journaled way (refused-at-claim, skipped — the fold
  in the reply says which).

Outcomes are visible through the surfaces that already exist:
the SI-135 GET fold (the intent's ``outcome_seq`` /
``outcome_status`` and the task's A2A state ``completed``)
and the SI-139 SSE stream (the claim and outcome rows move
the task's derived state as they are journaled).

**Trust model — unchanged, stated plainly:** the Gaia
service has NO authentication and binds loopback by default.
The execute act inherits that exactly: anyone who can reach
the port can trigger execution of an already-admitted task.
That is a real widening of what a port-reacher can do —
submission alone could not run anything before SI-143 — and
it is why the act executes only what the gate already
admitted, exactly as journaled. Do not expose the service
beyond localhost without your own controls in front of it.

**A2A here means agent-to-agent in the plain sense** (Mark's
standing definition); no A2A spec compliance is claimed and
no JSON-RPC method is added by this slice.

Stdlib only. CPU only. No secrets.
"""
from __future__ import annotations

import os

#: The submitted-via style label for the execute act, carried
#: on every execute response.
A2A_EXEC_LABEL = (
    "a2a task execution (SI-143/A2A-EXEC-1): an explicit "
    "execute act on the SI-135 task surface — POST "
    "/a2a/tasks/<seq>/execute drains that one task through "
    "the existing Q-1 Drainer; the executor runs exactly the "
    "intent the gate journaled at submission (tool + args "
    "from the journal, never from this request; any request "
    "body is ignored). Only ADMIT-verdict intents execute: "
    "an ESCALATE rests for operator resolution and a REJECT "
    "never executes. Exactly-once is a fold fact — a repeat "
    "act on an executed task reports the journaled outcome "
    "and journals nothing. No authentication: loopback bind "
    "only, do not expose beyond localhost. Agent-to-agent "
    "in the plain sense — no A2A spec compliance is claimed")

#: Folded intent states from which a drain may still move a
#: task (the SI-131 resume drain's own trigger set).
_DRAINABLE_STATES = {"queued", "claimed", "held"}


def execute_a2a_task(bundle_dir: str, task_seq: int,
                     policy: dict | None = None) -> dict:
    """Execute one A2A task's admitted intent, exactly once.

    Reads the task's folded state first (chain verified, fail
    closed). An already-executed task returns
    ``{"status": "already-executed", ...}`` and journals
    nothing; a task with nothing drainable returns
    ``{"status": "not-executable", ...}`` naming the resting
    intent states, journals nothing, and never constructs the
    Drainer. Otherwise the task is drained through the
    existing :class:`si.gaia.drain.Drainer` and the reply is
    the task's fresh folded reading plus the drain summary,
    with ``status`` ``executed`` or ``concluded``.

    Raises KeyError for an unknown task seq (no task entry
    journaled there) — an unknown task is reported as
    unknown, never fabricated (the SI-135 discipline).
    """
    from si.gaia.a2a_tasks import _a2a_task_record
    from si.journal import open_journal

    bundle_dir = os.path.abspath(bundle_dir)
    journal = open_journal(bundle_dir)
    try:
        if not journal.verify_chain():
            raise ValueError(
                "journal hash chain does not verify — refusing "
                "to execute against an unverified journal "
                "(fail closed)")
        record = _a2a_task_record(journal, task_seq)
    finally:
        journal.close()

    intents = record["queue"]["intents"]
    states = [intent.get("state") for intent in intents]
    if any(state == "executed" for state in states):
        record.update({
            "status": "already-executed",
            "drained": False,
            "execution": None,
            "label": A2A_EXEC_LABEL,
        })
        return record
    if not any(state in _DRAINABLE_STATES for state in states):
        record.update({
            "status": "not-executable",
            "drained": False,
            "execution": None,
            "resting_states": states,
            "label": A2A_EXEC_LABEL,
        })
        return record

    from si.bundle import (
        _anchor_checkpoint, _write_manifest, load_bundle,
        load_policy)
    from si.gaia.drain import Drainer
    from si.gaia.resume import _task_work_roots

    manifest = load_bundle(bundle_dir)
    if policy is None:
        policy = load_policy(bundle_dir)
    journal = open_journal(bundle_dir, manifest)
    try:
        if not journal.verify_chain():
            raise ValueError(
                "journal hash chain does not verify — refusing "
                "to execute against an unverified journal "
                "(fail closed)")
        work_root = _task_work_roots(journal).get(task_seq) \
            or policy.get("tool_work_root") or bundle_dir
        task_policy = dict(policy)
        task_policy["tool_work_root"] = work_root
        drainer = Drainer(journal, bundle_dir, manifest,
                          task_policy, os.path.realpath(work_root))
        res = drainer.drain_task(task_seq)
        executions = {
            edit_id: (execution.get("status")
                      if isinstance(execution, dict) else None)
            for edit_id, execution
            in (res.get("executions") or {}).items()}
        drained = bool(res.get("claims") or executions
                       or res.get("skips"))
        if drained:
            updated = _anchor_checkpoint(
                journal, manifest, manifest["head"],
                note=f"a2a task task@{task_seq} drained by the "
                     f"SI-143 execute act (existing Q-1 "
                     f"Drainer; manifest re-anchored after the "
                     f"drain)")
            _write_manifest(bundle_dir, updated)
        record = _a2a_task_record(journal, task_seq)
    finally:
        journal.close()
    after_states = [intent.get("state")
                    for intent in record["queue"]["intents"]]
    record.update({
        "status": "executed" if "executed" in after_states
                  else "concluded",
        "drained": drained,
        "execution": {
            "claims": len(res.get("claims") or []),
            "executions": executions,
            "skips": len(res.get("skips") or []),
            "sync_reason": res.get("sync_reason"),
            "summary": res.get("summary"),
        },
        "label": A2A_EXEC_LABEL,
    })
    return record


__all__ = [
    "A2A_EXEC_LABEL",
    "execute_a2a_task",
]
