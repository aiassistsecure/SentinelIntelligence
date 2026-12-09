"""Gaia A2A task cancellation (SI-158): the explicit cancel
act behind the SI-135 task surface, sibling of the SI-143
execute act.

SI-135 shipped the A2A task endpoints, SI-143 added the
explicit execute act, and between them a submitted task had
exactly two fates once it rested ``queued``: be executed, or
rest queued forever. There was no way for a client to retire
work it no longer wanted — the queue's only "never runs"
conclusions were the drainer's own (a §7.3 dependency skip,
a claim-time refusal). This module closes that gap with ONE
new act:

    POST /a2a/tasks/<seq>/cancel

backed by :func:`cancel_a2a_task` here, which journals ONE
``queue_cancel`` entry
(:func:`si.gaia.queue.record_queue_cancel`) naming the
task's intent. The shared fold
(:func:`si.gaia.queue.fold_queue`) — the same fold the
SI-135 read surface, the SI-143 execute act, and the SI-139
stream all derive state from — folds that entry to the
terminal intent state ``cancelled``, which the SI-135
vocabulary mapping reads as the task state ``canceled``.
**No second state derivation exists**: the cancel act
decides from the fold, the execute act sees the cancellation
through the fold, and the stream shows the transition
because it re-folds at the cancel entry's journal seq.

**Cancellation is a new journaled fact, never a rewrite.**
The gate's admission (verdict, gate report, the intent
itself) stays in the journal exactly as submitted; the
cancel entry is a later, separate act standing beside it,
in the pattern of the §13.4 disposition and the SI-92
resolution. Nothing is edited, nothing is un-journaled, and
cancellation **never un-executes anything**: a task that
already ran cannot be cancelled at all (below).

**Why an explicit act, mirroring SI-143.** The same
load-bearing boundary: submission prices and journals, the
execute act runs, and now the cancel act retires — three
distinct journaled acts, none folded into another. A cancel
is not a submission flag and not a drainer side effect; it
is a deliberate POST against a task handle, taken only
after the task's folded state has been read back, chain
verified, fail closed — the SI-135/SI-143 read discipline.
The request carries no tool, no args, no reason: any body
sent with it is ignored (never read), exactly as the
execute act ignores its body.

**What the act does, by folded state** (an A2A task carries
exactly one intent, so the task's state is its intent's):

- intent ``queued`` or ``held`` (admitted, unexecuted, not
  claimed) -> ``cancelled``: one ``queue_cancel`` entry is
  journaled, the manifest is re-anchored (the SI-113
  pattern), and the reply is the task's fresh folded
  reading. The intent never executes afterwards: the
  drainer claims only ``queued`` intents, and the execute
  act finds nothing drainable.
- every intent already ``cancelled`` -> ``already-cancelled``:
  the resting state is reported, nothing is journaled.
  Idempotency is a fold fact, not a lock — a repeat act, a
  service restart, or a second caller all read the same
  fold and stop here (the mirror of SI-143's
  ``already-executed``).
- intent ``executed`` -> ``not-cancellable`` (the service
  maps it to HTTP 409): what ran, ran; cancellation does
  not reach backwards. Nothing is journaled.
- intent ``escalated`` or ``rejected`` -> ``not-cancellable``
  (409): an ESCALATE rests for the existing operator
  resolution path — this act is not a resolution and never
  spends one — and a REJECT is already the gate's refusal.
  Nothing is journaled.
- intent ``claimed`` -> ``not-cancellable`` (409): a claim
  means a drainer may be executing the intent right now;
  the act will not pretend to pre-empt an in-flight
  execution whose outcome is about to be journaled.
- any other resting state (``proposed``,
  ``refused-at-claim``, ``skipped``, ``outcome-unknown``)
  -> ``not-cancellable`` (409), the resting states named.
  Nothing is journaled, and no Drainer is ever constructed
  by this module — there is nothing here that can run work.

Outcomes are visible through the surfaces that already
exist: the SI-135 GET fold (the intent's ``state`` is
``cancelled`` with its ``cancel_seq`` / ``cancel_cause``,
and the task's A2A state is ``canceled``) and the SI-139
SSE stream (the cancel entry moves the task's derived
state to ``canceled`` at the entry's journal seq).

**Trust model — unchanged, stated plainly:** the Gaia
service has NO authentication and binds loopback by
default. The cancel act inherits that exactly: anyone who
can reach the port can cancel a queued task. That is a
real (if lesser) widening beside SI-143's: a port-reacher
can now retire admitted work before it runs — a denial of
the task, never an execution of anything. Do not expose
the service beyond localhost without your own controls in
front of it.

**A2A here means agent-to-agent in the plain sense**
(Mark's standing definition); this act is a Gaia-native
POST on the task surface, **not** the A2A specification's
``tasks/cancel`` JSON-RPC method, and no spec compliance
is claimed.

Stdlib only. CPU only. No secrets.
"""
from __future__ import annotations

import os

#: The honest scope label for the cancel act, carried on
#: every cancel response.
A2A_CANCEL_LABEL = (
    "a2a task cancellation (SI-158/A2A-CANCEL-1): an "
    "explicit cancel act on the SI-135 task surface — POST "
    "/a2a/tasks/<seq>/cancel journals one queue_cancel "
    "entry for a task whose intent still rests queued or "
    "held, and the shared fold concludes it cancelled; "
    "cancellation is a new journaled fact beside the "
    "admission, never a rewrite, and it never un-executes "
    "anything (an executed, escalated, rejected or claimed "
    "task is not-cancellable, 409, nothing journaled). A "
    "repeat act on a cancelled task reports the resting "
    "state and journals nothing. Any request body is "
    "ignored. No authentication: loopback bind only, do "
    "not expose beyond localhost. Agent-to-agent in the "
    "plain sense — NOT the A2A spec's tasks/cancel "
    "JSON-RPC method, and no spec compliance is claimed")

#: The journaled cause carried on every queue_cancel entry
#: this act writes.
_CANCEL_CAUSE = (
    "cancelled via the A2A cancel act (SI-158/A2A-CANCEL-1) "
    "while the intent still rested unexecuted; the intent "
    "never ran and never will")

#: Folded intent states the cancel act may conclude: the
#: intent was admitted and rests unexecuted and unclaimed.
#: ``held`` is a queued intent under an operator stop — it
#: rests exactly as queued does, and the cancel (a later
#: journaled fact) concludes it the same way.
_CANCELLABLE_STATES = {"queued", "held"}


def _resting_response(record: dict, states: list) -> dict:
    """The no-journal response for a task the act will not
    (or need not) cancel: ``already-cancelled`` when every
    intent already rests cancelled (idempotent repeat),
    otherwise ``not-cancellable`` with the resting states
    named."""
    if states and all(state == "cancelled" for state in states):
        record.update({
            "status": "already-cancelled",
            "cancelled": False,
            "cancellation": None,
            "label": A2A_CANCEL_LABEL,
        })
        return record
    record.update({
        "status": "not-cancellable",
        "cancelled": False,
        "cancellation": None,
        "resting_states": states,
        "label": A2A_CANCEL_LABEL,
    })
    return record


def cancel_a2a_task(bundle_dir: str, task_seq: int) -> dict:
    """Cancel one A2A task's still-resting intent, exactly once.

    Reads the task's folded state first (chain verified,
    fail closed). A task whose intent rests ``queued`` /
    ``held`` gets ONE ``queue_cancel`` entry journaled and
    the reply is its fresh folded reading with ``status``
    ``cancelled``. An already-cancelled task returns
    ``{"status": "already-cancelled", ...}`` and journals
    nothing; any other resting state returns
    ``{"status": "not-cancellable", ...}`` naming the
    resting intent states, and journals nothing.

    Raises KeyError for an unknown task seq (no task entry
    journaled there) — an unknown task is reported as
    unknown, never fabricated (the SI-135 discipline), and
    ValueError when the journal hash chain does not verify.
    """
    from si.gaia.a2a_tasks import _a2a_task_record
    from si.journal import open_journal

    bundle_dir = os.path.abspath(bundle_dir)
    journal = open_journal(bundle_dir)
    try:
        if not journal.verify_chain():
            raise ValueError(
                "journal hash chain does not verify — refusing "
                "to cancel against an unverified journal "
                "(fail closed)")
        record = _a2a_task_record(journal, task_seq)
    finally:
        journal.close()

    states = [intent.get("state")
              for intent in record["queue"]["intents"]]
    if not any(state in _CANCELLABLE_STATES for state in states):
        return _resting_response(record, states)

    from si.bundle import (
        _anchor_checkpoint, _write_manifest, load_bundle)
    from si.gaia.queue import record_queue_cancel

    manifest = load_bundle(bundle_dir)
    journal = open_journal(bundle_dir, manifest)
    try:
        if not journal.verify_chain():
            raise ValueError(
                "journal hash chain does not verify — refusing "
                "to cancel against an unverified journal "
                "(fail closed)")
        # Decide from the fresh fold inside the write handle,
        # not from the earlier read: what is journaled is a
        # cancel of intents that rest cancellable NOW.
        fresh = _a2a_task_record(journal, task_seq)
        entries = []
        for intent in fresh["queue"]["intents"]:
            if intent.get("state") in _CANCELLABLE_STATES:
                entries.append(record_queue_cancel(
                    journal, task_seq, intent["edit_id"],
                    intent["intent_seq"], _CANCEL_CAUSE))
        if not entries:
            fresh_states = [intent.get("state")
                            for intent in fresh["queue"]["intents"]]
            return _resting_response(fresh, fresh_states)
        updated = _anchor_checkpoint(
            journal, manifest, manifest["head"],
            note=f"a2a task task@{task_seq} cancelled by the "
                 f"SI-158 cancel act (queue_cancel journaled; "
                 f"manifest re-anchored after the act)")
        _write_manifest(bundle_dir, updated)
        record = _a2a_task_record(journal, task_seq)
    finally:
        journal.close()
    record.update({
        "status": "cancelled",
        "cancelled": True,
        "cancellation": {
            "entries": [entry["seq"] for entry in entries],
            "cause": _CANCEL_CAUSE,
        },
        "label": A2A_CANCEL_LABEL,
    })
    return record


__all__ = [
    "A2A_CANCEL_LABEL",
    "cancel_a2a_task",
]
