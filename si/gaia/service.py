"""Gaia B-5: agentic work as a service — the SI-side adapter
(SI-41 RFC §12.5(a), §15 B-5; slice SI-46).

B-1…B-3 built the agency loop (registry, gate, executor, task
loop); B-4 built the Hearth interface. This module is the
§12.5(a) surface, **SI side only**: a stdlib-HTTP service in
``si serve``'s pattern that accepts a task, runs it through the
B-3 machinery (:func:`si.gaia.task.run_task`), and returns the
result **with its provenance trail** serialised from the
journal — the task instruction, the submitter identity, every
intent, verdict, gate report, execution record, and the stop,
walkable end to end. The trail is the deliverable (§12.5(e)):
an external agent's work product is its output; an SI mind's
work product is its output **and** the gated, journaled,
replayable account of every action that produced it.

Surface (localhost by default; see the honesty labels below):

    GET  /              -> service description + honesty labels
    GET  /health        -> bundle id, head, service labels
    GET  /.well-known/agent-card.json
                        -> (SI-129) the A2A Agent Card, built per
                           request from the live tool registry;
                           since SI-135 it advertises the task
                           surface below — no A2A JSON-RPC methods
                           exist and no spec compliance is claimed
                           (see si.gaia.agent_card)
    POST /a2a/tasks     -> (SI-135) submit ONE tool intent as an
                           A2A-style task: validated before
                           journaling, then gated + journaled
                           through the existing path and NEVER
                           executed by this surface (an ADMIT
                           rests queued for the queue/drain
                           machinery; ESCALATE rests escalated;
                           REJECT is 422, verdict visible, the
                           rejection journaled); GET /a2a/tasks
                           and GET /a2a/tasks/<seq> read folded
                           task states back (see si.gaia.a2a_tasks)
    POST /a2a/tasks/<seq>/execute
                        -> (SI-143) the explicit execute act:
                           drain that one task through the
                           existing Q-1 Drainer — only the
                           journaled ADMIT intent executes,
                           exactly once; ESCALATE / REJECT are
                           409 and journal nothing (see
                           si.gaia.a2a_exec)
    POST /a2a/tasks/<seq>/cancel
                        -> (SI-158) the explicit cancel act:
                           journal one queue_cancel entry for
                           a task whose intent still rests
                           queued — the shared fold concludes
                           it cancelled and it never executes;
                           executed / ESCALATE / REJECT are
                           409 and journal nothing; a repeat
                           cancel reports the resting state
                           (see si.gaia.a2a_cancel)
    GET  /a2a/tasks/<seq>/stream
                        -> (SI-139) that task's A2A state
                           transitions as SSE over the SI-47
                           spine: derived from the journal,
                           id == causing row's seq, resumable,
                           live tail by poll-the-journal (see
                           si.gaia.a2a_stream)
    POST /tasks         -> submit one task; 200 returns the task
                           result + provenance trail; 400 returns
                           the validation problems and NOTHING
                           was journaled or run
    POST /gaia/proposals -> (S-2a) seam ingest of one fork
                           watcher proposal; 200 returns the ACK
                           {task_seq, journal_seq, verdict} after
                           journaling; 400 journals nothing
    GET  /tasks/<seq>   -> the provenance trail for the task
                           journaled at <seq>, rebuilt from the
                           journal (404 when no such task)
    GET  /events        -> (SI-47) the SSE event spine: every
                           journal row serialised as a
                           server-sent event whose id IS the
                           journal seq; resume via the
                           Last-Event-ID header (or ?after=);
                           replays, then follows live by
                           poll-the-journal (see si.gaia.events)

A submission is a JSON object::

    {"submitter": "<identity>",            # mandatory
     "instruction": "<task instruction>",  # mandatory
     "script": [<intent dict>, ...],       # mandatory, non-empty
     "work_root": "<path>",                # optional
     "cycles": <positive int>}             # optional

``script`` is the scripted proposer of RFC §14.1 — the same
intent-dict shape ``si task --script`` accepts, converted by the
same rules (:func:`intents_from_script` mirrors ``si.cli``'s
conversion).

**SI-53 adds the queue vocabulary (SI-50 §15.4, Q-3):**
``GET /tasks/<seq>/queue`` returns a task's folded queue in
§5.2's state names (also the ``queue`` field of a POST /tasks
response and of the trail's queue section, which now includes
``queue_outcome_unknown`` / ``queue_recovery_observation`` /
``queue_disposition`` entries), and
``POST /tasks/<seq>/dispositions`` is the operator disposition
act of §13.4 — an explicit journaled act on a verified
``outcome-unknown`` intent, after which the manifest is
re-anchored like the task machinery re-anchors. See
:data:`QUEUE_EXPOSURE_LABEL`. There is no other proposer: **no trained mind
proposes tool intents yet** (§14), and this adapter does not
invent a default mind — a submission without a script is
refused, exactly as ``si task`` without ``--script`` refuses.

**Submitter identity (§12.5(a)'s priced risk).** A task from
the network is an operator instruction only if the service's
auth story says so — and B-5 has **no auth story**: the
submitter identity is a mandatory *journaled provenance field*
(no identity, no task: a submission without one is refused
before anything is journaled), carried on the task entry, the
response, and the trail, labelled everywhere with
:data:`si.gaia.task.SUBMITTER_IDENTITY_LABEL` — asserted,
**not authentication**: no credential is checked and the
identity is not verified (the ``si admit`` --operator
precedent). Multi-tenancy is out of scope until a real auth
story exists (RFC §19), and nothing here claims one. The
service binds localhost by default and carries **no security
claim**: do not expose it beyond localhost without putting
your own controls in front of it (``si serve``'s discipline,
kept verbatim in spirit).

**Exposure through the Hearth gateway is NOT built.** That
route is proposal **H-2** (§12.6) — Mark's to build in the
Hearth repo. B-5 completes without it and says so
(:data:`GATEWAY_EXPOSURE_LABEL` rides on every service
response): this service is exposed *beside* a gateway on the
same node, never *through* one, and it imports no Hearth code.

**Execution scope is B-3's, unchanged.** A submitted task runs
exactly what ``si task`` runs: live execution is
miniature-scoped; demo bundles keep shadow behaviour (their
intents ESCALATE, the task halts ``escalated``, nothing
executes). Submission is **synchronous**: POST /tasks blocks
until the task stops (a §10.4 stop rule or proposer
exhaustion) and then returns — there is no job queue, no
async handle, no streaming in B-5. The NEDB journal stays the
source of truth; every response field is serialised from
journal rows or from the task runner's return, which itself
summarises journaled steps.

**SI-47 adds ``GET /events``** — the Gaia SSE event spine
(:mod:`si.gaia.events`): every journal row serialised as a
server-sent event whose id IS the journal seq, resumable via
``Last-Event-ID``, replaying then following live by
poll-the-journal (labelled polling — no push channel exists).
It rides this same server and the same honesty labels: no
authentication, localhost by default, and no gateway exposure
(H-2, unchanged). Reading the stream journals nothing.

**SI-48 adds filtered subscriptions on ``GET /events``** —
``?collection=``, ``?event=``, ``?kind=`` and ``?task=<seq>``
project the same stream server-side (a projection, never a
second store: ids remain journal seqs, gaps are the
filtered-out seqs, malformed filter values are refused with
400 like malformed resume points, and unfiltered requests are
byte-identical to SI-47). The reference consumer is
:mod:`si.gaia.events_client` (``si gaia-events``).

**SI-58 fixes the events handler's connection gate** — it no
longer re-runs ``load_bundle`` per connection: that check's
manifest-anchor == journal-tip demand cannot hold for a live
journal (the tip advances past the anchor between re-anchors),
and its unhandled failure dropped connections with no HTTP
response, wedging followers in a RemoteDisconnected retry loop
(the SI-49 filtered live-tail failure). The handler now relies
on the startup verification (ServiceState) plus a per-connection
journal hash-chain verification, failing closed with HTTP 500 —
see ``_handle_events``.

**S-2a adds the seam ingest (G-9 Flow 1)** — ``POST
/gaia/proposals`` (:func:`submit_proposal`, delegating to
:func:`si.gaia.seam.ingest_proposal`): fork watcher proposals
are gated and journaled under a per-model seam task and ACKed
only after journaling (§8.3); dedup by ``caused_by`` makes
fork retries free. An ADMIT here submits nothing at ingest —
S-3 work submission (SI-56, si.gaia.seam_submit) is a separate
explicit step on the pending self-edit, exposed here as
:func:`submit_work` for callers with a transport/URL.
S-4 leash crossing (SI-57, si.gaia.seam_leash) is likewise a
separate explicit step in its own module; a stop in force
also refuses :func:`submit_work` SI-side.
No authentication, localhost
only (G-9 §14); the registry gap label applies
(``REGISTRY_GAP_LABEL``, imported from :mod:`si.gaia.seam`).

**S-6 adds the SI journal-event forwarder (SI-60)** —
:func:`forward_events`, delegating to
:mod:`si.gaia.seam_events`: journal events are pushed in
ascending SI journal seq order to an operator-supplied fork
ingest URL, the caller-held cursor advancing only after each
HTTP 200 (the SI-49 discipline); the fork ingest half is not
built by that slice, and live interop is UNMEASURED.
"""
from __future__ import annotations

import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

from si.gaia.a2a_cancel import A2A_CANCEL_LABEL
from si.gaia.a2a_exec import A2A_EXEC_LABEL
from si.gaia.a2a_stream import A2A_STREAM_LABEL
from si.gaia.a2a_tasks import A2A_TASKS_LABEL
from si.gaia.events import (
    SSE_FILTER_LABEL,
    SSE_RESUME_LABEL,
    SSE_TAIL_LABEL,
    format_comment,
    parse_event_filter,
    parse_resume_seq,
    stream_events,
)
from si.gaia.queue import (
    DISPOSITIONS,
    disposition_outcome_unknown,
    fold_queue,
    queue_state_view,
)
from si.gaia.seam import (
    REGISTRY_GAP_LABEL,
    SEAM_INGEST_LABEL,
    ingest_proposal,
)
from si.gaia.seam_events import (
    EVENT_FORWARD_LABEL,
    forward_journal_events,
)
from si.gaia.seam_outcome import (
    OUTCOME_RETURN_LABEL,
    mark_seam_outcome_unknown,
    poll_seam_outcomes,
    reconcile_seam_outcomes,
)
from si.gaia.seam_reconcile import S5_RECONCILIATION_LABEL
from si.gaia.seam_spend import (
    SPEND_LABEL,
    poll_spent_outcome as _poll_spent_outcome,
    reconcile_spent_outcome as _reconcile_spent_outcome,
    spend_resolved_escalation,
)
from si.gaia.seam_submit import (
    WORK_SUBMISSION_LABEL,
    submit_pending_seam_work,
    submit_seam_edit,
)
from si.gaia.task import SUBMITTER_IDENTITY_LABEL, run_task
from si.gate import Intent

#: The SI-53/Q-3 queue-exposure label (SI-50 §15.4): the
#: adapter's queue vocabulary is SI-50 §5.2's state names,
#: read from the journal fold — no new status store, no new
#: endpoint family beyond the task's own queue view and the
#: operator disposition act.
QUEUE_EXPOSURE_LABEL = (
    "queue exposure (SI-53, SI-50 §15.4): a task's queue is "
    "reported in SI-50 §5.2's state names, folded from the "
    "journal (the source of truth) — GET /tasks/<seq>/queue "
    "and the 'queue' field of task responses; operator "
    "dispositions of outcome-unknown intents are POSTed to "
    "/tasks/<seq>/dispositions as explicit journaled acts "
    f"(one of {list(DISPOSITIONS)}; there is no mark-executed)")

#: The submitted-via value journaled on every B-5 task entry.
SUBMITTED_VIA = "gaia-service (SI-46/B-5)"

#: The H-2 honesty label: exposure through the Hearth gateway
#: is proposal H-2 (§12.6), Mark's — not built in B-5.
GATEWAY_EXPOSURE_LABEL = (
    "not built — exposure through the Hearth gateway is "
    "proposal H-2 (SI-41 §12.6), Mark's to build in the Hearth "
    "repo; this service is exposed beside a gateway on the "
    "same node, never through one (SI-41 §12.5(a))")

#: The no-auth honesty label, carried on the service surface.
NO_AUTH_LABEL = (
    "no authentication: submitter identity is asserted and "
    "journaled as provenance, never verified; localhost by "
    "default; no security claim — do not expose beyond "
    "localhost without your own controls in front of it")

#: POST body cap: a submission is an instruction plus a script
#: of intents, not a data channel. Labelled, enforced before
#: parsing, and a refusal journals nothing.
MAX_BODY_BYTES = 1_048_576


# -- submission validation ---------------------------------------------------

def validate_submission(payload) -> tuple[dict | None, list]:
    """Validate one task submission; fail closed.

    Returns ``(normalised, [])`` on success — ``normalised`` has
    ``submitter``, ``instruction``, ``script`` (the raw intent
    dicts), and the optional ``work_root`` / ``cycles`` — or
    ``(None, problems)`` with every problem itemised. The
    submitter identity is mandatory (§12.5(a)): missing, blank,
    or non-string is a refusal, and a refused submission is
    journaled nowhere and runs nothing (the caller enforces
    this by validating before any journal is opened).
    """
    if not isinstance(payload, dict):
        return None, ["submission body must be a JSON object"]
    problems: list = []

    submitter = payload.get("submitter")
    if not isinstance(submitter, str) or not submitter.strip():
        problems.append(
            "submitter is mandatory: a non-empty string naming "
            "the submitting party, journaled as a provenance "
            "field — no identity, no task (SI-41 §12.5(a))")
    instruction = payload.get("instruction")
    if not isinstance(instruction, str) or not instruction.strip():
        problems.append(
            "instruction is mandatory: a non-empty string — the "
            "task instruction journaled on the task entry "
            "(RFC §10.1)")
    script = payload.get("script")
    if not isinstance(script, list) or not script:
        problems.append(
            "script is mandatory: a non-empty JSON array of "
            "intent objects (the scripted proposer of RFC "
            "§14.1 — no trained mind proposes tool intents "
            "yet, and B-5 does not invent a default mind)")
    elif not all(
            isinstance(d, dict)
            or (isinstance(d, list)
                and all(isinstance(m, dict) for m in d))
            for d in script):
        problems.append(
            "script entries must all be JSON objects (a nested "
            "array of objects is one SI-51 batch)")
    else:
        flat = []
        for i, d in enumerate(script):
            if isinstance(d, list):
                flat.extend((f"{i}.{j}", m) for j, m in enumerate(d))
            else:
                flat.append((str(i), d))
        for i, d in flat:
            kind = d.get("kind", "tool")
            if kind not in ("tool", "memory"):
                problems.append(
                    f"script[{i}]: kind must be \"tool\" or "
                    f"\"memory\" (the B-3 task loop's proposer "
                    f"contract), got {kind!r}")
            elif kind == "tool" and not d.get("tool"):
                problems.append(
                    f"script[{i}]: a tool intent must name its "
                    "tool")

    work_root = payload.get("work_root")
    if work_root is not None and not isinstance(work_root, str):
        problems.append("work_root must be a string path when given")
    cycles = payload.get("cycles")
    if cycles is not None and (
            isinstance(cycles, bool)
            or not isinstance(cycles, int) or cycles < 1):
        problems.append("cycles must be a positive integer when given")

    if problems:
        return None, problems
    return {
        "submitter": submitter,
        "instruction": instruction,
        "script": script,
        "work_root": work_root,
        "cycles": cycles,
    }, []


def intents_from_script(script: list) -> list:
    """Convert validated script dicts to Intent objects.

    Mirrors ``si task``'s conversion in :func:`si.cli.cmd_task`
    exactly (kind defaults to ``"tool"``; tool intents carry
    tool/args, memory intents carry record; parents/source_seqs
    pass through and the task runner fills the chain for
    scripted intents that omit them, §10.2).
    """
    def _intent_from(d):
        kind = d.get("kind", "tool")
        return Intent(
            kind=kind,
            reason=d.get("reason", ""),
            parents=list(d.get("parents") or []),
            source_seqs=list(d.get("source_seqs") or []),
            tool=d.get("tool", "") if kind == "tool" else "",
            args=dict(d.get("args") or {}) if kind == "tool" else {},
            record=dict(d.get("record") or {}) if kind == "memory"
            else {},
            ordering_key=d.get("ordering_key")
            if kind == "tool" else None,
            depends_on=list(d.get("depends_on") or [])
            if kind == "tool" else [],
            barrier=bool(d.get("barrier") or False)
            if kind == "tool" else False)

    intents = []
    for d in script:
        # SI-51 (SI-50 §6): a nested array is one batch proposal.
        if isinstance(d, list):
            intents.append([_intent_from(m) for m in d])
        else:
            intents.append(_intent_from(d))
    return intents


# -- the provenance trail ------------------------------------------------------

def _jsonable_row(row: dict) -> dict:
    """A journal row as plain JSON data (rows already are, via
    the journal's _jsonable append path; this copies defensively
    so a trail never aliases live journal state)."""
    return json.loads(json.dumps(row, default=str))


def build_provenance_trail(journal, task_seq: int) -> dict:
    """Serialise one task's provenance trail from the journal.

    The trail is the §12.5(a) deliverable: the task entry (with
    its submitter identity), every chained step's self-edit —
    the intent **and** its full gate report (verdict + itemised
    checks) — the provenance edges those edits carry, every
    execution outcome recorded for them, and the task_stop,
    ordered by journal seq, walkable end to end. Steps are found
    by the §10.2 chain itself: a self-edit belongs to the task
    when its intent cites the task seq, or cites the outcome
    seq of a step already in the trail (the runner's chaining
    fills exactly those citations), transitively. Rows are read
    from the existing collections only — no new collection, no
    NEDB schema change (§4.6) — and ``journal_chain_verified``
    is the journal's own hash-chain verdict over the whole
    journal at read time.

    Raises KeyError when no task entry exists at ``task_seq`` —
    an unknown task is reported as unknown, never fabricated.
    """
    task_rows = journal.backend.find(
        "experiences", filter={"kind": "task", "seq": task_seq},
        limit=1)
    if not task_rows:
        raise KeyError(f"no task entry journaled at seq {task_seq}")
    task_row = task_rows[0]
    task_record = task_row.get("record") or {}
    task_ref = f"task@{task_seq}"

    stops = [r for r in journal.backend.find(
        "experiences", filter={"kind": "task_stop"})
        if (r.get("record") or {}).get("task_seq") == task_seq]
    stop_row = stops[0] if stops else None

    edits = journal.backend.find("self_edits")
    edits.sort(key=lambda r: r.get("seq") or 0)
    outcomes = journal.backend.find("experiences")
    outcome_seq_by_edit: dict = {}
    for row in outcomes:
        edit_id = row.get("self_edit_id")
        if edit_id:
            outcome_seq_by_edit.setdefault(edit_id, []).append(
                row.get("seq"))

    # The §10.2 chain, followed transitively from the task seq.
    known_seqs = {task_seq}
    chained: list = []
    chained_seqs: set = set()
    changed = True
    while changed:
        changed = False
        for row in edits:
            if row.get("seq") in chained_seqs:
                continue
            intent = row.get("intent") or {}
            cited = set(intent.get("source_seqs") or [])
            parents = set(intent.get("parents") or [])
            if cited & known_seqs or task_ref in parents:
                chained.append(row)
                chained_seqs.add(row.get("seq"))
                known_seqs.add(row.get("seq"))
                for s in outcome_seq_by_edit.get(
                        row.get("edit_id"), []):
                    known_seqs.add(s)
                changed = True

    # SI-51 (SI-50 §5): the task's queue entries — batch entries,
    # claims, recovery re-claims, claim refusals, skips, operator
    # stops and resumes — are part of the task's provenance: they
    # are how its intents were claimed before they ran (or, for
    # skips, why they never ran). Collected by
    # the record's own task_seq, in journal order (the same rule
    # the SSE spine's task filter uses, si.gaia.events).
    queue_kinds = ("queue_batch", "queue_claim",
                   "queue_recovery_reclaim", "queue_refusal",
                   "queue_skip", "queue_cancel",
                   "queue_stop", "queue_resume",
                   "queue_outcome_unknown",
                   "queue_recovery_observation",
                   "queue_disposition")
    queue_rows = [r for r in outcomes
                  if r.get("kind") in queue_kinds
                  and (r.get("record") or {}).get("task_seq")
                  == task_seq]
    queue_rows.sort(key=lambda r: r.get("seq") or 0)

    steps = []
    for row in chained:
        edit_id = row.get("edit_id")
        edges = journal.backend.find(
            "provenance", filter={"child": edit_id})
        edges.sort(key=lambda r: r.get("seq") or 0)
        step_outcomes = [r for r in outcomes
                         if r.get("self_edit_id") == edit_id]
        step_outcomes.sort(key=lambda r: r.get("seq") or 0)
        steps.append({
            "seq": row.get("seq"),
            "edit_id": edit_id,
            "kind": row.get("kind"),
            "intent": row.get("intent"),
            "reason": row.get("reason"),
            "gate_verdict": row.get("gate_verdict"),
            "gate_report": row.get("gate_report"),
            "result": row.get("result"),
            "provenance": [_jsonable_row(e) for e in edges],
            "outcomes": [_jsonable_row(o) for o in step_outcomes],
        })

    return {
        "task_seq": task_seq,
        "task_ref": task_ref,
        "submitter": task_record.get("submitter"),
        "submitted_via": task_record.get("submitted_via"),
        "submitter_identity_label": SUBMITTER_IDENTITY_LABEL,
        "task_entry": _jsonable_row(task_row),
        "steps": steps,
        "queue": [_jsonable_row(r) for r in queue_rows],
        "task_stop": _jsonable_row(stop_row) if stop_row else None,
        "journal_chain_verified": journal.verify_chain(),
        "trail_label": (
            "serialised from the bundle's NEDB journal, the "
            "source of truth — the task entry, every chained "
            "intent with its gate report, its provenance edges "
            "and execution outcomes, and the stop, in journal "
            "seq order (SI-41 §12.5(a))"),
    }


def provenance_trail_for_bundle(bundle_dir: str, task_seq: int) -> dict:
    """Open a bundle read-only-ish and build one task's trail.

    (The journal open is the runtime's existing path; building a
    trail writes nothing.) Raises KeyError for an unknown task.
    """
    from si.bundle import load_bundle
    from si.journal import open_journal
    bundle_dir = os.path.abspath(bundle_dir)
    manifest = load_bundle(bundle_dir)
    journal = open_journal(bundle_dir, manifest)
    try:
        return build_provenance_trail(journal, task_seq)
    finally:
        journal.close()


# -- the queue view + operator dispositions (SI-53, §15.4/§13.4) ---------------

def build_queue_view(journal, task_seq: int) -> dict:
    """One task's queue in §5.2's vocabulary (§15.4): the fold,
    serialised. Raises KeyError when no task entry exists at
    ``task_seq`` — an unknown task is reported as unknown,
    never fabricated (the trail's discipline)."""
    task_rows = journal.backend.find(
        "experiences", filter={"kind": "task", "seq": task_seq},
        limit=1)
    if not task_rows:
        raise KeyError(f"no task entry journaled at seq {task_seq}")
    return queue_state_view(fold_queue(journal, task_seq=task_seq),
                            task_seq)


def queue_view_for_bundle(bundle_dir: str, task_seq: int) -> dict:
    """Open a bundle and build one task's queue view (writes
    nothing). Raises KeyError for an unknown task."""
    from si.bundle import load_bundle
    from si.journal import open_journal
    bundle_dir = os.path.abspath(bundle_dir)
    manifest = load_bundle(bundle_dir)
    journal = open_journal(bundle_dir, manifest)
    try:
        return build_queue_view(journal, task_seq)
    finally:
        journal.close()


def submit_disposition(bundle_dir: str, task_seq: int, payload) -> dict:
    """The operator disposition act over the service (§13.4):
    validate the body, then disposition one outcome-unknown
    intent of the task through
    :func:`si.gaia.queue.disposition_outcome_unknown` — an
    explicit journaled operator act, never a blind replay.

    Returns {"status": "dispositioned", "disposition": <the
    journaled entry>, "queue": <the task's queue view after the
    disposition>}. Raises ValueError for a malformed body, an
    invalid disposition, or an intent that does not fold to
    outcome-unknown on THIS task — in every such case nothing
    is journaled (the queue module's fail-closed rule)."""
    if not isinstance(payload, dict):
        raise ValueError("disposition body must be a JSON object")
    intent_seq = payload.get("intent_seq")
    if isinstance(intent_seq, bool) or not isinstance(intent_seq, int):
        raise ValueError(
            "intent_seq is mandatory: the integer journal seq "
            "of the outcome-unknown intent being dispositioned")
    disposition = payload.get("disposition")
    if not isinstance(disposition, str) or not disposition:
        raise ValueError(
            f"disposition is mandatory: one of "
            f"{list(DISPOSITIONS)} (SI-50 §13.4)")
    detail = payload.get("detail") or ""
    operator = payload.get("operator") or "operator"
    if not isinstance(detail, str) or not isinstance(operator, str):
        raise ValueError("detail and operator must be strings "
                         "when given")
    from si.bundle import (
        _anchor_checkpoint,
        _write_manifest,
        load_bundle,
    )
    from si.journal import open_journal
    bundle_dir = os.path.abspath(bundle_dir)
    manifest = load_bundle(bundle_dir)
    journal = open_journal(bundle_dir, manifest)
    try:
        entry = disposition_outcome_unknown(
            journal, intent_seq, disposition, detail=detail,
            operator=operator, task_seq=task_seq)
        view = build_queue_view(journal, task_seq)
        # Re-anchor the manifest to the new tip, as the task
        # machinery does after journaling — a disposition moves
        # the journal, and the bundle must load cleanly after it.
        updated = _anchor_checkpoint(
            journal, manifest, manifest["head"],
            note=f"gaia disposition {disposition} for intent "
                 f"seq {intent_seq} (SI-53)")
        _write_manifest(bundle_dir, updated)
    finally:
        journal.close()
    return {"status": "dispositioned", "disposition": entry,
            "queue": view}


# -- submission -----------------------------------------------------------------

def submit_task(bundle_dir: str, payload,
                policy: dict | None = None) -> dict:
    """Validate and run one submitted task; return result + trail.

    A refused submission returns ``{"status": "refused",
    "problems": [...]}`` and — the §12.5(a) discipline — nothing
    is journaled and nothing runs: validation completes before
    the bundle is even loaded. An accepted submission runs
    through B-3's :func:`run_task` with the submitter journaled
    on the task entry, and returns the runner's summary plus
    the provenance trail serialised from the journal after the
    task stops.
    """
    normalised, problems = validate_submission(payload)
    if normalised is None:
        return {
            "status": "refused",
            "problems": problems,
            "journaled": False,
            "label": (
                "a refused submission journals nothing and runs "
                "nothing — validation precedes any journal write "
                "(SI-41 §12.5(a): no identity, no task)"),
        }
    bundle_dir = os.path.abspath(bundle_dir)
    result = run_task(
        bundle_dir, intents_from_script(normalised["script"]),
        normalised["instruction"],
        work_root=normalised["work_root"],
        cycles=normalised["cycles"],
        submitter=normalised["submitter"],
        submitted_via=SUBMITTED_VIA,
        policy=policy)
    trail = provenance_trail_for_bundle(bundle_dir, result["task_seq"])
    return {
        "status": "task-returned",
        "submitter": normalised["submitter"],
        "submitted_via": SUBMITTED_VIA,
        "submitter_identity_label": SUBMITTER_IDENTITY_LABEL,
        "gateway_exposure": GATEWAY_EXPOSURE_LABEL,
        "result": result,
        "queue": queue_view_for_bundle(bundle_dir, result["task_seq"]),
        "provenance_trail": trail,
    }


def submit_proposal(bundle_dir: str, payload,
                    policy: dict | None = None) -> dict:
    """Ingest one fork watcher proposal via the seam (G-9 §8).

    A thin wrapper returning
    :func:`si.gaia.seam.ingest_proposal`'s result unchanged.
    The §8.3 discipline: a ``refused`` result is 400-class —
    nothing was journaled, because validation inside the seam
    precedes any journal write; an ``acked`` result means the
    gate verdict was journaled before the ACK exists.
    """
    return ingest_proposal(bundle_dir, payload, policy=policy)


def submit_work(bundle_dir: str, edit_id: str | None = None,
                **kwargs) -> dict:
    """S-3 (SI-56): submit pending ADMITted seam work.

    A thin wrapper over :mod:`si.gaia.seam_submit`: with
    ``edit_id``, submits that one edit; without, submits every
    spendable pending seam ADMIT. Keyword args are the seam
    module's (``submission_url`` / ``transport`` /
    ``timeout_s``). No new HTTP route is added in this slice —
    submission is an outbound, operator-invoked act, and its
    results carry WORK_SUBMISSION_LABEL's honesty labels
    (state submitted/awaiting outcome at submit time; S-5
    outcome return is the separate explicit step below; live
    interop UNMEASURED).
    """
    if edit_id is not None:
        return submit_seam_edit(bundle_dir, edit_id, **kwargs)
    return submit_pending_seam_work(bundle_dir, **kwargs)


def poll_outcomes(bundle_dir: str, **kwargs) -> dict:
    """S-5 (SI-59): poll open seam submissions for outcomes.

    A thin wrapper over :mod:`si.gaia.seam_outcome`'s poller
    (G-9 §11.2): terminal fork statuses are journaled as
    ``tool_result`` seam outcomes, once per work_id. Keyword
    args are the seam module's (``work_url`` / ``transport`` /
    ``timeout_s``). No new HTTP route is added in this slice —
    outcome return is an outbound, operator-invoked act, and
    its results carry OUTCOME_RETURN_LABEL's honesty labels
    (live interop UNMEASURED).
    """
    return poll_seam_outcomes(bundle_dir, **kwargs)


def reconcile_outcomes(bundle_dir: str, outcomes_path: str,
                       **kwargs) -> dict:
    """S-5 (SI-59): reconcile against the fork outcomes file.

    A thin wrapper over :mod:`si.gaia.seam_outcome`'s
    read-only ``outcomes.jsonl`` reconciler (G-9 §11.3);
    ``cursor`` is the caller's persisted byte offset.
    """
    return reconcile_seam_outcomes(bundle_dir, outcomes_path,
                                   **kwargs)


def submit_resolved_work(bundle_dir: str, intent_seq: int,
                         **kwargs) -> dict:
    """SI-116 (P-1): spend one admit-after-review resolution.

    A thin wrapper over
    :func:`si.gaia.seam_spend.spend_resolved_escalation`:
    the explicit operator spend act (D-115-1) that submits a
    folded ``queued`` intent — standing queued by an
    admit-after-review resolution — to the fork's
    ``/gaia/v1/work`` in ``parse_intent``'s as-built shape
    and journals the ``gaia_work`` record tying intent seq +
    resolution seq + fork work id. Keyword args are the seam
    module's (``operator`` / ``basis`` / ``work_url`` /
    ``transport`` / ``timeout_s``). No new HTTP route is
    added — the spend is an outbound, operator-invoked act,
    and its results carry SPEND_LABEL's honesty labels (a
    spend ACK is not an execution outcome; live interop
    UNMEASURED).
    """
    return spend_resolved_escalation(bundle_dir, intent_seq,
                                     **kwargs)


def poll_spent_outcome(bundle_dir: str, intent_seq: int,
                       **kwargs) -> dict:
    """SI-116 (P-1): poll one spent intent's outcome (S-5
    §11.2, intent-scoped). A thin wrapper over
    :mod:`si.gaia.seam_spend`'s poll helper, which journals
    a terminal fork status through S-5's own outcome writer,
    once per work id."""
    return _poll_spent_outcome(bundle_dir, intent_seq,
                               **kwargs)


def reconcile_spent_outcome(bundle_dir: str, intent_seq: int,
                            outcomes_path: str, **kwargs) -> dict:
    """SI-116 (P-1): reconcile one spent intent against the
    fork outcomes file (S-5 §11.3, intent-scoped). A thin
    wrapper over :mod:`si.gaia.seam_spend`'s reconcile
    helper; the shared cursor is the caller's to persist.
    """
    return _reconcile_spent_outcome(bundle_dir, intent_seq,
                                    outcomes_path, **kwargs)


def forward_events(bundle_dir: str, **kwargs) -> dict:
    """S-6 (SI-60): forward SI journal events to the fork.

    A thin wrapper over :mod:`si.gaia.seam_events`'
    :func:`forward_journal_events` (G-9 §4.5/§15 S-6):
    journal events after the caller-held ``cursor`` are
    pushed one per POST, in ascending SI journal seq order,
    to the operator-supplied ``ingest_url``; the returned
    cursor advances only after each HTTP 200, and a 409
    duplicate/refusal raises SeamProtocolError (a protocol
    failure, not a retry). Keyword args are the seam
    module's (``ingest_url`` / ``transport`` / ``cursor`` /
    ``limit`` / ``timeout_s``). No new HTTP route is added
    in this slice — forwarding is an outbound,
    operator-invoked act, the forwarder journals nothing,
    and its results carry EVENT_FORWARD_LABEL's honesty
    labels (fork ingest half not built by this slice; live
    interop UNMEASURED).
    """
    return forward_journal_events(bundle_dir, **kwargs)


def mark_outcome_unknown(bundle_dir: str, work_id: str,
                         **kwargs) -> dict:
    """S-5 (SI-59): journal one seam intent outcome-unknown.

    A thin wrapper over :func:`si.gaia.seam_outcome.
    mark_seam_outcome_unknown` (G-9 §11.4): an explicit
    operator act; dispositions remain the existing SI-50
    §13.4 acts, exposed above as task dispositions.
    """
    return mark_seam_outcome_unknown(bundle_dir, work_id,
                                     **kwargs)



# -- the HTTP service -------------------------------------------------------------

class ServiceState:
    """The served bundle, snapshotted at startup like si serve's.

    The bundle is loaded and verified once (``load_bundle``
    fails closed on a tampered bundle — a tampered bundle is
    never served). Unlike ``si serve`` this service is NOT
    read-only: accepting a task runs the B-3 machinery, which
    journals the task and re-anchors the manifest — that is
    the service's purpose. The snapshot therefore carries
    identity and the startup head only; each trail is read
    fresh from the journal, the source of truth.
    """

    def __init__(self, bundle_dir: str, policy: dict | None = None):
        from si.bundle import load_bundle, manifest_id
        self.bundle_dir = os.path.abspath(bundle_dir)
        self.manifest = load_bundle(self.bundle_dir)
        self.bundle_id = manifest_id(self.manifest)
        self.startup_head = self.manifest["head"]
        self.policy = policy

    def health(self) -> dict:
        from si.bundle import load_bundle
        head = load_bundle(self.bundle_dir)["head"]
        return {
            "status": "ok",
            "service": "gaia-service (SI-46/B-5)",
            "bundle_id": self.bundle_id,
            "bundle_name": self.manifest.get("name"),
            "head": head,
            "startup_head": self.startup_head,
            "submitter_identity": SUBMITTER_IDENTITY_LABEL,
            "auth": NO_AUTH_LABEL,
            "gateway_exposure": GATEWAY_EXPOSURE_LABEL,
            "queue_exposure": QUEUE_EXPOSURE_LABEL,
            "events_tail": SSE_TAIL_LABEL,
            "events_resume": SSE_RESUME_LABEL,
            "events_filter": SSE_FILTER_LABEL,
        }

    def description(self) -> dict:
        return {
            "service": "gaia-service (SI-46/B-5)",
            "bundle_id": self.bundle_id,
            "head": self.startup_head,
            "endpoints": {
                "GET /health": "bundle id, current head, labels",
                "GET /.well-known/agent-card.json": (
                    "the A2A Agent Card (SI-129; task surface "
                    "SI-135): skills derived 1:1 from the live "
                    "tool registry; the card advertises exactly "
                    "the SI-135 task endpoints below — no A2A "
                    "JSON-RPC methods exist, and no spec "
                    "compliance is claimed"),
                "POST /a2a/tasks": (
                    'submit one tool intent as an A2A-style '
                    'task (SI-135): {"tool": ..., "args": {...}, '
                    '"reason": ..., "submitter": ...} -> the '
                    "task handle (journal task seq), the gate "
                    "verdict, and the folded state; validated "
                    "before journaling (a refused submission, "
                    "400, journals nothing); a gate REJECT is "
                    "422 with the verdict visible and the "
                    "rejection journaled; submission itself "
                    "executes nothing — an ADMIT rests queued "
                    "for the existing queue/drain machinery or "
                    "the explicit execute act below"),
                "POST /a2a/tasks/<seq>/execute": (
                    "the explicit execute act (SI-143): drain "
                    "that one task through the existing Q-1 "
                    "Drainer — the executor runs exactly the "
                    "intent the gate journaled at submission "
                    "(any request body is ignored); only "
                    "ADMIT-verdict intents execute, an ESCALATE "
                    "rests for operator resolution and a REJECT "
                    "never executes (409, nothing journaled); "
                    "a repeat act on an executed task reports "
                    "the journaled outcome and journals "
                    "nothing (exactly-once is a fold fact); "
                    "404 when no task entry exists at <seq>"),
                "POST /a2a/tasks/<seq>/cancel": (
                    "the explicit cancel act (SI-158): journal "
                    "one queue_cancel entry for that one task "
                    "whose intent still rests queued — the "
                    "shared fold concludes it cancelled and it "
                    "never executes (any request body is "
                    "ignored); an executed, escalated, "
                    "rejected or claimed task is not-"
                    "cancellable (409, nothing journaled); a "
                    "repeat act on a cancelled task reports "
                    "the resting state and journals nothing; "
                    "404 when no task entry exists at <seq>"),
                "GET /a2a/tasks/<seq>": (
                    "one A2A task's current folded state "
                    "(SI-135): the borrowed-vocabulary state, "
                    "verdicts, and the task's queue view, folded "
                    "fresh from the journal (404 when no task "
                    "entry exists at <seq>)"),
                "GET /a2a/tasks": (
                    "every journaled task's folded A2A state "
                    "(SI-135), in task-seq order"),
                "GET /a2a/tasks/<seq>/stream": (
                    "one A2A task's state transitions as "
                    "server-sent events (SI-139): derived from "
                    "the journal over the SI-47 spine, id == "
                    "journal seq of the causing row; "
                    "Last-Event-ID (or ?after=<seq>) resumes; "
                    "then follows live by poll-the-journal "
                    "(?follow=0 for replay only); 404 when no "
                    "task entry exists at <seq>; Gaia-native "
                    "streaming — NOT the A2A spec's "
                    "tasks/sendSubscribe, no spec compliance "
                    "claimed"),
                "POST /tasks": (
                    'submit one task: {"submitter": ..., '
                    '"instruction": ..., "script": [<intent '
                    'dict>, ...]} -> {"result": ..., '
                    '"provenance_trail": ...}; a submission '
                    "without a submitter identity is refused "
                    "(400) and journals nothing"),
                "POST /gaia/proposals": (
                    "ingest one fork watcher proposal via the "
                    "seam (G-9 Flow 1): the proposal is gated "
                    "and journaled under a per-model seam task, "
                    "then ACKed with {task_seq, journal_seq, "
                    "verdict} after journaling (§8.3/§12.1); "
                    "dedup by caused_by makes retries free; a "
                    "refused proposal (400) journals nothing"),
                "GET /tasks/<seq>": (
                    "the provenance trail for the task journaled "
                    "at <seq>, rebuilt from the journal"),
                "GET /tasks/<seq>/queue": (
                    "the task's queue in SI-50 §5.2's state "
                    "names (SI-53, §15.4): summary counts/depth, "
                    "held and outcome-unknown intents named, "
                    "dispositions recorded — folded from the "
                    "journal, no new store"),
                "POST /tasks/<seq>/dispositions": (
                    'the operator disposition act (SI-53, '
                    '§13.4): {"intent_seq": ..., "disposition": '
                    '"accept-unknown"|"compensate"|"re-propose", '
                    '"detail": ..., "operator": ...} -> the '
                    "journaled disposition + the task's queue "
                    "view; an intent that does not fold to "
                    "outcome-unknown is refused (400) and "
                    "nothing is journaled; there is no "
                    "mark-executed disposition"),
                "GET /events": (
                    "the SSE event spine (SI-47): every journal "
                    "row as a server-sent event, id == journal "
                    "seq; Last-Event-ID (or ?after=<seq>) resumes "
                    "the replay; then follows live by "
                    "poll-the-journal (?follow=0 for replay only); "
                    "SI-48 filters project the same stream: "
                    "?collection=<coll>[,<coll>...], "
                    "?event=<name>, ?kind=<kind>, ?task=<seq> "
                    "(repeatable; malformed values are 400; ids "
                    "stay journal seqs — gaps are filtered-out "
                    "seqs)"),
            },
            "events_tail": SSE_TAIL_LABEL,
            "events_resume": SSE_RESUME_LABEL,
            "events_filter": SSE_FILTER_LABEL,
            "seam_ingest": SEAM_INGEST_LABEL,
            "seam_work_submission": WORK_SUBMISSION_LABEL,
            "seam_outcome_return": OUTCOME_RETURN_LABEL,
            "seam_event_forward": EVENT_FORWARD_LABEL,
            "seam_registry_gap": REGISTRY_GAP_LABEL,
            "seam_label_reconciliation": S5_RECONCILIATION_LABEL,
            "queue_exposure": QUEUE_EXPOSURE_LABEL,
            "a2a_tasks": A2A_TASKS_LABEL,
            "a2a_exec": A2A_EXEC_LABEL,
            "a2a_cancel": A2A_CANCEL_LABEL,
            "a2a_stream": A2A_STREAM_LABEL,
            "submitter_identity": SUBMITTER_IDENTITY_LABEL,
            "auth": NO_AUTH_LABEL,
            "gateway_exposure": GATEWAY_EXPOSURE_LABEL,
            "execution_scope": (
                "B-3's scope, unchanged: live execution is "
                "miniature-scoped; demo bundles stay shadow "
                "(intents ESCALATE, nothing executes)"),
        }


def make_service_server(bundle_dir: str, host: str = "127.0.0.1",
                        port: int = 8000,
                        policy: dict | None = None):
    """Build (but do not start) the B-5 service HTTP server.

    In ``si serve``'s pattern: stdlib ``ThreadingHTTPServer``,
    ``port=0`` picks an ephemeral port (used by tests). The
    returned server carries its :class:`ServiceState` as
    ``server.state``. ``policy`` is the operator's bundle-policy
    override handed to the task runner (tests use it to install
    the corpus policy; production passes None and the bundle's
    own policy governs — fail-closed by default, §6.2).
    """
    state = ServiceState(bundle_dir, policy=policy)

    class Handler(BaseHTTPRequestHandler):
        server_version = "gaia-service/0.1"

        def log_message(self, fmt, *args):  # noqa: A003 - stdlib name
            pass

        def _send_json(self, code: int, payload: dict) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _handle_events(self) -> None:
            """GET /events — the SI-47 SSE spine over real HTTP.

            Opens its own journal handle (the B-5 trail's
            per-request pattern — a following stream polls for
            as long as the client stays connected, so it never
            shares the request path's handles), streams the
            replay from the resume seq, then follows live by
            poll-the-journal until the client disconnects. A
            failed write IS the disconnect signal: the stream
            stops, the journal closes, and the handler thread —
            a daemon thread, see make_service_server — ends.
            Nothing is journaled by reading the stream.

            SI-58: this handler deliberately does NOT call
            ``load_bundle``. That verification demands the
            manifest's journal anchor equal the journal tip, but
            a live journal's tip legitimately advances past the
            anchor between re-anchors — writers journal first
            and re-anchor at task boundaries (the executor's
            mid-cycle rule states the same principle). Demanding
            anchor equality here made every (re)connection
            attempted after such a write — or in the window
            between a task's journal appends and its re-anchor —
            die on an unhandled TamperError: the socket closed
            with no HTTP response at all, so a following client
            saw RemoteDisconnected and retried a permanent
            condition until its bounds expired (the SI-49
            filtered live-tail failure). The bundle was already
            loaded and fully verified once at startup
            (ServiceState — a tampered bundle is never served);
            this read-only stream instead opens the journal
            directly (``open_journal`` reads only the backend
            name from manifest.json) and fails closed, with a
            real HTTP 500, when the journal hash chain does not
            verify at connection time. An established stream is
            unaffected either way: it polls the backend per poll,
            exactly as SI-47 designed.
            """
            from si.journal import open_journal
            query = parse_qs(urlparse(self.path).query,
                             keep_blank_values=True)
            after_q = (query.get("after", [None])[0]
                       or query.get("last_event_id", [None])[0])
            try:
                after = parse_resume_seq(
                    self.headers.get("Last-Event-ID"), after_q)
                event_filter = parse_event_filter(query)
            except ValueError as e:
                self._send_json(400, {"error": str(e)})
                return
            follow = query.get("follow", ["1"])[0] \
                not in ("0", "false", "no")
            try:
                journal = open_journal(state.bundle_dir)
                chain_ok = journal.verify_chain()
            except Exception as e:
                self._send_json(500, {
                    "error": f"events stream unavailable: the "
                             f"journal could not be opened or "
                             f"verified ({e}) — fail closed"})
                return
            if not chain_ok:
                journal.close()
                self._send_json(500, {
                    "error": "journal hash chain is broken — "
                             "refusing to stream an unverified "
                             "journal (fail closed)"})
                return
            try:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                # A following stream is keep-alive by nature; a
                # replay-only stream must CLOSE at its end — with
                # no Content-Length, the close is how the client
                # learns the replay is complete.
                self.send_header("Connection", "keep-alive" if follow
                                 else "close")
                self.send_header("X-Accel-Buffering", "no")
                self.end_headers()
                if event_filter.is_empty():
                    banner_text = (
                        f"gaia-events (SI-47): replaying journal "
                        f"rows after seq {after}; {SSE_TAIL_LABEL}; "
                        f"{SSE_RESUME_LABEL}; "
                        f"auth: {NO_AUTH_LABEL}")
                else:
                    banner_text = (
                        f"gaia-events (SI-48): replaying journal "
                        f"rows after seq {after}; "
                        f"{event_filter.describe()}; "
                        f"{SSE_FILTER_LABEL}; {SSE_TAIL_LABEL}; "
                        f"{SSE_RESUME_LABEL}; "
                        f"auth: {NO_AUTH_LABEL}")
                banner = format_comment(banner_text)
                self.wfile.write(banner.encode("utf-8"))
                self.wfile.flush()
                for block in stream_events(
                        journal, after_seq=after, follow=follow,
                        event_filter=event_filter):
                    try:
                        self.wfile.write(block.encode("utf-8"))
                        self.wfile.flush()
                    except (BrokenPipeError, ConnectionResetError,
                            OSError):
                        break
            except (BrokenPipeError, ConnectionResetError, OSError):
                pass
            finally:
                if not follow:
                    self.close_connection = True
                journal.close()

        def _handle_a2a_task_stream(self, task_seq: int) -> None:
            """GET /a2a/tasks/<seq>/stream — SI-139 A2A task
            state transitions over the SI-47 SSE spine.

            Same discipline as _handle_events (SI-58): opens
            its own journal handle, does NOT demand manifest
            anchor equality, fails closed with a real HTTP 500
            when the journal chain does not verify, and 404s
            BEFORE any streaming header when no task entry
            exists at <seq> (an unknown task is never given a
            stream). Nothing is journaled by reading.
            """
            from si.gaia.a2a_stream import stream_a2a_task_events
            from si.journal import open_journal
            query = parse_qs(urlparse(self.path).query,
                             keep_blank_values=True)
            after_q = (query.get("after", [None])[0]
                       or query.get("last_event_id", [None])[0])
            try:
                after = parse_resume_seq(
                    self.headers.get("Last-Event-ID"), after_q)
            except ValueError as e:
                self._send_json(400, {"error": str(e)})
                return
            follow = query.get("follow", ["1"])[0] \
                not in ("0", "false", "no")
            try:
                journal = open_journal(state.bundle_dir)
                chain_ok = journal.verify_chain()
            except Exception as e:
                self._send_json(500, {
                    "error": f"a2a task stream unavailable: the "
                             f"journal could not be opened or "
                             f"verified ({e}) — fail closed"})
                return
            if not chain_ok:
                journal.close()
                self._send_json(500, {
                    "error": "journal hash chain is broken — "
                             "refusing to stream an unverified "
                             "journal (fail closed)"})
                return
            # Existence check before streaming headers: derive
            # the replay once here only to learn the task
            # exists; the stream below re-derives per poll.
            from si.gaia.a2a_stream import a2a_task_transitions
            try:
                a2a_task_transitions(journal, task_seq, after_seq=0)
            except KeyError as e:
                journal.close()
                self._send_json(404, {"error": str(e)})
                return
            try:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "keep-alive" if follow
                                 else "close")
                self.send_header("X-Accel-Buffering", "no")
                self.end_headers()
                banner = format_comment(
                    f"gaia-a2a-stream (SI-139): task {task_seq} "
                    f"state transitions after journal seq {after}; "
                    f"{A2A_STREAM_LABEL}; auth: {NO_AUTH_LABEL}")
                self.wfile.write(banner.encode("utf-8"))
                self.wfile.flush()
                for block in stream_a2a_task_events(
                        journal, task_seq, after_seq=after,
                        follow=follow):
                    try:
                        self.wfile.write(block.encode("utf-8"))
                        self.wfile.flush()
                    except (BrokenPipeError, ConnectionResetError,
                            OSError):
                        break
            except (BrokenPipeError, ConnectionResetError, OSError):
                pass
            finally:
                if not follow:
                    self.close_connection = True
                journal.close()

        def do_GET(self) -> None:  # noqa: N802 - stdlib name
            path = urlparse(self.path).path
            if path == "/.well-known/agent-card.json":
                # SI-129: the A2A Agent Card, built per request
                # from the live registry so it can never go stale
                # against the code serving it. The advertised
                # url is this request's own Host. Since SI-135
                # the card advertises the /a2a/tasks surface
                # served below — exactly that, nothing more.
                from si.gaia.agent_card import build_agent_card
                host = self.headers.get("Host") or "127.0.0.1:8000"
                self._send_json(
                    200, build_agent_card(base_url=f"http://{host}/"))
            elif path in ("/health", "/health/"):
                self._send_json(200, state.health())
            elif path == "/":
                self._send_json(200, state.description())
            elif path in ("/events", "/events/"):
                self._handle_events()
            elif path in ("/a2a/tasks", "/a2a/tasks/"):
                # SI-135: every journaled task's folded A2A
                # state, folded fresh; a broken chain fails
                # closed with 500 (the get handler's discipline).
                from si.gaia.a2a_tasks import list_a2a_tasks
                try:
                    out = list_a2a_tasks(state.bundle_dir)
                except ValueError as e:
                    self._send_json(500, {"error": str(e)})
                    return
                self._send_json(200, out)
            elif path.startswith("/a2a/tasks/") \
                    and path.rstrip("/").endswith("/stream"):
                # SI-139: one task's A2A state transitions as
                # SSE over the SI-47 spine. Checked before the
                # plain /a2a/tasks/<seq> branch below.
                raw_seq = path[len("/a2a/tasks/"):] \
                    .strip("/").removesuffix("stream").strip("/")
                try:
                    task_seq = int(raw_seq)
                except ValueError:
                    self._send_json(400, {
                        "error": f"task seq must be an integer, "
                                 f"got {path!r}"})
                    return
                self._handle_a2a_task_stream(task_seq)
            elif path.startswith("/a2a/tasks/"):
                # SI-135: one task's current folded A2A state.
                from si.gaia.a2a_tasks import get_a2a_task
                raw_seq = path[len("/a2a/tasks/"):].strip("/")
                try:
                    task_seq = int(raw_seq)
                except ValueError:
                    self._send_json(400, {
                        "error": f"task seq must be an integer, "
                                 f"got {path!r}"})
                    return
                try:
                    out = get_a2a_task(state.bundle_dir, task_seq)
                except KeyError as e:
                    self._send_json(404, {"error": str(e)})
                    return
                except ValueError as e:
                    self._send_json(500, {"error": str(e)})
                    return
                self._send_json(200, out)
            elif path.startswith("/tasks/"):
                parts = [p for p in
                         path[len("/tasks/"):].split("/") if p]
                try:
                    task_seq = int(parts[0])
                except (ValueError, IndexError):
                    self._send_json(400, {
                        "error": f"task seq must be an integer, "
                                 f"got {path!r}"})
                    return
                if len(parts) == 2 and parts[1] == "queue":
                    try:
                        view = queue_view_for_bundle(
                            state.bundle_dir, task_seq)
                    except KeyError as e:
                        self._send_json(404, {"error": str(e)})
                        return
                    self._send_json(200, {
                        "queue": view,
                        "queue_exposure": QUEUE_EXPOSURE_LABEL,
                        "gateway_exposure": GATEWAY_EXPOSURE_LABEL})
                    return
                if len(parts) != 1:
                    self._send_json(404, {
                        "error": f"unknown path {path!r}"})
                    return
                try:
                    trail = provenance_trail_for_bundle(
                        state.bundle_dir, task_seq)
                except KeyError as e:
                    self._send_json(404, {"error": str(e)})
                    return
                self._send_json(200, {
                    "provenance_trail": trail,
                    "gateway_exposure": GATEWAY_EXPOSURE_LABEL})
            else:
                self._send_json(404, {
                    "error": f"unknown path {self.path!r}"})

        def _handle_proposals(self) -> None:
            """POST /gaia/proposals — the S-2a seam ingest.

            Mirrors the /tasks body discipline exactly; on
            success the HTTP body is EXACTLY the ack dict
            {task_seq, journal_seq, verdict} (G-9 §12.1).
            """
            try:
                length = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                length = 0
            if length > MAX_BODY_BYTES:
                self._send_json(400, {
                    "error": f"proposal body exceeds the "
                             f"{MAX_BODY_BYTES}-byte cap — a "
                             "proposal is a watcher proposal, "
                             "not a data channel; nothing was "
                             "journaled"})
                return
            raw = self.rfile.read(length) if length > 0 else b""
            try:
                payload = json.loads(raw.decode("utf-8")) if raw \
                    else {}
            except (ValueError, UnicodeDecodeError) as e:
                self._send_json(400, {
                    "error": f"invalid JSON body: {e}"})
                return
            out = submit_proposal(state.bundle_dir, payload,
                                  policy=state.policy)
            if out["status"] == "refused":
                self._send_json(400, out)
                return
            self._send_json(200, out["ack"])

        def _handle_a2a_tasks(self) -> None:
            """POST /a2a/tasks — the SI-135 task submission.

            Mirrors the /gaia/proposals body discipline exactly.
            A validation refusal is 400 and journals nothing; a
            gate REJECT is 422 — the work is refused, the
            verdict visible, and the rejection itself journaled
            (gate verdicts always are); ADMIT / ESCALATE return
            200 with the task resting queued / escalated,
            unexecuted by this surface.
            """
            from si.gaia.a2a_tasks import submit_a2a_task
            try:
                length = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                length = 0
            if length > MAX_BODY_BYTES:
                self._send_json(400, {
                    "error": f"a2a task body exceeds the "
                             f"{MAX_BODY_BYTES}-byte cap — a "
                             "submission is one tool intent, not "
                             "a data channel; nothing was "
                             "journaled"})
                return
            raw = self.rfile.read(length) if length > 0 else b""
            try:
                payload = json.loads(raw.decode("utf-8")) if raw \
                    else {}
            except (ValueError, UnicodeDecodeError) as e:
                self._send_json(400, {
                    "error": f"invalid JSON body: {e}"})
                return
            out = submit_a2a_task(state.bundle_dir, payload,
                                  policy=state.policy)
            if out["status"] == "refused":
                self._send_json(400, out)
                return
            if out["status"] == "rejected":
                self._send_json(422, out)
                return
            self._send_json(200, out)

        def _handle_a2a_task_execute(self, task_seq: int) -> None:
            """POST /a2a/tasks/<seq>/execute — the SI-143
            execute act.

            Drains that one task through the existing Q-1
            Drainer (si.gaia.a2a_exec): the executor runs
            exactly the intent the gate journaled at
            submission — the request carries no tool or args
            and any body sent with it is ignored (never read).
            A task with nothing executable (escalated /
            rejected / otherwise concluded) is 409 with the
            resting states named and nothing journaled; an
            unknown task is 404.
            """
            from si.gaia.a2a_exec import execute_a2a_task
            try:
                out = execute_a2a_task(state.bundle_dir, task_seq,
                                       policy=state.policy)
            except KeyError as e:
                self._send_json(404, {"error": str(e)})
                return
            if out["status"] == "not-executable":
                self._send_json(409, out)
                return
            self._send_json(200, out)

        def _handle_a2a_task_cancel(self, task_seq: int) -> None:
            """POST /a2a/tasks/<seq>/cancel — the SI-158
            cancel act.

            Journals one queue_cancel entry for that one
            task whose intent still rests queued (si.gaia.
            a2a_cancel): the shared fold concludes it
            cancelled and it never executes — the request
            carries no tool, args or reason and any body
            sent with it is ignored (never read). A task
            that cannot be cancelled (executed / escalated /
            rejected / claimed / otherwise concluded) is
            409 with the resting states named and nothing
            journaled; a repeat cancel on a cancelled task
            is 200 already-cancelled and journals nothing;
            an unknown task is 404.
            """
            from si.gaia.a2a_cancel import cancel_a2a_task
            try:
                out = cancel_a2a_task(state.bundle_dir, task_seq)
            except KeyError as e:
                self._send_json(404, {"error": str(e)})
                return
            if out["status"] == "not-cancellable":
                self._send_json(409, out)
                return
            self._send_json(200, out)

        def do_POST(self) -> None:  # noqa: N802 - stdlib name
            path = urlparse(self.path).path
            if path in ("/gaia/proposals",
                        "/gaia/proposals/"):
                self._handle_proposals()
                return
            if path in ("/a2a/tasks", "/a2a/tasks/"):
                self._handle_a2a_tasks()
                return
            a2a_parts = [p for p in path.split("/") if p]
            if len(a2a_parts) == 4 and a2a_parts[0] == "a2a" \
                    and a2a_parts[1] == "tasks" \
                    and a2a_parts[3] in ("execute", "cancel"):
                try:
                    act_seq = int(a2a_parts[2])
                except ValueError:
                    self._send_json(400, {
                        "error": "a2a task handle must be an "
                                 "integer journal seq"})
                    return
                if a2a_parts[3] == "execute":
                    self._handle_a2a_task_execute(act_seq)
                else:
                    self._handle_a2a_task_cancel(act_seq)
                return
            is_disposition = False
            task_seq = None
            if path not in ("/tasks", "/tasks/"):
                parts = [p for p in path.split("/") if p]
                if len(parts) == 3 and parts[0] == "tasks" \
                        and parts[2] == "dispositions":
                    try:
                        task_seq = int(parts[1])
                        is_disposition = True
                    except ValueError:
                        pass
                if not is_disposition:
                    self._send_json(404, {
                        "error": f"unknown path {self.path!r}"})
                    return
            try:
                length = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                length = 0
            if length > MAX_BODY_BYTES:
                self._send_json(400, {
                    "error": f"submission body exceeds the "
                             f"{MAX_BODY_BYTES}-byte cap — a "
                             "submission is an instruction plus a "
                             "script of intents, not a data "
                             "channel; nothing was journaled"})
                return
            raw = self.rfile.read(length) if length > 0 else b""
            try:
                payload = json.loads(raw.decode("utf-8")) if raw \
                    else {}
            except (ValueError, UnicodeDecodeError) as e:
                self._send_json(400, {
                    "error": f"invalid JSON body: {e}"})
                return
            if is_disposition:
                try:
                    out = submit_disposition(
                        state.bundle_dir, task_seq, payload)
                except KeyError as e:
                    self._send_json(404, {"error": str(e)})
                    return
                except ValueError as e:
                    self._send_json(400, {"error": str(e)})
                    return
                out["queue_exposure"] = QUEUE_EXPOSURE_LABEL
                out["gateway_exposure"] = GATEWAY_EXPOSURE_LABEL
                self._send_json(200, out)
                return
            out = submit_task(state.bundle_dir, payload,
                              policy=state.policy)
            if out["status"] == "refused":
                self._send_json(400, out)
                return
            self._send_json(200, out)

    class _Server(ThreadingHTTPServer):
        # SI-47: an /events stream follows for as long as its
        # client stays connected — handler threads are daemons
        # so a still-connected stream can never block server
        # shutdown or process exit.
        daemon_threads = True

    server = _Server((host, int(port)), Handler)
    server.state = state  # type: ignore[attr-defined]
    return server


def serve_service(bundle_dir: str, host: str = "127.0.0.1",
                  port: int = 8000,
                  policy: dict | None = None) -> dict:
    """Serve the B-5 adapter for ``bundle_dir`` until interrupted.

    Returns a small summary dict after shutdown. NOT read-only:
    every accepted task journals and may move the bundle head
    (the B-3 task machinery re-anchors the manifest), by design.
    """
    server = make_service_server(bundle_dir, host=host, port=port,
                                 policy=policy)
    state = server.state  # type: ignore[attr-defined]
    actual_host, actual_port = server.server_address[:2]
    print(f"serving gaia-service for bundle {state.bundle_id}")
    print(f"head at startup: {state.startup_head}")
    print(f"listening on http://{actual_host}:{actual_port} "
          f"(GET /health, POST /tasks, POST /gaia/proposals, "
          f"POST /a2a/tasks, GET /a2a/tasks/<seq>, "
          f"GET /tasks/<seq>, GET /events)")
    print(f"note: {NO_AUTH_LABEL}")
    print(f"note: {GATEWAY_EXPOSURE_LABEL}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return {"bundle_id": state.bundle_id, "host": actual_host,
            "port": actual_port}


__all__ = [
    "GATEWAY_EXPOSURE_LABEL",
    "MAX_BODY_BYTES",
    "NO_AUTH_LABEL",
    "QUEUE_EXPOSURE_LABEL",
    "SUBMITTED_VIA",
    "ServiceState",
    "build_provenance_trail",
    "build_queue_view",
    "forward_events",
    "intents_from_script",
    "make_service_server",
    "mark_outcome_unknown",
    "poll_outcomes",
    "provenance_trail_for_bundle",
    "reconcile_outcomes",
    "queue_view_for_bundle",
    "serve_service",
    "submit_disposition",
    "submit_proposal",
    "submit_task",
    "submit_work",
    "validate_submission",
]
