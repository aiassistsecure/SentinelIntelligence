"""Gaia A2A task-state streaming (SI-139 / A2A-STREAM-1):
A2A task state transitions over the existing SSE spine.

SI-135 (A2A-TASK-1) built the task surface behind the
SI-129 Agent Card — submit / get / list, folded fresh from
the journal on every read. What it did not have was any way
to *watch* a task move: a client had to poll
``GET /a2a/tasks/<seq>``. This module closes exactly that
gap, on the spine that already exists:

    GET /a2a/tasks/<seq>/stream   (on the Gaia service)

**The stream is a projection of the journal, like every
Gaia stream.** A task's transitions are derived — never
stored — by replaying the journal in seq order and, at each
journal row that belongs to the task (the SI-48 §10.2 chain
membership, :func:`si.gaia.events.task_member_seqs`) and can
move its queue state (:func:`si.gaia.events.queue_state_for_row`),
re-folding the task's queue state from the journal rows up
to that seq with the *same* fold the read surface uses
(:func:`si.gaia.queue.fold_queue`) and mapping the result
through the SI-135 borrowed-vocabulary mapping
(:func:`si.gaia.a2a_tasks.a2a_state_for_states`). A transition
is emitted when the task's A2A-style state *changes*; the
task entry itself opens the stream as ``submitted``. No new
journal collection, no event store, no duplicated bytes —
the NEDB journal stays the source of truth, and every
transition carries the journal seq of the row that caused
it, so any transition can be verified against the journal
by seq alone.

**Transport is the SI-47 SSE spine's own semantics**: event
ids ARE journal seqs, resume is ``Last-Event-ID`` (or
``?after=``), replay delivers exactly the transitions after
the resume seq, and the live tail follows by
poll-the-journal (there is no push channel in the journal;
the tail's latency bound is the SI-47 poll interval, and
idle polls emit SSE comment heartbeats that carry no id and
can never be mistaken for history).

**Honest scope — what this is and is not.** This is
*Gaia-native* streaming of the SI-135 task surface's states,
in the plain agent-to-agent sense. It is **not** the Linux
Foundation A2A specification's streaming: there is still no
JSON-RPC ``tasks/sendSubscribe`` method and **no spec
compliance is claimed**, so the Agent Card's A2A
``capabilities.streaming`` stays ``false``. What the card
gains is the truthful Gaia-native claim, in
``x-gaia-a2a-tasks.stream``: this endpoint exists, streams
real journaled transitions end-to-end, and is resumable.
Push notifications still do not exist and are not claimed.

Stdlib only. CPU only. No secrets.
"""
from __future__ import annotations

import json
import time
from types import SimpleNamespace

from si.gaia.a2a_tasks import a2a_state_for_states
from si.gaia.events import (
    DEFAULT_POLL_INTERVAL_SECONDS,
    event_name_for_row,
    format_comment,
    queue_state_for_row,
    read_journal_events,
    task_member_seqs,
)

#: The honest scope label for the A2A task stream, carried on
#: the service surface and the stream banner.
A2A_STREAM_LABEL = (
    "a2a task stream (SI-139/A2A-STREAM-1): GET "
    "/a2a/tasks/<seq>/stream streams one task's A2A-style "
    "state transitions as server-sent events over the SI-47 "
    "spine — transitions are DERIVED from the NEDB journal "
    "(re-folded at each journaled row that moves the task; "
    "no event store, journal stays source of truth), event "
    "id == journal seq of the causing row, resumable via "
    "Last-Event-ID / ?after=, live tail is poll-the-journal. "
    "Gaia-native streaming in the plain agent-to-agent "
    "sense: NOT the A2A spec's tasks/sendSubscribe JSON-RPC "
    "method, and no spec compliance is claimed")

#: The SSE event name for an A2A task state transition.
A2A_STREAM_EVENT = "a2a.task_state"


class _SeqLimitedBackend:
    """A backend view exposing only rows with ``seq <= cutoff``.

    Lets :func:`si.gaia.queue.fold_queue` — the exact fold the
    read surface uses — fold the journal *as of* one seq, so a
    transition's state is the folded state at that point in
    history, not a re-implementation of the fold. Delegates
    every other attribute to the wrapped backend.
    """

    def __init__(self, backend, cutoff: int):
        self._backend = backend
        self._cutoff = cutoff

    def find(self, collection, filter=None, limit=None, **kw):
        rows = self._backend.find(collection, filter=filter,
                                  limit=None, **kw)
        rows = [r for r in rows
                if (r.get("seq") or 0) <= self._cutoff]
        if limit is not None:
            rows = rows[:limit]
        return rows

    def __getattr__(self, name):
        return getattr(self._backend, name)


def _folded_a2a_state(source, task_seq: int, cutoff: int) -> str:
    """One task's A2A-style state folded from rows ``<= cutoff``."""
    from si.gaia.queue import fold_queue, queue_state_view
    limited = SimpleNamespace(
        backend=_SeqLimitedBackend(_backend_of(source), cutoff))
    view = queue_state_view(fold_queue(limited, task_seq=task_seq),
                            task_seq)
    return a2a_state_for_states(
        intent.get("state") for intent in view.get("intents") or [])


def _backend_of(source):
    return getattr(source, "backend", source)


def a2a_task_transitions(source, task_seq: int,
                         after_seq: int = 0) -> list:
    """One task's A2A state transitions, derived from the journal.

    Returns transition dicts in journal order::

        {"seq": <journal seq of the causing row>,
         "task_seq": ..., "task_ref": "task@<seq>",
         "a2a_state": <borrowed-vocabulary state>,
         "queue_state": <§5.2 state the row transitions to,
                         or None for the opening task row>,
         "journal_event": <SI-47 event name of the row>}

    The first transition is the task entry itself
    (``submitted``, unless later rows in the same replay have
    already moved it — the opening state is the fold as of the
    task row). A further transition is emitted at a member row
    only when the re-folded A2A state differs from the last
    emitted one — this is a *state transition* stream, not a
    row stream (the row stream is ``GET /events?task=<seq>``).
    Only transitions with ``seq > after_seq`` are returned.

    Raises KeyError when no task entry exists at ``task_seq``
    — an unknown task is reported as unknown, never fabricated
    (the SI-135 discipline).
    """
    events = read_journal_events(source, after_seq=0)
    members = task_member_seqs(events, task_seq)
    if not members:
        raise KeyError(f"no task entry journaled at seq {task_seq}")
    transitions = []
    last_state = None
    for event in events:
        seq = event["id"]
        if seq not in members:
            continue
        row = event["row"]
        is_task_open = (
            event["collection"] == "experiences"
            and (row.get("record") or {}).get("kind") == "task")
        queue_state = queue_state_for_row(event["collection"], row)
        if not is_task_open and queue_state is None:
            continue
        state = _folded_a2a_state(source, task_seq, seq)
        if state == last_state:
            continue
        last_state = state
        if seq <= after_seq:
            continue
        transitions.append({
            "seq": seq,
            "task_seq": task_seq,
            "task_ref": f"task@{task_seq}",
            "a2a_state": state,
            "queue_state": queue_state,
            "journal_event": event_name_for_row(
                event["collection"], row),
            "label": A2A_STREAM_LABEL,
        })
    return transitions


def format_a2a_sse(transition: dict) -> str:
    """Serialise one transition as an SSE block: ``id`` is the
    journal seq of the causing row, ``event`` is
    ``a2a.task_state``, ``data`` is the transition envelope."""
    data = json.dumps(transition, sort_keys=True, default=str)
    return (f"id: {transition['seq']}\n"
            f"event: {A2A_STREAM_EVENT}\ndata: {data}\n\n")


def stream_a2a_task_events(source, task_seq: int, after_seq: int = 0,
                           follow: bool = False,
                           poll_interval: float =
                           DEFAULT_POLL_INTERVAL_SECONDS,
                           should_stop=None, max_polls: int | None = None,
                           heartbeat: bool = True):
    """Yield SSE text blocks for one task's A2A transitions.

    Replay first: every transition with journal seq greater
    than ``after_seq``, in order, exactly as
    :func:`a2a_task_transitions` derives them. With
    ``follow=False`` the generator then ends. With
    ``follow=True`` it tails by polling: each poll re-derives
    the task's transitions from the journal (the journal is
    re-read every poll — a transition journaled by any writer
    appears within roughly one poll interval) and yields only
    the ones past the cursor. The cursor is a true journal
    seq — the seq of the last emitted transition — so resume
    and live tail share SI-47's one mechanism. On an idle poll
    a heartbeat *comment* is yielded when ``heartbeat`` is
    true. Following ends when ``should_stop`` fires or after
    ``max_polls`` polls when given. Raises KeyError for an
    unknown task (checked on the first derivation, before any
    block is yielded).
    """
    cursor = after_seq
    polls = 0
    while True:
        transitions = a2a_task_transitions(
            source, task_seq, after_seq=cursor)
        for transition in transitions:
            cursor = transition["seq"]
            yield format_a2a_sse(transition)
        if not follow:
            return
        polls += 1
        if max_polls is not None and polls >= max_polls:
            return
        if should_stop is not None and should_stop():
            return
        if not transitions and heartbeat:
            yield format_comment(
                f"heartbeat — following a2a task {task_seq} after "
                f"journal seq {cursor} (poll-the-journal every "
                f"{poll_interval}s, SI-139)")
            if should_stop is not None and should_stop():
                return
        time.sleep(poll_interval)


__all__ = [
    "A2A_STREAM_EVENT",
    "A2A_STREAM_LABEL",
    "a2a_task_transitions",
    "format_a2a_sse",
    "stream_a2a_task_events",
]
