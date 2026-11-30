# SI-139 — A2A-STREAM-1: A2A task state transitions over the SSE spine

Roadmap 3, slice 3. Builds on SI-135 (A2A-TASK-1, PR #142,
merged), which built the task surface behind the SI-129 Agent
Card — submit / get / list, folded fresh from the journal on
every read — and on the SI-47/SI-48 SSE event spine, which
already streams loop transitions as server-sent events
derived from the NEDB journal.

## What was built

**`GET /a2a/tasks/<seq>/stream`** on the existing Gaia
service (`si gaia-serve` — same bind, same process, no new
server), implemented in `si/gaia/a2a_stream.py` and wired in
`si/gaia/service.py`:

- The stream emits one SSE event per **A2A task state
  transition** of one task, in the SI-135 borrowed vocabulary
  (submitted / working / completed / failed / rejected /
  input-required / canceled). The event name is
  `a2a.task_state`; the event **id is the journal seq of the
  row that caused the transition**.
- **Derivation, not storage.** Transitions are derived from
  the journal: a task's member rows are the SI-48 §10.2 chain
  membership (`task_member_seqs`); at each member row that
  can move the task's queue state, the task's queue state is
  **re-folded from the journal rows up to that seq using the
  same fold the read surface uses** (`fold_queue` over a
  seq-limited backend view) and mapped through the SI-135
  mapping (`a2a_state_for_states`). A transition is emitted
  only when the A2A state changes. No new journal
  collection, no event store, no duplicated bytes — the NEDB
  journal remains the source of truth, and any transition
  can be verified against the journal by seq alone.
- **Resume is the spine's one mechanism**: `Last-Event-ID`
  (or `?after=<seq>`) replays exactly the transitions after
  that journal seq, then follows live. `?follow=0` gives a
  bounded replay-only stream.
- **Live tail is poll-the-journal**, labelled as such: each
  poll re-derives transitions from the journal, so a
  transition journaled by any writer (e.g. the Q-1 Drainer
  executing a queued intent) appears within roughly one
  SI-47 poll interval. Idle polls emit SSE comment
  heartbeats, which carry no id and cannot be mistaken for
  history.
- **Fail-closed discipline, inherited**: the handler opens
  its own journal handle, verifies the hash chain before
  streaming (500 on a broken chain), 404s *before* any
  streaming header for an unknown task seq, 400s a
  non-integer seq or malformed resume point, and journals
  nothing by being read.

## The Agent Card — extended only for what is real

The card (`si/gaia/agent_card.py`) now advertises the stream
in exactly one new place: `x-gaia-a2a-tasks.stream` =
`GET /a2a/tasks/<seq>/stream`, with matching entries in
`x-gaia-service-endpoints` and an updated `x-gaia-sse-events`
label. `validate_agent_card` pins the new field.

The A2A spec `capabilities` stay **all false**, deliberately:

- `streaming: false` — that field is about the spec's
  JSON-RPC `tasks/sendSubscribe` method, which still does
  not exist. The streaming built here is Gaia-native SSE in
  the plain agent-to-agent sense, and it is advertised as
  exactly that, not as spec streaming.
- `pushNotifications: false` — no push endpoint exists.
- `stateTransitionHistory: false` — no spec-shaped history
  endpoint exists; the stream's replay is a Gaia-native
  projection of the journal, described as such.

## What is NOT built (stated plainly)

- No A2A JSON-RPC methods (`tasks/sendSubscribe`,
  `tasks/send`, …) and no spec compliance is claimed —
  unchanged from SI-135.
- No push notifications / webhooks.
- No multi-task stream (one task per stream; the whole
  journal's row stream already exists as
  `GET /events?task=<seq>`).
- No authentication — the stream inherits the Gaia
  service's loopback, no-auth posture exactly.

## Tests

`tests/test_gaia_si139_a2a_stream.py` — 10 tests: derivation
for ADMIT (submitted → working), ESCALATE (→ input-required)
and the seq/resume rules; unknown-task KeyError; HTTP replay
with `follow=0` (banner + transitions, ids == journal seqs,
journal counts unchanged by reading); resume via `?after=`;
404 / 400 cases; a **live-tail end-to-end test** — a
following stream receives the `completed` transition when
the queued intent is executed through the existing Q-1
Drainer while the stream is open; and the card test pinning
the new advertisement against the still-all-false spec
capabilities.

Terminology and rules: machine learning project; CPU only;
stdlib only; no secrets.
