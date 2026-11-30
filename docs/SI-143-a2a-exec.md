# SI-143 — A2A-EXEC-1: the explicit execute act behind the A2A task surface

**Slice:** SI-143 (A2A-EXEC-1), building on SI-135 (A2A-TASK-1,
the task surface) and SI-139 (A2A-STREAM-1, the transition
stream). Code: `si/gaia/a2a_exec.py` (new), one new route in
`si/gaia/service.py`, honesty updates in `si/gaia/a2a_tasks.py`
and `si/gaia/agent_card.py`. Tests:
`tests/test_gaia_si143_a2a_exec.py`.

**A2A here means agent-to-agent in the plain sense** (Mark's
standing definition). The Linux Foundation A2A specification
is NOT a dependency of this project and **no spec compliance
is claimed** — before SI-143 or after it. No JSON-RPC method
is added.

## The gap this closes

SI-135 shipped the task endpoints behind the Agent Card with
no executor in the surface: a submission is validated,
gated, and journaled; on ADMIT the intent rests `queued`, on
ESCALATE it rests `escalated` and unexecuted, on REJECT it
rests rejected with the verdict journaled. Execution could
still happen — but only from *elsewhere*: the B-3 task loop,
or an operator running `gaia-resume --drain` (SI-131) against
the bundle. A client working purely through the A2A surface
could submit a task, watch it price ADMIT, and then watch it
sit at `working` forever. SI-143 gives that surface its own
execution act.

## The act

```
POST /a2a/tasks/<seq>/execute
```

backed by `si.gaia.a2a_exec.execute_a2a_task(bundle_dir,
task_seq, policy=None)`. The act folds the task's state
fresh from the journal (hash chain verified first — fail
closed, the SI-135 read discipline) and then, by folded
state:

| Folded state | Result | Journals | HTTP |
|---|---|---|---|
| any intent `executed` | `already-executed` — the journaled outcome is reported back | nothing | 200 |
| nothing `queued`/`claimed`/`held` (rests `escalated`, `rejected`, or otherwise concluded) | `not-executable` — resting states named; the Drainer is never constructed | nothing | 409 |
| an intent rests `queued`/`claimed`/`held` | the task is drained through the existing Q-1 `Drainer`; reply is the fresh fold + drain summary, `executed` when the intent now folds executed, `concluded` when the drain concluded it another journaled way (refused-at-claim, skipped — the fold in the reply says which) | the claim + outcome, exactly as any drain journals them; manifest re-anchored after (SI-113 pattern) | 200 |
| no task entry at `<seq>` | error | nothing | 404 |
| non-integer `<seq>` | error | nothing | 400 |

The work root for the drain is the task's **journaled** work
root (the task entry's own `work_root`, read the SI-131 way),
falling back to the policy's `tool_work_root`, then the
bundle directory — the most restrictive scope.

## Design choice: an explicit act, not drain-on-submit

The trigger shape was the slice's one real decision. The
alternative — draining automatically at the end of
`POST /a2a/tasks` — was rejected, for reasons that are the
project's own:

1. **The gate/execute boundary stays sharp.** SI-135's
   submission act *prices and journals*; it never runs.
   Folding execution into the submission POST would make
   every submission a potential execution trigger and blur
   the boundary every other Gaia surface keeps (admission
   and execution are separate journaled acts everywhere:
   the task loop's propose → admit → drain cycle, the
   operator's `gaia-resume --drain`, the SI-113 resolution →
   SI-116 spend sequence).
2. **SI-135 responses stay byte-stable.** A submission still
   returns with the intent resting queued; existing clients
   and the SI-135 tests are untouched in behaviour.
3. **The caller sees the verdict before spending
   execution.** Submit → read ADMIT back → execute is the
   same deliberate two-step an operator takes with an
   escalation resolution, and it is what makes the
   ESCALATE/REJECT behaviour below natural rather than
   exceptional.

## The non-negotiables, and how each is kept

- **Exactly the journaled intent executes.** The Drainer
  claims from the fold and the executor runs
  `execute_journaled` on the journaled self-edit — tool and
  args are read back from the journal by that machinery.
  The execute request carries no tool and no args; the
  handler never reads a request body, and a body sent anyway
  is ignored (pinned by test: an execute request naming
  `fs_write` still executes only the journaled `fs_read`,
  and the file the body asked for is never written).
- **Only ADMIT executes.** ESCALATE and REJECT tasks are
  refused by the pre-drain fold check before any Drainer
  exists: an ESCALATE rests for the existing operator
  resolution path (this act is not a resolution and never
  spends one), and a REJECT never executes here or anywhere.
- **Exactly-once is a fold fact, not a lock.** Once an
  intent folds `executed`, every later execute act — repeat
  trigger, service restart, second caller — reads the same
  fold and returns `already-executed`, journaling nothing
  and contacting nothing. There is no in-memory "already
  ran" flag to lose.
- **Outcomes are visible on the existing surfaces.** The
  drain journals the claim and the tool outcome; the SI-135
  GET fold then shows the intent `executed` with its
  `outcome_seq`/`outcome_status` and the task's A2A state
  `completed`, and the SI-139 SSE stream derives the
  `submitted → working → completed` transitions from those
  same journal rows. No new read path was needed or added.
- **SI-135 behaviour is unchanged.** Validation refusals
  still 400 and journal nothing; a gate REJECT still 422s
  with the verdict visible; the submission response is
  unchanged.

## Agent Card honesty

`x-gaia-a2a-tasks` gains exactly one key —
`"execute": "POST /a2a/tasks/<seq>/execute"` — because that
endpoint now exists. The A2A spec `capabilities` stay **all
false**: `streaming` is about the spec's
`tasks/sendSubscribe` (not implemented), `pushNotifications`
has no endpoint, `stateTransitionHistory` has no A2A history
endpoint. `authentication.schemes` stays the empty list. The
scope label and the service description now describe
submission and execution as the two separate acts they are,
instead of saying the surface executes nothing.

## Trust model — a limitation, stated plainly

The Gaia service has **no authentication** and binds
loopback by default. The execute act inherits that exactly:
anyone who can reach the port can trigger execution of an
already-admitted task. That is a real widening of what a
port-reacher can do — before SI-143, submission alone could
not run anything — and it is bounded by the gate: the act
can only ever run what the gate already admitted, exactly as
journaled, and nothing else. **Do not expose the service
beyond localhost without your own controls in front of it.**

## What this slice does not do

- No execution of escalated intents after resolution from
  this surface: a resolved escalation executes through the
  existing resolution/queue paths, as before.
- No cancellation act (no A2A `tasks/cancel` analogue) —
  the leash (`queue_stop`) remains the operator's stop.
- No batch/multi-intent tasks: an A2A task is still exactly
  one tool intent (SI-135's scope).
- No auth, no non-loopback hardening, no spec methods.

## Tests

`tests/test_gaia_si143_a2a_exec.py` (10 tests, real HTTP
round-trips against the real server, real Drainer/executor):

- admitted task executes exactly once — one `queue_claim`
  row, outcome journaled, `executions == {edit_id:
  "completed"}`, visible in the GET fold (`completed`,
  `outcome_seq` set) and in the SI-139 stream replay
  (`submitted → working → completed`);
- second execute act → `already-executed`, collection counts
  byte-identical before/after, still exactly one claim;
- escalated task → 409 `not-executable`, counts unchanged,
  rests `escalated` / `input-required`;
- rejected task → 409 `not-executable`, counts unchanged,
  rests `rejected`;
- hostile execute body (`fs_write` + target) is ignored —
  only the journaled `fs_read` runs, no file written;
- unknown task 404, non-integer handle 400;
- card advertises `execute`, spec capabilities still all
  false, service description carries the SI-143 label;
- library level: `execute_a2a_task` on an escalated task
  returns `not-executable` journaling nothing; unknown task
  raises `KeyError`.

New + affected on the builder's run: SI-143 (10) + SI-135 +
SI-139 + SI-129 + SI-131 + Q-1/Q-2/Q-3 drain & queue suites
(83) + B-5 service suite (24) — all passing. The full suite
is the reviewer's, per protocol.
