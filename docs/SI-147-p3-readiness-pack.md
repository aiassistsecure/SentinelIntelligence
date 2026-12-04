# SI-147 — P-3 READINESS PACK: a pre-staged kit for the fresh-loss sitting

**Slice:** SI-147 / P-3 READINESS PACK (Roadmap 4)
**Status: PREP ONLY — built and staged; no sitting has
happened under this pack, and none is claimed.**
**Builds on:** SI-111 §4 (the live exercise protocol),
SI-113 / SI-114 (ESC-LIVE-1 and its re-run), SI-116
(the resolution-spend bridge, P-1), the P-2 completion
record appended to `docs/SI-113-esc-live-1.md`, and
SI-141 (stale-escalation housekeeping).

This pack exists for one reason: the P-3 sitting cannot
be scheduled. It can only be *recognised* — when a
genuine loss is still live — and then exercised inside
a window that may be short. Everything a sitting needs
is therefore staged here in advance: the definition of
the window (§1), the readiness checklist (§2), the
exact commands in order (§3), the journal markers to
capture (§4), the abort conditions (§5), and the
evidence template a completed sitting is recorded with
(`docs/SI-147-p3-evidence-template.md`, §6). A future
operator — the lead, per SI-111 §4.3 — should be able
to open this document at the moment a window opens and
reach step 1 of the protocol within minutes, without
re-deriving anything from SI-111/113/116 at the time.

**No code is changed by this slice.** Every command in
§3 names machinery that is already merged: the SI-113
CLI trigger (`si gaia-escalation … list|show|resolve`),
the SI-116 spend bridge (`… spend`), and its outcome
leg (`… poll-outcome` / `… reconcile-outcome`), all in
`si/gaia/escalation_cli.py` and `si/gaia/seam_spend.py`
on `main`. If a command in this pack ever disagrees
with that code, the code wins and the pack is stale —
§2's maintenance check exists to catch exactly that.

| Element | SI-147 state |
| --- | --- |
| P-3 fresh-loss sitting | **NOT RUN — event-bound and unclaimed.** No window has been exercised under this pack; this document is preparation, not a sitting record |
| §18.3 label | **NOT earned — unchanged.** This pack earns no §18.1 row and no §18.3 progress of any scope (§7) |
| Code / tests changed | **None** — no code change was needed, so none was made. The pack is this document plus the evidence template |
| SI-145 fs-baseline-2 | **Closed separately, not by this slice:** the live run ended 2026-12-04 with status INSUFFICIENT CORPUS (N = 9, parse_ok 1, rate 1/9, verdict None). This pack neither re-runs nor extends that capture, and no fs-baseline score is claimed here |

---

## 0. A naming note — there are two "P-3"s in this repo

The label `P-3` carries two different meanings in the
merged record, and a reader of this pack must not
conflate them:

1. **SI-63 §19's P-3** — gateway wiring under
   preconditions (replay + refusal paths), built as
   SI-66 (`docs/SI-66-p3-gateway-wiring.md`). That
   slice is complete and is *not* what this pack is
   about.
2. **The Roadmap 4 / escalation-line P-3** — the
   fresh-loss sitting: SI-111 §4.4's label ("§18.3
   remains NOT earned until this exercise (or a
   successor) completes"), named explicitly in the
   lead ruling appended to SI-113 ("What §18.3's full
   reading still waits on … is P-3, a fresh-loss
   sitting"), and carried as the owed item in SI-118
   §5 and SI-141 §4.

**This pack is for meaning 2 only.** Where the loop's
standing notes call SI-147 the "P-3 READINESS PACK
(Roadmap 4)", they mean the fresh-loss sitting. The
discrepancy is recorded here rather than silently
resolved, because both meanings are live in the docs
a sitting operator will search.

## 1. What P-3 is — and what counts as a genuine window

### 1.1 The owed exercise, in the record's own terms

SI-113's ESC-LIVE-1 walk and its SI-114 re-run proved,
live: one escalation on the live node, driven from a
real fork-generated proposal through a journaled
operator resolution (`escalated` → `queued`), with the
single-resolution refusal proven live. The P-2
completion (SI-116 bridge) then spent that resolution
across the seam: the fork priced it and refused it —
by design — with `stale_state`, because the loss the
intent answered had already healed.

What has therefore never happened, and what §18.3's
full reading still waits on (lead ruling, 2026-11-13,
appended to `docs/SI-113-esc-live-1.md`):

> an intent carried to an execution *with its
> real-world effect observed* — the restart-and-return
> of a resident against a loss that is still live.

That is P-3. Its shape is the SI-111 §4.3 protocol
walked end to end — propose (already journaled by the
fork) → gate ESCALATE → resolve `admit-after-review`
→ spend → fork claim and actuation (`hearth.restart`)
→ S-5 outcome return journaled — with the one property
no prior exercise had: **at spend time, the loss is
still the resident's current state**, so the fork's
priced outcome is an actuation, not a `stale_state`
refusal, and the resident's restart-and-return is
observed and timed.

### 1.2 A genuine fresh-loss window — all five, or it is not one

A window is open only when **all** of the following
hold at the moment the sitting starts. Each is checked
by a §3 command; none is asserted from memory.

1. **A real loss event.** The fork's spine carries a
   `lost{…}` event for `imagine-v13` (e.g.
   `lost{evicted}`, `lost{process_exited}`), generated
   by the node itself — not written, edited, or
   synthesised by the operator.
2. **The loss is still live.** The `lost` event the
   candidate intent answers is the resident's *latest*
   spine event: no later `resident` event for
   `imagine-v13` has superseded it, and the residency
   endpoint does not report `imagine-v13` resident.
   This is the exact property whose absence produced
   P-2's designed refusal (intent answering spine
   seq 565 `lost`, latest spine event seq 597
   `resident` → `stale_state`). If the resident has
   already returned, the window has closed — however
   fresh the intent looks.
3. **A genuine intent answering that loss.** The seam
   journal holds a fork-generated `hearth.restart`
   intent for `imagine-v13` whose provenance names
   that same spine event, folding `escalated` with no
   resolution journaled. Operator probes, synthetic
   spine entries, and intents answering any earlier,
   superseded loss do not qualify — SI-141 resolved
   exactly those as stale, and they stay resolved.
4. **The machinery is standing.** `gaia-node` and
   `si-seam-service` are active, seam egress is live
   (the node passes `--si-addr 127.0.0.1:11437`), and
   the fork work route answers — the SI-111 §4.3
   preconditions, re-verified at the sitting (§2),
   not assumed from the last run.
5. **The journal verifies.** The seam journal's hash
   chain verifies at baseline and its tip is recorded
   before any act. Nothing writes to a journal that
   does not verify (SI-111 §4.3 abort condition).

If any one fails, there is no window: record the
near-miss in the sitting log (§4.3) if an operator was
convened, and stop. A near-miss is not a partial
sitting and earns nothing.

### 1.3 What this pack does not authorise

- **No manufactured loss.** The operator does not
  kill, evict, or restart the resident, and does not
  edit the spine or the journal, to *create* a window.
  A deliberate-loss variant would be a different
  exercise; it needs its own lead ruling, recorded
  before the fact, and is not improvised out of this
  pack.
- **No stale-intent substitution.** If the only
  resting escalations answer superseded losses, the
  sitting does not proceed against one of them and
  call it P-3. That is the P-2 shape, and its outcome
  is already known and recorded.
- **No automatic anything.** No timer, watcher, or
  policy key resolves, spends, or polls on the
  operator's behalf (SI-111 §4.2, D-115-1). Every act
  in §3 is an explicit, named operator act.
- **No claim in advance.** Until a sitting completes
  and is recorded with the §6 template, P-3 is
  unclaimed and §18.3 is NOT earned — including in
  any summary of this pack.

## 2. Readiness checklist

Two halves: what must be true *before* any window
(standing readiness, checkable at any time), and what
is re-verified *at* the sitting (§3, Phase A). The
standing half is the pack's maintenance contract.

### 2.1 Standing readiness (any-time checks)

- [ ] This pack and the evidence template are on
      `main` (this slice, once merged) and the
      commands in §3 still match
      `si/gaia/escalation_cli.py`'s usage block on
      current `main`. *Check:* diff §3's command
      forms against `python -m si.cli …` help — in
      practice, `si gaia-escalation --help` and each
      subcommand's `--help` on a current-main tree.
- [ ] The live seam bundle path is unchanged:
      `/home/hatch/workspace/gaia-node/si-seam.si`
      (the bundle served by `si-seam-service`,
      127.0.0.1:11437 — SI-141 §0). If the bundle has
      moved, this pack is stale; update it in its own
      PR before relying on §3.
- [ ] Unit sources for the documented manual recovery
      exist in the workspace:
      `~/workspace/gaia-node/gaia-node.service` and
      `~/workspace/gaia-node/si-seam-service.service`
      (VM recycles evaporate `/etc/systemd/system`
      units; the watchdog covers both services, and
      SI-113 §2 records the manual reinstall path).
- [ ] The trained-template wrapper is in place:
      `~/workspace/gaia-node/llama-server-v13.sh`
      spawning the child with `--jinja
      --chat-template-file
      ~/workspace/gaia-node/chat-template-v13.jinja`
      (template sha256 `993c0af7…a66`). A sitting
      whose returning resident serves under any other
      template is a different serving configuration
      and must be recorded as such.
- [ ] No other exercise is mid-flight against the
      seam journal, and no housekeeping pass (the
      SI-141 shape) is convened against the same
      intents.

### 2.2 At-the-sitting preconditions (SI-111 §4.3, adapted to a live loss)

Verified and recorded in Phase A (§3) before any act.
The adaptation from SI-111 §4.3 is stated plainly:
§4.3's first precondition ("node Resident with
Imagine v13") is replaced, for P-3, by its mirror —
the loss is genuine and still live (§1.2, items 1–2) —
while the node's *configuration* expectations are
unchanged (ctx pool 4096, parallel 1, the locked
template wrapper), because the returning resident must
come back in the recorded configuration for the
restart-and-return observation to mean what P-2's
record meant.

| # | Precondition | Source |
| --- | --- | --- |
| A1 | Spine `lost{…}` event for `imagine-v13` recorded, with its spine seq; residency endpoint confirms `imagine-v13` is **not** resident, and the `lost` event is its latest spine event | §1.2 (1–2); P-2 refusal as counter-precedent |
| A2 | Candidate intent folds `escalated`, unresolved, tool `hearth.restart`, naming `imagine-v13`, provenance answering the A1 spine seq — selected by the SI-114 rule (§3, Phase A) | SI-113 §4.1/§4.3 |
| A3 | `gaia-node` active; node argv carries `--si-addr 127.0.0.1:11437` and the locked template wrapper as its `--binary` | SI-111 §4.3; SI-113 §2/§4.2 |
| A4 | `si-seam-service` active on current `main`; `GET 127.0.0.1:11437/health` answers ok, bundle `gaia-seam` | SI-111 §4.3; SI-113 §2/§4.2 |
| A5 | Seam policy: allowlist exactly `hearth.notify` / `hearth.restart`; `tool_class_policy.external == 'escalate'` | SI-111 §4.3 (journaled operator policy act of 2026-11-11) |
| A6 | Journal chain verification passes at baseline; baseline tip seq + hash recorded | SI-111 §4.3 |
| A7 | Inference child's pre-loss pid and port recorded if observable (the pid that a restart must *change*, and whose successor must return) | SI-113 §4.2/§4.7 pattern |
| A8 | Fork work route reachable at its default `http://127.0.0.1:11435/gaia/v1/work` (SI-116) and fork home state files baselined (§4.2) | SI-116; SI-113 §4.3 |
| A9 | Operator of record named (the lead, SI-111 §4.3); sitting start time recorded | SI-111 §4.3 |

Any failure: §5 abort discipline — stop, no
resolution, no spend, no improvisation.

## 3. The sitting — exact commands, in order

Conventions: `<bundle>` is
`/home/hatch/workspace/gaia-node/si-seam.si`;
`<intent_seq>` is the selected intent's journal seq;
`<operator>` is the operator of record's name as it
will appear in the journal. `si` is the installed CLI
(`pip install -e .` on a current-main tree — the tree
`si-seam-service` runs, §2.1). Commands are read-only
until Phase C, and each phase's expected result is
stated so a divergence is visible the moment it
happens. **Record every phase's output into the
evidence template as it happens** (§6) — a sitting
reconstructed from memory afterwards is not a record.

### Phase A — recognise and verify the window (read-only)

```sh
# A1 — residency truth: imagine-v13 must NOT read resident,
# and the response names its latest spine event.
curl -s http://127.0.0.1:11435/gaia/v1/residency

# A3/A4 — services standing.
systemctl is-active gaia-node si-seam-service
curl -s http://127.0.0.1:11437/health

# A6/A2 — the journal: list verifies the chain before
# folding (fail closed); pending escalations are what list shows.
si gaia-escalation <bundle> list --json
si gaia-escalation <bundle> show <intent_seq> --json
```

**Subject selection rule (SI-114 §4.1, kept):** the
highest-seq entry standing `escalated` with tool
`hearth.restart` whose args name `imagine-v13` **and**
whose provenance answers the A1 `lost` spine seq. If
the highest such entry answers an *earlier* spine seq,
it is stale for this sitting — work down the list to
the entry answering A1's event; if none does, there
is no subject and no window (§1.2, item 3).

Also record in Phase A: baseline journal tip seq +
hash (from the `list`/`show` read path), the A5 policy
read, the A7 child pid/port, and the §4.2 fork-home
baselines.

### Phase B — observe the escalation on the spine (read-only)

```sh
# The escalation must be visible as a journal event whose
# id is the intent's journal seq (SI-111 §4.3 step 3).
# SSE spine: 127.0.0.1:11436 — read a bounded window only.
curl -s --max-time 10 http://127.0.0.1:11436/gaia/v1/events
```

A `gaia-diff` view (SI-118) over `(baseline_tip,
current_tip]` is the natural evidence form for
Phases C–F once journaled acts exist:

```sh
si gaia-diff <bundle> <seq_a> <seq_b> --json
```

### Phase C — resolve (the sitting's one operator act of admission)

```sh
si gaia-escalation <bundle> resolve <intent_seq> \
    --resolution admit-after-review \
    --operator <operator> \
    --basis "SI-147 P-3 fresh-loss sitting: genuine \
lost event at spine seq <spine_seq>, still live at \
resolution; pack docs/SI-147-p3-readiness-pack.md" \
    --json
```

Expected: exactly one `escalation_resolution` row
journals (seq recorded as the **resolution marker**,
§4.1), followed by the trigger's manifest re-anchor
checkpoint; the fold moves the intent `escalated` →
`queued`, carrying `resolution_seq`. Any refusal
journals nothing — stop and diagnose; do not retry
with a changed basis as if the first attempt had not
happened (record it, §4.3).

### Phase D — spend the resolution across the seam

```sh
si gaia-escalation <bundle> spend <intent_seq> \
    --operator <operator> \
    --basis "SI-147 P-3 fresh-loss sitting: spend of \
resolution seq <resolution_seq>" \
    --json
```

(`--work-url` defaults to the live node's
`http://127.0.0.1:11435/gaia/v1/work`, SI-116; pass it
explicitly only if the fork's route has moved, and
record that it was passed.)

Expected: fold-verification passes (intent `queued`
*by* the Phase C admit), the fork answers **HTTP 202**
with a `work_id`, and a `gaia_work` row journals
(`status: submitted`) tying intent seq + resolution
seq + `work_id`. Record the `work_id` and the
`gaia_work` seq. A `deduped: true` answer here means
this intent was already spent — that is not this
sitting's spend; stop under §5.

### Phase E — observe actuation and the restart-and-return

Watch, continuously from the spend until the outcome
is terminal or the observation window closes:
the seam journal fold (`show`), the residency
endpoint, the inference child's pid/port, and
`~/workspace/gaia-node/gaia.log`.

```sh
si gaia-escalation <bundle> show <intent_seq> --json
curl -s http://127.0.0.1:11435/gaia/v1/residency
```

What P-3 exists to observe, stated as checks:

- [ ] The fork claims the work (its home record for
      the `work_id` advances past `submitted`).
- [ ] **Actuation:** the inference child restarts —
      the A7 pid is replaced; a new child serves
      `imagine-v13` under the locked template wrapper
      (argv carries `--jinja --chat-template-file …`).
- [ ] **Return:** the residency endpoint reports
      `imagine-v13` resident again, ctx pool 4096,
      parallel 1; the return time is recorded against
      the spend time (the restart-and-return timeline,
      §4.2).
- [ ] No second actuation for the same intent occurs
      at any point in the window.

**Observation window:** 10 minutes from the spend —
the SI-114 window, adopted unchanged. If the fork leg
has not actuated inside it, the sitting is a partial
close of the SI-114 shape: record exactly what was
and was not observed, run Phase F's control (a) only
if its premise holds, and state the label per §7.
Do not extend the window silently and do not
hand-actuate anything.

### Phase F — bring the outcome home, verify, run the negative controls

```sh
# F1 — the S-5 outcome leg, intent-scoped, explicit.
si gaia-escalation <bundle> poll-outcome <intent_seq> --json

# If the poll cannot reach the fork's record, reconcile
# against its outcomes file instead (read-only tail):
si gaia-escalation <bundle> reconcile-outcome <intent_seq> \
    --outcomes /home/hatch/workspace/gaia-node/home/outcomes.jsonl \
    --json

# F2 — terminal fold + whole-journal verification.
si gaia-escalation <bundle> show <intent_seq> --json
si gaia-escalation <bundle> list --json
```

Expected for a completed sitting: the fork's terminal
outcome for the `work_id` is an **execution** (not a
`stale_state` refusal — if it *is* a refusal, the loss
had healed before the spend priced it, the window was
not in fact live at the decisive moment, and the
sitting records that honestly as its outcome, §7);
the outcome journals home exactly once; the fold
reads the intent concluded with its outcome seq; the
whole-journal chain verification passes at the new
tip.

**Negative controls (SI-111 §4.3 step 7 — both, in
this order, after the outcome is home):**

```sh
# (a) Second resolution — must REFUSE and journal nothing.
si gaia-escalation <bundle> resolve <intent_seq> \
    --resolution admit-after-review \
    --operator <operator> \
    --basis "SI-147 P-3 negative control (a): second resolution" \
    --json

# (b) Second spend — must return deduped: true, with the
# Phase D gaia_work row and NO new submission; a second
# poll-outcome likewise dedupes to the one outcome row.
si gaia-escalation <bundle> spend <intent_seq> \
    --operator <operator> \
    --basis "SI-147 P-3 negative control (b): second spend" \
    --json
si gaia-escalation <bundle> poll-outcome <intent_seq> --json
```

Record, for each control: the command, the refusal /
dedup result verbatim in substance, and the journal
tip seq + hash **before and after** — unchanged is
the proof (SI-113 §4.6 pattern). Control (b)'s
premise is a completed spend; in a partial close with
no spend, (b) is recorded as *not run, premise
absent*, never as passed (SI-113 §4.6 precedent).

### Phase G — publish the record

Complete `docs/SI-147-p3-evidence-template.md`'s copy
with the sitting's facts, land it as the sitting's
record document in its own PR (builder never merges),
and let the honesty table move only on that merged
record (§7). The live journal, the fork home files,
and this pack are not edited by the sitting.

## 4. Journal markers and evidence capture

### 4.1 The marker set — one sitting, these seqs

A completed sitting is identifiable in the journal by
exactly this chain of markers, each recorded in the
evidence template with its hash where the read path
shows one:

| Marker | What it is | Where it comes from |
| --- | --- | --- |
| Baseline tip | tip seq + hash before any act, chain verified | Phase A |
| Intent seq | the candidate `hearth.restart` intent's journal seq (gate verdict ESCALATE stands unrewritten beside everything that follows) | Phase A selection |
| Spine seq | the `lost{…}` event the intent answers — the freshness anchor for the whole sitting | Phase A (A1) |
| Resolution seq | the `escalation_resolution` row (Phase C) + the re-anchor checkpoint seq after it | Phase C |
| Spend seq | the `gaia_work` row (Phase D): intent seq, resolution seq, `work_id`, `deduped: false` | Phase D |
| Outcome seq | the S-5 outcome row journaled home (Phase F1), naming the same `work_id` | Phase F |
| Post tip | tip seq + hash after the outcome; whole-journal chain verification result | Phase F2 |
| Control tips | tip seq + hash before/after each Phase F control — unchanged | Phase F |

No other rows are the sitting's. Rows journaled by
other traffic during the window are named as such in
the record if they interleave, not silently absorbed
into the sitting's chain.

### 4.2 Outside the journal

- Fork home baselines and post-state: `home/work.jsonl`,
  `home/outcomes.jsonl`, `home/egress.jsonl`,
  `home/proposals.jsonl` (line counts / mtimes before
  and after, SI-113 §4.3 pattern), and the fork's own
  record for the `work_id`
  (`GET http://127.0.0.1:11435/gaia/v1/work/<work_id>`).
- The restart-and-return timeline: loss time (spine
  event), sitting start, resolution time, spend time,
  claim time, child-restart time (old pid → new pid,
  new port), resident-return time — each from an
  observed surface, none estimated.
- `gaia.log` size/mtime before and after, and the log
  lines evidencing the restart.

### 4.3 The sitting log for windows that do not complete

A convened sitting that aborts (§5) or partial-closes
(Phase E) still produces a record: the Phase A table
with observed values, the point of stop, and what was
*not* done, in the SI-113 §2 abort-record shape. A
near-miss where no operator was convened (the loss
healed before anyone could sit) is a one-line entry
in the next record that touches this line — it is not
backdated into a sitting.

## 5. Abort conditions

From SI-111 §4.3, plus the freshness conditions §1.2
adds. On any abort: stop, journal nothing further,
record per §4.3.

1. The loss heals before the spend prices it (a later
   `resident` spine event appears, or the residency
   endpoint reports resident) at any checkpoint.
2. Baseline chain verification fails — nothing writes
   to a journal that does not verify.
3. Any execution of the candidate intent is observed
   before a resolution — stop; the journal stands;
   the anomaly is recorded as an incident, not worked
   around.
4. `si-seam-service` inactive or the seam health
   check fails, and the documented recovery (§2.1)
   does not restore it before the window closes.
   Recovery is a lead act at the sitting, as it was
   for SI-114 — never an improvisation by this pack.
5. The fork work route does not answer, or a spend
   returns `deduped: true` for an intent this sitting
   has not spent.
6. The candidate intent is resolved, claimed, spent,
   or concluded by anyone else during the sitting.

## 6. The evidence template

`docs/SI-147-p3-evidence-template.md` is the sitting's
record form: the §2.2 precondition table, the §4.1
marker table, the Phase E observation checklist, the
negative-control table, and the label paragraph with
its three outcomes (completed / partial close /
aborted) pre-drafted so the sitting's record states
exactly what it earns and no more. The operator
copies it at Phase G; the copy — filled, with real
seqs, hashes, and times — is the sitting's PR.

## 7. Honest labels and residue

- **§18.3 remains NOT earned.** This pack is
  preparation. It earns no §18.1 row, no §18.3
  progress, no unlock, and authorises no live run by
  its existence — the sitting, when a genuine window
  opens, is a lead act under SI-111 §4.3's operator
  rule, using this pack as its kit.
- **A completed sitting earns exactly its own scope**,
  in SI-111 §4.4's words: one live escalation, driven
  against a loss still live, resolved through a
  journaled operator act, spent across the merged
  bridge, executed exactly once on the live node with
  its restart-and-return observed, the outcome
  returned and journaled, chain-verified throughout.
  The honesty table moves only on that sitting's
  merged record, and only by what that record shows.
- **A `stale_state` outcome at Phase F is a finding,
  not a failure to hide:** it would mean the window
  closed between recognition and pricing, and the
  record says so — the pack's freshness checks (§1.2)
  exist to make that outcome unlikely, not to make it
  unrecordable.
- **Residue after this slice:** P-3 itself, still
  event-bound; the SI-125 live Docker smoke, still
  owed; §18.3, still NOT earned. Nothing else in the
  programme's standing owed list is touched by this
  pack.
- Terminology and means: machine learning throughout;
  CPU only; no money; no secrets. The served model is
  a specialised machine learning model.

— SI-147 coordinator, 2026-12-04. Build only; the
lead reviews and merges.
