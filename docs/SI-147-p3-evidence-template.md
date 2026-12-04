# SI-147 — P-3 fresh-loss sitting: evidence template

**This is a TEMPLATE — it records no sitting.** Copy
this file at Phase G of `docs/SI-147-p3-readiness-pack.md`,
rename the copy for the sitting's own record document,
and fill every field from observed surfaces at the
sitting. A field that cannot be filled from an
observation is left as `NOT OBSERVED` with the reason
— never estimated, never reconstructed afterwards.

> **Label carried by every copy until a sitting
> completes: §18.3 NOT earned.** The closing paragraph
> (§6) is chosen from the three pre-drafted outcomes
> at the end of the sitting, and the other two are
> deleted from the copy. Nothing in a filled copy
> claims more than its chosen paragraph states.

---

## 0. Sitting identity

| Field | Value |
| --- | --- |
| Sitting date / start (America/New_York) | `<YYYY-MM-DD HH:MM EST>` |
| Operator of record | `<name — the lead, SI-111 §4.3>` |
| Pack used | `docs/SI-147-p3-readiness-pack.md` at main `<sha>` |
| Seam bundle | `/home/hatch/workspace/gaia-node/si-seam.si` |
| Candidate intent seq | `<seq>` |
| Candidate edit id | `<se_NNNN>` |
| Spine `lost{…}` seq answered | `<seq>` (`lost{<kind>}`, at `<UTC time>`) |
| Outcome of the sitting | `<completed / partial close / aborted — §6>` |

## 1. Preconditions (pack §2.2 — observed values, not assertions)

| # | Precondition | Result | Evidence (command + observed value) |
| --- | --- | --- | --- |
| A1 | Loss genuine and still live: latest spine event for `imagine-v13` is the `lost` event; residency endpoint does not report it resident | `<PASS / FAIL>` | `<residency response, spine seq>` |
| A2 | Candidate intent folds `escalated`, unresolved, `hearth.restart`, `imagine-v13`, answering the A1 spine seq; selected by the pack §3 Phase A rule | `<PASS / FAIL>` | `<show output: state, verdict, resolution: null>` |
| A3 | `gaia-node` active; argv carries `--si-addr 127.0.0.1:11437` and the locked template wrapper | `<PASS / FAIL>` | `<systemctl + argv>` |
| A4 | `si-seam-service` active on current `main`; health answers ok, bundle `gaia-seam` | `<PASS / FAIL>` | `<health response>` |
| A5 | Allowlist exactly `hearth.notify` / `hearth.restart`; external at ESCALATE | `<PASS / FAIL>` | `<policy read>` |
| A6 | Chain verifies at baseline; baseline tip recorded | `<PASS / FAIL>` | `tip seq <n>, hash sha256:<…>` |
| A7 | Pre-loss inference child pid / port recorded | `<value / NOT OBSERVED + reason>` | `<pid, port>` |
| A8 | Fork work route reachable; fork home baselines taken (§4) | `<PASS / FAIL>` | `<route answer; §4 table>` |
| A9 | Operator named; sitting start recorded | `<PASS>` | `<§0>` |

Any FAIL stops the sitting under pack §5; the copy
then records the abort (§6, outcome 3) and nothing
below the failed row is filled as if it happened.

## 2. Journal markers (pack §4.1)

| Marker | Seq | Hash / id | Time (UTC) |
| --- | --- | --- | --- |
| Baseline tip | `<seq>` | `sha256:<…>` | `<time>` |
| Intent (gate ESCALATE, unrewritten) | `<seq>` | edit `<se_NNNN>` | `<journaled time>` |
| Resolution (`admit-after-review`) | `<seq>` | re-anchor checkpoint `<seq>` | `<time>` |
| Spend (`gaia_work`, `deduped: false`) | `<seq>` | `work_id: <id>` | `<time>` |
| Outcome (S-5, journaled home) | `<seq>` | outcome status: `<executed / refused + refusal text verbatim>` | `<time>` |
| Post tip (chain verified: `<True>`) | `<seq>` | `sha256:<…>` | `<time>` |

Interleaved rows journaled by other traffic during
the window, if any: `<seqs + what they were, or "none">`.

## 3. Restart-and-return observation (pack §3, Phase E)

| Check | Observed |
| --- | --- |
| Fork claimed the work | `<time / NOT OBSERVED>` |
| Inference child restarted: pid `<old>` → `<new>`, port `<old>` → `<new>` | `<time / NOT OBSERVED>` |
| Returning child serves under the locked template wrapper (`--jinja --chat-template-file …`) | `<argv evidence / NOT OBSERVED>` |
| Residency: `imagine-v13` resident again, ctx pool 4096, parallel 1 | `<time / NOT OBSERVED>` |
| Second actuation for the same intent | `none observed <— required for a completed sitting>` |
| Observation window | spend at `<time>`; window closed at `<time>` (10 min, pack §3 Phase E) |

Fork's own record for the work:
`GET /gaia/v1/work/<work_id>` — `<status + outcome, verbatim in substance>`.

## 4. Fork home state (pack §4.2)

| File | Before (lines / mtime) | After (lines / mtime) |
| --- | --- | --- |
| `home/work.jsonl` | `<…>` | `<…>` |
| `home/outcomes.jsonl` | `<…>` | `<…>` |
| `home/egress.jsonl` | `<…>` | `<…>` |
| `home/proposals.jsonl` | `<…>` | `<…>` |
| `gaia.log` | `<bytes / mtime>` | `<bytes / mtime>` |

## 5. Negative controls (pack §3, Phase F)

| Control | Command result (verbatim in substance) | Tip before | Tip after |
| --- | --- | --- | --- |
| (a) Second resolution | `<refused: … / NOT RUN + premise>` | seq `<n>` `sha256:<…>` | seq `<n>` `sha256:<…>` |
| (b) Second spend | `<deduped: true, work_id <id>, no new submission / NOT RUN — premise absent>` | seq `<n>` `sha256:<…>` | seq `<n>` `sha256:<…>` |
| (b′) Second poll-outcome | `<deduped to outcome seq <n>, no second outcome row / NOT RUN>` | seq `<n>` `sha256:<…>` | seq `<n>` `sha256:<…>` |

## 6. The label — keep exactly one paragraph

**Outcome 1 — completed:**

> **§18.3 disposition for this sitting: <the record
> states what it earns>.** One live escalation on the
> live node, driven against a loss still live at
> spend time, resolved through a journaled operator
> act, spent across the merged bridge, executed
> exactly once — the resident restarted and its
> return observed — the outcome returned and
> journaled, exactly-once proven at every leg by the
> §5 controls, chain-verified throughout. No broader
> §18.3 reading is claimed by this record; the
> honesty table moves only as this paragraph states.

**Outcome 2 — partial close:**

> **§18.3 remains NOT earned.** This sitting reached
> `<the last completed phase>`; `<the leg that did
> not occur>` was not observed inside the window and
> is not claimed. The sitting earns exactly the scope
> its §§1–5 record, and nothing here pre-claims the
> remainder.

**Outcome 3 — aborted:**

> **§18.3 remains NOT earned.** This sitting aborted
> at `<precondition / phase>` under pack §5:
> `<the observed failure>`. No resolution, spend, or
> execution was performed by this sitting beyond
> `<none / what §1–§2 record>`. The journal stands as
> found except as §2 records.

## 7. What was NOT done

- `<every standing item, filled at the sitting: no
  other intent resolved / spent / executed; no
  verdict rewritten; no policy, code, or
  configuration changed; the resident was not
  restarted by hand at any point; the loss was not
  manufactured — delete or amend only to match the
  sitting's facts, never to widen the claim>`

— End of template. A filled copy is the sitting's
record; this template itself is never filled in place.
