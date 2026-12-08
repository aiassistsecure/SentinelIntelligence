# SI-155 — EVAL-TELEMETRY-ROLLUP: one provenance table over every eval run

**Status:** implemented. §18.3 is **not** earned by this
slice — a rollup of past measurements is measurement
packaging, not an unlock.

## 1. Purpose

The candidate has been measured under D-C1 in several
distinct series, and each run left its record in its
own directory, in its own shape:

| series directory | series | state of the record |
|---|---|---|
| `~/workspace/si123-live` | journal (SI-123) | complete — 21/30, BELOW THRESHOLD |
| `~/workspace/si136-runs/frozen` | frozen-base (SI-136) | complete — 0/30, BELOW THRESHOLD |
| `~/workspace/si145-runs/fs-baseline-2` | fs-baseline-2 (SI-145) | complete — INSUFFICIENT CORPUS, N=9 |
| `~/workspace/si149-runs/fs-baseline-2-guarded` | fs-baseline-2, guarded instance (SI-149) | complete — INSUFFICIENT CORPUS, N=16 |
| `~/workspace/si153-runs/journal-rerun` | journal rerun (SI-153) | in progress/paused — capture log only |
| `~/workspace/si154-runs/journal-chunked-1` | journal-chunked-1 (SI-154) | in flight — capture log only |

`si gaia-eval-rollup` folds those artifacts into one
provenance table — one row per run — so the whole
measurement history reads at a glance, with every
number carried verbatim from that run's own
artifacts. It is a reading tool over records that
already exist; it measures nothing new.

```
si gaia-eval-rollup [--runs-dir DIR ...] [--json]
```

With no `--runs-dir`, the six directories above are
read. `--runs-dir` is repeatable and replaces the
default set (tests point it at fixtures). The module
is `si/gaia/eval_rollup.py`; it is also importable
(`build_rollup`, `render_text`).

## 2. Row schema

Each row carries exactly these fields (JSON names;
`null` means *not recorded* — see §3):

| field | source |
|---|---|
| `series` | the run's own artifacts (§4) |
| `source` | the series directory as passed |
| `run_dir` | the resolved artifact directory (`<series>/run` when present) |
| `row_status` | `COMPLETE` / `INCOMPLETE` / `MISSING` (rollup-assigned, §3) |
| `missing_reason` | for MISSING rows, why |
| `slice` | `results.json` → `slice`, verbatim |
| `status` | `results.json` → `status`, verbatim (e.g. `scored`, `INSUFFICIENT CORPUS`) |
| `verdict` | `results.json` → `dc1.verdict`, verbatim (may be recorded as `null` by the run itself) |
| `n`, `parse_ok` | `results.json` → `dc1.n`, `dc1.parse_ok` |
| `rate` | `results.json` → `dc1.rate` (`{fraction, decimal}`), verbatim |
| `per_workload` | `results.json` → `dc1.per_workload`, reduced to each workload's recorded `{n, parse_ok}` |
| `task_set_hash` | `results.json` → `harness.task_set.task_set_hash` |
| `corpus_hash` | `results.json` → `provenance.corpus_hash` (fallback: the embedded grader fingerprint's) |
| `si_commit` | `results.json` → `grader_record_fingerprint.si_commit` |
| `captures` | counted from `capture-log.json` (§5) |
| `comparability` | the series' own label (§6) |
| `repeat_index` | for a repeated run (SI-150), the repeat's own index; `null` otherwise |

## 3. The hard rules, and where each is enforced

- **No pooling, ever.** `build_rollup` builds rows
  independently and the report document has exactly
  four top-level keys (`record`, `slice`,
  `no_pooling`, `rows`) — there is no code path that
  adds, averages, or otherwise combines figures
  across rows. This is SI-150's repeat rule applied
  to series: each repeat of a repeated run is its
  own row (resolved from `repeat-summary.json`, one
  row per entry in its `repeats` list, read from
  that repeat's own `results.json`), and no combined
  N or pooled rate appears anywhere. A test pins
  this: a two-repeat fixture whose pooled figure
  would be 39/60 asserts that no row and no rendered
  line carries it, and that no `total` / `combined` /
  `pooled` / `aggregate` key exists anywhere in the
  document.
- **Missing is a row.** `_rows_for_dir` returns a
  MISSING row — with `missing_reason` — when the
  directory does not exist, when it holds no `run/`
  subdirectory and no artifacts, when its
  `results.json` is unreadable, or when it holds no
  recognizable artifact at all. Nothing is silently
  skipped, and a MISSING row is not a failure of the
  tool: `execute` returns 0 (the rollup is a report,
  not a gate).
- **Incomplete is not a result.** A run directory
  with a `capture-log.json` but no `results.json`
  yields an INCOMPLETE row: capture counts only.
  `n`, `parse_ok`, `rate`, `verdict`, and the hashes
  stay `null` — an in-flight or paused run (SI-153,
  SI-154) is never graded by being read.
- **Numbers come only from the artifacts.** Every
  graded field is copied from the run's own
  `results.json`; capture counts are counted from
  the run's own `capture-log.json` entries. A field
  the artifacts do not record stays `null` in JSON
  and renders as `not recorded` in text. Nothing is
  derived: the rollup never recomputes a rate from
  `parse_ok`/`n`, never reconstructs a corpus hash
  from `corpus.json` (which records no hash), and
  never treats an absent `rate_guard_halts` key as
  zero halts (see §5).

## 4. Series identity

Identity is resolved from the run's own artifacts, in
this order (`_series_identity`):

1. `candidate.mode == "frozen-base"` → `frozen-base`.
2. The recorded series name — `candidate.series`,
   else `provenance.series.name`. For
   `fs-baseline-2`, the identity is refined to
   `fs-baseline-2-guarded` when the instance's own
   artifacts name it the guarded instance: its
   `series-manifest.json` slice/instance note says
   so, or its `config.json` arms the SI-148 rate
   guard (`candidate.rate_guard: true`). The SI-149
   directory satisfies both signals.
3. `candidate.mode == "plain-filesystem"` (the
   SI-136 shape, which recorded no series name) →
   `plain-filesystem`.
4. For a run with no results yet, the series-level
   `config.json`: a recorded `candidate.series`, else
   `candidate.chunked_delivery: true` →
   `journal-chunked-1` (the series name is
   `si.gaia.eval_harness.SERIES_JOURNAL_CHUNKED`),
   else the config's mode.
5. Otherwise → `journal` (the SI-123 path records no
   mode and no series name; journal is its recorded
   default).

## 5. Capture counts

Counted from `capture-log.json`'s `entries` by their
recorded `outcome`: `captured`, `transport-failed`,
`duplicate-capture`, and any other outcome under its
own name. Guard halts are counted from the log's
top-level `rate_guard_halts` list — the only place
SI-152 persists them. When that key is absent the
halt count is **not recorded**: logs written before
SI-152 do not carry the key at all, and even the
current writer only writes the key when the list is
non-empty, so absence never proves zero. (For the
SI-149 guarded instance, the run's own record —
`docs/SI-149-fs-baseline-2-record.md` §6 — states the
guard never fired; the rollup reports the artifact
state, `not recorded`, and the record doc remains
the source for the stronger statement.)

## 6. Comparability labels

Each label is the series' own, from its own
doc/record — quoted, or carried verbatim in spirit,
never softened. Where a run's results document itself
records a statement (`provenance.series.
comparability`), that artifact text is used verbatim
and wins over the table below — except for the
guarded instance, whose own instance label is more
specific than the series text its results carry.

| series | label (as rendered) | source |
|---|---|---|
| journal | the reference series — this row is the SI-123 journal series (the original SI-123 sitting or a same-series rerun of its configuration), the D-C1 measurement every other series' comparability label is stated against | `docs/SI-123-eval-harness.md`; `docs/SI-136-baselines.md` §3 (journal is the comparison's anchor column) |
| frozen-base | SI-123's own frozen-base baseline (the SI-123 §5 definition, run by SI-136): same task set and same frozen grader as the reference series, differing only in the candidate serving — a baseline of the SI-123 measurement, not a separate series | `docs/SI-136-baselines.md` §1, §3 (presented side by side with the journal candidate) |
| plain-filesystem | the SI-123 series' plain-filesystem baseline: no score was ever measured for it — capture was blocked and the comparison carries it as NOT MEASURED | `docs/SI-136-baselines.md` §2–§4 |
| fs-baseline-2 | NOT comparable to the SI-123 series as if same-series: the task set and grader are identical, but the candidate's delivery differs (chunked, multi-turn) and the corpus instance and budgets are this series' own | the run's own `provenance.series.comparability`; `docs/SI-145-fs-baseline-2.md` §2 |
| fs-baseline-2-guarded | NOT comparable to the SI-123 series; comparable to the SI-145 fs-baseline-2 instance only with the guard difference named — this instance is the same series with the SI-148 rate guard armed | SI-149 `series-manifest.json` instance note; `docs/SI-149-fs-baseline-2-record.md` |
| journal-chunked-1 | NOT comparable to the SI-123 series as if same-series: the task set, perception assembly and grader are identical, but the candidate's delivery differs (chunked, multi-turn — SI-145's mechanism carried into the journal path by SI-154) and the corpus instance and budgets are this series' own | `si.gaia.eval_harness.JOURNAL_CHUNKED_COMPARABILITY`; `docs/SI-154-journal-chunked.md` §2 |

A series this rollup does not know gets no label:
`not recorded — this rollup carries no comparability
label for this series, and none is claimed`.

## 7. What the tool does NOT do

- **No grading.** It never runs the grader, never
  scores a corpus, never applies the D-C1 bar. The
  verdicts it prints are the runs' own recorded
  verdicts.
- **No pooling.** No combined N, no pooled or
  averaged rate, no cross-row arithmetic (§3).
- **No writes.** It opens artifact files read-only
  and prints to stdout. It writes nothing to any run
  directory, journal, or bundle, and creates no
  files.
- **No capture, no serving, no inference.** It never
  contacts a candidate or a node; an in-flight run's
  directory is read as it stands, mid-capture or
  not.
- **No §18.3 claim.** §18.3 is NOT earned — this
  slice packages measurements that already exist;
  it adds no measurement and unlocks nothing.
