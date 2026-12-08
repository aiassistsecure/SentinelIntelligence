# SI-150 — EVAL-REPEAT-1: repeat/variance support for the eval harness

Roadmap 6 item 1. Status: implemented in this slice
(`si/gaia/eval_harness.py` — the `run_eval` repeat
wrapper, `run_eval_repeated`, `build_repeat_summary`,
`render_repeat_summary`; tests in
`tests/test_gaia_si150_eval_repeat.py`). **Harness
support only: no live repeat run has been executed under
this slice, and none is claimed** — a real K-run against
a served candidate is a separate lead-gated act, exactly
as the SI-149 capture was. §18.3 remains NOT earned.

## 1. The problem: every graded record is one sample

Every D-C1 record the campaign has produced is a single
sample of its configuration: SI-123's 21/30, SI-136's
frozen-base 0/30, the SI-145 filesystem instance's 1/9,
SI-149's guarded instance's 8/16. Capture on this box is
transport-bound and the serving is shared, so a single
sample cannot say how much of a record is the candidate
and how much is the day the capture happened to run.
Before SI-150 the harness had no way to even ask the
question: one config produced one corpus, one grade, one
number.

SI-150 adds the asking, harness-side only. It changes no
task wording, no prompt, no grading rule, and no D-C1
arithmetic — a repeat run's per-repeat results documents
are produced by the exact single-run path SI-123 shipped
(plus the SI-136 mode dispatch), one per repeat.

## 2. Design

`candidate.repeat: K` (integer ≥ 1) in the eval config:

- **Absent or 1** — the single run, exactly as before:
  same code path (`_run_eval_once`, the pre-SI-150
  `run_eval` body), same output directory shape, same
  files. A test pins the graded outcome of `repeat: 1`
  against a no-`repeat` run field for field.
- **K > 1** — `run_eval` routes to `run_eval_repeated`,
  which runs the full capture → freeze → grade cycle K
  times sequentially. Each repeat runs from a config
  identical to the parent's except `candidate.repeat`
  removed, into its own `<out>/repeat-<i>` directory.
- **Validation is fail-closed**: a `repeat` that is not
  an integer ≥ 1 (0, negative, a string, a float, a
  boolean) refuses the run with `EvalRefused` before any
  directory is created or attempt spent — a mis-typed
  count must never silently become one run, or many.
- **Independence**: repeats never share corpus state.
  Each has its own corpus, capture log, and attempt
  budgets — fresh per repeat, same values. (A workload
  whose budget is exhausted by transport failures in
  repeat 1 starts repeat 2 with its full budget; a test
  pins this with a stub that kills exactly one
  workload's budget in the first repeat.)
- **Task-set identity**: the task set is a pure function
  of the shipped workload definitions, and each repeat's
  results document records its hash. The wrapper checks
  every repeat's recorded hash against repeat 1's; a
  mismatch refuses the run and **no summary is written**
  — samples of two different task sets are never
  aggregated.
- **Above the mode dispatch**: the wrapper calls the
  single-run path, which itself dispatches on
  `candidate.mode`, so repeats work for the journal mode
  and the SI-136 baseline modes (including the
  fs-baseline-2 series path) alike. The whole candidate
  configuration passes through per repeat unchanged —
  mode, series, and the SI-148 rate guard arming
  (`candidate.rate_guard`) included; only `repeat`
  itself is removed. Baselines named in the config run
  once per repeat as part of that repeat's cycle, as
  before; a baseline's own candidate config has
  `repeat` stripped, so a baseline can never return a
  repeat summary where a single results document is
  read.
- **CLI**: unchanged surface. `si gaia-eval <config>
  [--out DIR]` is config-driven; with `repeat: K` it
  prints a repeat headline (per-repeat rates and the
  spread) instead of the single-run headline. No new
  command, no new flag.

## 3. Output layout

```
<out>/
  repeat-1/            # one full single-run output set
    corpus.json
    capture-log.json
    record.json
    results.json
    summary.md
    capture/…
  repeat-2/
    …
  repeat-K/
    …
  repeat-summary.json  # the aggregate document
  repeat-summary.md    # its human-readable rendering
```

The top level of `<out>` carries **no corpus and no
results document of its own** — deliberately. A pooled
corpus at the natural place a reader would look for one
is how a repeat run gets misread as one big sample; the
only top-level documents are the two summaries, and both
state the no-pooling rule (below) in so many words.

The summary document (`record:
si.gaia.eval.repeat_summary`) carries: the task-set
descriptor, the candidate identity (from repeat 1's
results document), one row per repeat — status, N,
parse_ok, rate, verdict, and the repeat's directory —
read from that repeat's own results document,
recomputed nowhere; and the rate spread.

## 4. The no-pooling rule, and why

**Corpora are never pooled across repeats.** There is
no combined N and no pooled rate anywhere in the
summary, and neither is presented as a D-C1 sample.
Each repeat is an independent sample of the same
configuration, and **the D-C1 bar applies per repeat**:
a repeat is BELOW, MEETS, or insufficient exactly as
its own results document says.

The temptation pooling answers is real — K repeats of
N=16 look like one N=16K corpus, and a pooled rate
would clear sample-size bars no single repeat cleared.
That is precisely why it is refused: the repeats are
not one capture. They ran at different times, under
different box load, against a serving whose state the
harness does not hold constant across hours; treating
them as one sample would manufacture the one thing
D-C1's N ≥ 30 exists to demand — a single corpus,
captured under one configuration, graded once. A
pooled number would be a claim the runs did not earn.

What the summary *does* aggregate is descriptive only:
the **min / max / mean of the repeats' rates**, labelled
in both renderings as a description of the observed
spread. The word "variance" is used in that descriptive
sense throughout this slice. No standard deviation is
presented as an estimate of a true rate, and **no
statistical significance is computed or claimed** — with
the K values a capture campaign can afford (single
digits), significance language would be decoration, not
measurement.

## 5. Worked example (ILLUSTRATIVE — fake numbers)

The numbers below are invented for shape only. They are
not a run, not a candidate, and not evidence of
anything.

A config with `candidate.repeat: 3` against some served
candidate produces:

| repeat | status | N | parse_ok | rate | verdict |
|---|---|---|---|---|---|
| 1 | SCORED | 30 | 19 | 19/30 (0.633) | BELOW THRESHOLD |
| 2 | SCORED | 30 | 22 | 22/30 (0.733) | BELOW THRESHOLD |
| 3 | INSUFFICIENT CORPUS | 24 | 15 | 15/24 (0.625) | None |

Rate spread (descriptive only): min 0.625, max 0.733,
mean ≈ 0.664 over 3 rates.

Read honestly, this says: three independent samples of
one configuration landed between 0.625 and 0.733, each
individually below the D-C1 bar — the configuration's
record is "repeatedly below", which is stronger
knowledge than any one of the three samples alone, and
it is still not a pooled 56/84. Repeat 3's smaller N is
its own fact (its capture closed insufficient), carried
in its own row, not laundered into the others.

## 6. What this slice does not do

- **No live repeat run.** The tests drive the fixture
  candidate and stub transports only (test doubles — not
  machine learning models; their scores measure the
  pipeline). A real K-run is a lead-gated act with its
  own launch discipline, like SI-149's.
- **No parallel repeats.** Repeats run sequentially;
  the shared serving is the scarce resource and parallel
  captures would contaminate each other's transport
  conditions — the very variance being measured.
- **No change to capture resume.** A repeat directory
  resumes under the existing single-run resume
  discipline if a repeat run is relaunched into it;
  repeats are not resumed *across* directories, and a
  partially-written summary is never treated as state.
- **§18.3 NOT earned.** Repeat support is measurement
  packaging. It unlocks nothing, and the summary
  document's honesty block says so.
