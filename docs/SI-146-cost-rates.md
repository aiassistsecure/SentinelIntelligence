# SI-146 — COST-RATES-1: operator-supplied rate table for gaia-cost

**Slice:** SI-146 / COST-RATES-1 (Roadmap 4, item 4)
**Module:** `si/gaia/cost.py` · **CLI:** `si gaia-cost <bundle> [--json] [--rates-file <path>]`
**Builds on:** SI-134 / COST-1 (`docs/SI-134-cost.md`)

SI-134's rollup reports what a bundle's journal recorded, in the
units the journal carries, and names monetary cost NOT RECORDED:
no journal record carries a price, and no rate existed anywhere
to price with. SI-146 adds exactly one way for a monetary figure
to appear — a rate table that **the operator supplies**. Nothing
else changes: the rollup, its measures, and its sources are
SI-134's.

## No invented defaults — the core rule

This codebase ships **no rate, no currency, and no price of any
kind**, and SI-146 adds none. A monetary figure is computed only
where *all three* of these hold:

1. an operator supplied a rate table (below);
2. the table carries a rate for that specific measure;
3. the journal actually recorded that measure's quantity.

In every other case the measure's `monetary_cost` is `null` —
never zero-filled, never estimated, never carried over from
another measure. With no rate table supplied at all, SI-134
behaviour is unchanged: money is named NOT RECORDED in every
report and no monetary figure is computed.

## The rate-table format

A JSON file, validated whole before anything is priced:

```json
{
  "currency": "USD",
  "rates": {
    "prompt_tokens": 0.000003,
    "completion_tokens": 0.000015,
    "execution_wall_time_seconds": 0.001
  }
}
```

- `currency` (required, non-empty string): the operator's own
  currency label for every rate in the table. No currency is
  assumed or defaulted; a table without one is malformed.
- `rates` (required object): measure name → rate. A rate is the
  price in `currency` units **per single recorded unit** of the
  measure — per token for the token measures, per second for
  `execution_wall_time_seconds`, per byte for
  `execution_result_bytes`, per millisecond for
  `model_latency_ms`. Choosing per-unit (rather than per-1,000
  etc.) keeps the arithmetic exactly `quantity × rate` with no
  hidden scaling; an operator who thinks in per-1,000 prices
  divides by 1,000 when writing the table.
- Rates must be finite, non-negative numbers (an explicit `0`
  supplied by the operator is a real rate and prices to `0.0`).
- No other top-level keys are accepted.

### Rateable measures

Exactly the numeric measures the journal records (SI-134's
measure table): `prompt_tokens`, `completion_tokens`,
`total_tokens`, `model_latency_ms`,
`execution_wall_time_seconds`, `execution_result_bytes`.
A rate naming any other measure is malformed and fails closed —
a typo'd measure name must never silently price nothing.

## How an operator supplies it

Following Gaia's existing config pattern (BackendConfig:
explicit argument > environment, environment injectable in
tests):

```
si gaia-cost <bundle> --rates-file /path/to/rates.json [--json]
```

or by naming the file in the environment — the variable holds a
**path**, never rates or secrets inline:

```
SI_GAIA_COST_RATES_FILE=/path/to/rates.json si gaia-cost <bundle>
```

Programmatically: `cost_bundle(bundle, rates_file=...)`,
`cost_bundle(bundle, rates={...decoded dict...})`, or
`cost_report(journal, rates=<RateTable>)`, with
`resolve_rate_table(...)` performing the argument > environment
resolution. The report records the table's `source`
(`file:<path>` or `argument`), its currency, and its rates, so a
priced report shows its working.

## Per-measure reporting — never blanket-filled

Every bucket (totals, per task, per tool) gains a
`monetary_costs` object covering every rateable measure:

```json
"monetary_costs": {
  "prompt_tokens": {"quantity": 14, "rate": 0.5,
                    "currency": "USD", "monetary_cost": 7.0},
  "completion_tokens": {"quantity": 9, "rate": null,
                        "currency": "USD", "monetary_cost": null}
}
```

- Pricing is **per measure only**. There is no total, sum, or
  blanket `monetary_cost` figure anywhere in the report.
  Measures overlap (e.g. `total_tokens` is the sum of prompt and
  completion tokens), so a combined figure built from
  independently rated measures could double-count; the report
  refuses to invent one. An operator who wants a single figure
  rates exactly the measures they intend to count.
- **Unrated measures stay null** and are named in the report:
  with a partial table, the blanket NOT RECORDED entry is
  replaced by a `monetary_cost_for_unrated_measures` entry
  listing the measures the operator supplied no rate for, and
  the top-level `rate_table` record lists `rated_measures` and
  `unrated_measures` explicitly.
- **Rated but unrecorded stays null**: a rate for a measure the
  journal did not record (quantity `null`) prices to `null`,
  not `0` — absent is not zero, the SI-134 discipline.

## Fail closed

A supplied-but-malformed table prices **nothing** and raises a
clear `RateTableError` (a `ValueError`; the CLI exits 1):
invalid JSON, an unreadable or missing file, a missing/empty
currency, a missing `rates` object, an unknown measure, an
unknown top-level key, or a string / boolean / negative /
non-finite rate. The table is resolved and validated *before*
the journal is opened, and a malformed table named by the
environment variable is never silently ignored in favour of
unpriced output.

## Honest scope

This is still accounting of **what the journal saw**, now with
operator-supplied pricing of the recorded measures — not
billing. The rates are the operator's assertion, not a price
this system looked up, verified, or endorses; the report says
where they came from. It sets no budgets and enforces no
limits. §18.3 remains NOT earned; nothing in this slice is a
real-base agency or capability claim. CPU only; no network; no
secrets (the rate table is operator configuration, and the
environment variable carries only its path).

## Usage

```
si gaia-cost <bundle> [--json] [--rates-file <path>]
```

Without `--rates-file` / `SI_GAIA_COST_RATES_FILE`, output is
SI-134's, unchanged. With one, the text output adds a
per-measure `monetary_cost[...]` line for each rated measure
and a `rate table (operator-supplied, SI-146)` line naming the
source, currency, and rates.
