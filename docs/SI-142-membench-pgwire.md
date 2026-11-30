# SI-142 — MEMBENCH-PGWIRE: the membench journal side on the real NEDB engine

`si gaia-membench --journal-backend nedb` · implementation:
`si/gaia/membench.py` · fixture:
`si/gaia/membench_fixture.json` · tests:
`tests/test_gaia_si142_membench_pgwire.py` · measured run:
`docs/SI-142-results/` (`results.json` + `summary.md`) ·
predecessor: SI-130 (`docs/SI-130-memory-benchmark.md`,
`docs/SI-130-results/`)

## Purpose

SI-130 gave the SI journal its first published retrieval
measurement, but its journal side ran on the **embedded
sqlite backend** (`journal_backend="embedded"`), not on the
live NEDB pgwire backend the runtime dogfoods everywhere
else. SI-142 closes exactly that gap: the same fixture, the
same 40 questions, the same shared keyword ranker, the same
top-k — with the journal side's store crossed over pgwire
to a real `nedbd-v2` daemon, via the existing
`si.backends.nedb.NedbJournalBackend`. Nothing else about
the measurement changes, so any difference in outcome
would be attributable to the store transport alone.

## What was built

The minimal harness support, all in `si/gaia/membench.py`
plus one CLI flag:

- `JournalRetriever(sessions, journal_backend="embedded")`
  — the backend name is passed through to `init_bundle`;
  `"embedded"` remains the default and its behaviour is
  unchanged. Unknown names are refused by `init_bundle`
  (ValueError); there is no silent fallback.
- `run_membench(..., journal_backend="embedded")` — every
  results document now names the backend that produced it
  (`journal_backend`) and carries a
  `journal_backend_provenance` block read off the live
  backend object. For `nedb` that block records the
  transport (pgwire via psycopg2, simple-query protocol),
  host, pgwire and HTTP ports, database name, the resolved
  `nedbd-v2` binary path, the daemon's self-reported
  version, and the `nedb-engine` wheel version. A field
  that cannot be determined is recorded as null, never
  guessed — an embedded run can never be mistaken for a
  pgwire one. The run block also gains `duration_seconds`.
- `si gaia-membench --journal-backend embedded|nedb`
  (default `embedded`).

No new backend was written: the pgwire path is the repo's
existing `NedbJournalBackend` with its default autostart
(the backend spawns `nedbd-v2` on loopback on bundle-derived
ports, creates the database, and terminates the child on
close), reached through the ordinary
`init_bundle` / `open_journal` manifest dispatch.

## The measured run (2026-11-30)

Command:

```
si gaia-membench --journal-backend nedb --out docs/SI-142-results
```

Provenance, as recorded in `docs/SI-142-results/results.json`:

- backend class: `NedbJournalBackend`
- transport: pgwire (psycopg2, simple-query protocol)
- endpoint: `127.0.0.1:55687` (pgwire), HTTP port 17324 —
  the bundle-derived ports for database `si_membench_si`
- daemon: `nedbd-v2 12.15.16`, from the `nedb-engine`
  wheel 12.15.16 (the version `si/backends/nedb.py` pins
  against)
- fixture sha256:
  `sha256:392ffd9e80332d5ed37a940fb831b1cfe576f13b1a7445a708d22323755eb4c8`
  — identical to SI-130's run, as required
- wall time: 1.637 s for the whole bench (daemon autostart,
  16 session writes, 40 questions × 2 stores), recorded as
  `duration_seconds` in the results document

### Result

| system | backend | hits | n | rate |
|---|---|---|---|---|
| journal | nedb (pgwire) | 40 | 40 | 1.0000 |
| journal (SI-130) | embedded (sqlite) | 40 | 40 | 1.0000 |
| filesystem | — | 40 | 40 | 1.0000 |

Per-category rates on the pgwire journal side are 1.0000
in all four categories (single-hop 14/14, cross-session
10/10, temporal-update 8/8, distractor-resistance 8/8),
matching SI-130 exactly.

The stronger parity claim also holds, and the tests pin
it: **all 40 per-question journal outcomes — hit,
gold_in_top1, the retrieved session ids in order, and
distractor_retrieved — are identical between the pgwire
run and the embedded run.** The store transport changed;
not one retrieval did.

## Honesty

Every SI-130 label carries over, unchanged:

- **Retrieval-only.** The measurement is top-k session
  recall (does a gold fact string appear in a retrieved
  session text). It is not end-to-end QA — no model reads
  the retrieved sessions and no answer is generated or
  judged.
- **NOT LoCoMo, and NOT comparable to published LoCoMo
  figures.** The fixture is self-authored and synthetic,
  and N is small (40 questions). Published memory-benchmark
  numbers (Mem0, Zep, Letta, and others) are mutually
  contested and there is no neutral leaderboard; a rate
  from this slice must never be placed next to one of
  theirs.
- **No model is involved:** no inference, no embeddings,
  no learned ranker, no judge.
- **The ranking function is SHARED and identical for both
  systems by design** (keyword overlap, defined in
  `si.gaia.membench`); what differs is the store.
- **The journal has no native text search:** its backend
  offers exact-match find only, and this slice adds none.
  The journal retriever fetches all session records by
  exact-match kind and ranks their payloads in memory with
  the shared scorer — over pgwire exactly as over sqlite.
- **Saturation caveat.** SI-130 already saturated this
  fixture: both stores scored 1.0000 at top-3, so the
  fixture cannot discriminate between stores on retrieval
  quality. Read SI-142 for what it is — a **transport
  parity** measurement (the real NEDB engine returns
  exactly what the embedded backend returns, row for row),
  not evidence that one store retrieves better than
  another, and not a harder benchmark. A discriminating
  fixture would be a different slice.
- This says nothing about the SI-123 conformance domain.

## Re-running

```
si gaia-membench --journal-backend nedb --out docs/SI-142-results
si gaia-membench --out docs/SI-130-results   # the SI-130 configuration
```
