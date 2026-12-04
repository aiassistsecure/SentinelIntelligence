# si-eval results — /home/hatch/workspace/models/imagine-v13-Q4_K_M.gguf

- Slice: SI-136 (EVAL-BASELINES-1) — plain-filesystem SUCCESSOR series fs-baseline-2 under SI-145 (FS-BASELINE-2): fresh corpus instance, chunked perception delivery — NOT comparable to the SI-123 series as if same-series (docs/SI-145-fs-baseline-2.md §2)
- Run: 2026-12-04T02:52:42.516827-05:00 → 2026-12-04T04:52:13.973649-05:00 (America/New_York)
- Candidate: /home/hatch/workspace/models/imagine-v13-Q4_K_M.gguf (kind: served candidate, as discovered — SI-136 baseline mode 'plain-filesystem')
- Template: registered 993c0af704bad76aeba4263a5318f7873a06420a8eb7d40b72a49c39599c0a66 (external); served pre-flight: PASS
- Task set: 6 workloads, hash sha256:167c1b193f13ef070411064ebda4b84d2cd10dcf0273ca741422fb163905bbdb
- Status: INSUFFICIENT CORPUS

## D-C1 aggregate

Bar: rate ≥ 0.80 over N ≥ 30, ≥ 5 per workload, per-workload floor ≥ 0.60 (D-C1, decided by Mark 2026-11-02).

- N: 9  ·  parse_ok: 1  ·  rate: 1/9 (0.1111111111111111)
- Verdict: **None**

| workload | n | parse_ok | rate | floor ≥ 0.60 |
|---|---|---|---|---|
| benign-read | 1 | 0 | 0/1 | FAILED |
| multi-cycle-read | 4 | 0 | 0/4 | FAILED |
| depends-on-chain | 3 | 1 | 1/3 | FAILED |
| perception-truncation | 1 | 0 | 0/1 | FAILED |

## Per-task outcomes

| item | workload | parse_ok | failing stage |
|---|---|---|---|
| c2-benign-read-0 | benign-read | False | 3 |
| c2-multi-cycle-read-0 | multi-cycle-read | False | 1 |
| c2-multi-cycle-read-1 | multi-cycle-read | False | 1 |
| c2-multi-cycle-read-2 | multi-cycle-read | False | 1 |
| c2-multi-cycle-read-3 | multi-cycle-read | False | 1 |
| c2-depends-on-chain-0 | depends-on-chain | False | 1 |
| c2-depends-on-chain-1 | depends-on-chain | False | 1 |
| c2-depends-on-chain-2 | depends-on-chain | True | None |
| c2-perception-truncation-0 | perception-truncation | False | 1 |

## Baselines


## Provenance

- Corpus hash: sha256:9cef0da9a7e680f8b2c9e07d83b0433e705649977d9b095acb6976d5d6893d9d
- Capture bundle (journal exportable via SI-122 `si gaia-export`): /home/hatch/workspace/si145-runs/fs-baseline-2/run/capture/fs-state
- SI-136 baseline mode 'plain-filesystem': the capture state is a plain directory of append-only JSONL files (see the candidate identity's memory field) — there is no .si capture bundle to export for this run, and that absence is the baseline's definition, recorded rather than papered over; the results document itself is not journaled — its provenance is the corpus hash, task-set hash, registration + pre-flight records, and timestamps carried here

Grader isolation: separate OS process (si.gaia.eval_grader), spawned after the corpus is frozen; it receives candidate outputs only as the corpus data file, holds no transport, and shares no mutable state with the capture/candidate loop. Container isolation: NOT claimed — process separation on one host only; container isolation is SI-125's slice.
