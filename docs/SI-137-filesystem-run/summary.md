# si-eval results — /home/hatch/workspace/models/imagine-v13-Q4_K_M.gguf

- Slice: SI-136 (EVAL-BASELINES-1) — plain-filesystem completion run under SI-137 (FS-BASELINE-RUN): dedicated self-spawned trained-template serving
- Run: 2026-11-30T02:19:00-05:00 → 2026-11-30T03:16:05.881361-05:00 (America/New_York)
- Candidate: /home/hatch/workspace/models/imagine-v13-Q4_K_M.gguf (kind: served candidate, as discovered — SI-136 baseline mode 'plain-filesystem', SI-137 dedicated-serving completion run)
- Template: registered 993c0af704bad76aeba4263a5318f7873a06420aeb7d40b72a49c39599c0a66 (external); served pre-flight: PASS
- Task set: 6 workloads, hash sha256:167c1b193f13ef070411064ebda4b84d2cd10dcf0273ca741422fb163905bbdb
- Status: INSUFFICIENT CORPUS

## D-C1 aggregate

Bar: rate ≥ 0.80 over N ≥ 30, ≥ 5 per workload, per-workload floor ≥ 0.60 (D-C1, decided by Mark 2026-11-02).

- N: 0  ·  parse_ok: 0  ·  rate: 0/0 (None)
- Verdict: **None**

| workload | n | parse_ok | rate | floor ≥ 0.60 |
|---|---|---|---|---|

## Per-task outcomes

| item | workload | parse_ok | failing stage |
|---|---|---|---|

## Baselines


## Provenance

- Corpus hash: sha256:518fe0f8f5549bf15ac48c458d6b8ccae58a1ed89279a6fcc0433a2d4dd6d55c
- Capture bundle (journal exportable via SI-122 `si gaia-export`): /home/hatch/workspace/si137-runs/fs/run/capture/fs-state
- SI-136 baseline mode 'plain-filesystem': the capture state is a plain directory of append-only JSONL files (see the candidate identity's memory field) — there is no .si capture bundle to export for this run, and that absence is the baseline's definition, recorded rather than papered over; the results document itself is not journaled — its provenance is the corpus hash, task-set hash, registration + pre-flight records, and timestamps carried here

Grader isolation: separate OS process (si.gaia.eval_grader), spawned after the corpus is frozen; it receives candidate outputs only as the corpus data file, holds no transport, and shares no mutable state with the capture/candidate loop. Container isolation: NOT claimed — process separation on one host only; container isolation is SI-125's slice.
