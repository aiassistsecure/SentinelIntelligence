# SI-156 — RESIDENCY-WATCH-1: the gaia node's residency state, from data

A small operator tool: poll the gaia node's own
`GET /gaia/v1/residency` endpoint and report what it
says — or journal the snapshot into a bundle — so that
residency state comes **from data**, not from scraping
the node's log by hand.

## 1. Why (the SI-153 stale-port pain)

The gaia node's llama-server child for a watched model
listens on an **ephemeral port** that changes on every
node restart, and model residency flaps
(`resident` → `lost{evicted}`) under box pressure.
SI-153's journal-mode confirmation rerun broke on this
repeatedly: its config named the child's port as scraped
from `~/workspace/gaia-node/gaia.log`, the node restarted,
the port moved, and attempts burned against a stale
endpoint — while the residency seat the config assumed
was not always the seat the node was holding. The lead's
gate checks had to re-derive "is v13 resident, and where"
by hand, from log lines, at every relaunch.

This tool is the data path for the first half of that
question — *what does the node itself say is resident,
right now* — and it journals the answer so the flap
history is part of the record instead of an operator's
memory. The second half — *where is the child listening*
— turns out not to be answerable from the residency
payload at all. That is §3, and it is a finding, not an
oversight.

## 2. Usage

```
si gaia-residency-watch --once http://127.0.0.1:11435 [--json] [--timeout S]
si gaia-residency-watch --journal <bundle> http://127.0.0.1:11435 [--json] [--timeout S]
```

(The module also runs standalone:
`python -m si.gaia.residency_watch ...`.)

- `--once <base_url>` polls `GET <base_url>/gaia/v1/residency`
  once and prints a report: per model — name, state, the
  node's `operator_fault` / `try_elsewhere` flags, and the
  inference endpoint **if the payload carries one**.
  Read-only: it journals nothing.
- `--journal <bundle> <base_url>` polls, then appends
  ONE experience entry of kind `residency_watch` to the
  bundle's journal. The record carries the source URL,
  the poll timestamp, the model entries verbatim, a
  `changed` flag against the previous journaled watch
  snapshot (`false` for an identical repeat — the entry
  is still journaled; it is a watch log), the transition
  list when states moved, the previous watch entry's
  seq, and `port_reported` (§3).

The poll reuses the existing
`si.gaia.live.GaiaResidencyClient` (the SI-67 live
client) and its transport — no second client exists.
The append reuses `Journal.record_experience` and the
escalation act's append pattern (SI-113): the bundle is
verified with `load_bundle`, the entry is appended, and
the manifest is re-anchored and rewritten, so the bundle
is left fully verified for its next opener. No new
collection, no schema change.

**Fail closed.** An unreachable endpoint, a non-200
response, malformed JSON, a payload with no `models`
list, or a model entry missing its `model`/`state`
fields all fail with a clear error and a non-zero exit —
and in `--journal` mode, **nothing is journaled**: the
poll is fetched and validated before the bundle is
opened for writing, and a bundle whose hash chain does
not verify is refused the same way.

## 3. The payload shape — and the port finding

Observed from the live node on this VM, 2026-12-08
(`GET http://127.0.0.1:11435/gaia/v1/residency`):

```json
{
  "models": [
    {"model": "imagine-v12", "state": "stopped",
     "operator_fault": false, "try_elsewhere": true},
    {"model": "imagine-v13", "state": "resident",
     "operator_fault": false, "try_elsewhere": false,
     "ctx_pool": 4096, "parallel": 1, "ctx_per_slot": 4096},
    {"model": "smollm2", "state": "resident",
     "operator_fault": false, "try_elsewhere": false}
  ]
}
```

Top level: one `models` list. Each entry names `model`
and `state` and carries the node's `operator_fault` /
`try_elsewhere` flags; a resident entry additionally
carries serving shape (`ctx_pool`, `parallel`,
`ctx_per_slot`).

**The finding: no entry carries an inference port or an
endpoint field — for any model, resident or not.** The
residency payload answers *what is resident*; it does
not say *where the child is listening*. So this tool
reports, for every model, `inference endpoint: not
reported by the node`, and journals `port_reported:
false`. It never invents a port, never scrapes the
node's log, and never guesses one from a range. The
report does look for the endpoint field names a future
payload might grow (`inference_endpoint`,
`inference_url`, `endpoint`, `url`, `inference_port`,
`port`, `listen` — `ENDPOINT_FIELDS` in
`si/gaia/residency_watch.py`) and would surface such a
value **verbatim**; until the node reports one, the
absence is the honest answer, and any consumer that
needs the child's port still has to get it from the
node's own supervision record — now knowing, from data,
that the residency endpoint is not that source.

## 4. What this tool does NOT do

- It does not restart the node, and does not start,
  stop, evict, or load any model. Residency is observed,
  never changed.
- It does not discover ports the node does not report
  (see §3) — no log scraping, no port scanning, no
  guessing.
- It is not a daemon and takes no schedule: one command
  is one poll. A watch *cadence* is the operator's cron,
  not this tool.
- It does not fold the queue, price intents, or touch
  any journal content beyond its own appended entry
  (plus the manifest re-anchor that entry requires,
  the standing pattern for journaling acts).

## 5. Tests

`tests/test_gaia_si156_residency_watch.py` exercises the
tool against a fake residency HTTP server (stdlib
`http.server` in a thread) serving recorded-shape
payloads in the §3 shape — **no live node is required
for the tests, and none is touched**: the `--once`
report in text and JSON (including the not-reported
port line), a payload variant that *does* carry an
endpoint field (surfaced verbatim), `--journal` append
with the chain verified through the existing read path,
changed/unchanged marking across repeat and mutated
payloads, and the fail-closed cases (unreachable,
malformed JSON, missing `models`, missing per-entry
fields) each proven to journal nothing. Fixture bundles
are built through the real machinery (`init_bundle` +
the tiny seed), as in the SI-131/SI-134 suites.

## 6. Honesty

§18.3 NOT earned. This slice claims one narrow thing: a
poll of the node's own residency endpoint, reported as
reported, with the port absence stated rather than
papered over. It measures no conformance, moves no
D-C1 number, and its live-node observation (§3) is a
single dated reading of the payload shape, labelled as
such.
