"""Gaia RESIDENCY-WATCH-1: the gaia node's residency state,
from data (SI-156; Roadmap 7, slice 2).

The gaia node's llama-server child for a watched model
listens on an **ephemeral port** that changes on every node
restart, and model residency flaps (``resident`` ->
``lost{evicted}``) under box pressure. Eval runs felt this
directly: SI-153's journal-mode rerun repeatedly broke
because its config pointed at a stale port that had been
discovered by scraping ``~/workspace/gaia-node/gaia.log``
by hand, and the seat it named was not always the seat the
node was actually holding. This tool makes the node's
residency state available **from data** — one poll of the
node's own ``GET /gaia/v1/residency`` endpoint — in two
modes:

- ``--once <residency_base_url>``: poll once and print a
  report (human text, or ``--json``): per model — name,
  state, and the inference endpoint **if the residency
  payload carries one**.
- ``--journal <bundle> <residency_base_url>``: poll, then
  append ONE ``residency_watch`` experience entry to the
  bundle's journal recording the snapshot (models, states,
  timestamp, source URL), through the existing journal
  machinery and the escalation-act append pattern (verify
  the bundle, append, re-anchor the manifest). The entry
  marks ``changed`` against the previous journaled watch
  snapshot: ``false`` when nothing changed, ``true`` with
  the transition list when states differ.

**The port finding, stated plainly:** the residency
payload, as served by the live node on 2026-12-08, is
``{"models": [{"model", "state", "operator_fault",
"try_elsewhere", ...}]}`` — resident entries additionally
carry serving shape (``ctx_pool``, ``parallel``,
``ctx_per_slot``). **It carries no inference port and no
endpoint field for any model.** So this tool reports, for
every model, ``inference endpoint: not reported by the
node`` — it never invents a port, never scrapes the node's
log, and never guesses. If a future node payload grows an
endpoint field, the report surfaces it verbatim (the field
names it looks for are listed in
:data:`ENDPOINT_FIELDS`); until then, the absence is the
finding, and it is recorded in the journal entry too
(``port_reported: false``).

Fail closed: an unreachable endpoint, a non-200 response,
a malformed payload, or a payload entry missing its
``model``/``state`` fields raises before anything is
printed as a report or journaled — in ``--journal`` mode a
failed poll journals **nothing**, and a bundle whose hash
chain does not verify is refused the same way.

What this tool does **not** do: it does not restart the
node, does not change residency, does not start or stop
any model, and does not discover ports the node does not
report. It reads one endpoint and, in ``--journal`` mode,
appends one journal entry. The poll reuses the existing
:class:`si.gaia.live.GaiaResidencyClient` (the SI-67 live
client) and its transport; the append reuses
:meth:`si.journal.Journal.record_experience` and the
``load_bundle`` / re-anchor pattern of the escalation CLI
(SI-113). No new collection, no schema change.

Usage (also wired into the main CLI as
``si gaia-residency-watch``)::

    si gaia-residency-watch --once http://127.0.0.1:11435 [--json]
    si gaia-residency-watch --journal <bundle> http://127.0.0.1:11435 [--json]

CPU only; stdlib only; no secrets. §18.3 NOT earned — see
``docs/SI-156-residency-watch.md``.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone

#: Scope label printed with every command's output.
WATCH_LABEL: str = (
    "residency watch (SI-156/RESIDENCY-WATCH-1): the gaia "
    "node's residency state from its own /gaia/v1/residency "
    "payload — models and states as reported; the payload "
    "carries no inference port, so no port is reported or "
    "invented")

#: The journal experience kind this tool appends. Follows
#: the existing kind conventions (cf. "hearth_residency",
#: "gaia_leash", "operator_act").
WATCH_RECORD_KIND: str = "residency_watch"

#: Payload field names that would carry a model's
#: inference endpoint if the node ever reported one. The
#: live payload carries none of them (2026-12-08); the
#: report looks for exactly these and surfaces a value
#: verbatim when present — it never constructs one.
ENDPOINT_FIELDS: tuple = (
    "inference_endpoint",
    "inference_url",
    "endpoint",
    "url",
    "inference_port",
    "port",
    "listen",
)


class ResidencyWatchError(ValueError):
    """A residency poll or payload failed validation, or a
    bundle refused the append. Raised before anything is
    reported or journaled — fail closed."""


def _utcnow() -> str:
    return datetime.now(timezone.utc).isoformat().replace(
        "+00:00", "Z")


# ---------------------------------------------------------------------------
# The poll: one validated snapshot from the node's own payload
# ---------------------------------------------------------------------------

def fetch_snapshot(base_url: str, *, timeout_s: float = 10.0,
                   transport=None) -> dict:
    """Poll ``GET <base_url>/gaia/v1/residency`` once, via
    the existing :class:`si.gaia.live.GaiaResidencyClient`,
    and return a validated snapshot::

        {"source_url": <the exact URL polled>,
         "polled_at": <UTC ISO Z>,
         "models": [<the node's model entries, verbatim>]}

    Every failure — unreachable endpoint, non-200,
    malformed JSON, a payload with no ``models`` list, or
    an entry missing its ``model``/``state`` fields —
    raises :class:`ResidencyWatchError`. Nothing is
    returned partially: a snapshot exists whole or not at
    all."""
    from si.gaia.live import RESIDENCY_PATH, GaiaResidencyClient

    base = (base_url or "").rstrip("/")
    if not base:
        raise ResidencyWatchError(
            "a residency base URL is required (e.g. "
            "http://127.0.0.1:11435)")
    client = GaiaResidencyClient(
        base, transport=transport, timeout_s=timeout_s)
    try:
        entries = client.poll_models()
    except Exception as e:
        raise ResidencyWatchError(
            f"residency poll failed — GET {base}"
            f"{RESIDENCY_PATH}: {type(e).__name__}: {e}"
        ) from e
    models = []
    for entry in entries:
        if not isinstance(entry, dict):
            raise ResidencyWatchError(
                f"residency payload from {base}{RESIDENCY_PATH} "
                f"carries a non-object model entry: {entry!r} — "
                f"refusing to report or journal it")
        model = entry.get("model")
        state = entry.get("state")
        if not isinstance(model, str) or not model.strip():
            raise ResidencyWatchError(
                f"residency payload entry is missing its "
                f"'model' field: {entry!r} — refusing to "
                f"report or journal it")
        if not isinstance(state, str) or not state.strip():
            raise ResidencyWatchError(
                f"residency payload entry for model "
                f"{model!r} is missing its 'state' field: "
                f"{entry!r} — refusing to report or journal it")
        models.append(dict(entry))
    return {
        "source_url": base + RESIDENCY_PATH,
        "polled_at": _utcnow(),
        "models": models,
    }


def _endpoint_of(entry: dict):
    """The inference endpoint the payload reports for one
    model entry, verbatim, or ``None`` when it reports
    none. Looks only at :data:`ENDPOINT_FIELDS`; a bare
    port number is returned as reported (never dressed up
    into a URL)."""
    for field in ENDPOINT_FIELDS:
        value = entry.get(field)
        if value is not None and value != "":
            return value
    return None


def snapshot_report(snapshot: dict) -> dict:
    """The ``--once`` report over one validated snapshot:
    per model — name, state, the node's own flags, and the
    inference endpoint **as reported** (``None`` + the
    not-reported label when the payload carries none, as
    the live payload does)."""
    models = []
    for entry in snapshot["models"]:
        endpoint = _endpoint_of(entry)
        models.append({
            "model": entry["model"],
            "state": entry["state"],
            "operator_fault": entry.get("operator_fault"),
            "try_elsewhere": entry.get("try_elsewhere"),
            "inference_endpoint": endpoint,
            "endpoint_reported": endpoint is not None,
            "reported": dict(entry),
        })
    return {
        "label": WATCH_LABEL,
        "source_url": snapshot["source_url"],
        "polled_at": snapshot["polled_at"],
        "port_reported": any(m["endpoint_reported"]
                             for m in models),
        "models": models,
    }


def once_report(base_url: str, *, timeout_s: float = 10.0,
                transport=None) -> dict:
    """Poll once and build the report. Read-only: journals
    nothing, starts nothing, changes nothing."""
    return snapshot_report(fetch_snapshot(
        base_url, timeout_s=timeout_s, transport=transport))


# ---------------------------------------------------------------------------
# Change detection against the previous journaled snapshot
# ---------------------------------------------------------------------------

def _state_map(models: list) -> dict:
    return {entry["model"]: entry["state"] for entry in models}


def _fingerprint(models: list) -> list:
    """The canonical snapshot for change detection: every
    model entry verbatim, sorted by model name. Any field
    change — state or serving shape — is a change."""
    return sorted((dict(entry) for entry in models),
                  key=lambda e: e["model"])


def diff_snapshots(previous_models, current_models: list) -> dict:
    """``{"changed", "transitions"}`` of the current
    snapshot against the previous journaled one (``None``
    when no watch entry exists yet: everything is new, and
    ``changed`` is True with one transition per model).

    A transition names the model and its state movement
    (``from_state`` is ``None`` for a model the previous
    snapshot did not name; ``to_state`` is ``None`` for one
    the current snapshot no longer names). ``changed`` is
    True whenever the snapshots differ in ANY recorded
    field, so a serving-shape change with no state movement
    still marks ``changed`` — with an empty transition list,
    which the record states as-is."""
    current_fp = _fingerprint(current_models)
    if previous_models is None:
        transitions = [
            {"model": entry["model"], "from_state": None,
             "to_state": entry["state"]}
            for entry in current_fp]
        return {"changed": True, "transitions": transitions}
    previous_fp = _fingerprint(previous_models)
    before = _state_map(previous_fp)
    after = _state_map(current_fp)
    transitions = []
    for model in sorted(set(before) | set(after)):
        if before.get(model) != after.get(model):
            transitions.append({
                "model": model,
                "from_state": before.get(model),
                "to_state": after.get(model),
            })
    return {"changed": current_fp != previous_fp,
            "transitions": transitions}


def last_watch_entry(journal):
    """The most recent ``residency_watch`` entry in an open
    journal as ``{"record", "seq"}``, or ``None`` when the
    journal carries none."""
    rows = journal.backend.find(
        "experiences", filter={"kind": WATCH_RECORD_KIND},
        sort="-seq", limit=1)
    if not rows:
        return None
    return {"record": rows[0].get("record") or {},
            "seq": rows[0].get("seq")}


# ---------------------------------------------------------------------------
# --journal: fold-and-append through the existing machinery
# ---------------------------------------------------------------------------

def journal_snapshot(bundle_dir: str, base_url: str, *,
                     timeout_s: float = 10.0,
                     transport=None) -> dict:
    """Poll the node and append ONE ``residency_watch``
    entry to ``bundle_dir``'s journal.

    Order is the fail-closed discipline: the poll is
    fetched and validated FIRST (a failed poll journals
    nothing and never opens the bundle for writing); the
    previous watch snapshot is then read through the
    chain-verified read path; the append itself follows
    the escalation-act pattern — ``load_bundle`` (full
    bundle verification), ``record_experience``, then the
    manifest is re-anchored and rewritten so the bundle is
    left fully verified for its next opener.

    Returns the journaled record plus ``seq`` / ``row_id``
    read back from the journal."""
    snapshot = fetch_snapshot(
        base_url, timeout_s=timeout_s, transport=transport)
    report = snapshot_report(snapshot)

    from si.journal import open_journal
    journal = open_journal(bundle_dir)
    try:
        if not journal.verify_chain():
            raise ResidencyWatchError(
                "journal hash chain does not verify: "
                "refusing to journal a residency snapshot "
                "into an unverified journal (fail closed)")
        previous_entry = last_watch_entry(journal)
    finally:
        journal.close()
    previous = previous_entry["record"] \
        if previous_entry is not None else None
    previous_models = previous.get("models") \
        if previous is not None else None
    previous_seq = previous_entry["seq"] \
        if previous_entry is not None else None
    diff = diff_snapshots(previous_models, snapshot["models"])

    from si.bundle import (
        _anchor_checkpoint, _write_manifest, load_bundle)
    manifest = load_bundle(bundle_dir)
    journal = open_journal(bundle_dir, manifest)
    try:
        record = {
            "kind": WATCH_RECORD_KIND,
            "source_url": snapshot["source_url"],
            "polled_at": snapshot["polled_at"],
            "models": snapshot["models"],
            "changed": diff["changed"],
            "transitions": diff["transitions"],
            "previous_watch_seq": previous_seq,
            "port_reported": report["port_reported"],
            "label": WATCH_LABEL,
        }
        row_id = journal.record_experience(
            WATCH_RECORD_KIND, record, "")
        rows = journal.backend.find(
            "experiences", filter={"kind": WATCH_RECORD_KIND},
            sort="-seq", limit=1)
        seq = rows[0]["seq"] if rows else journal.tip()[0]
        updated = _anchor_checkpoint(
            journal, manifest, manifest["head"],
            note=f"gaia residency watch (SI-156): snapshot "
                 f"from {snapshot['source_url']} — "
                 f"{len(snapshot['models'])} model(s), "
                 f"changed={diff['changed']}")
        _write_manifest(bundle_dir, updated)
    finally:
        journal.close()
    return {**record, "seq": seq, "row_id": row_id,
            "bundle": bundle_dir}


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------

def render_text(report: dict) -> str:
    lines = [
        f"source: {report['source_url']}",
        f"polled_at: {report['polled_at']}",
        "models (as reported by the node):",
    ]
    for model in report["models"]:
        endpoint = model["inference_endpoint"]
        endpoint_text = (
            str(endpoint) if model["endpoint_reported"]
            else "not reported by the node")
        lines.append(
            f"  {model['model']}: state={model['state']} "
            f"operator_fault={model['operator_fault']} "
            f"try_elsewhere={model['try_elsewhere']}")
        lines.append(
            f"    inference endpoint: {endpoint_text}")
    if not report["port_reported"]:
        lines.append(
            "inference ports: NOT REPORTED — the residency "
            "payload carries no port or endpoint field for "
            "any model; no port is invented here (see "
            "docs/SI-156-residency-watch.md)")
    return "\n".join(lines)


def render_journal_text(result: dict) -> str:
    lines = [
        f"bundle: {result['bundle']}",
        f"journaled: seq={result['seq']} "
        f"kind={WATCH_RECORD_KIND} "
        f"changed={result['changed']}",
        f"source: {result['source_url']}",
        f"polled_at: {result['polled_at']}",
        "models (as reported by the node):",
    ]
    for entry in result["models"]:
        lines.append(
            f"  {entry['model']}: state={entry['state']}")
    if result["transitions"]:
        lines.append("transitions vs the previous journaled "
                     "snapshot:")
        for transition in result["transitions"]:
            lines.append(
                f"  {transition['model']}: "
                f"{transition['from_state']} -> "
                f"{transition['to_state']}")
    elif result["changed"]:
        lines.append("changed: recorded fields differ from "
                     "the previous snapshot, with no state "
                     "movement")
    else:
        lines.append("no change vs the previous journaled "
                     "snapshot")
    if not result["port_reported"]:
        lines.append(
            "inference ports: NOT REPORTED by the node's "
            "payload (recorded as port_reported=false)")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI front-ends (module main + the si.cli wiring share `execute`)
# ---------------------------------------------------------------------------

def _resolve_mode(args):
    """(mode, bundle_dir, base_url) from a parsed namespace
    (the module parser and ``si.cli``'s parser build the
    same shape). Modes: ``--once <url>``, or ``--journal
    <bundle>`` with the base URL positional; a bare
    positional URL with neither flag is a ``--once`` poll.
    Raises :class:`ResidencyWatchError` on a combination
    that names no mode or no URL."""
    once_url = getattr(args, "once", None)
    bundle = getattr(args, "journal", None)
    url = getattr(args, "url", None)
    if once_url and bundle:
        raise ResidencyWatchError(
            "--once and --journal are two modes of one "
            "command; give exactly one")
    if bundle:
        if not url:
            raise ResidencyWatchError(
                "--journal <bundle> needs the residency base "
                "URL as the positional argument: si "
                "gaia-residency-watch --journal <bundle> "
                "<base_url>")
        return "journal", bundle, url
    base_url = once_url or url
    if not base_url:
        raise ResidencyWatchError(
            "a residency base URL is required: si "
            "gaia-residency-watch --once <base_url>, or "
            "--journal <bundle> <base_url>")
    return "once", None, base_url


def execute(args) -> int:
    """Run one parsed ``gaia-residency-watch`` command.
    Returns 0 on success, 1 on a refused or failed poll /
    append (fail closed — in journal mode, nothing was
    journaled), 2 on a usage error in the mode flags."""
    print(f"# {WATCH_LABEL}")
    try:
        mode, bundle, base_url = _resolve_mode(args)
    except ResidencyWatchError as e:
        print(f"si: error: {e}", file=sys.stderr)
        return 2
    timeout_s = getattr(args, "timeout", None) or 10.0
    try:
        if mode == "journal":
            result = journal_snapshot(
                bundle, base_url, timeout_s=timeout_s)
            if args.json:
                print(json.dumps(result, indent=2, default=str))
            else:
                print(render_journal_text(result))
        else:
            report = once_report(base_url, timeout_s=timeout_s)
            if args.json:
                print(json.dumps(report, indent=2, default=str))
            else:
                print(render_text(report))
    except (ResidencyWatchError, ValueError) as e:
        print(f"si: error: {e}", file=sys.stderr)
        return 1
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="si.gaia.residency_watch",
        description="SI-156/RESIDENCY-WATCH-1: the gaia "
                    "node's residency state from its own "
                    "/gaia/v1/residency payload — models and "
                    "states as reported, and the inference "
                    "endpoint only where the payload carries "
                    "one (the live payload carries none: no "
                    "port is invented). --once polls and "
                    "prints; --journal <bundle> also appends "
                    "one residency_watch entry to the "
                    "bundle's journal.")
    parser.add_argument(
        "--once", default=None, metavar="URL",
        help="poll the residency base URL once and print "
             "the report (read-only)")
    parser.add_argument(
        "--journal", default=None, metavar="BUNDLE",
        help="poll and append one residency_watch entry to "
             "this bundle's journal (the base URL is the "
             "positional argument)")
    parser.add_argument(
        "url", nargs="?", default=None,
        help="residency base URL (with --journal, or as a "
             "bare --once poll)")
    parser.add_argument("--json", action="store_true",
                        help="print the report as JSON")
    parser.add_argument("--timeout", type=float, default=10.0,
                        metavar="SECONDS",
                        help="poll timeout (default 10)")
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return execute(args)
    except Exception as e:  # bundle open etc: fail closed, loud
        print(f"si: FAILED: {type(e).__name__}: {e}",
              file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
