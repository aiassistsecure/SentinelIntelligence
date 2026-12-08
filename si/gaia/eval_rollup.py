"""Gaia EVAL-TELEMETRY-ROLLUP: one provenance table over
every eval run's artifacts (SI-155; Roadmap 7).

The project has measured its candidate under D-C1 in
several distinct series — the SI-123 journal series, the
SI-136 frozen-base baseline, the SI-145 fs-baseline-2
successor series and its SI-149 guarded instance, the
SI-153 journal rerun, the SI-154 journal-chunked-1
series — and each run left its record in its own
directory shape (``results.json`` / ``record.json`` /
``capture-log.json`` / ``corpus.json``, plus a
``series-manifest.json`` and ``config.json`` beside the
run directory). This module is a **read-only** rollup
over those artifacts: it folds them into one provenance
table so the whole measurement history can be read at a
glance, with each run's own numbers carried verbatim
from its own artifacts.

The hard rules, enforced in code (see
``docs/SI-155-eval-rollup.md``):

- **No pooling, ever.** Rows are never combined: no
  combined N, no pooled or averaged rate, no cross-row
  arithmetic of any kind appears anywhere in the output
  (SI-150's rule for repeats, applied to series too).
  Each repeat of a repeated run is its own row.
- **Missing is a row.** A run directory that is absent,
  unreadable, or carries no recognizable artifacts is
  reported as a MISSING row with the reason — never
  silently skipped.
- **Incomplete is not a result.** A run with a capture
  log but no final ``results.json`` is reported
  INCOMPLETE with its capture counts only; it is never
  graded and carries no N, no rate, no verdict.
- **Numbers come only from the artifacts.** A field a
  run's artifacts do not record is carried as ``null``
  (JSON) / ``not recorded`` (text) — never derived,
  estimated, or reconstructed from neighbouring fields.

Read-only: the rollup opens files for reading and
prints; it writes nothing to any run directory, journal,
or bundle, and it grades nothing.

Usage (also wired into the main CLI as
``si gaia-eval-rollup``)::

    si gaia-eval-rollup [--runs-dir DIR ...] [--json]

With no ``--runs-dir``, the known workspace run
directories in :data:`DEFAULT_RUN_DIRS` are read.
"""

import argparse
import json
import os
import sys
from collections import Counter

ROLLUP_LABEL = "SI-155 (EVAL-TELEMETRY-ROLLUP)"
ROLLUP_RECORD = "si.gaia.eval.rollup"

#: The no-pooling rule, stated once and carried into
#: every rendering (JSON + text): rows are independent
#: records of distinct series / instances / repeats,
#: never one bigger sample.
NO_POOLING_STATEMENT = (
    "rows are NEVER pooled — no combined N and no "
    "pooled or averaged rate appears anywhere in this "
    "table; each row is one run's own record, and "
    "comparability is stated per row, from that "
    "series' own record")

#: The workspace run directories this rollup reads by
#: default — one entry per measured (or in-flight)
#: series instance, each the series directory whose
#: ``run/`` subdirectory (or the directory itself)
#: carries the artifacts.
_HOME = os.path.expanduser("~")
DEFAULT_RUN_DIRS = [
    os.path.join(_HOME, "workspace", "si123-live"),
    os.path.join(_HOME, "workspace", "si136-runs",
                 "frozen"),
    os.path.join(_HOME, "workspace", "si145-runs",
                 "fs-baseline-2"),
    os.path.join(_HOME, "workspace", "si149-runs",
                 "fs-baseline-2-guarded"),
    os.path.join(_HOME, "workspace", "si153-runs",
                 "journal-rerun"),
    os.path.join(_HOME, "workspace", "si154-runs",
                 "journal-chunked-1"),
]

# ---------------------------------------------------------------------------
# Comparability labels. Each is the series' own label,
# from its own doc/record — quoted or carried verbatim
# in spirit, never softened. Where a run's results
# document itself carries a comparability statement
# (``provenance.series.comparability``), that artifact
# text wins over the table below.
# ---------------------------------------------------------------------------

#: The SI-123 journal series is the reference series:
#: the D-C1 measurement itself, against which every
#: other series' label is stated (docs/SI-123-eval-
#: harness.md; the comparison table in
#: docs/SI-136-baselines.md §3 carries journal as its
#: anchor column).
COMPARABILITY_JOURNAL = (
    "the reference series — this row is the SI-123 "
    "journal series (the original SI-123 sitting or "
    "a same-series rerun of its configuration), the "
    "D-C1 measurement every other series' "
    "comparability label is stated against "
    "(docs/SI-123-eval-harness.md; docs/SI-136-"
    "baselines.md §3)")

#: frozen-base is SI-123's own baseline definition
#: (SI-123 doc §5), run by SI-136 with the same task
#: set and the same frozen grader, and presented side
#: by side with the journal candidate in SI-136 §3 —
#: a baseline within the reference measurement,
#: differing only in the candidate serving.
COMPARABILITY_FROZEN_BASE = (
    "SI-123's own frozen-base baseline (the SI-123 "
    "§5 definition, run by SI-136): same task set and "
    "same frozen grader as the reference series, "
    "differing only in the candidate serving — a "
    "baseline of the SI-123 measurement, not a "
    "separate series (docs/SI-136-baselines.md §1, §3)")

#: The SI-136/137 plain-filesystem baseline: its score
#: was never measured — capture was blocked — and its
#: own record carries it as such.
COMPARABILITY_PLAIN_FILESYSTEM = (
    "the SI-123 series' plain-filesystem baseline: "
    "no score was ever measured for it — capture was "
    "blocked and the comparison carries it as NOT "
    "MEASURED (docs/SI-136-baselines.md §2–§4)")

#: fs-baseline-2, verbatim from the series' own
#: provenance block (docs/SI-145-fs-baseline-2.md §2).
#: A run's own ``provenance.series.comparability``
#: field, when present, is this same text and is
#: preferred over this copy.
COMPARABILITY_FS_BASELINE_2 = (
    "NOT comparable to the SI-123 series as if "
    "same-series: the task set and grader are "
    "identical, but the candidate's delivery differs "
    "(chunked, multi-turn) and the corpus instance "
    "and budgets are this series' own "
    "(docs/SI-145-fs-baseline-2.md §2)")

#: The SI-149 guarded instance, from its own
#: series-manifest instance note: "Not comparable to
#: the SI-123 series; comparable to the SI-145
#: instance only with the guard difference named."
COMPARABILITY_FS_BASELINE_2_GUARDED = (
    "NOT comparable to the SI-123 series; comparable "
    "to the SI-145 fs-baseline-2 instance only with "
    "the guard difference named — this instance is "
    "the same series with the SI-148 rate guard armed "
    "(SI-149 series-manifest instance note; "
    "docs/SI-149-fs-baseline-2-record.md)")

#: journal-chunked-1, verbatim from the series'
#: comparability constant in si.gaia.eval_harness
#: (docs/SI-154-journal-chunked.md §2).
COMPARABILITY_JOURNAL_CHUNKED_1 = (
    "NOT comparable to the SI-123 series as if "
    "same-series: the task set, perception assembly "
    "and grader are identical, but the candidate's "
    "delivery differs (chunked, multi-turn — SI-145's "
    "mechanism carried into the journal path by "
    "SI-154) and the corpus instance and budgets are "
    "this series' own (docs/SI-154-journal-chunked.md "
    "§2)")

COMPARABILITY_BY_SERIES = {
    "journal": COMPARABILITY_JOURNAL,
    "frozen-base": COMPARABILITY_FROZEN_BASE,
    "plain-filesystem": COMPARABILITY_PLAIN_FILESYSTEM,
    "fs-baseline-2": COMPARABILITY_FS_BASELINE_2,
    "fs-baseline-2-guarded":
        COMPARABILITY_FS_BASELINE_2_GUARDED,
    "journal-chunked-1": COMPARABILITY_JOURNAL_CHUNKED_1,
}

#: Fallback for a series this rollup does not know:
#: no comparability is claimed for it at all.
COMPARABILITY_UNKNOWN = (
    "not recorded — this rollup carries no "
    "comparability label for this series, and none "
    "is claimed")


# ---------------------------------------------------------------------------
# Small read helpers. Everything here opens files
# read-only; a read failure is data (a MISSING row),
# never an exception that escapes the rollup.
# ---------------------------------------------------------------------------

def _read_json(path):
    """Parse ``path`` as JSON. Raises on any failure —
    callers decide what the failure means."""
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def _read_json_or_none(path):
    try:
        return _read_json(path)
    except Exception:
        return None


def _resolve_run_dir(series_dir):
    """Locate the artifact directory for one series
    directory. Returns ``(run_dir, reason)`` — exactly
    one of the two is not None. The run directory is
    the series directory's ``run/`` subdirectory when
    that exists, else the series directory itself when
    it directly carries eval artifacts."""
    if not os.path.isdir(series_dir):
        return None, f"directory does not exist: {series_dir}"
    run_sub = os.path.join(series_dir, "run")
    if os.path.isdir(run_sub):
        return run_sub, None
    if any(os.path.isfile(os.path.join(series_dir, name))
           for name in ("results.json", "capture-log.json",
                        "repeat-summary.json")):
        return series_dir, None
    return None, (f"no run/ subdirectory and no eval "
                  f"artifacts in {series_dir}")


def _capture_counts(run_dir):
    """Count capture-log outcomes for one run
    directory. Returns None when the run carries no
    readable capture log (the counts are then not
    recorded). Guard halts are counted from the log's
    ``rate_guard_halts`` list — the only place SI-152
    persists them; when that key is absent the halt
    count is not recorded (older logs predate the
    persistence, and a halt that happened is never
    reconstructed from absence)."""
    log = _read_json_or_none(
        os.path.join(run_dir, "capture-log.json"))
    if not isinstance(log, dict):
        return None
    entries = log.get("entries")
    if not isinstance(entries, list):
        return None
    outcomes = Counter(
        e.get("outcome") for e in entries
        if isinstance(e, dict))
    counts = {
        "entries": len(entries),
        "captured": outcomes.get("captured", 0),
        "transport_failed":
            outcomes.get("transport-failed", 0),
        "duplicate_capture":
            outcomes.get("duplicate-capture", 0),
        "other_outcomes": {
            str(k): v for k, v in sorted(outcomes.items())
            if k not in ("captured", "transport-failed",
                         "duplicate-capture")},
        "guard_halts": None,
    }
    halts = log.get("rate_guard_halts")
    if isinstance(halts, list):
        counts["guard_halts"] = len(halts)
    return counts


def _is_guarded_instance(series_dir, config):
    """Whether this series directory is the guarded
    instance of its series: its own series-manifest
    names it a guarded instance, or its config arms
    the SI-148 rate guard. Either signal comes from
    the instance's own artifacts."""
    manifest = _read_json_or_none(
        os.path.join(series_dir, "series-manifest.json"))
    if isinstance(manifest, dict):
        text = " ".join(str(manifest.get(k) or "")
                        for k in ("slice", "instance_note"))
        if "guarded instance" in text.lower():
            return True
    candidate = (config or {}).get("candidate") or {}
    return candidate.get("rate_guard") is True


def _series_identity(results, config, series_dir):
    """The series identity as the run's own artifacts
    name it. Resolution order: the candidate mode for
    the frozen-base baseline; the recorded series name
    (with the guarded-instance refinement for
    fs-baseline-2); the plain-filesystem mode; the
    config's chunked-delivery flag for an in-flight
    journal-chunked-1 run; journal by default."""
    candidate = (results or {}).get("candidate") or {}
    provenance = (results or {}).get("provenance") or {}
    prov_series = provenance.get("series") or {}
    mode = candidate.get("mode")
    name = candidate.get("series") or \
        prov_series.get("name")
    if mode == "frozen-base":
        return "frozen-base"
    if name:
        if name == "fs-baseline-2" and \
                _is_guarded_instance(series_dir, config):
            return "fs-baseline-2-guarded"
        return str(name)
    if mode == "plain-filesystem":
        return "plain-filesystem"
    cfg_candidate = (config or {}).get("candidate") or {}
    if cfg_candidate.get("series"):
        return str(cfg_candidate["series"])
    if cfg_candidate.get("chunked_delivery"):
        return "journal-chunked-1"
    if cfg_candidate.get("mode") == "frozen-base":
        return "frozen-base"
    if cfg_candidate.get("mode") == "plain-filesystem":
        return "plain-filesystem"
    return "journal"


def _comparability(series, results):
    """The row's comparability label: the run's own
    recorded statement when its results carry one,
    otherwise the series' own label from
    :data:`COMPARABILITY_BY_SERIES`."""
    if series == "fs-baseline-2-guarded":
        return COMPARABILITY_FS_BASELINE_2_GUARDED
    provenance = (results or {}).get("provenance") or {}
    recorded = (provenance.get("series") or {}).get(
        "comparability")
    if recorded:
        return str(recorded)
    return COMPARABILITY_BY_SERIES.get(
        series, COMPARABILITY_UNKNOWN)


def _base_row(series_dir, run_dir):
    return {
        "series": None,
        "source": series_dir,
        "run_dir": run_dir,
        "row_status": None,
        "missing_reason": None,
        "slice": None,
        "status": None,
        "verdict": None,
        "n": None,
        "parse_ok": None,
        "rate": None,
        "per_workload": None,
        "task_set_hash": None,
        "corpus_hash": None,
        "si_commit": None,
        "captures": None,
        "comparability": None,
        "repeat_index": None,
    }


def _fill_from_results(row, results, series_dir,
                       config, run_dir):
    """Fill one row from a run's own results document.
    Every value is carried verbatim from the document;
    absent fields stay None (not recorded)."""
    dc1 = results.get("dc1") or {}
    harness = results.get("harness") or {}
    provenance = results.get("provenance") or {}
    fingerprint = \
        results.get("grader_record_fingerprint") or {}
    row["series"] = _series_identity(
        results, config, series_dir)
    row["slice"] = results.get("slice")
    row["status"] = results.get("status")
    row["verdict"] = dc1.get("verdict")
    row["n"] = dc1.get("n")
    row["parse_ok"] = dc1.get("parse_ok")
    row["rate"] = dc1.get("rate")
    per_workload = dc1.get("per_workload")
    if isinstance(per_workload, dict):
        row["per_workload"] = {
            name: {"n": (vals or {}).get("n"),
                   "parse_ok": (vals or {}).get("parse_ok")}
            for name, vals in sorted(per_workload.items())}
    row["task_set_hash"] = \
        (harness.get("task_set") or {}).get(
            "task_set_hash")
    row["corpus_hash"] = provenance.get("corpus_hash") \
        or fingerprint.get("corpus_hash")
    row["si_commit"] = fingerprint.get("si_commit")
    row["captures"] = _capture_counts(run_dir)
    row["comparability"] = _comparability(
        row["series"], results)
    return row


def _rows_for_dir(series_dir):
    """Build the row(s) for one series directory: one
    row normally, one per repeat for a repeated run,
    a MISSING row when there is nothing to read, an
    INCOMPLETE row when capture exists but no final
    results do."""
    series_dir = os.path.abspath(series_dir)
    run_dir, reason = _resolve_run_dir(series_dir)
    if run_dir is None:
        row = _base_row(series_dir, None)
        row["row_status"] = "MISSING"
        row["missing_reason"] = reason
        row["series"] = _series_identity(
            None, _read_json_or_none(os.path.join(
                series_dir, "config.json")), series_dir)
        row["comparability"] = _comparability(
            row["series"], None)
        return [row]

    config = _read_json_or_none(
        os.path.join(series_dir, "config.json"))
    if config is None:
        config = _read_json_or_none(
            os.path.join(run_dir, "config.json"))

    repeat_summary = _read_json_or_none(
        os.path.join(run_dir, "repeat-summary.json"))
    if isinstance(repeat_summary, dict) and \
            isinstance(repeat_summary.get("repeats"),
                       list):
        rows = []
        for entry in repeat_summary["repeats"]:
            index = entry.get("index")
            row = _base_row(series_dir, run_dir)
            row["repeat_index"] = index
            sub_dir = entry.get("results_dir") or \
                os.path.join(run_dir, f"repeat-{index}")
            results = _read_json_or_none(
                os.path.join(sub_dir, "results.json"))
            if results is not None:
                row["row_status"] = "COMPLETE"
                _fill_from_results(
                    row, results, series_dir, config,
                    sub_dir)
            else:
                # The summary row's own recorded fields
                # are all that survives for this repeat;
                # carry exactly those, nothing more.
                row["row_status"] = "COMPLETE"
                row["series"] = _series_identity(
                    None, config, series_dir)
                row["status"] = entry.get("status")
                row["verdict"] = entry.get("verdict")
                row["n"] = entry.get("n")
                row["parse_ok"] = entry.get("parse_ok")
                row["rate"] = entry.get("rate")
                row["comparability"] = _comparability(
                    row["series"], None)
            rows.append(row)
        return rows

    results_path = os.path.join(run_dir, "results.json")
    if os.path.isfile(results_path):
        try:
            results = _read_json(results_path)
        except Exception as exc:
            row = _base_row(series_dir, run_dir)
            row["row_status"] = "MISSING"
            row["missing_reason"] = (
                f"results.json unreadable: "
                f"{type(exc).__name__}: {exc}")
            row["series"] = _series_identity(
                None, config, series_dir)
            row["comparability"] = _comparability(
                row["series"], None)
            return [row]
        row = _base_row(series_dir, run_dir)
        row["row_status"] = "COMPLETE"
        return [_fill_from_results(
            row, results, series_dir, config, run_dir)]

    counts = _capture_counts(run_dir)
    if counts is not None:
        row = _base_row(series_dir, run_dir)
        row["row_status"] = "INCOMPLETE"
        row["series"] = _series_identity(
            None, config, series_dir)
        row["captures"] = counts
        row["comparability"] = _comparability(
            row["series"], None)
        return [row]

    row = _base_row(series_dir, run_dir)
    row["row_status"] = "MISSING"
    row["missing_reason"] = (
        f"no results.json, repeat-summary.json, or "
        f"capture-log.json in {run_dir}")
    row["series"] = _series_identity(
        None, config, series_dir)
    row["comparability"] = _comparability(
        row["series"], None)
    return [row]


def build_rollup(runs_dirs) -> dict:
    """Fold the given run directories into the rollup
    document. Pure reads; the document carries one row
    per run (per repeat for repeated runs) and no
    cross-row figure of any kind."""
    rows = []
    for series_dir in runs_dirs:
        rows.extend(_rows_for_dir(series_dir))
    return {
        "record": ROLLUP_RECORD,
        "slice": ROLLUP_LABEL,
        "no_pooling": NO_POOLING_STATEMENT,
        "rows": rows,
    }


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------

def _fmt(value):
    return "not recorded" if value is None else str(value)


def _fmt_rate(rate):
    if not isinstance(rate, dict):
        return "not recorded"
    fraction = rate.get("fraction")
    decimal = rate.get("decimal")
    if fraction is None:
        return "not recorded"
    if decimal is None:
        return str(fraction)
    return f"{fraction} ({decimal})"


def _fmt_captures(captures):
    if captures is None:
        return "not recorded"
    parts = [
        f"captured {captures['captured']}",
        f"transport-failed "
        f"{captures['transport_failed']}",
        f"duplicate-capture "
        f"{captures['duplicate_capture']}",
    ]
    for name, count in captures["other_outcomes"].items():
        parts.append(f"{name} {count}")
    halts = captures["guard_halts"]
    parts.append("guard-halts " + (
        str(halts) if halts is not None
        else "not recorded"))
    return ", ".join(parts)


def render_text(report: dict) -> str:
    """The human-readable provenance table: one block
    per row, each row's own numbers only."""
    lines = [
        f"# si-eval rollup — {ROLLUP_LABEL}",
        "",
        "One row per run. " + NO_POOLING_STATEMENT + ".",
        "",
    ]
    for row in report["rows"]:
        series = row["series"] or "unknown series"
        if row["repeat_index"] is not None:
            series = f"{series} (repeat {row['repeat_index']})"
        lines.append(f"## {series} — {row['row_status']}")
        lines.append(f"- Source: {row['source']}")
        if row["row_status"] == "MISSING":
            lines.append(
                f"- Missing: {row['missing_reason']}")
        elif row["row_status"] == "INCOMPLETE":
            lines.append(
                "- Status: INCOMPLETE — capture exists, "
                "no final results; not graded")
            lines.append(
                f"- Captures: "
                f"{_fmt_captures(row['captures'])}")
        else:
            lines.append(f"- Slice: {_fmt(row['slice'])}")
            lines.append(
                f"- Status: {_fmt(row['status'])}"
                f"  ·  Verdict: {_fmt(row['verdict'])}")
            lines.append(
                f"- N: {_fmt(row['n'])}"
                f"  ·  parse_ok: {_fmt(row['parse_ok'])}"
                f"  ·  rate: {_fmt_rate(row['rate'])}")
            if row["per_workload"]:
                per = ", ".join(
                    f"{name} "
                    f"{_fmt(vals['parse_ok'])}/"
                    f"{_fmt(vals['n'])}"
                    for name, vals
                    in row["per_workload"].items())
                lines.append(
                    f"- Per-workload parse_ok/N: {per}")
            lines.append(
                f"- Captures: "
                f"{_fmt_captures(row['captures'])}")
            lines.append(
                f"- Task-set hash: "
                f"{_fmt(row['task_set_hash'])}")
            lines.append(
                f"- Corpus hash: "
                f"{_fmt(row['corpus_hash'])}")
            lines.append(
                f"- si_commit: {_fmt(row['si_commit'])}")
        lines.append(
            f"- Comparability: {row['comparability']}")
        lines.append("")
    return "\n".join(lines)


def execute(args) -> int:
    """Run one parsed ``gaia-eval-rollup`` command.
    Always returns 0: the rollup is a report, not a
    gate — missing and incomplete runs are rows in it,
    not failures of it."""
    runs_dirs = getattr(args, "runs_dir", None) \
        or list(DEFAULT_RUN_DIRS)
    report = build_rollup(runs_dirs)
    if getattr(args, "json", False):
        print(json.dumps(report, indent=2, default=str))
    else:
        print(render_text(report))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="si.gaia.eval_rollup",
        description="SI-155/EVAL-TELEMETRY-ROLLUP: one "
                    "provenance table over every eval "
                    "run's artifacts — each run's own "
                    "numbers, carried verbatim. "
                    "Read-only. Rows are never pooled; "
                    "missing runs are reported missing; "
                    "incomplete runs are reported "
                    "incomplete, never graded.")
    parser.add_argument(
        "--runs-dir", action="append", default=None,
        metavar="DIR",
        help="a series directory to read (repeatable); "
             "defaults to the known workspace run "
             "directories")
    parser.add_argument("--json", action="store_true",
                        help="print the rollup as JSON")
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return execute(args)
    except Exception as e:  # fail closed, loud
        print(f"si: FAILED: {type(e).__name__}: {e}",
              file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
