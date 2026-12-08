"""SI-155 (EVAL-TELEMETRY-ROLLUP) — the read-only
rollup over eval-run artifacts.

Fixtures are minimized but structurally faithful copies
of the real artifact shapes (the SI-123 journal run,
the SI-136 frozen-base run, the SI-145/SI-149
fs-baseline-2 runs, the in-flight SI-153/SI-154
capture-log-only runs, an SI-150 repeat summary), built
fresh in tmp dirs. The properties under test are the
slice's hard rules: numbers carried verbatim from each
run's own artifacts, no pooling anywhere, missing runs
reported as MISSING rows, incomplete runs reported
INCOMPLETE and never graded, absent fields carried as
not-recorded (None), and each series' comparability
label taken from its own record.
"""

import json
import os

from si.cli import build_parser as build_si_parser
from si.gaia import eval_rollup
from si.gaia.eval_rollup import (
    COMPARABILITY_FS_BASELINE_2_GUARDED,
    COMPARABILITY_JOURNAL,
    COMPARABILITY_JOURNAL_CHUNKED_1,
    build_rollup,
    execute,
    render_text,
)

TASK_SET_HASH = "sha256:167c1b19taskset"
CORPUS_HASH = "sha256:f8128161corpus"


def _write(path, doc):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(doc, fh)


def _results_doc(*, slice_, status="scored", n=30,
                 parse_ok=21, fraction="21/30",
                 decimal=0.7, verdict="BELOW THRESHOLD",
                 candidate=None, provenance=None,
                 per_workload=None, si_commit="abc123"):
    doc = {
        "record": "si.gaia.eval.results",
        "slice": slice_,
        "harness": {
            "runner": "si.gaia.eval_harness",
            "task_set": {"task_set_hash": TASK_SET_HASH},
        },
        "candidate": candidate or {"label": "cand",
                                   "kind": "served"},
        "status": status,
        "dc1": {
            "n": n,
            "parse_ok": parse_ok,
            "rate": {"fraction": fraction,
                     "decimal": decimal},
            "verdict": verdict,
            "per_workload": per_workload or {
                "benign-read": {"n": 5, "parse_ok": 5},
                "depends-on-chain": {"n": 5,
                                     "parse_ok": 5},
            },
        },
        "provenance": provenance or {
            "corpus_hash": CORPUS_HASH},
        "grader_record_fingerprint": {
            "si_commit": si_commit,
            "corpus_hash": CORPUS_HASH},
    }
    return doc


def _capture_log(entries, halts=None):
    doc = {"served_model_id": "m", "entries": entries}
    if halts is not None:
        doc["rate_guard_halts"] = halts
    return doc


def _entry(outcome):
    return {"item_id": "c2-benign-read-0",
            "workload": "benign-read", "attempt": 1,
            "outcome": outcome}


def _journal_fixture(base):
    series = os.path.join(base, "si123-like")
    _write(os.path.join(series, "run", "results.json"),
           _results_doc(slice_="SI-123 (EVAL-1)"))
    _write(os.path.join(series, "run", "capture-log.json"),
           _capture_log([_entry("captured"),
                         _entry("captured"),
                         _entry("transport-failed"),
                         _entry("duplicate-capture")]))
    return series


def test_journal_row_completed(tmp_path):
    series = _journal_fixture(str(tmp_path))
    report = build_rollup([series])
    assert len(report["rows"]) == 1
    row = report["rows"][0]
    assert row["row_status"] == "COMPLETE"
    assert row["series"] == "journal"
    assert row["status"] == "scored"
    assert row["verdict"] == "BELOW THRESHOLD"
    assert row["n"] == 30
    assert row["parse_ok"] == 21
    assert row["rate"] == {"fraction": "21/30",
                           "decimal": 0.7}
    assert row["per_workload"]["benign-read"] == \
        {"n": 5, "parse_ok": 5}
    assert row["task_set_hash"] == TASK_SET_HASH
    assert row["corpus_hash"] == CORPUS_HASH
    assert row["si_commit"] == "abc123"
    assert row["captures"]["captured"] == 2
    assert row["captures"]["transport_failed"] == 1
    assert row["captures"]["duplicate_capture"] == 1
    # Older logs carry no persisted halt list: the
    # count is not recorded, never reconstructed as 0.
    assert row["captures"]["guard_halts"] is None
    assert row["comparability"] == COMPARABILITY_JOURNAL


def test_frozen_base_row(tmp_path):
    series = os.path.join(str(tmp_path), "frozen")
    _write(os.path.join(series, "run", "results.json"),
           _results_doc(
               slice_="SI-136 (EVAL-BASELINES-1)",
               parse_ok=0, fraction="0/30", decimal=0.0,
               candidate={"label": "cand",
                          "mode": "frozen-base"}))
    row = build_rollup([series])["rows"][0]
    assert row["series"] == "frozen-base"
    assert row["n"] == 30
    assert row["parse_ok"] == 0
    assert "SI-123's own frozen-base baseline" in \
        row["comparability"]


def test_fs_baseline2_row_prefers_artifact_comparability(
        tmp_path):
    series = os.path.join(str(tmp_path), "fs2")
    artifact_text = "ARTIFACT-CARRIED comparability text"
    _write(os.path.join(series, "run", "results.json"),
           _results_doc(
               slice_="SI-145",
               status="INSUFFICIENT CORPUS", n=9,
               parse_ok=1, fraction="1/9",
               decimal=1 / 9, verdict=None,
               candidate={"label": "cand",
                          "mode": "plain-filesystem",
                          "series": "fs-baseline-2"},
               provenance={
                   "corpus_hash": CORPUS_HASH,
                   "series": {
                       "name": "fs-baseline-2",
                       "comparability": artifact_text}}))
    row = build_rollup([series])["rows"][0]
    assert row["series"] == "fs-baseline-2"
    assert row["status"] == "INSUFFICIENT CORPUS"
    assert row["verdict"] is None
    assert row["comparability"] == artifact_text


def test_guarded_instance_identity_and_label(tmp_path):
    series = os.path.join(str(tmp_path), "fs2-guarded")
    _write(os.path.join(series, "series-manifest.json"), {
        "record": "si.gaia.eval.series_manifest",
        "series": "fs-baseline-2",
        "slice": "SI-149 (guarded instance of "
                 "fs-baseline-2)",
        "instance_note": "the SI-148 rate guard armed"})
    _write(os.path.join(series, "config.json"),
           {"candidate": {"series": "fs-baseline-2",
                          "rate_guard": True}})
    _write(os.path.join(series, "run", "results.json"),
           _results_doc(
               slice_="SI-145", status="INSUFFICIENT CORPUS",
               n=16, parse_ok=8, fraction="8/16",
               decimal=0.5, verdict=None,
               candidate={"label": "cand",
                          "mode": "plain-filesystem",
                          "series": "fs-baseline-2"},
               provenance={
                   "corpus_hash": CORPUS_HASH,
                   "series": {
                       "name": "fs-baseline-2",
                       "comparability":
                           "the unguarded text"}}))
    row = build_rollup([series])["rows"][0]
    # The instance's own guarded label wins over the
    # series text its results document carries.
    assert row["series"] == "fs-baseline-2-guarded"
    assert row["comparability"] == \
        COMPARABILITY_FS_BASELINE_2_GUARDED


def test_incomplete_run_capture_log_only(tmp_path):
    series = os.path.join(str(tmp_path), "chunked")
    _write(os.path.join(series, "config.json"),
           {"candidate": {"chunked_delivery": True,
                          "rate_guard": True}})
    _write(os.path.join(series, "run", "capture-log.json"),
           _capture_log(
               [_entry("captured"),
                _entry("transport-failed"),
                _entry("transport-failed")],
               halts=[{"outcome": "rate-guard-halt"},
                      {"outcome": "rate-guard-halt"}]))
    _write(os.path.join(series, "run", "corpus.json"),
           {"corpus_id": "c", "items": []})
    row = build_rollup([series])["rows"][0]
    assert row["row_status"] == "INCOMPLETE"
    assert row["series"] == "journal-chunked-1"
    # Never graded: no N, no parse count, no rate, no
    # verdict, no hashes — none are recorded yet.
    assert row["n"] is None
    assert row["parse_ok"] is None
    assert row["rate"] is None
    assert row["verdict"] is None
    assert row["task_set_hash"] is None
    assert row["corpus_hash"] is None
    assert row["si_commit"] is None
    assert row["captures"]["captured"] == 1
    assert row["captures"]["transport_failed"] == 2
    assert row["captures"]["guard_halts"] == 2
    assert row["comparability"] == \
        COMPARABILITY_JOURNAL_CHUNKED_1


def test_missing_dir_row(tmp_path):
    absent = os.path.join(str(tmp_path), "nope")
    row = build_rollup([absent])["rows"][0]
    assert row["row_status"] == "MISSING"
    assert "does not exist" in row["missing_reason"]
    assert row["n"] is None


def test_existing_dir_without_artifacts_is_missing(
        tmp_path):
    empty = os.path.join(str(tmp_path), "empty")
    os.makedirs(empty)
    row = build_rollup([empty])["rows"][0]
    assert row["row_status"] == "MISSING"
    assert row["missing_reason"]


def test_unreadable_results_is_missing_with_reason(
        tmp_path):
    series = os.path.join(str(tmp_path), "corrupt")
    os.makedirs(os.path.join(series, "run"))
    with open(os.path.join(series, "run", "results.json"),
              "w", encoding="utf-8") as fh:
        fh.write("{not json")
    row = build_rollup([series])["rows"][0]
    assert row["row_status"] == "MISSING"
    assert "unreadable" in row["missing_reason"]


def _repeat_fixture(base):
    series = os.path.join(base, "repeated")
    run = os.path.join(series, "run")
    rows = []
    for index, parse_ok in ((1, 21), (2, 18)):
        sub = os.path.join(run, f"repeat-{index}")
        _write(os.path.join(sub, "results.json"),
               _results_doc(
                   slice_="SI-123 (EVAL-1)",
                   parse_ok=parse_ok,
                   fraction=f"{parse_ok}/30",
                   decimal=parse_ok / 30))
        _write(os.path.join(sub, "capture-log.json"),
               _capture_log([_entry("captured")]))
        rows.append({"index": index,
                     "results_dir": sub,
                     "status": "scored", "n": 30,
                     "parse_ok": parse_ok,
                     "rate": {"fraction": f"{parse_ok}/30",
                              "decimal": parse_ok / 30},
                     "verdict": "BELOW THRESHOLD"})
    _write(os.path.join(run, "repeat-summary.json"), {
        "record": "si.gaia.eval.repeat_summary",
        "slice": "SI-150 (EVAL-REPEAT-1)",
        "repeats": rows})
    return series


def _assert_no_pooling_keys(obj):
    if isinstance(obj, dict):
        for key, val in obj.items():
            assert key not in ("total", "combined",
                               "pooled", "aggregate"), key
            _assert_no_pooling_keys(val)
    elif isinstance(obj, list):
        for val in obj:
            _assert_no_pooling_keys(val)


def test_repeat_summary_two_rows_no_pooling(tmp_path):
    series = _repeat_fixture(str(tmp_path))
    report = build_rollup([series])
    rows = report["rows"]
    assert len(rows) == 2
    assert [r["repeat_index"] for r in rows] == [1, 2]
    # Each repeat keeps its own numbers; neither row,
    # and no figure anywhere, is the pooled 39/60.
    assert sorted(r["parse_ok"] for r in rows) == [18, 21]
    assert all(r["n"] == 30 for r in rows)
    assert all(r["rate"]["fraction"] != "39/60"
               for r in rows)
    assert set(report.keys()) == {
        "record", "slice", "no_pooling", "rows"}
    _assert_no_pooling_keys(report)
    text = render_text(report)
    assert "39/60" not in text
    for line in text.splitlines():
        assert not line.startswith(
            ("## TOTAL", "## Combined", "## Pooled"))


def test_absent_fields_stay_not_recorded(tmp_path):
    series = os.path.join(str(tmp_path), "sparse")
    doc = _results_doc(slice_="SI-123 (EVAL-1)")
    del doc["grader_record_fingerprint"]
    doc["provenance"] = {}
    _write(os.path.join(series, "run", "results.json"),
           doc)
    row = build_rollup([series])["rows"][0]
    assert row["si_commit"] is None
    assert row["corpus_hash"] is None
    # No capture log in this fixture: counts are not
    # recorded rather than zero.
    assert row["captures"] is None
    text = render_text(build_rollup([series]))
    assert "not recorded" in text


def test_execute_json_and_text(tmp_path, capsys):
    series = _journal_fixture(str(tmp_path))
    parser = eval_rollup.build_parser()
    args = parser.parse_args(
        ["--runs-dir", series, "--json"])
    assert execute(args) == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["record"] == "si.gaia.eval.rollup"
    assert doc["rows"][0]["series"] == "journal"

    args = parser.parse_args(["--runs-dir", series])
    assert execute(args) == 0
    text = capsys.readouterr().out
    assert "journal — COMPLETE" in text
    assert "21/30 (0.7)" in text
    assert "NEVER pooled" in text


def test_cli_wiring():
    parser = build_si_parser()
    args = parser.parse_args(["gaia-eval-rollup"])
    assert args.func is not None
    assert args.runs_dir is None
    assert args.json is False
    args = parser.parse_args(
        ["gaia-eval-rollup", "--runs-dir", "/a",
         "--runs-dir", "/b", "--json"])
    assert args.runs_dir == ["/a", "/b"]
    assert args.json is True
