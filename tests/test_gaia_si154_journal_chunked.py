"""SI-154 (JOURNAL-CHUNKED-1) — chunked perception
delivery for journal-mode eval runs.

SI-153's confirmation rerun of the SI-123 journal
configuration is environmentally blocked: one attempt
is one POST carrying the full ~2,979-token benign-read
perception, which does not fit the 600 s window at this
box's current rate. SI-145 fixed the same diagnosis for
the plain-filesystem baseline by delivering perception
in chunks and founding fs-baseline-2 on the change.
These tests price the journal side of that move, not a
candidate: the config resolution (selection shapes,
defaults, every refusal), the chunked journal run end
to end over the harness's fixture transport (the
SI-145 driver itself, reused through the capture's
existing seam — delivery records on every entry, caps
held, series identity + non-comparability riding in
the documents), the SI-148 rate guard armed in a
journal chunked run and refused without chunking, a
mid-delivery transport failure priced as an unscored
attempt, the resume guards in both directions, and the
default-off pins (without the option, a journal run is
the SI-123 path exactly). The live run is a separate
lead act — evidence there, not pytest. Stub transports
throughout: NOT machine learning models, and no real
server is contacted.
"""
from __future__ import annotations

import json

import pytest

from si.gaia.eval_baselines import (
    DELIVERY_MAX_TOKENS, PERCEPTION_CHUNK_BYTES)
from si.gaia.eval_harness import (
    SERIES_JOURNAL_CHUNKED, SLICE, EvalRefused,
    FixtureCandidateTransport, _resolve_chunked_delivery,
    run_eval)

_NO_LOG = lambda *a: None  # noqa: E731


# ---------------------------------------------------------------------------
# Transports — the SI-123 fixture double, recording
# ---------------------------------------------------------------------------

class RecordingFixtureTransport(FixtureCandidateTransport):
    """The harness's deterministic fixture transport,
    additionally recording every chat request body so a
    test can price the delivery's turn shapes."""

    def __init__(self):
        super().__init__()
        self.chat_bodies = []

    def __call__(self, method, url, *, json_body=None,
                 timeout_s=5.0):
        if url.endswith("/v1/chat/completions"):
            self.chat_bodies.append(json_body)
        return super().__call__(
            method, url, json_body=json_body,
            timeout_s=timeout_s)


class FailSecondChatCallTransport(RecordingFixtureTransport):
    """The recording fixture transport, except the
    SECOND chat call overall raises — with chunked
    delivery that is the first attempt's second
    delivery turn dying mid-sequence (later attempts
    proceed)."""

    def __call__(self, method, url, *, json_body=None,
                 timeout_s=5.0):
        if url.endswith("/v1/chat/completions") \
                and self.chat_calls == 1:
            self.chat_calls += 1
            self.chat_bodies.append(json_body)
            raise ConnectionError(
                "stub: delivery turn connection dropped")
        return super().__call__(
            method, url, json_body=json_body,
            timeout_s=timeout_s)


def _run(tmp_path, name, candidate, transport):
    out = tmp_path / name
    results = run_eval({"candidate": candidate}, str(out),
                       transport=transport, log=_NO_LOG)
    return out, results


def _entries(out):
    return json.loads(
        (out / "capture-log.json").read_text())["entries"]


# ---------------------------------------------------------------------------
# Config resolution — selection shapes and refusals
# ---------------------------------------------------------------------------

def test_resolve_absent_and_false_are_off():
    assert _resolve_chunked_delivery({}, _NO_LOG) == \
        (None, None)
    assert _resolve_chunked_delivery(
        {"chunked_delivery": False}, _NO_LOG) == (None, None)
    assert _resolve_chunked_delivery(
        {"chunked_delivery": None}, _NO_LOG) == (None, None)


def test_resolve_true_uses_the_si145_default_cap():
    deliver, chunk_bytes = _resolve_chunked_delivery(
        {"chunked_delivery": True}, _NO_LOG)
    assert callable(deliver)
    assert chunk_bytes == PERCEPTION_CHUNK_BYTES == 768


def test_resolve_dict_names_the_cap():
    deliver, chunk_bytes = _resolve_chunked_delivery(
        {"chunked_delivery": {"perception_chunk_bytes": 256}},
        _NO_LOG)
    assert callable(deliver)
    assert chunk_bytes == 256
    deliver, chunk_bytes = _resolve_chunked_delivery(
        {"chunked_delivery": {}}, _NO_LOG)
    assert callable(deliver)
    assert chunk_bytes == PERCEPTION_CHUNK_BYTES


@pytest.mark.parametrize("raw", [
    {"perception_chunk_bytes": 256, "bogus": 1},
    {"perception_chunk_bytes": 0},
    {"perception_chunk_bytes": -5},
    {"perception_chunk_bytes": "768"},
    {"perception_chunk_bytes": True},
    "yes",
    1,
    ["chunked"],
])
def test_resolve_mistyped_delivery_config_refuses(raw):
    with pytest.raises(EvalRefused):
        _resolve_chunked_delivery(
            {"chunked_delivery": raw}, _NO_LOG)


def test_resolve_rate_guard_needs_chunked_delivery():
    with pytest.raises(EvalRefused) as refused:
        _resolve_chunked_delivery(
            {"rate_guard": True}, _NO_LOG)
    assert "rate_guard" in str(refused.value)
    # Armed alongside chunking, it resolves.
    deliver, _ = _resolve_chunked_delivery(
        {"chunked_delivery": True, "rate_guard": True},
        _NO_LOG)
    assert callable(deliver)


def test_resolve_series_names_are_fail_closed():
    # fs-baseline-2 is the plain-filesystem runner's
    # series — it cannot name a journal-mode run.
    with pytest.raises(EvalRefused):
        _resolve_chunked_delivery(
            {"chunked_delivery": True,
             "series": "fs-baseline-2"}, _NO_LOG)
    with pytest.raises(EvalRefused):
        _resolve_chunked_delivery(
            {"chunked_delivery": True,
             "series": "no-such-series"}, _NO_LOG)
    # This series' name without its delivery condition
    # would mislabel a single-request run.
    with pytest.raises(EvalRefused):
        _resolve_chunked_delivery(
            {"series": SERIES_JOURNAL_CHUNKED}, _NO_LOG)
    deliver, _ = _resolve_chunked_delivery(
        {"chunked_delivery": True,
         "series": SERIES_JOURNAL_CHUNKED}, _NO_LOG)
    assert callable(deliver)


# ---------------------------------------------------------------------------
# The chunked journal run, end to end over the fixture
# ---------------------------------------------------------------------------

def test_chunked_journal_run_end_to_end(tmp_path):
    transport = RecordingFixtureTransport()
    out, results = _run(tmp_path, "chunked", {
        "fixture": True,
        "chunked_delivery": {"perception_chunk_bytes": 128},
        "items_per_workload": 1,
        "max_attempts_per_workload": 3}, transport)
    cand = results["candidate"]
    assert cand["mode"] == "journal"
    assert cand["series"] == SERIES_JOURNAL_CHUNKED
    assert cand["perception_chunk_bytes"] == 128
    assert cand["delivery"]["delivery_max_tokens"] == \
        DELIVERY_MAX_TOKENS
    assert "NOT comparable to the SI-123 series" in \
        cand["delivery"]["comparability"]
    series_prov = results["provenance"]["series"]
    assert series_prov["name"] == SERIES_JOURNAL_CHUNKED
    assert series_prov["slice"] == \
        "SI-154 (JOURNAL-CHUNKED-1)"
    assert "SI-154" in results["slice"]
    assert "NOT comparable to the SI-123 series" in \
        results["slice"]
    summary = (out / "summary.md").read_text()
    assert "## Series" in summary
    assert SERIES_JOURNAL_CHUNKED in summary
    assert "NOT comparable to the SI-123 series" in summary
    # The pipeline ran whole: capture froze a corpus and
    # the separate grader process scored it.
    corpus = json.loads((out / "corpus.json").read_text())
    assert corpus["fixed_n"] == results["dc1"]["n"] == 6
    # Every capture entry carries the delivery record,
    # and the chunking really happened: caps hold, the
    # split is lossless, turns are accounted.
    entries = _entries(out)
    assert entries
    assert all("chunked_delivery" in e for e in entries)
    records = [e["chunked_delivery"] for e in entries]
    assert any(r["n_chunks"] >= 2 for r in records)
    for record in records:
        assert all(c <= 128 for c in record["chunk_bytes"])
        assert sum(record["chunk_bytes"]) == \
            record["perception_bytes"]
        assert len(record["delivery_turns"]) == \
            record["n_chunks"] - 1
        for turn in record["delivery_turns"]:
            assert turn["response_hash"].startswith(
                "sha256:")
    # Turn shapes on the wire: delivery turns are capped
    # at DELIVERY_MAX_TOKENS, nothing else carries a cap
    # (the final turn is the canonical request's shape —
    # uncapped), and multi-turn delivery means strictly
    # more chat calls than attempts.
    capped = [b for b in transport.chat_bodies
              if "max_tokens" in b]
    assert capped
    assert all(b["max_tokens"] == DELIVERY_MAX_TOKENS
               for b in capped)
    assert len(transport.chat_bodies) > len(entries)


def test_chunked_journal_run_with_series_named(tmp_path):
    out, results = _run(tmp_path, "named", {
        "fixture": True, "chunked_delivery": True,
        "series": SERIES_JOURNAL_CHUNKED,
        "items_per_workload": 1,
        "max_attempts_per_workload": 3},
        RecordingFixtureTransport())
    assert results["candidate"]["series"] == \
        SERIES_JOURNAL_CHUNKED
    assert results["candidate"][
        "perception_chunk_bytes"] == PERCEPTION_CHUNK_BYTES


def test_rate_guard_armed_in_journal_chunked_run(tmp_path):
    out, results = _run(tmp_path, "guarded", {
        "fixture": True, "chunked_delivery": True,
        "rate_guard": True,
        "items_per_workload": 1,
        "max_attempts_per_workload": 3},
        RecordingFixtureTransport())
    assert results["candidate"]["series"] == \
        SERIES_JOURNAL_CHUNKED
    # SI-152 telemetry rides on the entries: the guard
    # was armed and its (here unmeasured — the fixture
    # reports no usage) samples are persisted, not
    # invented.
    for entry in _entries(out):
        telemetry = entry["rate_guard_telemetry"]
        assert telemetry["armed"] is True
        assert telemetry["floor_tok_s"] > 0


def test_mid_delivery_failure_is_an_unscored_attempt(tmp_path):
    out, results = _run(tmp_path, "midfail", {
        "fixture": True,
        "chunked_delivery": {"perception_chunk_bytes": 128},
        "items_per_workload": 1,
        "max_attempts_per_workload": 3},
        FailSecondChatCallTransport())
    entries = _entries(out)
    failed = [e for e in entries
              if e["outcome"] == "transport-failed"]
    assert len(failed) == 1
    # The failed attempt still carries the series stamp:
    # an attempted, not-completed delivery record naming
    # the failing turn in its detail.
    stamp = failed[0]["chunked_delivery"]
    assert stamp["attempted"] is True
    assert stamp["completed"] is False
    assert "chunked delivery turn" in failed[0]["detail"]
    # Transport failures never enter N: the run still
    # captured its six items on later attempts.
    assert results["dc1"]["n"] == 6


# ---------------------------------------------------------------------------
# Resume guards — both directions, within-series accepted
# ---------------------------------------------------------------------------

def test_resume_chunked_state_refused_for_single_request(
        tmp_path):
    cfg = {"fixture": True,
           "chunked_delivery": {"perception_chunk_bytes": 128},
           "items_per_workload": 1,
           "max_attempts_per_workload": 3}
    out, _ = _run(tmp_path, "boundary", cfg,
                  RecordingFixtureTransport())
    plain = {"fixture": True, "items_per_workload": 1,
             "max_attempts_per_workload": 3}
    with pytest.raises(EvalRefused) as refused:
        run_eval({"candidate": plain}, str(out),
                 transport=RecordingFixtureTransport(),
                 log=_NO_LOG)
    assert SERIES_JOURNAL_CHUNKED in str(refused.value)


def test_resume_single_request_state_refused_for_chunked(
        tmp_path):
    plain = {"fixture": True, "items_per_workload": 1,
             "max_attempts_per_workload": 3}
    out, _ = _run(tmp_path, "boundary2", plain,
                  RecordingFixtureTransport())
    cfg = {"fixture": True, "chunked_delivery": True,
           "items_per_workload": 1,
           "max_attempts_per_workload": 3}
    with pytest.raises(EvalRefused) as refused:
        run_eval({"candidate": cfg}, str(out),
                 transport=RecordingFixtureTransport(),
                 log=_NO_LOG)
    assert "SI-123" in str(refused.value)


def test_resume_within_chunked_series_is_accepted(tmp_path):
    cfg = {"fixture": True,
           "chunked_delivery": {"perception_chunk_bytes": 128},
           "items_per_workload": 1,
           "max_attempts_per_workload": 3}
    out, _ = _run(tmp_path, "within", cfg,
                  RecordingFixtureTransport())
    entries_before = len(_entries(out))
    results = run_eval({"candidate": cfg}, str(out),
                       transport=RecordingFixtureTransport(),
                       log=_NO_LOG)
    # Completed workloads are not re-attempted: the log
    # does not grow, and the run reports its corpus.
    assert len(_entries(out)) == entries_before
    assert results["dc1"]["n"] == 6
    assert results["provenance"][
        "resumed_from_persisted_corpus"] is True


# ---------------------------------------------------------------------------
# Default-off pins — the SI-123 path, byte for byte
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("extra", [
    {},
    {"chunked_delivery": False},
])
def test_default_off_journal_run_is_the_si123_path(
        tmp_path, extra):
    candidate = {"fixture": True, "items_per_workload": 1,
                 "max_attempts_per_workload": 3}
    candidate.update(extra)
    transport = RecordingFixtureTransport()
    out, results = _run(tmp_path, "plain", candidate,
                        transport)
    entries = _entries(out)
    assert entries
    # No delivery record, no guard telemetry, one POST
    # per attempt, no capped request on the wire.
    assert all("chunked_delivery" not in e for e in entries)
    assert all("rate_guard_telemetry" not in e
               for e in entries)
    assert len(transport.chat_bodies) == len(entries)
    assert all("max_tokens" not in b
               for b in transport.chat_bodies)
    # No series fields anywhere in the documents, and
    # the slice string is SI-123's exactly.
    assert "series" not in results["candidate"]
    assert "delivery" not in results["candidate"]
    assert "series" not in results["provenance"]
    assert results["slice"] == SLICE
    summary = (out / "summary.md").read_text()
    assert "## Series" not in summary
