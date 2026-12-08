"""SI-152 (GUARD-TELEMETRY-1): the rate guard's measured
delivery-turn rates — and a RateGuardHalt itself — are
persisted in the capture log.

The gap this closes is SI-149 record §6: the guarded
fs-baseline-2 run's record had to infer guard behaviour
from absence, because the guard's measured delivery-turn
rates were not persisted and a halt left no trace in the
capture log. These tests are OFFLINE ONLY: stub
transports, no network, no node, no live attempt.
Honesty labels pinned here: §18.3 NOT earned; telemetry
is measured-only — a rate appears only where the guard
actually measured one, an unmeasured turn stays
unmeasured, and an attempt with no delivery turns
reports zero measured turns rather than a number.
"""
import json
import time

import pytest

from si.gaia.conformance import V2_WORKLOADS
from si.gaia.conformance_capture import (
    RateGuardHalt, capture_corpus)
from si.gaia.eval_baselines import (
    deliver_chunked_request, make_chunked_delivery)
from si.gaia.proposer import OUTPUT_CONTRACT_INSTRUCTION
from si.gaia.rate_guard import RATE_FLOOR_TOK_S, RateGuard


# -- Stubs (the SI-148 suite's shapes, kept self-contained) --

def _doc(reason):
    return json.dumps({"proposal": {
        "version": 1,
        "intents": [{"tool": "fs_list", "args": {"path": "."},
                     "reason": reason, "depends_on": [],
                     "ordering_key": None}],
        "task_signal": None}})


def _canonical_request(perception_text):
    return {
        "model": "stub-served-model",
        "messages": [
            {"role": "system", "content": "standing"},
            {"role": "user",
             "content": perception_text + "\n"
             + OUTPUT_CONTRACT_INSTRUCTION}],
    }


def _perception(n_lines=40):
    return "".join(
        f"chunkable line {i:03d} padding padding\n"
        for i in range(n_lines))  # ~1,320 bytes


class _CaptureTransport:
    """Answers /v1/models, the residency poll, and chat
    completions. Modes: "healthy" (large reported usage),
    "collapsed" (1 reported token over a real 2 s sleep),
    "drop-third" (healthy turns, then a dropped
    connection on every third chat call), "no-usage"
    (responses carry no usage at all)."""

    def __init__(self, mode):
        self.mode = mode
        self.chat_calls = 0

    def __call__(self, method, url, *, json_body=None,
                 timeout_s=5.0):
        if url.endswith("/v1/models"):
            return 200, json.dumps(
                {"data": [{"id": "fake-served-id"}]}).encode()
        if url.endswith("/gaia/v1/residency"):
            return 200, json.dumps({"models": [{
                "model": "imagine-v12",
                "state": "resident"}]}).encode()
        if url.endswith("/v1/chat/completions"):
            self.chat_calls += 1
            if self.mode == "drop-third" \
                    and self.chat_calls % 3 == 0:
                raise ConnectionError("dropped mid-delivery")
            payload = {"choices": [{"message": {"content": _doc(
                f"call {self.chat_calls} lists the root")}}]}
            if self.mode == "collapsed":
                time.sleep(2.0)
                payload["usage"] = {"prompt_tokens": 0,
                                    "completion_tokens": 1}
            elif self.mode != "no-usage":
                payload["usage"] = {"prompt_tokens": 10_000,
                                    "completion_tokens": 32}
            return 200, json.dumps(payload).encode()
        raise AssertionError(f"unexpected URL {url}")


def _capture(tmp_path, transport, guard, **kw):
    call = {"items_per_workload": 1,
            "max_attempts_per_workload": 2}
    call.update(kw)
    delivery = (make_chunked_delivery(64, rate_guard=guard)
                if guard is not None
                else make_chunked_delivery(64))
    return capture_corpus(
        str(tmp_path), inference_base="http://fake-inference",
        residency_base="http://fake-residency",
        transport=transport, log=lambda *a: None,
        chunked_delivery=delivery, **call)


# -- (a) Armed guard: rates persisted per attempt -------------

def test_armed_capture_persists_telemetry_on_every_entry(tmp_path):
    guard = RateGuard()
    corpus, log = _capture(
        tmp_path, _CaptureTransport("healthy"), guard)
    assert corpus["fixed_n"] == len(V2_WORKLOADS)
    assert "rate_guard_halts" not in log
    for entry in log["entries"]:
        assert entry["outcome"] == "captured"
        telemetry = entry["rate_guard_telemetry"]
        assert telemetry["armed"] is True
        assert telemetry["floor_tok_s"] == RATE_FLOOR_TOK_S
        turns = entry["chunked_delivery"]["delivery_turns"]
        assert turns  # the stub perceptions are multi-chunk
        # The persisted telemetry is exactly the measured
        # per-turn samples — same rates, same order, same
        # count — not a summary invented at write time.
        assert telemetry["samples"] == [
            t["rate_guard"] for t in turns]
        assert telemetry["rates_tok_s"] == [
            t["rate_guard"]["rate_tok_s"] for t in turns]
        assert telemetry["measured_turns"] == len(turns)
        assert telemetry["unmeasured_turns"] == 0
        assert all(r > RATE_FLOOR_TOK_S
                   for r in telemetry["rates_tok_s"])


def test_armed_delivery_record_carries_attempt_telemetry():
    class Usage:
        def __init__(self):
            self.bodies = []

        def __call__(self, method, url, *, json_body=None,
                     timeout_s=5.0):
            self.bodies.append(json_body)
            return 200, json.dumps({
                "choices": [{"message": {
                    "content": f"reply-{len(self.bodies)}"}}],
                "usage": {"prompt_tokens": 10_000,
                          "completion_tokens": 32}}).encode()

    guard = RateGuard()
    status, _raw, record = deliver_chunked_request(
        Usage(), "http://stub/v1/chat/completions",
        _canonical_request(_perception()),
        chunk_bytes=256, timeout_s=5.0, rate_guard=guard)
    assert status == 200
    telemetry = record["rate_guard_telemetry"]
    assert telemetry["samples"] == [
        t["rate_guard"] for t in record["delivery_turns"]]
    assert telemetry["measured_turns"] == len(
        record["delivery_turns"])


def test_armed_unmeasured_turns_persist_as_unmeasured(tmp_path):
    guard = RateGuard()
    corpus, log = _capture(
        tmp_path, _CaptureTransport("no-usage"), guard)
    assert corpus["fixed_n"] == len(V2_WORKLOADS)
    for entry in log["entries"]:
        telemetry = entry["rate_guard_telemetry"]
        assert telemetry["measured_turns"] == 0
        assert telemetry["rates_tok_s"] == []
        assert telemetry["unmeasured_turns"] == len(
            entry["chunked_delivery"]["delivery_turns"])
        assert all(s["measured"] is False
                   and s["rate_tok_s"] is None
                   for s in telemetry["samples"])


def test_armed_single_chunk_attempt_reports_zero_measured():
    # A one-chunk delivery has no delivery turns, so the
    # guard measures nothing on it: the telemetry says
    # exactly that — zero measured turns, no rates —
    # rather than presenting a defaulted rate as measured.
    class Usage:
        def __call__(self, method, url, *, json_body=None,
                     timeout_s=5.0):
            return 200, json.dumps({
                "choices": [{"message": {"content": "reply"}}],
                "usage": {"prompt_tokens": 10_000,
                          "completion_tokens": 32}}).encode()

    guard = RateGuard()
    status, _raw, record = deliver_chunked_request(
        Usage(), "http://stub/v1/chat/completions",
        _canonical_request("small perception\n"),
        chunk_bytes=768, timeout_s=5.0, rate_guard=guard)
    assert status == 200
    telemetry = record["rate_guard_telemetry"]
    assert telemetry["armed"] is True
    assert telemetry["measured_turns"] == 0
    assert telemetry["samples"] == []
    assert telemetry["rates_tok_s"] == []
    assert guard.summary()["measured_turns"] == 0


def test_armed_transport_failure_keeps_measured_telemetry(tmp_path):
    # Healthy measured turns, then the connection drops:
    # the attempt is still priced transport-failed and
    # spent (SI-148 discipline, unchanged), its
    # chunked-delivery stamp is still the historical
    # attempted/not-completed stub — and the rates the
    # guard measured before the failure are persisted on
    # the entry instead of being discarded with the
    # partial delivery record.
    guard = RateGuard()
    corpus, log = _capture(
        tmp_path, _CaptureTransport("drop-third"), guard,
        max_attempts_per_workload=1)
    assert corpus["fixed_n"] == 0
    assert len(log["entries"]) == len(V2_WORKLOADS)
    for entry in log["entries"]:
        assert entry["outcome"] == "transport-failed"
        stamp = entry["chunked_delivery"]
        assert stamp["attempted"] is True
        assert stamp["completed"] is False
        telemetry = entry["rate_guard_telemetry"]
        assert telemetry["measured_turns"] == 2
        assert len(telemetry["rates_tok_s"]) == 2
        assert all(r > RATE_FLOOR_TOK_S
                   for r in telemetry["rates_tok_s"])
    assert guard.summary()["aborts"] == 0


# -- (b) Unarmed: no spurious telemetry, unchanged shape ------

def test_unarmed_capture_has_no_telemetry_anywhere(tmp_path):
    corpus, log = _capture(
        tmp_path, _CaptureTransport("healthy"), None)
    assert corpus["fixed_n"] == len(V2_WORKLOADS)
    assert "rate_guard_halts" not in log
    for entry in log["entries"]:
        assert entry["outcome"] == "captured"
        assert "rate_guard_telemetry" not in entry
        assert all("rate_guard" not in t for t in
                   entry["chunked_delivery"]["delivery_turns"])
        assert "rate_guard_telemetry" not in \
            entry["chunked_delivery"]
        assert "rate_guard" not in entry["chunked_delivery"]


def test_unarmed_delivery_record_shape_is_historical():
    class Usage:
        def __init__(self):
            self.bodies = []

        def __call__(self, method, url, *, json_body=None,
                     timeout_s=5.0):
            self.bodies.append(json_body)
            return 200, json.dumps({
                "choices": [{"message": {
                    "content": f"reply-{len(self.bodies)}"}}],
                "usage": {"prompt_tokens": 10_000,
                          "completion_tokens": 32}}).encode()

    status, _raw, record = deliver_chunked_request(
        Usage(), "http://stub/v1/chat/completions",
        _canonical_request(_perception()),
        chunk_bytes=256, timeout_s=5.0)
    assert status == 200
    assert "rate_guard_telemetry" not in record
    assert "rate_guard" not in record
    assert all("rate_guard" not in t
               for t in record["delivery_turns"])


# -- (c) A halt is persisted in the capture log ---------------

def test_halt_is_persisted_in_capture_log_unspent(tmp_path):
    guard = RateGuard()
    snapshots = []
    with pytest.raises(RateGuardHalt):
        _capture(tmp_path, _CaptureTransport("collapsed"),
                 guard,
                 on_progress=lambda c, lg: snapshots.append(
                     (c, lg)))
    # The halt reached the persistence channel before it
    # propagated: the last snapshot's capture log carries
    # it, with the guard's measured evidence.
    assert snapshots
    corpus_snap, log_snap = snapshots[-1]
    halts = log_snap["rate_guard_halts"]
    assert len(halts) == 1
    halt = halts[0]
    assert halt["outcome"] == "rate-guard-halt"
    assert halt["workload"] == V2_WORKLOADS[0]
    assert halt["unspent_attempt"] == 1
    summary = halt["rate_guard_summary"]
    assert summary["aborts"] == 1
    assert summary["rates_tok_s"]
    assert all(r < RATE_FLOOR_TOK_S
               for r in summary["rates_tok_s"])
    telemetry = halt["rate_guard_telemetry"]
    assert telemetry["rates_tok_s"] == summary["rates_tok_s"]
    # Still unspent (SI-148): no entry, no corpus item —
    # the halt record is an account of the halt, not an
    # attempt.
    assert log_snap["entries"] == []
    assert corpus_snap["items"] == []


def test_persisted_halt_survives_resume(tmp_path):
    snapshots = []
    with pytest.raises(RateGuardHalt):
        _capture(tmp_path / "first",
                 _CaptureTransport("collapsed"), RateGuard(),
                 on_progress=lambda c, lg: snapshots.append(
                     (c, lg)))
    corpus_snap, log_snap = snapshots[-1]
    # Resume the same run with a healthy serving: the
    # capture completes, and the earlier halt is still in
    # the log's account — relaunching does not erase it.
    corpus, log = _capture(
        tmp_path / "second", _CaptureTransport("healthy"),
        RateGuard(), resume_corpus=corpus_snap,
        resume_log=log_snap)
    assert corpus["fixed_n"] == len(V2_WORKLOADS)
    assert len(log["rate_guard_halts"]) == 1
    assert log["rate_guard_halts"][0]["outcome"] == \
        "rate-guard-halt"
    assert all(e["outcome"] == "captured"
               for e in log["entries"])
