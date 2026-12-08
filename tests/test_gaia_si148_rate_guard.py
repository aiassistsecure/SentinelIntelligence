"""SI-148 (RATE-GUARD): the capture harness's stall/rate
guard.

OFFLINE ONLY. No network, no node, no live attempt: the
guard is exercised over stub transports whose reported
usage and (real, short) sleeps produce measured rates
on both sides of the floor derived in
docs/SI-148-rate-guard.md. Honesty labels pinned here:
§18.3 NOT earned; the guard fabricates no capture,
extends no budget, changes no scoring, and never masks
a genuine transport failure.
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
from si.gaia.rate_guard import (
    BACKOFF_BASE_S, BACKOFF_CAP_S, COLLAPSED_RATES_TOK_S,
    DESIGN_RATE_TOK_S, RATE_FLOOR_TOK_S, SUSTAINED_TURNS,
    RateGuard, RateGuardAbort)


# -- The floor's derivation, against the recorded numbers ---

def test_floor_is_half_the_si145_design_rate():
    assert RATE_FLOOR_TOK_S == DESIGN_RATE_TOK_S / 2
    assert DESIGN_RATE_TOK_S == 1.2


def test_floor_sits_clear_of_both_measured_regimes():
    # Every collapsed segment SI-145 measured is far
    # below the floor; the design rate is 2x above it.
    assert max(COLLAPSED_RATES_TOK_S) == 0.18
    assert RATE_FLOOR_TOK_S > 3 * max(COLLAPSED_RATES_TOK_S)
    assert RATE_FLOOR_TOK_S < DESIGN_RATE_TOK_S


def test_floor_matches_the_si145_envelope_arithmetic():
    # SI-145 §4.2: 360 tokens inside the window at the
    # design rate. At the floor, those 360 tokens take
    # the full 600 s window — capture of a design-sized
    # request is arithmetically impossible below it.
    assert 360 / RATE_FLOOR_TOK_S == 600.0
    assert 360 / DESIGN_RATE_TOK_S == 300.0


# -- Guard units ---------------------------------------------

def test_observe_measures_reported_tokens_over_latency():
    guard = RateGuard()
    sample = guard.observe(total_tokens=1200,
                           latency_ms=1_000_000)
    assert sample == {"rate_tok_s": 1.2,
                      "latency_ms": 1_000_000,
                      "total_tokens": 1200, "measured": True}
    assert not guard.collapsed


def test_single_slow_turn_never_collapses():
    guard = RateGuard()
    guard.observe(total_tokens=1, latency_ms=10_000)  # 0.1
    assert not guard.collapsed
    # A healthy turn resets the sustained run.
    guard.observe(total_tokens=1200, latency_ms=1000)
    guard.observe(total_tokens=1, latency_ms=10_000)
    assert not guard.collapsed


def test_sustained_collapse_collapses():
    guard = RateGuard()
    for _ in range(SUSTAINED_TURNS):
        guard.observe(total_tokens=7, latency_ms=100_000)
    assert guard.collapsed
    summary = guard.summary()
    assert summary["floor_tok_s"] == RATE_FLOOR_TOK_S
    assert summary["measured_turns"] == SUSTAINED_TURNS
    assert all(r < RATE_FLOOR_TOK_S
               for r in summary["rates_tok_s"])


def test_unmeasured_turns_neither_count_nor_reset():
    guard = RateGuard()
    guard.observe(total_tokens=1, latency_ms=10_000)
    sample = guard.observe(total_tokens=None,
                           latency_ms=10_000)
    assert sample["measured"] is False
    assert sample["rate_tok_s"] is None
    # The unmeasured turn did not reset the run: one more
    # measured below-floor turn completes the window.
    guard.observe(total_tokens=1, latency_ms=10_000)
    assert guard.collapsed
    assert guard.summary()["unmeasured_turns"] == 1


def test_backoff_doubles_from_base_and_caps():
    guard = RateGuard()
    seen = [guard.note_abort() for _ in range(5)]
    assert seen == [BACKOFF_BASE_S, BACKOFF_BASE_S * 2,
                    BACKOFF_BASE_S * 4, BACKOFF_CAP_S,
                    BACKOFF_CAP_S]
    assert guard.summary()["aborts"] == 5


# -- Delivery level ------------------------------------------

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


class _UsageTransport:
    """Replies with distinct content and a fixed reported
    usage; optionally sleeps so the measured rate lands
    where the test needs it."""

    def __init__(self, *, prompt_tokens, completion_tokens,
                 sleep_s=0.0):
        self.bodies = []
        self.usage = {"prompt_tokens": prompt_tokens,
                       "completion_tokens": completion_tokens}
        self.sleep_s = sleep_s

    def __call__(self, method, url, *, json_body=None,
                 timeout_s=5.0):
        self.bodies.append(json_body)
        if self.sleep_s:
            time.sleep(self.sleep_s)
        return 200, json.dumps({
            "choices": [{"message": {
                "content": f"reply-{len(self.bodies)}"}}],
            "usage": self.usage}).encode()


def test_delivery_aborts_on_sustained_collapse():
    # 1 reported token over a real 2 s turn: 0.5 tok/s,
    # below the 0.60 floor. Two such turns abort.
    stub = _UsageTransport(prompt_tokens=0, completion_tokens=1,
                           sleep_s=2.0)
    guard = RateGuard()
    with pytest.raises(RateGuardAbort) as excinfo:
        deliver_chunked_request(
            stub, "http://stub/v1/chat/completions",
            _canonical_request(_perception()),
            chunk_bytes=256, timeout_s=30.0,
            rate_guard=guard)
    exc = excinfo.value
    assert "unspent" in str(exc)
    assert exc.summary["aborts"] == 1
    assert len(exc.summary["rates_tok_s"]) == SUSTAINED_TURNS
    assert all(r < RATE_FLOOR_TOK_S
               for r in exc.summary["rates_tok_s"])
    # The partial record rides on the abort, with the
    # measured sample stamped per turn.
    assert exc.record["rate_guard"]["aborts"] == 1
    assert all(
        t["rate_guard"]["measured"]
        for t in exc.record["delivery_turns"])


def test_delivery_at_healthy_rate_proceeds_untouched():
    stub = _UsageTransport(prompt_tokens=10_000,
                           completion_tokens=32)
    guard = RateGuard()
    status, raw, record = deliver_chunked_request(
        stub, "http://stub/v1/chat/completions",
        _canonical_request(_perception()),
        chunk_bytes=256, timeout_s=5.0, rate_guard=guard)
    assert status == 200
    assert json.loads(raw)["choices"][0]["message"][
        "content"] == f"reply-{record['n_chunks']}"
    assert not guard.collapsed
    assert all(
        t["rate_guard"]["measured"]
        and t["rate_guard"]["rate_tok_s"] > RATE_FLOOR_TOK_S
        for t in record["delivery_turns"])


def test_delivery_without_usage_is_unmeasured_never_aborted():
    class NoUsage:
        def __init__(self):
            self.bodies = []

        def __call__(self, method, url, *, json_body=None,
                     timeout_s=5.0):
            self.bodies.append(json_body)
            return 200, json.dumps({"choices": [{"message": {
                "content": f"reply-{len(self.bodies)}"}}]}
            ).encode()

    guard = RateGuard()
    status, _raw, record = deliver_chunked_request(
        NoUsage(), "http://stub/v1/chat/completions",
        _canonical_request(_perception()),
        chunk_bytes=256, timeout_s=5.0, rate_guard=guard)
    assert status == 200
    assert all(t["rate_guard"]["measured"] is False
               for t in record["delivery_turns"])
    assert guard.summary()["measured_turns"] == 0


# -- Capture level -------------------------------------------

def _doc(reason):
    return json.dumps({"proposal": {
        "version": 1,
        "intents": [{"tool": "fs_list", "args": {"path": "."},
                     "reason": reason, "depends_on": [],
                     "ordering_key": None}],
        "task_signal": None}})


class _CaptureTransport:
    """Answers /v1/models, the residency poll, and chat
    completions. Chat behaviour is the test's: healthy
    usage, collapsed usage (1 token over a real 2 s
    sleep), or healthy turns then a dropped connection
    on every third chat call."""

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
            if self.mode == "collapsed":
                time.sleep(2.0)
                usage = {"prompt_tokens": 0,
                         "completion_tokens": 1}
            else:
                usage = {"prompt_tokens": 10_000,
                         "completion_tokens": 32}
            return 200, json.dumps({
                "choices": [{"message": {"content": _doc(
                    f"call {self.chat_calls} lists the root")}}],
                "usage": usage}).encode()
        raise AssertionError(f"unexpected URL {url}")


def _capture(tmp_path, transport, guard, **kw):
    call = {"items_per_workload": 1,
            "max_attempts_per_workload": 2}
    call.update(kw)
    return capture_corpus(
        str(tmp_path), inference_base="http://fake-inference",
        residency_base="http://fake-residency",
        transport=transport, log=lambda *a: None,
        chunked_delivery=make_chunked_delivery(
            64, rate_guard=guard), **call)


def test_capture_collapse_abort_leaves_budget_unspent(tmp_path):
    transport = _CaptureTransport("collapsed")
    guard = RateGuard()
    snapshots = []
    with pytest.raises(RateGuardHalt) as excinfo:
        _capture(tmp_path, transport, guard,
                 on_progress=lambda c, lg: snapshots.append(
                     (c, lg)))
    assert "no attempt spent" in str(excinfo.value)
    # No capture-log entry and no corpus item exists for
    # the aborted attempt — on resume its budget is the
    # full original budget, re-derived from the log's
    # entries. (SI-152: the progress payloads now carry
    # the halt itself under "rate_guard_halts" — a halt
    # record, not an entry; the SI-152 suite pins that
    # shape. The unspent accounting here is unchanged.)
    assert snapshots
    assert all(lg["entries"] == [] for _c, lg in snapshots)
    assert all(c["items"] == [] for c, _lg in snapshots)
    assert guard.summary()["aborts"] == 1


def test_capture_healthy_rate_records_normally(tmp_path):
    transport = _CaptureTransport("healthy")
    guard = RateGuard()
    corpus, log = _capture(tmp_path, transport, guard)
    assert corpus["fixed_n"] == len(V2_WORKLOADS)
    assert all(e["outcome"] == "captured"
               for e in log["entries"])
    assert all(
        t["rate_guard"]["measured"]
        for e in log["entries"]
        for t in e["chunked_delivery"]["delivery_turns"])
    assert not guard.collapsed


def test_capture_transport_failure_after_healthy_rate_still_spent(
        tmp_path):
    # Two healthy measured delivery turns, then the
    # connection drops: a genuine failure, priced
    # exactly as before SI-148 — recorded
    # transport-failed and spent, never converted into
    # a rate-guard abort.
    transport = _CaptureTransport("drop-third")
    guard = RateGuard()
    corpus, log = _capture(
        tmp_path, transport, guard, max_attempts_per_workload=1)
    assert corpus["fixed_n"] == 0
    assert len(log["entries"]) == len(V2_WORKLOADS)
    assert all(e["outcome"] == "transport-failed"
               for e in log["entries"])
    assert all("turn 3" in e["detail"]
               for e in log["entries"])
    assert all(i["transport_failed"]
               for i in corpus["items"])
    assert guard.summary()["aborts"] == 0
