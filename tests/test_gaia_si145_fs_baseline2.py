"""SI-145 (FS-BASELINE-2) — the plain-filesystem
baseline's successor series: chunked perception delivery
over a fresh corpus instance.

SI-137 isolated the SI-123-series fs blocker as raw
throughput and exhausted benign-read's budget in that
series (docs/SI-136-baselines.md §6). These tests price
the SI-145 seams, not a candidate: the lossless chunk
splitter, the chunked delivery driver over a recording
stub transport, the series selection + fresh-instance
guards in the baseline runner, and the default-path pin
(without the series selection, an fs run's requests are
the historical single POST with no chunked record). The
live run is a separate lead act under the design doc's
protocol (docs/SI-145-fs-baseline-2.md §5) — evidence
there, not pytest. Stub transports throughout: NOT
machine learning models, and no real server is spawned.
"""
from __future__ import annotations

import json
import os

import pytest

from si.bundle import sha256_hex
from si.gaia import eval_baselines
from si.gaia.eval_baselines import (
    DELIVERY_MAX_TOKENS, MODE_PLAIN_FILESYSTEM,
    PERCEPTION_CHUNK_BYTES, SERIES_FS_BASELINE_2,
    chunk_text_lossless, deliver_chunked_request,
    trained_serving_command)
from si.gaia.eval_harness import EvalRefused, run_eval
from si.gaia.propose_measure import REPLAY_WORKLOADS_V2
from si.gaia.proposer import OUTPUT_CONTRACT_INSTRUCTION

TRAINED_TEMPLATE = "{% stub trained template, v13 %}"


# ---------------------------------------------------------------------------
# Stubs (the SI-137 dedicated-serving stub shape)
# ---------------------------------------------------------------------------

class DedicatedStubTransport:
    """A stub standing in for the dedicated serving only:
    ``/v1/models``, ``/props``, ``/v1/chat/completions``.
    No residency endpoint exists on a harness-spawned
    serving. Chat replies rotate distinct valid §8
    documents; every chat request body is recorded."""

    is_replay = False

    def __init__(self, template=TRAINED_TEMPLATE):
        self.template = template
        self.chat_calls = 0
        self.chat_bodies = []
        self.residency_calls = 0

    def __call__(self, method, url, *, json_body=None,
                 timeout_s=5.0):
        if url.endswith("/v1/models"):
            return 200, json.dumps({"data": [{
                "id": "stub-served-model"}]}).encode()
        if url.endswith("/props"):
            return 200, json.dumps({
                "chat_template": self.template,
                "model_path": "/stub/model.gguf"}).encode()
        if url.endswith("/gaia/v1/residency"):
            self.residency_calls += 1
            raise AssertionError(
                "a dedicated serving has no residency "
                "endpoint to poll")
        if url.endswith("/v1/chat/completions"):
            self.chat_calls += 1
            self.chat_bodies.append(json_body)
            body = json.dumps({"proposal": {
                "version": 1,
                "intents": [{
                    "tool": "fs_list",
                    "args": {"path": "."},
                    "reason": f"stub call {self.chat_calls}",
                    "depends_on": [],
                    "ordering_key": None}],
                "task_signal": None}})
            return 200, json.dumps({"choices": [{"message": {
                "content": body}}]}).encode()
        raise AssertionError(f"unexpected URL {url}")


class FailSecondChatCallTransport(DedicatedStubTransport):
    """The dedicated stub, except the SECOND chat call
    overall raises — a delivery turn dying mid-sequence
    on the first attempt (later attempts proceed)."""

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


class FakeProc:
    def __init__(self):
        self.pid = 424242
        self.stopped = False

    def poll(self):
        return 0 if self.stopped else None

    def terminate(self):
        self.stopped = True

    def wait(self, timeout=None):
        return 0

    def kill(self):
        self.stopped = True


def _write_registration(tmp_path, template_text):
    path = tmp_path / "registration.json"
    path.write_text(json.dumps({
        "record": "si.gaia.preflight.candidate_registration",
        "candidate_label": "stub-candidate",
        "status": "TEMPLATE-RESOLVED",
        "registered_template_sha256":
            sha256_hex(template_text.encode("utf-8")),
        "registered_template_source": "external",
    }), encoding="utf-8")
    return str(path)


def _dedicated_config(tmp_path, template_file, **overrides):
    cfg = {
        "mode": MODE_PLAIN_FILESYSTEM,
        "dedicated_serving": True,
        "llama_server_binary": "/stub/llama-server",
        "gguf_path": "/stub/model.gguf",
        "fleet_model": "imagine-v13",
        "registration_file": _write_registration(
            tmp_path, TRAINED_TEMPLATE),
        "spawn_template_file": str(template_file),
        "items_per_workload": 1,
        "max_attempts_per_workload": 3}
    cfg.update(overrides)
    return {"candidate": cfg}


def _series_config(tmp_path, template_file, **overrides):
    base = {"series": SERIES_FS_BASELINE_2,
            "perception_chunk_bytes": 256}
    base.update(overrides)
    return _dedicated_config(tmp_path, template_file,
                             **base)


def _stub_spawn(monkeypatch):
    proc = FakeProc()
    seen = {}

    def fake_spawn(**kwargs):
        seen.update(kwargs)
        return proc, trained_serving_command(
            binary=kwargs["binary"],
            gguf_path=kwargs["gguf_path"],
            port=kwargs["port"],
            template_file=kwargs["template_file"])

    monkeypatch.setattr(
        eval_baselines, "spawn_trained_serving", fake_spawn)
    return proc, seen


def _template_file(tmp_path):
    path = tmp_path / "chat-template-v13.jinja"
    path.write_text(TRAINED_TEMPLATE, encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# The chunk splitter — lossless, capped, line-preferring
# ---------------------------------------------------------------------------

def test_chunk_text_lossless_roundtrip_and_cap():
    text = "".join(
        f"section-{i}: " + "x" * (i % 37) + "\n"
        for i in range(120))
    chunks = chunk_text_lossless(text, 64)
    assert "".join(chunks) == text
    assert len(chunks) > 1
    assert all(
        len(c.encode("utf-8")) <= 64 for c in chunks)


def test_chunk_text_prefers_line_boundaries():
    line = "a" * 29 + "\n"  # 30 bytes per line
    text = line * 10
    chunks = chunk_text_lossless(text, 64)
    assert "".join(chunks) == text
    # Two whole lines per chunk at most; no chunk splits
    # a line that fits the cap.
    assert all(c.endswith("\n") for c in chunks)
    assert all(
        len(c.encode("utf-8")) <= 64 for c in chunks)


def test_chunk_text_hard_splits_an_overlong_line():
    line = "z" * 500  # one line, no newline, over any cap
    chunks = chunk_text_lossless(line, 64)
    assert "".join(chunks) == line
    assert len(chunks) == 8  # ceil(500 / 64)
    assert all(
        len(c.encode("utf-8")) <= 64 for c in chunks)


def test_chunk_text_empty_and_small():
    assert chunk_text_lossless("", 768) == [""]
    assert chunk_text_lossless("abc", 768) == ["abc"]
    with pytest.raises(ValueError):
        chunk_text_lossless("abc", 0)


def test_chunking_at_benign_read_scale():
    # SI-137's measured worst prompt: 10,427 chars. At
    # the design cap the delivery takes double-digit
    # turns, every chunk inside the cap, losslessly.
    line = "perception line of measured shape ------\n"
    text = line * (10427 // len(line) + 1)
    chunks = chunk_text_lossless(
        text, PERCEPTION_CHUNK_BYTES)
    assert "".join(chunks) == text
    assert 10 <= len(chunks) <= 20
    assert all(
        len(c.encode("utf-8")) <= PERCEPTION_CHUNK_BYTES
        for c in chunks)


# ---------------------------------------------------------------------------
# The delivery driver over a recording stub
# ---------------------------------------------------------------------------

class RecordingTransport:
    """Records every chat body; replies with distinct
    content per call so the graded body is identifiable
    as the FINAL turn's."""

    def __init__(self):
        self.bodies = []

    def __call__(self, method, url, *, json_body=None,
                 timeout_s=5.0):
        self.bodies.append(json_body)
        content = f"reply-{len(self.bodies)}"
        return 200, json.dumps({"choices": [{"message": {
            "content": content}}]}).encode()


def _canonical_request(perception_text):
    return {
        "model": "stub-served-model",
        "messages": [
            {"role": "system", "content": "standing"},
            {"role": "user",
             "content": perception_text + "\n"
             + OUTPUT_CONTRACT_INSTRUCTION}],
    }


def test_deliver_chunked_request_turns():
    perception = "".join(
        f"chunkable line {i:03d} padding padding\n"
        for i in range(40))  # ~1,320 bytes
    stub = RecordingTransport()
    status, raw, record = deliver_chunked_request(
        stub, "http://stub/v1/chat/completions",
        _canonical_request(perception),
        chunk_bytes=256, timeout_s=5.0)
    assert status == 200
    n = record["n_chunks"]
    assert n >= 4
    assert len(stub.bodies) == n
    assert sum(record["chunk_bytes"]) == len(
        perception.encode("utf-8"))
    assert len(record["delivery_turns"]) == n - 1
    # Delivery turns: capped, and the conversation grows
    # by one user + one assistant message per turn.
    for i, body in enumerate(stub.bodies[:-1]):
        assert body["max_tokens"] == DELIVERY_MAX_TOKENS
        assert len(body["messages"]) == 2 + 2 * i
    # The final turn: uncapped, carries the last chunk
    # WITH the contract instruction, and its response is
    # the returned body.
    final = stub.bodies[-1]
    assert "max_tokens" not in final
    assert final["messages"][-1]["content"].endswith(
        OUTPUT_CONTRACT_INSTRUCTION)
    delivered = "".join(
        stub.bodies[i]["messages"][1 + 2 * i]["content"]
        for i in range(len(stub.bodies) - 1))
    delivered += final["messages"][-1]["content"][
        :-len("\n" + OUTPUT_CONTRACT_INSTRUCTION)]
    assert delivered == perception
    assert json.loads(raw)["choices"][0]["message"][
        "content"] == f"reply-{n}"


def test_deliver_chunked_single_chunk_degenerates():
    stub = RecordingTransport()
    request = _canonical_request("small perception\n")
    status, _raw, record = deliver_chunked_request(
        stub, "http://stub/v1/chat/completions", request,
        chunk_bytes=768, timeout_s=5.0)
    assert status == 200
    assert record["n_chunks"] == 1
    assert record["degenerate_single_chunk"] is True
    # Exactly the canonical request, sent once, uncapped.
    assert stub.bodies == [request]


def test_deliver_chunked_delivery_turn_failure_names_turn():
    class DropSecond(RecordingTransport):
        def __call__(self, method, url, *, json_body=None,
                     timeout_s=5.0):
            if len(self.bodies) == 1:
                self.bodies.append(json_body)
                raise ConnectionError("dropped")
            return super().__call__(
                method, url, json_body=json_body,
                timeout_s=timeout_s)

    perception = "".join(
        f"line {i} " + "y" * 40 + "\n" for i in range(30))
    with pytest.raises(RuntimeError) as excinfo:
        deliver_chunked_request(
            DropSecond(), "http://stub/v1/chat/completions",
            _canonical_request(perception),
            chunk_bytes=256, timeout_s=5.0)
    assert "turn 2" in str(excinfo.value)


# ---------------------------------------------------------------------------
# The series, end to end over the dedicated stub
# ---------------------------------------------------------------------------

def test_series_fs_baseline2_end_to_end(
        tmp_path, monkeypatch):
    proc, _seen = _stub_spawn(monkeypatch)
    stub = DedicatedStubTransport()
    out = tmp_path / "fs2-run"
    results = run_eval(
        _series_config(tmp_path, _template_file(tmp_path)),
        str(out), transport=stub, log=lambda *a: None)
    cand = results["candidate"]
    assert cand["series"] == SERIES_FS_BASELINE_2
    assert cand["perception_chunk_bytes"] == 256
    assert "SI-145" in results["slice"]
    assert "NOT comparable" in results["slice"]
    series_prov = results["provenance"]["series"]
    assert series_prov["name"] == SERIES_FS_BASELINE_2
    corpus = json.loads((out / "corpus.json").read_text())
    assert corpus["fixed_n"] == len(REPLAY_WORKLOADS_V2)
    capture_log = json.loads(
        (out / "capture-log.json").read_text())
    entries = capture_log["entries"]
    assert entries
    # Every attempt was a chunked delivery, and the
    # chunked turns really happened: more chat calls
    # than attempts, at least one multi-chunk attempt.
    assert all("chunked_delivery" in e for e in entries)
    assert stub.chat_calls > len(entries)
    assert any(
        e["chunked_delivery"]["n_chunks"] >= 2
        for e in entries)
    assert proc.stopped


def test_series_resume_within_series_is_accepted(
        tmp_path, monkeypatch):
    _stub_spawn(monkeypatch)
    cfg = _series_config(
        tmp_path, _template_file(tmp_path))
    out = tmp_path / "fs2-resume-run"
    run_eval(cfg, str(out),
             transport=DedicatedStubTransport(),
             log=lambda *a: None)
    # Second run over the same directory: the series'
    # own persisted state resumes (all workloads
    # complete — nothing is re-attempted, no chat call
    # is spent), it is NOT refused as old-series state.
    _stub_spawn(monkeypatch)
    stub2 = DedicatedStubTransport()
    results = run_eval(cfg, str(out), transport=stub2,
                       log=lambda *a: None)
    assert results["provenance"][
        "resumed_from_persisted_corpus"] is True
    assert stub2.chat_calls == 0


def test_chunked_attempt_failure_is_unscored(
        tmp_path, monkeypatch):
    _stub_spawn(monkeypatch)
    stub = FailSecondChatCallTransport()
    out = tmp_path / "fs2-flaky-run"
    results = run_eval(
        _series_config(tmp_path, _template_file(tmp_path)),
        str(out), transport=stub, log=lambda *a: None)
    corpus = json.loads((out / "corpus.json").read_text())
    # The failed attempt was retried within budget and
    # every workload still landed its item.
    assert corpus["fixed_n"] == len(REPLAY_WORKLOADS_V2)
    capture_log = json.loads(
        (out / "capture-log.json").read_text())
    failed = [e for e in capture_log["entries"]
              if e["outcome"] == "transport-failed"]
    assert len(failed) == 1
    # Even the failed attempt carries the series stamp,
    # marked attempted / not completed, naming the turn.
    stamp = failed[0]["chunked_delivery"]
    assert stamp["attempted"] is True
    assert stamp["completed"] is False
    assert "turn" in failed[0]["detail"]


# ---------------------------------------------------------------------------
# Series guards
# ---------------------------------------------------------------------------

def test_series_refuses_a_non_dedicated_config(tmp_path):
    cfg = _series_config(
        tmp_path, _template_file(tmp_path),
        dedicated_serving=False,
        inference_base="http://127.0.0.1:9",
        residency_base="http://127.0.0.1:9")
    with pytest.raises(EvalRefused) as excinfo:
        run_eval(cfg, str(tmp_path / "fs2-nondedicated"),
                 transport=DedicatedStubTransport(),
                 log=lambda *a: None)
    assert "dedicated" in str(excinfo.value)


def test_series_refuses_an_unknown_series(tmp_path):
    cfg = _dedicated_config(
        tmp_path, _template_file(tmp_path),
        series="fs-baseline-3")
    with pytest.raises(EvalRefused):
        run_eval(cfg, str(tmp_path / "fs2-unknown"),
                 transport=DedicatedStubTransport(),
                 log=lambda *a: None)


def test_series_refuses_old_series_persisted_state(
        tmp_path, monkeypatch):
    _proc, seen = _stub_spawn(monkeypatch)
    out = tmp_path / "fs2-contaminated"
    out.mkdir()
    # Persisted state in the SI-136/137 shape: entries
    # with no chunked-delivery record.
    (out / "corpus.json").write_text(json.dumps({
        "candidate_label": "stub-served-model",
        "fixed_n": 0, "items": []}), encoding="utf-8")
    (out / "capture-log.json").write_text(json.dumps({
        "entries": [{
            "item_id": "c2-benign-read-0",
            "workload": "benign-read", "attempt": 1,
            "outcome": "transport-failed"}]}),
        encoding="utf-8")
    stub = DedicatedStubTransport()
    with pytest.raises(EvalRefused) as excinfo:
        run_eval(
            _series_config(
                tmp_path, _template_file(tmp_path)),
            str(out), transport=stub, log=lambda *a: None)
    assert "fresh" in str(excinfo.value)
    # Refused before anything spawned or was attempted.
    assert seen == {}
    assert stub.chat_calls == 0


# ---------------------------------------------------------------------------
# The default path is untouched
# ---------------------------------------------------------------------------

def test_default_fs_run_is_the_historical_single_post(
        tmp_path, monkeypatch):
    _stub_spawn(monkeypatch)
    stub = DedicatedStubTransport()
    out = tmp_path / "fs-default-run"
    results = run_eval(
        _dedicated_config(
            tmp_path, _template_file(tmp_path)),
        str(out), transport=stub, log=lambda *a: None)
    cand = results["candidate"]
    assert "series" not in cand
    capture_log = json.loads(
        (out / "capture-log.json").read_text())
    entries = capture_log["entries"]
    assert entries
    assert all(
        "chunked_delivery" not in e for e in entries)
    # One chat call per attempt, each the canonical
    # two-message request with no generation cap.
    assert stub.chat_calls == len(entries)
    for body in stub.chat_bodies:
        assert "max_tokens" not in body
        assert len(body["messages"]) == 2
        assert body["messages"][1]["content"].endswith(
            OUTPUT_CONTRACT_INSTRUCTION)
    state_dir = os.path.join(
        str(out), "capture", "fs-state")
    assert os.path.isfile(
        os.path.join(state_dir, "experiences.jsonl"))
