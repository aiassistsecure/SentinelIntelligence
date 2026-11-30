"""SI-137 (FS-BASELINE-RUN) — the plain-filesystem
baseline's dedicated serving.

SI-136's plain-filesystem capture ran against the shared
gaia node's single-slot serving and transport-failed in
queue (docs/SI-136-baselines.md §2). These tests price the
SI-137 seam, not a candidate: the trained-template
serving command, the ``GET /props`` served-template
verification (refuses loudly on mismatch), and the
``dedicated_serving`` fs mode driven end to end through a
stub transport with the spawn stubbed (a test double —
NOT a machine learning model, and no real server is
spawned). The live completion run is evidence in
``docs/SI-136-baselines.md`` (SI-137 completion section),
not pytest.
"""
from __future__ import annotations

import json
import os

import pytest

from si.bundle import sha256_hex
from si.gaia import eval_baselines
from si.gaia.conformance_capture import (
    NO_RESIDENCY_GUARD_STATE)
from si.gaia.eval_baselines import (
    MODE_PLAIN_FILESYSTEM, trained_serving_command,
    verify_served_template)
from si.gaia.eval_harness import EvalRefused, run_eval
from si.gaia.propose_measure import REPLAY_WORKLOADS_V2

TRAINED_TEMPLATE = "{% stub trained template, v13 %}"


class DedicatedStubTransport:
    """A stub standing in for the dedicated serving only:
    ``/v1/models``, ``/props``, ``/v1/chat/completions``.
    There is deliberately NO residency endpoint — a
    harness-spawned serving has no node residency, and
    any poll of one is an assertion failure. Chat replies
    rotate distinct valid §8 documents; every chat
    request body is recorded."""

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


class FakeProc:
    """A spawned-serving test double: alive until
    terminated, records that it was stopped."""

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


def _stub_spawn(monkeypatch):
    proc = FakeProc()
    seen = {}

    def fake_spawn(**kwargs):
        seen.update(kwargs)
        return proc, eval_baselines.trained_serving_command(
            binary=kwargs["binary"],
            gguf_path=kwargs["gguf_path"],
            port=kwargs["port"],
            template_file=kwargs["template_file"])

    monkeypatch.setattr(
        eval_baselines, "spawn_trained_serving", fake_spawn)
    return proc, seen


# ---------------------------------------------------------------------------
# The trained-template serving command
# ---------------------------------------------------------------------------

def test_trained_serving_command_carries_trained_template():
    cmd = trained_serving_command(
        binary="/bin/llama-server", gguf_path="/m.gguf",
        port=43211, template_file="/t/chat-template.jinja")
    # The whole point of the SI-137 serving: the trained
    # template is IN the command — the exact opposite of
    # the frozen-base stock command's deliberate omission.
    assert cmd[cmd.index("--chat-template-file") + 1] == \
        "/t/chat-template.jinja"
    assert "--jinja" in cmd
    assert cmd[cmd.index("-m") + 1] == "/m.gguf"
    assert cmd[cmd.index("--port") + 1] == "43211"
    assert cmd[cmd.index("-c") + 1] == "4096"
    assert cmd[cmd.index("--parallel") + 1] == "1"


# ---------------------------------------------------------------------------
# Served-template verification — refuses loudly
# ---------------------------------------------------------------------------

def test_verify_served_template_accepts_the_trained_hash():
    stub = DedicatedStubTransport()
    digest = verify_served_template(
        "http://stub-inference",
        expected_sha256=sha256_hex(
            TRAINED_TEMPLATE.encode("utf-8")),
        transport=stub)
    assert digest == sha256_hex(
        TRAINED_TEMPLATE.encode("utf-8"))


def test_verify_served_template_refuses_a_mismatch():
    stub = DedicatedStubTransport(
        template="{% some other template entirely %}")
    with pytest.raises(EvalRefused) as excinfo:
        verify_served_template(
            "http://stub-inference",
            expected_sha256=sha256_hex(
                TRAINED_TEMPLATE.encode("utf-8")),
            transport=stub)
    assert "refusal" in str(excinfo.value)


def test_verify_served_template_refuses_a_missing_template():
    stub = DedicatedStubTransport(template=None)
    stub.template = None
    with pytest.raises(EvalRefused):
        verify_served_template(
            "http://stub-inference",
            expected_sha256=sha256_hex(
                TRAINED_TEMPLATE.encode("utf-8")),
            transport=stub)


# ---------------------------------------------------------------------------
# The dedicated_serving fs mode, end to end over the stub
# ---------------------------------------------------------------------------

def test_dedicated_fs_mode_end_to_end(tmp_path, monkeypatch):
    template_file = tmp_path / "chat-template-v13.jinja"
    template_file.write_text(TRAINED_TEMPLATE,
                             encoding="utf-8")
    proc, seen = _stub_spawn(monkeypatch)
    stub = DedicatedStubTransport()
    out = tmp_path / "fs-dedicated-run"
    results = run_eval(
        _dedicated_config(tmp_path, template_file),
        str(out), transport=stub, log=lambda *a: None)
    cand = results["candidate"]
    assert cand["mode"] == MODE_PLAIN_FILESYSTEM
    # No node residency exists for a spawned serving: the
    # guard never ran and the identity says so.
    assert cand["residency_base"] is None
    assert stub.residency_calls == 0
    capture_log = json.loads(
        (out / "capture-log.json").read_text())
    assert capture_log["entries"]
    assert all(
        e["residency_state"] == NO_RESIDENCY_GUARD_STATE
        for e in capture_log["entries"])
    # The serving arrangement is in the provenance, with
    # the /props-measured template hash.
    serving = results["provenance"]["dedicated_serving"]
    assert serving["served_template_sha256_props"] == \
        sha256_hex(TRAINED_TEMPLATE.encode("utf-8"))
    assert serving["expected_template_sha256"] == \
        serving["served_template_sha256_props"]
    assert "--chat-template-file" in serving["command"]
    assert "SI-137" in results["slice"]
    # The spawn was the trained serving over the named
    # GGUF + template, and it was stopped after capture.
    assert seen["gguf_path"] == "/stub/model.gguf"
    assert seen["template_file"] == str(template_file)
    assert proc.stopped
    # The capture itself is the fs baseline's: contract
    # rendering over plain files, all workloads covered.
    corpus = json.loads((out / "corpus.json").read_text())
    assert corpus["fixed_n"] == len(REPLAY_WORKLOADS_V2)
    state_dir = os.path.join(
        str(out), "capture", "fs-state")
    assert os.path.isfile(
        os.path.join(state_dir, "experiences.jsonl"))
    for root, _dirs, files in os.walk(str(out)):
        assert "manifest.json" not in files


def test_dedicated_fs_mode_template_mismatch_refuses(
        tmp_path, monkeypatch):
    template_file = tmp_path / "chat-template-v13.jinja"
    template_file.write_text(TRAINED_TEMPLATE,
                             encoding="utf-8")
    proc, _seen = _stub_spawn(monkeypatch)
    stub = DedicatedStubTransport(
        template="{% the serving applies something else %}")
    with pytest.raises(EvalRefused):
        run_eval(
            _dedicated_config(tmp_path, template_file),
            str(tmp_path / "fs-mismatch-run"),
            transport=stub, log=lambda *a: None)
    # Refused before any attempt — and the spawned
    # serving was stopped, not left running.
    assert stub.chat_calls == 0
    assert proc.stopped


def test_dedicated_fs_mode_requires_the_spawn_inputs(
        tmp_path):
    template_file = tmp_path / "chat-template-v13.jinja"
    template_file.write_text(TRAINED_TEMPLATE,
                             encoding="utf-8")
    cfg = _dedicated_config(tmp_path, template_file)
    del cfg["candidate"]["llama_server_binary"]
    with pytest.raises(EvalRefused):
        run_eval(cfg, str(tmp_path / "fs-nobin-run"),
                 transport=DedicatedStubTransport(),
                 log=lambda *a: None)
