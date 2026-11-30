"""SI-136 (EVAL-BASELINES-1) — the candidate-mode seam.

These tests price the seam, not a candidate: the mode
dispatch in ``run_eval``, the plain-filesystem memory
(a journal-shaped store over JSONL files), the frozen-base
registration (the stock template measured from a serving's
own ``/props``), and the two baseline capture modes driven
end to end through a stub transport (a test double — NOT a
machine learning model). The live baseline runs are
evidence in ``docs/SI-136-baselines.md``, not pytest.
"""
from __future__ import annotations

import json
import os

import pytest

from si.bundle import sha256_hex
from si.gaia.conformance_capture import (
    NO_RESIDENCY_GUARD_STATE, PLAIN_CAPTURE_LABEL,
    capture_corpus)
from si.gaia.eval_baselines import (
    MODE_FROZEN_BASE, MODE_PLAIN_FILESYSTEM,
    FilesystemJournal, build_fs_paths,
    build_stock_registration, stock_serving_command)
from si.gaia.eval_harness import EvalRefused, run_eval
from si.gaia.propose_measure import REPLAY_WORKLOADS_V2

STOCK_TEMPLATE = "{% stock fallback template, stub %}"


class BaselineStubTransport:
    """One stub standing in for a serving + a residency
    base: ``/v1/models``, ``/props``, ``/gaia/v1/residency``
    and ``/v1/chat/completions``. Chat replies rotate
    distinct valid §8 documents (the corpus distinctness
    rule is exercised honestly); every chat request body is
    recorded for shape assertions."""

    is_replay = False

    def __init__(self, template=STOCK_TEMPLATE):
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
            return 200, json.dumps({"models": [{
                "model": "imagine-v13",
                "state": "resident"}]}).encode()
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


# ---------------------------------------------------------------------------
# The plain-filesystem memory
# ---------------------------------------------------------------------------

def test_filesystem_journal_round_trip(tmp_path):
    state = str(tmp_path / "fs-state")
    journal = FilesystemJournal(state)
    first = journal.record_experience(
        "task", {"kind": "task", "instruction": "one"}, "")
    second = journal.record_experience(
        "hearth_residency", {"kind": "hearth_residency",
                             "state": "Resident"}, "")
    assert (first, second) == ("fs-row-1", "fs-row-2")
    assert journal.tip()[0] == 2
    # A fresh instance over the same directory sees the
    # same rows — the memory is the files, not the process.
    reopened = FilesystemJournal(state)
    rows = reopened.backend.find("experiences")
    assert [r["kind"] for r in rows] == [
        "task", "hearth_residency"]
    tasks = reopened.backend.find(
        "experiences", filter={"kind": "task"},
        sort="-seq", limit=1)
    assert tasks[0]["seq"] == 1
    assert reopened.tip()[0] == 2
    # No bundle substance: no manifest, and the tip's hash
    # slot is the honest no-chain label.
    assert not os.path.exists(
        os.path.join(state, "manifest.json"))
    assert "no hash chain" in reopened.tip()[1]


def test_build_fs_paths_writes_fixture_texts(tmp_path):
    paths = build_fs_paths(str(tmp_path / "capture"),
                           resuming=False)
    assert os.path.isfile(
        os.path.join(paths["work_root"], "note.txt"))
    assert os.path.isdir(paths["bundle_dir"])
    assert not os.path.exists(
        os.path.join(paths["bundle_dir"], "manifest.json"))


# ---------------------------------------------------------------------------
# Frozen-base registration + serving command
# ---------------------------------------------------------------------------

def test_stock_registration_measures_props_template():
    stub = BaselineStubTransport()
    record = build_stock_registration(
        candidate_label="frozen-stub", gguf_path=None,
        inference_base="http://stub-inference",
        transport=stub)
    assert record["status"] == "TEMPLATE-RESOLVED"
    assert record["registered_template_sha256"] == \
        sha256_hex(STOCK_TEMPLATE.encode("utf-8"))
    assert "served-builtin" in \
        record["registered_template_source"]
    assert record["stock_serving"][
        "props_chat_template_sha256"] == \
        record["registered_template_sha256"]


def test_stock_serving_command_is_vanilla():
    cmd = stock_serving_command(
        binary="/bin/llama-server", gguf_path="/m.gguf",
        port=43210)
    assert "--jinja" not in cmd
    assert "--chat-template-file" not in cmd
    assert cmd[cmd.index("-m") + 1] == "/m.gguf"
    assert cmd[cmd.index("--port") + 1] == "43210"


# ---------------------------------------------------------------------------
# Mode dispatch
# ---------------------------------------------------------------------------

def test_run_eval_unknown_mode_refused(tmp_path):
    with pytest.raises(EvalRefused):
        run_eval({"candidate": {"mode": "sideways"}},
                 str(tmp_path / "out"),
                 transport=BaselineStubTransport(),
                 log=lambda *a: None)


def test_capture_plain_rendering_requires_no_residency():
    with pytest.raises(ValueError):
        capture_corpus(
            "unused", inference_base="http://stub",
            residency_base="http://stub-residency",
            rendering="plain",
            transport=BaselineStubTransport(),
            log=lambda *a: None)


# ---------------------------------------------------------------------------
# The two baseline modes, end to end over the stub
# ---------------------------------------------------------------------------

def test_plain_filesystem_mode_end_to_end(tmp_path):
    template_text = "stub trained template"
    template_file = tmp_path / "template.jinja"
    template_file.write_text(template_text, encoding="utf-8")
    stub = BaselineStubTransport()
    out = tmp_path / "fs-run"
    results = run_eval(
        {"candidate": {
            "mode": MODE_PLAIN_FILESYSTEM,
            "inference_base": "http://stub-inference",
            "residency_base": "http://stub-residency",
            "fleet_model": "imagine-v13",
            "registration_file": _write_registration(
                tmp_path, template_text),
            "spawn_template_file": str(template_file),
            "items_per_workload": 1,
            "max_attempts_per_workload": 3}},
        str(out), transport=stub, log=lambda *a: None)
    cand = results["candidate"]
    assert cand["mode"] == MODE_PLAIN_FILESYSTEM
    assert results["provenance"]["candidate_mode"] == \
        MODE_PLAIN_FILESYSTEM
    assert stub.residency_calls > 0  # the guard still polls
    corpus = json.loads((out / "corpus.json").read_text())
    assert corpus["fixed_n"] == len(REPLAY_WORKLOADS_V2)
    # The memory is plain files: task + residency rows in
    # the JSONL state dir, and no .si bundle anywhere.
    state_dir = os.path.join(
        str(out), "capture", "fs-state")
    rows = [json.loads(line) for line in open(
        os.path.join(state_dir, "experiences.jsonl"),
        encoding="utf-8")]
    kinds = {r["kind"] for r in rows}
    assert "task" in kinds and "hearth_residency" in kinds
    for root, _dirs, files in os.walk(str(out)):
        assert "manifest.json" not in files
    item = corpus["items"][0]
    assert item["prompt_ref"]["bundle"].endswith("fs-state")
    assert "perception_bytes" in item["prompt_ref"]


def test_frozen_base_mode_end_to_end(tmp_path):
    stub = BaselineStubTransport()
    registration = build_stock_registration(
        candidate_label="frozen-stub", gguf_path=None,
        inference_base="http://stub-inference",
        transport=stub)
    reg_file = tmp_path / "stock-registration.json"
    reg_file.write_text(json.dumps(registration),
                        encoding="utf-8")
    out = tmp_path / "frozen-run"
    results = run_eval(
        {"candidate": {
            "mode": MODE_FROZEN_BASE,
            "inference_base": "http://stub-inference",
            "registration_file": str(reg_file),
            "items_per_workload": 1,
            "max_attempts_per_workload": 3}},
        str(out), transport=stub, log=lambda *a: None)
    cand = results["candidate"]
    assert cand["mode"] == MODE_FROZEN_BASE
    assert cand["residency_base"] is None
    # No residency guard exists on this surface — it was
    # never polled, and the entries say so.
    assert stub.residency_calls == 0
    capture_log = json.loads(
        (out / "capture-log.json").read_text())
    assert capture_log["entries"]
    assert all(
        e["residency_state"] == NO_RESIDENCY_GUARD_STATE
        for e in capture_log["entries"])
    # Every request was exactly the plain shape: the
    # workload instruction, verbatim, as the sole user
    # message — no system message, no contract.
    instructions = {w[1] for w in REPLAY_WORKLOADS_V2}
    assert stub.chat_bodies
    for body in stub.chat_bodies:
        assert set(body) == {"model", "messages"}
        assert body["model"] == "stub-served-model"
        assert len(body["messages"]) == 1
        assert body["messages"][0]["role"] == "user"
        assert body["messages"][0]["content"] in instructions
    corpus = json.loads((out / "corpus.json").read_text())
    item = corpus["items"][0]
    assert item["provenance"]["capture"] == \
        PLAIN_CAPTURE_LABEL
    assert "perception_bytes" not in item["prompt_ref"]


def test_frozen_base_template_drift_refuses(tmp_path):
    # Registered against one stock template; the serving
    # is re-probed at capture time and now reports another
    # — the pre-flight must refuse, not silently match.
    stub = BaselineStubTransport()
    registration = build_stock_registration(
        candidate_label="frozen-stub", gguf_path=None,
        inference_base="http://stub-inference",
        transport=stub)
    reg_file = tmp_path / "stock-registration.json"
    reg_file.write_text(json.dumps(registration),
                        encoding="utf-8")
    stub.template = "{% a different template entirely %}"
    with pytest.raises(Exception):
        run_eval(
            {"candidate": {
                "mode": MODE_FROZEN_BASE,
                "inference_base": "http://stub-inference",
                "registration_file": str(reg_file),
                "items_per_workload": 1,
                "max_attempts_per_workload": 3}},
            str(tmp_path / "drift-run"), transport=stub,
            log=lambda *a: None)
    assert stub.chat_calls == 0  # refused before any attempt
