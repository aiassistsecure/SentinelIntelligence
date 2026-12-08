"""SI-150 (EVAL-REPEAT-1): repeat/variance support for the
eval harness.

OFFLINE ONLY. No network, no live node, no live model:
every run goes through stub transports (test doubles — NOT
machine learning models; their scores measure the pipeline
only), grading goes through the real separate grader
process over files. No live repeat run is claimed by this
slice — a real K-run is a separate lead-gated act.

Pinned here: ``candidate.repeat`` absent or 1 is exactly
the single-run behaviour; K > 1 runs K independent samples
in their own directories with fresh per-repeat budgets;
corpora are never pooled (no combined N anywhere in the
summary); a task-set hash mismatch between repeats refuses
the run; the candidate configuration (mode, rate guard
arming) passes through per repeat with only ``repeat``
removed.
"""
from __future__ import annotations

import json
import os

import pytest

from si.bundle import sha256_hex
from si.gaia import eval_harness
from si.gaia.conformance import V2_WORKLOADS
from si.gaia.eval_baselines import MODE_PLAIN_FILESYSTEM
from si.gaia.eval_harness import (
    EvalRefused, FixtureCandidateTransport, run_eval,
    task_set_descriptor)

N_WORKLOADS = len(V2_WORKLOADS)
FIRST_WORKLOAD = V2_WORKLOADS[0]


def _fixture_config(**candidate_overrides):
    candidate = {"fixture": True,
                 "items_per_workload": 2,
                 "max_attempts_per_workload": 4}
    candidate.update(candidate_overrides)
    return {"candidate": candidate}


# -- repeat resolution ---------------------------------------

@pytest.mark.parametrize("bad", [0, -1, "3", 2.5, True, None])
def test_repeat_must_be_a_positive_integer(tmp_path, bad):
    out = tmp_path / "run"
    with pytest.raises(EvalRefused):
        run_eval(_fixture_config(repeat=bad), str(out),
                 transport=FixtureCandidateTransport(),
                 log=lambda *a: None)
    # Refused before anything is built: no output dir, no
    # capture, no score.
    assert not out.exists()


# -- repeat = 1 is the single run, unchanged ------------------

def test_repeat_one_matches_the_single_run(tmp_path):
    out_plain = tmp_path / "plain"
    out_one = tmp_path / "one"
    plain = run_eval(_fixture_config(), str(out_plain),
                     transport=FixtureCandidateTransport(),
                     log=lambda *a: None)
    one = run_eval(_fixture_config(repeat=1), str(out_one),
                   transport=FixtureCandidateTransport(),
                   log=lambda *a: None)
    # Same output shape: the single-run files, and nothing
    # repeat-flavoured in either directory.
    for out in (out_plain, out_one):
        names = set(os.listdir(out))
        assert {"corpus.json", "capture-log.json",
                "record.json", "results.json",
                "summary.md"} <= names
        assert not any(n.startswith("repeat")
                       for n in names)
    # Same graded outcome, field for field. (Per-task
    # provenance carries a capture timestamp — and the
    # request digest that incorporates it — which differs
    # between ANY two runs, the unmodified harness
    # included; those two fields are stripped, everything
    # else must be identical.)
    def _stable(items):
        stable = []
        for item in items:
            item = dict(item)
            prov = dict(item.get("provenance") or {})
            prov.pop("captured_at_america_new_york", None)
            prov.pop("request_digest", None)
            item["provenance"] = prov
            stable.append(item)
        return stable

    assert one["status"] == plain["status"]
    assert _stable(one["per_task"]) == \
        _stable(plain["per_task"])
    for key in ("n", "parse_ok", "rate", "verdict",
                "per_workload", "floor_failures"):
        assert one["dc1"][key] == plain["dc1"][key]
    # Same corpus: same fixed count, same bodies in order.
    corpus_plain = json.loads(
        (out_plain / "corpus.json").read_text())
    corpus_one = json.loads(
        (out_one / "corpus.json").read_text())
    assert corpus_one["fixed_n"] == corpus_plain["fixed_n"]
    assert [i["body"] for i in corpus_one["items"]] == \
        [i["body"] for i in corpus_plain["items"]]


# -- repeat = 3: independent samples + descriptive summary ---

def test_repeat_three_independent_samples_and_summary(
        tmp_path):
    out = tmp_path / "rep3"
    summary = run_eval(_fixture_config(repeat=3), str(out),
                       transport=FixtureCandidateTransport(),
                       log=lambda *a: None)
    assert summary["record"] == \
        "si.gaia.eval.repeat_summary"
    assert summary["repeat"]["k"] == 3
    assert summary["repeat"]["independent_samples"] is True
    assert "NEVER pooled" in summary["repeat"]["no_pooling"]
    # The top level carries no corpus of its own — pooling
    # would show up here first.
    assert not (out / "corpus.json").exists()
    assert (out / "repeat-summary.json").exists()
    assert (out / "repeat-summary.md").exists()
    on_disk = json.loads(
        (out / "repeat-summary.json").read_text())
    assert on_disk["repeat"]["k"] == 3
    # Each repeat: its own directory, its own full outputs,
    # its own corpus.
    rates = []
    assert len(summary["repeats"]) == 3
    for row in summary["repeats"]:
        sub = out / f"repeat-{row['index']}"
        assert row["results_dir"] == str(sub)
        for name in ("corpus.json", "capture-log.json",
                     "record.json", "results.json",
                     "summary.md"):
            assert (sub / name).exists()
        per_repeat = json.loads(
            (sub / "results.json").read_text())
        # The summary row is the repeat's own document,
        # read — not recomputed, not pooled.
        assert row["n"] == per_repeat["dc1"]["n"] == \
            2 * N_WORKLOADS
        assert row["parse_ok"] == \
            per_repeat["dc1"]["parse_ok"]
        assert row["verdict"] == per_repeat["dc1"]["verdict"]
        assert row["status"] == per_repeat["status"]
        rates.append(per_repeat["dc1"]["rate"]["decimal"])
        corpus = json.loads((sub / "corpus.json").read_text())
        assert corpus["fixed_n"] == 2 * N_WORKLOADS
    # The spread describes exactly the repeats' rates.
    spread = summary["rate_spread"]
    assert spread["n_rates"] == 3
    assert spread["min"] == min(rates)
    assert spread["max"] == max(rates)
    assert spread["mean"] == pytest.approx(
        sum(rates) / len(rates))
    # No combined N anywhere: the only "n" values in the
    # summary are per-repeat and the rate count.
    assert "n" not in summary
    assert summary["honesty"]["significance"].startswith(
        "not computed")
    md = (out / "repeat-summary.md").read_text()
    assert "NEVER pooled" in md
    assert "Per-repeat D-C1" in md
    assert "NOT earned" in md


# -- budgets are per-repeat -----------------------------------

class _FailFirstChatCalls:
    """A stub transport delegating to the fixture
    transport, except the first ``fail_calls`` chat calls
    raise — priced by the capture as transport-failed,
    spent attempts (the SI-145/149 failure shape)."""

    is_replay = False

    def __init__(self, fail_calls):
        self._inner = FixtureCandidateTransport()
        self._fail_calls = fail_calls
        self.chat_calls = 0

    def __call__(self, method, url, *, json_body=None,
                 timeout_s=5.0):
        if url.endswith("/v1/chat/completions"):
            self.chat_calls += 1
            if self.chat_calls <= self._fail_calls:
                raise ConnectionError(
                    "stub transport failure (test double)")
        return self._inner(method, url,
                           json_body=json_body,
                           timeout_s=timeout_s)


def test_budgets_are_fresh_per_repeat(tmp_path):
    # max_attempts = 3, and the stub kills exactly the
    # first 3 chat calls: repeat 1 spends the FIRST
    # workload's whole budget on transport failures and
    # captures nothing for it. If budgets leaked across
    # repeats, repeat 2 would inherit the spent budget
    # and capture nothing for that workload either.
    config = {"candidate": {
        "fixture": True, "items_per_workload": 2,
        "max_attempts_per_workload": 3, "repeat": 2}}
    out = tmp_path / "budgets"
    summary = run_eval(config, str(out),
                       transport=_FailFirstChatCalls(3),
                       log=lambda *a: None)
    rows = {r["index"]: r for r in summary["repeats"]}
    first = rows[1]
    second = rows[2]
    rep1 = json.loads(
        (out / "repeat-1" / "results.json").read_text())
    rep2 = json.loads(
        (out / "repeat-2" / "results.json").read_text())
    # A workload with no scored items is absent from the
    # record's per-workload fold (the campaign's own
    # arithmetic) — absent-or-zero is the honest check.
    assert rep1["dc1"]["per_workload"].get(
        FIRST_WORKLOAD, {}).get("n", 0) == 0
    assert first["n"] == 2 * (N_WORKLOADS - 1)
    # Repeat 2's budget for the first workload is its own:
    # it captures the full item count there.
    assert rep2["dc1"]["per_workload"][FIRST_WORKLOAD][
        "n"] == 2
    assert second["n"] == 2 * N_WORKLOADS
    # Repeat 2's capture log is its own file and holds
    # only its own attempts for that workload (2 captured,
    # none of repeat 1's 3 failures carried over).
    log2 = json.loads(
        (out / "repeat-2" / "capture-log.json").read_text())
    first_entries = [e for e in log2["entries"]
                     if e.get("workload") == FIRST_WORKLOAD]
    assert len(first_entries) == 2
    assert all(e["outcome"] == "captured"
               for e in first_entries)


# -- task-set identity across repeats --------------------------

def test_task_set_hash_mismatch_refuses(tmp_path, monkeypatch):
    real = task_set_descriptor()
    calls = {"n": 0}

    def flaky_descriptor():
        # The descriptor is consulted once per repeat, at
        # results assembly: call 1 (repeat 1) is the real
        # descriptor; every later call is drifted, so
        # repeat 2's document records the wrong hash.
        calls["n"] += 1
        if calls["n"] <= 1:
            return real
        drifted = dict(real)
        drifted["task_set_hash"] = "sha256:" + "0" * 64
        return drifted

    monkeypatch.setattr(eval_harness, "task_set_descriptor",
                        flaky_descriptor)
    out = tmp_path / "drift"
    with pytest.raises(EvalRefused) as refused:
        run_eval(_fixture_config(repeat=3), str(out),
                 transport=FixtureCandidateTransport(),
                 log=lambda *a: None)
    assert "task-set hash" in str(refused.value)
    # Repeat 1 completed under the real hash; repeat 2's
    # document recorded the drifted one and the run
    # refused before repeat 3 — and no summary aggregates
    # samples of two different task sets.
    assert (out / "repeat-1" / "results.json").exists()
    assert (out / "repeat-2" / "results.json").exists()
    assert not (out / "repeat-3").exists()
    assert not (out / "repeat-summary.json").exists()


# -- the wrapper sits above the mode dispatch -----------------

class _FsStubTransport:
    """One stub standing in for a serving + a residency
    base on the plain-filesystem path (same shape as the
    SI-136 stub): chat replies rotate distinct valid §8
    documents."""

    is_replay = False

    def __init__(self):
        self.chat_calls = 0

    def __call__(self, method, url, *, json_body=None,
                 timeout_s=5.0):
        if url.endswith("/v1/models"):
            return 200, json.dumps({"data": [{
                "id": "stub-served-model"}]}).encode()
        if url.endswith("/gaia/v1/residency"):
            return 200, json.dumps({"models": [{
                "model": "imagine-v13",
                "state": "resident"}]}).encode()
        if url.endswith("/v1/chat/completions"):
            self.chat_calls += 1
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


def test_repeat_wraps_the_baseline_modes_too(tmp_path):
    template_text = "stub trained template"
    template_file = tmp_path / "template.jinja"
    template_file.write_text(template_text, encoding="utf-8")
    registration = tmp_path / "registration.json"
    registration.write_text(json.dumps({
        "record": "si.gaia.preflight.candidate_registration",
        "candidate_label": "stub-candidate",
        "status": "TEMPLATE-RESOLVED",
        "registered_template_sha256":
            sha256_hex(template_text.encode("utf-8")),
        "registered_template_source": "external",
    }), encoding="utf-8")
    out = tmp_path / "fs-repeat"
    summary = run_eval(
        {"candidate": {
            "mode": MODE_PLAIN_FILESYSTEM,
            "inference_base": "http://stub-inference",
            "residency_base": "http://stub-residency",
            "fleet_model": "imagine-v13",
            "registration_file": str(registration),
            "spawn_template_file": str(template_file),
            "items_per_workload": 1,
            "max_attempts_per_workload": 3,
            "repeat": 2}},
        str(out), transport=_FsStubTransport(),
        log=lambda *a: None)
    assert summary["repeat"]["k"] == 2
    assert summary["candidate"]["mode"] == \
        MODE_PLAIN_FILESYSTEM
    for row in summary["repeats"]:
        assert row["n"] == N_WORKLOADS
        sub = out / f"repeat-{row['index']}"
        assert (sub / "results.json").exists()
        # Each repeat's memory is its own plain-files
        # state directory.
        assert os.path.isdir(
            os.path.join(str(sub), "capture", "fs-state"))


# -- config pass-through: only `repeat` is removed ------------

def test_repeat_config_passes_through_unchanged(
        tmp_path, monkeypatch):
    seen = []

    def recorder(config, out_dir, *, transport=None,
                 log=print):
        seen.append((config, out_dir))
        return {
            "status": "SCORED",
            "candidate": {"label": "recorder-double",
                          "kind": "test double",
                          "mode": "journal"},
            "harness": {"task_set": task_set_descriptor()},
            "dc1": {"n": 30, "parse_ok": 15,
                    "rate": {"fraction": "15/30",
                             "decimal": 0.5},
                    "verdict": "BELOW THRESHOLD"},
        }

    monkeypatch.setattr(eval_harness, "_run_eval_once",
                        recorder)
    candidate = {"fixture": True, "repeat": 2,
                 "mode": "plain-filesystem",
                 "series": "fs-baseline-2",
                 "rate_guard": True,
                 "items_per_workload": 5}
    config = {"candidate": candidate,
              "baselines": [{"name": "b", "kind": "baseline"}]}
    out = tmp_path / "passthrough"
    summary = run_eval(config, str(out),
                       transport=object(), log=lambda *a: None)
    assert len(seen) == 2
    for i, (sub_config, sub_out) in enumerate(seen, 1):
        assert sub_out == str(out / f"repeat-{i}")
        # Everything rides through per repeat — mode,
        # series, the SI-148 rate-guard arming, baselines —
        # with only `repeat` itself removed.
        expected = dict(candidate)
        del expected["repeat"]
        assert sub_config["candidate"] == expected
        assert sub_config["baselines"] == config["baselines"]
    # The parent's config was not mutated.
    assert config["candidate"]["repeat"] == 2
    assert summary["repeats"][0]["rate"]["decimal"] == 0.5
    assert summary["rate_spread"]["mean"] == 0.5
