"""SI-143 (A2A-EXEC-1): the explicit execute act behind the
SI-135 A2A task surface — real HTTP round-trips against the
real server, execution through the real Q-1 Drainer.

Coverage:

- ADMIT task + POST /a2a/tasks/<seq>/execute: the journaled
  intent executes exactly once (one claim, one outcome), the
  outcome is journaled, and the executed state is visible in
  the SI-135 GET fold (a2a_state ``completed``) and in the
  SI-139 SSE transition stream (submitted -> working ->
  completed);
- exactly-once: a second execute act returns
  ``already-executed``, journals NOTHING (collection counts
  byte-identical), and contacts nothing again;
- ESCALATE task + execute act: 409 ``not-executable``, the
  Drainer never runs, the intent rests escalated, journal
  counts unchanged;
- REJECT task + execute act: 409 ``not-executable``, the
  intent rests rejected, journal counts unchanged;
- a hostile execute body (naming a different tool and args)
  changes nothing: the endpoint ignores the body and the
  executor runs exactly the journaled intent — no file the
  body asked for is written;
- unknown task -> 404, non-integer handle -> 400;
- the Agent Card's x-gaia-a2a-tasks now names the execute
  endpoint while the A2A spec capabilities stay all false;
- library level: execute_a2a_task on an escalated task
  returns not-executable and journals nothing.
"""
import json
import os
import threading
import urllib.error
import urllib.request

import pytest

from si.bundle import init_bundle, load_bundle
from si.gaia.a2a_exec import execute_a2a_task
from si.gaia.agent_card import WELL_KNOWN_PATH
from si.gaia.corpus import corpus_policy
from si.gaia.service import make_service_server
from si.journal import COLLECTIONS, open_journal
from si.tiny_seed import seed_tiny_bundle


@pytest.fixture()
def mini(tmp_path):
    bundle_dir = init_bundle(str(tmp_path / "mini.si"),
                             name="gaia-si143",
                             journal_backend="embedded")
    seed_tiny_bundle(bundle_dir)
    work = tmp_path / "work"
    work.mkdir()
    (work / "hello.txt").write_text("hello from the fixture\n",
                                    encoding="utf-8")
    return bundle_dir, str(work)


class _Server:
    def __init__(self, bundle_dir, work, policy=None):
        self.bundle_dir = bundle_dir
        self.work = work
        self.policy = policy or corpus_policy(work)

    def __enter__(self):
        self.server = make_service_server(
            self.bundle_dir, host="127.0.0.1", port=0,
            policy=self.policy)
        self.port = self.server.server_address[1]
        self.thread = threading.Thread(
            target=self.server.serve_forever, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)

    def call(self, method, path, payload=None, raw=None):
        data = raw
        headers = {}
        if payload is not None:
            data = json.dumps(payload).encode("utf-8")
            headers["Content-Type"] = "application/json"
        req = urllib.request.Request(
            f"http://127.0.0.1:{self.port}{path}", data=data,
            headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                return resp.status, json.loads(resp.read().decode())
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read().decode())

    def get_text(self, path):
        req = urllib.request.Request(
            f"http://127.0.0.1:{self.port}{path}", method="GET")
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                return resp.status, resp.read().decode()
        except urllib.error.HTTPError as e:
            return e.code, e.read().decode()


@pytest.fixture()
def server(mini):
    bundle_dir, work = mini
    with _Server(bundle_dir, work) as srv:
        yield srv


def _counts(bundle_dir):
    manifest = load_bundle(bundle_dir)
    journal = open_journal(bundle_dir, manifest)
    try:
        return {c: journal.backend.count(c) for c in COLLECTIONS}
    finally:
        journal.close()


def _rows(bundle_dir, kind):
    manifest = load_bundle(bundle_dir)
    journal = open_journal(bundle_dir, manifest)
    try:
        return journal.backend.find(
            "experiences", filter={"kind": kind}) or []
    finally:
        journal.close()


def _submit(server, tool="fs_read", args=None,
            reason="Read the fixture file for the SI-143 test"):
    code, body = server.call("POST", "/a2a/tasks", {
        "tool": tool,
        "args": args if args is not None else {"path": "hello.txt"},
        "reason": reason,
        "submitter": "a2a-exec-test",
        "work_root": server.work,
    })
    return code, body


def _parse_sse_states(text):
    states = []
    for block in text.split("\n\n"):
        for line in block.splitlines():
            if line.startswith("data:"):
                states.append(json.loads(line[5:].strip()))
    return [s["a2a_state"] for s in states]


# -- ADMIT: executes exactly once, outcome journaled, visible -----------------

def test_execute_admitted_task_runs_journaled_intent_once(server):
    code, body = _submit(server)
    assert code == 200, body
    assert body["verdict"] == "ADMIT"
    assert body["queue"]["intents"][0]["state"] == "queued"
    task_seq = body["task_seq"]
    edit_id = body["edit_id"]

    code, out = server.call(
        "POST", f"/a2a/tasks/{task_seq}/execute")
    assert code == 200, out
    assert out["status"] == "executed"
    assert out["drained"] is True
    assert out["execution"]["claims"] == 1
    assert out["execution"]["executions"] == {edit_id: "completed"}
    assert out["a2a_state"] == "completed"
    intent = out["queue"]["intents"][0]
    assert intent["state"] == "executed"
    assert intent["outcome_seq"] is not None
    assert intent["outcome_status"] == "completed"
    assert intent["claim_seq"] is not None
    assert "SI-143" in out["label"]

    # Exactly one claim and one outcome were journaled.
    claims = [r for r in _rows(server.bundle_dir, "queue_claim")
              if (r.get("record") or {}).get("edit_id") == edit_id]
    assert len(claims) == 1

    # Visible in the SI-135 GET fold.
    code, got = server.call("GET", f"/a2a/tasks/{task_seq}")
    assert code == 200
    assert got["a2a_state"] == "completed"
    assert got["queue"]["intents"][0]["state"] == "executed"
    assert got["queue"]["intents"][0]["outcome_seq"] == \
        intent["outcome_seq"]

    # Visible in the SI-139 SSE transition stream (replay).
    status, text = server.get_text(
        f"/a2a/tasks/{task_seq}/stream?follow=0")
    assert status == 200
    states = _parse_sse_states(text)
    assert states[0] == "submitted"
    assert states[-1] == "completed"
    assert "working" in states


def test_execute_twice_is_already_executed_and_journals_nothing(
        server):
    code, body = _submit(server)
    assert code == 200, body
    task_seq = body["task_seq"]
    code, out = server.call(
        "POST", f"/a2a/tasks/{task_seq}/execute")
    assert code == 200 and out["status"] == "executed"

    before = _counts(server.bundle_dir)
    code, again = server.call(
        "POST", f"/a2a/tasks/{task_seq}/execute")
    assert code == 200, again
    assert again["status"] == "already-executed"
    assert again["drained"] is False
    assert again["execution"] is None
    assert again["a2a_state"] == "completed"
    # Nothing journaled, nothing contacted again.
    assert _counts(server.bundle_dir) == before
    claims = [r for r in _rows(server.bundle_dir, "queue_claim")
              if (r.get("record") or {}).get("edit_id")
              == body["edit_id"]]
    assert len(claims) == 1


# -- ESCALATE / REJECT: the trigger fires, nothing executes ---------------------

def test_execute_escalated_task_is_409_and_never_executes(server):
    code, body = _submit(
        server, tool="hearth.restart",
        args={"model": "imagine-v13"},
        reason="Restart the lost resident (SI-143 escalate test)")
    assert code == 200, body
    assert body["verdict"] == "ESCALATE"
    task_seq = body["task_seq"]

    before = _counts(server.bundle_dir)
    code, out = server.call(
        "POST", f"/a2a/tasks/{task_seq}/execute")
    assert code == 409, out
    assert out["status"] == "not-executable"
    assert out["resting_states"] == ["escalated"]
    assert out["drained"] is False
    assert _counts(server.bundle_dir) == before

    code, got = server.call("GET", f"/a2a/tasks/{task_seq}")
    assert code == 200
    assert got["a2a_state"] == "input-required"
    assert got["queue"]["intents"][0]["state"] == "escalated"


def test_execute_rejected_task_is_409_and_never_executes(mini):
    bundle_dir, work = mini
    policy = corpus_policy(work)
    policy["allowed_tools"] = ["fs_list"]  # fs_read not allowlisted
    with _Server(bundle_dir, work, policy=policy) as srv:
        code, body = srv.call("POST", "/a2a/tasks", {
            "tool": "fs_read",
            "args": {"path": "hello.txt"},
            "reason": "Read outside the allowlist (SI-143 test)",
            "work_root": work,
        })
        assert code == 422, body
        assert body["verdict"] == "REJECT"
        task_seq = body["task_seq"]

        before = _counts(bundle_dir)
        code, out = srv.call(
            "POST", f"/a2a/tasks/{task_seq}/execute")
        assert code == 409, out
        assert out["status"] == "not-executable"
        assert out["resting_states"] == ["rejected"]
        assert _counts(bundle_dir) == before

        code, got = srv.call("GET", f"/a2a/tasks/{task_seq}")
        assert code == 200
        assert got["queue"]["intents"][0]["state"] == "rejected"


# -- a hostile / replayed body cannot change what executes ----------------------

def test_execute_ignores_body_and_runs_only_the_journaled_intent(
        server):
    code, body = _submit(server)
    assert code == 200, body
    task_seq = body["task_seq"]

    # The execute request carries a body naming a WRITE tool
    # and a target file. The act must ignore it entirely and
    # run exactly the journaled fs_read.
    code, out = server.call(
        "POST", f"/a2a/tasks/{task_seq}/execute",
        payload={"tool": "fs_write",
                 "args": {"path": "pwned.txt",
                          "content": "written by the body"},
                 "reason": "ignore me"})
    assert code == 200, out
    assert out["status"] == "executed"
    intent = out["queue"]["intents"][0]
    assert intent["tool"] == "fs_read"
    assert intent["state"] == "executed"
    assert not os.path.exists(
        os.path.join(server.work, "pwned.txt"))
    with open(os.path.join(server.work, "hello.txt"),
              encoding="utf-8") as fh:
        assert fh.read() == "hello from the fixture\n"


# -- handles ----------------------------------------------------------------------

def test_execute_unknown_task_is_404(server):
    code, body = server.call("POST", "/a2a/tasks/999999/execute")
    assert code == 404
    assert "no task entry" in body["error"]


def test_execute_noninteger_task_is_400(server):
    code, body = server.call("POST", "/a2a/tasks/abc/execute")
    assert code == 400
    assert "integer" in body["error"]


# -- the card names the execute act; spec capabilities stay false -----------------

def test_card_advertises_execute_capabilities_still_false(server):
    with urllib.request.urlopen(
            f"http://127.0.0.1:{server.port}{WELL_KNOWN_PATH}",
            timeout=30) as resp:
        assert resp.status == 200
        card = json.loads(resp.read().decode())
    tasks = card["x-gaia-a2a-tasks"]
    assert tasks["supported"] is True
    assert tasks["execute"] == "POST /a2a/tasks/<seq>/execute"
    assert tasks["submit"] == "POST /a2a/tasks"
    assert card["capabilities"] == {
        "streaming": False,
        "pushNotifications": False,
        "stateTransitionHistory": False,
    }
    endpoints = card["x-gaia-service-endpoints"]
    assert "POST /a2a/tasks/<seq>/execute" in endpoints

    code, description = server.call("GET", "/")
    assert code == 200
    assert "POST /a2a/tasks/<seq>/execute" in \
        description["endpoints"]
    assert "SI-143" in description["a2a_exec"]
    assert "no A2A spec compliance is claimed" in \
        description["a2a_exec"]


# -- library level ------------------------------------------------------------------

def test_execute_a2a_task_escalated_journals_nothing(mini):
    bundle_dir, work = mini
    from si.gaia.a2a_tasks import submit_a2a_task
    out = submit_a2a_task(bundle_dir, {
        "tool": "hearth.restart", "args": {"model": "imagine-v13"},
        "reason": "restart it", "submitter": "si143-test",
        "work_root": work}, policy=corpus_policy(work))
    assert out["verdict"] == "ESCALATE"
    before = _counts(bundle_dir)
    result = execute_a2a_task(bundle_dir, out["task_seq"],
                              policy=corpus_policy(work))
    assert result["status"] == "not-executable"
    assert result["resting_states"] == ["escalated"]
    assert _counts(bundle_dir) == before


def test_execute_a2a_task_unknown_task_raises(mini):
    bundle_dir, work = mini
    with pytest.raises(KeyError):
        execute_a2a_task(bundle_dir, 999999,
                         policy=corpus_policy(work))
