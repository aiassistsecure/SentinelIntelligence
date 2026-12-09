"""SI-158 (A2A-CANCEL-1): the explicit cancel act behind the
SI-135 A2A task surface — real HTTP round-trips against the
real server, cancellation journaled through the real queue
writers and read back through the one shared fold.

Coverage:

- queued task + POST /a2a/tasks/<seq>/cancel: exactly ONE
  queue_cancel entry is journaled, the fold shows the intent
  ``cancelled`` (with cancel_seq / cancel_cause) and the
  task's A2A state ``canceled``, the SI-139 SSE transition
  stream shows submitted -> working -> canceled, and nothing
  was claimed or executed;
- exactly-once / idempotency: a second cancel act returns
  ``already-cancelled``, journals NOTHING (collection counts
  byte-identical);
- executed task + cancel: 409 ``not-cancellable``, journal
  counts unchanged, the task still folds ``completed`` —
  cancellation never un-executes anything;
- ESCALATE task + cancel: 409 ``not-cancellable``, the
  intent rests escalated, journal counts unchanged;
- REJECT task + cancel: 409 ``not-cancellable``, the intent
  rests rejected, journal counts unchanged;
- execute-after-cancel: the SI-143 execute act refuses the
  cancelled task (409 ``not-executable``, resting state
  ``cancelled``) and journals nothing — the execute fold
  sees the cancellation through the shared fold;
- a hostile cancel body (naming a different tool and args)
  changes nothing: the endpoint ignores the body, the task
  is simply cancelled, and no file the body asked for is
  written;
- unknown task -> 404, non-integer handle -> 400;
- the Agent Card's x-gaia-a2a-tasks now names the cancel
  endpoint while the A2A spec capabilities stay all false;
- library level: cancel on an escalated task returns
  not-cancellable and journals nothing; cancel on an
  unknown task raises KeyError; a held (operator-stopped)
  task is cancellable; a chain-tampered bundle fails
  closed (ValueError, nothing journaled).
"""
import json
import os
import threading
import urllib.error
import urllib.request

import pytest

from si.bundle import (
    _anchor_checkpoint, _write_manifest, init_bundle, load_bundle)
from si.gaia.a2a_cancel import cancel_a2a_task
from si.gaia.a2a_tasks import get_a2a_task, submit_a2a_task
from si.gaia.agent_card import WELL_KNOWN_PATH
from si.gaia.corpus import corpus_policy
from si.gaia.queue import record_queue_stop
from si.gaia.service import make_service_server
from si.journal import COLLECTIONS, open_journal
from si.tiny_seed import seed_tiny_bundle


@pytest.fixture()
def mini(tmp_path):
    bundle_dir = init_bundle(str(tmp_path / "mini.si"),
                             name="gaia-si158",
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
            reason="Read the fixture file for the SI-158 test"):
    code, body = server.call("POST", "/a2a/tasks", {
        "tool": tool,
        "args": args if args is not None else {"path": "hello.txt"},
        "reason": reason,
        "submitter": "a2a-cancel-test",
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


# -- queued: cancelled end to end, visible in fold and stream -------------------

def test_cancel_queued_task_end_to_end(server):
    code, body = _submit(server)
    assert code == 200, body
    assert body["verdict"] == "ADMIT"
    assert body["queue"]["intents"][0]["state"] == "queued"
    task_seq = body["task_seq"]
    edit_id = body["edit_id"]
    intent_seq = body["queue"]["intents"][0]["intent_seq"]

    code, out = server.call(
        "POST", f"/a2a/tasks/{task_seq}/cancel")
    assert code == 200, out
    assert out["status"] == "cancelled"
    assert out["cancelled"] is True
    assert out["a2a_state"] == "canceled"
    assert len(out["cancellation"]["entries"]) == 1
    assert "SI-158" in out["label"]
    intent = out["queue"]["intents"][0]
    assert intent["state"] == "cancelled"
    assert intent["cancel_seq"] == out["cancellation"]["entries"][0]
    assert "SI-158" in intent["cancel_cause"]
    # The admission itself is untouched: verdict still ADMIT.
    assert intent["verdict"] == "ADMIT"

    # Exactly one queue_cancel entry was journaled, naming the
    # task and the intent.
    cancels = [r for r in _rows(server.bundle_dir, "queue_cancel")
               if (r.get("record") or {}).get("task_seq") == task_seq]
    assert len(cancels) == 1
    record = cancels[0]["record"]
    assert record["edit_id"] == edit_id
    assert record["intent_seq"] == intent_seq

    # Nothing was claimed and nothing executed.
    assert _rows(server.bundle_dir, "queue_claim") == []
    assert [r for r in _rows(server.bundle_dir, "tool_result")
            if r.get("self_edit_id") == edit_id] == []
    with open(os.path.join(server.work, "hello.txt"),
              encoding="utf-8") as fh:
        assert fh.read() == "hello from the fixture\n"

    # Visible in the SI-135 GET fold.
    code, got = server.call("GET", f"/a2a/tasks/{task_seq}")
    assert code == 200
    assert got["a2a_state"] == "canceled"
    assert got["queue"]["intents"][0]["state"] == "cancelled"

    # Visible in the SI-139 SSE transition stream (replay):
    # the cancel entry moves the task to canceled at its seq.
    status, text = server.get_text(
        f"/a2a/tasks/{task_seq}/stream?follow=0")
    assert status == 200
    states = _parse_sse_states(text)
    assert states == ["submitted", "working", "canceled"]


def test_cancel_twice_is_already_cancelled_and_journals_nothing(
        server):
    code, body = _submit(server)
    assert code == 200, body
    task_seq = body["task_seq"]
    code, out = server.call(
        "POST", f"/a2a/tasks/{task_seq}/cancel")
    assert code == 200 and out["status"] == "cancelled"

    before = _counts(server.bundle_dir)
    code, again = server.call(
        "POST", f"/a2a/tasks/{task_seq}/cancel")
    assert code == 200, again
    assert again["status"] == "already-cancelled"
    assert again["cancelled"] is False
    assert again["cancellation"] is None
    assert again["a2a_state"] == "canceled"
    # Nothing journaled by the repeat act.
    assert _counts(server.bundle_dir) == before
    cancels = [r for r in _rows(server.bundle_dir, "queue_cancel")
               if (r.get("record") or {}).get("task_seq") == task_seq]
    assert len(cancels) == 1


# -- executed / escalated / rejected: not cancellable -----------------------------

def test_cancel_executed_task_is_409_and_never_uncancels(server):
    code, body = _submit(server)
    assert code == 200, body
    task_seq = body["task_seq"]
    code, out = server.call(
        "POST", f"/a2a/tasks/{task_seq}/execute")
    assert code == 200 and out["status"] == "executed"

    before = _counts(server.bundle_dir)
    code, out = server.call(
        "POST", f"/a2a/tasks/{task_seq}/cancel")
    assert code == 409, out
    assert out["status"] == "not-cancellable"
    assert out["resting_states"] == ["executed"]
    assert out["cancelled"] is False
    assert _counts(server.bundle_dir) == before

    # What ran, ran: the task still folds completed.
    code, got = server.call("GET", f"/a2a/tasks/{task_seq}")
    assert code == 200
    assert got["a2a_state"] == "completed"
    assert got["queue"]["intents"][0]["state"] == "executed"


def test_cancel_escalated_task_is_409(server):
    code, body = _submit(
        server, tool="hearth.restart",
        args={"model": "imagine-v13"},
        reason="Restart the lost resident (SI-158 escalate test)")
    assert code == 200, body
    assert body["verdict"] == "ESCALATE"
    task_seq = body["task_seq"]

    before = _counts(server.bundle_dir)
    code, out = server.call(
        "POST", f"/a2a/tasks/{task_seq}/cancel")
    assert code == 409, out
    assert out["status"] == "not-cancellable"
    assert out["resting_states"] == ["escalated"]
    assert _counts(server.bundle_dir) == before

    code, got = server.call("GET", f"/a2a/tasks/{task_seq}")
    assert code == 200
    assert got["a2a_state"] == "input-required"
    assert got["queue"]["intents"][0]["state"] == "escalated"


def test_cancel_rejected_task_is_409(mini):
    bundle_dir, work = mini
    policy = corpus_policy(work)
    policy["allowed_tools"] = ["fs_list"]  # fs_read not allowlisted
    with _Server(bundle_dir, work, policy=policy) as srv:
        code, body = srv.call("POST", "/a2a/tasks", {
            "tool": "fs_read",
            "args": {"path": "hello.txt"},
            "reason": "Read outside the allowlist (SI-158 test)",
            "work_root": work,
        })
        assert code == 422, body
        assert body["verdict"] == "REJECT"
        task_seq = body["task_seq"]

        before = _counts(bundle_dir)
        code, out = srv.call(
            "POST", f"/a2a/tasks/{task_seq}/cancel")
        assert code == 409, out
        assert out["status"] == "not-cancellable"
        assert out["resting_states"] == ["rejected"]
        assert _counts(bundle_dir) == before

        code, got = srv.call("GET", f"/a2a/tasks/{task_seq}")
        assert code == 200
        assert got["queue"]["intents"][0]["state"] == "rejected"


# -- the execute act sees the cancellation through the shared fold ----------------

def test_execute_after_cancel_is_409_and_journals_nothing(server):
    code, body = _submit(server)
    assert code == 200, body
    task_seq = body["task_seq"]
    code, out = server.call(
        "POST", f"/a2a/tasks/{task_seq}/cancel")
    assert code == 200 and out["status"] == "cancelled"

    before = _counts(server.bundle_dir)
    code, out = server.call(
        "POST", f"/a2a/tasks/{task_seq}/execute")
    assert code == 409, out
    assert out["status"] == "not-executable"
    assert out["resting_states"] == ["cancelled"]
    assert out["drained"] is False
    # The execute act journaled nothing against the cancelled
    # task, and no claim was ever made.
    assert _counts(server.bundle_dir) == before
    assert _rows(server.bundle_dir, "queue_claim") == []


# -- a hostile / replayed body cannot change what the act does --------------------

def test_cancel_ignores_hostile_body(server):
    code, body = _submit(server)
    assert code == 200, body
    task_seq = body["task_seq"]

    # The cancel request carries a body naming a WRITE tool
    # and a target file. The act must ignore it entirely:
    # the task is simply cancelled, nothing is written.
    code, out = server.call(
        "POST", f"/a2a/tasks/{task_seq}/cancel",
        payload={"tool": "fs_write",
                 "args": {"path": "pwned.txt",
                          "content": "written by the body"},
                 "reason": "ignore me"})
    assert code == 200, out
    assert out["status"] == "cancelled"
    assert not os.path.exists(
        os.path.join(server.work, "pwned.txt"))
    cancels = [r for r in _rows(server.bundle_dir, "queue_cancel")
               if (r.get("record") or {}).get("task_seq") == task_seq]
    assert len(cancels) == 1
    assert [r for r in _rows(server.bundle_dir, "tool_result")
            if r.get("self_edit_id") == body["edit_id"]] == []


# -- handles ----------------------------------------------------------------------

def test_cancel_unknown_task_is_404(server):
    code, body = server.call("POST", "/a2a/tasks/999999/cancel")
    assert code == 404
    assert "no task entry" in body["error"]


def test_cancel_noninteger_task_is_400(server):
    code, body = server.call("POST", "/a2a/tasks/abc/cancel")
    assert code == 400
    assert "integer" in body["error"]


# -- the card names the cancel act; spec capabilities stay false ------------------

def test_card_advertises_cancel_capabilities_still_false(server):
    with urllib.request.urlopen(
            f"http://127.0.0.1:{server.port}{WELL_KNOWN_PATH}",
            timeout=30) as resp:
        assert resp.status == 200
        card = json.loads(resp.read().decode())
    tasks = card["x-gaia-a2a-tasks"]
    assert tasks["supported"] is True
    assert tasks["cancel"] == "POST /a2a/tasks/<seq>/cancel"
    assert tasks["execute"] == "POST /a2a/tasks/<seq>/execute"
    assert tasks["submit"] == "POST /a2a/tasks"
    assert card["capabilities"] == {
        "streaming": False,
        "pushNotifications": False,
        "stateTransitionHistory": False,
    }
    endpoints = card["x-gaia-service-endpoints"]
    assert "POST /a2a/tasks/<seq>/cancel" in endpoints

    code, description = server.call("GET", "/")
    assert code == 200
    assert "POST /a2a/tasks/<seq>/cancel" in \
        description["endpoints"]
    assert "SI-158" in description["a2a_cancel"]
    assert "no spec compliance is claimed" in \
        description["a2a_cancel"]


# -- library level ------------------------------------------------------------------

def test_cancel_a2a_task_escalated_journals_nothing(mini):
    bundle_dir, work = mini
    out = submit_a2a_task(bundle_dir, {
        "tool": "hearth.restart", "args": {"model": "imagine-v13"},
        "reason": "restart it", "submitter": "si158-test",
        "work_root": work}, policy=corpus_policy(work))
    assert out["verdict"] == "ESCALATE"
    before = _counts(bundle_dir)
    result = cancel_a2a_task(bundle_dir, out["task_seq"])
    assert result["status"] == "not-cancellable"
    assert result["resting_states"] == ["escalated"]
    assert _counts(bundle_dir) == before


def test_cancel_a2a_task_unknown_task_raises(mini):
    bundle_dir, work = mini
    with pytest.raises(KeyError):
        cancel_a2a_task(bundle_dir, 999999)


def test_cancel_held_task_is_cancellable(mini):
    bundle_dir, work = mini
    out = submit_a2a_task(bundle_dir, {
        "tool": "fs_read", "args": {"path": "hello.txt"},
        "reason": "read it later", "submitter": "si158-test",
        "work_root": work}, policy=corpus_policy(work))
    assert out["verdict"] == "ADMIT"
    task_seq = out["task_seq"]

    # An operator stop holds the task's queued intent; the
    # fold derives held from the stop (SI-50 §11).
    manifest = load_bundle(bundle_dir)
    journal = open_journal(bundle_dir, manifest)
    try:
        record_queue_stop(journal, task_seq,
                          "operator pause (SI-158 held test)")
        updated = _anchor_checkpoint(
            journal, manifest, manifest["head"],
            note="operator stop journaled by the SI-158 test")
        _write_manifest(bundle_dir, updated)
    finally:
        journal.close()
    got = get_a2a_task(bundle_dir, task_seq)
    assert got["queue"]["intents"][0]["state"] == "held"

    result = cancel_a2a_task(bundle_dir, task_seq)
    assert result["status"] == "cancelled"
    assert result["queue"]["intents"][0]["state"] == "cancelled"
    assert result["a2a_state"] == "canceled"


def test_cancel_chain_tampered_fails_closed(mini):
    bundle_dir, work = mini
    out = submit_a2a_task(bundle_dir, {
        "tool": "fs_read", "args": {"path": "hello.txt"},
        "reason": "read it later", "submitter": "si158-test",
        "work_root": work}, policy=corpus_policy(work))
    assert out["verdict"] == "ADMIT"
    task_seq = out["task_seq"]

    # Tamper with a journaled row's chain-covered record: the
    # hash chain no longer verifies (the test_bundle idiom).
    manifest = load_bundle(bundle_dir)
    journal = open_journal(bundle_dir, manifest)
    try:
        rows = journal.backend.find(
            "experiences", filter={"kind": "task"})
        assert rows
        row = rows[0]
        row_id = row.pop("_id")
        row["record"]["instruction"] = "tampered by an attacker"
        journal.backend.update("experiences", row_id, row)
        counts = {c: journal.backend.count(c)
                  for c in COLLECTIONS}
    finally:
        journal.close()

    with pytest.raises(ValueError):
        cancel_a2a_task(bundle_dir, task_seq)

    journal = open_journal(bundle_dir)
    try:
        assert {c: journal.backend.count(c)
                for c in COLLECTIONS} == counts
    finally:
        journal.close()
