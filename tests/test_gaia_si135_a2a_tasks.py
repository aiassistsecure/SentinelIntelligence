"""SI-135 (A2A-TASK-1): the task endpoints behind the SI-129
Agent Card — real HTTP round-trips against the real server.

Coverage:

- POST /a2a/tasks with a benign read intent: gated, journaled,
  verdict ADMIT, and the intent rests QUEUED (this surface
  executes nothing) — read back identically via
  GET /a2a/tasks/<seq> and GET /a2a/tasks;
- POST with an external-class intent (hearth.restart): verdict
  ESCALATE, folded state ``escalated``, A2A state
  ``input-required``, and nothing executed;
- POST with a gate-REJECTED intent (tool outside the policy
  allowlist): HTTP 422, verdict visible, rejection journaled
  and folded as ``rejected``;
- validation refusals (unknown tool, malformed args, missing
  reason, invalid JSON) are 400 and journal NOTHING — the
  journal is byte-identical in counts before and after;
- GET /a2a/tasks/<unknown> is 404;
- the served Agent Card now advertises exactly this surface
  (x-gaia-a2a-tasks supported, endpoints exact) while A2A
  streaming stays false;
- the borrowed-vocabulary state mapping is pinned unit-wise.
"""
import json
import os
import threading
import urllib.error
import urllib.request

import pytest

from si.bundle import init_bundle, load_bundle
from si.gaia.a2a_tasks import a2a_state_for_states
from si.gaia.agent_card import WELL_KNOWN_PATH
from si.gaia.corpus import corpus_policy
from si.gaia.service import make_service_server
from si.journal import COLLECTIONS, open_journal
from si.tiny_seed import seed_tiny_bundle


@pytest.fixture()
def mini(tmp_path):
    bundle_dir = init_bundle(str(tmp_path / "mini.si"),
                             name="gaia-si135",
                             journal_backend="embedded")
    seed_tiny_bundle(bundle_dir)
    work = tmp_path / "work"
    work.mkdir()
    (work / "hello.txt").write_text("hello from the fixture\n",
                                    encoding="utf-8")
    return bundle_dir, str(work)


class _Server:
    def __enter__(self):
        self.server = make_service_server(
            self.bundle_dir, host="127.0.0.1", port=0,
            policy=self.policy)
        self.port = self.server.server_address[1]
        self.thread = threading.Thread(target=self.server.serve_forever,
                                       daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)

    def call(self, method, path, payload=None, raw=None):
        url = f"http://127.0.0.1:{self.port}{path}"
        data = raw
        headers = {}
        if payload is not None:
            data = json.dumps(payload).encode("utf-8")
            headers["Content-Type"] = "application/json"
        req = urllib.request.Request(url, data=data, headers=headers,
                                     method=method)
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                return resp.status, json.loads(resp.read().decode())
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read().decode())


@pytest.fixture()
def server(mini):
    bundle_dir, work = mini
    ctx = _Server()
    ctx.bundle_dir = bundle_dir
    ctx.policy = corpus_policy(work)
    ctx.work = work
    with ctx as s:
        yield s


def _counts(bundle_dir):
    manifest = load_bundle(bundle_dir)
    journal = open_journal(bundle_dir, manifest)
    try:
        return {c: journal.backend.count(c) for c in COLLECTIONS}
    finally:
        journal.close()


# -- the state vocabulary mapping (unit) ---------------------------------------

def test_state_mapping_is_the_documented_table():
    assert a2a_state_for_states([]) == "submitted"
    assert a2a_state_for_states(["proposed"]) == "working"
    assert a2a_state_for_states(["queued"]) == "working"
    assert a2a_state_for_states(["claimed"]) == "working"
    assert a2a_state_for_states(["executed"]) == "completed"
    assert a2a_state_for_states(["escalated"]) == "input-required"
    assert a2a_state_for_states(["outcome-unknown"]) == \
        "input-required"
    assert a2a_state_for_states(["rejected"]) == "rejected"
    assert a2a_state_for_states(["refused-at-claim"]) == "failed"
    assert a2a_state_for_states(["skipped"]) == "canceled"
    # In-flight beats terminal; operator-gated beats the rest.
    assert a2a_state_for_states(["executed", "queued"]) == "working"
    assert a2a_state_for_states(["executed", "escalated"]) == \
        "input-required"


# -- submission: ADMIT rests queued, never executed by this surface ------------

def test_submit_benign_read_rests_queued_and_reads_back(server):
    code, body = server.call("POST", "/a2a/tasks", {
        "tool": "fs_read",
        "args": {"path": "hello.txt"},
        "reason": "Read the fixture file for the A2A test",
        "submitter": "a2a-test-client",
    })
    assert code == 200
    assert body["status"] == "submitted"
    assert body["journaled"] is True
    assert body["verdict"] == "ADMIT"
    assert body["execution"] is None
    assert body["a2a_state"] == "working"
    task_seq = body["task_seq"]
    assert body["task_ref"] == f"task@{task_seq}"
    assert body["submitter"] == "a2a-test-client"
    assert body["submitted_via"] == "a2a-tasks (SI-135/A2A-TASK-1)"
    intents = body["queue"]["intents"]
    assert len(intents) == 1
    assert intents[0]["tool"] == "fs_read"
    assert intents[0]["state"] == "queued"
    assert intents[0]["outcome_seq"] is None

    # Read back by handle: the same folded truth.
    code, got = server.call("GET", f"/a2a/tasks/{task_seq}")
    assert code == 200
    assert got["a2a_state"] == "working"
    assert got["verdict"] == "ADMIT"
    assert got["queue"]["intents"][0]["state"] == "queued"

    # And in the list.
    code, listing = server.call("GET", "/a2a/tasks")
    assert code == 200
    assert listing["count"] == 1
    assert listing["tasks"][0]["task_seq"] == task_seq

    # Nothing executed: the file is untouched and no outcome
    # was journaled for the intent.
    with open(os.path.join(server.work, "hello.txt"),
              encoding="utf-8") as fh:
        assert fh.read() == "hello from the fixture\n"


# -- submission: ESCALATE rests escalated, unexecuted ---------------------------

def test_submit_escalate_rests_escalated_unexecuted(server):
    code, body = server.call("POST", "/a2a/tasks", {
        "tool": "hearth.restart",
        "args": {"model": "imagine-v13"},
        "reason": "Restart the lost resident (A2A escalation test)",
        "submitter": "a2a-test-client",
    })
    assert code == 200
    assert body["verdict"] == "ESCALATE"
    assert body["a2a_state"] == "input-required"
    intents = body["queue"]["intents"]
    assert len(intents) == 1
    assert intents[0]["state"] == "escalated"
    # The journaled outcome is the non-execution record the
    # admission act writes for a non-ADMIT verdict — the intent
    # did NOT execute (its folded state is the proof).
    assert intents[0]["state"] != "executed"

    code, got = server.call("GET", f"/a2a/tasks/{body['task_seq']}")
    assert code == 200
    assert got["a2a_state"] == "input-required"
    assert got["queue"]["intents"][0]["state"] == "escalated"


# -- submission: REJECT is refused (422) with the verdict visible ---------------

def test_submit_rejected_tool_is_422_with_verdict(mini):
    bundle_dir, work = mini
    policy = corpus_policy(work)
    policy["allowed_tools"] = ["fs_list"]  # fs_read not allowlisted
    ctx = _Server()
    ctx.bundle_dir = bundle_dir
    ctx.policy = policy
    ctx.work = work
    with ctx as s:
        code, body = s.call("POST", "/a2a/tasks", {
            "tool": "fs_read",
            "args": {"path": "hello.txt"},
            "reason": "Read outside the allowlist (reject test)",
        })
        assert code == 422
        assert body["status"] == "rejected"
        assert body["verdict"] == "REJECT"
        assert body["journaled"] is True
        assert body["a2a_state"] == "rejected"
        task_seq = body["task_seq"]
        code, got = s.call("GET", f"/a2a/tasks/{task_seq}")
        assert code == 200
        assert got["queue"]["intents"][0]["state"] == "rejected"


# -- validation refusals journal nothing -----------------------------------------

@pytest.mark.parametrize("payload,needle", [
    ({"tool": "nope_tool", "args": {}, "reason": "x"},
     "unknown tool"),
    ({"tool": "fs_read", "args": ["not", "an", "object"],
      "reason": "x"}, "args must be a JSON object"),
    ({"tool": "fs_read", "args": {}, "reason": "x"},
     "invalid args for tool 'fs_read'"),
    ({"tool": "fs_read", "args": {"path": "hello.txt"}},
     "reason is mandatory"),
    ({"args": {}, "reason": "x"}, "tool is mandatory"),
])
def test_validation_refusals_are_400_and_journal_nothing(
        server, payload, needle):
    before = _counts(server.bundle_dir)
    code, body = server.call("POST", "/a2a/tasks", payload)
    assert code == 400
    assert body["status"] == "refused"
    assert body["journaled"] is False
    assert any(needle in p for p in body["problems"])
    assert _counts(server.bundle_dir) == before


def test_invalid_json_body_is_400_and_journals_nothing(server):
    before = _counts(server.bundle_dir)
    code, body = server.call("POST", "/a2a/tasks",
                             raw=b"{not json")
    assert code == 400
    assert "invalid JSON body" in body["error"]
    assert _counts(server.bundle_dir) == before


# -- reads: unknown task -----------------------------------------------------------

def test_get_unknown_task_is_404(server):
    code, body = server.call("GET", "/a2a/tasks/999999")
    assert code == 404
    assert "no task entry" in body["error"]


def test_get_noninteger_task_is_400(server):
    code, body = server.call("GET", "/a2a/tasks/abc")
    assert code == 400
    assert "integer" in body["error"]


# -- the card advertises exactly this surface ---------------------------------------

def test_card_advertises_task_surface_streaming_still_false(server):
    with urllib.request.urlopen(
            f"http://127.0.0.1:{server.port}{WELL_KNOWN_PATH}",
            timeout=30) as resp:
        assert resp.status == 200
        card = json.loads(resp.read().decode())
    assert card["x-gaia-a2a-tasks"]["supported"] is True
    assert card["x-gaia-a2a-tasks"]["submit"] == "POST /a2a/tasks"
    assert card["x-gaia-a2a-tasks"]["get"] == "GET /a2a/tasks/<seq>"
    assert card["x-gaia-a2a-tasks"]["list"] == "GET /a2a/tasks"
    assert card["capabilities"] == {
        "streaming": False,
        "pushNotifications": False,
        "stateTransitionHistory": False,
    }
    assert card["authentication"] == {"schemes": []}
    endpoints = card["x-gaia-service-endpoints"]
    assert "POST /a2a/tasks" in endpoints
    assert "GET /a2a/tasks/<seq>" in endpoints

    code, description = server.call("GET", "/")
    assert code == 200
    assert "POST /a2a/tasks" in description["endpoints"]
    assert "GET /a2a/tasks" in description["endpoints"]
    assert "no spec compliance is claimed" in description["a2a_tasks"]
