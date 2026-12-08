"""SI-156 (RESIDENCY-WATCH-1): the gaia residency watch.

Pins:

- the ``--once`` report reproduces the node's payload as
  reported — per model, name and state — in text and in
  JSON, against a fake residency server (stdlib
  http.server in a thread) serving recorded-shape
  payloads in the live shape observed 2026-12-08;
- the port discipline: the recorded-shape payload carries
  no port or endpoint field for any model, so the report
  says "not reported by the node" and reports no port
  anywhere; a payload variant that DOES carry an
  ``inference_endpoint`` field has it surfaced verbatim
  (data when present, absence stated when not — never an
  invented port);
- ``--journal`` appends exactly one ``residency_watch``
  experience entry per poll through the existing journal
  machinery: the hash chain verifies through the existing
  read path afterwards, and the bundle still passes
  ``load_bundle`` (the append leaves it fully verified,
  manifest re-anchored);
- changed/unchanged marking: a first journaled snapshot
  is changed (every model transitions from nothing), an
  identical repeat is ``changed: false`` with no
  transitions, and a mutated payload is ``changed: true``
  with exactly the state transition that moved;
- fail closed: unreachable endpoint, malformed JSON, a
  payload with no ``models`` list, and a model entry
  missing its ``state`` field each fail with a non-zero
  exit and journal NOTHING (journal tip and watch-entry
  count unchanged);
- CLI wiring: ``si gaia-residency-watch`` parses to the
  residency-watch command in both modes.

No live node is touched: the only server is the fake.
Fixture bundles are built through the real machinery
(``init_bundle`` + the tiny seed), as in SI-131/SI-134.
"""
import json
import socket
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from si.bundle import init_bundle, load_bundle
from si.cli import build_parser as build_si_parser
from si.cli import cmd_gaia_residency_watch
from si.gaia import residency_watch as watch
from si.journal import open_journal
from si.tiny_seed import seed_tiny_bundle


# -- the recorded live payload shape (2026-12-08) ---------------------------

LIVE_SHAPE = {
    "models": [
        {"model": "imagine-v12", "state": "stopped",
         "operator_fault": False, "try_elsewhere": True},
        {"model": "imagine-v13", "state": "resident",
         "operator_fault": False, "try_elsewhere": False,
         "ctx_pool": 4096, "parallel": 1, "ctx_per_slot": 4096},
        {"model": "smollm2", "state": "resident",
         "operator_fault": False, "try_elsewhere": False},
    ]
}


class _ResidencyHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path != "/gaia/v1/residency":
            self.send_response(404)
            self.end_headers()
            return
        body = self.server.payload_body
        self.send_response(self.server.status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):  # keep the suite quiet
        pass


@pytest.fixture()
def fake_node():
    server = ThreadingHTTPServer(("127.0.0.1", 0),
                                 _ResidencyHandler)
    server.payload_body = json.dumps(LIVE_SHAPE).encode()
    server.status = 200
    thread = threading.Thread(target=server.serve_forever,
                              daemon=True)
    thread.start()
    yield server, f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()
    server.server_close()


def _set_payload(server, payload):
    server.payload_body = json.dumps(payload).encode()


@pytest.fixture()
def bundle(tmp_path):
    bundle_dir = init_bundle(str(tmp_path / "watch.si"),
                             name="gaia-si156",
                             journal_backend="embedded")
    seed_tiny_bundle(bundle_dir)
    return bundle_dir


def _closed_port_url():
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    return f"http://127.0.0.1:{port}"


def _watch_rows(bundle_dir):
    journal = open_journal(bundle_dir)
    try:
        assert journal.verify_chain()
        rows = journal.backend.find(
            "experiences",
            filter={"kind": watch.WATCH_RECORD_KIND},
            sort="seq")
        return rows, journal.tip()
    finally:
        journal.close()


def _json_from(capsys) -> dict:
    out = capsys.readouterr().out
    return json.loads(out[out.index("{"):])


# -- --once ------------------------------------------------------------------

def test_once_text_report(fake_node, capsys):
    _, base = fake_node
    args = watch.build_parser().parse_args(["--once", base])
    assert watch.execute(args) == 0
    out = capsys.readouterr().out
    assert "imagine-v13: state=resident" in out
    assert "imagine-v12: state=stopped" in out
    assert "smollm2: state=resident" in out
    # the recorded-shape payload carries no port: the report
    # says so, per model and in summary, and invents nothing
    assert "inference endpoint: not reported by the node" in out
    assert "NOT REPORTED" in out


def test_once_json_report(fake_node, capsys):
    _, base = fake_node
    args = watch.build_parser().parse_args(
        ["--once", base, "--json"])
    assert watch.execute(args) == 0
    report = _json_from(capsys)
    assert report["source_url"] == base + "/gaia/v1/residency"
    assert report["port_reported"] is False
    by_model = {m["model"]: m for m in report["models"]}
    assert by_model["imagine-v13"]["state"] == "resident"
    assert by_model["imagine-v13"]["inference_endpoint"] is None
    assert by_model["imagine-v13"]["endpoint_reported"] is False
    # the node's own fields ride along verbatim
    assert by_model["imagine-v13"]["reported"]["ctx_pool"] == 4096
    assert by_model["imagine-v12"]["try_elsewhere"] is True


def test_once_endpoint_field_surfaced_verbatim(fake_node, capsys):
    server, base = fake_node
    payload = json.loads(json.dumps(LIVE_SHAPE))
    payload["models"][1]["inference_endpoint"] = \
        "http://127.0.0.1:39117"
    _set_payload(server, payload)
    args = watch.build_parser().parse_args(
        ["--once", base, "--json"])
    assert watch.execute(args) == 0
    report = _json_from(capsys)
    by_model = {m["model"]: m for m in report["models"]}
    assert by_model["imagine-v13"]["inference_endpoint"] == \
        "http://127.0.0.1:39117"
    assert by_model["imagine-v13"]["endpoint_reported"] is True
    assert report["port_reported"] is True
    # a model whose entry carries no endpoint still reports none
    assert by_model["smollm2"]["inference_endpoint"] is None


def test_once_unreachable_fails(capsys):
    args = watch.build_parser().parse_args(
        ["--once", _closed_port_url()])
    assert watch.execute(args) == 1
    assert "residency poll failed" in capsys.readouterr().err


def test_once_missing_models_fails(fake_node, capsys):
    server, base = fake_node
    _set_payload(server, {"nodes": []})
    args = watch.build_parser().parse_args(["--once", base])
    assert watch.execute(args) == 1


# -- --journal ---------------------------------------------------------------

def test_journal_appends_and_chain_verifies(fake_node, bundle,
                                            capsys):
    _, base = fake_node
    args = watch.build_parser().parse_args(
        ["--journal", bundle, base])
    assert watch.execute(args) == 0
    out = capsys.readouterr().out
    assert "changed=True" in out

    rows, _tip = _watch_rows(bundle)
    assert len(rows) == 1
    record = rows[0]["record"]
    assert record["kind"] == watch.WATCH_RECORD_KIND
    assert record["source_url"] == base + "/gaia/v1/residency"
    assert record["changed"] is True
    assert record["previous_watch_seq"] is None
    assert record["port_reported"] is False
    assert {t["model"] for t in record["transitions"]} == \
        {"imagine-v12", "imagine-v13", "smollm2"}
    assert all(t["from_state"] is None
               for t in record["transitions"])
    assert {m["model"]: m["state"]
            for m in record["models"]}["imagine-v13"] == "resident"
    # the append left the bundle fully verified for its
    # next opener (load_bundle's anchor check passes)
    load_bundle(bundle)


def test_journal_repeat_unchanged_then_changed(fake_node,
                                                bundle):
    server, base = fake_node
    parser = watch.build_parser()
    assert watch.execute(parser.parse_args(
        ["--journal", bundle, base])) == 0
    assert watch.execute(parser.parse_args(
        ["--journal", bundle, base])) == 0

    rows, _tip = _watch_rows(bundle)
    assert len(rows) == 2
    second = rows[1]["record"]
    assert second["changed"] is False
    assert second["transitions"] == []
    assert second["previous_watch_seq"] == rows[0]["seq"]

    payload = json.loads(json.dumps(LIVE_SHAPE))
    payload["models"][2]["state"] = "stopped"
    _set_payload(server, payload)
    assert watch.execute(parser.parse_args(
        ["--journal", bundle, base])) == 0

    rows, _tip = _watch_rows(bundle)
    assert len(rows) == 3
    third = rows[2]["record"]
    assert third["changed"] is True
    assert third["transitions"] == [
        {"model": "smollm2", "from_state": "resident",
         "to_state": "stopped"}]
    assert third["previous_watch_seq"] == rows[1]["seq"]
    load_bundle(bundle)


def test_journal_unreachable_journals_nothing(bundle, capsys):
    rows_before, tip_before = _watch_rows(bundle)
    args = watch.build_parser().parse_args(
        ["--journal", bundle, _closed_port_url()])
    assert watch.execute(args) == 1
    assert "residency poll failed" in capsys.readouterr().err
    rows_after, tip_after = _watch_rows(bundle)
    assert rows_after == rows_before == []
    assert tip_after == tip_before


def test_journal_malformed_json_journals_nothing(fake_node,
                                                 bundle):
    server, base = fake_node
    server.payload_body = b"{not json"
    rows_before, tip_before = _watch_rows(bundle)
    args = watch.build_parser().parse_args(
        ["--journal", bundle, base])
    assert watch.execute(args) == 1
    rows_after, tip_after = _watch_rows(bundle)
    assert rows_after == rows_before == []
    assert tip_after == tip_before


def test_journal_missing_entry_fields_journals_nothing(
        fake_node, bundle):
    server, base = fake_node
    _set_payload(server, {"models": [{"model": "imagine-v13"}]})
    rows_before, tip_before = _watch_rows(bundle)
    args = watch.build_parser().parse_args(
        ["--journal", bundle, base])
    assert watch.execute(args) == 1
    rows_after, tip_after = _watch_rows(bundle)
    assert rows_after == rows_before == []
    assert tip_after == tip_before


def test_journal_missing_models_journals_nothing(fake_node,
                                                 bundle):
    server, base = fake_node
    _set_payload(server, {"models": "not-a-list"})
    args = watch.build_parser().parse_args(
        ["--journal", bundle, base])
    assert watch.execute(args) == 1
    rows, _tip = _watch_rows(bundle)
    assert rows == []


# -- pure diff + CLI wiring ----------------------------------------------------

def test_diff_snapshots_first_and_repeat():
    models = LIVE_SHAPE["models"]
    first = watch.diff_snapshots(None, models)
    assert first["changed"] is True
    assert len(first["transitions"]) == 3
    repeat = watch.diff_snapshots(models, models)
    assert repeat == {"changed": False, "transitions": []}


def test_cli_wiring():
    parser = build_si_parser()
    args = parser.parse_args(
        ["gaia-residency-watch", "--once",
         "http://127.0.0.1:11435"])
    assert args.func is cmd_gaia_residency_watch
    assert args.once == "http://127.0.0.1:11435"
    args = parser.parse_args(
        ["gaia-residency-watch", "--journal", "b.si",
         "http://127.0.0.1:11435", "--json"])
    assert args.func is cmd_gaia_residency_watch
    assert args.journal == "b.si"
    assert args.url == "http://127.0.0.1:11435"
    assert args.json is True
