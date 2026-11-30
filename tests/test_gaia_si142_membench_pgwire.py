"""SI-142 / MEMBENCH-PGWIRE: the membench journal side on
the real NEDB engine over pgwire.

SI-130 measured the journal side on the embedded sqlite
backend. This file pins the SI-142 extension:

- the default is unchanged: run_membench() with no backend
  argument runs embedded, records journal_backend
  'embedded', and produces the SI-130 outcomes;
- an unknown backend name is refused (init_bundle fails
  closed with ValueError) — there is no silent fallback;
- the pgwire run (journal_backend='nedb') stands up a real
  nedbd-v2 via the existing NedbJournalBackend autostart,
  records pgwire provenance (endpoint, database, daemon
  version), and — the slice's central claim — returns
  per-question journal outcomes IDENTICAL to the embedded
  run: fixture, questions, ranker, and k are the same, so
  only the store transport differs and it must not change
  a single retrieval;
- the CLI flag parses to the documented default and value.

The pgwire tests spawn the real daemon (a few seconds),
like tests/test_nedb_backend.py; they require
requirements-nedb.txt, as that file does.
"""
import json
import os

import pytest

from si.cli import build_parser
from si.gaia.membench import (JournalRetriever, load_fixture,
                              run_membench)


@pytest.fixture(scope="module")
def fixture():
    return load_fixture()


# ---------------------------------------------------------------------------
# The default is the SI-130 configuration, unchanged
# ---------------------------------------------------------------------------

def test_default_backend_is_embedded_and_recorded():
    results = run_membench()
    assert results["journal_backend"] == "embedded"
    prov = results["journal_backend_provenance"]
    assert prov["journal_backend"] == "embedded"
    assert prov["backend_class"] == "EmbeddedBackend"
    assert results["systems"]["journal"]["hits"] == 40
    assert results["systems"]["journal"]["rate"] == 1.0
    assert results["run"]["duration_seconds"] >= 0


def test_unknown_journal_backend_rejected(fixture):
    with pytest.raises(ValueError):
        JournalRetriever(fixture["sessions"],
                         journal_backend="bogus")


# ---------------------------------------------------------------------------
# The pgwire run: real daemon, recorded provenance, exact parity
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def embedded_results():
    return run_membench()


@pytest.fixture(scope="module")
def pgwire_results():
    return run_membench(journal_backend="nedb")


def test_pgwire_provenance_is_real(pgwire_results):
    assert pgwire_results["journal_backend"] == "nedb"
    prov = pgwire_results["journal_backend_provenance"]
    assert prov["backend_class"] == "NedbJournalBackend"
    assert "pgwire" in prov["transport"]
    assert prov["host"] == "127.0.0.1"
    assert isinstance(prov["pg_port"], int)
    assert prov["dbname"].startswith("si_")
    assert prov["nedbd_version"] is not None
    assert prov["nedbd_version"].startswith("nedbd-v2")
    assert prov["nedb_engine_wheel"]


def test_pgwire_journal_outcomes_match_embedded(
        pgwire_results, embedded_results):
    """Row-for-row parity: same fixture, same questions,
    same ranker, same k — the pgwire journal must retrieve
    exactly what the embedded journal retrieved, in the
    same order, for every one of the 40 questions."""
    assert pgwire_results["fixture"]["fixture_sha256"] == \
        embedded_results["fixture"]["fixture_sha256"]
    assert pgwire_results["k"] == embedded_results["k"]
    for new, old in zip(pgwire_results["per_question"],
                        embedded_results["per_question"]):
        assert new["id"] == old["id"]
        assert new["journal"] == old["journal"]
    assert pgwire_results["systems"]["journal"] == \
        embedded_results["systems"]["journal"]


# ---------------------------------------------------------------------------
# CLI wiring
# ---------------------------------------------------------------------------

def test_cli_journal_backend_flag():
    parser = build_parser()
    args = parser.parse_args(["gaia-membench"])
    assert args.journal_backend == "embedded"
    args = parser.parse_args(
        ["gaia-membench", "--journal-backend", "nedb"])
    assert args.journal_backend == "nedb"
    with pytest.raises(SystemExit):
        parser.parse_args(
            ["gaia-membench", "--journal-backend", "bogus"])


def test_cli_pgwire_run_writes_labelled_results(tmp_path):
    from si.cli import main
    rc = main(["gaia-membench", "--journal-backend", "nedb",
               "--out", str(tmp_path)])
    assert rc == 0
    with open(os.path.join(str(tmp_path), "results.json"),
              encoding="utf-8") as fh:
        written = json.load(fh)
    assert written["journal_backend"] == "nedb"
    assert written["systems"]["journal"]["hits"] == 40
    with open(os.path.join(str(tmp_path), "summary.md"),
              encoding="utf-8") as fh:
        summary = fh.read()
    assert "Journal backend: nedb" in summary
    assert "NOT LoCoMo" in summary
