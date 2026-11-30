"""SI-146 (COST-RATES-1): operator-supplied rate table.

Pins:

- rate supplied -> priced correctly: monetary_cost is the
  recorded quantity multiplied by the operator's rate, for
  that measure alone, in totals / per-task / per-tool
  buckets, with quantity, rate and currency shown beside it;
- no rate table -> SI-134 behaviour unchanged: every
  monetary_cost is null, money is named NOT RECORDED, and
  no rate table is reported;
- partial table -> only the rated measures are priced; the
  unrated measures stay null and are named as unrated;
- a rated measure whose quantity was not recorded stays
  null (absent, not zero) — never zero-filled pricing;
- no blanket figure: there is no scalar/total monetary_cost
  anywhere; pricing exists only per measure;
- malformed rate tables fail closed with a clear error and
  price nothing: bad JSON, missing file, missing currency,
  unknown measure, unknown top-level key, string / negative
  / non-finite rate;
- resolution follows the existing Gaia config pattern:
  explicit argument > SI_GAIA_COST_RATES_FILE environment;
  a supplied-but-malformed table is never silently ignored;
- CLI wiring: ``si gaia-cost --rates-file`` parses.

Fixture bundles reuse the SI-134 pattern: task fixture +
the proposer's own gateway attempt/response journaling
writers. No live node is touched.
"""
import json

import pytest

from si.bundle import init_bundle, load_bundle
from si.cli import build_parser as build_si_parser
from si.cli import cmd_gaia_cost
from si.gaia import cost as cost_mod
from si.gaia.cost import (
    ENV_RATES_FILE,
    RateTableError,
    cost_bundle,
    load_rate_table_file,
    parse_rate_table,
    resolve_rate_table,
)
from si.gaia.proposer import (
    ATTEMPT_RECORD_KIND,
    build_gateway_response_record,
    journal_gateway_attempt_record,
    journal_response_record,
)
from si.gaia.shadow import record_task_fixture
from si.journal import open_journal
from si.tiny_seed import seed_tiny_bundle


@pytest.fixture()
def mini(tmp_path):
    bundle_dir = init_bundle(str(tmp_path / "mini.si"),
                             name="gaia-si146",
                             journal_backend="embedded")
    seed_tiny_bundle(bundle_dir)
    work = tmp_path / "work"
    work.mkdir()
    return bundle_dir, str(work)


def _gateway_call(journal, task_seq, *, usage, latency_ms):
    attempt_seq = journal_gateway_attempt_record(
        journal,
        {"kind": ATTEMPT_RECORD_KIND, "task_seq": task_seq},
        is_replay=False)
    record = build_gateway_response_record(
        attempt_seq=attempt_seq, task_seq=task_seq,
        outcome_kind="ok",
        transport_label="test-gateway (fixture)",
        is_replay=False, http_status=200,
        latency_ms=latency_ms, usage=usage,
        response_text="{}")
    return journal_response_record(journal, record)


def _build_tokens(mini):
    """A bundle whose journal records prompt=14,
    completion=9, total=18 tokens and latency=150ms
    (two gateway responses, SI-134's numbers)."""
    bundle_dir, work = mini
    manifest = load_bundle(bundle_dir)
    journal = open_journal(bundle_dir, manifest)
    try:
        fixture = record_task_fixture(
            journal, "SI-146 cost-rates scenario", work)
        _gateway_call(
            journal, fixture["seq"],
            usage={"prompt_tokens": 11, "completion_tokens": 7,
                   "total_tokens": 18},
            latency_ms=120)
        _gateway_call(
            journal, fixture["seq"],
            usage={"prompt_tokens": 3, "completion_tokens": 2},
            latency_ms=30)
        return bundle_dir, fixture["seq"]
    finally:
        journal.close()


def _write_rates(tmp_path, data, name="rates.json"):
    path = tmp_path / name
    if isinstance(data, str):
        path.write_text(data, encoding="utf-8")
    else:
        path.write_text(json.dumps(data), encoding="utf-8")
    return str(path)


# -- (1) rate supplied -> priced correctly ------------------------------------

def test_rate_supplied_prices_per_measure(mini, tmp_path):
    bundle_dir, task_seq = _build_tokens(mini)
    rates_file = _write_rates(tmp_path, {
        "currency": "USD",
        "rates": {"prompt_tokens": 0.5,
                  "completion_tokens": 2.0,
                  "execution_wall_time_seconds": 3.0},
    })
    report = cost_bundle(bundle_dir, rates_file=rates_file)
    totals = report["totals"]
    priced = totals["monetary_costs"]
    # 14 x 0.5 and 9 x 2.0, exactly, per measure.
    assert priced["prompt_tokens"] == {
        "quantity": 14, "rate": 0.5, "currency": "USD",
        "monetary_cost": 7.0}
    assert priced["completion_tokens"]["monetary_cost"] == 18.0
    # Rated but not recorded in this journal: null, not 0.
    assert priced["execution_wall_time_seconds"]["rate"] == 3.0
    assert priced["execution_wall_time_seconds"]["quantity"] is None
    assert priced["execution_wall_time_seconds"][
        "monetary_cost"] is None
    # The rate table itself is reported with its source.
    assert report["rate_table"]["currency"] == "USD"
    assert report["rate_table"]["source"] == \
        f"file:{rates_file}"
    assert report["rate_table"]["rated_measures"] == [
        "completion_tokens", "execution_wall_time_seconds",
        "prompt_tokens"]
    # Money is no longer blanket NOT RECORDED; the unrated
    # remainder is named instead.
    quantities = {e["quantity"] for e in report["not_recorded"]}
    assert "monetary_cost" not in quantities
    assert "monetary_cost_for_unrated_measures" in quantities
    # Per-task bucket is priced the same way.
    task = report["tasks"][0]
    assert task["task_seq"] == task_seq
    assert task["monetary_costs"]["prompt_tokens"][
        "monetary_cost"] == 7.0
    # Text rendering shows the per-measure figures.
    text = cost_mod.render_text(report, bundle_dir=bundle_dir)
    assert "monetary_cost[prompt_tokens]: 7.0 USD" in text


def test_rates_argument_dict_prices(mini):
    bundle_dir, _seq = _build_tokens(mini)
    report = cost_bundle(bundle_dir, rates={
        "currency": "EUR", "rates": {"total_tokens": 1.0}})
    priced = report["totals"]["monetary_costs"]
    assert priced["total_tokens"]["monetary_cost"] == 18.0
    assert priced["total_tokens"]["currency"] == "EUR"


# -- (2) no rate -> null --------------------------------------------------------

def test_no_rate_table_stays_null_and_not_recorded(mini):
    bundle_dir, _seq = _build_tokens(mini)
    report = cost_bundle(bundle_dir, env={})
    assert report["rate_table"] is None
    for entry in report["totals"]["monetary_costs"].values():
        assert entry["rate"] is None
        assert entry["currency"] is None
        assert entry["monetary_cost"] is None
    quantities = {e["quantity"] for e in report["not_recorded"]}
    assert "monetary_cost" in quantities


def test_empty_bundle_rated_measure_stays_null(mini, tmp_path):
    bundle_dir, _work = mini
    rates_file = _write_rates(tmp_path, {
        "currency": "USD", "rates": {"prompt_tokens": 1.0}})
    report = cost_bundle(bundle_dir, rates_file=rates_file)
    entry = report["totals"]["monetary_costs"]["prompt_tokens"]
    assert entry["quantity"] is None
    assert entry["monetary_cost"] is None


# -- (3) partial table -> only rated measures priced ----------------------------

def test_partial_table_prices_only_rated_measures(mini, tmp_path):
    bundle_dir, _seq = _build_tokens(mini)
    rates_file = _write_rates(tmp_path, {
        "currency": "USD", "rates": {"prompt_tokens": 0.5}})
    report = cost_bundle(bundle_dir, rates_file=rates_file)
    priced = report["totals"]["monetary_costs"]
    assert priced["prompt_tokens"]["monetary_cost"] == 7.0
    for measure in ("completion_tokens", "total_tokens",
                    "model_latency_ms",
                    "execution_wall_time_seconds",
                    "execution_result_bytes"):
        assert priced[measure]["rate"] is None
        assert priced[measure]["monetary_cost"] is None
    assert report["rate_table"]["unrated_measures"] == [
        "completion_tokens", "total_tokens", "model_latency_ms",
        "execution_wall_time_seconds",
        "execution_result_bytes"]


def test_no_blanket_total_monetary_figure(mini, tmp_path):
    bundle_dir, _seq = _build_tokens(mini)
    rates_file = _write_rates(tmp_path, {
        "currency": "USD",
        "rates": {"prompt_tokens": 0.5, "total_tokens": 1.0}})
    report = cost_bundle(bundle_dir, rates_file=rates_file)
    totals = report["totals"]
    # Pricing lives only inside the per-measure dict; there
    # is no scalar monetary_cost on any bucket or report.
    assert "monetary_cost" not in totals
    assert "monetary_cost" not in report
    assert isinstance(totals["monetary_costs"], dict)
    # Overlapping measures are priced independently, never
    # summed: 7.0 and 18.0 coexist, no 25.0 figure exists.
    assert totals["monetary_costs"]["prompt_tokens"][
        "monetary_cost"] == 7.0
    assert totals["monetary_costs"]["total_tokens"][
        "monetary_cost"] == 18.0


# -- (4) malformed rate table -> fail closed -------------------------------------

@pytest.mark.parametrize("data", [
    {"rates": {"prompt_tokens": 1.0}},                       # no currency
    {"currency": "", "rates": {"prompt_tokens": 1.0}},       # empty currency
    {"currency": "USD"},                                     # no rates
    {"currency": "USD", "rates": {"bogus_measure": 1.0}},    # unknown measure
    {"currency": "USD", "rates": {"prompt_tokens": "1.0"}},  # string rate
    {"currency": "USD", "rates": {"prompt_tokens": -1.0}},   # negative rate
    {"currency": "USD", "rates": {"prompt_tokens": True}},   # bool rate
    {"currency": "USD", "rates": {}, "extra": 1},            # unknown key
    ["not", "an", "object"],                                 # not an object
])
def test_malformed_rate_table_data_fails_closed(data):
    with pytest.raises(RateTableError):
        parse_rate_table(data)


def test_malformed_rate_table_file_fails_closed(mini, tmp_path):
    bundle_dir, _seq = _build_tokens(mini)
    bad = _write_rates(tmp_path, "{not json", name="bad.json")
    with pytest.raises(RateTableError, match="not valid JSON"):
        load_rate_table_file(bad)
    with pytest.raises(RateTableError):
        cost_bundle(bundle_dir, rates_file=bad)
    missing = str(tmp_path / "nope.json")
    with pytest.raises(RateTableError, match="cannot be read"):
        cost_bundle(bundle_dir, rates_file=missing)
    # CLI execute refuses too (exit 1), pricing nothing.
    args = cost_mod.build_parser().parse_args(
        [bundle_dir, "--rates-file", bad])
    assert cost_mod.execute(args) == 1


def test_non_finite_rate_fails_closed():
    with pytest.raises(RateTableError):
        parse_rate_table({"currency": "USD",
                          "rates": {"prompt_tokens":
                                    float("inf")}})


# -- resolution: argument > environment -------------------------------------------

def test_env_var_supplies_rate_table(mini, tmp_path):
    bundle_dir, _seq = _build_tokens(mini)
    rates_file = _write_rates(tmp_path, {
        "currency": "USD", "rates": {"prompt_tokens": 0.5}})
    report = cost_bundle(
        bundle_dir, env={ENV_RATES_FILE: rates_file})
    assert report["totals"]["monetary_costs"][
        "prompt_tokens"]["monetary_cost"] == 7.0
    # Argument beats environment.
    other = _write_rates(tmp_path, {
        "currency": "USD", "rates": {"prompt_tokens": 1.0}},
        name="other.json")
    report2 = cost_bundle(
        bundle_dir, rates_file=other,
        env={ENV_RATES_FILE: rates_file})
    assert report2["totals"]["monetary_costs"][
        "prompt_tokens"]["monetary_cost"] == 14.0


def test_malformed_env_table_is_not_silently_ignored(
        mini, tmp_path):
    bundle_dir, _seq = _build_tokens(mini)
    bad = _write_rates(tmp_path, "{nope", name="badenv.json")
    with pytest.raises(RateTableError):
        resolve_rate_table(env={ENV_RATES_FILE: bad})
    with pytest.raises(RateTableError):
        cost_bundle(bundle_dir, env={ENV_RATES_FILE: bad})


def test_resolve_returns_none_when_nothing_supplied():
    assert resolve_rate_table(env={}) is None


# -- CLI wiring ---------------------------------------------------------------------

def test_cli_parser_wires_rates_file():
    parser = build_si_parser()
    args = parser.parse_args(
        ["gaia-cost", "some.si", "--rates-file", "r.json"])
    assert args.func is cmd_gaia_cost
    assert args.rates_file == "r.json"
    args2 = parser.parse_args(["gaia-cost", "some.si"])
    assert args2.rates_file is None
    mod_args = cost_mod.build_parser().parse_args(
        ["some.si", "--rates-file", "r.json"])
    assert mod_args.rates_file == "r.json"
