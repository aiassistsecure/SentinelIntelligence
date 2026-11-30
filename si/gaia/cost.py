"""Gaia COST-1: cost accounting from the journal (SI-134;
Phase 2, Roadmap Completion lane).

The journal already records what ran — tool intents and
their gate verdicts, claims, executions and their outcomes,
and the proposer's gateway attempts and responses. This
module is a read-only rollup over that record. It answers
"what did this bundle's work cost?" **only in the units the
journal actually carries**:

- counts it can count exactly: intents (per task, per tool,
  per verdict, per folded state), folded outcomes by status,
  journaled claims and recovery re-claims, proposal attempts
  and responses;
- quantities the journal measured: executor wall time
  (``wall_time_seconds`` on genuine ``tool_result`` execution
  records — the executor's own measurement, summed as
  recorded), result bytes on those same records, and the
  gateway-reported token usage + client-observed latency on
  ``gaia_proposal_response`` records (journaled as reported,
  §10.3 — summed only over the responses that reported them,
  with the coverage count printed beside the sum so a
  partial sum is never mistaken for a complete one).

And it names what the journal does **not** carry, as
explicit ``not_recorded`` entries — first among them money:
**no journal record carries a price, a rate, a currency,
or a dollar amount, and no price table exists in this
codebase.** A dollar figure is therefore never computed —
never tokens multiplied by an imagined rate. Where a
response reported no usage, tokens are absent, not zero;
the rollup says so rather than printing a misleading 0.

Every measure in the report names its source (record kind
+ field) in the ``measures`` table: a number without a
journal source does not appear.

The fold reuses the existing machinery — the queue fold
(:func:`si.gaia.queue.fold_queue`) for intent/verdict/
outcome counts, and the diff view's / resume's open path
(the chain is verified before anything is folded; a broken
chain refuses, fail closed). Read-only: it journals
nothing, claims nothing, executes nothing, writes nothing
to the bundle.

Honest scope: this is accounting of **what the journal
saw** — not billing, not pricing, not a budget system. A
run whose model calls or executions happened outside the
journaled paths is invisible to it. Executions the seam
journaled without an executor record contribute their
counts (through the fold) but no wall time — none was
recorded for them.

Usage (also wired into the main CLI as ``si gaia-cost``)::

    si gaia-cost <bundle> [--json]

SI-146 (COST-RATES-1) adds one, and only one, way for a
monetary figure to appear: an **operator-supplied rate
table**. The operator supplies rates in a JSON file —
directly with ``--rates-file <path>`` / the ``rates_file``
argument, or by naming the file in the
``SI_GAIA_COST_RATES_FILE`` environment variable (explicit
argument > environment, the BackendConfig resolution
pattern). There are **no invented or default rates**: this
module ships no rate, no currency, and no price of any
kind. Where the supplied table carries a rate for a
recorded measure, that measure — and only that measure —
is priced as ``quantity × rate`` and reported per-measure
under ``monetary_costs``. Where no rate is supplied for a
measure, its ``monetary_cost`` stays ``null``. Where a
rated measure was not recorded (quantity ``null``), its
``monetary_cost`` also stays ``null`` — absent, not zero.
There is no blanket or total monetary figure: measures
are never summed into one cost, because rates for
overlapping measures (e.g. ``total_tokens`` alongside
``prompt_tokens``) would double-count. A malformed rate
table fails closed with a clear error and prices nothing.
With no rate table supplied at all, SI-134 behaviour is
unchanged: money is named NOT RECORDED and no monetary
figure is computed. See ``docs/SI-146-cost-rates.md``.

CPU only; no network; no secrets.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from dataclasses import dataclass, field

from si.gaia.proposer import (
    ATTEMPT_RECORD_KIND, RESPONSE_RECORD_KIND)
from si.gaia.queue import _is_non_execution, fold_queue

#: Scope label printed with every command's output.
COST_LABEL: str = (
    "cost accounting (SI-134/COST-1): a read-only rollup "
    "of the bundle's journal, in the units the journal "
    "actually carries — counts, executor wall time, "
    "gateway-reported tokens. Quantities the journal does "
    "not record (money first among them) are named NOT "
    "RECORDED, never estimated. Not billing, not pricing, "
    "not a budget system")

#: The measure → journal-source table. Every number in the
#: report traces to one of these lines; a measure with no
#: journal source does not appear in the report at all.
MEASURES: tuple = (
    {"measure": "intents",
     "source": "self_edits rows of kind 'tool', folded by "
               "si.gaia.queue.fold_queue"},
    {"measure": "intents_by_verdict",
     "source": "the folded intent's gate verdict (the "
               "self-edit row's priced verdict)"},
    {"measure": "intents_by_state",
     "source": "the folded intent's queue state (fold_queue)"},
    {"measure": "outcomes / outcomes_by_status",
     "source": "the folded intent's current outcome "
               "(tool_result records, via fold_queue)"},
    {"measure": "claims",
     "source": "experiences rows of kind 'queue_claim'"},
    {"measure": "recovery_reclaims",
     "source": "experiences rows of kind "
               "'queue_recovery_reclaim'"},
    {"measure": "execution_events",
     "source": "experiences rows of kind 'tool_result' whose "
               "execution dict is a genuine executor record "
               "(not a journaled non-execution)"},
    {"measure": "execution_wall_time_seconds",
     "source": "sum of record.execution.wall_time_seconds "
               "over genuine tool_result records (the "
               "executor's own measurement, as recorded)"},
    {"measure": "execution_result_bytes",
     "source": "sum of record.execution.result_bytes over "
               "genuine tool_result records"},
    {"measure": "model_attempts",
     "source": "experiences rows of kind "
               "'gaia_proposal_attempt'"},
    {"measure": "model_responses / model_responses_by_outcome",
     "source": "experiences rows of kind "
               "'gaia_proposal_response' (record.outcome)"},
    {"measure": "prompt_tokens / completion_tokens / "
               "total_tokens",
     "source": "sum of record.transport.usage.<key> over "
               "gaia_proposal_response records that reported "
               "usage (gateway-reported, journaled as "
               "reported, §10.3); null when no response "
               "reported the key — absent, not zero"},
    {"measure": "model_latency_ms",
     "source": "sum of record.transport.latency_ms over "
               "gaia_proposal_response records that recorded "
               "one (client-observed on the single call, as "
               "labelled in the record); null when none did"},
    {"measure": "monetary_costs (per measure, SI-146)",
     "source": "the recorded quantity above multiplied by "
               "the operator-supplied rate for that measure "
               "alone, from the operator's rate table "
               "(--rates-file / SI_GAIA_COST_RATES_FILE); "
               "null for every measure the operator supplied "
               "no rate for, and null where the quantity "
               "itself was not recorded; no rate exists in "
               "this codebase and none is defaulted"},
)

#: Quantities the journal never carries, named in every
#: report. (Dynamic additions — token usage / latency on a
#: journal where no response recorded them — are appended
#: by :func:`cost_report`.)
NOT_RECORDED: tuple = (
    {"quantity": "monetary_cost",
     "label": "NOT RECORDED — no journal record carries a "
              "price, rate, currency, or dollar amount, and "
              "no price table exists in this codebase; a "
              "monetary figure is never computed or "
              "estimated from tokens"},
    {"quantity": "per_execution_token_usage",
     "label": "NOT RECORDED — tool_result execution "
              "records carry no token/usage fields; tokens "
              "exist only on gaia_proposal_response records, "
              "as gateway-reported usage"},
    {"quantity": "execution_wall_time_for_non_executed_intents",
     "label": "NOT RECORDED — non-execution records "
              "deliberately carry no measured fields: "
              "nothing ran, so no wall time exists to "
              "record (executor discipline)"},
    {"quantity": "model_call_server_time",
     "label": "NOT RECORDED — the only model-call duration "
              "in the journal is the client-observed "
              "latency_ms on gaia_proposal_response records; "
              "no server-side generation time is recorded"},
)


# ---------------------------------------------------------------------------
# SI-146: operator-supplied rate table (no invented defaults)
# ---------------------------------------------------------------------------

#: Environment variable naming the operator's rate-table
#: JSON file. It holds a PATH, never rates or secrets
#: inline (the BackendConfig api_key_env pattern).
ENV_RATES_FILE: str = "SI_GAIA_COST_RATES_FILE"

#: Measures a rate table may price: exactly the numeric
#: measures the journal records (see MEASURES above). A
#: rate naming anything else is malformed and fails closed.
RATEABLE_MEASURES: tuple = (
    "prompt_tokens",
    "completion_tokens",
    "total_tokens",
    "model_latency_ms",
    "execution_wall_time_seconds",
    "execution_result_bytes",
)


class RateTableError(ValueError):
    """The operator-supplied rate table is malformed,
    unreadable, or names something unpriceable. Raised
    before any pricing happens — fail closed, no silent
    pricing, no partial pricing from a bad table."""


@dataclass(frozen=True)
class RateTable:
    """A validated operator-supplied rate table.

    ``rates`` maps a rateable measure name to the operator's
    rate in ``currency`` units **per single recorded unit**
    of that measure (per token, per second, per byte, per
    millisecond, as the measure is recorded). ``source``
    records where the table came from for the report.
    There is deliberately no default instance of this class
    anywhere: a table exists only because an operator
    supplied one."""

    currency: str
    rates: dict = field(default_factory=dict)
    source: str = "argument"

    def rate_for(self, measure: str):
        """The operator's rate for ``measure``, or ``None``
        when the table carries no rate for it."""
        return self.rates.get(measure)


def parse_rate_table(data, *, source: str = "argument") -> RateTable:
    """Validate already-decoded rate-table data and build a
    :class:`RateTable`. Any defect raises
    :class:`RateTableError` — nothing is priced from a
    table that does not validate whole."""
    if not isinstance(data, dict):
        raise RateTableError(
            f"rate table from {source} must be a JSON object "
            f"with 'currency' and 'rates', got "
            f"{type(data).__name__}")
    unknown_keys = sorted(set(data) - {"currency", "rates"})
    if unknown_keys:
        raise RateTableError(
            f"rate table from {source} has unknown top-level "
            f"key(s) {unknown_keys} — expected only "
            f"'currency' and 'rates'")
    currency = data.get("currency")
    if not isinstance(currency, str) or not currency.strip():
        raise RateTableError(
            f"rate table from {source} must name a non-empty "
            f"'currency' string supplied by the operator — "
            f"no currency is assumed or defaulted")
    rates = data.get("rates")
    if not isinstance(rates, dict):
        raise RateTableError(
            f"rate table from {source} must carry a 'rates' "
            f"object mapping measure names to rates")
    clean: dict = {}
    for measure, rate in rates.items():
        if measure not in RATEABLE_MEASURES:
            raise RateTableError(
                f"rate table from {source} names unknown "
                f"measure {measure!r} — rateable measures are "
                f"{list(RATEABLE_MEASURES)}")
        if not _is_number(rate) or not math.isfinite(rate) \
                or rate < 0:
            raise RateTableError(
                f"rate for {measure!r} in rate table from "
                f"{source} must be a finite, non-negative "
                f"number, got {rate!r}")
        clean[measure] = rate
    return RateTable(currency=currency.strip(), rates=clean,
                     source=source)


def load_rate_table_file(path: str) -> RateTable:
    """Load and validate the operator's rate-table JSON
    file at ``path``. A missing, unreadable, or malformed
    file raises :class:`RateTableError` (fail closed)."""
    try:
        with open(path, "r", encoding="utf-8") as f:
            raw = f.read()
    except OSError as e:
        raise RateTableError(
            f"rate table file {path!r} cannot be read: {e}"
        ) from e
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as e:
        raise RateTableError(
            f"rate table file {path!r} is not valid JSON: "
            f"{e}") from e
    return parse_rate_table(data, source=f"file:{path}")


def resolve_rate_table(rates=None, rates_file=None,
                       env=None) -> RateTable | None:
    """Resolve the operator's rate table, or ``None`` when
    the operator supplied none (the SI-134 not-recorded
    behaviour then applies unchanged).

    Resolution order, per field following the BackendConfig
    pattern: an explicit ``rates`` value (a RateTable or a
    decoded dict) or ``rates_file`` path (argument) wins;
    otherwise the file named by ``SI_GAIA_COST_RATES_FILE``
    in the environment is loaded; otherwise ``None``.
    ``env`` defaults to ``os.environ`` and is injectable
    for tests. A supplied-but-malformed table raises
    :class:`RateTableError` — it is never silently ignored
    in favour of no pricing or of another layer."""
    if rates is not None:
        if isinstance(rates, RateTable):
            return rates
        return parse_rate_table(rates, source="argument")
    if rates_file is not None:
        return load_rate_table_file(rates_file)
    environ = os.environ if env is None else env
    env_path = environ.get(ENV_RATES_FILE)
    if env_path:
        return load_rate_table_file(env_path)
    return None


def _measure_quantity(bucket: dict, measure: str):
    """The recorded quantity for a rateable measure in one
    bucket, or ``None`` when the journal did not record it."""
    if measure in ("prompt_tokens", "completion_tokens",
                    "total_tokens"):
        return bucket["model_calls"][
            measure]
    if measure == "model_latency_ms":
        return bucket["model_calls"]["latency_ms"]
    return bucket[measure]


def price_bucket(bucket: dict, rate_table) -> dict:
    """Per-measure monetary costs for one bucket.

    Returns ``{measure: {"quantity", "rate", "currency",
    "monetary_cost"}}`` covering every rateable measure.
    ``monetary_cost`` is ``quantity × rate`` only where the
    operator supplied a rate AND the journal recorded the
    quantity; in every other case it is ``None`` (null) —
    never zero-filled, never estimated, never blanket-
    filled from another measure. No total is computed."""
    priced: dict = {}
    for measure in RATEABLE_MEASURES:
        quantity = _measure_quantity(bucket, measure)
        rate = rate_table.rate_for(measure) \
            if rate_table is not None else None
        monetary = quantity * rate \
            if (rate is not None and quantity is not None) \
            else None
        priced[measure] = {
            "quantity": quantity,
            "rate": rate,
            "currency": rate_table.currency
            if rate_table is not None else None,
            "monetary_cost": monetary,
        }
    return priced


def _is_number(value) -> bool:
    return isinstance(value, (int, float)) \
        and not isinstance(value, bool)


def _empty_bucket() -> dict:
    return {
        "intents": 0,
        "intents_by_verdict": {},
        "intents_by_state": {},
        "outcomes": 0,
        "outcomes_by_status": {},
        "claims": 0,
        "recovery_reclaims": 0,
        "execution_events": 0,
        "non_execution_records": 0,
        "execution_wall_time_seconds": None,
        "execution_result_bytes": None,
        "model_calls": {
            "attempts": 0,
            "responses": 0,
            "responses_by_outcome": {},
            "usage_reported_responses": 0,
            "usage_absent_responses": 0,
            "prompt_tokens": None,
            "completion_tokens": None,
            "total_tokens": None,
            "latency_ms": None,
            "latency_observations": 0,
        },
    }


def _count(table: dict, key) -> None:
    table[key] = table.get(key, 0) + 1


def _add_measure(bucket: dict, field: str, value) -> None:
    """Sum a journal-measured quantity into a bucket: the
    field stays ``None`` (absent) until a record actually
    carries a numeric value for it."""
    if _is_number(value):
        bucket[field] = (bucket[field] or 0) + value


def _add_model_measure(model: dict, field: str, value) -> None:
    if _is_number(value):
        model[field] = (model[field] or 0) + value


def cost_report(journal, rates=None) -> dict:
    """The cost rollup over an already-open journal: tip,
    chain verification, per-task / per-tool / per-verdict
    counts, the journal-measured quantities with their
    sources, and the not-recorded list.

    ``rates`` is an already-resolved :class:`RateTable`
    (SI-146) or ``None``. With a table, each bucket gains
    per-measure ``monetary_costs`` (see :func:`price_bucket`)
    and the blanket monetary NOT RECORDED entry is replaced
    by the rate-table record; without one, SI-134 behaviour
    is unchanged and money stays NOT RECORDED.

    The chain result is *reported* here (``chain_verified``);
    the bundle-level entry point (:func:`cost_bundle`)
    refuses to fold when it does not verify. This function
    only reads — it journals nothing."""
    tip_seq, tip_hash = journal.tip()
    fold = fold_queue(journal)
    states = [fold.by_seq[seq] for seq in sorted(fold.by_seq)]

    totals = _empty_bucket()
    tasks: dict = {}
    tools: dict = {}

    def task_bucket(task_seq) -> dict:
        if task_seq not in tasks:
            tasks[task_seq] = _empty_bucket()
        return tasks[task_seq]

    def tool_bucket(tool) -> dict:
        if tool not in tools:
            tools[tool] = _empty_bucket()
        return tools[tool]

    # -- intents, verdicts, folded outcomes (the queue fold) --
    for state in states:
        for bucket in (totals, task_bucket(state.task_seq),
                       tool_bucket(state.tool)):
            bucket["intents"] += 1
            _count(bucket["intents_by_verdict"],
                   state.verdict or "unpriced")
            _count(bucket["intents_by_state"], state.state)
            if state.outcome_seq is not None:
                bucket["outcomes"] += 1
                _count(bucket["outcomes_by_status"],
                       state.outcome_status or "unknown")

    # -- journal-entry level measures (claims, executions,
    #    model calls), read from the experiences rows --
    intent_task = {state.edit_id: state.task_seq
                   for state in states}
    unattributed_events = 0
    for row in journal.backend.find("experiences") or []:
        record = row.get("record") or {}
        kind = row.get("kind") or record.get("kind")

        if kind == "queue_claim":
            task_seq = record.get("task_seq")
            totals["claims"] += 1
            if task_seq is not None:
                task_bucket(task_seq)["claims"] += 1
            continue
        if kind == "queue_recovery_reclaim":
            task_seq = record.get("task_seq")
            totals["recovery_reclaims"] += 1
            if task_seq is not None:
                task_bucket(task_seq)["recovery_reclaims"] += 1
            continue

        if kind == "tool_result":
            execution = record.get("execution")
            if not isinstance(execution, dict):
                execution = {}
            tool = record.get("tool") or execution.get("tool") \
                or ""
            task_seq = intent_task.get(record.get("intent_id"))
            targets = [totals, tool_bucket(tool)]
            if task_seq is not None:
                targets.append(task_bucket(task_seq))
            elif not _is_non_execution(execution):
                unattributed_events += 1
            if _is_non_execution(execution):
                for bucket in targets:
                    bucket["non_execution_records"] += 1
                continue
            for bucket in targets:
                bucket["execution_events"] += 1
                _add_measure(bucket,
                             "execution_wall_time_seconds",
                             execution.get("wall_time_seconds"))
                _add_measure(bucket, "execution_result_bytes",
                             execution.get("result_bytes"))
            continue

        if kind == ATTEMPT_RECORD_KIND:
            task_seq = record.get("task_seq")
            totals["model_calls"]["attempts"] += 1
            if task_seq is not None:
                task_bucket(task_seq)["model_calls"]["attempts"] \
                    += 1
            continue

        if kind == RESPONSE_RECORD_KIND:
            task_seq = record.get("task_seq")
            targets = [totals["model_calls"]]
            if task_seq is not None:
                targets.append(
                    task_bucket(task_seq)["model_calls"])
            transport = record.get("transport") or {}
            usage = transport.get("usage")
            for model in targets:
                model["responses"] += 1
                _count(model["responses_by_outcome"],
                       record.get("outcome") or "unknown")
                if isinstance(usage, dict):
                    model["usage_reported_responses"] += 1
                    for key in ("prompt_tokens",
                                "completion_tokens",
                                "total_tokens"):
                        _add_model_measure(model, key,
                                           usage.get(key))
                else:
                    model["usage_absent_responses"] += 1
                if _is_number(transport.get("latency_ms")):
                    model["latency_observations"] += 1
                    _add_model_measure(model, "latency_ms",
                                       transport.get("latency_ms"))
            continue

    not_recorded = [dict(entry) for entry in NOT_RECORDED]
    model_totals = totals["model_calls"]
    if model_totals["responses"] == 0:
        not_recorded.append({
            "quantity": "model_token_usage",
            "label": "NOT RECORDED in this journal — it "
                     "contains no gaia_proposal_response "
                     "records, so no gateway-reported usage "
                     "exists to sum; token totals are absent, "
                     "not zero"})
        not_recorded.append({
            "quantity": "model_call_latency",
            "label": "NOT RECORDED in this journal — no "
                     "gaia_proposal_response recorded a "
                     "client-observed latency_ms"})
    else:
        if model_totals["usage_reported_responses"] == 0:
            not_recorded.append({
                "quantity": "model_token_usage",
                "label": "NOT RECORDED in this journal — "
                         "no gaia_proposal_response reported "
                         "usage (each carries the labelled "
                         "absence instead); token totals are "
                         "absent, not zero"})
        if model_totals["latency_observations"] == 0:
            not_recorded.append({
                "quantity": "model_call_latency",
                "label": "NOT RECORDED in this journal — "
                         "no gaia_proposal_response recorded "
                         "a client-observed latency_ms"})

    verdicts = [
        {"verdict": verdict,
         "intents": totals["intents_by_verdict"][verdict]}
        for verdict in sorted(totals["intents_by_verdict"])]

    # -- SI-146: per-measure pricing, only from an operator
    #    rate table; unrated / unrecorded stays null --
    rate_table_info = None
    if rates is not None:
        for bucket in [totals, *tasks.values(),
                       *tools.values()]:
            bucket["monetary_costs"] = price_bucket(
                bucket, rates)
        not_recorded = [
            e for e in not_recorded
            if e["quantity"] != "monetary_cost"]
        unrated = [m for m in RATEABLE_MEASURES
                   if rates.rate_for(m) is None]
        if unrated:
            not_recorded.append({
                "quantity": "monetary_cost_for_unrated_"
                            "measures",
                "label": "NOT PRICED — the operator's rate "
                         "table carries no rate for: "
                         + ", ".join(unrated)
                         + "; those measures' monetary_cost "
                           "stays null (no default rate is "
                           "invented)"})
        rate_table_info = {
            "source": rates.source,
            "currency": rates.currency,
            "rates": dict(rates.rates),
            "rated_measures": sorted(rates.rates),
            "unrated_measures": unrated,
        }
    else:
        for bucket in [totals, *tasks.values(),
                       *tools.values()]:
            bucket["monetary_costs"] = price_bucket(
                bucket, None)

    return {
        "label": COST_LABEL,
        "tip": {"seq": tip_seq, "hash": tip_hash},
        "chain_verified": bool(journal.verify_chain()),
        "totals": totals,
        "tasks": [
            {"task_seq": task_seq, **tasks[task_seq]}
            for task_seq in sorted(
                tasks, key=lambda s: (s is None, s or 0))],
        "tools": [
            {"tool": tool, **tools[tool]}
            for tool in sorted(tools)],
        "verdicts": verdicts,
        "unattributed_execution_events": unattributed_events,
        "measures": [dict(entry) for entry in MEASURES],
        "not_recorded": not_recorded,
        "rate_table": rate_table_info,
    }


def _open_read(bundle_dir: str):
    """Open a bundle's journal for the rollup: directly (no
    manifest-anchor demand — the SI-58 lesson, as on the
    resume / diff view reads), but the hash chain must
    verify before anything is folded from it."""
    from si.journal import open_journal
    journal = open_journal(bundle_dir)
    if not journal.verify_chain():
        journal.close()
        raise ValueError(
            "journal hash chain does not verify: refusing "
            "to account from an unverified journal (fail "
            "closed)")
    return journal


def cost_bundle(bundle_dir: str, rates=None, rates_file=None,
                env=None) -> dict:
    """Open ``bundle_dir``, verify its chain, and roll up
    what its journal recorded. Writes nothing: no
    journaling, no re-anchor, no manifest touch.

    The operator rate table (SI-146) is resolved BEFORE the
    journal is opened: a malformed table raises
    :class:`RateTableError` and nothing is priced or folded
    (fail closed)."""
    rate_table = resolve_rate_table(
        rates=rates, rates_file=rates_file, env=env)
    journal = _open_read(bundle_dir)
    try:
        report = cost_report(journal, rates=rate_table)
    finally:
        journal.close()
    report["bundle"] = bundle_dir
    return report


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------

def _fmt(value) -> str:
    return "not recorded" if value is None else str(value)


def _bucket_lines(bucket: dict, indent: str = "") -> list:
    model = bucket["model_calls"]
    lines = [
        f"{indent}intents={bucket['intents']} "
        f"outcomes={bucket['outcomes']} "
        f"claims={bucket['claims']} "
        f"recovery_reclaims={bucket['recovery_reclaims']}",
        f"{indent}executions: events="
        f"{bucket['execution_events']} "
        f"wall_time_seconds="
        f"{_fmt(bucket['execution_wall_time_seconds'])} "
        f"result_bytes="
        f"{_fmt(bucket['execution_result_bytes'])} "
        f"(non-execution records="
        f"{bucket['non_execution_records']})",
        f"{indent}model calls: attempts={model['attempts']} "
        f"responses={model['responses']} "
        f"usage_reported={model['usage_reported_responses']} "
        f"usage_absent={model['usage_absent_responses']}",
        f"{indent}tokens (gateway-reported, as recorded): "
        f"prompt={_fmt(model['prompt_tokens'])} "
        f"completion={_fmt(model['completion_tokens'])} "
        f"total={_fmt(model['total_tokens'])}",
        f"{indent}model latency_ms (client-observed): "
        f"{_fmt(model['latency_ms'])} "
        f"over {model['latency_observations']} response(s)",
    ]
    priced = bucket.get("monetary_costs") or {}
    if any(entry.get("rate") is not None
           for entry in priced.values()):
        for measure in RATEABLE_MEASURES:
            entry = priced[measure]
            lines.append(
                f"{indent}monetary_cost[{measure}]: "
                f"{_fmt(entry['monetary_cost'])} "
                f"{entry['currency'] or ''} "
                f"(quantity={_fmt(entry['quantity'])} "
                f"rate={_fmt(entry['rate'])})".rstrip())
    return lines


def render_text(report: dict, bundle_dir: str = "-") -> str:
    tip = report["tip"]
    totals = report["totals"]
    lines = [
        f"bundle: {bundle_dir}",
        f"tip: seq={tip['seq']} hash={tip['hash']}",
        f"chain: {'verified' if report['chain_verified'] else 'FAILED'}",
        "totals:",
    ]
    lines.extend(_bucket_lines(totals, indent="  "))
    lines.append(
        f"  by verdict: {totals['intents_by_verdict']}")
    lines.append(
        f"  by state: {totals['intents_by_state']}")
    lines.append(
        f"  outcomes by status: "
        f"{totals['outcomes_by_status']}")
    if report["unattributed_execution_events"]:
        lines.append(
            f"  execution events not attributable to a "
            f"folded intent's task: "
            f"{report['unattributed_execution_events']} "
            f"(counted in the totals above)")
    for task in report["tasks"]:
        lines.append(f"task {task['task_seq']}:")
        lines.extend(_bucket_lines(task, indent="  "))
    for tool in report["tools"]:
        lines.append(
            f"tool {tool['tool']}: intents={tool['intents']} "
            f"execution_events={tool['execution_events']} "
            f"wall_time_seconds="
            f"{_fmt(tool['execution_wall_time_seconds'])} "
            f"outcomes_by_status={tool['outcomes_by_status']}")
    rate_table = report.get("rate_table")
    if rate_table is not None:
        lines.append(
            f"rate table (operator-supplied, SI-146): "
            f"source={rate_table['source']} "
            f"currency={rate_table['currency']} "
            f"rates={rate_table['rates']}")
    lines.append("not recorded (never estimated):")
    for entry in report["not_recorded"]:
        lines.append(f"  {entry['quantity']}: {entry['label']}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI front-ends (module main + the si.cli wiring share `execute`)
# ---------------------------------------------------------------------------

def execute(args) -> int:
    """Run one parsed ``gaia-cost`` command. Returns 0 on
    success, 1 on a refused rollup (broken chain)."""
    print(f"# {COST_LABEL}")
    try:
        report = cost_bundle(
            args.path,
            rates_file=getattr(args, "rates_file", None))
    except ValueError as e:
        print(f"si: error: {e}", file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(report, indent=2, default=str))
    else:
        print(render_text(report, bundle_dir=args.path))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="si.gaia.cost",
        description="SI-134/COST-1: roll up what a bundle's "
                    "journal recorded — intent/verdict/"
                    "outcome counts, executor wall time, "
                    "gateway-reported tokens — per task, per "
                    "tool, and in total. Read-only. "
                    "Quantities the journal does not record "
                    "(money first among them) are named NOT "
                    "RECORDED, never estimated.")
    parser.add_argument("path", help="bundle directory")
    parser.add_argument("--json", action="store_true",
                        help="print the report as JSON")
    parser.add_argument(
        "--rates-file", default=None, metavar="PATH",
        help="SI-146: operator-supplied rate-table JSON "
             "file (or name it in the "
             "SI_GAIA_COST_RATES_FILE environment variable); "
             "no rates are defaulted — measures without an "
             "operator rate stay null")
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return execute(args)
    except Exception as e:  # bundle open etc: fail closed, loud
        print(f"si: FAILED: {type(e).__name__}: {e}",
              file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
