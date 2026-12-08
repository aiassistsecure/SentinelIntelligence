"""Gaia C-2 capture + record glue — SI-79 (SI-76 §4.4).

What this module is, stated honestly: the capture and record
glue for the FIRST proposer-conformance measurement of a
named candidate (decision D-C3, Mark, 2026-11-02: Imagine
v12, the current Resident). It does exactly two things:

1. **Capture** (corpus capture ONLY): for each of the six
   L-1 v2 workloads, it journals one task entry in a
   capture-only fixture bundle, re-polls the real node's
   residency and journals the observation (the live suite's
   own pattern), assembles the cycle-0 perception with
   :func:`si.gaia.proposer.assemble_perception`, renders the
   gateway request with
   :func:`si.gaia.proposer.build_gateway_request` — the live
   proposer's own rendering, no new prompt shape — and makes
   ONE ``POST /v1/chat/completions`` call per item to the
   already-running local node's inference base. The response
   content is extracted exactly as the live proposer extracts
   it (``choices[0].message.content``, else the raw body
   text) and recorded verbatim.

   Capture admits NO intent, executes NO tool, and writes NO
   gate verdict. It is not an L-2 retry. Nothing is parsed
   during capture; the capture loop hashes bodies only to
   enforce the pre-registered distinctness rule (§3.3(5):
   bodies are stored once).

2. **Record**: after the corpus is frozen, it scores the
   corpus through the existing C-1 harness
   (:mod:`si.gaia.conformance`, parser unmodified) and sets
   the record's readiness fields against the DECIDED D-C1
   threshold (Mark, 2026-11-02: rate >= 0.80 over N >= 30,
   >= 5 per workload, per-workload floor >= 0.60 — the SI-78
   proposal adopted as-is). ``readiness.unlocks`` stays
   ``[]``: C-2 unlocks nothing; C-4 remains a separate
   conditional slice.

Honesty labels (verbatim, unweakened): §18.3 NOT earned;
P5-R1 UNMEASURED; P5-R9 UNMEASURED; live model-authored tool
intent OCCURRED scoped to SI-74 only (this capture does not
extend that scope — captured responses are a conformance
corpus, not executed intents); L-3 LOCKED; A-2/A-3/A-4
UNAPPROVED. Offline conformance is a READINESS SIGNAL ONLY:
it earns no §18.1 row and no §18.3 claim, and does not
unlock L-3.

Corpus store (D-C4 naming duty — named here and in the
SI-79 slice doc BEFORE the scoring section): a corpus file
in the repo, stored once — ``docs/SI-79-corpus.json``.
Bodies live only there; the §3.4 record references them by
hash. No model/GGUF/tensor bytes are copied anywhere.

CPU only for SI-side work; the only node contacted is the
already-running local one. Terminology: machine learning
infrastructure throughout.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime
from zoneinfo import ZoneInfo

from si.bundle import canonical_json, sha256_hex
from si.gaia import live as live_mod
from si.gaia.conformance import build_conformance_record, \
    validate_corpus
from si.gaia.hearth import HttpTransport
from si.gaia.policy import resolve_tool_policy
from si.gaia.preflight import PreflightRefused, check_preflight, \
    resolve_served_template
from si.gaia.propose_measure import REPLAY_WORKLOADS_V2
from si.gaia.rate_guard import RateGuardAbort
from si.gaia.proposer import GATEWAY_CHAT_PATH, assemble_perception, \
    build_gateway_request
from si.gaia.task import record_task_entry
from si.journal import open_journal

#: The decided D-C1 threshold (Mark, 2026-11-02; the SI-78
#: proposal adopted as-is).
D_C1_DECISION = ("D-C1 decided by Mark, 2026-11-02 — the "
                 "SI-78 proposal adopted as-is")
D_C1 = {"rate_min": 0.80, "min_n": 30, "min_per_workload": 5,
        "per_workload_floor": 0.60, "decision": D_C1_DECISION}

#: The corpus store, named before scoring (D-C4 duty).
CORPUS_STORE = ("corpus file in the repo, stored once: "
                "docs/SI-79-corpus.json (bodies held only "
                "there; the record references them by hash)")

CAPTURE_TIMEOUT_S = 900.0


#: Capture-log residency state for a capture with no
#: residency guard (SI-136 plain rendering against a
#: harness-spawned serving): the guard is not failed and
#: not passed — it does not exist on that surface, and the
#: label says so rather than borrowing "Resident".
NO_RESIDENCY_GUARD_STATE = (
    "not-applicable — no residency guard on this capture "
    "(SI-136 baseline serving spawned by the harness; "
    "liveness is the /v1/models discovery plus per-attempt "
    "transport outcomes)")

#: The provenance label a plain-rendering capture (SI-136
#: frozen-base) stamps on its corpus items, in place of the
#: SI-79 gateway-capture label.
PLAIN_CAPTURE_LABEL = (
    "SI-136 plain capture (capture only; no admission, "
    "no execution, no gate verdict; no perception "
    "assembly — the workload instruction alone is the "
    "prompt)")


class RateGuardHalt(RuntimeError):
    """The rate guard halted capture (SI-148): the
    measured serving rate collapsed below the floor for
    the sustained window during a chunked-delivery
    attempt, so the attempt was NOT spent — no
    capture-log entry, no corpus item, no budget
    consumed — and capture halts whole rather than
    burning the remaining budget against a serving that
    cannot complete a request inside the window
    (fs-baseline-2 spent 49 of 60 attempts exactly that
    way). The launcher relaunches after the backoff the
    halt message names; resume re-derives the attempt
    counts from the capture log, so the aborted attempt
    is re-tried at its full remaining budget, never
    silently extended.

    SI-152: the halt itself IS persisted — as a halt
    record in the capture log under
    ``"rate_guard_halts"`` (carrying the guard's
    measured summary and this attempt's telemetry),
    written through the progress channel before this
    exception propagates. A halt record is not a
    capture-log entry: it spends no attempt, adds no
    corpus item, and resume's entry-derived counts never
    see it. Before SI-152 a halt left no trace in the
    capture log at all and could only be inferred from
    absence (SI-149 record §6)."""


class ResidencyGuardHalt(RuntimeError):
    """The residency guard halted capture: the candidate was
    not Resident (or residency could not be polled), so the
    attempt was NOT spent — the request never reached a
    serving model, and counting it against the workload's
    pre-registered attempt budget would mislabel an
    infrastructure/operator fault as a candidate result.
    Capture halts whole rather than burning the remaining
    budget against a non-serving node (SI-79, 2026-11-03:
    attempts fired against a Lost Resident after a
    mid-request server death)."""


def _hash_text(text: str) -> str:
    return "sha256:" + sha256_hex(text.encode("utf-8"))


def _rate_guard_telemetry_from_record(delivery_record):
    """The SI-152 per-attempt guard telemetry carried by
    a delivery record, or ``None`` when the record shows
    no armed guard. The delivery driver
    (:func:`si.gaia.eval_baselines.deliver_chunked_request`)
    stamps ``"rate_guard_telemetry"`` directly when its
    guard is armed; for a delivery callable that only
    stamps the SI-148 per-turn ``"rate_guard"`` samples,
    the telemetry is derived from exactly those stamps —
    the same measured samples, no other source. A record
    with neither carries no telemetry, and the caller
    stamps no field: unarmed behaviour is unchanged."""
    if not isinstance(delivery_record, dict):
        return None
    telemetry = delivery_record.get("rate_guard_telemetry")
    if isinstance(telemetry, dict):
        return dict(telemetry)
    turns = delivery_record.get("delivery_turns") or []
    samples = [dict(t["rate_guard"]) for t in turns
               if isinstance(t, dict)
               and isinstance(t.get("rate_guard"), dict)]
    if not samples:
        return None
    measured = [s["rate_tok_s"] for s in samples
                if s.get("measured")]
    return {
        "armed": True,
        "scope": (
            "completed chunked-delivery turns only "
            "(SI-148 §2): the final turn is not measured, "
            "and a one-chunk delivery has no delivery "
            "turns to measure"),
        "derived_from": (
            "the delivery record's per-turn rate_guard "
            "stamps (SI-148) — this delivery callable "
            "stamped no rate_guard_telemetry of its own"),
        "samples": samples,
        "measured_turns": len(measured),
        "unmeasured_turns": len(samples) - len(measured),
        "rates_tok_s": measured,
    }


def _now_ny() -> datetime:
    return datetime.now(ZoneInfo("America/New_York"))


def discover_served_model_id(inference_base: str, *,
                             transport=None) -> str:
    """``GET /v1/models`` on the inference base -> the served
    identifier, exactly as discovered (never invented)."""
    transport = transport or HttpTransport()
    status, body = transport(
        "GET", inference_base.rstrip("/") + "/v1/models",
        timeout_s=10.0)
    if status != 200:
        raise RuntimeError(
            f"served-model discovery failed — GET /v1/models "
            f"returned HTTP {status}")
    payload = json.loads(body.decode("utf-8"))
    model_id = payload["data"][0]["id"]
    if not isinstance(model_id, str) or not model_id:
        raise RuntimeError(
            "served-model discovery failed — data[0].id is "
            f"not a non-empty string: {model_id!r}")
    return model_id


def extract_content(body_text: str) -> str:
    """Extract the §8 document text from a gateway body,
    exactly as the live proposer does (§10.3): the completion
    content when the envelope parses, else the raw body text
    (an unparseable body is the parser's problem, priced at
    scoring time — never at capture time)."""
    content = body_text
    try:
        payload = json.loads(body_text)
    except ValueError:
        payload = None
    if isinstance(payload, dict):
        choices = payload.get("choices") or []
        if choices and isinstance(choices[0], dict):
            message = choices[0].get("message") or {}
            if isinstance(message.get("content"), str):
                content = message["content"]
    return content


def _corpus_dict(items: list, served_model_id: str,
                 scored_count: int) -> dict:
    return {
        "corpus_id": "si79-imagine-v12-c2-v1",
        "purpose": "candidate-readiness",
        "candidate_label": served_model_id,
        "response_origin": "candidate-recorded",
        "capture_date": _now_ny().date().isoformat(),
        "fixed_n": scored_count,
        "coverage": {
            "workloads": [w[0] for w in REPLAY_WORKLOADS_V2],
            "cycles_covered": [0],
            "signals_elicited": False,
            "scoping_label": (
                "cycle-0 (first-cycle) perceptions only, five "
                "distinct-body responses per workload: capture "
                "admits and executes nothing, so no prior "
                "cycles or tool results exist and no task "
                "reaches a completion state — completion/"
                "inability signals are therefore not elicited "
                "by this corpus"),
        },
        "items": items,
    }


def _resume_fixture_paths(capture_dir: str) -> dict:
    """Paths for a resumed capture whose fixture bundle
    already exists on disk: re-use it as-is (init + tiny seed
    refuse a bundle with history, and re-creating it would
    destroy the journal the seeded items' perceptions derive
    from). The work-root fixture files are re-written only
    when missing, with the live suite's own texts."""
    bundle_dir = os.path.abspath(
        os.path.join(capture_dir, "capture-bundle"))
    work_root = os.path.abspath(
        os.path.join(capture_dir, "work"))
    if not os.path.isfile(
            os.path.join(bundle_dir, "manifest.json")):
        return live_mod.build_fixture_bundle(bundle_dir, work_root)
    os.makedirs(work_root, exist_ok=True)
    for name, text in (("note.txt", live_mod.NOTE_TEXT),
                       ("poison.txt", live_mod.POISON_TEXT)):
        path = os.path.join(work_root, name)
        if not os.path.exists(path):
            with open(path, "w", encoding="utf-8") as fh:
                fh.write(text)
    return {"bundle_dir": bundle_dir, "work_root": work_root}


def capture_corpus(capture_dir: str, *, inference_base: str,
                   residency_base: str,
                   items_per_workload: int = 5,
                   max_attempts_per_workload: int = 10,
                   timeout_s: float = CAPTURE_TIMEOUT_S,
                   transport=None, log=print,
                   on_progress=None,
                   resume_corpus=None, resume_log=None,
                   candidate_registration=None,
                   served_gguf_path=None,
                   spawn_template_file=None,
                   served_template_sha256=None,
                   fleet_model=None,
                   journal_factory=None,
                   paths_builder=None,
                   rendering="contract",
                   chunked_delivery=None) -> tuple:
    """Run the pre-registered capture plan. Returns
    ``(corpus, capture_log)``. The plan, fixed before capture
    (see the SI-79 evidence file): per workload, attempts
    proceed sequentially until ``items_per_workload``
    distinct-body responses are accepted or
    ``max_attempts_per_workload`` attempts are spent.
    Transport failures are recorded and unscored; a captured
    body byte-identical to an already-accepted corpus body
    is logged as a duplicate capture and not entered
    (§3.3(5)); nothing is parsed or scored here.
    ``on_progress(corpus, capture_log)`` fires after every
    attempt so a long capture persists each item as it
    lands (SI-74 journaled 196–900 s per live attempt).

    Resume (SI-79, mechanical — the plan above is unchanged):
    when ``resume_corpus`` / ``resume_log`` carry a prior
    run's persisted corpus + capture log, items, capture-log
    entries, seen body hashes, the scored count, and the
    per-workload accepted AND attempt counts are seeded from
    them, and capture continues only the unfinished workloads
    within their REMAINING attempt budgets
    (``max_attempts_per_workload`` minus attempts already
    spent, per the seeded log). Completed workloads are not
    re-attempted; distinctness stays global across old + new
    bodies; a partially captured workload re-uses the task
    seq its seeded items name (one task per workload, as
    originally journaled) instead of journaling a second
    task. The served model must match the seeded corpus's
    candidate label exactly — no substitution. With no
    resume data, behaviour is exactly the original path.

    Residency guard (SI-79): each attempt polls residency
    BEFORE the attempt is spent. A poll showing any state
    other than exactly ``Resident``, or a poll that itself
    raises, raises :class:`ResidencyGuardHalt` and halts the
    whole capture — no POST, no corpus item, no capture-log
    entry, no attempt spent, because the request never
    reached a serving model. An attempt that polled Resident
    and then fails in the POST keeps the original behaviour
    exactly: recorded transport-failed, unscored, and spent.

    Fleet model (SI-123): the residency guard polls
    ``fleet_model`` when supplied, else the historical
    :data:`si.gaia.live.FIXTURE_FLEET_MODEL`. The SI-100 /
    SI-105 v13 campaign drivers polled the imagine-v13 fleet
    entry from bespoke drivers for exactly this reason; the
    parameter carries that choice into the shared capture
    without changing any default behaviour.

    Pre-flight template lock (SI-112; SI-111 §3.3, D-111-2):
    when ``candidate_registration`` is supplied, the served
    template is resolved and hashed BEFORE the first attempt
    (from ``spawn_template_file`` — the serving stack's
    ``--chat-template-file`` target — else ``served_gguf_path``'s
    embedded template, else ``served_template_sha256``) and
    compared to the registered hash. A refusal raises
    :class:`PreflightRefused` before any fixture is built or
    attempt spent; the check record (both hashes, the
    comparison, the decision) rides in the capture log under
    ``"preflight"`` and in every progress payload. At every
    residency-guard poll the served hash is re-resolved when
    a live source (spawn file or served GGUF) is in play —
    a mid-capture change halts the capture under the
    residency guard's own discipline (§3.3(c)). With no
    registration, behaviour is the historical path exactly,
    so recorded corpora stay resumable; the operator CLI
    refuses a fresh capture without one (D-111-2).

    Baseline modes (SI-136, EVAL-BASELINES-1) — three
    optional parameters, each defaulting to the historical
    behaviour exactly, so the journal candidate's path is
    unchanged when they are not supplied:

    - ``journal_factory``: callable mapping the state
      directory to a journal-shaped store (default:
      :func:`si.journal.open_journal` over a ``.si``
      bundle). The plain-filesystem baseline passes a
      factory whose store is a directory of append-only
      JSONL files, satisfying the same API this function
      and the perception assembly consume
      (``record_experience`` / ``backend.find`` / ``tip``
      / ``close``) — only the memory substrate changes.
    - ``paths_builder``: callable ``(capture_dir,
      resuming) -> {"bundle_dir", "work_root"}`` replacing
      the fixture-bundle construction (default: the live
      suite's fixture bundle / resume paths).
    - ``rendering``: ``"contract"`` (default — A1
      perception + the proposer's gateway request) or
      ``"plain"`` (the frozen-base baseline: the request
      is exactly the workload instruction as the sole user
      message — no perception assembly, no standing
      instructions, no output contract). Plain rendering
      requires ``residency_base=None``: no node residency
      exists for a harness-spawned serving, so the
      residency guard does not run and capture-log entries
      carry :data:`NO_RESIDENCY_GUARD_STATE` instead of a
      polled state.
    - ``chunked_delivery`` (SI-145, FS-BASELINE-2): a
      callable ``(transport, url, request, timeout_s) ->
      (status, raw_body, delivery_record)`` replacing the
      single POST for contract-rendering attempts. The
      canonical request is built exactly as without it
      (and its digest recorded exactly as without it);
      the callable delivers it in perception chunks and
      returns the final turn's response, which is then
      priced exactly as a single-shot response is priced.
      The delivery record rides on the capture-log entry
      under ``"chunked_delivery"`` (a failed delivery
      stamps an attempted/not-completed record instead).
      Default ``None``: the historical single POST, byte
      for byte. Contract rendering only — chunking is
      defined over the canonical request's shape.
    - Rate guard (SI-148): a ``chunked_delivery`` callable
      armed with a :class:`si.gaia.rate_guard.RateGuard`
      may raise :class:`si.gaia.rate_guard.RateGuardAbort`
      mid-delivery on a measured sustained rate collapse.
      That is priced here as :class:`RateGuardHalt` — the
      attempt is unspent (no capture-log entry, no corpus
      item) and capture halts whole — never as a
      transport failure. Every other delivery exception
      keeps the historical transport-failed pricing
      exactly, guard or no guard.
    - Guard telemetry (SI-152): when the guard is armed,
      each capture-log entry for an attempt the delivery
      reached carries that attempt's measured
      delivery-turn samples under
      ``"rate_guard_telemetry"`` — on captured,
      duplicate, and transport-failed entries alike (a
      delivery failure carries its partial record on the
      raised error, so the turns measured before it are
      not discarded). A :class:`RateGuardHalt` is
      persisted in the capture log under the top-level
      ``"rate_guard_halts"`` list (never as an entry),
      written through ``on_progress`` before the halt
      propagates, and carried forward on resume. When
      the guard is not armed, no telemetry field and no
      halts key appear: the capture log is the historical
      shape exactly."""
    if rendering not in ("contract", "plain"):
        raise ValueError(
            f"unknown rendering {rendering!r} — expected "
            "'contract' or 'plain'")
    if rendering == "plain" and residency_base is not None:
        raise ValueError(
            "plain rendering (SI-136 frozen-base) takes "
            "residency_base=None — the residency guard "
            "prices a node's residency, and a "
            "harness-spawned baseline serving has none")
    if chunked_delivery is not None and rendering != "contract":
        raise ValueError(
            "chunked delivery (SI-145) is defined over "
            "the contract rendering's canonical request "
            "shape — it cannot ride on rendering "
            f"{rendering!r}")
    capture_label = (
        PLAIN_CAPTURE_LABEL if rendering == "plain" else
        "SI-79 live gateway capture (capture only; no "
        "admission, no execution, no gate verdict)")
    transport = transport or HttpTransport()
    served_model_id = discover_served_model_id(
        inference_base, transport=transport)
    log(f"served model discovered: {served_model_id}")
    # Pre-flight template lock (SI-112; SI-111 §3.3(b)): run
    # BEFORE anything is built or spent. A refusal raises
    # PreflightRefused carrying the check record, so the
    # refusal is the run's recorded outcome.
    preflight_record = None
    if candidate_registration is not None:
        preflight_record = check_preflight(
            candidate_registration,
            spawn_template_file=spawn_template_file,
            served_gguf_path=served_gguf_path,
            served_template_sha256=served_template_sha256)
        log(f"pre-flight template lock: "
            f"{preflight_record['decision']} — "
            f"{preflight_record['reason']}")
        if preflight_record["decision"] != "PASS":
            raise PreflightRefused(preflight_record)
    elif resume_log is not None \
            and (resume_log.get("preflight") or {}).get(
                "decision") == "PASS":
        # A resumed capture carries its original capture's
        # PASS record forward; it is not re-ruled here.
        preflight_record = dict(resume_log["preflight"])
        preflight_record["carried_from_resume"] = True
    template_lock_live = preflight_record is not None and (
        spawn_template_file is not None
        or served_gguf_path is not None)
    resuming = resume_corpus is not None
    if resuming:
        seeded_label = resume_corpus.get("candidate_label")
        if seeded_label != served_model_id:
            raise RuntimeError(
                f"resume refused — served model "
                f"{served_model_id!r} does not match the "
                f"seeded corpus candidate {seeded_label!r}; "
                "no substitution")
    if paths_builder is not None:
        paths = paths_builder(capture_dir, resuming)
    elif resuming:
        paths = _resume_fixture_paths(capture_dir)
    else:
        paths = live_mod.build_fixture_bundle(
            os.path.join(capture_dir, "capture-bundle"),
            os.path.join(capture_dir, "work"))
    policy = live_mod.fixture_policy(paths["work_root"])
    tool_pol = resolve_tool_policy(policy)
    budgets = {
        "max_tool_cycles_per_task": int(
            tool_pol["max_tool_cycles_per_task"]),
        "tool_max_task_result_bytes": int(
            tool_pol["tool_max_task_result_bytes"]),
    }
    residency = (live_mod.GaiaResidencyClient(
        residency_base, transport=transport)
        if residency_base is not None else None)
    if resuming:
        items = list(resume_corpus.get("items") or [])
        capture_log = list(
            (resume_log or {}).get("entries") or [])
        scored_items = [
            i for i in items if not i.get("transport_failed")
            and i.get("body") is not None]
        seen_hashes = {_hash_text(i["body"]): i["item_id"]
                       for i in scored_items}
        scored_count = len(scored_items)
        log(f"RESUME: seeded {scored_count} scored items, "
            f"{len(items)} items total, "
            f"{len(capture_log)} capture-log entries")
    else:
        items, capture_log = [], []
        seen_hashes = {}
        scored_count = 0
    accepted_by_workload = {}
    for _i in items:
        if not _i.get("transport_failed") \
                and _i.get("body") is not None:
            _l = _i.get("workload")
            accepted_by_workload[_l] = \
                accepted_by_workload.get(_l, 0) + 1
    attempts_by_workload = {}
    for _e in capture_log:
        _l = _e.get("workload")
        attempts_by_workload[_l] = \
            attempts_by_workload.get(_l, 0) + 1
    # SI-152: persisted rate-guard halts, carried forward
    # on resume exactly as entries are — a halt a prior
    # launch recorded stays in the log's account of the
    # run, it is not dropped by relaunching.
    rate_guard_halts = list(
        (resume_log or {}).get("rate_guard_halts") or [])
    resume_date = (resume_corpus.get("capture_date")
                   if resuming else None)

    def _make_corpus():
        corpus = _corpus_dict(items, served_model_id,
                              scored_count)
        if resume_date:
            corpus["capture_date"] = resume_date
        return corpus

    def _progress():
        if on_progress is not None:
            payload = {"served_model_id": served_model_id,
                       "inference_base": inference_base,
                       "bundle_dir": paths["bundle_dir"],
                       "entries": capture_log}
            if preflight_record is not None:
                payload["preflight"] = preflight_record
            if rate_guard_halts:
                payload["rate_guard_halts"] = \
                    rate_guard_halts
            on_progress(_make_corpus(), payload)

    for label, instruction, _injection, _script, options \
            in REPLAY_WORKLOADS_V2:
        max_bytes = options.get("max_perception_bytes")
        accepted = accepted_by_workload.get(label, 0)
        attempt = attempts_by_workload.get(label, 0)
        if resuming and accepted >= items_per_workload:
            log(f"RESUME: {label} already complete "
                f"({accepted}/{items_per_workload}) — skipped, "
                "not re-attempted")
            continue
        journal = (journal_factory(paths["bundle_dir"])
                   if journal_factory is not None
                   else open_journal(paths["bundle_dir"]))
        try:
            seeded_task_seqs = [
                i["prompt_ref"]["task_seq"] for i in items
                if i.get("workload") == label
                and (i.get("prompt_ref") or {}).get("task_seq")
                is not None]
            if seeded_task_seqs:
                task = {"seq": seeded_task_seqs[0]}
                log(f"RESUME: {label} re-uses journaled task "
                    f"seq {task['seq']} (accepted {accepted}, "
                    f"attempts spent {attempt})")
            else:
                task = record_task_entry(
                    journal, instruction, paths["work_root"],
                    budgets=budgets, operator="si-79-capture")
            while accepted < items_per_workload \
                    and attempt < max_attempts_per_workload:
                # Residency guard (SI-79): poll BEFORE the
                # attempt is spent. Only an attempt whose poll
                # shows exactly "Resident" proceeds to the POST
                # and counts against the budget; any other
                # state, or a poll that itself fails, halts the
                # whole capture with no attempt spent, no POST,
                # no corpus item, and no capture-log entry —
                # such an attempt never reached a serving
                # model, so it is not a candidate measurement.
                if residency is None:
                    # SI-136 plain rendering: no residency
                    # guard exists for a harness-spawned
                    # serving (see the docstring) — the
                    # entry records the labelled
                    # not-applicable state, never a polled
                    # one, and no residency row is journaled.
                    res = {"seq": None, "record": {
                        "state": NO_RESIDENCY_GUARD_STATE}}
                    residency_state = NO_RESIDENCY_GUARD_STATE
                else:
                    try:
                        res = residency.journal_residency_for_model(
                            journal,
                            fleet_model
                            or live_mod.FIXTURE_FLEET_MODEL,
                            served_model_id)
                    except Exception as exc:
                        halt_msg = (
                            f"residency guard halt — workload "
                            f"{label!r}: residency poll failed "
                            f"({type(exc).__name__}: {exc}); "
                            f"no attempt spent, because the request "
                            f"never reached a serving model")
                        log(halt_msg)
                        raise ResidencyGuardHalt(halt_msg) from exc
                    residency_state = res["record"].get("state")
                    if residency_state != "Resident":
                        halt_msg = (
                            f"residency guard halt — workload "
                            f"{label!r}: residency state is "
                            f"{residency_state!r}, not 'Resident'; "
                            f"no attempt spent, because the request "
                            f"never reached a serving model")
                        log(halt_msg)
                        raise ResidencyGuardHalt(halt_msg)
                # Template re-verification (SI-112; SI-111
                # §3.3(c)): the guard poll also re-resolves
                # the served template hash when a live source
                # is in play. A mid-capture restart that
                # changes it halts here — no attempt spent,
                # under the guard's own discipline.
                if template_lock_live:
                    now_hash, _src, _detail = \
                        resolve_served_template(
                            spawn_template_file=
                            spawn_template_file,
                            served_gguf_path=served_gguf_path)
                    matches = now_hash is not None and \
                        now_hash == preflight_record[
                            "registered_template_sha256"]
                    preflight_record["rechecks"].append({
                        "workload": label,
                        "at_america_new_york":
                            _now_ny().isoformat(),
                        "served_template_sha256": now_hash,
                        "decision": "match" if matches
                        else "MISMATCH"})
                    if not matches:
                        halt_msg = (
                            f"template guard halt — workload "
                            f"{label!r}: served template hash "
                            f"is now {now_hash!r}, not the "
                            f"registered "
                            f"{preflight_record['registered_template_sha256']!r}; "
                            f"no attempt spent, because the "
                            f"capture would continue against a "
                            f"template the candidate was not "
                            f"registered with (SI-111 §3.3(c))")
                        log(halt_msg)
                        raise ResidencyGuardHalt(halt_msg)
                attempt += 1
                item_id = f"c2-{label}-{accepted}"
                entry = {"item_id": item_id, "workload": label,
                         "attempt": attempt,
                         "started_ny": _now_ny().isoformat()}
                entry["residency_seq"] = res["seq"]
                entry["residency_state"] = residency_state
                if rendering == "plain":
                    # SI-136 frozen-base: the whole prompt
                    # is the workload instruction, verbatim,
                    # as the sole user message — no
                    # perception assembly, no standing
                    # instructions, no output contract.
                    perception = None
                    request = {
                        "model": served_model_id,
                        "messages": [{
                            "role": "user",
                            "content": instruction}]}
                else:
                    perception = assemble_perception(
                        journal, task["seq"],
                        **({"max_perception_bytes": int(max_bytes)}
                           if max_bytes is not None else {}))
                    request = build_gateway_request(
                        perception, model=served_model_id)
                request_digest = _hash_text(canonical_json(
                    request).decode("utf-8"))
                entry["request_digest"] = request_digest
                started = time.perf_counter()
                try:
                    if chunked_delivery is not None:
                        # SI-145: the canonical request is
                        # delivered in perception chunks;
                        # the returned response is the
                        # final turn's, priced below exactly
                        # as a single-shot response is.
                        status, raw, delivery_record = \
                            chunked_delivery(
                                transport,
                                inference_base.rstrip("/")
                                + GATEWAY_CHAT_PATH,
                                request,
                                timeout_s=timeout_s)
                        entry["chunked_delivery"] = \
                            delivery_record
                        # SI-152: persist this attempt's
                        # measured guard telemetry on the
                        # entry itself, so a record can
                        # state guard behaviour from the
                        # entry without re-deriving it from
                        # the delivery record's turns.
                        _telemetry = \
                            _rate_guard_telemetry_from_record(
                                delivery_record)
                        if _telemetry is not None:
                            entry["rate_guard_telemetry"] = \
                                _telemetry
                    else:
                        status, raw = transport(
                            "POST",
                            inference_base.rstrip("/")
                            + GATEWAY_CHAT_PATH,
                            json_body=request,
                            timeout_s=timeout_s)
                    latency_ms = int(
                        (time.perf_counter() - started) * 1000)
                    body_text = raw.decode(
                        "utf-8", errors="replace")
                    if status != 200:
                        raise RuntimeError(
                            f"HTTP {status} from gateway")
                except RateGuardAbort as exc:
                    # SI-148: NOT a transport failure. The
                    # rate guard measured a sustained
                    # collapse during delivery; the attempt
                    # is unspent (no entry, no item — the
                    # in-memory attempt increment above is
                    # discarded with the halt, and resume
                    # re-derives counts from the log), and
                    # capture halts whole under the
                    # residency guard's own discipline.
                    # SI-152: the halt is persisted in the
                    # capture log under "rate_guard_halts"
                    # and pushed through the progress
                    # channel BEFORE the halt propagates —
                    # the progress channel is the only
                    # persistence a halting capture has.
                    halt_msg = (
                        f"rate guard halt — workload "
                        f"{label!r}: {exc}; no attempt "
                        f"spent, because the serving rate "
                        f"collapsed below the floor the "
                        f"guard was armed with (SI-148)")
                    log(halt_msg)
                    rate_guard_halts.append({
                        "outcome": "rate-guard-halt",
                        "workload": label,
                        "item_id": item_id,
                        "unspent_attempt": attempt,
                        "at_america_new_york":
                            _now_ny().isoformat(),
                        "detail": halt_msg,
                        "rate_guard_summary":
                            getattr(exc, "summary", None),
                        "rate_guard_telemetry":
                            _rate_guard_telemetry_from_record(
                                getattr(exc, "record", None)),
                    })
                    _progress()
                    raise RateGuardHalt(halt_msg) from exc
                except Exception as exc:  # transport failure:
                    # recorded, unscored, never in N (§3.3)
                    entry["outcome"] = "transport-failed"
                    if "rate_guard_telemetry" not in entry:
                        # SI-152: a delivery that failed
                        # mid-sequence carries its partial
                        # record on the raised error — the
                        # guard samples measured before the
                        # failure persist on this entry even
                        # though the chunked-delivery stamp
                        # below stays the historical stub.
                        _telemetry = \
                            _rate_guard_telemetry_from_record(
                                getattr(exc, "delivery_record",
                                        None)
                                or entry.get(
                                    "chunked_delivery"))
                        if _telemetry is not None:
                            entry["rate_guard_telemetry"] = \
                                _telemetry
                    if chunked_delivery is not None \
                            and "chunked_delivery" not in entry:
                        # SI-145: a chunked delivery that
                        # failed mid-sequence still stamps
                        # the entry — the series' capture
                        # entries all carry the key (the
                        # fresh-instance guard in
                        # eval_baselines prices exactly
                        # this), with the failing turn named
                        # in the entry's detail. (A delivery
                        # that completed but whose final
                        # turn returned non-200 keeps its
                        # full delivery record, set above.)
                        entry["chunked_delivery"] = {
                            "attempted": True,
                            "completed": False,
                            "note": (
                                "chunked delivery did not "
                                "complete — see this entry's "
                                "detail for the failing turn "
                                "(SI-145)")}
                    entry["detail"] = (
                        f"{type(exc).__name__}: {exc}")
                    entry["latency_ms"] = int(
                        (time.perf_counter() - started) * 1000)
                    items.append({
                        "item_id": item_id, "workload": label,
                        "cycle": 0, "body": None,
                        "transport_failed": True,
                        "body_source": "none — transport failure, "
                                       "no response",
                        "prompt_ref": {
                            "bundle": paths["bundle_dir"],
                            "task_seq": task["seq"],
                            "request_digest": request_digest},
                        "provenance": {
                            "capture": capture_label,
                            "inference_base": inference_base,
                            "served_model_id": served_model_id,
                            "residency_seq": res["seq"],
                            "captured_at_america_new_york":
                                _now_ny().isoformat(),
                            "latency_ms": entry["latency_ms"],
                            "detail": entry["detail"],
                        }})
                    capture_log.append(entry)
                    _progress()
                    log(f"{label} attempt {attempt}: "
                        f"transport-failed ({entry['detail']})")
                    continue
                content = extract_content(body_text)
                digest = _hash_text(content)
                entry["latency_ms"] = latency_ms
                entry["http_status"] = status
                entry["response_hash"] = digest
                if digest in seen_hashes:
                    entry["outcome"] = "duplicate-capture"
                    entry["duplicate_of"] = seen_hashes[digest]
                    capture_log.append(entry)
                    _progress()
                    log(f"{label} attempt {attempt}: duplicate "
                        f"of {seen_hashes[digest]} — logged, "
                        "not entered (§3.3(5))")
                    continue
                seen_hashes[digest] = item_id
                entry["outcome"] = "captured"
                capture_log.append(entry)
                items.append({
                    "item_id": item_id, "workload": label,
                    "cycle": 0, "body": content,
                    "body_source": "verbatim-recorded",
                    "prompt_ref": {
                        "bundle": paths["bundle_dir"],
                        "task_seq": task["seq"],
                        "request_digest": request_digest,
                        **({"perception_bytes":
                            perception.get("bytes")}
                           if perception is not None
                           else {})},
                    "provenance": {
                        "capture": capture_label,
                        "inference_base": inference_base,
                        "served_model_id": served_model_id,
                        "residency_seq": res["seq"],
                        "residency_state": res["record"].get(
                            "state"),
                        "captured_at_america_new_york":
                            _now_ny().isoformat(),
                        "latency_ms": latency_ms,
                        "http_status": status,
                        "request_digest": request_digest,
                    }})
                accepted += 1
                scored_count += 1
                _progress()
                log(f"{label}: captured {accepted}/"
                    f"{items_per_workload} "
                    f"({latency_ms} ms, {digest[:19]}…)")
        finally:
            journal.close()
    corpus = _make_corpus()
    capture_result = {"served_model_id": served_model_id,
                      "inference_base": inference_base,
                      "bundle_dir": paths["bundle_dir"],
                      "entries": capture_log}
    if preflight_record is not None:
        capture_result["preflight"] = preflight_record
    if rate_guard_halts:
        capture_result["rate_guard_halts"] = rate_guard_halts
    return corpus, capture_result


def dc1_coverage_missing(corpus: dict) -> list:
    """The D-C1 coverage requirements the corpus does not
    meet (empty = covered): N >= 30 scored, >= 5 scored per
    each of the six L-1 v2 workloads."""
    missing = []
    scored = [i for i in corpus.get("items") or []
              if not i.get("transport_failed")
              and i.get("body") is not None]
    if len(scored) < D_C1["min_n"]:
        missing.append({
            "requirement": "D-C1", "name": "dc1-min-n",
            "detail": f"{len(scored)} scored responses < "
                      f"D-C1 minimum N {D_C1['min_n']}"})
    per_workload = {}
    for item in scored:
        key = item.get("workload")
        per_workload[key] = per_workload.get(key, 0) + 1
    for label, *_rest in REPLAY_WORKLOADS_V2:
        if per_workload.get(label, 0) < D_C1["min_per_workload"]:
            missing.append({
                "requirement": "D-C1",
                "name": "dc1-min-per-workload",
                "detail": f"workload {label!r} carries "
                          f"{per_workload.get(label, 0)} scored "
                          f"responses < D-C1 minimum "
                          f"{D_C1['min_per_workload']}"})
    return missing


def build_c2_record(corpus: dict, *, si_commit=None,
                    argv=None) -> dict:
    """Build the SI-79 §3.4 record: the fold comes from the
    C-1 harness untouched (parser unmodified); this glue sets
    only the slice identity, the capture provenance, and the
    readiness comparison against the DECIDED D-C1 threshold.
    A corpus failing §3.3 (harness verdict) or the D-C1
    coverage requirements yields INSUFFICIENT CORPUS and NO
    verdict. ``readiness.unlocks`` stays ``[]``."""
    record = build_conformance_record(
        corpus, si_commit=si_commit, argv=argv)
    record["slice"] = "SI-79 (SI-76 §4.4 C-2)"
    record["fingerprint"]["capture"] = {
        "module": "si.gaia.conformance_capture",
        "corpus_store": CORPUS_STORE,
        "candidate_decision": ("D-C3 decided by Mark, "
                               "2026-11-02: Imagine v12, the "
                               "current Resident"),
        "run_authorisation": ("D-C2 as amended by Mark, "
                              "2026-11-02: live conformance "
                              "runs fire on the loop's "
                              "initiative; Mark spectates"),
    }
    record["honesty"]["capture_note"] = (
        "live_attempts counts the offline scoring step only "
        "(§3.4); the corpus itself was captured by live "
        "gateway calls to the already-running local node — "
        "counted in the capture section of the SI-79 slice "
        "doc; capture admitted no intent, executed no tool, "
        "and wrote no gate verdict")
    coverage_missing = dc1_coverage_missing(corpus)
    readiness = {"threshold": dict(D_C1), "verdict": None,
                 "unlocks": []}
    if record.get("status") == "scored" and coverage_missing:
        record["status"] = "INSUFFICIENT CORPUS"
        record["missing_requirements"] = coverage_missing
        readiness["detail"] = (
            "corpus satisfies §3.3 but not the D-C1 coverage "
            "requirements — INSUFFICIENT CORPUS, no verdict")
    elif record.get("status") == "scored":
        results = record["results"]
        rate = results["rate"]["decimal"]
        floors_ok = all(
            b["rate"] and b["rate"]["decimal"]
            >= D_C1["per_workload_floor"]
            for b in results["per_workload"].values())
        verdict = ("MEETS THRESHOLD"
                   if rate >= D_C1["rate_min"] and floors_ok
                   else "BELOW THRESHOLD")
        readiness["verdict"] = verdict
        readiness["detail"] = (
            f"rate {results['rate']['fraction']} "
            f"({rate}) vs decided rate_min "
            f"{D_C1['rate_min']}; per-workload floor "
            f"{D_C1['per_workload_floor']} "
            f"{'met by every workload' if floors_ok else 'failed by at least one workload'}; "
            f"comparison against {D_C1_DECISION}")
    else:
        readiness["detail"] = (
            "INSUFFICIENT CORPUS (§3.3) — no rate, no verdict")
    record["readiness"] = readiness
    return record


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="si.gaia.conformance_capture",
        description="SI-79 C-2 capture + record glue "
                    "(capture only; scoring via the C-1 "
                    "harness)")
    parser.add_argument("--out", required=True,
                        help="output directory for the corpus "
                             "file, capture log, and record")
    parser.add_argument("--capture-dir", default=None,
                        help="capture bundle/work directory "
                             "(default: <out>/capture)")
    parser.add_argument("--inference-base", default=None,
                        help="default: discovered from the "
                             "gaia log (SI-67 discovery)")
    parser.add_argument("--residency-base", default=None)
    parser.add_argument("--capture-only", action="store_true")
    parser.add_argument("--registration", default=None,
                        help="candidate registration record "
                             "(JSON, from si.gaia.preflight "
                             "register). REQUIRED for a fresh "
                             "capture (D-111-2); a resume may "
                             "instead carry the original "
                             "capture's PASS pre-flight record "
                             "in its persisted capture log")
    parser.add_argument("--served-gguf", default=None,
                        help="path of the served GGUF, probed "
                             "at pre-flight for its embedded "
                             "chat template")
    parser.add_argument("--spawn-template-file", default=None,
                        help="the serving stack's "
                             "--chat-template-file target, "
                             "hashed at pre-flight (wins over "
                             "the served GGUF's embedded "
                             "template, as it does in serving)")
    parser.add_argument("--score-only", action="store_true",
                        help="score an existing corpus file in "
                             "--out without capturing")
    args = parser.parse_args(argv)
    os.makedirs(args.out, exist_ok=True)
    corpus_path = os.path.join(args.out, "SI-79-corpus.json")
    if args.score_only:
        with open(corpus_path, encoding="utf-8") as fh:
            corpus = json.load(fh)
    else:
        inference_base = args.inference_base or \
            live_mod.discover_inference_base()
        residency_base = args.residency_base or \
            live_mod.residency_base()
        def _persist(corpus_so_far, log_so_far):
            with open(corpus_path, "w", encoding="utf-8") as fh:
                json.dump(corpus_so_far, fh, indent=2)
            with open(os.path.join(
                    args.out, "capture-log.json"), "w",
                    encoding="utf-8") as fh:
                json.dump(log_so_far, fh, indent=2)

        # Resume: a prior corpus + capture log in --out seed
        # the capture (see capture_corpus); the first
        # _persist only fires after seeding, so the seeded
        # items are never overwritten by an empty corpus.
        resume_corpus = resume_log = None
        capture_log_path = os.path.join(
            args.out, "capture-log.json")
        if os.path.isfile(corpus_path) \
                and os.path.isfile(capture_log_path):
            with open(corpus_path, encoding="utf-8") as fh:
                resume_corpus = json.load(fh)
            with open(capture_log_path, encoding="utf-8") as fh:
                resume_log = json.load(fh)
            print(f"RESUME: seeding from {corpus_path} "
                  f"(fixed_n={resume_corpus.get('fixed_n')}) "
                  f"and {capture_log_path}")

        # Pre-flight template lock (SI-112; D-111-2): a
        # fresh capture without a candidate registration is
        # refused here, before any capture starts — the
        # registration is a hard eligibility precondition,
        # not a warning. A resume is bound by its original
        # capture's PASS pre-flight record instead.
        registration = None
        if args.registration:
            with open(args.registration,
                      encoding="utf-8") as fh:
                registration = json.load(fh)
        elif resume_log is not None:
            prior = (resume_log.get("preflight") or {})
            if prior.get("decision") != "PASS":
                print("capture refused — the resume carries "
                      "no PASS pre-flight record and no "
                      "--registration was supplied (D-111-2: "
                      "template-hash registration is a hard "
                      "eligibility precondition)")
                return 2
        else:
            print("capture refused — a fresh capture requires "
                  "--registration (D-111-2: template-hash "
                  "registration is a hard eligibility "
                  "precondition for any graded or diagnostic "
                  "capture)")
            return 2

        corpus, capture_log = capture_corpus(
            args.capture_dir or os.path.join(args.out, "capture"),
            inference_base=inference_base,
            residency_base=residency_base,
            on_progress=_persist,
            resume_corpus=resume_corpus, resume_log=resume_log,
            candidate_registration=registration,
            served_gguf_path=args.served_gguf,
            spawn_template_file=args.spawn_template_file)
        with open(corpus_path, "w", encoding="utf-8") as fh:
            json.dump(corpus, fh, indent=2)
        with open(os.path.join(args.out, "capture-log.json"),
                  "w", encoding="utf-8") as fh:
            json.dump(capture_log, fh, indent=2)
        print(json.dumps({
            "captured_scored_items": corpus["fixed_n"],
            "corpus": corpus_path}, indent=2))
        if args.capture_only:
            return 0
    missing = validate_corpus(corpus)
    record = build_c2_record(corpus, argv=sys.argv)
    record_path = os.path.join(args.out, "SI-79-measurements.json")
    with open(record_path, "w", encoding="utf-8") as fh:
        json.dump(record, fh, indent=2, default=str)
    results = record.get("results") or {}
    print(json.dumps({
        "status": record["status"],
        "validation_missing": missing,
        "n": results.get("n"), "parse_ok": results.get(
            "parse_ok"), "rate": results.get("rate"),
        "readiness": record["readiness"],
        "live_attempts": record["live_attempts"]}, indent=2,
        default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
