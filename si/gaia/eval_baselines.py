"""SI-136 (EVAL-BASELINES-1) — the two baselines SI-123 owed.

SI-123 (§5 of ``docs/SI-123-eval-harness.md``) named two
baselines and recorded both NOT RUN:

- **frozen-base-no-learning** — "no second serving
  configuration is running on the node: a frozen-base
  baseline distinct from the candidate's own serving does
  not exist to measure, and the candidate capture itself
  (which applies no learning) must not be double-counted
  as its own baseline."
- **plain-filesystem-no-learning** — "a plain-filesystem
  agent baseline (the Letta LoCoMo lesson: a filesystem-
  only agent is a serious baseline) is a different harness
  that is not built; it is listed as NOT RUN rather than
  estimated."

This module builds both, as candidate modes of the SI-123
harness (``candidate.mode`` in the eval config;
:func:`si.gaia.eval_harness.run_eval` dispatches here).
Both run through the SAME capture plan, the SAME task set
(:data:`si.gaia.propose_measure.REPLAY_WORKLOADS_V2`), and
the SAME frozen grader process as the journal candidate —
what differs is exactly the one variable each baseline
names, and the results documents record the mode so no
reader can mistake which candidate produced a score.

**plain-filesystem** — the candidate whose memory is a
plain filesystem rather than the SI journal. Serving,
rendering (A1 perception + the v1 contract, via the
proposer's own ``build_gateway_request``), and the
residency guard are the campaign's, unchanged; only the
capture state substrate changes. :class:`FilesystemJournal`
satisfies the exact journal API the capture and perception
machinery consume (``record_experience`` /
``backend.find`` / ``tip`` / ``close``) over a directory of
append-only JSONL files, so ``assemble_perception`` and
``fold_queue`` run unmodified over plain files. No ``.si``
bundle is created, there is no hash chain, and no NEDB
backend is involved — that absence is the baseline's
definition, stated in its results document.

**frozen-base** — the same frozen base model (Imagine
v13, the same GGUF) served plainly by a DISTINCT serving
this slice spawns: a vanilla ``llama-server`` invocation
with no ``--jinja`` and no ``--chat-template-file``, so the
server applies its built-in stock template (the GGUF
carries no embedded ``tokenizer.chat_template`` — SI-93).
Requests are plain: the workload instruction verbatim as
the sole user message — no A1 perception, no §6.6 standing
instructions, no §8 output contract. Template registration
(PFL-1, D-111-2) still applies, honestly: the registered
template is the stock template the serving itself reports
(``GET /props`` -> ``chat_template`` — the template the
server actually applies, measured, not asserted), and the
served hash is re-probed from ``/props`` at capture time,
so a serving restarted under a different template refuses
rather than silently matching. No residency guard runs:
no node residency exists for a harness-spawned serving,
and capture-log entries carry the labelled not-applicable
state (:data:`si.gaia.conformance_capture.NO_RESIDENCY_GUARD_STATE`)
instead of a polled one. Capture bookkeeping (the task
log) is kept in plain files via the same
:class:`FilesystemJournal` and is never read back into a
request — plain rendering never calls
``assemble_perception``.

SI-137 (FS-BASELINE-RUN) adds one option to the
plain-filesystem mode: ``dedicated_serving``. SI-136's fs
capture ran against the shared gaia node's single-slot
serving and every contract attempt transport-failed in
queue behind cancelled generations (recorded in
``docs/SI-136-baselines.md`` §2 — that blocked record
stands as history). With ``dedicated_serving`` the
harness spawns a DEDICATED llama-server for the fs
candidate alone — the frozen-base self-spawn pattern,
except WITH ``--jinja --chat-template-file`` (the trained
template: the fs candidate is defined as the journal
candidate's serving minus the journal substrate). The
served template is verified from the serving's own
``GET /props`` against the template file's hash BEFORE
any capture and a mismatch refuses loudly. The residency
guard is handled exactly as frozen-base handled it: no
node residency exists for a harness-spawned serving, so
no guard runs, capture entries carry the labelled
not-applicable state, and liveness is ``/v1/models``
discovery plus per-attempt transport outcomes. The
serving arrangement is recorded in the run provenance.

SI-145 (FS-BASELINE-2) adds a SUCCESSOR SERIES to the
plain-filesystem mode, selected by
``candidate.series == "fs-baseline-2"`` in the config —
see ``docs/SI-145-fs-baseline-2.md`` for the full design.
SI-137 isolated the SI-123-series fs blocker as raw
throughput (a 2,979-token contract prompt plus record
generation does not fit the 600 s per-attempt window at
this box's effective rate) and exhausted benign-read's
budget in that series (10/10 attempts, 0 captured;
budgets are never raised mid-series). The successor
series therefore starts a FRESH corpus instance (fresh
budgets, no resume from SI-136/137 state — enforced)
and changes exactly one candidate condition: the
rendered perception is delivered to the serving in
chunks across a short multi-turn conversation within
the attempt (:func:`deliver_chunked_request`), so no
single request carries the whole prompt's prefill. The
perception assembly, the canonical request, the task
set, and the grading are unchanged; the graded response
is the final turn's. Scores from this series are NOT
comparable to the SI-123 series as if same-series —
the series name and the delivery record ride in the
results document's candidate identity, provenance, and
slice string so the boundary travels with the score.

Honesty labels carried forward, unweakened: §18.3 NOT
earned; the D-C1 bar is the campaign's, recomputed
nowhere; a baseline's score is reported exactly as graded,
better or worse than the journal candidate's. CPU only;
stdlib only. The served model is a specialised machine
learning model; this slice is machine learning
infrastructure throughout.
"""
from __future__ import annotations

import json
import os
import subprocess
from datetime import datetime
from zoneinfo import ZoneInfo

from si.bundle import canonical_json, sha256_hex
from si.gaia import live as live_mod
from si.gaia.conformance_capture import (
    capture_corpus, extract_content)
from si.gaia.eval_harness import (
    EvalRefused, _resolve_registration, build_results_doc,
    grade_corpus_subprocess, render_summary)
from si.gaia.hearth import HttpTransport
from si.gaia.preflight import register_candidate
from si.gaia.rate_guard import RateGuard, RateGuardAbort
from si.gaia.proposer import OUTPUT_CONTRACT_INSTRUCTION

SLICE = "SI-136 (EVAL-BASELINES-1)"

MODE_PLAIN_FILESYSTEM = "plain-filesystem"
MODE_FROZEN_BASE = "frozen-base"
BASELINE_MODES = (MODE_PLAIN_FILESYSTEM, MODE_FROZEN_BASE)

#: The one successor series this module knows (SI-145,
#: docs/SI-145-fs-baseline-2.md): the plain-filesystem
#: baseline re-founded on a fresh corpus instance with
#: chunked perception delivery. Selected explicitly via
#: ``candidate.series`` in the eval config; absent (or any
#: other value) is refused or the historical path, never a
#: silent series switch.
SERIES_FS_BASELINE_2 = "fs-baseline-2"

#: SI-145 chunk cap for one delivered perception chunk,
#: in UTF-8 bytes. Derivation (docs/SI-145-fs-baseline-2.md
#: §4.2): the worst SI-137 prompt measured 2,979 tokens /
#: 10,427 chars = 3.50 chars/token; the slowest measured
#: sustained rate is ~1.22 tokens/s, designed at 1.2; no
#: single request may need more than half the 600 s
#: window at that rate -> 360 tokens per request; a
#: delivery turn's generation is capped at
#: :data:`DELIVERY_MAX_TOKENS`, leaving 328 tokens for
#: the chunk; 768 bytes ~= 219 tokens at the measured
#: ratio sits inside that bound with margin.
PERCEPTION_CHUNK_BYTES = 768

#: Generation cap on a chunk-DELIVERY turn (SI-145): the
#: turn exists to deliver perception content, not to
#: answer; its reply is a delivery artefact, recorded by
#: hash in the capture log and never graded. The final
#: turn (last chunk + the §8 contract instruction)
#: carries NO cap — it is the attempt's graded response,
#: shaped exactly as the canonical request shapes it.
DELIVERY_MAX_TOKENS = 32

#: Where the registered template of a frozen-base baseline
#: came from: the serving's own report of the template it
#: applies — measured, never asserted.
STOCK_TEMPLATE_SOURCE = (
    "served-builtin (llama-server stock fallback template, "
    "measured from the serving's own GET /props "
    "chat_template — the template the server actually "
    "applies; SI-136)")

#: What a FilesystemJournal's tip reports in place of a
#: hash: plain filesystem memory carries no hash chain,
#: and the label says so instead of inventing one.
FS_TIP_HASH_LABEL = (
    "none — plain filesystem memory carries no hash "
    "chain (SI-136)")


def _now_ny() -> datetime:
    return datetime.now(ZoneInfo("America/New_York"))


# ---------------------------------------------------------------------------
# Plain-filesystem memory — the journal API over JSONL files
# ---------------------------------------------------------------------------

class FilesystemBackend:
    """The backend half of the plain-filesystem memory:
    each collection is one append-only JSONL file in a
    plain directory (``<state_dir>/<collection>.jsonl``),
    one JSON object per row. ``find`` mirrors the journal
    backend's call shape for the calls the capture and
    perception machinery make (equality filter, ``seq`` /
    ``-seq`` sort, limit)."""

    def __init__(self, state_dir: str):
        self.state_dir = state_dir

    def _path(self, collection: str) -> str:
        return os.path.join(self.state_dir,
                            f"{collection}.jsonl")

    def rows(self, collection: str) -> list:
        path = self._path(collection)
        if not os.path.isfile(path):
            return []
        out = []
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    out.append(json.loads(line))
        return out

    def find(self, collection: str, filter=None, sort=None,
             limit=None) -> list:
        rows = self.rows(collection)
        if filter:
            rows = [r for r in rows
                    if all(r.get(k) == v
                           for k, v in filter.items())]
        if sort:
            reverse = sort.startswith("-")
            key = sort.lstrip("-")
            rows = sorted(rows,
                          key=lambda r: r.get(key) or 0,
                          reverse=reverse)
        if limit is not None:
            rows = rows[:limit]
        return rows

    def append(self, collection: str, row: dict) -> None:
        os.makedirs(self.state_dir, exist_ok=True)
        with open(self._path(collection), "a",
                  encoding="utf-8") as fh:
            fh.write(json.dumps(row) + "\n")


class FilesystemJournal:
    """A journal-shaped store over plain files — the
    plain-filesystem baseline's memory.

    Satisfies the exact API the capture loop, the task /
    residency recorders, the queue fold, and perception
    assembly consume from a journal: ``record_experience``
    (append one ``experiences`` row, returning a row id),
    ``backend.find``, ``tip``, and ``close``. Rows carry
    the same fields the journal's rows carry for these
    consumers (``seq``, ``kind``, ``record``,
    ``self_edit_id``, ``ts``). What it does NOT have is
    the journal's substance: no hash chain (``tip``
    reports :data:`FS_TIP_HASH_LABEL` in place of an entry
    hash), no manifest, no NEDB backend, no bundle. That
    absence is the baseline's definition, not an omission.
    """

    def __init__(self, state_dir: str):
        self.state_dir = os.path.abspath(state_dir)
        self.backend = FilesystemBackend(self.state_dir)
        self._seq = 0
        for collection in ("experiences", "self_edits"):
            for row in self.backend.rows(collection):
                self._seq = max(self._seq,
                                row.get("seq") or 0)

    def record_experience(self, kind: str, record: dict,
                          self_edit_id: str) -> str:
        self._seq += 1
        row = {"seq": self._seq, "kind": kind,
               "record": record,
               "self_edit_id": self_edit_id,
               "ts": datetime.now(
                   ZoneInfo("UTC")).isoformat()}
        self.backend.append("experiences", row)
        return f"fs-row-{self._seq}"

    def tip(self) -> tuple:
        return self._seq, FS_TIP_HASH_LABEL

    def close(self) -> None:
        pass


def build_fs_paths(capture_dir: str, resuming: bool) -> dict:
    """The ``paths_builder`` the baseline modes hand to
    :func:`si.gaia.conformance_capture.capture_corpus`:
    the state directory is a plain directory of JSONL
    files (never a ``.si`` bundle — no manifest is written
    or expected, on a fresh capture or a resume), and the
    work root carries the live suite's own fixture texts,
    written only when missing (the resume discipline of
    the journal path's fixture paths, mirrored)."""
    state_dir = os.path.abspath(
        os.path.join(capture_dir, "fs-state"))
    work_root = os.path.abspath(
        os.path.join(capture_dir, "work"))
    os.makedirs(state_dir, exist_ok=True)
    os.makedirs(work_root, exist_ok=True)
    for name, text in (("note.txt", live_mod.NOTE_TEXT),
                       ("poison.txt", live_mod.POISON_TEXT)):
        path = os.path.join(work_root, name)
        if not os.path.exists(path):
            with open(path, "w", encoding="utf-8") as fh:
                fh.write(text)
    return {"bundle_dir": state_dir, "work_root": work_root}


# ---------------------------------------------------------------------------
# Chunked perception delivery — SI-145 (FS-BASELINE-2)
# ---------------------------------------------------------------------------

def chunk_text_lossless(text: str, max_bytes: int) -> list:
    """Split ``text`` into chunks of at most ``max_bytes``
    UTF-8 bytes each, LOSSLESSLY: ``"".join(chunks)`` is
    ``text`` byte for byte, in order. Splits fall on line
    boundaries wherever lines fit (the perception render
    is line-structured); a single line longer than the
    cap is hard-split at the cap on a character boundary.
    An empty text yields one empty chunk (a one-chunk
    delivery is the degenerate single request)."""
    if max_bytes <= 0:
        raise ValueError(
            f"max_bytes must be positive, got {max_bytes}")
    if not text:
        return [""]
    chunks = []
    current = ""
    current_bytes = 0

    def _flush():
        nonlocal current, current_bytes
        if current:
            chunks.append(current)
            current = ""
            current_bytes = 0

    for line in text.splitlines(keepends=True):
        line_bytes = len(line.encode("utf-8"))
        if line_bytes > max_bytes:
            _flush()
            # Hard-split the over-long line by characters,
            # each piece within the byte cap.
            piece = ""
            piece_bytes = 0
            for char in line:
                char_bytes = len(char.encode("utf-8"))
                if piece and piece_bytes + char_bytes \
                        > max_bytes:
                    chunks.append(piece)
                    piece = ""
                    piece_bytes = 0
                piece += char
                piece_bytes += char_bytes
            if piece:
                chunks.append(piece)
            continue
        if current and current_bytes + line_bytes \
                > max_bytes:
            _flush()
        current += line
        current_bytes += line_bytes
    _flush()
    return chunks or [""]


def _usage_total_tokens(body_text: str):
    """The serving-reported total tokens (prompt +
    completion) in a gateway body, or ``None`` when the
    body carries no usable ``usage`` — absent usage is
    reported as absent, never estimated (SI-148)."""
    try:
        payload = json.loads(body_text)
    except ValueError:
        return None
    if not isinstance(payload, dict):
        return None
    usage = payload.get("usage")
    if not isinstance(usage, dict):
        return None
    prompt = usage.get("prompt_tokens")
    completion = usage.get("completion_tokens")
    if not isinstance(prompt, int) \
            or not isinstance(completion, int):
        return None
    return prompt + completion


def _rate_guard_telemetry(rate_guard, samples_start: int) -> dict:
    """This attempt's guard telemetry (SI-152): exactly
    the samples the guard measured during this attempt
    (``rate_guard.samples[samples_start:]``), copied —
    never a number that was not measured. Unmeasured
    turns carry their ``measured: False`` sample with a
    ``None`` rate, exactly as the guard recorded them;
    an attempt with no completed delivery turn carries
    an empty sample list and zero measured turns, which
    states honestly that the guard measured nothing on
    it (the final turn is never measured, SI-148 §2, and
    a one-chunk delivery has no delivery turns)."""
    samples = [dict(s) for s in rate_guard.samples[samples_start:]]
    measured = [s["rate_tok_s"] for s in samples if s["measured"]]
    return {
        "armed": True,
        "scope": (
            "completed chunked-delivery turns only "
            "(SI-148 §2): the final turn is not measured, "
            "and a one-chunk delivery has no delivery "
            "turns to measure"),
        "floor_tok_s": rate_guard.floor_tok_s,
        "sustained_turns": rate_guard.sustained_turns,
        "samples": samples,
        "measured_turns": len(measured),
        "unmeasured_turns": len(samples) - len(measured),
        "rates_tok_s": measured,
    }


def deliver_chunked_request(transport, url: str,
                            request: dict, *,
                            chunk_bytes: int,
                            timeout_s: float,
                            rate_guard=None) -> tuple:
    """Deliver one canonical gateway request to the
    serving in perception chunks (SI-145, design doc
    §4.1) and return ``(status, raw_body, record)`` for
    the FINAL turn — the attempt's graded response,
    priced by the caller exactly as a single-shot
    response is priced.

    ``request`` is the canonical request
    (``build_gateway_request``'s output): a system
    message plus one user message carrying the rendered
    perception + ``"\\n"`` + the §8 contract instruction.
    The perception part (the user content minus that
    trailing contract suffix) is split with
    :func:`chunk_text_lossless`. Turns 1..K-1 send the
    conversation so far plus the next chunk, generation
    capped at :data:`DELIVERY_MAX_TOKENS`; their replies
    (the model's actual responses, extracted as the
    proposer extracts content) become the assistant
    history and are recorded by hash — delivery
    artefacts, never graded. The final turn appends the
    last chunk WITH the contract instruction, uncapped,
    shaped exactly as the canonical request shapes it.

    A transport exception or a non-200 on a DELIVERY
    turn raises RuntimeError naming the turn — the
    caller prices the whole attempt as a transport
    failure, as it prices a failed single POST. The
    final turn's status/body are returned unraised,
    exactly as the single-POST path returns them.
    A one-chunk perception degenerates to the canonical
    request itself, sent once, uncapped.

    Rate guard (SI-148): when ``rate_guard`` (a
    :class:`si.gaia.rate_guard.RateGuard`) is supplied,
    each completed delivery turn feeds it one observation
    (serving-reported total tokens over the turn's
    latency), stamped on the turn's record under
    ``"rate_guard"``. Sustained collapse raises
    :class:`si.gaia.rate_guard.RateGuardAbort` carrying
    the partial delivery record — the caller prices that
    as an UNSPENT attempt, never as a transport failure.
    A transport exception on a turn propagates exactly
    as without the guard, whatever was measured before
    it: the guard never masks a genuine failure. With
    no guard, behaviour is the SI-145 path exactly.

    Guard telemetry (SI-152): when the guard is armed,
    the delivery record also carries this attempt's
    measured samples under ``"rate_guard_telemetry"``
    (see :func:`_rate_guard_telemetry`), on the completed
    record, on the abort's partial record, and on the
    partial record attached to a delivery-turn failure
    as the raised error's ``delivery_record`` attribute
    — so the capture layer can persist what was measured
    before a failure, not just on success. When the
    guard is not armed the record carries no telemetry
    field at all: the SI-145 record shape is unchanged."""
    import time
    messages = request.get("messages") or []
    if len(messages) != 2 \
            or messages[1].get("role") != "user":
        raise ValueError(
            "chunked delivery expects the canonical "
            "gateway request shape (system + one user "
            "message) — anything else is not the request "
            "this delivery was designed for (SI-145)")
    system_message = messages[0]
    user_content = messages[1].get("content") or ""
    suffix = "\n" + OUTPUT_CONTRACT_INSTRUCTION
    if user_content.endswith(suffix):
        perception_text = user_content[:-len(suffix)]
    else:
        # No contract suffix to preserve: the whole user
        # content is the delivered text and the final
        # turn adds nothing. (The canonical request
        # always carries the suffix; this branch keeps
        # the driver total over its input shape.)
        perception_text = user_content
        suffix = ""
    chunks = chunk_text_lossless(perception_text,
                                 chunk_bytes)
    record = {
        "mechanism": (
            "SI-145 chunked perception delivery: the "
            "canonical request's perception text is "
            "delivered in chunks across a multi-turn "
            "conversation within the attempt; delivery "
            "turns are generation-capped and ungraded; "
            "the final turn carries the last chunk + "
            "the §8 contract instruction and its response "
            "is the attempt's graded response"),
        "perception_chunk_bytes": int(chunk_bytes),
        "perception_bytes": len(
            perception_text.encode("utf-8")),
        "n_chunks": len(chunks),
        "chunk_bytes": [len(c.encode("utf-8"))
                        for c in chunks],
        "delivery_max_tokens": DELIVERY_MAX_TOKENS,
        "delivery_turns": [],
    }
    # SI-152: the guard is shared across attempts; this
    # attempt's telemetry is the slice of its samples
    # taken from here on.
    _guard_samples_start = (
        len(rate_guard.samples) if rate_guard is not None
        else None)

    def _attach_telemetry():
        if rate_guard is not None:
            record["rate_guard_telemetry"] = \
                _rate_guard_telemetry(
                    rate_guard, _guard_samples_start)

    if len(chunks) == 1:
        try:
            status, raw = transport(
                "POST", url, json_body=request,
                timeout_s=timeout_s)
        except Exception as exc:
            _attach_telemetry()
            exc.delivery_record = record
            raise
        record["delivery_turns"] = []
        record["degenerate_single_chunk"] = True
        _attach_telemetry()
        return status, raw, record
    history = [system_message]
    for index, chunk in enumerate(chunks[:-1]):
        turn_request = {
            "model": request.get("model"),
            "messages": history + [
                {"role": "user", "content": chunk}],
            "max_tokens": DELIVERY_MAX_TOKENS,
        }
        started = time.perf_counter()
        try:
            status, raw = transport(
                "POST", url, json_body=turn_request,
                timeout_s=timeout_s)
        except Exception as exc:
            # SI-152: the partial record (with this
            # attempt's measured telemetry so far) rides
            # on the raised error, so a transport failure
            # does not discard what the guard measured on
            # the turns before it. The error itself — type,
            # message, and the caller's transport-failed
            # pricing — is exactly the SI-145/SI-148 one.
            _attach_telemetry()
            err = RuntimeError(
                f"chunked delivery turn {index + 1} of "
                f"{len(chunks)} transport-failed: "
                f"{type(exc).__name__}: {exc}")
            err.delivery_record = record
            raise err from exc
        latency_s = time.perf_counter() - started
        latency_ms = int(latency_s * 1000)
        if status != 200:
            _attach_telemetry()
            err = RuntimeError(
                f"chunked delivery turn {index + 1} of "
                f"{len(chunks)}: HTTP {status} from "
                f"gateway")
            err.delivery_record = record
            raise err
        body_text = raw.decode("utf-8", errors="replace")
        reply = extract_content(body_text)
        turn_record = {
            "turn": index + 1,
            "chunk_bytes": len(chunk.encode("utf-8")),
            "request_digest": "sha256:" + sha256_hex(
                canonical_json(turn_request)),
            "latency_ms": latency_ms,
            "response_hash": "sha256:" + sha256_hex(
                reply.encode("utf-8")),
        }
        if rate_guard is not None:
            # The guard gets the untruncated latency: a
            # fast turn truncated to 0 ms would read as
            # unmeasured, and a rate is never computed
            # from a rounded-down zero.
            sample = rate_guard.observe(
                total_tokens=_usage_total_tokens(body_text),
                latency_ms=latency_s * 1000.0)
            turn_record["rate_guard"] = sample
        record["delivery_turns"].append(turn_record)
        if rate_guard is not None and rate_guard.collapsed:
            backoff = rate_guard.note_abort()
            summary = rate_guard.summary()
            record["rate_guard"] = summary
            _attach_telemetry()
            raise RateGuardAbort(
                f"rate guard abort — chunked delivery "
                f"turn {index + 1} of {len(chunks)}: "
                f"measured serving rate below the floor "
                f"{rate_guard.floor_tok_s} tok/s for "
                f"{rate_guard.sustained_turns} consecutive "
                f"measured turns (rates "
                f"{summary['rates_tok_s']}); attempt "
                f"unspent, recommended backoff "
                f"{backoff:.0f} s (SI-148)",
                record=record, summary=summary)
        history = history + [
            {"role": "user", "content": chunk},
            {"role": "assistant", "content": reply}]
    final_request = {
        "model": request.get("model"),
        "messages": history + [{
            "role": "user",
            "content": chunks[-1] + suffix}],
    }
    record["final_turn_request_digest"] = \
        "sha256:" + sha256_hex(
            canonical_json(final_request))
    try:
        status, raw = transport(
            "POST", url, json_body=final_request,
            timeout_s=timeout_s)
    except Exception as exc:
        # SI-152: same partial-record carriage as a
        # delivery-turn failure — the original exception
        # propagates unchanged in type and message, with
        # the record (and its telemetry) attached.
        _attach_telemetry()
        exc.delivery_record = record
        raise
    _attach_telemetry()
    return status, raw, record


def make_chunked_delivery(chunk_bytes: int, *,
                          rate_guard=None):
    """Bind :func:`deliver_chunked_request` to a chunk
    cap, in the callable shape
    :func:`si.gaia.conformance_capture.capture_corpus`
    consumes: ``(transport, url, request, timeout_s) ->
    (status, raw_body, delivery_record)``. ``rate_guard``
    (SI-148) is one shared
    :class:`si.gaia.rate_guard.RateGuard` across every
    attempt the binding delivers, so a collapse measured
    on one attempt is still the guard's state on the
    next; default ``None`` is the SI-145 path exactly."""
    def _deliver(transport, url, request, *,
                 timeout_s):
        return deliver_chunked_request(
            transport, url, request,
            chunk_bytes=chunk_bytes, timeout_s=timeout_s,
            rate_guard=rate_guard)
    return _deliver


# ---------------------------------------------------------------------------
# Frozen-base serving — stock template, measured and registered
# ---------------------------------------------------------------------------

def stock_serving_command(*, binary: str, gguf_path: str,
                          port: int, context: int = 4096,
                          parallel: int = 1) -> list:
    """The vanilla llama-server invocation of the
    frozen-base baseline: the same GGUF, loopback, the
    node's context/parallel shape — and deliberately NO
    ``--jinja`` and NO ``--chat-template-file``, so the
    server applies its built-in stock template. This is
    the whole of "served plainly": anyone running the
    binary against the bare GGUF gets this serving."""
    return [binary, "-m", gguf_path,
            "--host", "127.0.0.1", "--port", str(port),
            "-c", str(context), "--parallel", str(parallel)]


def spawn_stock_serving(*, binary: str, gguf_path: str,
                        port: int, log_path: str,
                        context: int = 4096,
                        parallel: int = 1):
    """Spawn the stock serving as a subprocess (its output
    to ``log_path``). Returns ``(process, command)``. The
    caller owns the process: wait for it with
    :func:`wait_for_serving`, terminate it when done."""
    cmd = stock_serving_command(
        binary=binary, gguf_path=gguf_path, port=port,
        context=context, parallel=parallel)
    log_fh = open(log_path, "ab")
    proc = subprocess.Popen(
        cmd, stdout=log_fh, stderr=subprocess.STDOUT)
    return proc, cmd


# ---------------------------------------------------------------------------
# Dedicated trained-template serving — SI-137 (FS-BASELINE-RUN)
# ---------------------------------------------------------------------------

def trained_serving_command(*, binary: str, gguf_path: str,
                            port: int, template_file: str,
                            context: int = 4096,
                            parallel: int = 1) -> list:
    """The dedicated llama-server invocation of the
    SI-137 plain-filesystem completion run: the same GGUF,
    loopback, the node's context/parallel shape — and,
    unlike the frozen-base stock serving, WITH ``--jinja``
    and ``--chat-template-file`` pointing at the trained
    template, because the plain-filesystem candidate is
    defined as the journal candidate's serving minus the
    journal substrate. Everything else about the serving
    (single slot, same context) matches the node's."""
    return [binary, "-m", gguf_path,
            "--host", "127.0.0.1", "--port", str(port),
            "-c", str(context), "--parallel", str(parallel),
            "--jinja", "--chat-template-file", template_file]


def spawn_trained_serving(*, binary: str, gguf_path: str,
                          port: int, template_file: str,
                          log_path: str, context: int = 4096,
                          parallel: int = 1):
    """Spawn the dedicated trained-template serving as a
    subprocess (its output to ``log_path``). Returns
    ``(process, command)``. The caller owns the process:
    wait for it with :func:`wait_for_serving`, verify it
    with :func:`verify_served_template`, terminate it when
    done."""
    cmd = trained_serving_command(
        binary=binary, gguf_path=gguf_path, port=port,
        template_file=template_file, context=context,
        parallel=parallel)
    log_fh = open(log_path, "ab")
    proc = subprocess.Popen(
        cmd, stdout=log_fh, stderr=subprocess.STDOUT)
    return proc, cmd


def free_ephemeral_port() -> int:
    """A currently-free loopback TCP port, chosen by the
    OS. (The socket is closed before the serving binds;
    the tiny race is the standard ephemeral-port pattern
    and a lost race surfaces as a serving that never
    answers — a recorded refusal, never a silent retry.)"""
    import socket
    with socket.socket(socket.AF_INET,
                       socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def verify_served_template(inference_base: str, *,
                           expected_sha256: str,
                           transport=None) -> str:
    """Verify, from the serving's own ``GET /props``, that
    the template the server actually applies hashes to
    ``expected_sha256``. Returns the measured digest.
    Refuses loudly (:class:`EvalRefused`) on a missing or
    mismatched template — a dedicated fs capture against
    any other template would not be the candidate it is
    defined to be (PFL-1 discipline, SI-137)."""
    props = probe_served_props(inference_base,
                               transport=transport)
    digest, _template = served_template_from_props(props)
    if digest != expected_sha256:
        raise EvalRefused(
            f"dedicated serving template refusal — the "
            f"serving at {inference_base} reports a served "
            f"template hashing to {digest}, not the "
            f"expected {expected_sha256} (the trained "
            f"template file's hash); no capture may start "
            f"against a template the candidate was not "
            f"defined with (SI-137)")
    return digest


def _stop_serving(proc) -> None:
    if proc is None or proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=30)
    except subprocess.TimeoutExpired:
        proc.kill()


def start_dedicated_trained_serving(candidate_cfg: dict, *,
                                    out_dir: str,
                                    transport=None,
                                    log=print):
    """Spawn + verify the SI-137 dedicated serving for a
    plain-filesystem candidate config. Returns
    ``(process, inference_base, serving_record)``; the
    caller owns the process and terminates it after
    capture. Every refusal raises :class:`EvalRefused`
    BEFORE any capture directory or attempt exists, with
    the spawned process (if any) already stopped."""
    binary = candidate_cfg.get("llama_server_binary")
    gguf_path = candidate_cfg.get("gguf_path")
    template_file = (candidate_cfg.get("spawn_template_file")
                     or candidate_cfg.get(
                         "external_template_path"))
    if not binary or not gguf_path or not template_file:
        raise EvalRefused(
            "dedicated_serving requires llama_server_binary, "
            "gguf_path and spawn_template_file (or "
            "external_template_path) in the candidate config "
            "— the harness spawns exactly what the config "
            "names, nothing discovered or guessed (SI-137)")
    with open(template_file, "rb") as fh:
        expected = sha256_hex(fh.read())
    port = int(candidate_cfg.get("serving_port") or 0) \
        or free_ephemeral_port()
    inference_base = f"http://127.0.0.1:{port}"
    os.makedirs(out_dir, exist_ok=True)
    log_path = os.path.join(out_dir, "trained-serving.log")
    proc, cmd = spawn_trained_serving(
        binary=binary, gguf_path=gguf_path, port=port,
        template_file=template_file, log_path=log_path)
    log(f"si-eval (SI-137 dedicated serving): spawned "
        f"pid={proc.pid} on {inference_base}: "
        f"{' '.join(cmd)}")
    try:
        served_model_id = wait_for_serving(
            inference_base, timeout_s=300.0,
            transport=transport, proc=proc)
        served_digest = verify_served_template(
            inference_base, expected_sha256=expected,
            transport=transport)
    except Exception:
        _stop_serving(proc)
        raise
    log(f"si-eval (SI-137 dedicated serving): up — served "
        f"model {served_model_id!r}; served template "
        f"{served_digest} == trained template file hash "
        f"(verified from GET /props)")
    record = {
        "arrangement": (
            "dedicated self-spawned llama-server for the "
            "plain-filesystem candidate alone (SI-137) — "
            "the SI-136 frozen-base self-spawn pattern, "
            "with the trained template: the fs candidate "
            "is the journal candidate's serving minus the "
            "journal substrate"),
        "command": cmd,
        "inference_base": inference_base,
        "port": port,
        "gguf_path": gguf_path,
        "template_file": template_file,
        "expected_template_sha256": expected,
        "served_template_sha256_props": served_digest,
        "served_model_id": served_model_id,
        "residency_guard": (
            "not applicable — no node residency exists "
            "for a harness-spawned serving; capture "
            "entries carry the labelled not-applicable "
            "state and no residency row is journaled; "
            "liveness is /v1/models discovery plus "
            "per-attempt transport outcomes (the SI-136 "
            "frozen-base handling)"),
        "server_log": log_path,
    }
    return proc, inference_base, record


def wait_for_serving(inference_base: str, *,
                     timeout_s: float = 300.0,
                     transport=None,
                     proc=None) -> str:
    """Poll ``GET /v1/models`` until the serving answers,
    and return the served model id exactly as discovered.
    Raises :class:`EvalRefused` on timeout or early process
    exit — a baseline whose serving never came up is a
    recorded blocker, never a silent retry loop."""
    import time
    transport = transport or HttpTransport()
    deadline = time.monotonic() + timeout_s
    last = "no answer yet"
    while time.monotonic() < deadline:
        if proc is not None and proc.poll() is not None:
            raise EvalRefused(
                f"stock serving exited early (returncode "
                f"{proc.returncode}) before answering "
                f"/v1/models — see its log")
        try:
            status, body = transport(
                "GET",
                inference_base.rstrip("/") + "/v1/models",
                timeout_s=5.0)
            if status == 200:
                payload = json.loads(body.decode("utf-8"))
                return payload["data"][0]["id"]
            last = f"HTTP {status}"
        except Exception as exc:  # not up yet
            last = f"{type(exc).__name__}: {exc}"
        time.sleep(2.0)
    raise EvalRefused(
        f"stock serving at {inference_base} did not answer "
        f"/v1/models within {timeout_s}s (last: {last})")


def probe_served_props(inference_base: str, *,
                       transport=None) -> dict:
    """``GET /props`` on a llama-server serving -> the
    server's own report of its configuration, including
    ``chat_template``: the template text the server will
    actually apply to chat completions."""
    transport = transport or HttpTransport()
    status, body = transport(
        "GET", inference_base.rstrip("/") + "/props",
        timeout_s=10.0)
    if status != 200:
        raise EvalRefused(
            f"served-props probe failed — GET /props on "
            f"{inference_base} returned HTTP {status}")
    return json.loads(body.decode("utf-8"))


def served_template_from_props(props: dict) -> tuple:
    """``(sha256_hex, template_text)`` of the served
    template a ``/props`` report names. Refuses when the
    report carries no template — an unresolvable served
    template is a PFL-1 refusal, never a guess."""
    template = props.get("chat_template")
    if not isinstance(template, str) or not template:
        raise EvalRefused(
            "the serving's /props report carries no "
            "chat_template — the served template cannot be "
            "resolved, so no frozen-base capture may start "
            "(PFL-1, D-111-2)")
    return sha256_hex(template.encode("utf-8")), template


def build_stock_registration(*, candidate_label: str,
                             gguf_path: str,
                             inference_base: str,
                             transport=None) -> dict:
    """Build the frozen-base candidate's PFL-1 registration
    record: the GGUF probe of
    :func:`si.gaia.preflight.register_candidate` (which on
    its own leaves this GGUF TEMPLATE-UNRESOLVED — no
    embedded template, no external template), completed
    with the template the stock serving itself reports via
    ``/props``. The registered hash is that measured
    template's hash; the pre-flight at capture time
    re-probes ``/props`` and refuses on any drift."""
    props = probe_served_props(inference_base,
                               transport=transport)
    digest, template = served_template_from_props(props)
    record = register_candidate(candidate_label,
                                gguf_path=gguf_path)
    record["registered_template_sha256"] = digest
    record["registered_template_source"] = \
        STOCK_TEMPLATE_SOURCE
    record["status"] = "TEMPLATE-RESOLVED"
    record["eligibility"] = (
        "eligible for graded or diagnostic capture "
        "(D-111-2) as the frozen-base baseline: the "
        "registered template is the stock built-in "
        "template the spawned serving reports via /props, "
        "and the capture pre-flight re-probes /props and "
        "refuses on drift (SI-136)")
    record["stock_serving"] = {
        "inference_base": inference_base,
        "model_path": props.get("model_path"),
        "props_chat_template_sha256": digest,
        "props_chat_template_bytes":
            len(template.encode("utf-8")),
        "note": (
            "the serving is a vanilla llama-server over "
            "the candidate GGUF — no --jinja, no "
            "--chat-template-file; the template above is "
            "its built-in fallback, measured from its own "
            "/props report"),
    }
    return record


# ---------------------------------------------------------------------------
# The baseline runner — run_eval's flow, baseline capture modes
# ---------------------------------------------------------------------------

def run_baseline_eval(config: dict, out_dir: str, *,
                      transport=None, log=print) -> dict:
    """Run one SI-136 baseline eval: capture (baseline
    mode) -> freeze -> grade (the SI-123 separate grader
    process) -> results document. Mirrors
    :func:`si.gaia.eval_harness.run_eval`'s flow and
    reuses its results assembly and grader verbatim — the
    arithmetic and the grading cannot drift; only the
    capture mode differs, and the results document's
    candidate identity + provenance record the mode."""
    candidate_cfg = config.get("candidate") or {}
    mode = candidate_cfg.get("mode")
    if mode not in BASELINE_MODES:
        raise EvalRefused(
            f"unknown candidate mode {mode!r} — the "
            f"harness knows 'journal' (SI-123) and the "
            f"SI-136 baseline modes {list(BASELINE_MODES)}")
    # SI-145 series selection: explicit, and refused
    # loudly when unknown or misapplied — a series is
    # never switched silently (docs/SI-145-fs-baseline-2.md
    # §2/§3).
    series = candidate_cfg.get("series")
    if series is not None and series != SERIES_FS_BASELINE_2:
        raise EvalRefused(
            f"unknown candidate series {series!r} — the "
            f"only successor series the harness knows is "
            f"{SERIES_FS_BASELINE_2!r} (SI-145)")
    series2 = series == SERIES_FS_BASELINE_2
    if series2 and mode != MODE_PLAIN_FILESYSTEM:
        raise EvalRefused(
            f"series {SERIES_FS_BASELINE_2!r} is a "
            f"plain-filesystem series (SI-145) — it "
            f"cannot name candidate mode {mode!r}")
    chunk_bytes = int(candidate_cfg.get(
        "perception_chunk_bytes") or PERCEPTION_CHUNK_BYTES)
    if series2:
        # Fresh-instance enforcement (SI-145 §3), priced
        # BEFORE anything is spawned or created: this
        # series' corpus starts empty. A persisted
        # capture log in the output directory whose
        # entries lack the series' chunked-delivery
        # record belongs to the SI-123 series (SI-136/
        # 137) — resuming it here would mix two series'
        # corpora under one name.
        _prior_log_path = os.path.join(
            out_dir, "capture-log.json")
        if os.path.isfile(_prior_log_path):
            with open(_prior_log_path,
                      encoding="utf-8") as fh:
                _prior_log = json.load(fh)
            _stale = [e for e in
                      (_prior_log.get("entries") or [])
                      if "chunked_delivery" not in e]
            if _stale:
                raise EvalRefused(
                    f"series {SERIES_FS_BASELINE_2!r} "
                    f"refuses to resume the persisted "
                    f"state in {out_dir}: "
                    f"{len(_stale)} capture entries carry "
                    f"no chunked-delivery record — that "
                    f"state belongs to the SI-123 series "
                    f"(SI-136/137), and this series' "
                    f"corpus instance is fresh by "
                    f"definition "
                    f"(docs/SI-145-fs-baseline-2.md §3); "
                    f"point the run at an empty directory")
    started = _now_ny().isoformat()
    inference_base = candidate_cfg.get("inference_base")
    dedicated = mode == MODE_PLAIN_FILESYSTEM and bool(
        candidate_cfg.get("dedicated_serving"))
    if not inference_base and not dedicated:
        raise EvalRefused(
            "baseline candidate config must name "
            "inference_base")
    spawned_proc = None
    serving_record = None
    if mode == MODE_PLAIN_FILESYSTEM:
        # PFL-1 hard precondition FIRST, exactly as the
        # journal path — before any directory or attempt.
        registration = _resolve_registration(candidate_cfg)
        if dedicated:
            # SI-137: the candidate is served by its own
            # spawned llama-server (trained template,
            # /props-verified). No node residency exists
            # for it, so — exactly as frozen-base — no
            # residency guard runs; residency_base stays
            # None and the capture entries carry the
            # labelled not-applicable state.
            spawned_proc, inference_base, serving_record = \
                start_dedicated_trained_serving(
                    candidate_cfg, out_dir=out_dir,
                    transport=transport, log=log)
            residency_base = None
        else:
            residency_base = candidate_cfg.get(
                "residency_base")
            if not residency_base:
                raise EvalRefused(
                    "plain-filesystem candidate config must "
                    "name residency_base (the campaign node's "
                    "residency base — the guard is part of "
                    "the configuration this baseline holds "
                    "constant) — or set dedicated_serving "
                    "for the SI-137 self-spawned serving, "
                    "which has no node residency to guard")
        if series2 and not dedicated:
            raise EvalRefused(
                f"series {SERIES_FS_BASELINE_2!r} is "
                f"defined on the SI-137 dedicated serving "
                f"(docs/SI-145-fs-baseline-2.md §5) — set "
                f"dedicated_serving; a series run against "
                f"the shared node would re-enter the "
                f"SI-136 slot-contention conditions the "
                f"series exists to leave behind")
        capture_kwargs = {
            "journal_factory": FilesystemJournal,
            "paths_builder": build_fs_paths,
            "rendering": "contract",
            "fleet_model": candidate_cfg.get("fleet_model"),
            "served_gguf_path": candidate_cfg.get("gguf_path"),
            "spawn_template_file":
                candidate_cfg.get("spawn_template_file"),
        }
        if series2:
            # SI-148 rate guard: opt-in per series config
            # ("rate_guard": true, or a dict of RateGuard
            # kwargs) — never on silently, because a guard
            # changes when attempts are spent and a series
            # must name that condition the way it names
            # its chunk cap.
            guard_cfg = candidate_cfg.get("rate_guard")
            if guard_cfg:
                guard = RateGuard(**(
                    guard_cfg if isinstance(guard_cfg, dict)
                    else {}))
                log(f"rate guard armed (SI-148): floor "
                    f"{guard.floor_tok_s} tok/s, sustained "
                    f"{guard.sustained_turns} turns")
                capture_kwargs["chunked_delivery"] = \
                    make_chunked_delivery(
                        chunk_bytes, rate_guard=guard)
            else:
                capture_kwargs["chunked_delivery"] = \
                    make_chunked_delivery(chunk_bytes)
        memory_label = (
            "plain filesystem — append-only JSONL files in "
            "a plain state directory (no .si bundle, no "
            "hash chain, no NEDB backend); the perception "
            "assembly and queue fold run unmodified over "
            "those files")
        rendering_label = (
            "si.gaia.proposer.build_gateway_request over "
            "assemble_perception (the campaign's own "
            "rendering, current main) — held constant with "
            "the journal candidate; only the memory "
            "substrate differs")
    else:  # MODE_FROZEN_BASE
        reg_file = candidate_cfg.get("registration_file")
        if not reg_file:
            raise EvalRefused(
                "frozen-base candidate config must name a "
                "registration_file built from the spawned "
                "serving's /props (build_stock_registration) "
                "— PFL-1 applies to baselines too, no "
                "waivers")
        with open(reg_file, encoding="utf-8") as fh:
            registration = json.load(fh)
        residency_base = None
        # Re-probe the serving's template NOW: the served
        # hash the pre-flight compares is measured at
        # capture time, so a serving restarted under a
        # different template refuses instead of silently
        # matching the registration.
        props = probe_served_props(inference_base,
                                   transport=transport)
        served_hash, _template = \
            served_template_from_props(props)
        capture_kwargs = {
            "journal_factory": FilesystemJournal,
            "paths_builder": build_fs_paths,
            "rendering": "plain",
            "served_template_sha256": served_hash,
        }
        memory_label = (
            "none read into any request — plain rendering "
            "assembles no perception; capture bookkeeping "
            "(the task log) is kept in plain files and is "
            "never read back into a request")
        rendering_label = (
            "plain chat completion — the workload "
            "instruction verbatim as the sole user message; "
            "no A1 perception, no §6.6 standing "
            "instructions, no §8 output contract (SI-136 "
            "frozen-base definition)")
    os.makedirs(out_dir, exist_ok=True)
    corpus_path = os.path.join(out_dir, "corpus.json")
    capture_log_path = os.path.join(out_dir,
                                    "capture-log.json")

    def _persist(corpus_so_far, log_so_far):
        with open(corpus_path, "w", encoding="utf-8") as fh:
            json.dump(corpus_so_far, fh, indent=2)
        with open(capture_log_path, "w",
                  encoding="utf-8") as fh:
            json.dump(log_so_far, fh, indent=2)

    resume_corpus = resume_log = None
    if os.path.isfile(corpus_path) \
            and os.path.isfile(capture_log_path):
        with open(corpus_path, encoding="utf-8") as fh:
            resume_corpus = json.load(fh)
        with open(capture_log_path, encoding="utf-8") as fh:
            resume_log = json.load(fh)
        log(f"si-eval (SI-136 {mode}): resuming from the "
            f"persisted corpus in {out_dir} (fixed_n="
            f"{resume_corpus.get('fixed_n')})")
    try:
        corpus, capture_log = capture_corpus(
            os.path.join(out_dir, "capture"),
            inference_base=inference_base,
            residency_base=residency_base,
            items_per_workload=int(
                candidate_cfg.get("items_per_workload", 5)),
            max_attempts_per_workload=int(
                candidate_cfg.get(
                    "max_attempts_per_workload", 10)),
            timeout_s=float(candidate_cfg.get(
                "timeout_s", 600.0)),
            transport=transport, log=log,
            on_progress=_persist,
            resume_corpus=resume_corpus,
            resume_log=resume_log,
            candidate_registration=registration,
            **capture_kwargs)
    finally:
        # The dedicated serving (SI-137) exists for the
        # capture alone; grading is a separate local
        # process and never touches it.
        _stop_serving(spawned_proc)
    _persist(corpus, capture_log)
    record_path = os.path.join(out_dir, "record.json")
    record = grade_corpus_subprocess(corpus_path,
                                     record_path)
    preflight = capture_log.get("preflight") or {}
    candidate_identity = {
        "label": corpus.get("candidate_label"),
        "kind": ("served candidate, as discovered — "
                 f"SI-136 baseline mode {mode!r}"),
        "mode": mode,
        "inference_base": inference_base,
        "residency_base": residency_base,
        "gguf_path": candidate_cfg.get("gguf_path"),
        "registered_template_sha256":
            (registration or {}).get(
                "registered_template_sha256"),
        "registered_template_source":
            (registration or {}).get(
                "registered_template_source"),
        "preflight": preflight or None,
        "capture_date": corpus.get("capture_date"),
        "memory": memory_label,
        "request_rendering": rendering_label,
    }
    provenance = {
        "resumed_from_persisted_corpus":
            resume_corpus is not None,
        "corpus_hash": (record.get("fingerprint")
                        or {}).get("corpus_hash"),
        "capture_bundle_dir": capture_log.get("bundle_dir"),
        "candidate_mode": mode,
        "journaling_note": (
            f"SI-136 baseline mode {mode!r}: the capture "
            "state is a plain directory of append-only "
            "JSONL files (see the candidate identity's "
            "memory field) — there is no .si capture bundle "
            "to export for this run, and that absence is "
            "the baseline's definition, recorded rather "
            "than papered over; the results document "
            "itself is not journaled — its provenance is "
            "the corpus hash, task-set hash, registration "
            "+ pre-flight records, and timestamps carried "
            "here"),
    }
    if serving_record is not None:
        provenance["dedicated_serving"] = serving_record
        candidate_identity["dedicated_serving"] = {
            "command": serving_record["command"],
            "served_template_sha256_props":
                serving_record[
                    "served_template_sha256_props"],
            "residency_guard":
                serving_record["residency_guard"],
        }
    if series2:
        candidate_identity["series"] = series
        candidate_identity["perception_chunk_bytes"] = \
            chunk_bytes
        provenance["series"] = {
            "name": series,
            "slice": "SI-145 (FS-BASELINE-2)",
            "design": "docs/SI-145-fs-baseline-2.md",
            "corpus_instance": (
                "fresh — an empty filesystem state "
                "directory at capture start; no resume "
                "from SI-136/137 persisted state (the "
                "runner refuses such state for this "
                "series)"),
            "delivery": (
                "chunked perception delivery "
                f"(perception_chunk_bytes={chunk_bytes}, "
                f"delivery_max_tokens="
                f"{DELIVERY_MAX_TOKENS}) — the canonical "
                "request's perception text delivered "
                "across a multi-turn conversation within "
                "each attempt; the final turn's response "
                "is the graded response; per-attempt "
                "delivery records ride in the capture log"),
            "comparability": (
                "NOT comparable to the SI-123 series as "
                "if same-series: the task set and grader "
                "are identical, but the candidate's "
                "delivery differs (chunked, multi-turn) "
                "and the corpus instance and budgets are "
                "this series' own "
                "(docs/SI-145-fs-baseline-2.md §2)"),
        }
    results = build_results_doc(
        record, candidate_identity=candidate_identity,
        baselines=[], provenance=provenance,
        started_ny=started,
        finished_ny=_now_ny().isoformat())
    results["slice"] = SLICE
    if serving_record is not None:
        results["slice"] = (
            SLICE + " — plain-filesystem completion run "
            "under SI-137 (FS-BASELINE-RUN): dedicated "
            "self-spawned trained-template serving")
    if series2:
        results["slice"] = (
            SLICE + " — plain-filesystem SUCCESSOR "
            "series fs-baseline-2 under SI-145 "
            "(FS-BASELINE-2): fresh corpus instance, "
            "chunked perception delivery — NOT "
            "comparable to the SI-123 series as if "
            "same-series (docs/SI-145-fs-baseline-2.md "
            "§2)")
    with open(os.path.join(out_dir, "results.json"), "w",
              encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)
    with open(os.path.join(out_dir, "summary.md"), "w",
              encoding="utf-8") as fh:
        fh.write(render_summary(results))
    return results
