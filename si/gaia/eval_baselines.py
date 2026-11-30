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

from si.bundle import sha256_hex
from si.gaia import live as live_mod
from si.gaia.conformance_capture import capture_corpus
from si.gaia.eval_harness import (
    EvalRefused, _resolve_registration, build_results_doc,
    grade_corpus_subprocess, render_summary)
from si.gaia.hearth import HttpTransport
from si.gaia.preflight import register_candidate

SLICE = "SI-136 (EVAL-BASELINES-1)"

MODE_PLAIN_FILESYSTEM = "plain-filesystem"
MODE_FROZEN_BASE = "frozen-base"
BASELINE_MODES = (MODE_PLAIN_FILESYSTEM, MODE_FROZEN_BASE)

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
        capture_kwargs = {
            "journal_factory": FilesystemJournal,
            "paths_builder": build_fs_paths,
            "rendering": "contract",
            "fleet_model": candidate_cfg.get("fleet_model"),
            "served_gguf_path": candidate_cfg.get("gguf_path"),
            "spawn_template_file":
                candidate_cfg.get("spawn_template_file"),
        }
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
    with open(os.path.join(out_dir, "results.json"), "w",
              encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)
    with open(os.path.join(out_dir, "summary.md"), "w",
              encoding="utf-8") as fh:
        fh.write(render_summary(results))
    return results
