"""Gaia MCP-EXEC-1: governed MCP execution after operator
escalation resolution (SI-138) — the execution step SI-132
deliberately left NOT-in-v1.

SI-132's governed call (:func:`si.gaia.mcp_client.governed_call`)
journals an ``mcp.call`` intent and prices it — the external
class ESCALATEs by default — and never calls the server, on
any verdict. This module is the separate step that completes
the story, in the S-3 / SI-116 shape: **an explicit operator
act, after a journaled operator resolution, never part of
admission and never automatic.**

- **The act** — :func:`execute_resolved_mcp_call`, driven
  from the CLI as ``si gaia-mcp-exec`` (the sibling of
  SI-132's ``si gaia-mcp-call``: same server-config flags,
  same surface family; the resolution machinery it consumes
  is SI-113's ``si gaia-escalation`` CLI and SI-92's journaled
  resolutions, unmodified). Given a bundle and the intent
  sequence of a governed ``mcp.call`` that priced ESCALATE,
  the act folds the journal and executes **only if** a
  journaled ``admit-after-review`` resolution for that
  escalation exists — the resolution row itself is verified
  at its journaled sequence, naming this intent, exactly as
  the executor verifies its SI-92 ticket. No resolution →
  refusal; a ``reject`` resolution → refusal, forever. Every
  verification refusal raises ValueError, journals NOTHING,
  and the MCP server is **never contacted** — verification
  completes before any server process is spawned, which the
  tests prove from the server's wire log.

- **Journaled-args discipline.** The tool name and its
  arguments are read from the journaled intent (the self-edit
  row the gate priced), never from the exec act's input: the
  CLI has no ``--tool`` / ``--args`` flags at all, so there
  is nothing to substitute between pricing and execution.
  The server *label* also comes from the journaled intent.

- **Server identity — the honest binding.** SI-132 journaled
  only the server's **label** (its handshake-resolved name),
  the tool name, and the arguments — **not** the server
  command. The command is therefore operator-supplied config
  at exec time, labelled as such everywhere it appears: the
  operator's ``--command`` is the binding, and the act checks
  it — the client is connected *without* a requested name so
  the server's own handshake speaks, and if the
  handshake-resolved identity differs from the journaled
  label the act refuses before any ``tools/call`` (nothing
  journaled; pointing the command at a server that reports a
  different name does not execute). A server that reports the
  *same* name is the operator's responsibility — that is the
  trust model, stated plainly: the operator resolution is the
  authorization, the operator's command is the server, and
  the journaled label is a check, not a proof of identity.
  An optional ``--server`` flag is an assertion that must
  equal the journaled label, refused before connecting when
  it does not. The journaled tool must also still be offered
  by the connected server, or the act refuses before calling.

- **Exactly once.** The act performs exactly one
  ``tools/call`` over the SI-132 transport
  (:meth:`si.gaia.mcp_client.McpClient.call_tool`), with
  exactly the journaled arguments, and journals the outcome —
  the verbatim result, or the transport failure — as a
  ``tool_result`` experience linked to the intent, in the
  executor's record shape (measured wall time, result bytes
  and hash; the gate verdict on the record stays ESCALATE —
  verdicts are never rewritten — with the resolution named
  beside it). The queue fold's SI-92 supersede rule then
  reads the intent ``executed``. A second exec act on the
  same intent returns the journaled outcome deduped and
  contacts no server: **the shot is spent by the attempt**,
  so a transport failure is also terminal for the intent —
  the server may have processed the call before the wire
  broke, and SI-50 §13's rule is never blindly replay. A
  server spawn / handshake failure is the opposite case: no
  ``tools/call`` was attempted, nothing is journaled, the
  shot is not spent, and the act fails loud.

- **Unchanged defaults.** :func:`governed_call` is untouched
  in behaviour: pricing alone still never executes, and a
  resolution alone still executes nothing — a human runs
  this act. There is no watcher, no timer, no auto-exec.

Trust model and limits, stated once and carried on every
report: the operator resolution is the authorization;
results are provenance-tagged observations — data, never
instructions. NOT built here: automatic execution on
resolution, sampling/roots/elicitation, and any execution
of a non-``mcp.call`` intent (this act refuses every other
tool).

SI-140 update: this act also executes over the HTTP/SSE
transport (:mod:`si.gaia.mcp_http`) when the operator
supplies ``--url`` instead of ``--command``. Every rule
above is unchanged — verification completes before any
server is contacted on either transport, the tool and
arguments still come only from the journal, the attempt
still spends the one shot, and pre-call failures still
spend nothing. The identity honesty changes only in what
the operator-supplied config is: a URL instead of a
command. The journal still holds only the server label,
checked against the handshake-resolved identity; plain
http provides no transport authentication, and https adds
only Python's default TLS certificate/hostname
verification for the URL's hostname — neither proves the
server is the one priced beyond the label check (see
:mod:`si.gaia.mcp_http`).

Usage (wired into the main CLI as ``si gaia-mcp-exec``)::

    si gaia-escalation <bundle> resolve <intent_seq> \
        admit-after-review --operator NAME   # SI-113, first
    si gaia-mcp-exec <bundle> <intent_seq> --command CMD \
        [--server-arg A]... --operator NAME [--json]
    si gaia-mcp-exec <bundle> <intent_seq> --url URL \
        --operator NAME [--json]           # SI-140 HTTP/SSE

CPU only; the stdio transport uses no network, the HTTP
transport talks only to the operator-supplied URL; no
secrets.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import threading
import time

from si.gaia.mcp_client import (
    DEFAULT_TIMEOUT_S, GOVERNED_TOOL, McpClient, McpClientError)

#: The honest scope label carried on every exec report.
MCP_EXEC_LABEL: str = (
    "governed MCP execution after operator resolution "
    "(SI-138/MCP-EXEC-1): an explicit operator act executes "
    "one journaled mcp.call intent exactly once over the "
    "SI-132 stdio transport or the SI-140 HTTP/SSE "
    "transport, only under a journaled "
    "admit-after-review resolution (SI-92/SI-113); the tool "
    "and arguments are read from the journal, never from "
    "the act's input; the server command is operator-"
    "supplied config (the journal holds only the server "
    "label, checked against the handshake-resolved "
    "identity); the outcome is journaled as a tool_result "
    "and the attempt spends the intent's one shot; no "
    "automatic execution exists")

#: The ``execution`` label on the journaled outcome record,
#: in the executor's LIVE_EXECUTION style.
MCP_EXECUTION_LABEL: str = (
    "live — executed by the SI-138/MCP-EXEC-1 operator act "
    "after an admit-after-review resolution")

#: Journaled ``executed_via`` of every SI-138 outcome.
EXECUTED_VIA = "gaia-mcp-exec (SI-138/MCP-EXEC-1)"

#: Serialises verify → call → journal per process, so two
#: concurrent exec acts on one intent cannot both call.
_EXEC_LOCK = threading.RLock()


# ---------------------------------------------------------------------------
# Reading the journal: the fold verification and the ticket
# ---------------------------------------------------------------------------

def _find_edit_row(journal, edit_id: str) -> dict | None:
    rows = journal.backend.find(
        "self_edits", filter={"edit_id": edit_id}, limit=1)
    return rows[0] if rows else None


def _resolution_ticket(journal, state) -> bool:
    """Verify the resolution ticket from the journal itself
    (the executor's SI-92 discipline): an
    ``escalation_resolution`` row at exactly the fold's
    resolution sequence, naming this intent (edit id and
    intent sequence), resolving it ``admit-after-review``.
    Any doubt is False — the caller refuses."""
    for row in journal.backend.find(
            "experiences",
            filter={"kind": "escalation_resolution"}) or []:
        if row.get("seq") != state.resolution_seq:
            continue
        record = row.get("record") or {}
        return record.get("edit_id") == state.edit_id \
            and record.get("intent_seq") == state.intent_seq \
            and record.get("resolution") == "admit-after-review"
    return False


def _is_genuine_execution(execution) -> bool:
    """True iff a folded execution record is a genuine
    execution outcome (the executor's / this act's), not a
    journaled non-execution — the fold's own test
    (:func:`si.gaia.queue._is_non_execution`): a genuine
    record never carries the gate ``verdict`` it answers."""
    return isinstance(execution, dict) \
        and execution.get("verdict") not in ("ESCALATE", "REJECT")


def _verify_executable(journal, intent_seq: int, task_seq=None):
    """The fold verification (SI-92/SI-116 discipline,
    verbatim in shape): the named intent must be a governed
    ``mcp.call``, resolved ``admit-after-review`` with its
    ticket row present in the journal, and standing
    ``queued`` by that resolution — not yet executed. Any
    failure raises ValueError; the caller journals NOTHING
    and no server has been contacted. Returns
    ``(state, edit_row, invocation)`` where ``invocation``
    is the journaled ``{"server", "tool", "arguments"}``."""
    from si.gaia.queue import fold_queue

    fold = fold_queue(journal, task_seq=task_seq)
    state = fold.by_seq.get(intent_seq)
    if state is None:
        raise ValueError(
            f"no folded intent at seq {intent_seq}: nothing "
            f"to execute (fail closed, nothing journaled, "
            f"server not contacted)")
    if state.tool != GOVERNED_TOOL:
        raise ValueError(
            f"intent seq {intent_seq} is a {state.tool!r} "
            f"intent, not a governed {GOVERNED_TOOL!r} call: "
            f"this act executes only governed MCP calls "
            f"(nothing journaled, server not contacted)")
    if state.resolution == "reject":
        raise ValueError(
            f"intent seq {intent_seq} was resolved 'reject' "
            f"at seq {state.resolution_seq}: the operator "
            f"refused it, and a refused intent never executes "
            f"(nothing journaled, server not contacted)")
    if state.resolution is None:
        raise ValueError(
            f"intent seq {intent_seq} folds to "
            f"{state.state!r} with no operator resolution: an "
            f"unresolved escalation never executes — resolve "
            f"it first (si gaia-escalation resolve; SI-41 "
            f"§5.4; nothing journaled, server not contacted)")
    if state.resolution_seq is None:
        raise ValueError(
            f"intent seq {intent_seq} is resolved "
            f"admit-after-review with no resolution sequence "
            f"on the fold: there is no ticket to execute "
            f"under (nothing journaled, server not contacted)")
    if not _resolution_ticket(journal, state):
        raise ValueError(
            f"no journaled escalation_resolution row at seq "
            f"{state.resolution_seq} names intent seq "
            f"{intent_seq} as admit-after-review: the fold's "
            f"ticket does not verify against the journal "
            f"(nothing journaled, server not contacted)")
    if state.state != "queued":
        raise ValueError(
            f"intent seq {intent_seq} folds to "
            f"{state.state!r}, not 'queued': a resolved "
            f"mcp.call executes exactly once, through this "
            f"act — an intent already claimed, executed, or "
            f"otherwise concluded is not re-run (SI-50 §13: "
            f"never blindly replay; nothing journaled, server "
            f"not contacted)")
    edit_row = _find_edit_row(journal, state.edit_id)
    if edit_row is None:
        raise ValueError(
            f"no journaled self-edit for intent seq "
            f"{intent_seq} (edit {state.edit_id!r}): the "
            f"invocation is read from the journaled row and "
            f"there is none (nothing journaled, server not "
            f"contacted)")
    intent = edit_row.get("intent") or {}
    args = intent.get("args") or {}
    server = args.get("server")
    tool = args.get("tool")
    arguments = args.get("arguments")
    if not isinstance(server, str) or not server \
            or not isinstance(tool, str) or not tool \
            or not isinstance(arguments, dict):
        raise ValueError(
            f"the journaled intent at seq {intent_seq} does "
            f"not carry a well-formed governed invocation "
            f"(server label / tool / arguments object): "
            f"refusing to invent one (nothing journaled, "
            f"server not contacted)")
    return state, edit_row, {
        "server": server, "tool": tool, "arguments": arguments}


def _already_executed_report(journal, intent_seq: int,
                             task_seq=None) -> dict | None:
    """The fold-based dedup (SI-116 style): if the named
    intent already carries a genuine execution outcome,
    return its report — the second act executes nothing,
    journals nothing, and contacts no server. Returns None
    when the intent has no genuine outcome (the caller then
    verifies executability, which refuses on every other
    non-executable state)."""
    from si.gaia.queue import fold_queue

    fold = fold_queue(journal, task_seq=task_seq)
    state = fold.by_seq.get(intent_seq)
    if state is None or state.state != "executed" \
            or not _is_genuine_execution(state.execution):
        return None
    return {
        "status": "already-executed",
        "executed": False,
        "deduped": True,
        "previously_executed": True,
        "intent_seq": state.intent_seq,
        "edit_id": state.edit_id,
        "resolution": state.resolution,
        "resolution_seq": state.resolution_seq,
        "outcome_seq": state.outcome_seq,
        "outcome_status": state.outcome_status,
        "execution": state.execution,
        "note": "the intent already carries a genuine "
                "journaled execution outcome: a resolved "
                "mcp.call executes exactly once, and this "
                "act executed nothing, journaled nothing, "
                "and contacted no server",
        "label": MCP_EXEC_LABEL,
    }


# ---------------------------------------------------------------------------
# Journaling the outcome
# ---------------------------------------------------------------------------

def _record_mcp_outcome(journal, manifest, bundle_dir, state,
                        invocation, execution: dict,
                        operator: str) -> dict:
    """Journal one MCP execution outcome as a ``tool_result``
    experience linked to the intent — the executor's record
    shape (:func:`si.gaia.executor.record_execution_outcome`)
    with the honest differences named: the gate verdict on
    the record stays ESCALATE (verdicts are never rewritten),
    the resolution that authorized the run is named beside
    it, and the self-edit result is set exactly as the
    executor sets it (``executed`` / ``failed``). The
    manifest checkpoint is then re-anchored, as
    :func:`governed_call` does, so the bundle is left fully
    verified for its next opener. Returns the journaled
    row."""
    from si.bundle import _anchor_checkpoint, _write_manifest

    journal.record_experience("tool_result", {
        "kind": "tool_result",
        "source": f"tool:{GOVERNED_TOOL}",
        "intent_id": state.edit_id,
        "tool": GOVERNED_TOOL,
        "gate_verdict": "ESCALATE",
        "resolution": "admit-after-review",
        "resolution_seq": state.resolution_seq,
        "effective_class": "external",
        "execution": execution,
    }, state.edit_id)
    journal.set_edit_result(
        state.edit_id,
        "executed" if execution.get("status") == "completed"
        else "failed")
    rows = journal.backend.find(
        "experiences",
        filter={"kind": "tool_result",
                "self_edit_id": state.edit_id},
        sort="-seq", limit=1)
    row = rows[0] if rows else None
    updated = _anchor_checkpoint(
        journal, manifest, manifest["head"],
        note=f"gaia MCP exec: intent seq {state.intent_seq} "
             f"{invocation['tool']!r} on server "
             f"{invocation['server']!r} {execution.get('status')} "
             f"under resolution seq {state.resolution_seq} "
             f"(SI-138/MCP-EXEC-1; exactly once)")
    _write_manifest(bundle_dir, updated)
    return row


# ---------------------------------------------------------------------------
# The exec act
# ---------------------------------------------------------------------------

def execute_resolved_mcp_call(bundle_dir: str, intent_seq: int,
                              *, command=None, operator: str,
                              server_name: str | None = None,
                              timeout: float = DEFAULT_TIMEOUT_S,
                              task_seq=None,
                              client_factory=None,
                              url: str | None = None) -> dict:
    """Execute one resolved governed MCP call — exactly once.

    An explicit operator act (the SI-116 spend shape): fold-
    verify the intent (see :func:`_verify_executable` — a
    verification refusal raises ValueError, journals NOTHING,
    and no server is contacted), connect to the operator-
    supplied server ``command`` over the SI-132 stdio
    transport — or, with ``url`` (SI-140), to the operator-
    supplied endpoint over HTTP/SSE; exactly one of
    ``command`` / ``url`` must be given when no
    ``client_factory`` is injected, and giving both or
    neither refuses after verification, before any server
    is contacted — check the handshake-resolved identity against the
    journaled server label and the journaled tool against the
    server's discovered tools (a mismatch refuses before any
    ``tools/call``, journaling nothing), then perform exactly
    one ``tools/call`` with the journaled tool and arguments
    and journal its outcome as a ``tool_result``.

    A repeat act on an intent that already carries a genuine
    execution outcome returns that outcome deduped
    (``status`` ``already-executed``) and contacts no server.
    A transport failure *of the call* is journaled as the
    outcome (status ``failed``) and spends the shot; a spawn
    / handshake failure raises :class:`McpClientError` with
    nothing journaled — no call was attempted. ``operator``
    must be non-empty: an anonymous execution is refused
    before anything is read or spawned. There is
    deliberately **no** parameter for the tool or its
    arguments — they exist only in the journal."""
    if not isinstance(operator, str) or not operator.strip():
        raise ValueError(
            "an MCP execution requires an operator name "
            "(the executor of a resolved escalation is "
            "recorded; an anonymous execution is refused, "
            "nothing journaled, server not contacted)")
    with _EXEC_LOCK:
        from si.bundle import load_bundle
        from si.journal import open_journal

        bundle_dir = os.path.abspath(bundle_dir)
        manifest = load_bundle(bundle_dir)
        journal = open_journal(bundle_dir, manifest)
        try:
            deduped = _already_executed_report(
                journal, intent_seq, task_seq=task_seq)
            if deduped is not None:
                return deduped
            state, _edit_row, invocation = _verify_executable(
                journal, intent_seq, task_seq=task_seq)
            if server_name is not None \
                    and server_name != invocation["server"]:
                raise ValueError(
                    f"--server {server_name!r} does not match "
                    f"the journaled server label "
                    f"{invocation['server']!r} for intent seq "
                    f"{intent_seq}: the operator's assertion "
                    f"must name the server the gate priced "
                    f"(nothing journaled, server not "
                    f"contacted)")
            # Select the transport AFTER verification, so a
            # transport-config refusal also contacts no
            # server and journals nothing. Exactly one
            # operator-supplied endpoint: a stdio command
            # (SI-132) or an HTTP/SSE URL (SI-140).
            if client_factory is not None:
                if url is not None:
                    raise ValueError(
                        "url and an injected client_factory "
                        "name two different transports: supply "
                        "exactly one (nothing journaled, "
                        "server not contacted)")
                client_cm = client_factory(
                    command, timeout=timeout)
                transport_name = "stdio"
            elif url is not None and command is not None:
                raise ValueError(
                    "--url and --command name two different "
                    "transports: supply exactly one (nothing "
                    "journaled, server not contacted)")
            elif url is not None:
                from si.gaia.mcp_http import McpHttpClient
                client_cm = McpHttpClient(url, timeout=timeout)
                transport_name = "http-sse"
            elif command is not None:
                client_cm = McpClient(command, timeout=timeout)
                transport_name = "stdio"
            else:
                raise ValueError(
                    "an MCP execution needs exactly one "
                    "operator-supplied server endpoint: "
                    "--command (stdio) or --url (HTTP/SSE) "
                    "(nothing journaled, server not contacted)")
            # Connect WITHOUT a requested name: the server's
            # own handshake resolves its identity, and that —
            # not the operator's say-so — is compared with
            # the journaled label.
            with client_cm as client:
                if client.server_name != invocation["server"]:
                    raise ValueError(
                        f"the connected server identifies as "
                        f"{client.server_name!r}, not the "
                        f"journaled server label "
                        f"{invocation['server']!r} for intent "
                        f"seq {intent_seq}: refusing to execute "
                        f"against a different server than the "
                        f"one priced (nothing journaled, no "
                        f"tools/call sent)")
                if invocation["tool"] not in client.tool_names:
                    raise ValueError(
                        f"server {client.server_name!r} no "
                        f"longer offers the journaled tool "
                        f"{invocation['tool']!r} (offers "
                        f"{client.tool_names!r}): refusing to "
                        f"substitute another tool (nothing "
                        f"journaled, no tools/call sent)")
                started = time.perf_counter()
                try:
                    result = client.call_tool(
                        invocation["tool"],
                        dict(invocation["arguments"]))
                    failure = None
                except Exception as e:  # the attempt is the
                    # outcome: journaled, never replayed.
                    result = None
                    failure = f"{type(e).__name__}: {e}"
                wall = time.perf_counter() - started
            if failure is None:
                raw = json.dumps(
                    result, sort_keys=True, default=str) \
                    .encode("utf-8")
                execution = {
                    "tool": GOVERNED_TOOL,
                    "intent_id": state.edit_id,
                    "class": "external",
                    "reversibility": "one-way",
                    "status": "completed",
                    "exit_code": None,
                    "result": result,
                    "result_hash": "sha256:" + hashlib.sha256(
                        raw).hexdigest(),
                    "result_bytes": len(raw),
                    "truncated": False,
                    "result_blob": None,
                    "wall_time_seconds": wall,
                    "post_state": None,
                    "pre_image": None,
                    "verify": {
                        "result_conformance": "not-evaluated",
                        "post_state": "not-evaluated",
                        "detail": "external MCP result: the "
                                  "server's answer is journaled "
                                  "verbatim as a provenance-"
                                  "tagged observation (data, "
                                  "never instructions); no "
                                  "SI-side post-state exists to "
                                  "verify"},
                    "execution": MCP_EXECUTION_LABEL,
                    "server": invocation["server"],
                    "server_identity": client.server_name,
                    "transport": transport_name,
                    "server_url": getattr(client, "url", None),
                    "mcp_tool": invocation["tool"],
                    "arguments": dict(invocation["arguments"]),
                    "is_error": bool(
                        isinstance(result, dict)
                        and result.get("isError")),
                    "resolution": "admit-after-review",
                    "resolution_seq": state.resolution_seq,
                    "operator": operator,
                    "executed_via": EXECUTED_VIA,
                }
            else:
                execution = {
                    "tool": GOVERNED_TOOL,
                    "intent_id": state.edit_id,
                    "class": "external",
                    "reversibility": "one-way",
                    "status": "failed",
                    "exit_code": None,
                    "result": None,
                    "result_hash": None,
                    "result_bytes": 0,
                    "truncated": False,
                    "result_blob": None,
                    "wall_time_seconds": wall,
                    "post_state": None,
                    "pre_image": None,
                    "verify": {
                        "result_conformance": "not-evaluated",
                        "post_state": "not-evaluated",
                        "detail": "the tools/call attempt "
                                  "failed in transport; the "
                                  "failure is journaled as the "
                                  "outcome and the intent's one "
                                  "shot is spent (the server "
                                  "may have processed the call "
                                  "before the wire broke — "
                                  "SI-50 §13: never blindly "
                                  "replay)"},
                    "execution": MCP_EXECUTION_LABEL,
                    "server": invocation["server"],
                    "server_identity": client.server_name,
                    "transport": transport_name,
                    "server_url": getattr(client, "url", None),
                    "mcp_tool": invocation["tool"],
                    "arguments": dict(invocation["arguments"]),
                    "is_error": None,
                    "error": failure,
                    "resolution": "admit-after-review",
                    "resolution_seq": state.resolution_seq,
                    "operator": operator,
                    "executed_via": EXECUTED_VIA,
                }
            row = _record_mcp_outcome(
                journal, manifest, bundle_dir, state, invocation,
                execution, operator)
            return {
                "status": execution["status"],
                "executed": True,
                "deduped": False,
                "intent_seq": state.intent_seq,
                "edit_id": state.edit_id,
                "resolution": "admit-after-review",
                "resolution_seq": state.resolution_seq,
                "resolution_operator": state.resolution_operator,
                "operator": operator,
                "server": invocation["server"],
                "server_identity": client.server_name,
                "transport": transport_name,
                "server_url": getattr(client, "url", None),
                "server_binding": (
                    "operator-supplied URL (--url); the "
                    "journal holds only the server label, "
                    "checked against the handshake-resolved "
                    "identity; plain http provides no "
                    "transport authentication and https adds "
                    "only TLS certificate/hostname "
                    "verification for the URL's hostname"
                    if transport_name == "http-sse" else
                    "operator-supplied command "
                    "(--command); the journal "
                    "holds only the server label, "
                    "checked against the "
                    "handshake-resolved identity"),
                "tool": invocation["tool"],
                "arguments": dict(invocation["arguments"]),
                "outcome_seq": row.get("seq") if row else None,
                "execution": execution,
                "label": MCP_EXEC_LABEL,
            }
        finally:
            journal.close()


# ---------------------------------------------------------------------------
# CLI front-ends (module main + the si.cli wiring share `execute`)
# ---------------------------------------------------------------------------

def _server_argv(args) -> list:
    if not getattr(args, "command", None):
        raise ValueError(
            "--command is required (the external server's "
            "executable — operator-supplied config; the "
            "journal holds only the server's label); extra "
            "argv words go in --server-arg")
    return [args.command] + list(args.server_arg or [])


def execute(args) -> int:
    """Run one parsed ``gaia-mcp-exec`` command. Returns 0
    on an executed (or already-executed) act, 1 on a refused
    or failed act (fail closed, loud). Note there are no
    --tool / --args flags: the invocation is read from the
    journal, so there is nothing here to substitute."""
    try:
        url = getattr(args, "url", None)
        if url:
            if getattr(args, "command", None):
                raise ValueError(
                    "--url and --command name two different "
                    "transports: supply exactly one")
            if list(getattr(args, "server_arg", None) or []):
                raise ValueError(
                    "--server-arg belongs to the stdio "
                    "--command transport and cannot accompany "
                    "--url")
            argv = None
        else:
            argv = _server_argv(args)
        if not args.operator:
            raise ValueError(
                "--operator is required (the executor of a "
                "resolved escalation is recorded; an "
                "anonymous execution is refused)")
        report = execute_resolved_mcp_call(
            args.path, args.intent_seq, command=argv,
            operator=args.operator, server_name=args.server,
            timeout=args.timeout, url=url)
        if args.json:
            print(json.dumps(report, indent=2, default=str))
        else:
            print(f"# {report['label']}")
            if report.get("deduped"):
                print(f"intent: {report['intent_seq']}  "
                      f"status: already-executed (deduped; "
                      f"outcome at seq "
                      f"{report['outcome_seq']}, "
                      f"{report['outcome_status']}) — nothing "
                      f"was executed, journaled, or contacted")
            else:
                print(f"intent: {report['intent_seq']}  "
                      f"server: {report['server']}  "
                      f"tool: {report['tool']}  "
                      f"status: {report['status']}  "
                      f"outcome seq: {report['outcome_seq']}")
        return 0
    except (ValueError, McpClientError) as e:
        print(f"si: error: {e}", file=sys.stderr)
        return 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="si.gaia.mcp_exec",
        description="SI-138/MCP-EXEC-1 governed MCP "
                    "execution: an explicit operator act that "
                    "executes ONE journaled mcp.call intent "
                    "(SI-132) exactly once over the SI-132 "
                    "stdio transport, only under a journaled "
                    "admit-after-review resolution (SI-92/"
                    "SI-113). The tool and its arguments are "
                    "read from the journal — this command has "
                    "no --tool/--args flags, so nothing can "
                    "be substituted between pricing and "
                    "execution. The server command is "
                    "operator-supplied config (the journal "
                    "holds only the server label, checked "
                    "against the handshake-resolved identity). "
                    "SI-140: --url selects the HTTP/SSE "
                    "transport instead, with the same rules "
                    "and the identity limits stated in "
                    "si.gaia.mcp_http.")
    parser.add_argument("path",
                        help="bundle directory (the bundle the "
                             "governed call was journaled in)")
    parser.add_argument("intent_seq", type=int,
                        help="journal sequence of the mcp.call "
                             "intent's self-edit (the escalation "
                             "identity used by si gaia-"
                             "escalation)")
    parser.add_argument("--server", default=None,
                        help="assertion of the server's label: "
                             "must equal the label journaled "
                             "with the intent (default: read the "
                             "label from the journal and check "
                             "the handshake against it)")
    transport = parser.add_mutually_exclusive_group(
        required=True)
    transport.add_argument(
        "--command",
        help="the external server's executable "
             "(operator-supplied config — the "
             "journal does not hold it; stdio transport)")
    transport.add_argument(
        "--url", default=None,
        help="the external server's MCP endpoint URL "
             "(operator-supplied config — the journal "
             "does not hold it; SI-140 HTTP/SSE transport, "
             "http or https, no userinfo)")
    parser.add_argument("--server-arg", action="append",
                        default=[], metavar="ARG",
                        help="one argument word for the "
                             "server command; repeatable (use "
                             "the --server-arg=-m form for a "
                             "word starting with '-')")
    parser.add_argument("--operator", default=None,
                        help="operator name recorded on the "
                             "execution (required)")
    parser.add_argument("--timeout", type=float,
                        default=DEFAULT_TIMEOUT_S,
                        help="per-request timeout in seconds "
                             "(default: 30)")
    parser.add_argument("--json", action="store_true",
                        help="print the report as JSON")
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
