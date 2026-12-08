"""Gaia MCP-RESOURCES-1: governed MCP resource execution
after operator escalation resolution (SI-157) — the
execution step for the governed resource-read proposals
SI-157's client journals (:func:`si.gaia.mcp_client.governed_read_resource`).

This is SI-138's act (:mod:`si.gaia.mcp_exec`), rule for
rule, for resources instead of tool calls. The mapping is
exact, and this module reuses SI-138's verification
machinery (the resolution-ticket check, the genuine-
execution test, the per-process exec lock) rather than
re-implementing it:

- **The act** — :func:`execute_resolved_mcp_resource_read`,
  driven from the CLI as ``si gaia-mcp-exec-resource`` (the
  sibling of SI-138's ``si gaia-mcp-exec``: same server-
  config flags, same surface family). Given a bundle and
  the intent sequence of a governed ``mcp.read_resource``
  that priced ESCALATE, the act folds the journal and
  executes **only if** a journaled ``admit-after-review``
  resolution for that escalation exists — the resolution
  row itself verified at its journaled sequence, naming
  this intent. No resolution → refusal; a ``reject``
  resolution → refusal, forever. Every verification refusal
  raises ValueError, journals NOTHING, and the MCP server
  is **never contacted** — verification completes before
  any server process is spawned.

- **Journaled-args discipline.** The resource URI is read
  from the journaled intent, never from the exec act's
  input: the CLI has no ``--uri`` flag at all, so there is
  nothing to substitute between pricing and execution. The
  server *label* also comes from the journaled intent.

- **Server identity — the honest binding.** Exactly
  SI-138's: the journal holds only the server's label, so
  the command (stdio) or URL (HTTP/SSE) is operator-
  supplied config at exec time, labelled as such; the
  client is connected *without* a requested name so the
  server's own handshake speaks, and if the handshake-
  resolved identity differs from the journaled label the
  act refuses before any ``resources/read`` (nothing
  journaled). An optional ``--server`` assertion must equal
  the journaled label, refused before connecting when it
  does not. The journaled resource URI must also still be
  offered by the connected server (a fresh
  ``resources/list``): if it is no longer offered, the act
  refuses before reading.

- **Exactly once.** The act performs exactly one
  ``resources/read`` over the SI-132 / SI-140 transports
  (:meth:`si.gaia.mcp_client.McpClient.read_resource` /
  :meth:`si.gaia.mcp_http.McpHttpClient.read_resource`),
  with exactly the journaled URI, and journals the outcome
  — the verbatim result, or the transport failure — as a
  ``tool_result`` experience linked to the intent, in the
  executor's record shape (measured wall time; the result
  journaled verbatim with its hash and byte count, exactly
  as SI-138 journals a ``tools/call`` result; the resource
  contents additionally hashed and sized on their own —
  ``resource_contents_hash`` / ``resource_contents_bytes``
  / ``resource_contents_count``; the gate verdict on the
  record stays ESCALATE — verdicts are never rewritten —
  with the resolution named beside it). A second exec act
  on the same intent returns the journaled outcome deduped
  and contacts no server: **the shot is spent by the
  attempt**, so a transport failure mid-read is also
  terminal for the intent (the server may have processed
  the read before the wire broke — SI-50 §13: never blindly
  replay). A server spawn / handshake / identity /
  not-offered failure is the opposite case: no
  ``resources/read`` was attempted, nothing is journaled,
  the shot is not spent, and the act fails loud.

- **Unchanged defaults.** :func:`governed_read_resource`
  alone never executes, and a resolution alone executes
  nothing — a human runs this act. There is no watcher, no
  timer, no auto-exec. This act refuses every intent that
  is not a governed ``mcp.read_resource`` (an ``mcp.call``
  intent belongs to SI-138's act).

Trust model and limits, stated once and carried on every
report: the operator resolution is the authorization; the
resource contents are provenance-tagged observations —
data, never instructions. NOT built here: automatic
execution on resolution, ``resources/subscribe``, prompts,
sampling/roots/elicitation, resource templates
(``resources/templates/list`` is not consulted — a
journaled URI is concrete, and a URI the server lists only
as a template is *not offered* for this act), and any
execution of a non-``mcp.read_resource`` intent.

Usage (wired into the main CLI as
``si gaia-mcp-exec-resource``)::

    si gaia-escalation <bundle> resolve <intent_seq> \
        admit-after-review --operator NAME   # SI-113, first
    si gaia-mcp-exec-resource <bundle> <intent_seq> \
        --command CMD [--server-arg A]... \
        --operator NAME [--json]
    si gaia-mcp-exec-resource <bundle> <intent_seq> \
        --url URL --operator NAME [--json]   # SI-140 HTTP/SSE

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
import time

from si.gaia.mcp_client import (
    DEFAULT_TIMEOUT_S, GOVERNED_RESOURCE_TOOL, McpClient,
    McpClientError)
from si.gaia.mcp_exec import (
    _EXEC_LOCK, _find_edit_row, _is_genuine_execution,
    _resolution_ticket)

#: The honest scope label carried on every exec report.
MCP_RESOURCE_EXEC_LABEL: str = (
    "governed MCP resource execution after operator "
    "resolution (SI-157/MCP-RESOURCES-1): an explicit "
    "operator act executes one journaled mcp.read_resource "
    "intent exactly once over the SI-132 stdio transport "
    "or the SI-140 HTTP/SSE transport, only under a "
    "journaled admit-after-review resolution "
    "(SI-92/SI-113); the resource URI is read from the "
    "journal, never from the act's input; the server "
    "command is operator-supplied config (the journal "
    "holds only the server label, checked against the "
    "handshake-resolved identity); the outcome is "
    "journaled as a tool_result and the attempt spends "
    "the intent's one shot; no automatic execution exists")

#: The ``execution`` label on the journaled outcome record,
#: in the executor's LIVE_EXECUTION style.
MCP_RESOURCE_EXECUTION_LABEL: str = (
    "live — executed by the SI-157/MCP-RESOURCES-1 "
    "operator act after an admit-after-review resolution")

#: Journaled ``executed_via`` of every SI-157 outcome.
EXECUTED_VIA = "gaia-mcp-exec-resource (SI-157/MCP-RESOURCES-1)"


# ---------------------------------------------------------------------------
# Reading the journal: the fold verification (SI-138's shape)
# ---------------------------------------------------------------------------

def _verify_executable_resource(journal, intent_seq: int,
                                task_seq=None):
    """SI-138's fold verification, for an
    ``mcp.read_resource`` intent: the named intent must be
    a governed resource read, resolved
    ``admit-after-review`` with its ticket row present in
    the journal, and standing ``queued`` by that resolution
    — not yet executed. Any failure raises ValueError; the
    caller journals NOTHING and no server has been
    contacted. Returns ``(state, edit_row, invocation)``
    where ``invocation`` is the journaled
    ``{"server", "uri"}``."""
    from si.gaia.queue import fold_queue

    fold = fold_queue(journal, task_seq=task_seq)
    state = fold.by_seq.get(intent_seq)
    if state is None:
        raise ValueError(
            f"no folded intent at seq {intent_seq}: nothing "
            f"to execute (fail closed, nothing journaled, "
            f"server not contacted)")
    if state.tool != GOVERNED_RESOURCE_TOOL:
        raise ValueError(
            f"intent seq {intent_seq} is a {state.tool!r} "
            f"intent, not a governed "
            f"{GOVERNED_RESOURCE_TOOL!r} read: this act "
            f"executes only governed MCP resource reads "
            f"(nothing journaled, server not contacted)")
    if state.resolution == "reject":
        raise ValueError(
            f"intent seq {intent_seq} was resolved 'reject' "
            f"at seq {state.resolution_seq}: the operator "
            f"refused it, and a refused intent never "
            f"executes (nothing journaled, server not "
            f"contacted)")
    if state.resolution is None:
        raise ValueError(
            f"intent seq {intent_seq} folds to "
            f"{state.state!r} with no operator resolution: "
            f"an unresolved escalation never executes — "
            f"resolve it first (si gaia-escalation resolve; "
            f"SI-41 §5.4; nothing journaled, server not "
            f"contacted)")
    if state.resolution_seq is None:
        raise ValueError(
            f"intent seq {intent_seq} is resolved "
            f"admit-after-review with no resolution sequence "
            f"on the fold: there is no ticket to execute "
            f"under (nothing journaled, server not "
            f"contacted)")
    if not _resolution_ticket(journal, state):
        raise ValueError(
            f"no journaled escalation_resolution row at seq "
            f"{state.resolution_seq} names intent seq "
            f"{intent_seq} as admit-after-review: the "
            f"fold's ticket does not verify against the "
            f"journal (nothing journaled, server not "
            f"contacted)")
    if state.state != "queued":
        raise ValueError(
            f"intent seq {intent_seq} folds to "
            f"{state.state!r}, not 'queued': a resolved "
            f"mcp.read_resource executes exactly once, "
            f"through this act — an intent already claimed, "
            f"executed, or otherwise concluded is not re-run "
            f"(SI-50 §13: never blindly replay; nothing "
            f"journaled, server not contacted)")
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
    uri = args.get("uri")
    if not isinstance(server, str) or not server \
            or not isinstance(uri, str) or not uri:
        raise ValueError(
            f"the journaled intent at seq {intent_seq} does "
            f"not carry a well-formed governed resource "
            f"read (server label / resource URI): refusing "
            f"to invent one (nothing journaled, server not "
            f"contacted)")
    return state, edit_row, {"server": server, "uri": uri}


def _already_executed_resource_report(journal,
                                      intent_seq: int,
                                      task_seq=None
                                      ) -> dict | None:
    """The fold-based dedup (SI-138's shape): if the named
    ``mcp.read_resource`` intent already carries a genuine
    execution outcome, return its report — the second act
    executes nothing, journals nothing, and contacts no
    server. Returns None when the intent has no genuine
    outcome (the caller then verifies executability, which
    refuses on every other non-executable state — including
    an executed intent of any other tool, which is not this
    act's to dedup)."""
    from si.gaia.queue import fold_queue

    fold = fold_queue(journal, task_seq=task_seq)
    state = fold.by_seq.get(intent_seq)
    if state is None or state.tool != GOVERNED_RESOURCE_TOOL \
            or state.state != "executed" \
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
                "mcp.read_resource executes exactly once, "
                "and this act executed nothing, journaled "
                "nothing, and contacted no server",
        "label": MCP_RESOURCE_EXEC_LABEL,
    }


# ---------------------------------------------------------------------------
# Journaling the outcome
# ---------------------------------------------------------------------------

def _contents_measures(result) -> tuple:
    """(contents, contents_hash, contents_bytes,
    contents_count) for a ``resources/read`` result: the
    contents list hashed and sized on its own, in the same
    canonical-JSON measure SI-138 takes of a whole result.
    A result without a contents list measures as
    (None, None, 0, None) — stated, never invented."""
    contents = result.get("contents") \
        if isinstance(result, dict) else None
    if not isinstance(contents, list):
        return None, None, 0, None
    raw = json.dumps(contents, sort_keys=True, default=str) \
        .encode("utf-8")
    return contents, "sha256:" + hashlib.sha256(
        raw).hexdigest(), len(raw), len(contents)


def _record_mcp_resource_outcome(journal, manifest,
                                 bundle_dir, state, invocation,
                                 execution: dict,
                                 operator: str) -> dict:
    """Journal one MCP resource-read outcome as a
    ``tool_result`` experience linked to the intent — the
    executor's record shape, exactly as SI-138's
    ``_record_mcp_outcome``: the gate verdict on the record
    stays ESCALATE (verdicts are never rewritten), the
    resolution that authorized the run is named beside it,
    and the self-edit result is set ``executed`` /
    ``failed``. The manifest checkpoint is then
    re-anchored, so the bundle is left fully verified for
    its next opener. Returns the journaled row."""
    from si.bundle import _anchor_checkpoint, _write_manifest

    journal.record_experience("tool_result", {
        "kind": "tool_result",
        "source": f"tool:{GOVERNED_RESOURCE_TOOL}",
        "intent_id": state.edit_id,
        "tool": GOVERNED_RESOURCE_TOOL,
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
        note=f"gaia MCP resource exec: intent seq "
             f"{state.intent_seq} read "
             f"{invocation['uri']!r} on server "
             f"{invocation['server']!r} "
             f"{execution.get('status')} under resolution "
             f"seq {state.resolution_seq} "
             f"(SI-157/MCP-RESOURCES-1; exactly once)")
    _write_manifest(bundle_dir, updated)
    return row


# ---------------------------------------------------------------------------
# The exec act
# ---------------------------------------------------------------------------

def execute_resolved_mcp_resource_read(
        bundle_dir: str, intent_seq: int, *,
        command=None, operator: str,
        server_name: str | None = None,
        timeout: float = DEFAULT_TIMEOUT_S,
        task_seq=None, client_factory=None,
        url: str | None = None) -> dict:
    """Execute one resolved governed MCP resource read —
    exactly once. SI-138's act, for resources.

    An explicit operator act: fold-verify the intent (see
    :func:`_verify_executable_resource` — a verification
    refusal raises ValueError, journals NOTHING, and no
    server is contacted), connect to the operator-supplied
    server ``command`` over the SI-132 stdio transport —
    or, with ``url``, to the operator-supplied endpoint
    over SI-140 HTTP/SSE; exactly one of ``command`` /
    ``url`` must be given when no ``client_factory`` is
    injected, and giving both or neither refuses after
    verification, before any server is contacted — check
    the handshake-resolved identity against the journaled
    server label and the journaled URI against the server's
    freshly listed resources (a mismatch or a no-longer-
    offered URI refuses before any ``resources/read``,
    journaling nothing), then perform exactly one
    ``resources/read`` with the journaled URI and journal
    its outcome as a ``tool_result``.

    A repeat act on an intent that already carries a
    genuine execution outcome returns that outcome deduped
    (``status`` ``already-executed``) and contacts no
    server. A transport failure *of the read* is journaled
    as the outcome (status ``failed``) and spends the shot;
    a spawn / handshake / identity / not-offered failure
    raises with nothing journaled — no read was attempted.
    ``operator`` must be non-empty: an anonymous execution
    is refused before anything is read or spawned. There is
    deliberately **no** parameter for the URI — it exists
    only in the journal."""
    if not isinstance(operator, str) or not operator.strip():
        raise ValueError(
            "an MCP resource execution requires an operator "
            "name (the executor of a resolved escalation is "
            "recorded; an anonymous execution is refused, "
            "nothing journaled, server not contacted)")
    with _EXEC_LOCK:
        from si.bundle import load_bundle
        from si.journal import open_journal

        bundle_dir = os.path.abspath(bundle_dir)
        manifest = load_bundle(bundle_dir)
        journal = open_journal(bundle_dir, manifest)
        try:
            deduped = _already_executed_resource_report(
                journal, intent_seq, task_seq=task_seq)
            if deduped is not None:
                return deduped
            state, _edit_row, invocation = \
                _verify_executable_resource(
                    journal, intent_seq, task_seq=task_seq)
            if server_name is not None \
                    and server_name != invocation["server"]:
                raise ValueError(
                    f"--server {server_name!r} does not "
                    f"match the journaled server label "
                    f"{invocation['server']!r} for intent "
                    f"seq {intent_seq}: the operator's "
                    f"assertion must name the server the "
                    f"gate priced (nothing journaled, server "
                    f"not contacted)")
            # Select the transport AFTER verification
            # (SI-138's shape): exactly one operator-supplied
            # endpoint — a stdio command (SI-132) or an
            # HTTP/SSE URL (SI-140).
            if client_factory is not None:
                if url is not None:
                    raise ValueError(
                        "url and an injected client_factory "
                        "name two different transports: "
                        "supply exactly one (nothing "
                        "journaled, server not contacted)")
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
                    "an MCP resource execution needs exactly "
                    "one operator-supplied server endpoint: "
                    "--command (stdio) or --url (HTTP/SSE) "
                    "(nothing journaled, server not "
                    "contacted)")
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
                        f"seq {intent_seq}: refusing to "
                        f"execute against a different server "
                        f"than the one priced (nothing "
                        f"journaled, no resources/read sent)")
                offered = client.list_resources()
                offered_uris = [
                    resource.get("uri") for resource in offered
                    if isinstance(resource, dict)
                    and isinstance(resource.get("uri"), str)]
                if invocation["uri"] not in offered_uris:
                    raise ValueError(
                        f"server {client.server_name!r} no "
                        f"longer offers the journaled "
                        f"resource {invocation['uri']!r} "
                        f"(offers {offered_uris!r}): "
                        f"refusing to substitute another "
                        f"resource (nothing journaled, no "
                        f"resources/read sent)")
                started = time.perf_counter()
                try:
                    result = client.read_resource(
                        invocation["uri"])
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
                _contents, contents_hash, contents_bytes, \
                    contents_count = _contents_measures(result)
                execution = {
                    "tool": GOVERNED_RESOURCE_TOOL,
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
                    "resource_contents_hash": contents_hash,
                    "resource_contents_bytes": contents_bytes,
                    "resource_contents_count": contents_count,
                    "wall_time_seconds": wall,
                    "post_state": None,
                    "pre_image": None,
                    "verify": {
                        "result_conformance": "not-evaluated",
                        "post_state": "not-evaluated",
                        "detail": "external MCP resource "
                                  "contents: the server's "
                                  "answer is journaled "
                                  "verbatim as a provenance-"
                                  "tagged observation (data, "
                                  "never instructions); no "
                                  "SI-side post-state exists "
                                  "to verify"},
                    "execution": MCP_RESOURCE_EXECUTION_LABEL,
                    "server": invocation["server"],
                    "server_identity": client.server_name,
                    "transport": transport_name,
                    "server_url": getattr(client, "url", None),
                    "resource_uri": invocation["uri"],
                    "resolution": "admit-after-review",
                    "resolution_seq": state.resolution_seq,
                    "operator": operator,
                    "executed_via": EXECUTED_VIA,
                }
            else:
                execution = {
                    "tool": GOVERNED_RESOURCE_TOOL,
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
                    "resource_contents_hash": None,
                    "resource_contents_bytes": 0,
                    "resource_contents_count": None,
                    "wall_time_seconds": wall,
                    "post_state": None,
                    "pre_image": None,
                    "verify": {
                        "result_conformance": "not-evaluated",
                        "post_state": "not-evaluated",
                        "detail": "the resources/read "
                                  "attempt failed in "
                                  "transport; the failure "
                                  "is journaled as the "
                                  "outcome and the intent's "
                                  "one shot is spent (the "
                                  "server may have "
                                  "processed the read before "
                                  "the wire broke — SI-50 "
                                  "§13: never blindly "
                                  "replay)"},
                    "execution": MCP_RESOURCE_EXECUTION_LABEL,
                    "server": invocation["server"],
                    "server_identity": client.server_name,
                    "transport": transport_name,
                    "server_url": getattr(client, "url", None),
                    "resource_uri": invocation["uri"],
                    "error": failure,
                    "resolution": "admit-after-review",
                    "resolution_seq": state.resolution_seq,
                    "operator": operator,
                    "executed_via": EXECUTED_VIA,
                }
            row = _record_mcp_resource_outcome(
                journal, manifest, bundle_dir, state,
                invocation, execution, operator)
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
                "uri": invocation["uri"],
                "outcome_seq": row.get("seq") if row else None,
                "execution": execution,
                "label": MCP_RESOURCE_EXEC_LABEL,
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
    """Run one parsed ``gaia-mcp-exec-resource`` command.
    Returns 0 on an executed (or already-executed) act, 1
    on a refused or failed act (fail closed, loud). Note
    there is no --uri flag: the resource URI is read from
    the journal, so there is nothing here to substitute."""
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
        report = execute_resolved_mcp_resource_read(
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
                      f"was executed, journaled, or "
                      f"contacted")
            else:
                print(f"intent: {report['intent_seq']}  "
                      f"server: {report['server']}  "
                      f"uri: {report['uri']}  "
                      f"status: {report['status']}  "
                      f"outcome seq: {report['outcome_seq']}")
        return 0
    except (ValueError, McpClientError) as e:
        print(f"si: error: {e}", file=sys.stderr)
        return 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="si.gaia.mcp_resource_exec",
        description="SI-157/MCP-RESOURCES-1 governed MCP "
                    "resource execution: an explicit operator "
                    "act that executes ONE journaled "
                    "mcp.read_resource intent (SI-157) "
                    "exactly once over the SI-132 stdio "
                    "transport or the SI-140 HTTP/SSE "
                    "transport, only under a journaled "
                    "admit-after-review resolution (SI-92/"
                    "SI-113). The resource URI is read from "
                    "the journal — this command has no --uri "
                    "flag, so nothing can be substituted "
                    "between pricing and execution. The "
                    "server command is operator-supplied "
                    "config (the journal holds only the "
                    "server label, checked against the "
                    "handshake-resolved identity).")
    parser.add_argument("path",
                        help="bundle directory (the bundle the "
                             "governed resource read was "
                             "journaled in)")
    parser.add_argument("intent_seq", type=int,
                        help="journal sequence of the "
                             "mcp.read_resource intent's "
                             "self-edit (the escalation "
                             "identity used by si "
                             "gaia-escalation)")
    parser.add_argument("--server", default=None,
                        help="assertion of the server's "
                             "label: must equal the label "
                             "journaled with the intent "
                             "(default: read the label from "
                             "the journal and check the "
                             "handshake against it)")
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
