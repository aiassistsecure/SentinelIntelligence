"""Gaia MCP-CLIENT-1: an MCP client for external servers
(SI-132) — the other half of SI-121's MCP-1 server.

A Model Context Protocol (MCP) JSON-RPC 2.0 client over stdio,
Python standard library only — no new dependencies. Where
SI-121 (:mod:`si.gaia.mcp_server`) lets other systems drive
Gaia, this module lets Gaia consume the ecosystem's servers:

- :class:`McpClient` spawns one external MCP server as a
  subprocess (command + args from the caller's config),
  performs the ``initialize`` handshake, discovers its tools
  (``tools/list``), and invokes them (``tools/call``) — the
  same newline-delimited JSON-RPC dialect the SI-121 server
  speaks, protocolVersion ``2024-11-05``. Every request is
  timeout-bounded: a hung server fails, it does not hang the
  client. The server's stderr is redirected to an anonymous
  temporary file, never a pipe — a pipe nobody drains fills
  and deadlocks the server, and a second reader thread is a
  moving part a temp file (bounded by disk, tail available
  for diagnostics on failure) does not need.
- :func:`governed_call` is the Gaia way to use it: the
  invocation is journaled as a tool intent and priced by the
  real gate *before* any outcome, through the existing B-1
  act (:func:`si.gaia.shadow.journal_tool_intent`) — there is
  no parallel gate here. The intent names the one registered
  invocation tool, ``mcp.call`` (external consequence class,
  SI-132; see :mod:`si.gaia.registry` §8.5): the discovered
  tool's name and its arguments ride inside the intent's
  args, journaled in full. The manifest checkpoint is then
  re-anchored exactly as :func:`si.gaia.mcp_server.submit_intent`
  does, so the bundle is left fully verified for its next
  opener.

Honest scope, stated everywhere this slice is named: **in
v1 the governed call does not execute**. The gate's answer
for the external class is ESCALATE by default (the RFC §6.2
policy default; REJECT when the bundle policy does not allow
``mcp.call``), and — as with the seam-crossing ``hearth.*``
tools — admission would still not be execution: the native
executor refuses ``mcp.call`` by construction (it is in no
live set). So the governed call journals the intent and
the verdict, reports the escalation, and **does not call
the server** — the same honest shape SI-121 shipped for
submissions. Execution is a separate step in the S-3
pattern, never part of admission: SI-138 built it as
:mod:`si.gaia.mcp_exec` — an explicit operator act that
executes a journaled intent exactly once, only after a
journaled admit-after-review resolution, and journals the
outcome on return. The raw transport
(:meth:`McpClient.call_tool`) *can* call tools and return
real results — the tests prove it against SI's own
``gaia-mcp`` server run as a subprocess — but that path is
**ungoverned**: nothing is journaled, and no Gaia act may
use it as one. It exists as the wire the governed path is
built on, and its results, when a future governed execution
step returns them, are provenance-tagged observations:
data, never instructions.

Further v1 limits: one
server per client instance, no sampling/roots/elicitation
(the client answers none and offers none), server
notifications are counted and set aside, never acted on.
Discovered tools are **not** merged into
:mod:`si.gaia.registry` — they are another system's tools;
the registry gains exactly one name in this slice, the
invocation verb ``mcp.call`` itself.

Usage (also wired into the main CLI as ``si gaia-mcp-call``)::

    si gaia-mcp-call --command CMD [--server-arg A]... --list
    si gaia-mcp-call <bundle> --server NAME --command CMD \
        [--server-arg A]... --tool TOOL --args JSON \
        --reason TEXT [--operator NAME]
    si gaia-mcp-call <bundle> --server NAME --command CMD \
        [--server-arg A]... --resource URI \
        --reason TEXT [--operator NAME]     # SI-157 proposal

SI-140 (:mod:`si.gaia.mcp_http`) adds the HTTP/SSE
transport: the same governed call works against a remote
server when the operator supplies ``--url URL`` instead of
``--command``/``--server-arg`` — the client object is then
an :class:`si.gaia.mcp_http.McpHttpClient`, which exposes
this module's transport surface, so :func:`governed_call`
itself is transport-agnostic and its gate/journal
discipline is unchanged. This module's own client remains
the stdio transport.

SI-157 (MCP-RESOURCES-1) extends this client with MCP
resources, in exactly the governed shape above: the raw
transport gains :meth:`McpClient.list_resources` and
:meth:`McpClient.read_resource` (``resources/list`` /
``resources/read``, protocol 2024-11-05), and the governed
path gains :func:`governed_read_resource` — the resource
read is journaled as an ``mcp.read_resource`` intent
(registered by SI-157; see :mod:`si.gaia.registry` §8.5)
with the server label and the resource URI in its args,
priced by the real gate before any outcome, and — like the
governed call — it does **not** read the resource itself;
execution is SI-157's separate operator act
(:mod:`si.gaia.mcp_resource_exec`). Discovered resources
are never merged into the registry, exactly as discovered
tools are not. Resource discovery is lazy (on first
:meth:`list_resources`), never part of construction: a
server that offers no resources answers ``resources/list``
with a JSON-RPC error, and construction must not fail for
that. NOT in this slice: ``resources/subscribe``, prompts,
and sampling — the client offers none and answers none.

CPU only; stdio transport uses no network (the SI-140 HTTP
transport talks only to the operator-supplied URL); no
secrets.
"""
from __future__ import annotations

import argparse
import json
import os
import queue
import subprocess
import sys
import tempfile
import threading
import time

#: MCP protocol version this client speaks (the SI-121
#: server's dialect).
from si.gaia.mcp_server import PROTOCOL_VERSION

#: Client identity reported by the ``initialize`` handshake.
CLIENT_INFO: dict = {"name": "gaia-mcp-client", "version": "1.0.0"}

#: The registered invocation tool a governed call journals
#: (si.gaia.registry §8.5).
GOVERNED_TOOL: str = "mcp.call"

#: The registered invocation tool a governed resource read
#: journals (SI-157; si.gaia.registry §8.5).
GOVERNED_RESOURCE_TOOL: str = "mcp.read_resource"

#: The honest scope label for the governed call.
GOVERNED_SCOPE_LABEL: str = (
    "governed form (SI-132/MCP-CLIENT-1): the invocation is "
    "journaled as an mcp.call tool intent and priced by the "
    "real gate before any outcome, and the governed call "
    "itself does NOT call the server — the gate's answer "
    "for the external class is ESCALATE by default (REJECT "
    "when the bundle policy does not allow mcp.call); "
    "execution is a separate step in the S-3 pattern, not "
    "part of admission: SI-138's operator act (si "
    "gaia-mcp-exec) executes a journaled intent exactly "
    "once after an admit-after-review resolution")

#: The honest scope label for the governed resource read
#: (SI-157).
GOVERNED_RESOURCE_SCOPE_LABEL: str = (
    "governed form (SI-157/MCP-RESOURCES-1): the resource "
    "read is journaled as an mcp.read_resource tool intent "
    "and priced by the real gate before any outcome, and "
    "the governed proposal itself does NOT read the "
    "resource — the gate's answer for the external class "
    "is ESCALATE by default (REJECT when the bundle policy "
    "does not allow mcp.read_resource); execution is a "
    "separate step in the S-3 pattern, not part of "
    "admission: SI-157's operator act (si "
    "gaia-mcp-exec-resource) executes a journaled intent "
    "exactly once after an admit-after-review resolution")

#: Default per-request timeout (seconds): a server that does
#: not answer inside it has failed, not hung the client.
DEFAULT_TIMEOUT_S: float = 30.0

_STDERR_TAIL_BYTES = 2048


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------

class McpClientError(Exception):
    """Base class for every client failure. A failure is a
    clean, typed error — never a hang and never a fake
    success."""


class McpTimeoutError(McpClientError):
    """The server did not answer a request within its
    timeout."""


class McpProtocolError(McpClientError):
    """The server broke the wire protocol: non-JSON output,
    a mismatched response id, EOF mid-conversation, or a
    broken pipe."""


class McpServerError(McpClientError):
    """The server answered with a JSON-RPC error object."""

    def __init__(self, code, message):
        super().__init__(f"server error {code}: {message}")
        self.code = code
        self.message = message


# ---------------------------------------------------------------------------
# The transport client
# ---------------------------------------------------------------------------

class McpClient:
    """One external MCP server, spoken to over stdio.

    Construction spawns the server and completes the
    handshake + discovery, so a constructed client is a
    ready one — or construction has raised. ``command`` is
    the operator's config: the argv list (executable first).
    ``server_name`` is the operator's label for this server,
    journaled by the governed call; it defaults to the
    server's own ``serverInfo.name`` from the handshake.

    The raw :meth:`call_tool` path is UNGOVERNED transport
    (see the module docstring): it journals nothing.
    """

    #: Carried on governed reports so the transport a call
    #: was priced over is never ambiguous (SI-140's HTTP
    #: client carries its own name).
    transport = "stdio"

    def __init__(self, command, *, server_name: str | None = None,
                 timeout: float = DEFAULT_TIMEOUT_S, cwd=None):
        if not isinstance(command, (list, tuple)) or not command \
                or not all(isinstance(part, str) and part
                           for part in command):
            raise ValueError(
                "command must be a non-empty argv list of "
                "non-empty strings (the operator's server "
                "config)")
        if not isinstance(timeout, (int, float)) \
                or isinstance(timeout, bool) or timeout <= 0:
            raise ValueError("timeout must be a positive number "
                             "of seconds")
        self.command = [str(part) for part in command]
        self.timeout = float(timeout)
        self._requested_name = server_name
        self.server_name: str | None = None
        self.server_info: dict = {}
        self.protocol_version: str | None = None
        self.notifications: list = []
        self._tools: list = []
        self._resources: list | None = None
        self._next_id = 0
        self._closed = False
        # stderr -> anonymous temp file (see module docstring:
        # a pipe nobody drains is a deadlock; the file's tail
        # is the diagnostic when the server fails).
        self._stderr_file = tempfile.TemporaryFile(
            mode="w+b", prefix="gaia-mcp-client-stderr-")
        try:
            self._proc = subprocess.Popen(
                self.command, stdin=subprocess.PIPE,
                stdout=subprocess.PIPE, stderr=self._stderr_file,
                cwd=cwd)
        except Exception as e:
            self._stderr_file.close()
            raise McpClientError(
                f"could not spawn MCP server "
                f"{self.command!r}: {type(e).__name__}: {e}") \
                from e
        self._lines: queue.Queue = queue.Queue()
        self._reader = threading.Thread(
            target=self._pump_stdout, name="gaia-mcp-client-stdout",
            daemon=True)
        self._reader.start()
        try:
            result = self._request("initialize", {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {},
                "clientInfo": dict(CLIENT_INFO)})
            if not isinstance(result, dict):
                raise McpProtocolError(
                    "initialize result is not an object: "
                    f"{result!r}")
            self.protocol_version = result.get("protocolVersion")
            info = result.get("serverInfo")
            self.server_info = info if isinstance(info, dict) \
                else {}
            self.server_name = self._requested_name \
                or self.server_info.get("name") \
                or os.path.basename(self.command[0])
            self._notify("notifications/initialized")
            self._tools = self._discover_tools()
        except Exception:
            self.close()
            raise

    # -- plumbing ---------------------------------------------------------

    def _pump_stdout(self) -> None:
        """Reader thread: stdout lines into the queue, then a
        None sentinel at EOF. The queue is unbounded and the
        thread is a daemon — it can never block the client or
        keep the process alive."""
        try:
            for line in self._proc.stdout:
                self._lines.put(line)
        except Exception:
            pass
        finally:
            self._lines.put(None)

    def _send(self, message: dict) -> None:
        try:
            self._proc.stdin.write(
                (json.dumps(message) + "\n").encode("utf-8"))
            self._proc.stdin.flush()
        except (BrokenPipeError, OSError, ValueError) as e:
            raise McpProtocolError(
                f"could not write to the server's stdin: "
                f"{type(e).__name__}: {e}{self._stderr_note()}") \
                from e

    def _notify(self, method: str) -> None:
        self._send({"jsonrpc": "2.0", "method": method})

    def _request(self, method: str, params=None,
                 timeout: float | None = None):
        """One JSON-RPC request; returns its ``result``.

        Raises McpTimeoutError (no answer inside the
        timeout), McpProtocolError (garbage on the wire, a
        mismatched id, EOF), or McpServerError (the server's
        own error object). Server notifications received
        while waiting are counted and set aside — never
        acted on."""
        if self._closed:
            raise McpProtocolError(
                "the client is closed; no further requests "
                "can be sent")
        self._next_id += 1
        request_id = self._next_id
        message = {"jsonrpc": "2.0", "id": request_id,
                   "method": method}
        if params is not None:
            message["params"] = params
        self._send(message)
        budget = self.timeout if timeout is None else timeout
        deadline = time.monotonic() + budget
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise McpTimeoutError(
                    f"server did not answer {method!r} within "
                    f"{budget:g}s{self._stderr_note()}")
            try:
                line = self._lines.get(timeout=remaining)
            except queue.Empty:
                raise McpTimeoutError(
                    f"server did not answer {method!r} within "
                    f"{budget:g}s{self._stderr_note()}") from None
            if line is None:
                raise McpProtocolError(
                    f"server closed its stdout (EOF) while "
                    f"answering {method!r}"
                    f"{self._stderr_note()}")
            text = line.decode("utf-8", errors="replace").strip() \
                if isinstance(line, (bytes, bytearray)) \
                else str(line).strip()
            if not text:
                continue
            try:
                response = json.loads(text)
            except json.JSONDecodeError as e:
                raise McpProtocolError(
                    f"server sent a non-JSON line while "
                    f"answering {method!r}: {text[:200]!r} "
                    f"({e}){self._stderr_note()}") from e
            if not isinstance(response, dict):
                raise McpProtocolError(
                    f"server response to {method!r} is not a "
                    f"JSON object: {text[:200]!r}")
            if "id" not in response:
                # A server notification: counted, set aside,
                # never acted on (v1 scope).
                self.notifications.append(response)
                continue
            if response.get("id") != request_id:
                raise McpProtocolError(
                    f"server answered id "
                    f"{response.get('id')!r} while request "
                    f"{request_id} ({method!r}) was outstanding")
            if "error" in response:
                error = response["error"] or {}
                raise McpServerError(error.get("code"),
                                     error.get("message"))
            return response.get("result")

    def _stderr_tail(self) -> str:
        try:
            self._stderr_file.flush()
            size = self._stderr_file.tell()
            self._stderr_file.seek(
                max(0, size - _STDERR_TAIL_BYTES))
            return self._stderr_file.read().decode(
                "utf-8", errors="replace").strip()
        except Exception:
            return ""

    def _stderr_note(self) -> str:
        tail = self._stderr_tail()
        return f"; server stderr tail: {tail!r}" if tail else ""

    def _discover_tools(self) -> list:
        result = self._request("tools/list")
        if not isinstance(result, dict) \
                or not isinstance(result.get("tools"), list):
            raise McpProtocolError(
                "tools/list result does not carry a 'tools' "
                f"list: {result!r}")
        return result["tools"]

    # -- the public transport surface --------------------------------------

    @property
    def tools(self) -> list:
        """The discovered tool definitions, verbatim from
        ``tools/list`` (name, description, inputSchema)."""
        return list(self._tools)

    @property
    def tool_names(self) -> list:
        """The discovered tool names, in the server's order."""
        return [tool.get("name") for tool in self._tools
                if isinstance(tool, dict)
                and isinstance(tool.get("name"), str)]

    def call_tool(self, name: str, arguments=None) -> dict:
        """One raw ``tools/call``; returns the result object
        verbatim (``{content, isError}`` — an ``isError``
        result is the server's tool-level answer, returned
        as data, not raised).

        UNGOVERNED transport: this journals nothing and no
        Gaia act may use it as one. The governed path is
        :func:`governed_call`."""
        if arguments is None:
            arguments = {}
        if not isinstance(arguments, dict):
            raise ValueError("arguments must be an object")
        result = self._request(
            "tools/call", {"name": name, "arguments": arguments})
        if not isinstance(result, dict):
            raise McpProtocolError(
                f"tools/call result for {name!r} is not an "
                f"object: {result!r}")
        return result

    # -- resources (SI-157 / MCP-RESOURCES-1) ------------------------------

    def list_resources(self) -> list:
        """Discover the server's resources with one
        ``resources/list`` request; returns the resource
        definitions verbatim (``uri``, ``name``,
        ``mimeType``, …) and caches them for
        :attr:`resources` / :attr:`resource_uris`.

        Discovery is lazy — never part of construction: a
        server that offers no resources answers with a
        JSON-RPC error (:class:`McpServerError`), which is
        the caller's honest signal that no resource is
        offered, not a construction failure.

        UNGOVERNED transport: this journals nothing. The
        governed path is :func:`governed_read_resource`."""
        result = self._request("resources/list")
        if not isinstance(result, dict) \
                or not isinstance(result.get("resources"), list):
            raise McpProtocolError(
                "resources/list result does not carry a "
                f"'resources' list: {result!r}")
        self._resources = result["resources"]
        return list(self._resources)

    @property
    def resources(self) -> list:
        """The resource definitions from the most recent
        :meth:`list_resources` (empty until one is made)."""
        return list(self._resources or [])

    @property
    def resource_uris(self) -> list:
        """The discovered resource URIs, in the server's
        order, from the most recent :meth:`list_resources`
        (empty until one is made)."""
        return [resource.get("uri") for resource in
                (self._resources or [])
                if isinstance(resource, dict)
                and isinstance(resource.get("uri"), str)]

    def read_resource(self, uri: str) -> dict:
        """One raw ``resources/read``; returns the result
        object verbatim (``{contents: [...]}`` — each
        content carries its ``uri`` and either ``text`` or
        ``blob``).

        UNGOVERNED transport: this journals nothing and no
        Gaia act may use it as one. The governed path is
        :func:`governed_read_resource` (pricing) and
        SI-157's exec act (execution)."""
        if not isinstance(uri, str) or not uri:
            raise ValueError(
                "uri must be a non-empty string")
        result = self._request(
            "resources/read", {"uri": uri})
        if not isinstance(result, dict):
            raise McpProtocolError(
                f"resources/read result for {uri!r} is not "
                f"an object: {result!r}")
        return result

    def close(self) -> None:
        """Shut the server down cleanly: closing its stdin
        is the MCP stdio EOF signal; a server that does not
        exit is terminated, then killed. Idempotent."""
        if self._closed:
            return
        self._closed = True
        try:
            if self._proc.stdin and not self._proc.stdin.closed:
                self._proc.stdin.close()
        except Exception:
            pass
        try:
            self._proc.wait(timeout=2)
        except Exception:
            try:
                self._proc.terminate()
                self._proc.wait(timeout=2)
            except Exception:
                try:
                    self._proc.kill()
                    self._proc.wait(timeout=2)
                except Exception:
                    pass
        try:
            self._stderr_file.close()
        except Exception:
            pass

    def __enter__(self) -> "McpClient":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


# ---------------------------------------------------------------------------
# The governed call
# ---------------------------------------------------------------------------

def governed_call(bundle_dir: str, client: McpClient,
                  tool_name: str, arguments, reason: str,
                  operator: str | None = None) -> dict:
    """One governed invocation of an external MCP tool.

    Validation order is the guarantee, exactly as in
    :func:`si.gaia.mcp_server.submit_intent`: an undiscovered
    tool name, a non-object arguments value, or an empty
    reason is refused *before* anything is journaled (a
    proposal to call a tool this server never offered is
    malformed, not gated). A valid proposal is built as an
    ``mcp.call`` tool intent — the server label, the
    discovered tool name, and its arguments journaled in
    full — and gated + journaled by the existing B-1 act
    (:func:`si.gaia.shadow.journal_tool_intent`): the real
    gate verdict lands in the journal *before* any outcome.
    The manifest checkpoint is then re-anchored, as
    SI-121's submit does.

    In v1 the verdict never permits execution (see the
    module docstring): the client **does not call the
    server**, whatever the verdict, and the returned record
    says so plainly (``executed`` is False). The intent
    stands in the bundle as its verdict left it — a pending
    escalation for ESCALATE, a refusal for REJECT — visible
    through the existing surfaces (``si gaia-escalation``).
    """
    if tool_name not in client.tool_names:
        raise ValueError(
            f"undiscovered tool {tool_name!r}: server "
            f"{client.server_name!r} offers "
            f"{client.tool_names!r} — refused before "
            f"journaling")
    if not isinstance(arguments, dict):
        raise ValueError(
            "arguments must be an object — refused before "
            "journaling")
    if not isinstance(reason, str) or not reason.strip():
        raise ValueError(
            "reason must be a non-empty string — refused "
            "before journaling")

    from si.bundle import (
        _anchor_checkpoint, _write_manifest, load_bundle,
        load_policy)
    from si.gaia.context import ToolContext
    from si.gaia.shadow import journal_tool_intent
    from si.gate import Gate, Intent
    from si.journal import open_journal

    bundle_dir = os.path.abspath(bundle_dir)
    manifest = load_bundle(bundle_dir)
    gate = Gate(load_policy(bundle_dir))
    journal = open_journal(bundle_dir, manifest)
    try:
        ctx = ToolContext(bundle_dir=bundle_dir)
        # Provenance (gate check 5, RFC §5.2), SI-121's shape:
        # an out-of-task proposal cites its real causes — the
        # journal tip it was priced against as its source seq,
        # and this client surface as its parent. Nothing is
        # invented: with an empty journal there is no tip to
        # cite and the gate's REJECT for an uncaused action
        # is the honest, journaled outcome.
        tip_seq, _tip_hash = journal.tip()
        intent = Intent(
            kind="tool", tool=GOVERNED_TOOL,
            args={"server": client.server_name,
                  "tool": tool_name,
                  "arguments": dict(arguments)},
            reason=reason,
            parents=[f"mcp-client:{client.server_name}"],
            source_seqs=[tip_seq] if tip_seq >= 1 else [])
        outcome = journal_tool_intent(journal, gate, intent, ctx)
        updated = _anchor_checkpoint(
            journal, manifest, manifest["head"],
            note=f"gaia MCP client governed call "
                 f"{outcome['edit_id']} "
                 f"{outcome['verdict'].lower()} (SI-132/"
                 f"MCP-CLIENT-1 governed form: journaled, "
                 f"not executed)")
        _write_manifest(bundle_dir, updated)
    finally:
        journal.close()
    verdict = outcome["verdict"]
    if verdict == "ESCALATE":
        note = ("journaled, NOT executed: the intent stands "
                "as a pending escalation in the bundle — and "
                "resolving the escalation does not itself "
                "execute anything either; execution is "
                "SI-138's separate operator act (si "
                "gaia-mcp-exec), never part of this call")
    elif verdict == "REJECT":
        note = ("journaled, NOT executed: the gate refused "
                "the intent (see its journaled gate report); "
                "the server was not called")
    else:  # ADMIT — unreachable for mcp.call in v1, stated
        # plainly rather than silently treated as a run.
        note = ("journaled, NOT executed: the intent was "
                "admitted and rests pending; no execution "
                "step runs as part of this call, so the "
                "server was not called")
    return {
        "verdict": verdict,
        "edit_id": outcome["edit_id"],
        "effective_class": outcome["effective_class"],
        "execution": outcome["execution"],
        "executed": False,
        "server": client.server_name,
        "transport": getattr(client, "transport", "stdio"),
        "tool": tool_name,
        "arguments": dict(arguments),
        "operator": operator,
        "scope": GOVERNED_SCOPE_LABEL,
        "note": note,
    }


def governed_read_resource(bundle_dir: str, client,
                           uri: str, reason: str,
                           operator: str | None = None) -> dict:
    """One governed read of an external MCP resource
    (SI-157) — :func:`governed_call`'s exact shape, for
    resources.

    Validation order is the guarantee, exactly as in
    :func:`governed_call`: a URI the server does not offer
    (checked against a fresh ``resources/list`` on the
    connected client), or an empty reason, is refused
    *before* anything is journaled — a proposal to read a
    resource this server never offered is malformed, not
    gated. A valid proposal is built as an
    ``mcp.read_resource`` tool intent — the server label and
    the resource URI journaled in full — and gated +
    journaled by the existing B-1 act
    (:func:`si.gaia.shadow.journal_tool_intent`). The
    manifest checkpoint is then re-anchored, as the governed
    call does.

    The verdict never permits execution by this proposal
    (see the module docstring): the client **does not read
    the resource**, whatever the verdict, and the returned
    record says so plainly (``executed`` is False).
    Execution is SI-157's separate operator act
    (:mod:`si.gaia.mcp_resource_exec`), never part of this
    proposal. ``client`` may be either transport (stdio
    :class:`McpClient` or SI-140's ``McpHttpClient``) — both
    expose :meth:`list_resources`."""
    client.list_resources()
    if uri not in client.resource_uris:
        raise ValueError(
            f"unoffered resource {uri!r}: server "
            f"{client.server_name!r} offers "
            f"{client.resource_uris!r} — refused before "
            f"journaling")
    if not isinstance(reason, str) or not reason.strip():
        raise ValueError(
            "reason must be a non-empty string — refused "
            "before journaling")

    from si.bundle import (
        _anchor_checkpoint, _write_manifest, load_bundle,
        load_policy)
    from si.gaia.context import ToolContext
    from si.gaia.shadow import journal_tool_intent
    from si.gate import Gate, Intent
    from si.journal import open_journal

    bundle_dir = os.path.abspath(bundle_dir)
    manifest = load_bundle(bundle_dir)
    gate = Gate(load_policy(bundle_dir))
    journal = open_journal(bundle_dir, manifest)
    try:
        ctx = ToolContext(bundle_dir=bundle_dir)
        # Provenance, the governed call's shape: the journal
        # tip it was priced against as its source seq, and
        # this client surface as its parent.
        tip_seq, _tip_hash = journal.tip()
        intent = Intent(
            kind="tool", tool=GOVERNED_RESOURCE_TOOL,
            args={"server": client.server_name,
                  "uri": uri},
            reason=reason,
            parents=[f"mcp-client:{client.server_name}"],
            source_seqs=[tip_seq] if tip_seq >= 1 else [])
        outcome = journal_tool_intent(journal, gate, intent, ctx)
        updated = _anchor_checkpoint(
            journal, manifest, manifest["head"],
            note=f"gaia MCP client governed resource read "
                 f"{outcome['edit_id']} "
                 f"{outcome['verdict'].lower()} (SI-157/"
                 f"MCP-RESOURCES-1 governed form: journaled, "
                 f"not executed)")
        _write_manifest(bundle_dir, updated)
    finally:
        journal.close()
    verdict = outcome["verdict"]
    if verdict == "ESCALATE":
        note = ("journaled, NOT executed: the intent stands "
                "as a pending escalation in the bundle — and "
                "resolving the escalation does not itself "
                "execute anything either; execution is "
                "SI-157's separate operator act (si "
                "gaia-mcp-exec-resource), never part of this "
                "proposal")
    elif verdict == "REJECT":
        note = ("journaled, NOT executed: the gate refused "
                "the intent (see its journaled gate report); "
                "the resource was not read")
    else:  # ADMIT — unreachable for mcp.read_resource in
        # v1, stated plainly rather than silently treated as
        # a read.
        note = ("journaled, NOT executed: the intent was "
                "admitted and rests pending; no execution "
                "step runs as part of this proposal, so the "
                "resource was not read")
    return {
        "verdict": verdict,
        "edit_id": outcome["edit_id"],
        "effective_class": outcome["effective_class"],
        "execution": outcome["execution"],
        "executed": False,
        "server": client.server_name,
        "transport": getattr(client, "transport", "stdio"),
        "uri": uri,
        "operator": operator,
        "scope": GOVERNED_RESOURCE_SCOPE_LABEL,
        "note": note,
    }


def list_server_tools(command, *, server_name: str | None = None,
                      timeout: float = DEFAULT_TIMEOUT_S) -> dict:
    """Connect to one external server, report its handshake
    + discovered tools, and disconnect. Read-only against
    the server (initialize + tools/list journal nothing
    anywhere); no bundle is touched."""
    with McpClient(command, server_name=server_name,
                   timeout=timeout) as client:
        return {
            "server": client.server_name,
            "server_info": client.server_info,
            "protocol_version": client.protocol_version,
            "tools": client.tools,
            "transport": "stdio",
            "scope": "discovery only (SI-132/MCP-CLIENT-1): "
                     "initialize + tools/list — nothing was "
                     "called and nothing was journaled",
        }


# ---------------------------------------------------------------------------
# CLI front-ends (module main + the si.cli wiring share `execute`)
# ---------------------------------------------------------------------------

def _server_argv(args) -> list:
    if not getattr(args, "command", None):
        raise ValueError(
            "--command is required (the external server's "
            "executable); extra argv words go in --server-arg")
    return [args.command] + list(args.server_arg or [])


def _connect(args):
    """Build the transport client the parsed args name:
    stdio (``--command``) or HTTP/SSE (``--url``, SI-140) —
    exactly one, never both, and ``--server-arg`` belongs
    to the stdio command alone. Returns a context manager
    (either client class). Validation failures raise
    ValueError before any server is contacted."""
    url = getattr(args, "url", None)
    if url:
        if getattr(args, "command", None):
            raise ValueError(
                "--url and --command name two different "
                "transports: supply exactly one (SI-140)")
        if list(getattr(args, "server_arg", None) or []):
            raise ValueError(
                "--server-arg belongs to the stdio "
                "--command transport and cannot accompany "
                "--url (SI-140)")
        from si.gaia.mcp_http import McpHttpClient
        return McpHttpClient(url, server_name=args.server,
                             timeout=args.timeout)
    argv = _server_argv(args)
    return McpClient(argv, server_name=args.server,
                     timeout=args.timeout)


def execute(args) -> int:
    """Run one parsed ``gaia-mcp-call`` command. Returns 0
    on success, 1 on a refused or failed act (fail closed,
    loud)."""
    try:
        if args.list:
            if args.path or args.tool \
                    or getattr(args, "resource", None):
                raise ValueError(
                    "--list takes no bundle, no --tool, and "
                    "no --resource: it only discovers a "
                    "server's tools")
            if getattr(args, "url", None):
                from si.gaia.mcp_http import (
                    list_server_tools_http)
                report = list_server_tools_http(
                    args.url, server_name=args.server,
                    timeout=args.timeout)
            else:
                report = list_server_tools(
                    _server_argv(args), server_name=args.server,
                    timeout=args.timeout)
            if args.json:
                print(json.dumps(report, indent=2, default=str))
            else:
                print(f"server: {report['server']} "
                      f"(protocol "
                      f"{report['protocol_version']})")
                for tool in report["tools"]:
                    print(f"  {tool.get('name')}: "
                          f"{tool.get('description', '')}")
                print(f"# {report['scope']}")
            return 0
        if not args.path:
            raise ValueError(
                "a governed call needs a bundle path (or pass "
                "--list to only discover a server's tools)")
        if getattr(args, "resource", None):
            # SI-157: a governed resource-read proposal. It
            # takes no --tool/--args: the intent is the
            # server label + the resource URI, journaled in
            # full, and nothing else can ride along.
            if args.tool or args.args:
                raise ValueError(
                    "--resource names a governed resource "
                    "read (SI-157): it takes no --tool and "
                    "no --args — the proposal is the server "
                    "label + the resource URI alone")
            if not args.reason:
                raise ValueError(
                    "--reason is required for a governed "
                    "resource read (the gate refuses an "
                    "unreasoned intent; the refusal here "
                    "happens before journaling)")
            with _connect(args) as client:
                report = governed_read_resource(
                    args.path, client, args.resource,
                    args.reason, operator=args.operator)
            if args.json:
                print(json.dumps(report, indent=2,
                                 default=str))
            else:
                print(f"# {report['scope']}")
                print(f"server: {report['server']}  "
                      f"uri: {report['uri']}  "
                      f"verdict: {report['verdict']}  "
                      f"edit: {report['edit_id']}  "
                      f"executed: {report['executed']}")
                print(f"note: {report['note']}")
            return 0
        if not args.tool:
            raise ValueError(
                "--tool is required for a governed call")
        if not args.reason:
            raise ValueError(
                "--reason is required for a governed call "
                "(the gate refuses an unreasoned intent; the "
                "refusal here happens before journaling)")
        try:
            arguments = json.loads(args.args) \
                if args.args else {}
        except json.JSONDecodeError as e:
            raise ValueError(
                f"--args is not valid JSON: {e}") from e
        with _connect(args) as client:
            report = governed_call(
                args.path, client, args.tool, arguments,
                args.reason, operator=args.operator)
        if args.json:
            print(json.dumps(report, indent=2, default=str))
        else:
            print(f"# {report['scope']}")
            print(f"server: {report['server']}  "
                  f"tool: {report['tool']}  "
                  f"verdict: {report['verdict']}  "
                  f"edit: {report['edit_id']}  "
                  f"executed: {report['executed']}")
            print(f"note: {report['note']}")
        return 0
    except (ValueError, McpClientError) as e:
        print(f"si: error: {e}", file=sys.stderr)
        return 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="si.gaia.mcp_client",
        description="SI-132/MCP-CLIENT-1 Gaia MCP client: "
                    "connect to one external MCP server over "
                    "stdio (stdlib only), discover its tools "
                    "(--list), or make one GOVERNED call "
                    "against a bundle — the invocation is "
                    "journaled as an mcp.call intent and "
                    "priced by the real gate before any "
                    "outcome, and the governed call itself "
                    "does NOT call the server (the gate's "
                    "answer for the external class is "
                    "ESCALATE by default; execution after an "
                    "operator resolution is SI-138's separate "
                    "act, si gaia-mcp-exec). SI-140 adds the "
                    "HTTP/SSE transport: --url names a remote "
                    "server instead of --command, with the "
                    "same governed discipline. SI-157 adds "
                    "governed resource reads: --resource URI "
                    "proposes an mcp.read_resource intent "
                    "instead of an mcp.call (same discipline; "
                    "execution is si gaia-mcp-exec-resource).")
    parser.add_argument("path", nargs="?", default=None,
                        help="bundle directory (the bundle the "
                             "governed call is journaled in; "
                             "not used with --list)")
    parser.add_argument("--server", default=None,
                        help="operator label for the server, "
                             "journaled with the intent "
                             "(default: the server's own "
                             "serverInfo name)")
    transport = parser.add_mutually_exclusive_group(
        required=True)
    transport.add_argument(
        "--command",
        help="the external server's executable "
             "(operator-supplied config; stdio transport)")
    transport.add_argument(
        "--url", default=None,
        help="the external server's MCP endpoint URL "
             "(operator-supplied config; SI-140 HTTP/SSE "
             "transport — http or https, no userinfo)")
    parser.add_argument("--server-arg", action="append",
                        default=[], metavar="ARG",
                        help="one argument word for the "
                             "server command; repeatable (use "
                             "the --server-arg=-m form for a "
                             "word starting with '-')")
    parser.add_argument("--tool", default=None,
                        help="the discovered tool to invoke "
                             "(governed calls only)")
    parser.add_argument("--resource", default=None,
                        help="the discovered resource URI to "
                             "propose reading (SI-157 governed "
                             "resource reads only; takes no "
                             "--tool/--args)")
    parser.add_argument("--args", default=None,
                        help="the tool's arguments, as a JSON "
                             "object string (default: {})")
    parser.add_argument("--reason", default=None,
                        help="why this invocation is proposed "
                             "(required for a governed call)")
    parser.add_argument("--operator", default=None,
                        help="operator name recorded on the "
                             "result (optional)")
    parser.add_argument("--timeout", type=float,
                        default=DEFAULT_TIMEOUT_S,
                        help="per-request timeout in seconds "
                             "(default: 30)")
    parser.add_argument("--list", action="store_true",
                        help="discovery only: print the "
                             "server's tools and exit (no "
                             "bundle, nothing journaled)")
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
