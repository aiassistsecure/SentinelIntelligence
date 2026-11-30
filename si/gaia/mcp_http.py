"""Gaia MCP-HTTP-1: the HTTP/SSE (streamable HTTP) transport
for the Gaia MCP client (SI-140) — the transport slice
SI-132 and SI-138 named NOT-built in their own docs.

SI-132 (:mod:`si.gaia.mcp_client`) built the governed
``mcp.call`` over stdio only; SI-138
(:mod:`si.gaia.mcp_exec`) built governed execution after an
operator escalation resolution, also over stdio only. This
module adds the second transport, and nothing else:

- :class:`McpHttpClient` speaks MCP JSON-RPC 2.0 to ONE
  remote (or local) MCP server over streamable HTTP,
  Python standard library only — no new dependencies. It
  exposes exactly the transport surface the governed paths
  already consume from the stdio client — construction
  performs the ``initialize`` handshake and ``tools/list``
  discovery, :meth:`McpHttpClient.call_tool` performs one
  ``tools/call``, and the client carries ``server_name`` /
  ``server_info`` / ``protocol_version`` / ``tools`` /
  ``tool_names`` / ``notifications`` — so SI-132's
  :func:`si.gaia.mcp_client.governed_call` (pricing: the
  invocation is journaled as an ``mcp.call`` intent and
  priced by the real gate, and pricing alone still never
  executes) and SI-138's
  :func:`si.gaia.mcp_exec.execute_resolved_mcp_call`
  (execution: a separate operator act after a journaled
  admit-after-review resolution, journaled args only,
  exactly once) work against an HTTP/SSE server with the
  SAME gate/journal discipline, unchanged. The stdio
  transport is untouched.

Wire shape (MCP streamable HTTP, as this slice implements
it):

- every JSON-RPC message is an HTTP POST to the one
  operator-supplied endpoint URL, ``Content-Type:
  application/json``, ``Accept: application/json,
  text/event-stream``;
- a response is either a single ``application/json``
  JSON-RPC message, or a ``text/event-stream`` (SSE) stream
  of events whose ``data:`` payloads are JSON-RPC messages;
  the client reads SSE incrementally and returns as soon as
  the response matching the outstanding request id arrives
  (multi-line ``data:`` payloads are joined per the SSE
  spec; comment lines are ignored). Server notifications
  received on the stream are counted and set aside, never
  acted on — the stdio client's rule, unchanged;
- if the server assigns a session (the ``Mcp-Session-Id``
  response header on the ``initialize`` response), the
  client echoes it on every later request, and echoes the
  negotiated protocol version in the
  ``MCP-Protocol-Version`` header — the two headers are
  transport state, never journaled and never treated as
  identity;
- every request is timeout-bounded; a hung server fails,
  it does not hang the client. Response bodies are size-
  capped. HTTP redirects are REFUSED (never followed): a
  redirect would silently move the call to a different
  endpoint than the operator supplied.

Server identity — what this transport can and cannot
verify, stated plainly (the SI-138 honesty discipline,
carried over):

- the journal holds only the server **label** (the
  handshake-resolved ``serverInfo.name`` at pricing time),
  the tool name, and the arguments — never the URL. The
  URL at call/exec time is therefore **operator-supplied
  config** (``--url``), exactly as the stdio command was;
- the binding check is the same label check: the client
  connects *without* a requested name, the connected
  server's own handshake speaks, and the governed paths
  refuse before any ``tools/call`` if that identity
  differs from the journaled label;
- plain ``http://`` provides **no transport
  authentication and no confidentiality**: the label is a
  self-reported name any server at that URL can claim, and
  a network intermediary can read or alter the traffic.
  Pointing the URL at a different server that reports the
  same name is indistinguishable by this check — the
  operator's responsibility, as with the stdio command;
- ``https://`` adds exactly what Python's default TLS
  verification provides: the connection is encrypted and
  the peer must present a certificate valid for the URL's
  hostname. That binds the connection to whoever
  legitimately controls that hostname's certificate — it
  does **not** prove the server is the one the gate priced
  beyond the label check above, and this slice adds no
  client certificates, no bearer tokens, no API keys, and
  no other credential (no secrets): a URL carrying
  userinfo (``user:pass@host``) is refused outright, so a
  credential can never ride into a config surface or a
  report by this route;
- URLs are refused before any request is sent when the
  scheme is not http/https, the host is missing, userinfo
  or a fragment is present, or the port is malformed —
  fail closed, nothing journaled by the transport itself.

The raw :meth:`McpHttpClient.call_tool` path is
UNGOVERNED transport, exactly like the stdio client's: it
journals nothing, and no Gaia act may use it as one. The
governed routes are the SI-132 pricing call and the
SI-138 exec act, which select this transport when the
operator supplies ``--url`` instead of ``--command``.

NOT built in this slice (stated, not implied): no
standalone GET stream (server-initiated requests and
notifications outside a POST response are not received;
a server-sent request message on a POST response stream
is counted and set aside, never answered), no session
resumption or ``Last-Event-ID`` replay, no session
termination DELETE on close (the session is left to
expire server-side), no OAuth or any other authorization
flow, no sampling/roots/elicitation, no multi-server
fan-out, one server per client instance, and no automatic
execution of anything — pricing and execution keep their
SI-132/SI-138 separation over this transport too.

CPU only; tests use local fixture servers on localhost
only; no secrets.
"""
from __future__ import annotations

import json
import socket
import urllib.error
import urllib.parse
import urllib.request

from si.gaia.mcp_client import (
    CLIENT_INFO, DEFAULT_TIMEOUT_S, McpClientError,
    McpProtocolError, McpServerError, McpTimeoutError)
from si.gaia.mcp_server import PROTOCOL_VERSION

#: The transport name carried on reports.
TRANSPORT_NAME: str = "http-sse"

#: The honest identity-binding note for this transport,
#: carried on reports the governed paths produce over it.
HTTP_BINDING_NOTE: str = (
    "operator-supplied URL (--url); the journal holds only "
    "the server label, checked against the handshake-"
    "resolved identity; plain http provides no transport "
    "authentication (the label is a self-reported name); "
    "https adds Python's default TLS certificate/hostname "
    "verification for the URL's hostname only — neither "
    "proves the server is the one priced beyond the label "
    "check")

#: Response body cap (bytes): a larger answer is a protocol
#: failure, not an unbounded read into memory.
_MAX_BODY_BYTES = 10 * 1024 * 1024

#: One SSE line cap (bytes).
_MAX_SSE_LINE_BYTES = 1024 * 1024


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Refuse every redirect: following one would move the
    call to an endpoint the operator never supplied."""

    def redirect_request(self, req, fp, code, msg, headers,
                         newurl):
        return None


def validate_server_url(url) -> str:
    """Validate an operator-supplied MCP endpoint URL, fail
    closed. Returns the URL unchanged. Refuses (ValueError,
    before any request is sent): a non-string/empty value, a
    scheme other than http/https, a missing host, userinfo
    (a credential must never ride in a URL here), a
    fragment, or a malformed port."""
    if not isinstance(url, str) or not url.strip():
        raise ValueError(
            "url must be a non-empty string (the operator's "
            "MCP endpoint config)")
    url = url.strip()
    try:
        parts = urllib.parse.urlsplit(url)
        _port = parts.port  # raises ValueError when malformed
    except ValueError as e:
        raise ValueError(
            f"malformed server URL {url!r}: {e}") from e
    if parts.scheme not in ("http", "https"):
        raise ValueError(
            f"server URL scheme must be http or https, not "
            f"{parts.scheme!r}: refused before any request "
            f"(fail closed)")
    if not parts.hostname:
        raise ValueError(
            f"server URL {url!r} has no host: refused before "
            f"any request (fail closed)")
    if parts.username is not None or parts.password is not None:
        raise ValueError(
            "server URL must not carry userinfo "
            "(user:password@host): this transport sends no "
            "credentials and a credential in a URL would "
            "leak into reports — refused before any request")
    if parts.fragment:
        raise ValueError(
            f"server URL {url!r} carries a fragment: refused "
            f"before any request (fail closed)")
    return url


class McpHttpClient:
    """One external MCP server, spoken to over streamable
    HTTP/SSE. The HTTP sibling of
    :class:`si.gaia.mcp_client.McpClient`: same construction
    contract (a constructed client has completed the
    handshake + discovery, or construction has raised),
    same public transport surface, same typed errors.

    ``url`` is the operator's config: the one endpoint URL.
    ``server_name`` is the operator's label for this server,
    journaled by the governed call; it defaults to the
    server's own ``serverInfo.name`` from the handshake.

    The raw :meth:`call_tool` path is UNGOVERNED transport
    (see the module docstring): it journals nothing.
    """

    #: Carried on governed reports so the transport a call
    #: was priced / executed over is never ambiguous.
    transport = TRANSPORT_NAME
    server_binding_note = HTTP_BINDING_NOTE

    def __init__(self, url, *, server_name: str | None = None,
                 timeout: float = DEFAULT_TIMEOUT_S):
        if not isinstance(timeout, (int, float)) \
                or isinstance(timeout, bool) or timeout <= 0:
            raise ValueError("timeout must be a positive number "
                             "of seconds")
        self.url = validate_server_url(url)
        self.timeout = float(timeout)
        self._requested_name = server_name
        self.server_name: str | None = None
        self.server_info: dict = {}
        self.protocol_version: str | None = None
        self.notifications: list = []
        self.session_id: str | None = None
        self._tools: list = []
        self._next_id = 0
        self._closed = False
        self._opener = urllib.request.build_opener(
            _NoRedirectHandler())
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
                or urllib.parse.urlsplit(self.url).hostname
            self._notify("notifications/initialized")
            self._tools = self._discover_tools()
        except Exception:
            self._closed = True
            raise

    # -- plumbing ---------------------------------------------------------

    def _headers(self, *, is_notification: bool = False) -> dict:
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
        }
        if self.session_id:
            headers["Mcp-Session-Id"] = self.session_id
        if self.protocol_version:
            headers["MCP-Protocol-Version"] = self.protocol_version
        return headers

    def _open(self, message: dict, timeout: float):
        """POST one JSON-RPC message; returns the response
        object. Maps every transport failure to the typed
        client errors — never a hang, never a fake success,
        never a followed redirect."""
        body = json.dumps(message).encode("utf-8")
        request = urllib.request.Request(
            self.url, data=body, method="POST",
            headers=self._headers())
        try:
            return self._opener.open(request, timeout=timeout)
        except urllib.error.HTTPError as e:
            # Includes refused redirects (3xx with no handler
            # willing to follow) and every 4xx/5xx.
            try:
                detail = e.read(_MAX_BODY_BYTES).decode(
                    "utf-8", errors="replace").strip()[:200]
            except Exception:
                detail = ""
            raise McpProtocolError(
                f"server answered HTTP {e.code} for "
                f"{message.get('method')!r}"
                + (f": {detail!r}" if detail else "")) from e
        except urllib.error.URLError as e:
            reason = getattr(e, "reason", e)
            if isinstance(reason, (TimeoutError, socket.timeout)) \
                    or "timed out" in str(reason).lower():
                raise McpTimeoutError(
                    f"server at {self.url!r} did not answer "
                    f"{message.get('method')!r} within "
                    f"{timeout:g}s") from e
            raise McpClientError(
                f"could not reach MCP server at {self.url!r} "
                f"for {message.get('method')!r}: "
                f"{type(reason).__name__}: {reason}") from e
        except (TimeoutError, socket.timeout) as e:
            raise McpTimeoutError(
                f"server at {self.url!r} did not answer "
                f"{message.get('method')!r} within "
                f"{timeout:g}s") from e

    def _capture_session(self, response) -> None:
        try:
            session = response.headers.get("Mcp-Session-Id")
        except Exception:
            session = None
        if session:
            self.session_id = session

    def _handle_message(self, response_message, request_id,
                        method: str):
        """Classify one decoded JSON-RPC message received
        while awaiting ``request_id``. Returns (done, result):
        done True carries the request's result (or raises on
        its error object); anything else — a notification, a
        server-sent request — is counted and set aside."""
        if not isinstance(response_message, dict):
            raise McpProtocolError(
                f"server response to {method!r} is not a JSON "
                f"object: {str(response_message)[:200]!r}")
        if "id" not in response_message \
                or (response_message.get("method") is not None
                    and "result" not in response_message
                    and "error" not in response_message):
            # A notification, or a server-initiated request
            # (counted, set aside, never answered — v1 scope).
            self.notifications.append(response_message)
            return False, None
        if response_message.get("id") != request_id:
            raise McpProtocolError(
                f"server answered id "
                f"{response_message.get('id')!r} while request "
                f"{request_id} ({method!r}) was outstanding")
        if "error" in response_message:
            error = response_message["error"] or {}
            raise McpServerError(error.get("code"),
                                 error.get("message"))
        return True, response_message.get("result")

    def _read_json_response(self, response, request_id,
                            method: str):
        raw = response.read(_MAX_BODY_BYTES + 1)
        if len(raw) > _MAX_BODY_BYTES:
            raise McpProtocolError(
                f"server response to {method!r} exceeds the "
                f"{_MAX_BODY_BYTES}-byte cap")
        text = raw.decode("utf-8", errors="replace").strip()
        if not text:
            raise McpProtocolError(
                f"server answered {method!r} with an empty "
                f"body (no JSON-RPC response)")
        try:
            decoded = json.loads(text)
        except json.JSONDecodeError as e:
            raise McpProtocolError(
                f"server sent a non-JSON body while answering "
                f"{method!r}: {text[:200]!r} ({e})") from e
        done, result = self._handle_message(
            decoded, request_id, method)
        if not done:
            raise McpProtocolError(
                f"server answered {method!r} with a message "
                f"carrying no matching response id: "
                f"{text[:200]!r}")
        return result

    def _read_sse_response(self, response, request_id,
                           method: str, timeout: float):
        """Read an SSE stream incrementally until the event
        carrying the response to ``request_id`` arrives.
        Events are dispatched on blank lines; ``data:``
        lines within one event join with newlines (SSE
        spec); comments and other fields are ignored except
        that a stream ending without the response is a
        protocol failure, never a hang."""
        data_lines: list = []

        def dispatch():
            if not data_lines:
                return False, None
            payload = "\n".join(data_lines).strip()
            data_lines.clear()
            if not payload:
                return False, None
            try:
                decoded = json.loads(payload)
            except json.JSONDecodeError as e:
                raise McpProtocolError(
                    f"server sent a non-JSON SSE data payload "
                    f"while answering {method!r}: "
                    f"{payload[:200]!r} ({e})") from e
            return self._handle_message(decoded, request_id,
                                        method)

        try:
            while True:
                line = response.readline(_MAX_SSE_LINE_BYTES + 1)
                if not line:
                    break  # EOF: fall through to the refusal
                if len(line) > _MAX_SSE_LINE_BYTES:
                    raise McpProtocolError(
                        f"server sent an SSE line over the "
                        f"{_MAX_SSE_LINE_BYTES}-byte cap while "
                        f"answering {method!r}")
                text = line.decode(
                    "utf-8", errors="replace").rstrip("\r\n")
                if text == "":
                    done, result = dispatch()
                    if done:
                        return result
                    continue
                if text.startswith(":"):
                    continue  # SSE comment / keep-alive
                if text.startswith("data:"):
                    data = text[len("data:"):]
                    if data.startswith(" "):
                        data = data[1:]
                    data_lines.append(data)
                # event:/id:/retry: fields are parsed past:
                # no resumption is built in this slice.
        except (TimeoutError, socket.timeout) as e:
            raise McpTimeoutError(
                f"server at {self.url!r} did not complete "
                f"{method!r} within {timeout:g}s") from e
        # A trailing event with no closing blank line still
        # counts (servers commonly omit the final blank line).
        done, result = dispatch()
        if done:
            return result
        raise McpProtocolError(
            f"server closed its SSE stream (EOF) while "
            f"answering {method!r} without sending its "
            f"response")

    def _request(self, method: str, params=None,
                 timeout: float | None = None):
        """One JSON-RPC request over HTTP; returns its
        ``result``. Raises the stdio client's typed errors:
        McpTimeoutError, McpProtocolError, McpServerError,
        McpClientError."""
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
        budget = self.timeout if timeout is None else timeout
        response = self._open(message, budget)
        try:
            self._capture_session(response)
            status = getattr(response, "status", 200)
            if status in (202, 204):
                raise McpProtocolError(
                    f"server answered {method!r} with HTTP "
                    f"{status} and no JSON-RPC response")
            content_type = (response.headers.get(
                "Content-Type") or "").lower()
            if "text/event-stream" in content_type:
                return self._read_sse_response(
                    response, request_id, method, budget)
            return self._read_json_response(
                response, request_id, method)
        finally:
            try:
                response.close()
            except Exception:
                pass

    def _notify(self, method: str) -> None:
        """POST one notification. Streamable HTTP answers a
        notification with 202 Accepted and no body (or an
        empty 200); any body is drained and ignored — no
        response is expected or awaited. A transport failure
        here fails the handshake loudly (McpClientError and
        kin), exactly as a failed stdio notification would
        surface at the next request."""
        message = {"jsonrpc": "2.0", "method": method}
        response = self._open(message, self.timeout)
        try:
            self._capture_session(response)
            try:
                response.read(_MAX_BODY_BYTES + 1)
            except (TimeoutError, socket.timeout) as e:
                raise McpTimeoutError(
                    f"server at {self.url!r} did not answer "
                    f"the {method!r} notification within "
                    f"{self.timeout:g}s") from e
        finally:
            try:
                response.close()
            except Exception:
                pass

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
        Gaia act may use it as one. The governed paths are
        SI-132's :func:`si.gaia.mcp_client.governed_call`
        (pricing) and SI-138's exec act."""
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

    def close(self) -> None:
        """Mark the client closed. No session-termination
        DELETE is sent in this slice (stated in the module
        docstring): the server-side session, if any, is left
        to expire. Idempotent."""
        self._closed = True

    def __enter__(self) -> "McpHttpClient":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def list_server_tools_http(url, *, server_name: str | None = None,
                           timeout: float = DEFAULT_TIMEOUT_S) -> dict:
    """Connect to one external server over HTTP/SSE, report
    its handshake + discovered tools, and disconnect.
    Read-only against the server (initialize + tools/list
    journal nothing anywhere); no bundle is touched."""
    with McpHttpClient(url, server_name=server_name,
                       timeout=timeout) as client:
        return {
            "server": client.server_name,
            "server_info": client.server_info,
            "protocol_version": client.protocol_version,
            "tools": client.tools,
            "transport": TRANSPORT_NAME,
            "server_url": client.url,
            "session_id_assigned": client.session_id is not None,
            "server_binding": HTTP_BINDING_NOTE,
            "scope": "discovery only (SI-140/MCP-HTTP-1): "
                     "initialize + tools/list over HTTP/SSE "
                     "— nothing was called and nothing was "
                     "journaled",
        }
