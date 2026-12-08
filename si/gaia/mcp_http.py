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

SI-157 (MCP-RESOURCES-1) adds the resource surface to
this client in the same shape as the stdio client's:
:meth:`McpHttpClient.list_resources` (lazy
``resources/list`` discovery) and
:meth:`McpHttpClient.read_resource` (one raw
``resources/read``), so SI-157's governed proposal
(:func:`si.gaia.mcp_client.governed_read_resource`) and
exec act (:mod:`si.gaia.mcp_resource_exec`) work over
HTTP/SSE with the same discipline — the identity honesty
above is unchanged: the journal holds only the server
label and the resource URI, never the URL.

SI-151 (MCP-HTTP-STREAM-1) adds the two follow-ons
SI-140 deferred, in this same module, with the SAME
governance discipline — no parallel path:

- a **standalone GET stream** (:meth:`McpHttpClient.open_stream`):
  a GET to the same operator-supplied endpoint with
  ``Accept: text/event-stream``, carrying the session and
  protocol headers (and ``Last-Event-ID`` when resuming).
  Messages received on it are handled by exactly the
  SI-140 rule: counted and set aside in
  ``client.notifications``, never acted on and never
  answered — a server-initiated request on the stream is
  not answered, and the stream executes nothing. Reading
  is bounded by an explicit event cap and the client's
  timeout; a server that offers no stream (HTTP 405 or a
  non-SSE answer) fails closed as a protocol error;
- **session resumption**: every SSE event ``id:`` on the
  standalone GET stream is tracked as
  ``client.last_event_id``; a GET stream opened after a
  disconnect sends it as ``Last-Event-ID`` so the server
  can replay what was missed (replay completeness is the
  server's claim, not verified here — the client records
  the ids it actually received). Event ids on POST
  response streams are tracked separately
  (``response_stream_last_event_id``) and are never used
  as the GET stream's token: a server may number its
  streams independently. A new client instance
  can also resume a prior session explicitly
  (``session_id=`` + ``resume_session=True``): it adopts
  the session id, sends NO new ``initialize`` (the
  session was already initialized), re-runs ``tools/list``
  discovery, and continues — fail-closed if the server
  has forgotten the session. Resumption changes no
  governance: the raw resumed ``call_tool`` is still
  UNGOVERNED transport, and the governed SI-132/SI-138
  paths still construct their own fresh clients, fold,
  verify the journaled resolution, and check the label
  exactly as SI-140 established;
- **session termination**: :meth:`McpHttpClient.terminate_session`
  sends the session DELETE explicitly (typed errors on
  failure); ``close()`` still sends nothing by default —
  termination on close is opt-in
  (``terminate_on_close=True``), and a failure there is
  recorded on ``client.termination_error``, never hidden
  as a success.

NOT built (stated, not implied): no OAuth or any other
authorization flow, no sampling/roots/elicitation (a
server-initiated request is never answered, on any
stream), no multi-server fan-out, one server per client
instance, and no automatic execution of anything —
pricing and execution keep their SI-132/SI-138
separation over this transport too, resumed or not.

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
                 timeout: float = DEFAULT_TIMEOUT_S,
                 session_id: str | None = None,
                 resume_session: bool = False,
                 protocol_version: str | None = None,
                 terminate_on_close: bool = False):
        if not isinstance(timeout, (int, float)) \
                or isinstance(timeout, bool) or timeout <= 0:
            raise ValueError("timeout must be a positive number "
                             "of seconds")
        if resume_session and not session_id:
            raise ValueError(
                "resume_session=True requires the prior "
                "session_id to resume (fail closed: there is "
                "nothing to resume without one)")
        if session_id and not resume_session:
            raise ValueError(
                "a session_id was supplied without "
                "resume_session=True: refused rather than "
                "silently ignored (fail closed)")
        if protocol_version is not None and not resume_session:
            raise ValueError(
                "protocol_version may only be supplied when "
                "resuming a session (a fresh session "
                "negotiates its own in the handshake)")
        self.url = validate_server_url(url)
        self.timeout = float(timeout)
        self._requested_name = server_name
        self.server_name: str | None = None
        self.server_info: dict = {}
        self.protocol_version: str | None = None
        self.notifications: list = []
        self.session_id: str | None = None
        #: The last SSE event id actually received on the
        #: standalone GET stream (SI-151): the resumption
        #: token a later GET stream sends as
        #: ``Last-Event-ID``. Transport state only — never
        #: journaled, never identity. POST-response stream
        #: ids are tracked separately (see
        #: ``response_stream_last_event_id``): a server may
        #: number its streams independently, so the two are
        #: never mixed into one token.
        self.last_event_id: str | None = None
        #: The last event id seen on a POST response SSE
        #: stream. Informational only — never sent as a
        #: resumption token.
        self.response_stream_last_event_id: str | None = None
        #: Set True only when a session DELETE was sent and
        #: the server accepted it (SI-151).
        self.session_terminated: bool = False
        #: A termination failure swallowed by close() (only
        #: when terminate_on_close was opted into) is
        #: recorded here, never reported as a success.
        self.termination_error: str | None = None
        self._terminate_on_close = bool(terminate_on_close)
        self._tools: list = []
        self._resources: list | None = None
        self._next_id = 0
        self._closed = False
        self._opener = urllib.request.build_opener(
            _NoRedirectHandler())
        if resume_session:
            # SI-151 session resumption: adopt the prior
            # session, send NO initialize (the session was
            # already initialized server-side), and re-run
            # discovery only. If the server has forgotten
            # the session, tools/list fails with the typed
            # transport errors — fail closed, no silent
            # fresh session is started under the old id.
            self.session_id = session_id
            self.protocol_version = protocol_version
            self.server_name = server_name
            try:
                self._tools = self._discover_tools()
            except Exception:
                self._closed = True
                raise
            return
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

    def _send(self, request, label: str, timeout: float):
        """Send one prepared request (any method); returns
        the response object. Maps every transport failure
        to the typed client errors — never a hang, never a
        fake success, never a followed redirect."""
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
                f"{label!r}"
                + (f": {detail!r}" if detail else "")) from e
        except urllib.error.URLError as e:
            reason = getattr(e, "reason", e)
            if isinstance(reason, (TimeoutError, socket.timeout)) \
                    or "timed out" in str(reason).lower():
                raise McpTimeoutError(
                    f"server at {self.url!r} did not answer "
                    f"{label!r} within "
                    f"{timeout:g}s") from e
            raise McpClientError(
                f"could not reach MCP server at {self.url!r} "
                f"for {label!r}: "
                f"{type(reason).__name__}: {reason}") from e
        except (TimeoutError, socket.timeout) as e:
            raise McpTimeoutError(
                f"server at {self.url!r} did not answer "
                f"{label!r} within "
                f"{timeout:g}s") from e

    def _open(self, message: dict, timeout: float):
        """POST one JSON-RPC message; returns the response
        object (see :meth:`_send` for the failure mapping)."""
        body = json.dumps(message).encode("utf-8")
        request = urllib.request.Request(
            self.url, data=body, method="POST",
            headers=self._headers())
        return self._send(request, message.get("method"),
                          timeout)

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
        event_id: list = [None]

        def dispatch():
            if event_id[0] is not None:
                # SI-151: track POST-response stream ids
                # separately — they are NOT the GET stream's
                # resumption token (see __init__).
                self.response_stream_last_event_id = event_id[0]
                event_id[0] = None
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
                elif text.startswith("id:"):
                    value = text[len("id:"):].strip()
                    if value:
                        event_id[0] = value
                # event:/retry: fields are parsed past.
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

    # -- resources (SI-157 / MCP-RESOURCES-1) ------------------------------

    def list_resources(self) -> list:
        """Discover the server's resources with one
        ``resources/list`` request; returns the resource
        definitions verbatim and caches them for
        :attr:`resources` / :attr:`resource_uris`. The
        HTTP sibling of
        :meth:`si.gaia.mcp_client.McpClient.list_resources`:
        same lazy discovery (never part of construction),
        same typed errors.

        UNGOVERNED transport: this journals nothing. The
        governed paths are SI-157's
        :func:`si.gaia.mcp_client.governed_read_resource`
        (pricing) and :mod:`si.gaia.mcp_resource_exec`
        (execution)."""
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
        object verbatim (``{contents: [...]}``).

        UNGOVERNED transport: this journals nothing and no
        Gaia act may use it as one. The governed path is
        :func:`si.gaia.mcp_client.governed_read_resource`
        (pricing) and SI-157's exec act (execution)."""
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

    # -- SI-151: standalone GET stream + session lifecycle ----------------

    def open_stream(self, *, last_event_id: str | None = None,
                    timeout: float | None = None) -> "McpHttpStream":
        """Open the standalone GET stream (SI-151): a GET to
        the same endpoint with ``Accept: text/event-stream``,
        the session/protocol headers, and ``Last-Event-ID``
        when a resumption token is known (the explicit
        ``last_event_id`` wins; otherwise the client's
        tracked :attr:`last_event_id`). Returns an open
        :class:`McpHttpStream`; the caller reads a bounded
        number of events from it and closes it.

        Fail-closed: a closed client, an HTTP error (405
        included — the server offers no standalone stream),
        a redirect, or a non-SSE answer is a typed error,
        never a silent empty stream. The stream itself is
        UNGOVERNED transport: messages on it are counted
        and set aside, never answered, never executed."""
        if self._closed:
            raise McpProtocolError(
                "the client is closed; no stream can be "
                "opened")
        resume_from = last_event_id if last_event_id is not None \
            else self.last_event_id
        headers = {"Accept": "text/event-stream"}
        if self.session_id:
            headers["Mcp-Session-Id"] = self.session_id
        if self.protocol_version:
            headers["MCP-Protocol-Version"] = \
                self.protocol_version
        if resume_from is not None:
            headers["Last-Event-ID"] = str(resume_from)
        budget = self.timeout if timeout is None else timeout
        if not isinstance(budget, (int, float)) \
                or isinstance(budget, bool) or budget <= 0:
            raise ValueError("timeout must be a positive number "
                             "of seconds")
        request = urllib.request.Request(
            self.url, method="GET", headers=headers)
        response = self._send(request, "GET (standalone stream)",
                              float(budget))
        try:
            status = getattr(response, "status", 200)
            content_type = (response.headers.get(
                "Content-Type") or "").lower()
            if status != 200 or \
                    "text/event-stream" not in content_type:
                raise McpProtocolError(
                    f"server answered the standalone GET "
                    f"stream request with HTTP {status} / "
                    f"Content-Type {content_type!r}, not an "
                    f"SSE stream: no standalone stream is "
                    f"offered (fail closed)")
            self._capture_session(response)
        except Exception:
            try:
                response.close()
            except Exception:
                pass
            raise
        return McpHttpStream(self, response, float(budget))

    def terminate_session(self) -> bool:
        """Terminate the server-side session explicitly
        (SI-151): send one DELETE to the endpoint carrying
        the session header. Returns True only when the
        server accepted the DELETE (HTTP 200/202/204).
        Returns False when there is no session to terminate
        or the session was already terminated — never a
        faked success. Typed transport errors raise. On
        success the client is closed: a terminated session
        carries no further requests."""
        if self.session_id is None or self.session_terminated:
            return False
        headers = {}
        if self.session_id:
            headers["Mcp-Session-Id"] = self.session_id
        if self.protocol_version:
            headers["MCP-Protocol-Version"] = \
                self.protocol_version
        request = urllib.request.Request(
            self.url, method="DELETE", headers=headers)
        response = self._send(request, "DELETE (session "
                                       "termination)",
                              self.timeout)
        try:
            status = getattr(response, "status", 200)
            if status not in (200, 202, 204):
                raise McpProtocolError(
                    f"server answered session termination "
                    f"with HTTP {status}, not an acceptance")
            try:
                response.read(_MAX_BODY_BYTES + 1)
            except Exception:
                pass
        finally:
            try:
                response.close()
            except Exception:
                pass
        self.session_terminated = True
        self._closed = True
        return True

    def close(self) -> None:
        """Mark the client closed. By default no
        session-termination DELETE is sent (the SI-140
        behaviour): the server-side session, if any, is
        left to expire. When the client was constructed
        with ``terminate_on_close=True``, close attempts
        :meth:`terminate_session` once; a failure is
        recorded on :attr:`termination_error`, never
        reported as a success. Idempotent."""
        if self._closed:
            return
        self._closed = True
        if self._terminate_on_close and self.session_id \
                and not self.session_terminated:
            # terminate_session() checks _closed via _send
            # path only — it sends directly, so temporarily
            # reopen for this one act.
            self._closed = False
            try:
                self.terminate_session()
            except Exception as e:  # recorded, not hidden
                self.termination_error = \
                    f"{type(e).__name__}: {e}"
                self._closed = True

    def __enter__(self) -> "McpHttpClient":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


class McpHttpStream:
    """One open standalone GET stream (SI-151), returned by
    :meth:`McpHttpClient.open_stream`. Reading is bounded:
    :meth:`read_events` returns after at most
    ``max_events`` dispatched events, at EOF, or raises
    :class:`McpTimeoutError` if the server holds the
    stream open past the timeout without completing an
    event — an idle open stream is never reported as
    events that did not arrive.

    Every decoded message is appended to the owning
    client's ``notifications`` (counted and set aside,
    never answered — including server-initiated requests,
    which carry an ``id`` and a ``method`` and are still
    never answered) and also returned to the caller.
    Every event ``id:`` updates the client's
    ``last_event_id`` resumption token."""

    def __init__(self, client: McpHttpClient, response,
                 timeout: float):
        self._client = client
        self._response = response
        self.timeout = timeout
        self._closed = False
        self.events_seen: int = 0

    @property
    def last_event_id(self) -> str | None:
        return self._client.last_event_id

    @property
    def closed(self) -> bool:
        return self._closed

    def read_events(self, max_events: int = 100) -> list:
        """Read up to ``max_events`` events; returns the
        decoded messages received in this call (possibly
        fewer at EOF, possibly empty only at immediate
        EOF). Raises the client's typed errors on a
        non-JSON payload, an over-cap line, or a timeout."""
        if not isinstance(max_events, int) \
                or isinstance(max_events, bool) \
                or max_events <= 0:
            raise ValueError("max_events must be a positive "
                             "integer (reads are bounded)")
        if self._closed:
            raise McpProtocolError(
                "the stream is closed; no further events "
                "can be read")
        received: list = []
        data_lines: list = []
        event_id: list = [None]

        def dispatch():
            if event_id[0] is not None:
                self._client.last_event_id = event_id[0]
                event_id[0] = None
            if not data_lines:
                return None
            payload = "\n".join(data_lines).strip()
            data_lines.clear()
            if not payload:
                return None
            try:
                decoded = json.loads(payload)
            except json.JSONDecodeError as e:
                raise McpProtocolError(
                    f"server sent a non-JSON SSE data "
                    f"payload on the standalone GET stream: "
                    f"{payload[:200]!r} ({e})") from e
            if not isinstance(decoded, dict):
                raise McpProtocolError(
                    f"server sent a non-object SSE message "
                    f"on the standalone GET stream: "
                    f"{payload[:200]!r}")
            # Counted and set aside, never answered — the
            # SI-140 rule, on this stream too.
            self._client.notifications.append(decoded)
            self.events_seen += 1
            return decoded

        try:
            while len(received) < max_events:
                line = self._response.readline(
                    _MAX_SSE_LINE_BYTES + 1)
                if not line:
                    message = dispatch()
                    if message is not None:
                        received.append(message)
                    self.close()
                    break
                if len(line) > _MAX_SSE_LINE_BYTES:
                    raise McpProtocolError(
                        f"server sent an SSE line over the "
                        f"{_MAX_SSE_LINE_BYTES}-byte cap on "
                        f"the standalone GET stream")
                text = line.decode(
                    "utf-8", errors="replace").rstrip("\r\n")
                if text == "":
                    message = dispatch()
                    if message is not None:
                        received.append(message)
                    continue
                if text.startswith(":"):
                    continue  # SSE comment / keep-alive
                if text.startswith("data:"):
                    data = text[len("data:"):]
                    if data.startswith(" "):
                        data = data[1:]
                    data_lines.append(data)
                elif text.startswith("id:"):
                    value = text[len("id:"):].strip()
                    if value:
                        event_id[0] = value
                # event:/retry: fields are parsed past.
        except (TimeoutError, socket.timeout) as e:
            raise McpTimeoutError(
                f"server at {self._client.url!r} did not "
                f"complete a standalone-stream event within "
                f"{self.timeout:g}s") from e
        return received

    def close(self) -> None:
        """Close the stream response. Idempotent. Sends
        nothing: closing a stream is not session
        termination (see terminate_session)."""
        if self._closed:
            return
        self._closed = True
        try:
            self._response.close()
        except Exception:
            pass

    def __enter__(self) -> "McpHttpStream":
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
