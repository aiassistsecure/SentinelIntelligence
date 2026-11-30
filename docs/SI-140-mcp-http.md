# SI-140 / MCP-HTTP-1 — HTTP/SSE transport for governed MCP calls

SI-132 (MCP-CLIENT-1) shipped the governed MCP call over
stdio only, and SI-138 (MCP-EXEC-1) shipped governed
execution after an operator escalation resolution, also
over stdio only. Both docs named the HTTP/SSE transport
as NOT built and assigned it to SI-140. This slice builds
that transport, and nothing else: the governance story is
unchanged, on purpose.

Code: `si/gaia/mcp_http.py` (new transport);
`si/gaia/mcp_client.py` and `si/gaia/mcp_exec.py` gain a
`--url` alternative to `--command` in their CLIs (wired
identically in `si/cli.py`).

## What is built

- **`McpHttpClient`** — an MCP JSON-RPC 2.0 client over
  streamable HTTP, Python standard library only, no new
  dependencies. It exposes exactly the transport surface
  the governed paths already consume from the stdio
  client: construction performs the `initialize`
  handshake and `tools/list` discovery (or raises), and
  the client carries `server_name`, `server_info`,
  `protocol_version`, `tools`, `tool_names`,
  `notifications`, plus `call_tool()` and `close()`.
  Because the surface is the same, SI-132's
  `governed_call` and SI-138's exec act needed no
  governance changes at all — only transport selection.
- **Wire shape.** Every message is an HTTP POST to the
  one operator-supplied endpoint URL, with
  `Accept: application/json, text/event-stream`. A
  response is either a single `application/json` JSON-RPC
  message, or a `text/event-stream` (SSE) stream: events
  are parsed incrementally, multi-line `data:` payloads
  are joined per the SSE spec, comment lines are ignored,
  and the client returns as soon as the response matching
  the outstanding request id arrives. Server
  notifications received on a response stream are counted
  and set aside, never acted on — the stdio rule.
- **Session handling.** If the server assigns a session
  (`Mcp-Session-Id` on the `initialize` response), the
  client echoes it on every later request, and echoes the
  negotiated protocol version in the
  `MCP-Protocol-Version` header. Both are transport
  state, never journaled, never treated as identity.
- **Fail-closed wire behaviour.** Every request is
  timeout-bounded (a hung server fails, it does not hang
  the client); response bodies are size-capped; HTTP
  error statuses and refused redirects are
  `McpProtocolError`, unreachable servers are
  `McpClientError`, timeouts are `McpTimeoutError`,
  JSON-RPC error objects are `McpServerError` — the
  stdio client's typed errors, reused. Redirects are
  **never followed**: a redirect would silently move the
  call to an endpoint the operator never supplied.
- **Governed pricing over HTTP (SI-132, unchanged
  discipline).** `si gaia-mcp-call <bundle> --url URL
  --tool T --args JSON --reason R` connects over HTTP,
  journals the invocation as an `mcp.call` intent (server
  label, tool, arguments in full — the journaled record
  is byte-for-byte the SI-132 shape), prices it with the
  real gate, and **does not call the server**: the wire
  shows initialize + tools/list and no `tools/call`.
  Pricing alone never executes, on either transport.
- **Governed execution over HTTP (SI-138, unchanged
  discipline).** `si gaia-mcp-exec <bundle> <intent_seq>
  --url URL --operator NAME` is the same separate
  operator act: it folds and verifies the intent (named
  operator, `mcp.call` only, journaled
  admit-after-review resolution with its ticket verified
  against the journal, intent standing `queued`,
  well-formed journaled invocation) **before any server
  is contacted** — a refusal journals nothing and sends
  nothing, which the tests prove from the fixture's
  method log. It then connects without a requested name,
  checks the handshake-resolved identity against the
  journaled label and the journaled tool against the
  discovered tools, performs **exactly one** `tools/call`
  with the journaled arguments (the CLI has no
  `--tool`/`--args` flags on this transport either), and
  journals the outcome as a `tool_result` in the
  executor's shape, now also naming the transport and the
  operator-supplied URL. Exactly-once semantics are
  SI-138's, verbatim: a second act dedups against the
  journaled outcome and contacts no server; a transport
  failure *of the call* is journaled as the outcome and
  spends the shot; spawn/handshake/identity failures
  journal nothing and spend nothing. Transport selection
  itself is fail-closed: `--url` and `--command` are
  mutually exclusive in every parser, and the act refuses
  both/neither after verification, before any contact.

## Server identity: what the transport can and cannot verify

Stated as plainly as SI-138 stated it for stdio:

- The journal holds only the server **label** (the
  handshake-resolved `serverInfo.name` at pricing time),
  the tool name, and the arguments — **not** the URL. The
  URL at pricing/exec time is operator-supplied config,
  labelled as such in code, CLI help, and every report
  (`server_binding`).
- The binding check is the label check, unchanged:
  pointing `--url` at a server that reports a different
  name does not execute.
- Plain `http://` provides **no transport authentication
  and no confidentiality**. The label is a self-reported
  name any server at that URL can claim; a different
  server reporting the same name is indistinguishable by
  this check, and a network intermediary can read or
  alter the traffic. That is the operator's
  responsibility — the same trust model as the operator's
  stdio command, with a weaker wire.
- `https://` adds exactly what Python's default TLS
  verification provides: encryption, and a peer
  certificate valid for the URL's hostname. That binds
  the connection to whoever legitimately controls that
  hostname's certificate. It does **not** prove the
  server is the one the gate priced beyond the label
  check, and this slice claims nothing more for it.
- No credentials exist in this slice: no bearer tokens,
  no API keys, no client certificates, no OAuth. A URL
  carrying userinfo (`user:pass@host`) is refused before
  any request, so a credential cannot ride into a config
  surface, a journal entry, or a report by this route.
  URLs are likewise refused pre-request for a non-http(s)
  scheme, a missing host, a fragment, or a malformed
  port.

## What is still NOT built

- **No standalone GET stream.** Server-initiated requests
  and notifications outside a POST response are not
  received; a server-sent request message on a POST
  response stream is counted and set aside, never
  answered. No sampling / roots / elicitation, as before.
- **No session resumption**: no `Last-Event-ID` replay,
  no resumable streams, and no session-termination
  DELETE on close — a server-side session is left to
  expire.
- **No authorization flow** (no OAuth, no tokens), no
  multi-server fan-out, one server per client instance —
  the SI-132 limits, inherited.
- **No automatic execution on resolution** — unchanged:
  resolving an escalation executes nothing; a named
  operator runs the exec act.
- **Performance is UNMEASURED.** No latency or throughput
  figures are claimed for this transport.

## Tests

`tests/test_gaia_si140_mcp_http.py` (24 tests), against
local fixture servers on localhost only
(`http.server` on an ephemeral port; no external network
servers): JSON-mode and SSE-mode round-trips (including a
notification-before-response and a response split across
two `data:` lines); session-id assignment and echo proven
by a fixture that refuses un-echoed requests; governed
pricing over HTTP with a wire-log proof of no
`tools/call`; governed execution over HTTP — refusal with
zero wire contact before resolution, exactly one
`tools/call` with exactly the journaled arguments after
admit-after-review, dedup on the second act; a call
transport failure journaled and spending the shot;
identity-mismatch refusal before any call; fail-closed
URL validation; garbage/hang/HTTP-error/redirect wire
behaviour; and CLI parser coverage for `--url` on both
surfaces. The SI-132 and SI-138 suites pass unmodified
alongside it — stdio behaviour is unchanged.
