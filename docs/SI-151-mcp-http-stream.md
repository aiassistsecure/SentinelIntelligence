# SI-151 / MCP-HTTP-STREAM-1 — standalone GET stream and session resumption for the governed MCP HTTP transport

SI-140 (MCP-HTTP-1) shipped the governed MCP call over
streamable HTTP and named, under "What is still NOT
built", exactly the two items this slice builds: **no
standalone GET stream** and **no session resumption**
(no `Last-Event-ID` replay, no resumable streams, and no
session-termination DELETE on close). Roadmap 6 item 2
adopts them as SI-151. The governance story is
unchanged, on purpose: this is the same transport in
`si/gaia/mcp_http.py`, grown — not a parallel path.

## What is built

- **Standalone GET stream** —
  `McpHttpClient.open_stream()` issues a GET to the same
  one operator-supplied endpoint, with
  `Accept: text/event-stream`, the `Mcp-Session-Id` and
  `MCP-Protocol-Version` headers when they exist, and
  `Last-Event-ID` when a resumption token is known. It
  returns an `McpHttpStream`; `read_events(max_events)`
  reads a bounded number of events (an explicit positive
  cap; EOF closes the stream; the client's timeout
  bounds a held-open stream — an idle stream raises
  `McpTimeoutError`, it is never reported as events that
  did not arrive). Messages received are handled by
  exactly the SI-140 rule: decoded, appended to
  `client.notifications` (counted and set aside), and
  returned to the caller — **never answered and never
  acted on**. A server-initiated request on the stream
  (it carries an `id` and a `method`) is set aside like
  any notification; the tests prove from the fixture's
  POST log that no answer is ever sent. Fail-closed: a
  closed client, an HTTP error (405 included — the
  server offers no standalone stream), a refused
  redirect, or a 200 answer that is not an SSE stream is
  a typed protocol/client error, never a silent empty
  stream.
- **Resumption tokens, kept separate by stream.** Every
  SSE event `id:` on the standalone GET stream updates
  `client.last_event_id` — the token a later GET stream
  sends as `Last-Event-ID` so the server can replay what
  was missed after a disconnect. Event ids arriving on
  POST *response* streams are tracked separately as
  `client.response_stream_last_event_id` and are never
  used as the GET stream's token: a server may number
  its streams independently, and mixing the two would
  silently skip events (the first SI-151 test fixture
  demonstrated exactly that failure before the trackers
  were separated; the separation is pinned by a test).
  An explicit `open_stream(last_event_id=...)` wins over
  the tracked token. Replay completeness is the
  **server's** claim: the client records the ids it
  actually received and claims nothing about events it
  never saw.
- **Session resumption across client instances** — a new
  client constructed with `session_id=<prior id>` and
  `resume_session=True` adopts the prior session: it
  sends **no** new `initialize` (the session was already
  initialized server-side), re-runs `tools/list`
  discovery, and continues the session (including a raw
  `tools/call` and GET streams under the resumed
  session). The optional `protocol_version=` is carried
  only in this mode — a fresh session negotiates its
  own. Fail-closed throughout: resuming without an id,
  supplying an id without `resume_session=True`, or
  supplying a protocol version outside resume mode are
  all `ValueError` before any request; a session the
  server has forgotten fails discovery with the typed
  transport errors — no silent fresh session is started
  under the old id.
- **Session termination** —
  `McpHttpClient.terminate_session()` sends one DELETE
  to the endpoint carrying the session header, returns
  `True` only when the server accepts it (HTTP
  200/202/204), closes the client on success, and
  returns an honest `False` — with no DELETE sent — when
  there is no session or it was already terminated.
  `close()` keeps the SI-140 default: **no DELETE is
  sent** and the session is left to expire. Termination
  on close is opt-in (`terminate_on_close=True`); a
  failure on that path is recorded on
  `client.termination_error`, never reported as a
  success.

## Resolution discipline: identical, not parallel

Nothing about governance moved:

- SI-132 pricing (`governed_call`) and SI-138 execution
  (`execute_resolved_mcp_call`) are unmodified and still
  construct their own fresh `McpHttpClient` — they do
  not resume sessions, and no resumed or streamed state
  enters a governed act. The gate still prices, the
  journal still records, an escalation still requires a
  journaled admit-after-review resolution verified
  against the journal before any server contact, and
  execution is still exactly one `tools/call` with
  exactly the journaled arguments.
- The raw paths stay raw: a resumed client's `call_tool`
  and the GET stream are UNGOVERNED transport, exactly
  like SI-140's raw `call_tool` — they journal nothing,
  execute nothing on the stream, and no Gaia act may use
  them as one.
- SI-151's own tests re-prove the discipline on the
  grown transport: governed pricing over a client that
  has already used the GET stream still journals +
  ESCALATEs with no `tools/call` on the wire, and
  governed execution still refuses with zero wire contact
  before resolution and dedups after exactly one call.

## Server identity: unchanged from SI-140

The journal still holds only the server label, the tool
name, and the arguments — never the URL, and now also
never a session id or an event id: both are transport
state, never journaled, never treated as identity. A
resumed session inherits exactly the trust of the
session it resumes: the label check was performed by
the governed paths against a fresh handshake, and
resumption adds no identity claim of its own. Plain
`http://` still provides no transport authentication
and no confidentiality, and `https://` still adds
exactly Python's default TLS verification — see
SI-140's statement, which this slice does not widen.
No credentials exist in this slice either: no bearer
tokens, no API keys, no client certificates, no OAuth,
and URL userinfo is still refused before any request.

## What is still NOT built

- **No answering of server-initiated requests** — no
  sampling / roots / elicitation, on any stream, as
  before. They are counted and set aside.
- **No authorization flow** (no OAuth, no tokens), no
  multi-server fan-out, one server per client instance —
  the SI-132 limits, inherited.
- **No automatic execution on resolution** — unchanged.
- **No cross-instance stream-token persistence**: a
  resumption token survives only in the client's memory;
  a new instance must be handed the token explicitly
  (`open_stream(last_event_id=...)`). Nothing is written
  to disk or to a journal to carry it.
- **Performance is UNMEASURED.** No latency or
  throughput figures are claimed for the GET stream or
  for resumption.

## Tests

`tests/test_gaia_si151_mcp_http_stream.py` (19 tests),
against local fixture servers on localhost only
(`http.server` on an ephemeral port; no external network
servers): POST-stream event-id tracking (kept separate
from the GET token); GET-stream delivery of notifications
and a server-initiated request, all set aside with a
POST-log proof nothing was answered; bounded reads that
continue on one stream; replay of only the missed events
on reopen (the fixture records the `Last-Event-ID` it
received); an explicit token winning over the tracked
one; 405 and hanging-stream fail-closed behaviour;
session resumption across instances with a wire-log proof
of no second `initialize`; forgotten-session refusal;
resume-argument validation; DELETE termination (exactly
once, honest `False` cases, opt-in on close, SI-140's
no-DELETE default preserved); and the two governance
re-proofs above. The SI-140, SI-132, and SI-138 suites
pass unmodified alongside it — stdio behaviour and the
SI-140 HTTP behaviour are unchanged.
