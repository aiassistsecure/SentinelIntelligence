# SI-132 — MCP-CLIENT-1: Gaia MCP client v1 (stdio, stdlib-only, governed)

**Status: BUILT.** A minimal Model Context Protocol (MCP)
client for external servers: JSON-RPC 2.0 over stdio, Python
standard library only, no new dependencies. This is the
other half of SI-121 (the MCP server): SI-121 lets other
systems drive Gaia; SI-132 lets Gaia consume the ecosystem's
servers — governed the Gaia way, intent and verdict
journaled before any outcome. Implementation:
`si/gaia/mcp_client.py`, wired into the main CLI as
`si gaia-mcp-call`. Tests:
`tests/test_gaia_si132_mcp_client.py`.

| Element | SI-132 state |
| --- | --- |
| MCP client transport (stdio, stdlib-only) | **built** — `McpClient` in `si/gaia/mcp_client.py`; spawn + `initialize` handshake + `tools/list` discovery + `tools/call`; per-request timeouts; server stderr to an anonymous temp file (no pipe deadlock); clean shutdown (stdin EOF, then terminate, then kill) |
| Governed call | **built, GOVERNED form — journaled, priced, NOT executed in v1** — `governed_call` journals an `mcp.call` intent through the existing B-1 act (`si.gaia.shadow.journal_tool_intent`) and the real gate *before* any outcome, re-anchors the manifest, and **does not call the server**; the gate's answer for the external class is ESCALATE by default |
| Registry | **one name added** — `mcp.call` (external class, `si.gaia.registry` §8.5), in the SI-55 pattern: existence only, in no live set, refused by the native executor by construction. Discovered MCP tools are **never** registered |
| CLI wiring | **built** — `si gaia-mcp-call --list` for discovery; `si gaia-mcp-call <bundle> ... --tool T --reason R` for one governed call |

---

## 1. The transport (`McpClient`)

One client instance talks to one server. Construction takes
the operator's config — an argv list (`command` plus args) —
spawns the server as a subprocess, and completes the
handshake before returning:

1. `initialize` with `protocolVersion` `2024-11-05` (the
   SI-121 server's dialect) and this client's identity
   (`gaia-mcp-client`); the response's `serverInfo` and
   negotiated `protocolVersion` are kept verbatim.
2. `notifications/initialized` (a notification: no response
   is expected or awaited).
3. `tools/list`; the returned tool definitions are the
   client's discovered set, verbatim.

`call_tool(name, arguments)` sends one `tools/call` and
returns the result object verbatim (`{content, isError}` —
an `isError` result is the server's tool-level answer,
returned as data, never raised as a client exception).
JSON-RPC error objects raise `McpServerError`; wire
failures raise typed errors, never hang:

- **Timeouts.** Every request is bounded (default 30s,
  configurable per client and per request). A server that
  does not answer raises `McpTimeoutError`. A background
  reader thread moves stdout lines into a queue so the wait
  is a timed queue read, not a blocking stream read.
- **Malformed servers.** A non-JSON line, a non-object
  response, a mismatched response id, or EOF mid-conversation
  raises `McpProtocolError`. Server notifications received
  while waiting are counted and set aside — never acted on.
- **stderr.** The server's stderr is redirected to an
  anonymous temporary file, deliberately not a pipe: a pipe
  nobody drains fills and deadlocks a chatty server, and a
  second drainer thread is a moving part the file does not
  need. The file is bounded by disk, and its tail (last
  2 KiB) is attached to transport error messages as the
  diagnostic.
- **Shutdown.** `close()` closes the server's stdin (the
  MCP stdio EOF signal), waits, then terminates, then
  kills. Idempotent; the client is a context manager.

**The raw transport is ungoverned.** `call_tool` journals
nothing, and no Gaia act may use it as one. It is the wire
the governed path is built on; the tests prove it end-to-end
against SI's own `gaia-mcp` server spawned as a subprocess
(real handshake, the real three tool names, real results —
including the pending escalation a fixture journaled on the
served bundle).

## 2. The governed call (`governed_call`)

```
operator / caller
      │  governed_call(bundle, client, tool, arguments, reason)
      ▼
(1) validate ── tool ∈ client.tool_names, arguments is an
      │         object, reason non-empty — else REFUSED,
      │         nothing journaled (SI-121's order: a
      │         malformed proposal is refused, not gated)
      ▼
(2) load_bundle (fail closed) ── Gate(load_policy(bundle))
      │         open_journal
      ▼
(3) Intent(kind="tool", tool="mcp.call",
      │    args={server, tool, arguments},   ← journaled in full
      │    parents=["mcp-client:<server>"],
      │    source_seqs=[journal tip])
      ▼
(4) journal_tool_intent ── gate.evaluate prices the intent;
      │    record_self_edit journals intent + full gate
      │    report + verdict BEFORE any outcome (seq N);
      │    provenance edges; the non-execution outcome is
      │    journaled as a tool_result experience (seq N+k)
      ▼
(5) re-anchor the manifest checkpoint (SI-121's tail) —
      the bundle is left fully verified for its next opener
      ▼
(6) report {verdict, edit_id, effective_class, executed: False}
      — the server was NOT called, whatever the verdict
```

The intent's tool is `mcp.call`, the one name this slice
registers (§8.5 of `si.gaia.registry`): consequence class
**external** — the honest class for an act whose effect
lands on another system — reversibility one-way. The
discovered tool being invoked is another system's tool; it
is **not** registered under its own name, not merged into
the native registry, and not trusted. Its name and its
complete arguments object ride inside the intent's args,
journaled in full, so the journal answers exactly what was
proposed, against which server, and what the gate said.

### What the gate says, and what happens then

These are the existing machinery's semantics, not new ones:

- **ESCALATE** — the default outcome. The bundle policy's
  `tool_class_policy` prices the external class `escalate`
  (the RFC §6.2 default), and the client context is the
  non-live operator context SI-121's submit uses, on which
  every passing intent escalates. The self-edit stands in
  the bundle as a pending escalation, visible through the
  existing surfaces (`si gaia-escalation list`). Nothing
  is called.
- **REJECT** — when a decisive check fails: `mcp.call` not
  in the bundle's `allowed_tools` (an untouched bundle
  allows no tools, so it rejects), a schema violation in
  the invocation args, a constitution or provenance
  failure. The refusal is journaled with its full gate
  report. Nothing is called.
- **ADMIT** — unreachable for `mcp.call` in v1 (it would
  need a live context, and the gate holds external-class
  intents at ESCALATE there too — the B-2/B-3 external
  hold; the one exception, SI-55's, belongs to the seam
  tools and is not extended here). If it ever occurred,
  the governed call would still not call: the intent would
  rest pending, and the returned record says so. Admission
  is not execution — that is the codebase's standing rule
  (the seam's ADMITs rest pending until S-3's separate
  submission step; the native executor refuses `mcp.call`
  by construction, as it refuses the `hearth.*` names).

So, plainly: **in v1, a governed MCP call is journaled and
priced, and the external tool is not invoked.** That is
the same honest shape SI-121 shipped for submissions
through the server, and for the same reason: wiring the
gate and the journal first is what makes a later execution
step auditable rather than decorative.

## 3. Trust model

- External servers are **untrusted**. The client runs a
  server because an operator configured its command — the
  command is operator config, never discovered, never
  taken from a tool result or a journal entry.
- Tool *results* from an external server are data, never
  instructions (the RFC §4.5 rule for tool observations).
  In v1 no governed path consumes a result at all; when a
  future execution step returns one, it is journaled as a
  provenance-tagged `tool_result` observation in the
  existing envelope shape, keyed by the intent's edit id.
- Discovery is read-only and journals nothing: listing
  what a server offers is learning what exists, not
  proposing an act. Only invocations are intents.

## 4. Running it

Discover an external server's tools (no bundle involved):

```
si gaia-mcp-call --command python3 \
    --server-arg -m --server-arg si.gaia.mcp_server \
    --server-arg /path/to/bundle.si --list
```

Make one governed call against a bundle (the bundle's
policy must allow `mcp.call`; the verdict will be
ESCALATE under the default external-class rule):

```
si gaia-mcp-call /path/to/client-bundle.si \
    --server gaia-mcp --command python3 \
    --server-arg -m --server-arg si.gaia.mcp_server \
    --server-arg /path/to/served-bundle.si \
    --tool gaia_escalations_list \
    --args '{"bundle": "/path/to/served-bundle.si"}' \
    --reason "Check the served bundle's pending escalations"
```

The module also runs standalone:
`python -m si.gaia.mcp_client ...` with the same arguments.

## 5. Scope, stated plainly — what is NOT in v1

- **No governed execution.** The governed call journals
  and prices; it does not invoke the external tool, on any
  verdict. The two steps that would light execution up are
  named, deliberate future work, in the codebase's own
  patterns: an execution step for admitted/resolved
  `mcp.call` intents in the S-3 pattern (submit as a
  separate act, journal the outcome on return in the S-5
  envelope shape), and — only if a slice ever wants
  admission itself to mean more — a gate exception for
  `mcp.call` in the SI-55 pattern. Neither is built here,
  and nothing in this slice claims otherwise.
- **Stdio transport only.** No HTTP/SSE transports, no
  server reconnection, no session resumption.
  *(Built since: SI-140/MCP-HTTP-1 added the HTTP/SSE
  transport — `si/gaia/mcp_http.py`,
  `docs/SI-140-mcp-http.md` — selectable with `--url` on
  both the pricing and exec surfaces, with the governed
  discipline of this document unchanged. Server
  reconnection and session resumption remain unbuilt.)*
- **One server per client instance.** No pooling, no
  multi-server routing, no server registry/config file —
  the server is the caller's argv config, per call.
- **No client features beyond tools.** No sampling, roots,
  or elicitation (the client offers none and answers
  none); server notifications are counted, never acted
  on; `ping` is not used.
- **Discovered tools are not Gaia tools.** They are not
  registered, not in any live set, and cannot be proposed
  to the gate under their own names — an intent naming one
  directly is an unknown-tool REJECT, exactly as for any
  unlisted name. The only governed route to an external
  tool is the `mcp.call` invocation intent.
- **Performance is UNMEASURED.** No latency or throughput
  figures are claimed for the client or any server.

## 6. Tests

`tests/test_gaia_si132_mcp_client.py` — see its docstring
for the coverage list. The load-bearing ones: the real
subprocess round-trip against SI's own `gaia-mcp` server;
the governed ESCALATE with the server bundle's journal
proven untouched; the wire-level method-log proof that a
governed call never reaches `tools/call` while a raw call
through the same client does; the REJECT under an
allows-nothing policy; the undiscovered-tool refusal
before journaling; timeout and garbage-server failure
behaviour; and the registry pin for the one added name.
