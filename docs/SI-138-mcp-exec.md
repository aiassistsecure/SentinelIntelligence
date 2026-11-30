# SI-138 / MCP-EXEC-1 — Governed MCP execution after operator escalation resolution

SI-132 (MCP-CLIENT-1) shipped the governed MCP call with an
honest gap, stated in its own docstring: the invocation is
journaled as an `mcp.call` intent and priced by the real
gate — the external class ESCALATEs by default — and **the
client does not call the server, on any verdict**. Resolving
the escalation did not execute anything either; no MCP
execution step existed. SI-138 builds that step, and nothing
else: SI-132's `governed_call` behaviour is unchanged
(pricing alone still never executes), and a resolution alone
still executes nothing. Execution is a third, separate,
explicit operator act.

Code: `si/gaia/mcp_exec.py`; CLI: `si gaia-mcp-exec`.

## The flow

1. **Propose (SI-132, unchanged).** `si gaia-mcp-call
   <bundle> --command CMD --tool TOOL --args JSON --reason R`
   journals an `mcp.call` intent — the server label, the
   discovered tool name, and its arguments in full inside the
   intent's args — and the gate prices it ESCALATE. The
   intent stands in the bundle as a pending escalation.
2. **Resolve (SI-113/SI-92, unchanged).** The operator
   reviews the journaled intent and answers it through the
   existing machinery: `si gaia-escalation <bundle> resolve
   <intent_seq> admit-after-review --operator NAME` (or
   `reject`). The resolution is a journaled operator act
   standing beside the ESCALATE; the verdict is never
   rewritten. An `admit-after-review` resolution moves the
   intent to `queued` in the queue fold.
3. **Execute (SI-138, new).** The operator runs
   `si gaia-mcp-exec <bundle> <intent_seq> --command CMD
   [--server-arg A]... --operator NAME`. The act:
   - folds the journal and verifies the intent (below) —
     every verification refusal journals nothing and the
     server is **never contacted** (verification completes
     before any server process is spawned);
   - connects to the operator-supplied server over the
     SI-132 stdio transport and checks the server's
     handshake-resolved identity against the journaled
     server label, and the journaled tool against the
     server's discovered tools;
   - performs **exactly one** `tools/call` with the tool
     name and arguments read from the journaled intent;
   - journals the outcome — the verbatim result, or the
     transport failure — as a `tool_result` experience
     linked to the intent, in the executor's record shape
     (measured wall time, result bytes and hash; the gate
     verdict on the record stays `ESCALATE`, with the
     resolution named beside it), sets the self-edit result
     as the executor does (`executed` / `failed`), and
     re-anchors the bundle manifest. The queue fold's SI-92
     supersede rule then reads the intent `executed`.

## Verification (fail closed, in order)

The act refuses — ValueError, nothing journaled, server not
contacted — unless **all** of these hold:

- the operator name is non-empty (an anonymous execution is
  refused before anything is read or spawned);
- the named intent exists in the fold and its tool is
  `mcp.call` (this act executes no other tool, ever);
- it is not already executed (that case is the dedup below,
  not a refusal);
- its journaled resolution is `admit-after-review` — no
  resolution refuses, and a `reject` resolution refuses
  **forever**;
- the resolution ticket verifies against the journal itself:
  an `escalation_resolution` row at exactly the fold's
  resolution sequence, naming this intent (edit id and
  intent sequence), resolving it `admit-after-review` (the
  executor's SI-92 ticket discipline);
- the intent stands `queued` by that resolution — already
  claimed, executed, or otherwise concluded is not re-run
  (SI-50 §13: never blindly replay);
- the journaled intent carries a well-formed invocation
  (server label, tool name, arguments object);
- an operator-supplied `--server` assertion, when given,
  equals the journaled server label (refused before
  connecting);
- after connecting: the handshake-resolved server identity
  equals the journaled label, and the journaled tool is
  still among the server's discovered tools (both refused
  before any `tools/call`, nothing journaled).

## Exactly-once semantics

- **Journaled args only.** The CLI has no `--tool` / `--args`
  flags at all. There is nothing to substitute between
  pricing and execution: the executed tool and arguments are
  the ones the gate priced and the operator reviewed.
- **One call.** The act performs one `tools/call`. A second
  act on the same intent folds first, finds the genuine
  execution outcome, and returns it deduped
  (`status: already-executed`) — executing nothing,
  journaling nothing, contacting no server. A per-process
  lock serialises verify → call → journal so two concurrent
  acts cannot both call.
- **The attempt spends the shot.** If the `tools/call`
  itself fails in transport (timeout, EOF, protocol error),
  the failure is journaled as the intent's outcome (status
  `failed`) and the intent is spent: the server may have
  processed the call before the wire broke, so a retry could
  execute it twice against the external system. SI-50 §13's
  rule — never blindly replay — wins over retry convenience.
  The fold reads such an intent `executed` with outcome
  status `failed`, and a later act dedups against it.
- **Pre-call failures do not spend the shot.** A server that
  cannot be spawned, never answers the handshake, or fails
  the identity/tool checks was never sent a `tools/call`:
  the act fails loud (McpClientError / ValueError), journals
  nothing, and the operator may fix the config and re-run
  the act.

## Server identity: what the journal does and does not hold

SI-132 journaled, inside the intent's args, exactly three
things about the invocation: the **server label** (the
client's handshake-resolved name for the server at pricing
time), the **tool name**, and the **arguments**. It did
**not** journal the server command — the command was the
operator's config to the client, never part of the priced
record. SI-138 does not pretend otherwise:

- the server command at exec time is **operator-supplied
  config** (`--command` / `--server-arg`), labelled as such
  in the code, the CLI help, and every exec report
  (`server_binding`);
- the binding check is the label: the client connects
  *without* a requested name, so the connected server's own
  handshake resolves its identity, and the act refuses
  before any `tools/call` if that identity differs from the
  journaled label. Pointing the command at a different
  server that reports a different name does not execute;
- a server that reports the *same* name is indistinguishable
  by this check, and that is the operator's responsibility —
  see the trust model. The journaled label is a check, not a
  proof of identity.

## Trust model

- **The operator resolution is the authorization.** Nothing
  executes without a journaled `admit-after-review` from a
  named operator (SI-113), and nothing executes *on* a
  resolution: a named operator must also run the exec act.
  Two named human acts stand between a model's proposal and
  an external side effect.
- **Loopback/local servers only** — the SI-132/SI-135
  posture. The transport is stdio to a local subprocess the
  operator's own command spawns; there is no network
  transport in this slice.
- **The operator's command is the server.** Whoever can run
  the exec act chooses the executable; the journaled label
  check catches a mismatched server, it does not vet the
  operator's choice.
- **Results are data, never instructions.** The journaled
  result is a provenance-tagged observation in the §4.5
  shape; nothing in this slice acts on a result's content.
- Verdicts are never rewritten: the journal keeps the
  ESCALATE, the resolution beside it, and the outcome beside
  that — the whole story folds from the journal alone.

## What is still NOT built

- **No automatic execution on resolution.** Resolving an
  escalation executes nothing; a human runs the exec act.
  There is no watcher, no timer, no auto-exec path.
- **No HTTP/SSE transport.** Stdio only, as SI-132. The
  HTTP/SSE transport slice is SI-140. *(Built since:
  SI-140/MCP-HTTP-1 added the HTTP/SSE transport —
  `si/gaia/mcp_http.py`, `docs/SI-140-mcp-http.md` — and
  this act executes over it via `--url` with every rule
  in this document unchanged.)*
- **No execution of anything but `mcp.call`.** Seam-crossing
  tools spend through SI-116; native tools execute through
  the executor and the drainer. This act refuses every other
  tool by construction.
- **No sampling / roots / elicitation**, no multi-server
  fan-out, one server per act — the SI-132 client limits,
  inherited unchanged.
- **No claim through the queue drainer.** The drainer can
  claim a resolved `mcp.call` intent and the native executor
  will refuse it at claim (it is in no live set) — that
  pre-existing behaviour is unchanged; this act is the one
  execution path for a resolved governed MCP call, and it
  refuses any intent that no longer stands `queued`.

## Tests

`tests/test_gaia_si138_mcp_exec.py`, against a real MCP
server subprocess (a logging echo fixture) and SI-132's
governed call, proves: (a) ESCALATE with no resolution →
refusal, and the server's method log gains **no lines at
all** (the server is never contacted); (b) a `reject`
resolution → refusal, forever, zero calls; (c) an
`admit-after-review` resolution → exactly one `tools/call`
carrying exactly the journaled arguments, the result
journaled as a `tool_result`, the fold reading `executed`;
(d) a second act → deduped, still exactly one call total;
(e) tampered CLI args cannot exist — the parser rejects
`--tool`/`--args` outright and the act's signature has no
such parameters; plus: a transport failure mid-call is
journaled as the outcome and spends the shot; a server
whose handshake identity differs from the journaled label
is refused before any call; a non-`mcp.call` escalation is
refused; and the `si gaia-mcp-exec` CLI wiring parses.
