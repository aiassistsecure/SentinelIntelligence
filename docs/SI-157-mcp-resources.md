# SI-157 — MCP-RESOURCES-1: governed MCP resources

**Status:** implemented. §18.3 is **not** earned by this slice.

SI-132 gave Gaia a stdlib-only MCP client (stdio, then
HTTP/SSE in SI-140) and a governed call path: exactly one
invocation tool, `mcp.call`, is registered, and a tool
call against an external server is proposed as an intent
whose args journal the server label, the discovered tool
name and the full arguments. SI-138 gave that intent a
governed execution act under strict discipline.
SI-157 extends the same line to MCP **resources**:
`resources/list` and `resources/read` on the client, one
new governed invocation tool `mcp.read_resource`, and a
governed execution act that performs exactly one
`resources/read` — no more, no less — under SI-138's
discipline, rule for rule.

## Design

### The client surface (both transports)

`McpClient` (stdio, `si/gaia/mcp_client.py`) and
`McpHttpClient` (HTTP/SSE, `si/gaia/mcp_http.py`) each
gain the same three members, with MCP protocol
2024-11-05 shapes:

- `list_resources()` — sends `resources/list`, stores the
  returned `resources` definitions **verbatim** on the
  client and returns them. Discovery is lazy: it happens
  on the first explicit call, never during construction,
  so a server that offers no resources (and answers
  `resources/list` with a JSON-RPC error) does not break
  connecting to it for tools.
- `resources` / `resource_uris` — the stored definitions
  and their URIs, exactly as the server stated them.
- `read_resource(uri)` — sends exactly one
  `resources/read` with `{"uri": uri}` and returns the
  result object verbatim.

Resource **templates** (`resources/templates/list`) are
not consulted: a URI the server only offers through a
template is not in `resources/list` and is therefore not
offered, for every governed purpose in this slice.

### The governed proposal

`governed_read_resource(bundle_dir, client, uri, ...)`
in `si/gaia/mcp_client.py` mirrors `governed_call`
exactly. It asks the connected server for its resource
list first; a URI the server does not offer is refused
**before anything is journaled**. Otherwise the read is
proposed — never performed — through the ordinary B-1
path (`journal_tool_intent`), as an intent of the single
registered invocation tool:

- tool: `mcp.read_resource` (registered in
  `si/gaia/registry.py` §8.5 alongside `mcp.call`:
  consequence class `external`, reversibility `one-way`,
  in no live tool set, in no seam set);
- args: `{"server": <handshake server label>,
  "uri": <the resource URI>}` — the full proposal,
  nothing hidden, validated by the tool's args schema
  (both fields required, nothing undeclared rides along);
- parents: `["mcp-client:<server label>"]`; journaled at
  the journal tip.

Discovered resources are **never** registered as tools
and never trusted: a resource URI is data inside an
intent's args, not a capability. Under the standing
policy the `external` class prices ESCALATE, so the
proposal journals as an escalation awaiting an operator
resolution (SI-92/SI-113), exactly like an `mcp.call`
proposal.

### The governed execution act

`si/gaia/mcp_resource_exec.py` is a sibling module to
SI-138's `si/gaia/mcp_exec.py`, following its structure
and reusing its verified machinery (the per-bundle
execution lock, the intent-edit lookup, the
resolution-ticket verification, the genuine-execution
check) by import rather than by copy. Its one entry
point, `execute_resolved_mcp_resource_read`, deliberately
has **no URI parameter**: the URI is read from the
journal or not at all. It is reachable as
`si gaia-mcp-exec-resource` (and as the module's own
CLI), with `--command`/`--server-arg` (stdio) or `--url`
(HTTP/SSE) and a required `--operator` — and, like
SI-138's surface, it has **no `--uri` flag**: no caller
can substitute a different resource than the one the
operator reviewed.

## The discipline mapping (SI-138 → SI-157)

| SI-138 rule | Where it lands for resources |
| --- | --- |
| Named operator required; anonymous acts refused before the journal is opened | Same check, same wording, in `execute_resolved_mcp_resource_read` |
| Intent must be the governed invocation tool | The fold state's tool must be `mcp.read_resource`; any other intent (including an `mcp.call` intent) is refused — and SI-138's act refuses a resource intent in turn |
| `reject` resolution refuses forever | Same fold check; a rejected resource intent can never be read under that intent |
| No resolution refuses | Same: an unresolved escalation is not executable |
| Resolution ticket row verified in the journal | The identical `_resolution_ticket` verification from `si.gaia.mcp_exec` — an admit-after-review decision with no verifiable ticket row is refused |
| Intent stands queued | The fold state must read `queued` before any server is contacted |
| Dedup first | A genuine `tool_result` execution record for the intent returns the journaled outcome (`already-executed`) before any other check and contacts nothing |
| Server-identity binding | The connected server's handshake `serverInfo.name` must equal the server label journaled in the intent's args; an operator `--server` assertion must equal the journaled label and is refused before any spawn |
| Journaled tool must still be offered | The journaled **URI** must still appear in a fresh `resources/list` from the connected server; if it is no longer offered, the act refuses pre-read, journals nothing and does not spend the shot |
| Exactly one call with the journaled arguments | Exactly one `resources/read`, with the journaled URI; there is no other way to name a URI in the act |
| Outcome journaled as `tool_result` | Same record kind and linkage (`tool_result`, intent's `self_edit_id`, `gate_verdict` carried unrewritten, the resolution named); see "Outcome journaling" below |
| Mid-call transport failure spends the shot | A failure of the `resources/read` itself is journaled as a failed outcome; the intent thereafter dedups against it |
| Spawn/handshake/identity failures journal nothing and spend nothing | Construction, handshake, identity and still-offered failures all raise before any journal write |

## Outcome journaling

SI-138 journals the tool result **verbatim** in
`execution.result`, with `result_hash` / `result_bytes`
over the canonical JSON of the whole result. SI-157
follows that convention exactly: the `resources/read`
result is journaled verbatim (contents included), and —
as this slice additionally requires — the contents list
carries its own measures in the same execution record:
`resource_contents_hash` and `resource_contents_bytes`
over the canonical JSON of the `contents` list alone,
and `resource_contents_count`. A result with no
`contents` list measures hash `None`, bytes `0`, count
`None` — stated, never invented.

## Transport scope delivered

**Both transports.** The resource surface was added to
the stdio client and to the SI-140 HTTP/SSE client,
whose request/response core is shared with tools, so
resources needed no separate handling: the governed
proposal and the governed execution act each work over
either transport (the act selects stdio with
`--command`, HTTP/SSE with `--url`, exactly as SI-138's
act does). The tests cover the raw client surface on
both transports and the full governed path
(proposal → resolution → execution → journaled outcome)
on both.

## Not claimed

- **No `resources/subscribe`** and no resource-change
  notifications; a read is a single governed act, not a
  subscription.
- **No prompts** (`prompts/list`, `prompts/get`) and
  **no sampling** (`sampling/createMessage`); the client
  surface stays tools + resources.
- **No resource templates** (`resources/templates/list`)
  — see above.
- **No automatic execution.** As with SI-138, execution
  is a separate, explicit operator act after a journaled
  resolution; proposing a read never performs one, and
  nothing in this slice executes on a schedule or on its
  own initiative.
- **§18.3 is not earned.** This slice extends a governed
  client/execution line; it changes no claim about the
  system's standing under §18.3.
