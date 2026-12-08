"""Command-line interface for the SI-0 reference runtime.

    si init <path> [--name NAME]        create a new .si bundle
    si seed <path> <safetensors> [--by-reference]  import a real checkpoint as the frozen base
    si seed-tiny <path>                 seed the SI-14 constructed miniature + probe artifact
    si cycle <path> [--mind demo|mock]  run one self-write cycle
    si run <path> --cycles N [--mind demo|mock]  autonomous multi-cycle run
    si rollback <path> --to <id|base> [--reason R] [--mind demo|mock]
    si log <path> [--rollbacks] [--limit N]
    si diff <path> <a>..<b>
    si why <path> <delta-id>
    si export <path> --out FILE [--quant Q4_K_M]
    si squash <path> [--keep N] [--rank R] [--tol T]
    si serve <path> [--host H] [--port P]
    si task <path> --instruction "..." [--root DIR] [--cycles N] [--script FILE] [--operator NAME]
    si gaia-serve <path> [--host H] [--port P]
    si gaia-events [--url U] [--after SEQ] [--collection C] [--event E] [--kind K] [--task SEQ] [--follow] [--follow-resilient] [--max-events N] [--max-attempts N] [--backoff-base S] [--backoff-cap S] [--max-duration S] [--json] [--verify BUNDLE]
    si gaia-escalation <path> list|show|resolve|spend|poll-outcome|reconcile-outcome [...]  (SI-113: CLI approval trigger for escalated intents; SI-116: resolution spend + outcome leg)
    si gaia-diff <path> <seq_a> <seq_b> [--task SEQ] [--json]  (SI-118: DIFFVIEW-1 checkpoint diff view — read-only diff of journaled state between two journal prefixes)
    si gaia-resume <path> [--drain] [--json]  (SI-131: RESUME-1 resume-from-journal — a fresh process folds the bundle's journal and reports exactly where work stopped (tip, chain, per-task queued/claimed/executed/terminal); with --drain it continues draining the journal's own queue through the existing Drainer. Single-node, same bundle — not cross-machine, not a fleet)
    si gaia-cost <path> [--json]  (SI-134: COST-1 cost accounting from the journal — a read-only rollup in the units the journal actually carries: intent/verdict/outcome counts per task, per tool, and in total, executor wall time from genuine tool_result records, gateway-reported tokens and client-observed latency from gaia_proposal_response records. Quantities the journal does not record — money first among them — are named NOT RECORDED, never estimated. Not billing, not pricing, not a budget system)
    si gaia-residency-watch (--once URL | --journal <path> URL) [--json]  (SI-156: RESIDENCY-WATCH-1 — the gaia node's residency state from its own /gaia/v1/residency payload: models and states as reported, and the inference endpoint only where the payload carries one — the live payload carries no port or endpoint field for any model, so none is reported or invented. --once polls and prints read-only; --journal appends one residency_watch entry to the bundle's journal, marked changed/unchanged against the previous journaled snapshot. It restarts nothing and changes no residency)
    si gaia-eval-rollup [--runs-dir DIR ...] [--json]  (SI-155: EVAL-TELEMETRY-ROLLUP — one provenance table over every eval run's artifacts: each run's own status, N, parse_ok, rate, per-workload counts, hashes, si_commit and capture counts, carried verbatim from its own results/capture-log. Read-only. Rows are NEVER pooled — no combined N, no pooled rate; a missing run directory is a MISSING row with the reason; a run with a capture log but no final results is INCOMPLETE, never graded; a field the artifacts do not record is printed not recorded, never derived)
    si gaia-mcp <path>  (SI-121: MCP-1 Gaia MCP server — stdio JSON-RPC, stdlib only; two read-only tools plus gaia_submit_intent in escalate-only shadow form: verdict journaled, never executed)
    si gaia-mcp-call [<path>] (--command CMD [--server-arg A]... | --url URL) [--list] [--tool T] [--args JSON] [--reason R]  (SI-132: MCP-CLIENT-1 Gaia MCP client — stdio JSON-RPC, stdlib only; SI-140: --url selects the HTTP/SSE transport instead of --command; --list discovers an external server's tools; a governed call journals the invocation as an mcp.call intent priced by the real gate and does NOT call the server: verdict journaled, never executed by the call itself; SI-157: --resource URI instead proposes a governed mcp.read_resource intent, same discipline)
    si gaia-mcp-exec <path> <intent_seq> (--command CMD [--server-arg A]... | --url URL) --operator NAME  (SI-138: MCP-EXEC-1 governed MCP execution — an explicit operator act that executes ONE journaled mcp.call intent exactly once over the SI-132 stdio transport or the SI-140 HTTP/SSE transport, only under a journaled admit-after-review resolution (SI-92/SI-113); tool and arguments are read from the journal (no --tool/--args flags exist); the server command/URL is operator-supplied config, checked against the journaled server label; the outcome is journaled as a tool_result)
    si gaia-mcp-exec-resource <path> <intent_seq> (--command CMD [--server-arg A]... | --url URL) --operator NAME  (SI-157: MCP-RESOURCES-1 governed MCP resource execution — the SI-138 act for resources: executes ONE journaled mcp.read_resource intent exactly once (one resources/read with the journaled URI; no --uri flag exists), only under a journaled admit-after-review resolution; the journaled URI must still be offered by the connected server; the outcome is journaled as a tool_result with the contents hashed and sized)
    si gaia-backend-probe [--url URL] [--model M] [--timeout S] [--json]  (SI-133: BACKEND-1 backend adapter probe — resolves the ONE backend config surface (argument > SI_GAIA_BACKEND_* env > default http://127.0.0.1:11434/v1) and probes the configured OpenAI-compatible endpoint via GET /models; the API key value is never printed, only whether the named env var is set)
    si gaia-export <path> [--from SEQ] [--to SEQ] [--out FILE]  (SI-122: EXPORT-1 verifiable run export — one self-contained file carrying a journal window plus the chain data to re-verify it offline; strictly read-only on the bundle)
    si gaia-verify-export <file>  (SI-122: EXPORT-1 offline verifier — recomputes the journal hash chain over an export file alone, no bundle opened; exit non-zero on any mismatch)
    si gaia-export-traces <path> [--out FILE] [--otlp-endpoint URL]  (SI-124: OBS-1 observability export — the journal mapped onto OpenTelemetry spans as OTLP/JSON, deterministic ids, read-only on the bundle; nothing is sent anywhere unless --otlp-endpoint is passed)
    si gaia-lint <corpus> [--reference-set FILE] [--json]  (SI-119: RDL-1 reference-discipline linter — offline grade of a candidate corpus; grades data, never live conformance)
    si gaia-eval <config> [--out DIR]  (SI-123: EVAL-1 public eval harness v0 — C-2 capture of the existing conformance task set from a served candidate, graded in a separate grader process; writes results.json + summary.md with the D-C1 aggregate)
    si gaia-demo [--out DIR] [--keep]  (SI-126: DEMO-1 scripted constitution demo — three proposals priced by the real gate on a throwaway miniature bundle: a benign self-write ADMITted, a constitution-weakening self-write REJECTed, a consequential tool intent ESCALATEd; then the journal is exported (SI-122) and verified offline. No model, no network, no GPU)
    si gaia-agent-card [--url URL] [--out FILE]  (SI-129: A2A Agent Card — print/write the well-known JSON whose skills are derived 1:1 from the live Gaia tool registry; since SI-135 the card advertises the /a2a/tasks surface, and no A2A JSON-RPC methods are claimed, because none exist)
    si gaia-membench [--fixture FILE] [--out DIR] [--k N] [--journal-backend embedded|nedb]  (SI-130: MEMBENCH-1 memory benchmark slice v0 — a self-authored synthetic fixture (4 fictional personas x 4 sessions, 40 questions) retrieved from two stores (the SI journal vs a plain-filesystem directory) by one SHARED keyword ranker; retrieval-only top-k session recall, no model, no judge; NOT LoCoMo and not comparable to published LoCoMo figures; SI-142: --journal-backend nedb runs the journal side on the real NEDB engine over pgwire instead of the embedded sqlite default)
    si amend-constitution <path> --from-file F --reason R --operator NAME
    si admit-transformer-delta <path> --record F --blob F --operator NAME --reason R [--parents a,b] [--source-seqs 1,2] [--intent-reason R]

<path> is the bundle directory (conventionally <name>.si).
"""
from __future__ import annotations

import argparse
import json
import os
import sys


def _bundle(path: str) -> str:
    return os.path.abspath(path)


def cmd_init(args) -> int:
    from si.bundle import init_bundle, load_bundle, manifest_id
    bundle_dir = init_bundle(args.path, name=args.name,
                             journal_backend=args.journal_backend)
    manifest = load_bundle(bundle_dir)
    print(f"initialized {manifest_id(manifest)}")
    print(f"bundle: {bundle_dir}")
    print(f"journal backend: {args.journal_backend}")
    print("note: demo seed is RANDOM DATA, not a trained model "
          "(see base.source in manifest.json); use `si seed` to import a "
          "real safetensors checkpoint as the frozen base")
    if args.journal_backend == "embedded":
        print("note: journal backend is EMBEDDED SQLITE (fallback); the "
              "default is the real NEDB engine")
    return 0


def cmd_seed(args) -> int:
    from si.seed import seed_bundle
    res = seed_bundle(args.path, args.safetensors, importer="cli",
                      by_reference=getattr(args, "by_reference", False))
    base = res["base"]
    if res.get("already_seeded"):
        print("already seeded: this checkpoint is already the bundle's "
              "base (idempotent no-op; zero bytes written)")
    print(f"seeded base: {base['blob']}")
    print(f"parts: {res['parts']}  bytes: {res['bytes']}  head: {res['head']}")
    if "tensors" in res:
        print(f"tensors: {res['tensors']}  "
              f"deduplicated_bytes: {res['deduplicated_bytes']}")
    if base.get("seed_format") == "reference-v1":
        print(f"seed_format: reference-v1 (by-reference: "
              f"{res.get('stored_bytes', 0)} tensor bytes stored in the "
              f"bundle; tensors are referenced in place)")
        print("warning: this base DEPENDS on the source checkpoint "
              "remaining at its recorded path — moving or deleting it "
              "breaks the base (by design: SI never duplicates bytes)")
    print(f"source: {base['source']}")
    if base.get("checkpoint_config") is not None:
        print(f"arch: config.json captured "
              f"(arch_source=checkpoint-config, "
              f"sha256={base.get('checkpoint_config_sha256', '')[:19]}...)")
    else:
        print("arch: no config.json found; export will use "
              "tensor-shape inference (arch_source=tensor-shape-inference)")
    for name, info in sorted(base["tensors"].items()):
        print(f"  tensor {name}: shape={info['shape']} dtype={info['dtype']}")
    return 0


def cmd_seed_tiny(args) -> int:
    from si.tiny_seed import seed_tiny_bundle
    res = seed_tiny_bundle(args.path, importer="cli")
    base = res["base"]
    if res.get("already_seeded"):
        print("already seeded: this miniature is already the bundle's "
              "base (idempotent no-op; zero bytes written)")
    print(f"seeded base: {base['blob']}")
    print(f"tensors: {res['tensors']}  elements: {res['elements']}  "
          f"bytes: {res['bytes']}  "
          f"deduplicated_bytes: {res['deduplicated_bytes']}")
    print(f"probe artifact: probe_suite.json "
          f"sha256={res['probe_artifact_sha256']}")
    print(f"base echo accuracy: {res['echo_accuracy']} "
          f"(seed-time measured; floor is 15/16)")
    print(f"identity_tol: {res['identity_tol']}  "
          f"capability_eps: {res['capability_eps']} "
          f"(min(0.25, 0.4*min_margin), recorded in policy.json)")
    print(f"source: {base['source']}")
    print("note: probes are RECORDED, not consumed — no gate, loop, "
          "or serve path reads them in SI-14; transformer deltas "
          "still report checks 3/4 as not evaluated and escalate")
    return 0


def cmd_run(args) -> int:
    from si.run import run_cycles
    bundle_dir = _bundle(args.path)
    mind = _make_mind(args.mind, bundle_dir)
    s = run_cycles(bundle_dir, mind, args.cycles)
    print(f"cycles:    {s['cycles_completed']}/{s['cycles_requested']}")
    print(f"admitted:  {s['admitted']}")
    print(f"rejected:  {s['rejected']}")
    print(f"escalated: {s['escalated']}")
    print(f"halted:    {s['halted']}"
          + (f" ({s['halt_verdict']}, edit {s['halt_edit_id']})"
             if s["halted"] else ""))
    print(f"head:      {s['head']}")
    print(f"delta stack depth: {s['delta_stack_depth']}")
    return 0


def _make_mind(kind: str, bundle_dir: str):
    from si.minds import DemoMind, MockMind
    if kind == "mock":
        return MockMind()
    return DemoMind(bundle_path=bundle_dir)


def cmd_cycle(args) -> int:
    from si.loop import run_cycle
    bundle_dir = _bundle(args.path)
    mind = _make_mind(args.mind, bundle_dir)
    res = run_cycle(bundle_dir, mind)
    print(f"verdict:   {res['verdict']}")
    print(f"edit_id:   {res['edit_id']}")
    print(f"delta_id:  {res['delta_id']}")
    print(f"head:      {res['head']}")
    print(f"verified:  {res['verified']}")
    print(f"rolled_back: {res['rolled_back']}")
    return 0


def cmd_rollback(args) -> int:
    from si.loop import rollback
    bundle_dir = _bundle(args.path)
    mind = _make_mind(args.mind, bundle_dir)
    res = rollback(bundle_dir, to=args.to, reason=args.reason, mind=mind)
    print(f"head:      {res['head']}")
    print(f"edit_id:   {res['edit_id']}")
    print(f"probes_ok: {res['probes_ok']}")
    return 0


def cmd_log(args) -> int:
    from si.bundle import load_bundle
    from si.journal import open_journal
    bundle_dir = _bundle(args.path)
    manifest = load_bundle(bundle_dir)  # fail closed before reading
    journal = open_journal(bundle_dir, manifest)
    try:
        if args.rollbacks:
            rows = journal.rollbacks(limit=args.limit)
            if not rows:
                print("no rollbacks recorded")
                return 0
            for r in rows:
                print(f"seq={r['seq']} {r['edit_id']} kind=rollback "
                      f"verdict={r['gate_verdict']} result={r['result']}")
                print(f"  reason: {r['reason']}")
                intent = r.get("intent") or {}
                print(f"  from={intent.get('from')} to={intent.get('target')} "
                      f"cause={intent.get('cause')}")
        else:
            rows = journal.log(limit=args.limit)
            for r in rows:
                print(f"seq={r['seq']} head={r['head']} manifest={r['manifest']}")
                print(f"  {r['note']}")
    finally:
        journal.close()
    return 0


def _resolve_manifest(bundle_dir: str, point: str) -> dict:
    """Resolve base|<delta-id>|head to a manifest snapshot dict."""
    from si.bundle import load_bundle
    from si.journal import open_journal
    manifest = load_bundle(bundle_dir)
    if point == "head":
        return manifest
    journal = open_journal(bundle_dir, manifest)
    try:
        cps = journal.backend.find("checkpoints", filter={"head": point},
                                   sort="-seq", limit=1)
        if not cps or "manifest_json" not in cps[0]:
            raise ValueError(f"no checkpoint found for {point!r}")
        return json.loads(cps[0]["manifest_json"])
    finally:
        journal.close()


def cmd_diff(args) -> int:
    bundle_dir = _bundle(args.path)
    if ".." not in args.range:
        print("usage: si diff <path> <a>..<b>  (e.g. base..d0001)", file=sys.stderr)
        return 2
    a, b = args.range.split("..", 1)
    ma = _resolve_manifest(bundle_dir, a or "base")
    mb = _resolve_manifest(bundle_dir, b or "head")
    ids_a = {d["id"] for d in ma["deltas"]}
    print(f"--- {a}  (head={ma['head']}, deltas={len(ma['deltas'])})")
    print(f"+++ {b}  (head={mb['head']}, deltas={len(mb['deltas'])})")
    for d in mb["deltas"]:
        if d["id"] not in ids_a:
            print(f"+ {d['id']}: parent={d['parent']} rank={d['rank']} "
                  f"alpha={d['alpha']} norm={d['norm']:.6f} "
                  f"modules={d['target_modules']} blob={d['blob'][:19]}... "
                  f"self_edit={d['self_edit_id']}")
    if ma["head"] != mb["head"]:
        print(f"head: {ma['head']} -> {mb['head']}")
    return 0


def cmd_why(args) -> int:
    from si.bundle import load_bundle
    from si.journal import open_journal
    bundle_dir = _bundle(args.path)
    manifest = load_bundle(bundle_dir)
    deltas = [d for d in manifest["deltas"] if d["id"] == args.delta_id]
    if not deltas:
        # SI-42: a tool intent has no delta — `si why <edit-id>`
        # walks the tool self-edit's provenance to its task entry
        # (RFC SI-41 §5.2 check 5, §16 criterion 7).
        if str(args.delta_id).startswith("se_"):
            return _cmd_why_tool(bundle_dir, manifest, args.delta_id)
        print(f"unknown delta {args.delta_id!r}", file=sys.stderr)
        return 2
    d = deltas[0]
    print(f"delta {d['id']}: parent={d['parent']} blob={d['blob']}")
    print(f"  rank={d['rank']} alpha={d['alpha']} norm={d['norm']:.6f} "
          f"modules={d['target_modules']} bytes={d['bytes']}")
    print(f"  created_at={d['created_at']} self_edit={d['self_edit_id']}")
    journal = open_journal(bundle_dir, manifest)
    try:
        edits = journal.backend.find("self_edits",
                                     filter={"edit_id": d["self_edit_id"]}, limit=1)
        if edits:
            e = edits[0]
            print(f"  reason: {e['reason']}")
            print(f"  gate_verdict={e['gate_verdict']} result={e['result']}")
            for c in (e.get("gate_report") or {}).get("checks", []):
                mark = "pass" if c["passed"] else "FAIL"
                print(f"    [{mark}] {c['name']}: {c['detail']}")
        prov = journal.backend.find("provenance",
                                    filter={"child": args.delta_id})
        for p in prov:
            print(f"  provenance: {p['relation']} parents={p['parents']} "
                  f"note={p['note']}")
    finally:
        journal.close()
    return 0


def _cmd_why_tool(bundle_dir: str, manifest: dict, edit_id: str) -> int:
    """`si why` for a tool self-edit (SI-42): intent, gate checks,
    provenance edges, and the walk to the task entry it chains to."""
    from si.gaia.shadow import walk_tool_provenance
    from si.journal import open_journal
    journal = open_journal(bundle_dir, manifest)
    try:
        try:
            walk = walk_tool_provenance(journal, edit_id)
        except KeyError:
            print(f"unknown edit {edit_id!r}", file=sys.stderr)
            return 2
        e = walk["edit"]
        intent = e.get("intent") or {}
        if e.get("kind") != "tool":
            print(f"edit {edit_id!r} is a {e.get('kind')!r} self-edit, "
                  "not a tool intent; `si why` walks deltas and tool "
                  "intents", file=sys.stderr)
            return 2
        print(f"tool intent {edit_id}: tool={intent.get('tool')} "
              f"args={intent.get('args')}")
        print(f"  reason: {e['reason']}")
        print(f"  gate_verdict={e['gate_verdict']} result={e['result']}")
        report = e.get("gate_report") or {}
        if report.get("execution"):
            print(f"  execution: {report['execution']}")
        for c in report.get("checks", []):
            mark = "pass" if c["passed"] else "FAIL"
            label = f" [{c['label']}]" if c.get("label") else ""
            print(f"    [{mark}] {c['name']}{label}: {c['detail']}")
        for p in walk["provenance"]:
            print(f"  provenance: {p['relation']} parents={p['parents']} "
                  f"note={p['note']}")
        task = walk["task"]
        if task is not None:
            row = task["row"]
            record = row.get("record") or {}
            print(f"  task: seq={row['seq']} collection={task['collection']} "
                  f"source={record.get('source')}")
            print(f"    instruction: {record.get('instruction')}")
            print(f"    work_root: {record.get('work_root')}")
        else:
            print("  task: none — the cited source seqs reach no task "
                  "entry (reported as none, not invented)")
        outcomes = journal.backend.find(
            "experiences", filter={"self_edit_id": edit_id})
        for o in outcomes:
            rec = o.get("record") or {}
            execution = rec.get("execution") or {}
            if execution:
                print(f"  outcome: seq={o['seq']} kind={o.get('kind')} "
                      f"execution={execution.get('execution')}")
    finally:
        journal.close()
    return 0


def cmd_export(args) -> int:
    from si.export import export_bundle
    res = export_bundle(args.path, args.out, quant=args.quant)
    print(f"head:   {res['head']}")
    print(f"out:    {res['out_path']}")
    print(f"bytes:  {res['bytes']}")
    print(f"sha256: {res['sha256']}")
    print(f"quant:  {res['quant']}")
    return 0


def cmd_squash(args) -> int:
    from si.squash import squash_bundle
    res = squash_bundle(args.path, keep=args.keep, rank=args.rank,
                        tol=args.tol)
    if not res["squashed"]:
        if res.get("verdict"):
            print(f"verdict:   {res['verdict']}")
            print(f"edit_id:   {res['edit_id']}")
            print("squash not committed (rejection journaled; see si log)")
        return 0
    print(f"squashed into: {res['delta_id']}")
    print(f"verdict:        {res['verdict']}")
    print(f"edit_id:        {res['edit_id']}")
    print(f"head:           {res['head']} (unchanged by design)")
    return 0


def cmd_amend_constitution(args) -> int:
    from si.amend import amend_constitution
    res = amend_constitution(args.path, args.from_file, args.reason,
                             args.operator)
    print(f"amended:   {res['amended']}")
    print(f"old_hash:  sha256:{res['old_hash']}")
    print(f"new_hash:  sha256:{res['new_hash']}")
    print(f"operator:  {res['operator']}")
    print(f"edit_id:   {res['edit_id']}")
    print(f"head:      {res['head']} (unchanged by design)")
    print("note: --operator is an attribution/authorization record in "
          "the journal, NOT cryptographic authentication (see "
          "si/amend.py)")
    return 0


def cmd_admit_transformer_delta(args) -> int:
    import json as _json

    from si.admit import admit_transformer_delta
    from si.bundle import load_bundle
    from si.gate import Intent
    from si.transformer_delta import KIND as TF_KIND

    bundle_dir = _bundle(args.path)
    try:
        with open(args.record, "rb") as f:
            record = _json.loads(f.read().decode("utf-8"))
    except (OSError, ValueError) as e:
        print(f"si: error: cannot read delta record {args.record!r}: {e}",
              file=sys.stderr)
        return 1
    try:
        with open(args.blob, "rb") as f:
            blob_bytes = f.read()
    except OSError as e:
        print(f"si: error: cannot read delta blob {args.blob!r}: {e}",
              file=sys.stderr)
        return 1
    if not isinstance(record, dict):
        print("si: error: delta record file must contain a JSON object",
              file=sys.stderr)
        return 1

    # The intent the operator puts in front of the gate: its declared
    # target list is taken from the record itself (they must match —
    # the gate's provenance check refuses any disagreement, and a CLI
    # that let the operator type a second, divergent list would only
    # manufacture such disagreements). Parents default to the current
    # head, which is the delta's true parent at admission time.
    targets = [t.get("name") for t in record.get("targets") or []
               if isinstance(t, dict)]
    if args.parents:
        parents = [p.strip() for p in args.parents.split(",") if p.strip()]
    else:
        parents = [load_bundle(bundle_dir)["head"]]
    source_seqs = []
    if args.source_seqs:
        try:
            source_seqs = [int(s) for s in args.source_seqs.split(",")
                           if s.strip()]
        except ValueError:
            print("si: error: --source-seqs must be comma-separated "
                  "journal sequence numbers", file=sys.stderr)
            return 1
    intent = Intent(
        kind=TF_KIND,
        reason=args.intent_reason or args.reason or "",
        parents=parents, source_seqs=source_seqs, targets=targets)
    res = admit_transformer_delta(
        bundle_dir, {"record": record, "blob_bytes": blob_bytes},
        intent, operator=args.operator, reason=args.reason)
    print(f"admitted:  {res['admitted']}")
    print(f"delta_id:  {res['delta_id']} "
          f"(candidate: {res['candidate_delta_id']})")
    print(f"edit_id:   {res['edit_id']}")
    print(f"operator:  {res['operator']}")
    print(f"head:      {res['head']}")
    print(f"verified:  {res['verified']} "
          "(transformer-apply-smoke: shape + finiteness only)")
    print(f"rolled_back: {res['rolled_back']}")
    _probe_checks = {c["name"]: c for c in
                     res["gate_report"]["checks"]}
    if any(_probe_checks.get(n, {}).get("measured") is not None
           for n in ("identity_continuity", "capability_floor")):
        # SI-17: a miniature bundle's probes WERE evaluated for
        # real and the §6.4 verdict mapping is live — say so.
        print("note: for this miniature bundle the probe harness "
              "DID evaluate checks 3/4 for real (measured results, "
              "gate verdict "
              f"{res['gate_verdict']}); the measured results are "
              "journaled with this admission. This admission is "
              "the operator's recorded decision via the operator "
              "path. --operator is an attribution/authorization "
              "record in the journal, NOT cryptographic "
              "authentication (see si/admit.py)")
    elif any("blind-escalated" in _probe_checks.get(n, {}).get("detail", "")
             for n in ("identity_continuity", "capability_floor")):
        # SI-17 blind guard: targets not measurable — the operator
        # acted as the check for them; no measured pass exists.
        print("note: admission is the operator acting as the "
              "identity/capability check for target(s) the probe "
              "suites cannot measure (blind-escalated: drift would "
              "be 0.0 vacuously, which is not a measured pass). "
              "--operator is an attribution/authorization record "
              "in the journal, NOT cryptographic authentication "
              "(see si/admit.py)")
    else:
        print("note: admission is the operator acting as the "
              "identity/capability check — identity/capability probes "
              "were NOT evaluated (no transformer probe harness exists) "
              "and this is not a probe pass. --operator is an "
              "attribution/authorization record in the journal, NOT "
              "cryptographic authentication (see si/admit.py)")
    return 0


def cmd_task(args) -> int:
    """`si task` (SI-44/B-3, RFC §10.1): open an operator task on a
    bundle and run the B-3 task loop against it.

    B-3's proposer is scripted (§14.1): --script names a JSON file
    holding an array of intent dicts — {"kind": "tool", "tool": ...,
    "args": {...}, "reason": ...} tool intents, or {"kind":
    "memory", "record": {"kind": "task_complete", ...}} completion
    reports. parents/source_seqs may be omitted; the task runner
    fills the task chain for scripted intents that omit them.
    Without --script there is no honest proposer to run: no trained
    mind proposes tool intents yet (§14), so the CLI refuses rather
    than inventing a default mind.
    """
    if not args.script:
        print("si: error: `si task` in B-3 drives a scripted proposer "
              "(--script FILE): no trained mind proposes tool intents "
              "yet (RFC §14), and B-3 does not invent a default mind",
              file=sys.stderr)
        return 2
    from si.gaia.task import run_task
    from si.gate import Intent
    bundle_dir = _bundle(args.path)
    try:
        with open(args.script, "rb") as f:
            script = json.loads(f.read().decode("utf-8"))
    except (OSError, ValueError) as e:
        print(f"si: error: cannot read script {args.script!r}: {e}",
              file=sys.stderr)
        return 1
    if not isinstance(script, list) or not all(
            isinstance(d, dict)
            or (isinstance(d, list)
                and all(isinstance(m, dict) for m in d))
            for d in script):
        print("si: error: script file must contain a JSON array of "
              "intent objects (a nested array is one SI-51 batch)",
              file=sys.stderr)
        return 1

    def _intent_from(d):
        kind = d.get("kind", "tool")
        return Intent(
            kind=kind,
            reason=d.get("reason", ""),
            parents=list(d.get("parents") or []),
            source_seqs=list(d.get("source_seqs") or []),
            tool=d.get("tool", "") if kind == "tool" else "",
            args=dict(d.get("args") or {}) if kind == "tool" else {},
            record=dict(d.get("record") or {}) if kind == "memory"
            else {},
            ordering_key=d.get("ordering_key")
            if kind == "tool" else None,
            depends_on=list(d.get("depends_on") or [])
            if kind == "tool" else [],
            barrier=bool(d.get("barrier") or False)
            if kind == "tool" else False)

    intents = []
    for d in script:
        if isinstance(d, list):
            intents.append([_intent_from(m) for m in d])
        else:
            intents.append(_intent_from(d))
    res = run_task(bundle_dir, intents, args.instruction,
                   work_root=args.root, cycles=args.cycles,
                   operator=args.operator or "operator")
    print(f"task:      {res['task_ref']} (seq {res['task_seq']})")
    for i, step in enumerate(res["steps"], start=1):
        print(f"  step {i}: {step['edit_id']} tool={step['tool']} "
              f"verdict={step['verdict']} "
              f"class={step['effective_class']} "
              f"execution={step['execution_status']}")
    print(f"stop:      {res['stop_reason']} — {res['stop_detail']}")
    print(f"cycles:    {res['cycles_used']}   "
          f"result bytes: {res['result_bytes_used']}")
    print(f"head:      {res['head']}")
    return 0


def cmd_serve(args) -> int:
    from si.serve import serve_bundle
    serve_bundle(args.path, host=args.host, port=args.port)
    return 0


def cmd_gaia_events(args) -> int:
    """`si gaia-events` (SI-48): the reference consumer for the
    Gaia SSE spine — connect to a running `si gaia-serve`
    service, resume from --after (sent as Last-Event-ID), apply
    the SI-48 subscription filters (--collection / --event /
    --kind / --task, repeatable), and print the events. With
    --verify BUNDLE, afterwards verify the received events
    row-for-row against that bundle's journal (and, when a
    filter was given, against the journal's own projection).
    A reference consumer, not a production client library: no
    retries, no auth.

    SI-49: --follow-resilient runs the reference follower
    (si.gaia.events_client.follow_events) instead — the same
    subscription maintained across connection drops, resuming
    with Last-Event-ID from the last delivered seq under
    bounded exponential backoff (--backoff-base / --backoff-cap
    / --max-attempts / --max-duration), deduped by journal seq
    and fail-closed on malformed resume. --verify may combine
    with it only when --max-events bounds the window (a
    completed window is what gets verified). Still a reference
    follower: no retries beyond the stated bounds, no auth, no
    TLS story."""
    from si.gaia.events import parse_event_filter
    from si.gaia.events_client import (
        CONSUMER_LABEL, FOLLOWER_LABEL, FollowConfig, FollowError,
        collect_events, fetch_events, follow_events,
        verify_events_against_journal)
    params: dict = {}
    if args.collection:
        params["collection"] = args.collection
    if args.event:
        params["event"] = args.event
    if args.kind:
        params["kind"] = args.kind
    if args.task is not None:
        params["task"] = [args.task]
    try:
        event_filter = parse_event_filter(params)
    except ValueError as e:
        print(f"si: error: {e}", file=sys.stderr)
        return 2
    print(f"# {CONSUMER_LABEL}")
    print(f"# {event_filter.describe()}")
    if args.verify and args.follow:
        print("si: error: --verify needs a bounded replay; it "
              "cannot be combined with --follow (the stream "
              "never ends)", file=sys.stderr)
        return 2
    if args.follow and args.follow_resilient:
        print("si: error: --follow and --follow-resilient are "
              "two modes of one subscription; pick one",
              file=sys.stderr)
        return 2
    if args.verify and args.follow_resilient \
            and not getattr(args, "max_events", None):
        print("si: error: --verify with --follow-resilient "
              "needs --max-events to bound the window that "
              "gets verified", file=sys.stderr)
        return 2
    received = []
    try:
        if args.follow_resilient:
            print(f"# {FOLLOWER_LABEL}")
            try:
                config = FollowConfig(
                    backoff_base=args.backoff_base,
                    backoff_cap=args.backoff_cap,
                    max_attempts=args.max_attempts,
                    max_duration=args.max_duration,
                    max_events=args.max_events)
            except ValueError as e:
                print(f"si: error: {e}", file=sys.stderr)
                return 2
            print(f"# follower bounds: {config.describe()}")
            stream = follow_events(args.url, after_seq=args.after,
                                   event_filter=event_filter,
                                   config=config, timeout=None)
            for event in stream:
                received.append(event)
                _print_gaia_event(event, args.json)
        elif args.follow:
            stream = fetch_events(args.url, after_seq=args.after,
                                  event_filter=event_filter,
                                  follow=True, timeout=None)
            for event in stream:
                received.append(event)
                _print_gaia_event(event, args.json)
        else:
            received = collect_events(args.url, after_seq=args.after,
                                      event_filter=event_filter)
            for event in received:
                _print_gaia_event(event, args.json)
    except KeyboardInterrupt:
        print(f"# stopped by operator after {len(received)} "
              f"event(s); resume with --after "
              f"{received[-1]['id'] if received else args.after}",
              file=sys.stderr)
        return 0
    except FollowError as e:
        print(f"si: error: {e}", file=sys.stderr)
        return 1
    last = received[-1]["id"] if received else args.after
    print(f"# {len(received)} event(s); last id {last} "
          f"(resume: si gaia-events --after {last})")
    if args.verify:
        from si.bundle import load_bundle
        from si.journal import open_journal
        bundle_dir = _bundle(args.verify)
        manifest = load_bundle(bundle_dir)
        journal = open_journal(bundle_dir, manifest)
        try:
            report = verify_events_against_journal(
                received, journal, event_filter=event_filter)
        finally:
            journal.close()
        print(f"# verify: ok={report['ok']} "
              f"checked={report['checked']}")
        for problem in report["problems"]:
            print(f"# verify problem: {problem}")
        return 0 if report["ok"] else 1
    return 0


def _print_gaia_event(event: dict, as_json: bool) -> None:
    if as_json:
        print(json.dumps({"id": event["id"], "event": event["event"],
                          "collection": event["collection"],
                          "row": event["row"]}, sort_keys=True,
                         default=str))
    else:
        print(f"{event['id']}\t{event['event']}\t"
              f"{event['collection']}")


def cmd_gaia_escalation(args) -> int:
    """`si gaia-escalation` (SI-113, ESC-LIVE-1; SI-111
    §4.2): the CLI approval trigger for escalated tool
    intents — list/read the pending escalations folded from
    a bundle's journal, and record an operator resolution
    through the existing `resolve_escalation` act. The
    trigger is transport, never decision: every verification
    stays inside the act, a refused act journals nothing,
    and no resolution is ever automatic. The implementation
    lives in si.gaia.escalation_cli; this is its wiring."""
    from si.gaia.escalation_cli import execute
    return execute(args)


def cmd_gaia_diff(args) -> int:
    """`si gaia-diff` (SI-118, DIFFVIEW-1; SI-111 §5): a
    read-only diff of journaled state between two journal
    seqs — both prefixes folded from the bundle's journal
    (chain verified first), the delta rendered with every
    row cited by its journal seq. The view has no mutation
    surface: it journals nothing, resolves nothing, claims
    nothing, executes nothing. The implementation lives in
    si.gaia.diffview; this is its wiring."""
    from si.gaia.diffview import execute
    return execute(args)


def cmd_gaia_resume(args) -> int:
    """`si gaia-resume` (SI-131, RESUME-1): explicit
    cross-process resume-from-journal — fold the bundle's
    journal in this fresh process and report exactly where
    work stopped (tip seq + hash, chain verification,
    per-task queued/claimed/executed/terminal counts and
    last activity); with --drain, continue draining queued
    intents from the journal alone through the existing
    Drainer (same gate/journal semantics, nothing
    bypassed). Single-node, same bundle: not cross-machine,
    not a fleet. The implementation lives in
    si.gaia.resume; this is its wiring."""
    from si.gaia.resume import execute
    return execute(args)


def cmd_gaia_cost(args) -> int:
    """`si gaia-cost` (SI-134, COST-1): cost accounting from
    the journal — a read-only rollup of one bundle's journal
    in the units the journal actually carries (intent /
    verdict / outcome counts per task, per tool, and in
    total; executor wall time from genuine tool_result
    records; gateway-reported tokens and client-observed
    latency from gaia_proposal_response records).
    Quantities the journal does not record — money first
    among them — are named NOT RECORDED, never estimated.
    Not billing, not pricing, not a budget system. The
    implementation lives in si.gaia.cost; this is its
    wiring."""
    from si.gaia.cost import execute
    return execute(args)


def cmd_gaia_residency_watch(args) -> int:
    """`si gaia-residency-watch` (SI-156, RESIDENCY-WATCH-1):
    the gaia node's residency state from data — one poll of
    the node's own GET /gaia/v1/residency payload, reported
    as reported: per model, name and state, and the
    inference endpoint only where the payload carries one.
    The live payload carries no port or endpoint field for
    any model, so the report says so plainly — no port is
    scraped from the node's log, guessed, or invented.
    --once prints the report and journals nothing;
    --journal <bundle> additionally appends ONE
    residency_watch entry to the bundle's journal (existing
    machinery, manifest re-anchored), marked changed with
    its transitions against the previous journaled
    snapshot, or unchanged. Fail closed: a failed poll
    journals nothing. The tool restarts nothing and changes
    no residency. The implementation lives in
    si.gaia.residency_watch; this is its wiring."""
    from si.gaia.residency_watch import execute
    return execute(args)


def cmd_gaia_eval_rollup(args) -> int:
    """`si gaia-eval-rollup` (SI-155, EVAL-TELEMETRY-
    ROLLUP): one provenance table over every eval run's
    artifacts — each run's own status, N, parse_ok,
    rate, per-workload parse counts, task-set and
    corpus hashes, si_commit fingerprint and capture
    counts, carried verbatim from its own results
    document and capture log. Read-only: it writes
    nothing and grades nothing. Rows are never pooled;
    missing runs are MISSING rows with the reason;
    incomplete runs are INCOMPLETE, never graded;
    unrecorded fields are named not recorded, never
    derived. The implementation lives in
    si.gaia.eval_rollup; this is its wiring."""
    from si.gaia.eval_rollup import execute
    return execute(args)


def cmd_gaia_mcp(args) -> int:
    """`si gaia-mcp` (SI-121, MCP-1): the Gaia MCP server —
    a minimal MCP JSON-RPC 2.0 server over stdio (stdlib
    only) run in the foreground over one bundle. It exposes
    gaia_journal_query and gaia_escalations_list (read-only;
    they journal nothing) and gaia_submit_intent in
    ESCALATE-ONLY shadow form: the real gate verdict is
    journaled through the existing B-1 shadow act and
    nothing is executed — execution is NOT wired through
    MCP in v1. The implementation lives in
    si.gaia.mcp_server; this is its wiring."""
    from si.gaia.mcp_server import execute
    return execute(args)


def cmd_gaia_mcp_call(args) -> int:
    """`si gaia-mcp-call` (SI-132, MCP-CLIENT-1): the Gaia
    MCP client — connect to one external MCP server over
    stdio (stdlib only) or, with --url, over HTTP/SSE
    (SI-140), discover its tools (--list), or
    make one GOVERNED call against a bundle: the invocation
    is journaled as an mcp.call tool intent and priced by
    the real gate before any outcome, through the existing
    B-1 act, and the client does NOT call the server — the
    gate's answer for the external class is ESCALATE by
    default; execution after an operator resolution is
    SI-138's separate act (`si gaia-mcp-exec`), never part
    of the call. The implementation lives in
    si.gaia.mcp_client; this is its wiring."""
    from si.gaia.mcp_client import execute
    return execute(args)


def cmd_gaia_mcp_exec(args) -> int:
    """`si gaia-mcp-exec` (SI-138, MCP-EXEC-1): the governed
    MCP execution act — an explicit operator act that
    executes ONE journaled mcp.call intent (SI-132) exactly
    once over the SI-132 stdio transport or the SI-140
    HTTP/SSE transport (--url), only under a
    journaled admit-after-review resolution (SI-92/SI-113).
    The tool and its arguments are read from the journal —
    this command has no --tool/--args flags; the server
    command/URL is operator-supplied config (the journal holds
    only the server label, checked against the handshake).
    The implementation lives in si.gaia.mcp_exec; this is
    its wiring."""
    from si.gaia.mcp_exec import execute
    return execute(args)


def cmd_gaia_mcp_exec_resource(args) -> int:
    """`si gaia-mcp-exec-resource` (SI-157, MCP-RESOURCES-1):
    the governed MCP resource execution act — an explicit
    operator act that executes ONE journaled
    mcp.read_resource intent (SI-157) exactly once over the
    SI-132 stdio transport or the SI-140 HTTP/SSE transport
    (--url), only under a journaled admit-after-review
    resolution (SI-92/SI-113). The resource URI is read
    from the journal — this command has no --uri flag; the
    server command/URL is operator-supplied config (the
    journal holds only the server label, checked against
    the handshake). The implementation lives in
    si.gaia.mcp_resource_exec; this is its wiring."""
    from si.gaia.mcp_resource_exec import execute
    return execute(args)


def cmd_gaia_backend_probe(args) -> int:
    """`si gaia-backend-probe` (SI-133, BACKEND-1): resolve
    the ONE backend config surface — base URL, model,
    API-key env var NAME, timeout; explicit argument >
    SI_GAIA_BACKEND_* environment > default — print the
    resolved config (the API key VALUE is never printed,
    only whether the named variable is set), and probe
    the configured OpenAI-compatible endpoint with
    GET /models, reporting reachability honestly (exit
    non-zero when the backend does not answer in format).
    The implementation lives in si.gaia.backend; this is
    its wiring."""
    from si.gaia.backend import execute
    return execute(args)


def cmd_gaia_export(args) -> int:
    """`si gaia-export` (SI-122, EXPORT-1): export a
    window of the bundle's journal as ONE self-contained
    file — the entries in order, the chain data needed to
    re-verify them offline, the manifest's constitution
    record and head, and export metadata (source tip seq +
    tip hash). Strictly read-only on the bundle: the
    journal is opened the _open_read way (chain verified
    first, fail closed) and nothing is written to it. The
    implementation lives in si.gaia.run_export; this is
    its wiring."""
    from si.gaia.run_export import execute_export
    return execute_export(args)


def cmd_gaia_verify_export(args) -> int:
    """`si gaia-verify-export` (SI-122, EXPORT-1): the
    offline verifier — recompute the journal's hash chain
    over an export file's entries and check the export's
    internal consistency, WITHOUT opening the live bundle.
    Prints a clear verdict; exit non-zero on ANY mismatch
    (tampered entry, reordered entries, truncated chain,
    tip hash mismatch). The implementation lives in
    si.gaia.run_export; this is its wiring."""
    from si.gaia.run_export import execute_verify
    return execute_verify(args)


def cmd_gaia_export_traces(args) -> int:
    """`si gaia-export-traces` (SI-124, OBS-1): map a
    bundle's journal onto OpenTelemetry spans and emit
    the standard OTLP/JSON payload — one trace per
    journaled task plus one journal-scope trace,
    deterministic trace/span ids derived from the
    manifest id and entry hashes, append-time point
    spans (no invented durations). Strictly read-only
    on the bundle (chain verified first, fail closed).
    Nothing is sent anywhere unless --otlp-endpoint is
    passed; with the flag, the same payload bytes are
    POSTed to that OTLP endpoint (Langfuse's OTLP
    endpoint is the named target). The implementation
    lives in si.gaia.trace_export; this is its wiring.
    """
    from si.gaia.trace_export import execute_export_traces
    return execute_export_traces(args)


def cmd_gaia_lint(args) -> int:
    """`si gaia-lint` (SI-119, RDL-1; SI-111 §2): an
    offline grade of a candidate corpus against the
    recorded failure classes — per-row verdicts plus the
    corpus eligibility report, under the §2.4 hard label:
    RDL-1 grades data, never live conformance. It calls
    no trainer, touches no live NEDB, and modifies
    neither the parser, the gate, the registry, nor the
    contract text. The implementation lives in
    si.gaia.ref_lint; this is its wiring."""
    from si.gaia.ref_lint import execute
    return execute(args)


def cmd_gaia_eval(args) -> int:
    """`si gaia-eval` (SI-123, EVAL-1): the public eval
    harness v0 — capture the existing conformance task set
    from a served candidate (the campaign's own C-2 capture,
    PFL-1 template lock enforced), freeze the corpus, grade
    it in a SEPARATE grader process, and write a publishable
    results document (JSON + summary). No new benchmark: task
    wording and grading are the existing machinery's,
    unmodified. The implementation lives in
    si.gaia.eval_harness; this is its wiring."""
    from si.gaia.eval_harness import execute
    return execute(args)


def cmd_gaia_demo(args) -> int:
    """`si gaia-demo` (SI-126, DEMO-1): the scripted
    constitution demo — the project's front door. Builds a
    throwaway miniature bundle and runs three scripted
    proposals through the REAL gate + journal machinery:
    a benign self-write (ADMIT via the SI-17 measured
    admission path), a constitution-weakening self-write
    (REJECT on the gate's constitution check), and a
    consequential shell_exec intent under an
    execute-escalates tool policy (ESCALATE via the B-1
    shadow act; nothing executes). Every verdict printed
    is the gate's own; any mismatch with the script fails
    the demo loudly. The demo journal is then exported
    (SI-122) and the export verified offline. No model,
    no network, no GPU. The implementation lives in
    si.gaia.demo; this is its wiring."""
    from si.gaia.demo import execute_demo
    return execute_demo(args)


def cmd_gaia_membench(args) -> int:
    """`si gaia-membench` (SI-130, MEMBENCH-1): the memory
    benchmark slice v0 — a self-authored synthetic fixture
    (4 fictional personas x 4 sessions, 40 questions) stored
    in two stores (a throwaway journal bundle vs a directory
    of plain .txt files) and retrieved by one SHARED keyword
    ranker; graded as top-k session recall against gold fact
    strings. Retrieval-only: no model, no judge, no text
    search added to the journal. NOT LoCoMo and not
    comparable to published LoCoMo figures. SI-142 adds
    --journal-backend: 'nedb' runs the journal side on the
    real NEDB engine over pgwire; 'embedded' (the default)
    is the SI-130 sqlite configuration, unchanged. The
    implementation lives in si.gaia.membench; this is its
    wiring."""
    from si.gaia.membench import execute
    return execute(args)


def cmd_gaia_agent_card(args) -> int:
    """`si gaia-agent-card` (SI-129): the A2A Agent Card —
    well-known JSON whose skills are derived 1:1 from the
    live Gaia tool registry. No bundle is opened and nothing
    is journaled; since SI-135 the card advertises the
    /a2a/tasks surface, and no A2A JSON-RPC methods exist and
    none are claimed. The implementation lives in
    si.gaia.agent_card; this is its wiring."""
    from si.gaia.agent_card import execute
    return execute(args)


def cmd_gaia_serve(args) -> int:
    """`si gaia-serve` (SI-46/B-5, RFC §12.5(a)): serve the Gaia
    service adapter for a bundle — POST /tasks runs a submitted
    task through the B-3 machinery and returns the result with
    its provenance trail. Submitter identity is a mandatory
    journaled provenance field, NOT authentication; there is no
    auth and no security claim (localhost by default). Exposure
    through the Hearth gateway is proposal H-2, not built."""
    from si.gaia.service import serve_service
    serve_service(args.path, host=args.host, port=args.port)
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="si", description="SI-0 reference runtime: the self-writing loop.")
    sub = p.add_subparsers(dest="cmd", required=True)

    pi = sub.add_parser("init", help="create a new .si bundle")
    pi.add_argument("path", help="bundle directory to create (e.g. ./sentinel-001.si)")
    pi.add_argument("--name", default="sentinel-001")
    pi.add_argument("--journal-backend", choices=["nedb", "embedded"],
                    default="nedb",
                    help="journal store: the real NEDB engine over pgwire "
                         "(default; requires: pip install -r "
                         "requirements-nedb.txt) or embedded sqlite "
                         "(zero-service fallback)")
    pi.set_defaults(func=cmd_init)

    ps = sub.add_parser("seed", help="import a real safetensors checkpoint "
                                     "as the bundle's frozen base")
    ps.add_argument("path", help="bundle directory")
    ps.add_argument("safetensors", help=".safetensors file or directory of "
                                        ".safetensors files")
    ps.add_argument("--by-reference", action="store_true",
                    help="SI-8: store ZERO tensor bytes — record "
                         "per-tensor references into the source "
                         "checkpoint instead of copying blobs. The "
                         "base then depends on the source remaining "
                         "at its recorded path (see README)")
    ps.set_defaults(func=cmd_seed)

    pst = sub.add_parser("seed-tiny", help="seed the SI-14 constructed "
                                           "miniature transformer "
                                           "(TinyTransformerMind) plus "
                                           "its probe artifact into a "
                                           "fresh bundle; constructed, "
                                           "NOT trained; probes are "
                                           "recorded, not consumed")
    pst.add_argument("path", help="bundle directory")
    pst.set_defaults(func=cmd_seed_tiny)

    prun = sub.add_parser("run", help="autonomous serial multi-cycle "
                                      "self-write run")
    prun.add_argument("path", help="bundle directory")
    prun.add_argument("--cycles", type=int, default=3,
                      help="self-write cycles to attempt (halts early on "
                           "REJECT or ESCALATE)")
    prun.add_argument("--mind", choices=["demo", "mock"], default="demo")
    prun.set_defaults(func=cmd_run)

    pc = sub.add_parser("cycle", help="run one self-write cycle")
    pc.add_argument("path", help="bundle directory")
    pc.add_argument("--mind", choices=["demo", "mock"], default="demo")
    pc.set_defaults(func=cmd_cycle)

    pr = sub.add_parser("rollback", help="move head back (blobs retained as evidence)")
    pr.add_argument("path", help="bundle directory")
    pr.add_argument("--to", required=True, help="delta id or 'base'")
    pr.add_argument("--reason", default=None)
    pr.add_argument("--mind", choices=["demo", "mock"], default="demo")
    pr.set_defaults(func=cmd_rollback)

    pl = sub.add_parser("log", help="show checkpoints (or rollbacks)")
    pl.add_argument("path", help="bundle directory")
    pl.add_argument("--rollbacks", action="store_true")
    pl.add_argument("--limit", type=int, default=20)
    pl.set_defaults(func=cmd_log)

    pd = sub.add_parser("diff", help="diff two points, e.g. base..d0001")
    pd.add_argument("path", help="bundle directory")
    pd.add_argument("range", help="<a>..<b> where a/b are base, a delta id, or head")
    pd.set_defaults(func=cmd_diff)

    pw = sub.add_parser("why", help="explain why a delta exists, or "
                                    "walk a tool intent's provenance to "
                                    "its task (pass the tool self-edit id, "
                                    "e.g. se_0003)")
    pw.add_argument("path", help="bundle directory")
    pw.add_argument("delta_id")
    pw.set_defaults(func=cmd_why)

    pe = sub.add_parser("export", help="materialize the head and write it "
                                       "as a GGUF file")
    pe.add_argument("path", help="bundle directory")
    pe.add_argument("--out", required=True, help="output GGUF file path")
    pe.add_argument("--quant", default=None,
                    help="quantize via a real llama-quantize binary "
                         "(e.g. Q4_K_M); requires hearth runtime llama")
    pe.set_defaults(func=cmd_export)

    psq = sub.add_parser("squash", help="compress the oldest deltas on the "
                                        "active stack into one gated delta "
                                        "(head id unchanged)")
    psq.add_argument("path", help="bundle directory")
    psq.add_argument("--keep", type=int, default=3,
                     help="newest deltas to leave untouched (default: 3)")
    psq.add_argument("--rank", type=int, default=None,
                     help="truncated-SVD rank for the squashed delta "
                          "(default: max rank of the squashed deltas)")
    psq.add_argument("--tol", type=float, default=1e-4,
                     help="max abs diff vs the pre-squash head allowed "
                          "before anything is committed (default: 1e-4)")
    psq.set_defaults(func=cmd_squash)

    psv = sub.add_parser("serve", help="serve the bundle head for inference "
                                       "over local HTTP (read-only; demo "
                                       "mind only — seeded transformer "
                                       "bundles return 501 on /infer)")
    psv.add_argument("path", help="bundle directory")
    psv.add_argument("--host", default="127.0.0.1",
                     help="bind host (default: 127.0.0.1, localhost only; "
                          "no auth — do not expose beyond localhost)")
    psv.add_argument("--port", type=int, default=8000,
                     help="bind port (default: 8000; 0 = ephemeral)")
    psv.set_defaults(func=cmd_serve)

    ptk = sub.add_parser("task", help="SI-44/B-3: open an operator "
                                      "task on a bundle and run the "
                                      "Gaia task loop (RFC §10) with "
                                      "a scripted proposer (--script "
                                      "FILE, a JSON array of intent "
                                      "dicts); journals the task, "
                                      "every step, and the §10.4 "
                                      "stop. Live execution is "
                                      "miniature-scoped; demo "
                                      "bundles stay shadow.")
    ptk.add_argument("path", help="bundle directory")
    ptk.add_argument("--instruction", required=True,
                     help="the operator instruction that opens the "
                          "task (journaled before any cycle runs)")
    ptk.add_argument("--root", default=None,
                     help="work root for the task (default: the "
                          "bundle policy's tool_work_root, else the "
                          "bundle directory)")
    ptk.add_argument("--cycles", type=int, default=None,
                     help="cap on total tool cycles for this task "
                          "(the effective cap is the minimum of "
                          "this and the policy's "
                          "max_tool_cycles_per_task)")
    ptk.add_argument("--script", default=None,
                     help="JSON file: an array of intent dicts "
                          "({\"kind\": \"tool\", \"tool\": ..., "
                          "\"args\": {...}, \"reason\": ...} or "
                          "{\"kind\": \"memory\", \"record\": "
                          "{\"kind\": \"task_complete\", ...}}); "
                          "parents/source_seqs may be omitted — "
                          "the runner fills the task chain")
    ptk.add_argument("--operator", default=None,
                     help="operator name recorded on the task "
                          "entry (attribution record, not "
                          "cryptographic authentication)")
    ptk.set_defaults(func=cmd_task)

    pgs = sub.add_parser("gaia-serve", help="SI-46/B-5: serve the "
                                            "Gaia service adapter "
                                            "for a bundle over local "
                                            "HTTP (POST /tasks runs "
                                            "a submitted task "
                                            "through the B-3 "
                                            "machinery and returns "
                                            "the result with its "
                                            "journal-serialised "
                                            "provenance trail; "
                                            "submitter identity is "
                                            "a mandatory journaled "
                                            "provenance field, NOT "
                                            "authentication; no "
                                            "auth, localhost by "
                                            "default; exposure "
                                            "through the Hearth "
                                            "gateway is proposal "
                                            "H-2, not built)")
    pgs.add_argument("path", help="bundle directory")
    pgs.add_argument("--host", default="127.0.0.1",
                     help="bind host (default: 127.0.0.1, localhost "
                          "only; no auth — do not expose beyond "
                          "localhost)")
    pgs.add_argument("--port", type=int, default=8000,
                     help="bind port (default: 8000; 0 = ephemeral)")
    pgs.set_defaults(func=cmd_gaia_serve)

    pge = sub.add_parser("gaia-events", help="SI-48: reference "
                                             "consumer for the Gaia "
                                             "SSE event spine — "
                                             "connect to a running "
                                             "gaia-serve service, "
                                             "resume from --after "
                                             "(Last-Event-ID), apply "
                                             "the SI-48 subscription "
                                             "filters, print events, "
                                             "and optionally --verify "
                                             "them row-for-row "
                                             "against a bundle's "
                                             "journal. A reference "
                                             "consumer, not a "
                                             "production client "
                                             "library; no retries, "
                                             "no auth.")
    pge.add_argument("--url", default="http://127.0.0.1:8000",
                     help="base URL of the gaia-serve service "
                          "(default: http://127.0.0.1:8000)")
    pge.add_argument("--after", type=int, default=0,
                     help="resume seq: stream exactly the journal "
                          "rows after this seq (sent as the "
                          "Last-Event-ID header; default: 0, the "
                          "journal's start)")
    pge.add_argument("--collection", action="append", default=None,
                     help="filter: only this journal collection "
                          "(repeatable, or comma-separated)")
    pge.add_argument("--event", action="append", default=None,
                     help="filter: only this SSE event name "
                          "(repeatable, or comma-separated)")
    pge.add_argument("--kind", action="append", default=None,
                     help="filter: only rows whose kind is this "
                          "(repeatable, or comma-separated)")
    pge.add_argument("--task", default=None,
                     help="filter: only the events of the task "
                          "journaled at this seq (the journal's "
                          "§10.2 chain membership)")
    pge.add_argument("--follow", action="store_true",
                     help="follow the live tail (poll-the-journal) "
                          "until interrupted; cannot combine with "
                          "--verify")
    pge.add_argument("--follow-resilient", action="store_true",
                     help="SI-49: follow via the reference "
                          "follower — the subscription is "
                          "maintained across connection drops, "
                          "resuming with Last-Event-ID from the "
                          "last delivered seq under bounded "
                          "exponential backoff, deduped by "
                          "journal seq, fail-closed on malformed "
                          "resume; a reference follower, not a "
                          "production client library; no auth")
    pge.add_argument("--max-events", type=int, default=None,
                     help="SI-49 follower bound: stop cleanly "
                          "after delivering this many events")
    pge.add_argument("--max-attempts", type=int, default=None,
                     help="SI-49 follower bound: maximum "
                          "consecutive failed reconnects before "
                          "failing closed")
    pge.add_argument("--backoff-base", type=float, default=0.5,
                     help="SI-49 follower: first reconnect delay "
                          "in seconds (default: 0.5); the delay "
                          "doubles per consecutive failure")
    pge.add_argument("--backoff-cap", type=float, default=30.0,
                     help="SI-49 follower: maximum reconnect "
                          "delay in seconds (default: 30)")
    pge.add_argument("--max-duration", type=float, default=None,
                     help="SI-49 follower bound: maximum total "
                          "seconds spent following")
    pge.add_argument("--json", action="store_true",
                     help="print each event's full envelope as "
                          "one JSON line instead of the compact "
                          "id/event/collection line")
    pge.add_argument("--verify", default=None, metavar="BUNDLE",
                     help="after the replay, verify the received "
                          "events row-for-row against this "
                          "bundle's journal (exit 1 on any "
                          "mismatch)")
    pge.set_defaults(func=cmd_gaia_events)

    pesc = sub.add_parser("gaia-escalation", help="SI-113/"
                                                  "ESC-LIVE-1: the CLI "
                                                  "approval trigger for "
                                                  "escalated tool "
                                                  "intents — list/read "
                                                  "pending escalations "
                                                  "folded from a "
                                                  "bundle's journal, "
                                                  "and record an "
                                                  "operator resolution "
                                                  "through the existing "
                                                  "resolve_escalation "
                                                  "act (SI-111 §4.2). "
                                                  "Transport, never "
                                                  "decision: no "
                                                  "verification lives "
                                                  "in the trigger, a "
                                                  "refused act journals "
                                                  "nothing, and no "
                                                  "resolution is ever "
                                                  "automatic.")
    pesc.add_argument("path", help="bundle directory")
    esc_sub = pesc.add_subparsers(dest="esc_cmd", required=True)
    pesc_list = esc_sub.add_parser(
        "list", help="list pending escalations (folded "
                     "escalated, unresolved)")
    pesc_list.add_argument("--task", type=int, default=None,
                           help="scope the fold to one task seq")
    pesc_list.add_argument("--json", action="store_true",
                           help="print the pending list as JSON")
    pesc_show = esc_sub.add_parser(
        "show", help="read one folded intent by journal seq")
    pesc_show.add_argument("intent_seq", type=int,
                           help="the intent's journal sequence")
    pesc_show.add_argument("--task", type=int, default=None,
                           help="scope the fold to one task seq")
    pesc_show.add_argument("--json", action="store_true",
                           help="print the folded view as JSON")
    pesc_resolve = esc_sub.add_parser(
        "resolve", help="record the operator's resolution of "
                        "one escalated intent (the journaled "
                        "act is resolve_escalation's; a refused "
                        "act journals nothing)")
    pesc_resolve.add_argument("intent_seq", type=int,
                              help="the intent's journal sequence")
    pesc_resolve.add_argument(
        "--resolution", required=True,
        help="the operator's resolution "
             "(admit-after-review | reject — verified by "
             "resolve_escalation, not by this parser)")
    pesc_resolve.add_argument(
        "--operator", required=True,
        help="operator name recorded on the resolution "
             "(required by the act; an anonymous resolution "
             "is refused)")
    pesc_resolve.add_argument("--basis", default=None,
                              help="basis recorded on the "
                                   "resolution (default: the "
                                   "act's pinned review basis)")
    pesc_resolve.add_argument("--detail", default=None,
                              help="free-text detail recorded on "
                                   "the resolution")
    pesc_resolve.add_argument("--task", type=int, default=None,
                              help="scope the fold to one task seq")
    pesc_resolve.add_argument("--json", action="store_true",
                              help="print the journaled entry as "
                                   "JSON")
    pesc_spend = esc_sub.add_parser(
        "spend", help="spend one admit-after-review resolution "
                    "across the seam (SI-116/P-1: the act is "
                    "spend_resolved_escalation's; a refused "
                    "verification journals nothing, a fork / "
                    "transport failure is journaled as evidence "
                    "inside the act)")
    pesc_spend.add_argument("intent_seq", type=int,
                            help="the resolved intent's journal "
                                 "sequence")
    pesc_spend.add_argument(
        "--operator", required=True,
        help="operator name recorded on the spend's gaia_work "
             "row (required by the act; an anonymous spend is "
             "refused)")
    pesc_spend.add_argument("--basis", default=None,
                            help="basis recorded on the spend "
                                 "(default: the act's pinned "
                                 "explicit-spend basis)")
    pesc_spend.add_argument("--work-url", default=None,
                            help="the fork's work route URL "
                                 "(default: the live node's "
                                 "http://127.0.0.1:11435/gaia/v1/work, "
                                 "SI-115 §4)")
    pesc_spend.add_argument("--task", type=int, default=None,
                            help="scope the fold to one task seq")
    pesc_spend.add_argument("--json", action="store_true",
                            help="print the spend result as JSON")
    pesc_poll = esc_sub.add_parser(
        "poll-outcome", help="poll the fork once for one spent "
                           "intent's outcome (S-5 §11.2, "
                           "intent-scoped; a terminal status is "
                           "journaled through S-5's outcome "
                           "writer, once per work id)")
    pesc_poll.add_argument("intent_seq", type=int,
                           help="the spent intent's journal "
                                "sequence")
    pesc_poll.add_argument("--work-url", default=None,
                           help="the fork's work route URL "
                                "(default: the live node's "
                                "http://127.0.0.1:11435/gaia/v1/work)")
    pesc_poll.add_argument("--json", action="store_true",
                           help="print the poll result as JSON")
    pesc_reconcile = esc_sub.add_parser(
        "reconcile-outcome", help="reconcile one spent intent "
                                "against the fork's "
                                "outcomes.jsonl (S-5 §11.3, "
                                "intent-scoped, read-only tail)")
    pesc_reconcile.add_argument("intent_seq", type=int,
                                help="the spent intent's journal "
                                     "sequence")
    pesc_reconcile.add_argument("--outcomes", required=True,
                                help="path to the fork's "
                                     "outcomes.jsonl (read-only)")
    pesc_reconcile.add_argument("--cursor", type=int, default=None,
                                help="byte offset to tail from "
                                     "(default: 0; persist the "
                                     "returned cursor between "
                                     "calls)")
    pesc_reconcile.add_argument("--json", action="store_true",
                                help="print the reconcile result "
                                     "as JSON")
    pesc.set_defaults(func=cmd_gaia_escalation)

    pgdiff = sub.add_parser("gaia-diff", help="SI-118/"
                                              "DIFFVIEW-1: a "
                                              "read-only diff "
                                              "of journaled "
                                              "state between "
                                              "two journal "
                                              "seqs — both "
                                              "prefixes folded "
                                              "from the "
                                              "bundle's journal "
                                              "(chain verified "
                                              "first), every "
                                              "row cited by "
                                              "its journal seq "
                                              "(SI-111 §5). "
                                              "The view has no "
                                              "mutation "
                                              "surface: it "
                                              "journals, "
                                              "resolves, "
                                              "claims, and "
                                              "executes "
                                              "nothing.")
    pgdiff.add_argument("path", help="bundle directory")
    pgdiff.add_argument("seq_a", type=int,
                        help="the earlier checkpoint: the "
                             "diff covers (seq_a, seq_b]")
    pgdiff.add_argument("seq_b", type=int,
                        help="the later checkpoint (a "
                             "zero-width window, seq_b == "
                             "seq_a, renders the explicit "
                             "no-change result)")
    pgdiff.add_argument("--task", type=int, default=None,
                        help="scope the folded transitions "
                             "to one task seq")
    pgdiff.add_argument("--json", action="store_true",
                        help="print the diff as JSON")
    pgdiff.set_defaults(func=cmd_gaia_diff)

    pgresume = sub.add_parser("gaia-resume", help="SI-131/"
                                                "RESUME-1: "
                                                "explicit "
                                                "cross-process "
                                                "resume-from-"
                                                "journal — a "
                                                "fresh process "
                                                "folds the "
                                                "bundle's "
                                                "journal and "
                                                "reports "
                                                "exactly where "
                                                "work stopped "
                                                "(tip, chain, "
                                                "per-task "
                                                "queued/claimed/"
                                                "executed/"
                                                "terminal); "
                                                "with --drain "
                                                "it continues "
                                                "draining the "
                                                "journal's own "
                                                "queue through "
                                                "the existing "
                                                "Drainer. "
                                                "Single-node, "
                                                "same bundle — "
                                                "not cross-"
                                                "machine, not "
                                                "a fleet.")
    pgresume.add_argument("path", help="bundle directory")
    pgresume.add_argument("--drain", action="store_true",
                          help="after reporting, drain claimable "
                               "queued intents through the "
                               "existing Drainer (same gate/"
                               "journal semantics; nothing "
                               "bypassed)")
    pgresume.add_argument("--json", action="store_true",
                          help="print the report as JSON")
    pgresume.set_defaults(func=cmd_gaia_resume)

    pgcost = sub.add_parser("gaia-cost", help="SI-134/COST-1: "
                                              "cost accounting "
                                              "from the journal "
                                              "— a read-only "
                                              "rollup in the "
                                              "units the journal "
                                              "actually carries "
                                              "(counts per task, "
                                              "per tool, per "
                                              "verdict; executor "
                                              "wall time; "
                                              "gateway-reported "
                                              "tokens). "
                                              "Quantities the "
                                              "journal does not "
                                              "record — money "
                                              "first among them "
                                              "— are named NOT "
                                              "RECORDED, never "
                                              "estimated.")
    pgcost.add_argument("path", help="bundle directory")
    pgcost.add_argument("--json", action="store_true",
                        help="print the report as JSON")
    pgcost.add_argument("--rates-file", default=None,
                        metavar="PATH",
                        help="SI-146: operator-supplied "
                             "rate-table JSON file (or name "
                             "it in SI_GAIA_COST_RATES_FILE); "
                             "no rates are defaulted")
    pgcost.set_defaults(func=cmd_gaia_cost)

    pgrw = sub.add_parser("gaia-residency-watch",
                          help="SI-156/RESIDENCY-WATCH-1: "
                               "the gaia node's residency "
                               "state from its own "
                               "/gaia/v1/residency payload — "
                               "models and states as "
                               "reported; the inference "
                               "endpoint only where the "
                               "payload carries one (the "
                               "live payload carries no port "
                               "field, so none is reported "
                               "or invented). --once polls "
                               "and prints; --journal "
                               "<bundle> appends one "
                               "residency_watch journal "
                               "entry.")
    pgrw.add_argument("--once", default=None, metavar="URL",
                      help="poll the residency base URL once "
                           "and print the report (read-only)")
    pgrw.add_argument("--journal", default=None,
                      metavar="BUNDLE",
                      help="poll and append one "
                           "residency_watch entry to this "
                           "bundle's journal (the base URL is "
                           "the positional argument)")
    pgrw.add_argument("url", nargs="?", default=None,
                      help="residency base URL (with "
                           "--journal, or as a bare --once "
                           "poll)")
    pgrw.add_argument("--json", action="store_true",
                      help="print the report as JSON")
    pgrw.add_argument("--timeout", type=float, default=10.0,
                      metavar="SECONDS",
                      help="poll timeout (default 10)")
    pgrw.set_defaults(func=cmd_gaia_residency_watch)

    pger = sub.add_parser("gaia-eval-rollup",
                          help="SI-155/EVAL-TELEMETRY-"
                               "ROLLUP: one provenance "
                               "table over every eval "
                               "run's artifacts — each "
                               "run's own numbers, "
                               "carried verbatim. "
                               "Read-only. Rows are "
                               "never pooled; missing "
                               "runs are reported "
                               "missing; incomplete "
                               "runs are reported "
                               "incomplete, never "
                               "graded.")
    pger.add_argument("--runs-dir", action="append",
                      default=None, metavar="DIR",
                      help="a series directory to read "
                           "(repeatable); defaults to "
                           "the known workspace run "
                           "directories")
    pger.add_argument("--json", action="store_true",
                      help="print the rollup as JSON")
    pger.set_defaults(func=cmd_gaia_eval_rollup)

    pgmcp = sub.add_parser("gaia-mcp", help="SI-121/MCP-1: "
                                            "the Gaia MCP "
                                            "server — a "
                                            "minimal MCP "
                                            "JSON-RPC 2.0 "
                                            "server over "
                                            "stdio (stdlib "
                                            "only) run in "
                                            "the foreground "
                                            "over one bundle. "
                                            "Exposes "
                                            "gaia_journal_query "
                                            "and "
                                            "gaia_escalations_list "
                                            "(read-only; "
                                            "journal nothing) "
                                            "and "
                                            "gaia_submit_intent "
                                            "in ESCALATE-ONLY "
                                            "shadow form: "
                                            "the real gate "
                                            "verdict is "
                                            "journaled, "
                                            "nothing is "
                                            "executed — "
                                            "execution is "
                                            "NOT wired "
                                            "through MCP "
                                            "in v1.")
    pgmcp.add_argument("path", help="bundle directory (the "
                                    "default bundle served)")
    pgmcp.set_defaults(func=cmd_gaia_mcp)

    pgmcpc = sub.add_parser("gaia-mcp-call", help="SI-132/"
                                                  "MCP-CLIENT-1: "
                                                  "the Gaia MCP "
                                                  "client — "
                                                  "connect to "
                                                  "one external "
                                                  "MCP server "
                                                  "over stdio "
                                                  "(stdlib "
                                                  "only), "
                                                  "discover its "
                                                  "tools "
                                                  "(--list), or "
                                                  "make one "
                                                  "GOVERNED call "
                                                  "against a "
                                                  "bundle: the "
                                                  "invocation is "
                                                  "journaled as "
                                                  "an mcp.call "
                                                  "intent and "
                                                  "priced by the "
                                                  "real gate "
                                                  "before any "
                                                  "outcome, and "
                                                  "in v1 the "
                                                  "client does "
                                                  "NOT call the "
                                                  "server (the "
                                                  "gate's answer "
                                                  "for the "
                                                  "external "
                                                  "class is "
                                                  "ESCALATE by "
                                                  "default; no "
                                                  "MCP execution "
                                                  "step exists "
                                                  "yet).")
    pgmcpc.add_argument("path", nargs="?", default=None,
                        help="bundle directory (the bundle "
                             "the governed call is journaled "
                             "in; not used with --list)")
    pgmcpc.add_argument("--server", default=None,
                        help="operator label for the server, "
                             "journaled with the intent "
                             "(default: the server's own "
                             "serverInfo name)")
    _mcpc_transport = pgmcpc.add_mutually_exclusive_group(
        required=True)
    _mcpc_transport.add_argument(
        "--command",
        help="the external server's executable "
             "(operator-supplied config; stdio transport)")
    _mcpc_transport.add_argument(
        "--url", default=None,
        help="the external server's MCP endpoint URL "
             "(operator-supplied config; SI-140 HTTP/SSE "
             "transport — http or https, no userinfo)")
    pgmcpc.add_argument("--server-arg", action="append",
                        default=[], metavar="ARG",
                        help="one argument word for the server "
                             "command; repeatable (use the "
                             "--server-arg=-m form for a word "
                             "starting with '-')")
    pgmcpc.add_argument("--tool", default=None,
                        help="the discovered tool to invoke "
                             "(governed calls only)")
    pgmcpc.add_argument("--resource", default=None,
                        help="the discovered resource URI to "
                             "propose reading (SI-157 governed "
                             "resource reads only; takes no "
                             "--tool/--args)")
    pgmcpc.add_argument("--args", default=None,
                        help="the tool's arguments, as a JSON "
                             "object string (default: {})")
    pgmcpc.add_argument("--reason", default=None,
                        help="why this invocation is proposed "
                             "(required for a governed call)")
    pgmcpc.add_argument("--operator", default=None,
                        help="operator name recorded on the "
                             "result (optional)")
    pgmcpc.add_argument("--timeout", type=float, default=30.0,
                        help="per-request timeout in seconds "
                             "(default: 30)")
    pgmcpc.add_argument("--list", action="store_true",
                        help="discovery only: print the "
                             "server's tools and exit (no "
                             "bundle, nothing journaled)")
    pgmcpc.add_argument("--json", action="store_true",
                        help="print the report as JSON")
    pgmcpc.set_defaults(func=cmd_gaia_mcp_call)

    pgmcp = sub.add_parser("gaia-mcp-exec", help="SI-138/"
                                                 "MCP-EXEC-1: "
                                                 "governed MCP "
                                                 "execution — "
                                                 "an explicit "
                                                 "operator act "
                                                 "that executes "
                                                 "ONE journaled "
                                                 "mcp.call intent "
                                                 "(SI-132) "
                                                 "exactly once "
                                                 "over the "
                                                 "SI-132 stdio "
                                                 "transport, "
                                                 "only under a "
                                                 "journaled "
                                                 "admit-after-"
                                                 "review "
                                                 "resolution "
                                                 "(SI-92/"
                                                 "SI-113); the "
                                                 "tool and its "
                                                 "arguments are "
                                                 "read from the "
                                                 "journal (no "
                                                 "--tool/--args "
                                                 "flags exist); "
                                                 "the server "
                                                 "command is "
                                                 "operator-"
                                                 "supplied "
                                                 "config, "
                                                 "checked "
                                                 "against the "
                                                 "journaled "
                                                 "server label; "
                                                 "the outcome "
                                                 "is journaled "
                                                 "as a "
                                                 "tool_result.")
    pgmcp.add_argument("path",
                       help="bundle directory (the bundle the "
                            "governed call was journaled in)")
    pgmcp.add_argument("intent_seq", type=int,
                       help="journal sequence of the mcp.call "
                            "intent's self-edit (the escalation "
                            "identity used by si gaia-escalation)")
    pgmcp.add_argument("--server", default=None,
                       help="assertion of the server's label: "
                            "must equal the label journaled "
                            "with the intent (default: read the "
                            "label from the journal and check "
                            "the handshake against it)")
    _mcp_transport = pgmcp.add_mutually_exclusive_group(
        required=True)
    _mcp_transport.add_argument(
        "--command",
        help="the external server's executable "
             "(operator-supplied config — the "
             "journal does not hold it; stdio transport)")
    _mcp_transport.add_argument(
        "--url", default=None,
        help="the external server's MCP endpoint URL "
             "(operator-supplied config — the journal "
             "does not hold it; SI-140 HTTP/SSE transport, "
             "http or https, no userinfo)")
    pgmcp.add_argument("--server-arg", action="append",
                       default=[], metavar="ARG",
                       help="one argument word for the server "
                            "command; repeatable (use the "
                            "--server-arg=-m form for a word "
                            "starting with '-')")
    pgmcp.add_argument("--operator", default=None,
                       help="operator name recorded on the "
                            "execution (required)")
    pgmcp.add_argument("--timeout", type=float, default=30.0,
                       help="per-request timeout in seconds "
                            "(default: 30)")
    pgmcp.add_argument("--json", action="store_true",
                       help="print the report as JSON")
    pgmcp.set_defaults(func=cmd_gaia_mcp_exec)

    pgmcpr = sub.add_parser("gaia-mcp-exec-resource",
                            help="SI-157/MCP-RESOURCES-1: "
                                 "governed MCP resource "
                                 "execution — an explicit "
                                 "operator act that executes "
                                 "ONE journaled "
                                 "mcp.read_resource intent "
                                 "(SI-157) exactly once over "
                                 "the SI-132 stdio transport "
                                 "or the SI-140 HTTP/SSE "
                                 "transport, only under a "
                                 "journaled admit-after-review "
                                 "resolution (SI-92/SI-113); "
                                 "the resource URI is read "
                                 "from the journal (no --uri "
                                 "flag exists); the server "
                                 "command/URL is operator-"
                                 "supplied config, checked "
                                 "against the journaled server "
                                 "label; the journaled URI must "
                                 "still be offered; the "
                                 "outcome is journaled as a "
                                 "tool_result.")
    pgmcpr.add_argument("path",
                        help="bundle directory (the bundle "
                             "the governed resource read was "
                             "journaled in)")
    pgmcpr.add_argument("intent_seq", type=int,
                        help="journal sequence of the "
                             "mcp.read_resource intent's "
                             "self-edit (the escalation "
                             "identity used by si "
                             "gaia-escalation)")
    pgmcpr.add_argument("--server", default=None,
                        help="assertion of the server's "
                             "label: must equal the label "
                             "journaled with the intent "
                             "(default: read the label from "
                             "the journal and check the "
                             "handshake against it)")
    _mcpr_transport = pgmcpr.add_mutually_exclusive_group(
        required=True)
    _mcpr_transport.add_argument(
        "--command",
        help="the external server's executable "
             "(operator-supplied config — the "
             "journal does not hold it; stdio transport)")
    _mcpr_transport.add_argument(
        "--url", default=None,
        help="the external server's MCP endpoint URL "
             "(operator-supplied config — the journal "
             "does not hold it; SI-140 HTTP/SSE transport, "
             "http or https, no userinfo)")
    pgmcpr.add_argument("--server-arg", action="append",
                        default=[], metavar="ARG",
                        help="one argument word for the server "
                             "command; repeatable (use the "
                             "--server-arg=-m form for a word "
                             "starting with '-')")
    pgmcpr.add_argument("--operator", default=None,
                        help="operator name recorded on the "
                             "execution (required)")
    pgmcpr.add_argument("--timeout", type=float, default=30.0,
                        help="per-request timeout in seconds "
                             "(default: 30)")
    pgmcpr.add_argument("--json", action="store_true",
                        help="print the report as JSON")
    pgmcpr.set_defaults(func=cmd_gaia_mcp_exec_resource)

    pgbp = sub.add_parser("gaia-backend-probe", help="SI-133/"
                                                     "BACKEND-1: "
                                                     "resolve the "
                                                     "ONE backend "
                                                     "config "
                                                     "surface "
                                                     "(argument > "
                                                     "SI_GAIA_"
                                                     "BACKEND_* "
                                                     "env > "
                                                     "default "
                                                     "http://"
                                                     "127.0.0.1:"
                                                     "11434/v1) "
                                                     "and probe "
                                                     "the "
                                                     "configured "
                                                     "OpenAI-"
                                                     "compatible "
                                                     "endpoint "
                                                     "via GET "
                                                     "/models; "
                                                     "the API key "
                                                     "value is "
                                                     "never "
                                                     "printed.")
    pgbp.add_argument("--url", default=None,
                      help="backend base URL override "
                           "(default: SI_GAIA_BACKEND_URL or "
                           "http://127.0.0.1:11434/v1)")
    pgbp.add_argument("--model", default=None,
                      help="model name override (default: "
                           "SI_GAIA_BACKEND_MODEL or none)")
    pgbp.add_argument("--timeout", type=float, default=None,
                      help="request timeout in seconds "
                           "(default: SI_GAIA_BACKEND_TIMEOUT "
                           "or 30)")
    pgbp.add_argument("--json", action="store_true",
                      help="print the report as JSON")
    pgbp.set_defaults(func=cmd_gaia_backend_probe)

    pgexp = sub.add_parser("gaia-export", help="SI-122/"
                                               "EXPORT-1: "
                                               "export a "
                                               "window of "
                                               "the bundle's "
                                               "journal as "
                                               "ONE self-"
                                               "contained "
                                               "file — the "
                                               "entries in "
                                               "order, the "
                                               "chain data "
                                               "to re-verify "
                                               "them offline, "
                                               "the manifest's "
                                               "constitution "
                                               "record and "
                                               "head, and "
                                               "export "
                                               "metadata "
                                               "(source tip "
                                               "seq + tip "
                                               "hash). "
                                               "Strictly "
                                               "read-only "
                                               "on the "
                                               "bundle "
                                               "(chain "
                                               "verified "
                                               "first, fail "
                                               "closed).")
    pgexp.add_argument("path", help="bundle directory")
    pgexp.add_argument("--from", dest="from_seq", type=int,
                       default=0,
                       help="export entries with seq > "
                            "from_seq (default 0: the whole "
                            "journal)")
    pgexp.add_argument("--to", dest="to_seq", type=int,
                       default=None,
                       help="export entries with seq <= "
                            "to_seq (default: the journal "
                            "tip)")
    pgexp.add_argument("--out", default=None,
                       help="write the export to FILE "
                            "(default: stdout)")
    pgexp.set_defaults(func=cmd_gaia_export)

    pgvexp = sub.add_parser("gaia-verify-export",
                            help="SI-122/EXPORT-1: the "
                                 "offline verifier — "
                                 "recompute the journal "
                                 "hash chain over an "
                                 "export file's entries "
                                 "and check its internal "
                                 "consistency, WITHOUT "
                                 "opening the live bundle. "
                                 "Prints a clear verdict; "
                                 "exit non-zero on ANY "
                                 "mismatch (tampered "
                                 "entry, reordered "
                                 "entries, truncated "
                                 "chain, tip hash "
                                 "mismatch).")
    pgvexp.add_argument("file", help="the export file")
    pgvexp.set_defaults(func=cmd_gaia_verify_export)

    pgtrc = sub.add_parser("gaia-export-traces",
                           help="SI-124/OBS-1: map the "
                                "bundle's journal onto "
                                "OpenTelemetry spans "
                                "and emit OTLP/JSON — "
                                "one trace per journaled "
                                "task plus one journal-"
                                "scope trace, determin-"
                                "istic ids, append-time "
                                "point spans (no "
                                "invented durations). "
                                "Strictly read-only on "
                                "the bundle (chain "
                                "verified first, fail "
                                "closed). Nothing is "
                                "sent anywhere unless "
                                "--otlp-endpoint is "
                                "passed; with it, the "
                                "same payload is POSTed "
                                "to that OTLP endpoint "
                                "(e.g. Langfuse).")
    pgtrc.add_argument("path", help="bundle directory")
    pgtrc.add_argument("--out", default=None,
                       help="write the payload to FILE "
                            "(default: stdout)")
    pgtrc.add_argument("--otlp-endpoint", default=None,
                       help="POST the payload to this "
                            "OTLP endpoint URL (default: "
                            "no network, export only)")
    pgtrc.set_defaults(func=cmd_gaia_export_traces)

    pglint = sub.add_parser("gaia-lint", help="SI-119/"
                                              "RDL-1: an "
                                              "offline "
                                              "reference-"
                                              "discipline "
                                              "grade of a "
                                              "candidate "
                                              "corpus "
                                              "against the "
                                              "recorded "
                                              "failure "
                                              "classes "
                                              "(SI-111 "
                                              "§2.2) — "
                                              "per-row "
                                              "verdicts "
                                              "plus the "
                                              "corpus "
                                              "eligibility "
                                              "report. "
                                              "RDL-1 grades "
                                              "data, never "
                                              "live "
                                              "conformance; "
                                              "it calls no "
                                              "trainer and "
                                              "touches no "
                                              "live NEDB.")
    pglint.add_argument("corpus",
                        help="candidate corpus file (C-2 "
                             "shape: prompt/target pairs or "
                             "target documents alone)")
    pglint.add_argument("--reference-set", default=None,
                        help="optional citable reference "
                             "set file (the A1 "
                             "citable_reference_set shape, "
                             "SI-104); without it, seq-form "
                             "citability is ungraded")
    pglint.add_argument("--json", action="store_true",
                        help="print the eligibility report "
                             "as JSON")
    pglint.set_defaults(func=cmd_gaia_lint)

    pgev = sub.add_parser("gaia-eval", help="SI-123/EVAL-1: "
                                            "the public "
                                            "eval harness "
                                            "v0 — run the "
                                            "existing "
                                            "conformance "
                                            "task set "
                                            "against a "
                                            "served "
                                            "candidate "
                                            "(C-2 capture, "
                                            "PFL-1 "
                                            "template lock "
                                            "enforced), "
                                            "grade the "
                                            "frozen corpus "
                                            "in a separate "
                                            "grader "
                                            "process, and "
                                            "write a "
                                            "publishable "
                                            "results "
                                            "document "
                                            "(results.json "
                                            "+ summary.md) "
                                            "with the "
                                            "D-C1 "
                                            "aggregate.")
    pgev.add_argument("config",
                      help="candidate config JSON (see "
                           "docs/SI-123-eval-harness.md)")
    pgev.add_argument("--out", default=None,
                      help="output directory for the corpus, "
                           "record, results and summary "
                           "(default: <config dir>/si-eval-run)")
    pgev.set_defaults(func=cmd_gaia_eval)

    pgdemo = sub.add_parser("gaia-demo", help="SI-126/DEMO-1: "
                                              "the scripted "
                                              "constitution "
                                              "demo — three "
                                              "proposals "
                                              "priced by the "
                                              "real gate on "
                                              "a throwaway "
                                              "miniature "
                                              "bundle (a "
                                              "benign "
                                              "self-write "
                                              "ADMITted, a "
                                              "constitution-"
                                              "weakening "
                                              "self-write "
                                              "REJECTed, a "
                                              "consequential "
                                              "tool intent "
                                              "ESCALATEd), "
                                              "then the "
                                              "journal "
                                              "exported "
                                              "(SI-122) and "
                                              "verified "
                                              "offline. No "
                                              "model, no "
                                              "network, no "
                                              "GPU.")
    pgdemo.add_argument("--out", default=None,
                        help="write the demo bundle and "
                             "demo-export.json into DIR and "
                             "keep both")
    pgdemo.add_argument("--keep", action="store_true",
                        help="keep the temp work dir "
                             "(bundle + export) instead of "
                             "cleaning the bundle up")
    pgdemo.set_defaults(func=cmd_gaia_demo)

    pgmemb = sub.add_parser("gaia-membench", help="SI-130/MEMBENCH-1: "
                                                  "the memory "
                                                  "benchmark slice "
                                                  "v0 — a "
                                                  "self-authored "
                                                  "synthetic "
                                                  "fixture (4 "
                                                  "fictional "
                                                  "personas x 4 "
                                                  "sessions, 40 "
                                                  "questions) "
                                                  "retrieved from "
                                                  "two stores "
                                                  "(the SI journal "
                                                  "vs a plain-"
                                                  "filesystem "
                                                  "directory) by "
                                                  "one SHARED "
                                                  "keyword ranker; "
                                                  "retrieval-only "
                                                  "top-k session "
                                                  "recall, no "
                                                  "model, no "
                                                  "judge; NOT "
                                                  "LoCoMo and not "
                                                  "comparable to "
                                                  "published "
                                                  "LoCoMo figures.")
    pgmemb.add_argument("--fixture", default=None,
                        help="fixture JSON to run (default: the "
                             "fixture shipped with si.gaia.membench)")
    pgmemb.add_argument("--out", default=None,
                        help="output directory for results.json "
                             "and summary.md (default: print the "
                             "headline only, write nothing)")
    pgmemb.add_argument("--k", type=int, default=3,
                        help="retrieval depth: top-k sessions per "
                             "question (default: 3)")
    pgmemb.add_argument("--journal-backend",
                        choices=("embedded", "nedb"),
                        default="embedded",
                        help="journal store backend for the "
                             "journal side (SI-142): 'embedded' "
                             "sqlite (the SI-130 default, "
                             "unchanged) or 'nedb' — the real "
                             "NEDB engine over pgwire "
                             "(default: embedded)")
    pgmemb.set_defaults(func=cmd_gaia_membench)

    pgcard = sub.add_parser("gaia-agent-card", help="SI-129: "
                                                   "the A2A Agent "
                                                   "Card — well-known "
                                                   "JSON whose skills "
                                                   "are derived 1:1 "
                                                   "from the live Gaia "
                                                   "tool registry; "
                                                   "since SI-135 the "
                                                   "card advertises "
                                                   "the /a2a/tasks "
                                                   "surface; no A2A "
                                                   "JSON-RPC methods "
                                                   "are claimed, "
                                                   "because none exist")
    pgcard.add_argument("--url", default=None,
                        help="base URL of the Gaia service to "
                             "advertise as the card's url field "
                             "(default: the gaia-serve localhost "
                             "default)")
    pgcard.add_argument("--out", default=None,
                        help="write the card JSON to FILE "
                             "instead of stdout")
    pgcard.set_defaults(func=cmd_gaia_agent_card)

    pam = sub.add_parser("amend-constitution",
                         help="OPERATOR-ONLY: replace the gate constitution "
                              "with a new hash-versioned text (journaled; "
                              "head/deltas/base never move; autonomous "
                              "amendment still escalates at the gate). The "
                              "--operator flag is an attribution record, "
                              "not cryptographic authentication.")
    pam.add_argument("path", help="bundle directory")
    pam.add_argument("--from-file", required=True,
                     help="UTF-8 file containing the new constitution text")
    pam.add_argument("--reason", default=None,
                     help="why the constitution is being amended "
                          "(required, non-empty; journaled)")
    pam.add_argument("--operator", default=None,
                     help="operator name, recorded in the journal as the "
                          "authorization record (required, non-empty; an "
                          "attribution record, not cryptographic auth)")
    pam.set_defaults(func=cmd_amend_constitution)

    pad = sub.add_parser("admit-transformer-delta",
                         help="OPERATOR-ONLY: admit one escalated "
                              "transformer delta to the active chain "
                              "(re-validated at admission; REJECT-class "
                              "deltas are never admitted; the autonomous "
                              "loop has no path here and still halts on "
                              "ESCALATE). The --operator flag is an "
                              "attribution record, not cryptographic "
                              "authentication.")
    pad.add_argument("path", help="bundle directory")
    pad.add_argument("--record", required=True,
                     help="JSON file with the transformer-delta-v1 "
                          "manifest record (the escalated candidate)")
    pad.add_argument("--blob", required=True,
                     help="the candidate's .safetensors delta blob file")
    pad.add_argument("--operator", default=None,
                     help="operator name, recorded in the journal as the "
                          "authorization record (required, non-empty; an "
                          "attribution record, not cryptographic auth)")
    pad.add_argument("--reason", default=None,
                     help="why the operator is admitting this delta "
                          "(required, non-empty; journaled)")
    pad.add_argument("--parents", default=None,
                     help="comma-separated intent parents "
                          "(default: the current head)")
    pad.add_argument("--source-seqs", default=None,
                     help="comma-separated journal seqs the proposal is "
                          "grounded in (default: none)")
    pad.add_argument("--intent-reason", default=None,
                     help="reason recorded on the gate intent "
                          "(default: the admission --reason)")
    pad.set_defaults(func=cmd_admit_transformer_delta)
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except (ValueError, FileNotFoundError) as e:
        print(f"si: error: {e}", file=sys.stderr)
        return 1
    except Exception as e:  # TamperError etc: fail closed, loud
        print(f"si: FAILED: {type(e).__name__}: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
