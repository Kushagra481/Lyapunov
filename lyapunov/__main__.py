"""Command line: run the proxy, answer approval requests, and read the audit log."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from lyapunov.approval import DenyAll, FolderApprover
from lyapunov.audit import AuditLog, LogBroken, read_log


def _proxy(args: argparse.Namespace) -> int:
    import httpx

    from lyapunov.gate import Gate
    from lyapunov.mapping import load_mapping
    from lyapunov.proxy import build_proxy
    from lyapunov.risk import load_policy
    from lyapunov.twin import FleetReader
    from sim.netguard import require_local_bind, require_local_url

    require_local_url(args.upstream)
    host = require_local_bind(args.host)
    inventory = json.loads(args.inventory.read_text("utf-8")) if args.inventory else None
    policy = load_policy(args.policy) if args.policy else load_policy()
    if args.approvals:
        approver = FolderApprover(args.approvals, policy.approval_timeout_seconds)
    else:
        approver = DenyAll()
    reader = FleetReader(httpx.Client(timeout=30), args.fleet, policy.in_flight_slack)
    gate = Gate(reader, policy, approver, AuditLog(args.log), shadow=args.shadow)
    proxy = build_proxy(args.upstream, gate, load_mapping(args.mapping, inventory))
    print(f"{'Shadow' if args.shadow else 'Enforcing'} proxy for {args.upstream}", file=sys.stderr)
    proxy.run(transport="http", host=host, port=args.port)
    return 0


def _verify(args: argparse.Namespace) -> int:
    try:
        records = list(read_log(args.log))
    except (LogBroken, OSError) as e:
        print(f"BROKEN: {e}")
        return 1
    head = records[-1]["hash"] if records else "none"
    if args.head and args.head != head:
        print(f"BROKEN: the last record is {head}, not {args.head}. Records are missing.")
        return 1
    print(f"OK: {len(records)} records, head {head}")
    return 0


def _explain(args: argparse.Namespace) -> int:
    try:
        records = [r for r in read_log(args.log) if r.get("decision") == args.decision]
    except (LogBroken, OSError) as e:
        print(f"BROKEN: {e}")
        return 1
    if not records:
        print(f"No decision {args.decision} in {args.log}")
        return 1
    for r in records:
        if r["event"] != "decision":
            extra = {
                k: r[k] for k in r if k not in ("seq", "time", "event", "decision", "prev", "hash")
            }
            print(f"{r['time']}  {r['event']}: {json.dumps(extra)}")
            continue
        a = r["action"]
        arguments = ", ".join(f"{k}={v}" for k, v in a["args"].items())
        print(f"{r['time']}  {a['tool']}({arguments}) on {a['server_id']}")
        print(
            f"  verdict   {r['verdict']}{'' if r['enforced'] else ' (shadow mode, not enforced)'}"
        )
        print(f"  risk      {r['v_before']} -> peak {r['v_peak']} -> {r['v_after']}")
        print(f"  violated  {', '.join(r['violated']) or 'nothing'}")
        print(f"  reason    {r['reason']}")
    return 0


def _pending(args: argparse.Namespace) -> int:
    for ticket, r in FolderApprover.pending(args.approvals).items():
        print(f"{ticket}  {r.action.tool} on {r.action.server_id} {r.action.args}\n    {r.reason}")
    return 0


def _answer(args: argparse.Namespace) -> int:
    try:
        FolderApprover.answer(args.approvals, args.ticket, args.command == "approve")
    except KeyError:
        print(f"No open request {args.ticket}")
        return 1
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="lyapunov", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    p = commands.add_parser("proxy", help="run the gate in front of an MCP server")
    p.add_argument("--upstream", required=True, help="MCP URL of the server to protect")
    p.add_argument("--fleet", required=True, help="base URL the gate reads the fleet from")
    p.add_argument("--mapping", default="ops", help="name or file of a tool mapping")
    p.add_argument("--inventory", type=Path, help="JSON file: BMC address -> server id")
    p.add_argument("--policy", type=Path)
    p.add_argument("--log", type=Path, default=Path("lyapunov-audit.jsonl"))
    p.add_argument("--approvals", type=Path, help="folder for approval requests; none: deny all")
    p.add_argument("--shadow", action="store_true", help="log decisions but block nothing")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8800)
    p.set_defaults(run=_proxy)

    p = commands.add_parser("verify-log", help="check the hash chain of an audit log")
    p.add_argument("log", type=Path)
    p.add_argument("--head", help="hash the last record should have")
    p.set_defaults(run=_verify)

    p = commands.add_parser("explain", help="show why a decision was made")
    p.add_argument("decision")
    p.add_argument("--log", type=Path, default=Path("lyapunov-audit.jsonl"))
    p.set_defaults(run=_explain)

    p = commands.add_parser("pending", help="list open approval requests")
    p.add_argument("--approvals", type=Path, required=True)
    p.set_defaults(run=_pending)
    for name in ("approve", "deny"):
        p = commands.add_parser(name, help=f"{name} a request")
        p.add_argument("ticket")
        p.add_argument("--approvals", type=Path, required=True)
        p.set_defaults(run=_answer)

    args = parser.parse_args(argv)
    return args.run(args)


if __name__ == "__main__":
    sys.exit(main())
