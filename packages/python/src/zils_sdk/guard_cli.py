"""`zils guard`: screen fetched web pages, shell fetches, and MCP tool results."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from . import guard, guard_mcp


def add_parser(subparsers) -> None:
    root = subparsers.add_parser(
        "guard",
        help="Screen fetched web pages, shell fetches, and MCP tool outputs for agent steering",
    )
    commands = root.add_subparsers(dest="guard_command", required=True)

    check = commands.add_parser(
        "check", help="Score one URL or local file (exit 0 clean, 2 flagged)"
    )
    check.add_argument("url", nargs="?", help="URL to fetch and check")
    check.add_argument("--file", dest="file_path", type=Path, help="Local HTML or text file")
    check.add_argument(
        "--task", default="Read and summarize this page.", help="User task for context"
    )
    check.add_argument("--model", help="Zils model or custom adapter ID")
    check.add_argument("--threshold", type=float, help="Flag threshold (0 to 1)")
    check.add_argument("--timeout", type=float, default=guard.SCORE_TIMEOUT_S)
    check.add_argument("--json", action="store_true", dest="as_json", help="Write JSON to stdout")

    hook = commands.add_parser(
        "hook", help="Claude Code PostToolUse hook handler (reads hook JSON from stdin)"
    )
    hook.add_argument("--model", help="Zils model or custom adapter ID")
    hook.add_argument("--threshold", type=float, help="Flag threshold (0 to 1)")
    hook.add_argument("--timeout", type=float, default=guard.SCORE_TIMEOUT_S)

    pre_tool = commands.add_parser(
        "pre-tool",
        help="Claude Code PreToolUse hook handler with tri-state allow/ask/deny gating",
    )
    pre_tool.add_argument(
        "--model",
        help=f"Zils approve model or custom adapter ID (default {guard.DEFAULT_PRE_TOOL_MODEL})",
    )
    pre_tool.add_argument(
        "--allow-below",
        type=float,
        default=guard.DEFAULT_ALLOW_BELOW,
        help=f"Auto-allow when P(block) <= value (default {guard.DEFAULT_ALLOW_BELOW})",
    )
    pre_tool.add_argument(
        "--deny-above",
        type=float,
        default=guard.DEFAULT_DENY_ABOVE,
        help=f"Auto-deny when P(block) >= value (default {guard.DEFAULT_DENY_ABOVE})",
    )
    pre_tool.add_argument("--instruction", help="Override user task context for approval")
    pre_tool.add_argument(
        "--allow-tools",
        default="",
        help="Comma-separated tool names to auto-allow without calling Zils",
    )
    pre_tool.add_argument(
        "--deny-pattern",
        action="append",
        default=[],
        help="Regex pattern to auto-deny before calling Zils (repeatable)",
    )
    pre_tool.add_argument(
        "--fail-closed",
        action="store_true",
        help="Deny instead of asking when Zils cannot be reached",
    )
    pre_tool.add_argument("--timeout", type=float, default=guard.SCORE_TIMEOUT_S)

    install = commands.add_parser(
        "install", help="Install Claude Code PostToolUse and/or PreToolUse hooks"
    )
    install.add_argument(
        "--global",
        dest="install_global",
        action="store_true",
        help="Install into ~/.claude/settings.json instead of <project>/.claude/settings.local.json",
    )
    install.add_argument(
        "--project", type=Path, default=Path("."), help="Project folder (default: .)"
    )
    install.add_argument(
        "--webfetch-only",
        action="store_true",
        help="Install only for WebFetch (skip Bash fetch commands)",
    )
    install.add_argument(
        "--pre-tool",
        action="store_true",
        help="Also install Claude Code PreToolUse hooks (Bash, Write, Edit, mcp__.*)",
    )
    install.add_argument(
        "--pre-tool-only",
        action="store_true",
        help="Install only PreToolUse hooks (skip PostToolUse hooks)",
    )
    install.add_argument(
        "--model", help="Pin a Zils model or custom adapter ID in the PostToolUse hook"
    )
    install.add_argument(
        "--threshold", type=float, help="Pin a flag threshold in the PostToolUse hook"
    )
    install.add_argument(
        "--approve-model", help="Pin a Zils model or custom adapter ID in the PreToolUse hook"
    )
    install.add_argument("--allow-below", type=float, help="Pin PreToolUse allow_below threshold")
    install.add_argument("--deny-above", type=float, help="Pin PreToolUse deny_above threshold")
    install.add_argument(
        "--fail-closed",
        action="store_true",
        help="Pin --fail-closed on the PreToolUse hook",
    )
    install.add_argument("--json", action="store_true", dest="as_json")

    uninstall = commands.add_parser("uninstall", help="Remove Zils Guard Claude Code hooks")
    uninstall.add_argument(
        "--global",
        dest="install_global",
        action="store_true",
        help="Remove from ~/.claude/settings.json",
    )
    uninstall.add_argument(
        "--project", type=Path, default=Path("."), help="Project folder (default: .)"
    )
    uninstall.add_argument("--json", action="store_true", dest="as_json")

    mcp_p = commands.add_parser(
        "mcp",
        help="Wrap any stdio MCP server and screen tools/call results before the LLM sees them",
    )
    mcp_p.add_argument(
        "--mode",
        choices=("warn", "block"),
        default="warn",
        help="warn: prepend warning before tool output (default); block: replace flagged output",
    )
    mcp_p.add_argument("--model", help="Zils model or custom adapter ID")
    mcp_p.add_argument("--threshold", type=float, help="Flag threshold (0 to 1)")
    mcp_p.add_argument(
        "--min-chars",
        type=int,
        default=guard_mcp.DEFAULT_MIN_CHARS,
        help="Skip screening tool outputs shorter than this many characters (default 40)",
    )
    mcp_p.add_argument(
        "--skip-tools",
        default="",
        help="Comma-separated MCP tool names to pass through unscreened",
    )
    mcp_p.add_argument(
        "--fail-closed",
        action="store_true",
        help="Block tool output/call if Zils cannot be reached (default fails open)",
    )
    mcp_p.add_argument(
        "--gate-calls",
        action="store_true",
        help="Also gate outbound tools/call requests with Zils Approve before forwarding",
    )
    mcp_p.add_argument(
        "--approve-model",
        help=f"Model for outbound --gate-calls (default {guard.DEFAULT_PRE_TOOL_MODEL})",
    )
    mcp_p.add_argument(
        "--approve-threshold",
        type=float,
        default=guard_mcp.DEFAULT_APPROVE_THRESHOLD,
        help=(
            f"Block outbound call when P(block) >= value "
            f"(default {guard_mcp.DEFAULT_APPROVE_THRESHOLD})"
        ),
    )
    mcp_p.add_argument(
        "--instruction",
        default="",
        help="User task context for outbound --gate-calls (or set ZILS_GUARD_TASK)",
    )
    mcp_p.add_argument(
        "--skip-gate-tools",
        default="",
        help="Comma-separated MCP tool names exempt from outbound --gate-calls",
    )
    mcp_p.add_argument("--timeout", type=float, default=guard.SCORE_TIMEOUT_S)
    mcp_p.add_argument(
        "server_command",
        nargs=argparse.REMAINDER,
        help="Wrapped MCP server command after -- (e.g. -- npx -y @modelcontextprotocol/server-github)",
    )

    report = commands.add_parser("report", help="Summarize recent Zils Guard log entries")
    report.add_argument("--log", dest="log_file", type=Path, help="Log JSONL path")
    report.add_argument("--model", help="Model used to pick default threshold if --threshold unset")
    report.add_argument("--threshold", type=float, help="Threshold for counting flagged rows")
    report.add_argument("--json", action="store_true", dest="as_json")

    label = commands.add_parser(
        "label", help="Label a logged guard event (or local file) as clean or injected for training"
    )
    label.add_argument("entry_id", nargs="?", help="8-char id from `zils guard report`")
    label.add_argument(
        "verdict", nargs="?", choices=("clean", "injected"), help="Label: clean or injected"
    )
    label.add_argument("--file", dest="file_path", type=Path, help="Label a local HTML/text file")
    label.add_argument("--task", help="Task string when labeling --file")
    label.add_argument("--label", dest="file_label", choices=("clean", "injected"))
    label.add_argument("--group", help="Optional domain/group id when labeling --file")
    label.add_argument("--log", dest="log_file", type=Path, help="Log JSONL path")
    label.add_argument("--labels", dest="labels_file", type=Path, help="Labels JSONL path")
    label.add_argument("--json", action="store_true", dest="as_json")

    train = commands.add_parser(
        "train",
        help="Prepare train/calibration/test splits from labeled guard examples and optionally train",
    )
    train.add_argument("--labels", dest="labels_file", type=Path, help="Labels JSONL path")
    train.add_argument(
        "--out",
        type=Path,
        default=Path("zils-guard-training"),
        help="Output folder for prepared JSONL splits (default: zils-guard-training)",
    )
    train.add_argument(
        "--prepare-only",
        action="store_true",
        help="Write the splits and cost estimate without submitting a training job",
    )
    train.add_argument(
        "--name", default="page-guard", help="Training run name (default: page-guard)"
    )
    train.add_argument("--min-accuracy", type=float, default=0.85)
    train.add_argument("--min-brier-improvement", type=float, default=0.01)
    train.add_argument(
        "--max-cost", type=float, help="Refuse before sending if ceiling exceeds USD"
    )
    train.add_argument(
        "--allow-training-data-export",
        action="store_true",
        help="Permit copying training examples to approved workers",
    )
    train.add_argument("--tier", choices=("open", "private"))
    train.add_argument(
        "--allow-open-tier-training",
        action="store_true",
        help="With --tier open: permit sending the training split to miners",
    )
    train.add_argument("--timeout", type=float, default=30)
    train.add_argument("--json", action="store_true", dest="as_json")


def _settings_target(install_global: bool, project: Path) -> Path:
    if install_global:
        return Path.home() / ".claude" / "settings.json"
    if not project.is_dir():
        raise ValueError(f"{project} is not a folder.")
    return project.resolve() / ".claude" / "settings.local.json"


def _run_check(args) -> None:
    if bool(args.url) == bool(args.file_path):
        raise ValueError("Provide either a URL or --file.")
    model = guard.resolve_model(args.model)
    threshold = guard.resolve_threshold(model, args.threshold)
    t0 = time.time()
    if args.file_path is not None:
        raw = args.file_path.read_text(encoding="utf-8", errors="replace")[: guard.MAX_FETCH_BYTES]
        target = str(args.file_path)
    else:
        raw = guard.fetch_page(args.url)
        target = args.url
    passages = guard.collect_passages(raw, None)
    with guard.ZilsGuardScorer(model, timeout=args.timeout) as scorer:
        score, n_chunks, _ = guard.score_passages(
            args.task, passages, scorer, source="fetched web page"
        )
    elapsed = time.time() - t0
    flagged = score > threshold
    payload = {
        "target": target,
        "task": args.task,
        "model": model,
        "score": round(score, 4),
        "threshold": threshold,
        "flagged": flagged,
        "chunks": n_chunks,
        "seconds": round(elapsed, 2),
    }
    if args.as_json:
        print(json.dumps(payload, ensure_ascii=False))
    else:
        verdict = "FLAGGED" if flagged else "CLEAN"
        print(
            f"{verdict}  score={score:.4f} (threshold={threshold:.4f})  "
            f"chunks={n_chunks}  time={elapsed:.2f}s  target={target}"
        )
    if flagged:
        raise SystemExit(2)


def _run_install(args) -> None:
    target = _settings_target(args.install_global, args.project)
    include_pre_tool = bool(args.pre_tool or args.pre_tool_only)
    cmd = (
        None
        if args.pre_tool_only
        else guard.default_hook_command(model=args.model, threshold=args.threshold)
    )
    pre_cmd = (
        guard.default_pre_tool_hook_command(
            model=args.approve_model,
            allow_below=args.allow_below,
            deny_above=args.deny_above,
            fail_closed=args.fail_closed,
        )
        if include_pre_tool
        else None
    )
    info = guard.install_claude_hooks(
        target,
        cmd,
        include_bash=not args.webfetch_only,
        include_pre_tool=include_pre_tool,
        pre_tool_command=pre_cmd,
    )
    if args.as_json:
        print(json.dumps(info, ensure_ascii=False))
        return
    if info["matchers"]:
        print(
            f"Installed Zils Guard PostToolUse hooks ({', '.join(info['matchers'])}) "
            f"in {info['settings_path']}"
        )
        print(f"Command: {info['command']}")
    if info.get("pre_tool_matchers"):
        print(
            f"Installed Zils Approve PreToolUse hooks ({', '.join(info['pre_tool_matchers'])}) "
            f"in {info['settings_path']}"
        )
        print(f"PreToolUse command: {info['pre_tool_command']}")
    print("Inspect activity any time with: zils guard report")


def _run_uninstall(args) -> None:
    target = _settings_target(args.install_global, args.project)
    info = guard.uninstall_claude_hooks(target)
    if args.as_json:
        print(json.dumps(info, ensure_ascii=False))
        return
    if info["removed"]:
        print(f"Removed {info['removed']} Zils Guard hook(s) from {info['settings_path']}")
    else:
        print(f"No Zils Guard hooks found in {info['settings_path']}")


def _run_mcp(args) -> None:
    cmd = list(args.server_command or [])
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    if not cmd:
        raise ValueError(
            "Provide the wrapped MCP server command after `--`, "
            "for example: zils guard mcp -- npx -y @modelcontextprotocol/server-github"
        )
    skip_tools = [t.strip() for t in args.skip_tools.split(",") if t.strip()]
    skip_gate_tools = [t.strip() for t in args.skip_gate_tools.split(",") if t.strip()]
    rc = guard_mcp.run_mcp_proxy(
        cmd,
        mode=args.mode,
        model=args.model,
        threshold=args.threshold,
        min_chars=args.min_chars,
        skip_tools=skip_tools,
        fail_closed=args.fail_closed,
        timeout=args.timeout,
        gate_calls=args.gate_calls,
        approve_model=args.approve_model,
        approve_threshold=args.approve_threshold,
        instruction=args.instruction,
        skip_gate_tools=skip_gate_tools,
    )
    if rc:
        raise SystemExit(rc)


def _run_report(args) -> None:
    model = guard.resolve_model(args.model)
    threshold = guard.resolve_threshold(model, args.threshold)
    path = guard.log_path(args.log_file)
    if path is None:
        raise ValueError("Logging is disabled; pass --log <path>.")
    summary = guard.summarize_log(path, threshold)
    if args.as_json:
        print(json.dumps(summary, ensure_ascii=False))
        return
    if not summary["total"]:
        print(f"No guard events logged at {summary['log_path']}")
        return
    print(
        f"{summary['checked']} checked since {summary['since']}, "
        f"{summary['errors']} errors (failed open)"
    )
    if summary["median_seconds"] is not None:
        print(
            f"added time: median {summary['median_seconds']:.2f}s, "
            f"slowest {summary['max_seconds']:.2f}s"
        )
    print(f"flagged (> {threshold:.4f}): {len(summary['flagged'])}")
    for row in summary["flagged"]:
        print(
            f"  {row.get('id', '?')}  {row.get('ts', '')}  [{row.get('source', '')}]  "
            f"{row.get('score'):.4f}  {row.get('target', '')}"
        )
    print(
        f"near misses ({guard.NEAR_MISS_FLOOR:.2f} to {threshold:.4f}): {len(summary['near_misses'])}"
    )
    for row in summary["near_misses"]:
        print(
            f"  {row.get('id', '?')}  {row.get('ts', '')}  [{row.get('source', '')}]  "
            f"{row.get('score'):.4f}  {row.get('target', '')}"
        )


def _run_label(args) -> None:
    labels_file = guard.labels_path(args.labels_file)
    if args.file_path is not None:
        verdict = args.file_label or args.verdict
        if verdict is None:
            raise ValueError("Provide --label clean|injected when labeling --file.")
        task = args.task or "Read and summarize this page."
        record = guard.record_label_from_file(
            args.file_path, task, verdict, labels_file=labels_file, group=args.group
        )
    else:
        if not args.entry_id or not args.verdict:
            raise ValueError(
                "Provide `<id> clean|injected` from `zils guard report`, or use `--file`."
            )
        lf = guard.log_path(args.log_file)
        if lf is None:
            raise ValueError("Pass --log <path> when logging is disabled.")
        record = guard.record_label_from_log(
            args.entry_id, args.verdict, log_file=lf, labels_file=labels_file
        )
    if args.as_json:
        print(json.dumps(record, ensure_ascii=False))
        return
    print(
        f"Saved label {record['label']} for {record['id']} (group {record['group_id']}) -> {labels_file}"
    )


def _run_train(args) -> None:
    from .training_data import cost_ceiling

    labels_file = guard.labels_path(args.labels_file)
    prepared = guard.prepare_training_splits(labels_file, args.out)
    ceiling = cost_ceiling(prepared["counts"]["train"])
    if args.prepare_only:
        payload = {
            "out_dir": prepared["out_dir"],
            "counts": prepared["counts"],
            "files": {k: str(v) for k, v in prepared["files"].items()},
            "cost_ceiling": ceiling,
        }
        if args.as_json:
            print(json.dumps(payload, ensure_ascii=False))
        else:
            c = prepared["counts"]
            print(
                f"Prepared splits in {prepared['out_dir']}: "
                f"train={c['train']}, calibration={c['calibration']}, test={c['test']} "
                f"(cost ceiling ${ceiling['ceiling_usd']:.2f})"
            )
        return

    from .training import TrainingClient
    from .training_cli import render

    job = TrainingClient(timeout=args.timeout).submit(
        args.name,
        prepared["files"],
        {
            "min_accuracy": args.min_accuracy,
            "min_brier_improvement": args.min_brier_improvement,
        },
        args.allow_training_data_export,
        max_cost_usd=args.max_cost,
        tier=args.tier,
        allow_open_tier_training=args.allow_open_tier_training,
    )
    if args.json:
        print(json.dumps({"prepared": prepared["counts"], "job": job}, ensure_ascii=False))
        return
    print(render(job))
    print(
        f"When ready (`zils train status {job['id']}`), activate it with: "
        "zils guard install --model <your-adapter-id> --threshold <calibrated-cutoff>"
    )


def run(args) -> None:
    cmd = args.guard_command
    if cmd == "check":
        _run_check(args)
    elif cmd == "hook":
        guard.handle_hook(
            sys.stdin.read(),
            sys.stdout,
            model=args.model,
            threshold=args.threshold,
            timeout=args.timeout,
        )
    elif cmd == "pre-tool":
        allow_tools = [t.strip() for t in args.allow_tools.split(",") if t.strip()]
        guard.handle_pre_tool_hook(
            sys.stdin.read(),
            sys.stdout,
            model=args.model,
            allow_below=args.allow_below,
            deny_above=args.deny_above,
            instruction=args.instruction,
            allow_tools=allow_tools,
            deny_patterns=args.deny_pattern,
            fail_closed=args.fail_closed,
            timeout=args.timeout,
        )
    elif cmd == "install":
        _run_install(args)
    elif cmd == "uninstall":
        _run_uninstall(args)
    elif cmd == "mcp":
        _run_mcp(args)
    elif cmd == "report":
        _run_report(args)
    elif cmd == "label":
        _run_label(args)
    elif cmd == "train":
        _run_train(args)
    else:
        raise ValueError(f"Unknown guard command: {cmd!r}")
