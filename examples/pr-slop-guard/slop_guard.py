#!/usr/bin/env python3
"""Zils PR slop guard: screen external GitHub PRs for AI slop and adapt to your repo.

Zero-dependency Python standard library CLI (Python 3.9+, safe with `python3 -I`):
  1. Check a PR:        python3 -I slop_guard.py check owner/repo 123
                        python3 -I slop_guard.py check --event pr_state.json
  2. Collect merged PRs from your repo (to adapt an adapter with zero slop labels):
                        python3 -I slop_guard.py collect owner/repo --out ./my-repo-data
  3. Calibrate a low-FPR threshold using ONLY your repo's held-out merged PRs:
                        python3 -I slop_guard.py calibrate --cal ./my-repo-data/cal_merged.jsonl

Credentials follow Zils CLI conventions (never pass API keys on the command line):
  - ZILS_API_KEY env var (uses ZILS_BASE_URL or https://training.zils.ai/decision)
  - Otherwise ~/.zils/config.json (or ZILS_CONFIG_PATH), created by `zils login --api-key`
GitHub API access uses GITHUB_TOKEN (or GH_TOKEN) for REST calls, or `gh` CLI for `collect`.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import math
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Callable

DEFAULT_BASE_URL = "https://training.zils.ai/decision"
DEFAULT_MODEL = "zils-shared"
DEFAULT_THRESHOLD = 0.5000
MAX_BODY_CHARS = 3500
MAX_DIFF_CHARS = 5000
MAX_FILES = 30
SCORE_TIMEOUT_S = 20

FORBIDDEN_STATE_KEYS = frozenset(
    {
        "author",
        "author_login",
        "authorAssociation",
        "author_association",
        "is_draft",
        "isDraft",
        "labels",
        "merged_at",
        "mergedAt",
        "closed_at",
        "closedAt",
        "commit_count",
        "reviews",
        "comments",
        "outcome",
    }
)

LOCKFILE_SKIP = (
    "package-lock.json",
    "pnpm-lock.yaml",
    "yarn.lock",
    "uv.lock",
    "poetry.lock",
    "cargo.lock",
    ".min.js",
)

BOT_COMMENT_PATTERNS = (
    re.compile(
        r"<!--\s*This is an auto-generated comment:.*?<!--\s*end of auto-generated comment:.*?-->",
        re.IGNORECASE | re.DOTALL,
    ),
    re.compile(
        r"<!--\s*greptile_comment\s*-->.*?<!--\s*/greptile_comment\s*-->",
        re.IGNORECASE | re.DOTALL,
    ),
    re.compile(r"<!--.*?-->", re.DOTALL),
)

QUESTION = {
    "type": "noul",
    "instructions": (
        "Inspect this external pull request as opened on an open-source repository. "
        "Is this PR low-effort AI slop, spam, or an invalid drive-by submission that "
        "maintainers should reject rather than review for merging?"
    ),
    "criteria": {
        "true": "The PR is AI-generated slop, spam, or an invalid low-effort submission.",
        "false": "The PR is a legitimate, substantive external contribution worth reviewing.",
    },
}


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


_API_OPENER = urllib.request.build_opener(_NoRedirect)


def validate_base_url(base_url: str) -> str:
    parsed = urllib.parse.urlparse(base_url)
    host = (parsed.hostname or "").lower()
    if parsed.scheme == "https" and host:
        return base_url.rstrip("/")
    if parsed.scheme == "http" and host in ("127.0.0.1", "localhost", "::1"):
        return base_url.rstrip("/")
    raise ValueError(f"Zils base URL must use https (or http on loopback), got: {base_url!r}")


def resolve_config(
    env: dict[str, str] | None = None,
    model_override: str | None = None,
    threshold_override: float | None = None,
) -> dict[str, Any]:
    e = os.environ if env is None else env
    env_key = e.get("ZILS_API_KEY", "").strip()
    env_base = e.get("ZILS_BASE_URL", "").strip()

    if env_key:
        # Environment credentials never inherit a saved host from ~/.zils/config.json.
        api_key = env_key
        base_url = env_base or DEFAULT_BASE_URL
    else:
        cfg_path = Path(
            os.path.expanduser(e.get("ZILS_CONFIG_PATH") or "~/.zils/config.json")
        )
        if not cfg_path.exists():
            raise ValueError(
                "Missing ZILS_API_KEY (set env var or run `npx @zils/cli login --api-key`)."
            )
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        api_key = str(cfg.get("api_key") or cfg.get("apiKey") or "").strip()
        base_url = env_base or str(cfg.get("base_url") or cfg.get("baseUrl") or DEFAULT_BASE_URL).strip()
        if not api_key:
            raise ValueError(f"No api_key found in {cfg_path}.")

    model = (model_override or e.get("ZILS_PR_GUARD_MODEL") or DEFAULT_MODEL).strip()
    if not model:
        raise ValueError("Model must be nonempty.")

    if threshold_override is not None:
        threshold = float(threshold_override)
    elif e.get("ZILS_PR_GUARD_THRESHOLD", "").strip():
        threshold = float(e["ZILS_PR_GUARD_THRESHOLD"].strip())
    else:
        threshold = DEFAULT_THRESHOLD
    if not (0.0 <= threshold <= 1.0):
        raise ValueError(f"Threshold must be between 0 and 1, got {threshold}")

    return {
        "api_key": api_key,
        "base_url": validate_base_url(base_url),
        "model": model,
        "threshold": threshold,
    }


def clean_body(raw_body: str | None, max_chars: int = MAX_BODY_CHARS) -> str:
    text = (raw_body or "").replace("\r\n", "\n")
    for pat in BOT_COMMENT_PATTERNS:
        text = pat.sub("", text)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    if len(text) > max_chars:
        text = text[:max_chars] + "\n...[truncated]"
    return text


def trim_diff(raw_diff: str | None, max_chars: int = MAX_DIFF_CHARS) -> str:
    if not raw_diff:
        return ""
    diff = raw_diff.replace("\r\n", "\n")
    kept: list[str] = []
    cur = 0
    for section in diff.split("diff --git "):
        if not section.strip():
            continue
        first_line = section.splitlines()[0].lower() if section.splitlines() else ""
        if any(skip in first_line for skip in LOCKFILE_SKIP):
            continue
        chunk = "diff --git " + section
        remaining = max_chars - cur
        if remaining <= 0:
            break
        if len(chunk) > remaining:
            kept.append(chunk[:remaining] + "\n...[diff truncated]")
            break
        kept.append(chunk)
        cur += len(chunk)
    return "".join(kept).strip()


def assert_no_leak_keys(obj: Any, trail: str = "state") -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k in FORBIDDEN_STATE_KEYS:
                raise ValueError(f"Forbidden post-open key in state: {trail}.{k}")
            assert_no_leak_keys(v, f"{trail}.{k}")
    elif isinstance(obj, list):
        for i, item in enumerate(obj):
            assert_no_leak_keys(item, f"{trail}[{i}]")


_REST_TO_GRAPHQL_CHANGE = {
    "REMOVED": "DELETED",
    "UNCHANGED": "CHANGED",
}


def normalize_change_type(raw: Any) -> str:
    val = str(raw or "MODIFIED").strip().upper()
    return _REST_TO_GRAPHQL_CHANGE.get(val, val or "MODIFIED")


def build_state(
    *,
    repo_language: str,
    title: str,
    body: str | None,
    base_branch: str,
    additions: int,
    deletions: int,
    changed_files_count: int,
    first_commit_headline: str,
    files: list[dict[str, Any]],
    diff_excerpt: str | None = None,
) -> dict[str, Any]:
    state: dict[str, Any] = {
        "repo_language": repo_language or "unknown",
        "title": (title or "").strip(),
        "body": clean_body(body),
        "base_branch": base_branch or "",
        "additions": int(additions or 0),
        "deletions": int(deletions or 0),
        "changed_files_count": int(changed_files_count or 0),
        "first_commit_headline": (first_commit_headline or "").strip(),
        "files": [
            {
                "path": str(f.get("path") or f.get("filename") or ""),
                "change": normalize_change_type(f.get("change") or f.get("changeType") or f.get("status")),
                "additions": int(f.get("additions") or 0),
                "deletions": int(f.get("deletions") or 0),
            }
            for f in files[:MAX_FILES]
        ],
    }
    if diff_excerpt is not None:
        state["diff_excerpt"] = trim_diff(diff_excerpt)
    assert_no_leak_keys(state)
    return state


def score_state(
    state: dict[str, Any],
    cfg: dict[str, Any],
    timeout_s: float = SCORE_TIMEOUT_S,
    opener: Any = None,
) -> dict[str, Any]:
    opener = opener if opener is not None else _API_OPENER
    assert_no_leak_keys(state)
    endpoint = f"{cfg['base_url']}/v1/systemone"
    payload = json.dumps(
        {
            "model": cfg["model"],
            "state": state,
            "questions": {"slop": QUESTION},
        },
        ensure_ascii=False,
    ).encode("utf-8")
    req = urllib.request.Request(
        endpoint,
        data=payload,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {cfg['api_key']}",
        },
        method="POST",
    )
    t0 = time.monotonic()
    with opener.open(req, timeout=timeout_s) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    elapsed_ms = round((time.monotonic() - t0) * 1000.0, 1)
    ans = (body.get("answers") or {}).get("slop") or {}
    if ans.get("type") != "noul" or not isinstance(ans.get("noul"), (int, float)):
        raise RuntimeError(f"Unexpected Zils response: {body}")
    score = float(ans["noul"])
    usage = body.get("usage") or {}
    return {
        "score": score,
        "flagged": score >= float(cfg["threshold"]),
        "threshold": float(cfg["threshold"]),
        "model": str(body.get("model") or cfg["model"]),
        "input_tokens": usage.get("input_tokens"),
        "latency_ms": elapsed_ms,
    }


def _github_get(url: str, token: str | None, accept: str = "application/vnd.github+json") -> bytes:
    headers = {"Accept": accept, "User-Agent": "zils-pr-slop-guard"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, headers=headers, method="GET")
    with urllib.request.urlopen(req, timeout=20) as resp:
        return resp.read()


def fetch_pr_state_rest(repo: str, number: int, token: str | None = None) -> dict[str, Any]:
    if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", repo):
        raise ValueError(f"Invalid repo slug: {repo!r}")
    tok = token or os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN") or None
    base = f"https://api.github.com/repos/{repo}"
    pr = json.loads(_github_get(f"{base}/pulls/{number}", tok).decode("utf-8"))
    files = json.loads(_github_get(f"{base}/pulls/{number}/files?per_page={MAX_FILES}", tok).decode("utf-8"))
    commits = json.loads(_github_get(f"{base}/pulls/{number}/commits?per_page=1", tok).decode("utf-8"))
    try:
        diff_raw = _github_get(
            f"{base}/pulls/{number}", tok, accept="application/vnd.github.v3.diff"
        ).decode("utf-8", errors="replace")
    except urllib.error.HTTPError:
        diff_raw = "[diff unavailable]"
    first_hl = ""
    if commits and isinstance(commits, list):
        msg = ((commits[0].get("commit") or {}).get("message") or "").splitlines()
        first_hl = msg[0] if msg else ""
    repo_lang = ((pr.get("base") or {}).get("repo") or {}).get("language") or "unknown"
    return build_state(
        repo_language=repo_lang,
        title=pr.get("title") or "",
        body=pr.get("body") or "",
        base_branch=((pr.get("base") or {}).get("ref") or ""),
        additions=int(pr.get("additions") or 0),
        deletions=int(pr.get("deletions") or 0),
        changed_files_count=int(pr.get("changed_files") or len(files)),
        first_commit_headline=first_hl,
        files=files,
        diff_excerpt=diff_raw,
    )


def threshold_for_max_fpr(negative_scores: list[float], max_fpr: float) -> float:
    """Highest threshold keeping <= max_fpr of clean (merged) PRs flagged."""
    if not negative_scores:
        raise ValueError("Need at least one merged PR score to calibrate a threshold.")
    if not (0.0 <= max_fpr < 1.0):
        raise ValueError(f"max_fpr must be in [0, 1), got {max_fpr}")
    ordered = sorted(float(s) for s in negative_scores)
    allowed_fp = int(math.floor(max_fpr * len(ordered)))
    if allowed_fp <= 0:
        return min(1.0, ordered[-1] + 1e-4)
    idx = max(0, len(ordered) - allowed_fp)
    return ordered[idx]


def calibrate_from_negatives(
    cases: list[dict[str, Any]],
    cfg: dict[str, Any],
    max_fpr: float = 0.02,
    workers: int = 4,
    scorer: Callable[[dict[str, Any], dict[str, Any]], dict[str, Any]] = score_state,
) -> dict[str, Any]:
    scores: list[float] = []
    with cf.ThreadPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(scorer, c["state"], cfg) for c in cases]
        for f in cf.as_completed(futs):
            scores.append(float(f.result()["score"]))
    thresh = threshold_for_max_fpr(scores, max_fpr)
    flagged = sum(1 for s in scores if s >= thresh)
    ordered = sorted(scores)
    return {
        "count": len(scores),
        "target_max_fpr": max_fpr,
        "recommended_threshold": round(thresh, 4),
        "empirical_fpr_on_cal": round(flagged / len(scores), 4),
        "median_merged_score": round(ordered[len(ordered) // 2], 4),
        "p95_merged_score": round(ordered[min(len(ordered) - 1, int(0.95 * len(ordered)))], 4),
    }


def collect_merged_prs_gh(repo: str, count: int, out_dir: Path, cal_count: int = 100) -> dict[str, Any]:
    """Collect historical merged external PRs from `repo` via `gh` for repo adaptation + threshold calibration."""
    if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", repo):
        raise ValueError(f"Invalid repo slug: {repo!r}")
    query = """
    query($q: String!, $cursor: String) {
      search(query: $q, type: ISSUE, first: 50, after: $cursor) {
        pageInfo { hasNextPage endCursor }
        nodes {
          ... on PullRequest {
            number title body baseRefName additions deletions changedFiles createdAt
            repository { primaryLanguage { name } }
            authorAssociation
            author { __typename login }
            commits(first: 1) { nodes { commit { messageHeadline } } }
            files(first: 30) { nodes { path additions deletions changeType } }
          }
        }
      }
    }
    """
    q = f"repo:{repo} is:pr is:merged"
    kept: list[dict[str, Any]] = []
    seen: set[int] = set()
    cursor = None
    while len(kept) < count:
        cmd = ["gh", "api", "graphql", "-f", f"query={query}", "-f", f"q={q}"]
        if cursor:
            cmd.extend(["-f", f"cursor={cursor}"])
        proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
        search = json.loads(proc.stdout)["data"]["search"]
        for pr in search["nodes"]:
            if not pr:
                continue
            num = pr["number"]
            if num in seen:
                continue
            seen.add(num)
            author = pr.get("author") or {}
            login = (author.get("login") or "").lower()
            if author.get("__typename") == "Bot" or not login or login.endswith("[bot]") or login.endswith("-bot"):
                continue
            if pr.get("authorAssociation") in ("OWNER", "MEMBER", "COLLABORATOR"):
                continue
            diff_proc = subprocess.run(
                ["gh", "api", f"repos/{repo}/pulls/{num}", "-H", "Accept: application/vnd.github.v3.diff"],
                capture_output=True,
                text=True,
            )
            diff_text = diff_proc.stdout if diff_proc.returncode == 0 else "[diff unavailable]"
            commits_nodes = (pr.get("commits") or {}).get("nodes") or []
            first_hl = ((commits_nodes[0].get("commit") or {}).get("messageHeadline") or "") if commits_nodes else ""
            lang = ((pr.get("repository") or {}).get("primaryLanguage") or {}).get("name") or "unknown"
            state = build_state(
                repo_language=lang,
                title=pr.get("title") or "",
                body=pr.get("body") or "",
                base_branch=pr.get("baseRefName") or "",
                additions=int(pr.get("additions") or 0),
                deletions=int(pr.get("deletions") or 0),
                changed_files_count=int(pr.get("changedFiles") or 0),
                first_commit_headline=first_hl,
                files=(pr.get("files") or {}).get("nodes") or [],
                diff_excerpt=diff_text,
            )
            kept.append(
                {
                    "created_at": pr.get("createdAt") or "",
                    "case": {
                        "id": f"merged-{repo.replace('/', '_')}-pr-{num}",
                        "family": "repo_merged",
                        "group_id": f"repo-{repo.replace('/', '_')}-pr-{num}",
                        "state": state,
                        "question": QUESTION,
                        "label": "false",
                    },
                }
            )
            if len(kept) >= count:
                break
        if not search["pageInfo"]["hasNextPage"]:
            break
        cursor = search["pageInfo"]["endCursor"]

    kept.sort(key=lambda x: x["created_at"])
    cal_n = min(cal_count, max(1, len(kept) // 3))
    train_cases = [x["case"] for x in kept[:-cal_n]]
    cal_cases = [x["case"] for x in kept[-cal_n:]]
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "train_merged.jsonl").open("w", encoding="utf-8") as fh:
        for c in train_cases:
            fh.write(json.dumps(c, ensure_ascii=False) + "\n")
    with (out_dir / "cal_merged.jsonl").open("w", encoding="utf-8") as fh:
        for c in cal_cases:
            fh.write(json.dumps(c, ensure_ascii=False) + "\n")
    return {
        "repo": repo,
        "train_merged": len(train_cases),
        "cal_merged": len(cal_cases),
        "out_dir": str(out_dir),
    }


def cmd_check(args: argparse.Namespace) -> int:
    try:
        cfg = resolve_config(model_override=args.model, threshold_override=args.threshold)
        if args.event:
            raw = json.loads(Path(args.event).read_text(encoding="utf-8"))
            state = raw["state"] if isinstance(raw, dict) and "state" in raw else raw
            assert_no_leak_keys(state)
        else:
            if not args.repo or args.pr_number is None:
                raise ValueError("Provide either `<owner/repo> <pr_number>` or `--event <path.json>`.")
            state = fetch_pr_state_rest(args.repo, args.pr_number)
        res = score_state(state, cfg)
    except Exception as exc:
        if args.fail_open:
            payload = {"error": str(exc), "flagged": False, "fail_open": True}
            print(json.dumps(payload) if args.json else f"pr-slop-guard warning (fail-open): {exc}", file=sys.stderr)
            return 0
        print(f"pr-slop-guard error: {exc}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(res))
    else:
        verdict = "FLAGGED (likely slop)" if res["flagged"] else "CLEAN"
        print(
            f"{verdict} | score={res['score']:.4f} (threshold={res['threshold']:.4f}) "
            f"| model={res['model']} | {res['latency_ms']} ms"
        )
    return 2 if res["flagged"] else 0


def cmd_calibrate(args: argparse.Namespace) -> int:
    cfg = resolve_config(model_override=args.model)
    cases = [
        json.loads(line)
        for line in Path(args.cal).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    res = calibrate_from_negatives(cases, cfg, max_fpr=args.max_fpr, workers=args.workers)
    print(json.dumps(res, indent=2))
    return 0


def cmd_collect(args: argparse.Namespace) -> int:
    res = collect_merged_prs_gh(args.repo, args.count, Path(args.out), cal_count=args.cal_count)
    print(json.dumps(res, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Screen external GitHub PRs for AI slop with Zils.")
    sub = p.add_subparsers(dest="command", required=True)

    pc = sub.add_parser("check", help="Score a live GitHub PR or a saved JSON state")
    pc.add_argument("repo", nargs="?", help="owner/repo (omit when using --event)")
    pc.add_argument("pr_number", nargs="?", type=int, help="PR number (omit when using --event)")
    pc.add_argument("--event", help="Path to a saved JSON file with a PR state")
    pc.add_argument("--model", help="Zils model or custom adapter ID")
    pc.add_argument("--threshold", type=float, help="Flag threshold in [0, 1]")
    pc.add_argument("--json", action="store_true", help="Print JSON output")
    pc.add_argument("--fail-open", action="store_true", help="Exit 0 with warning on network/API errors")
    pc.set_defaults(func=cmd_check)

    pcal = sub.add_parser("calibrate", help="Pick a low-FPR threshold from your repo's merged PRs")
    pcal.add_argument("--cal", required=True, help="JSONL of held-out merged PRs (from `collect`)")
    pcal.add_argument("--model", help="Zils model or custom adapter ID")
    pcal.add_argument("--max-fpr", type=float, default=0.02, help="Target max false-positive rate (default 0.02)")
    pcal.add_argument("--workers", type=int, default=4)
    pcal.set_defaults(func=cmd_calibrate)

    pcol = sub.add_parser("collect", help="Collect historical merged external PRs via gh for adaptation")
    pcol.add_argument("repo", help="owner/repo")
    pcol.add_argument("--count", type=int, default=350, help="Total merged external PRs to collect (default 350)")
    pcol.add_argument("--cal-count", type=int, default=100, help="Most recent merged PRs reserved for calibration")
    pcol.add_argument("--out", required=True, help="Output directory")
    pcol.set_defaults(func=cmd_collect)

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
