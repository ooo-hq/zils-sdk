#!/usr/bin/env python3
"""Shadow-diff an OpenAI fine-tuned classifier against a Zils custom adapter.

Zero third-party dependencies (Python 3.10+ stdlib only). API keys are read from
OPENAI_API_KEY and ZILS_API_KEY environment variables and never passed as flags.
No automatic retries are performed.

Typical workflow before the 14 January 2027 OpenAI fine-tune shutdown:
  1. Freeze your live OpenAI ft: baseline on recent, unseen labeled examples:
       python3 examples/openai-migration/compare_openai_ft.py unseen.jsonl \
         --openai-model ft:gpt-4.1-mini:... \
         --save-openai openai-baseline.jsonl

  2. Prepare and train your Zils adapter from your OpenAI training export:
       zils train prepare openai-train.jsonl
       zils train submit ...

  3. Compare your Zils adapter against the saved (or still-live) OpenAI model:
       python3 examples/openai-migration/compare_openai_ft.py unseen.jsonl \
         --template zils-training/<name>/test.jsonl \
         --zils-model <zils-model-id> \
         --load-openai openai-baseline.jsonl \
         --disagreements disagreements.jsonl
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

DEFAULT_OPENAI_URL = "https://api.openai.com/v1/chat/completions"
DEFAULT_ZILS_URL = "https://training.zils.ai/decision/v1/decisions"
ZILS_PRICE_PER_M = 0.04  # USD per 1M logical input tokens (output & warm hosting free)


def _extract_content(message: dict[str, Any]) -> str:
    content = message.get("content")
    if isinstance(content, list):
        parts = [p["text"] for p in content if isinstance(p, dict) and isinstance(p.get("text"), str)]
        return "\n".join(parts).strip()
    return content.strip() if isinstance(content, str) else ""


def _parse_answer(message: dict[str, Any], decide: str | None) -> str:
    """Mirror zils_sdk.training_prepare._openai_answers for text, JSON field, or tool call."""
    calls = message.get("tool_calls") or []
    if len(calls) > 1:
        raise ValueError(f"Assistant message has {len(calls)} tool calls; a decision has one.")
    raw = calls[0]["function"]["arguments"] if calls else _extract_content(message)
    try:
        parsed = json.loads(raw)
    except (TypeError, ValueError):
        parsed = None
    if isinstance(parsed, dict):
        if decide is not None:
            if decide not in parsed:
                raise ValueError(f"Field '{decide}' not found in JSON output ({', '.join(parsed)}).")
            val = parsed[decide]
            return "null" if val is None else str(val)
        scalar_fields = {k: v for k, v in parsed.items() if not isinstance(v, dict | list)}
        if len(scalar_fields) == 1:
            val = next(iter(scalar_fields.values()))
            return "null" if val is None else str(val)
        raise ValueError(
            f"Assistant output is JSON with multiple fields ({', '.join(scalar_fields)}). Pass --decide FIELD."
        )
    return str(raw).strip()


def load_openai_examples(path: Path, decide: str | None) -> list[dict[str, Any]]:
    examples: list[dict[str, Any]] = []
    for line_no, raw in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), start=1):
        if not raw.strip():
            continue
        row = json.loads(raw)
        messages = row.get("messages")
        if not isinstance(messages, list) or not messages or messages[-1].get("role") != "assistant":
            raise ValueError(f"{path}:{line_no}: expected OpenAI chat JSONL ending with an assistant message.")
        if messages[-1].get("weight") == 0:
            continue
        gold = _parse_answer(messages[-1], decide)
        system = "\n\n".join(
            _extract_content(m) for m in messages[:-1] if m.get("role") in ("system", "developer")
        )
        turns = [
            {"role": m["role"], "content": _extract_content(m)}
            for m in messages[:-1]
            if m.get("role") not in ("system", "developer")
        ]
        if not any(turn["content"] for turn in turns):
            raise ValueError(f"{path}:{line_no}: no user message found.")
        state_info: Any = turns[0]["content"] if len(turns) == 1 else turns
        examples.append(
            {
                "index": len(examples),
                "line": line_no,
                "prompt_messages": messages[:-1],
                "system": system,
                "state_info": state_info,
                "gold": gold,
            }
        )
    if not examples:
        raise ValueError(f"{path}: no usable examples found.")
    return examples


def load_template(path: Path) -> tuple[str, dict[str, Any], bool]:
    """Read decision wording, question criteria, and whether system prompt is embedded in state."""
    for raw in path.read_text(encoding="utf-8").splitlines():
        if not raw.strip():
            continue
        case = json.loads(raw)
        state = case["state"]
        decision = state["decision"]
        info = state["information"]
        embeds_system = isinstance(info, dict) and set(info.keys()) == {"instructions", "input"}
        question = case["question"]
        if question.get("type") != "choice" or not isinstance(question.get("criteria"), dict):
            raise ValueError(f"{path}: expected a choice question with criteria.")
        return decision, question["criteria"], embeds_system
    raise ValueError(f"{path}: empty template file.")


def post_json(
    url: str, headers: dict[str, str], payload: dict[str, Any], timeout: float
) -> tuple[dict[str, Any], float]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json", **headers}, method="POST"
    )
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code} from {url}: {detail[:400]}") from None
    latency_ms = (time.perf_counter() - t0) * 1000.0
    return body, latency_ms


def run_openai(
    examples: list[dict[str, Any]],
    model: str,
    api_key: str,
    url: str,
    decide: str | None,
    timeout: float,
) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    headers = {"Authorization": f"Bearer {api_key}"}
    for ex in examples:
        body, latency_ms = post_json(
            url,
            headers,
            {"model": model, "messages": ex["prompt_messages"], "temperature": 0},
            timeout,
        )
        msg = body["choices"][0]["message"]
        pred = _parse_answer(msg, decide)
        usage = body.get("usage") or {}
        results.append(
            {
                "index": ex["index"],
                "pred": pred,
                "latency_ms": round(latency_ms, 2),
                "prompt_tokens": int(usage.get("prompt_tokens", 0)),
                "completion_tokens": int(usage.get("completion_tokens", 0)),
            }
        )
    return results


def run_zils(
    examples: list[dict[str, Any]],
    model: str,
    api_key: str,
    url: str,
    decision_wording: str,
    criteria: dict[str, Any],
    embeds_system: bool,
    timeout: float,
) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    headers = {"Authorization": f"Bearer {api_key}"}
    for ex in examples:
        info = {"instructions": ex["system"], "input": ex["state_info"]} if embeds_system else ex["state_info"]
        payload = {
            "model": model,
            "state": {"decision": decision_wording, "information": info},
            "questions": {"decision": {"type": "choice", "criteria": criteria}},
        }
        body, latency_ms = post_json(url, headers, payload, timeout)
        ans = body["answers"]["decision"]
        usage = body.get("usage") or {}
        results.append(
            {
                "index": ex["index"],
                "pred": str(ans["choice"]),
                "confidence": float(ans["confidence"]),
                "probabilities": ans.get("probabilities", {}),
                "latency_ms": round(latency_ms, 2),
                "input_tokens": int(usage.get("input_tokens", 0)),
            }
        )
    return results


def _p95(values: list[float]) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, int(round(0.95 * (len(ordered) - 1))))
    return ordered[idx]


def summarize(
    examples: list[dict[str, Any]],
    openai_rows: list[dict[str, Any]] | None,
    zils_rows: list[dict[str, Any]] | None,
    openai_input_usd_per_m: float,
    openai_output_usd_per_m: float,
) -> dict[str, Any]:
    n = len(examples)
    report: dict[str, Any] = {"examples": n}

    if openai_rows is not None:
        correct = sum(1 for ex, r in zip(examples, openai_rows) if r["pred"] == ex["gold"])
        lats = [r["latency_ms"] for r in openai_rows]
        in_tok = sum(r["prompt_tokens"] for r in openai_rows)
        out_tok = sum(r["completion_tokens"] for r in openai_rows)
        cost_1m = (
            ((in_tok / n) * openai_input_usd_per_m + (out_tok / n) * openai_output_usd_per_m)
            if n
            else 0.0
        )
        report["openai"] = {
            "accuracy": round(correct / n, 4),
            "correct": correct,
            "median_ms": round(statistics.median(lats), 1),
            "p95_ms": round(_p95(lats), 1),
            "avg_input_tokens": round(in_tok / n, 1),
            "avg_output_tokens": round(out_tok / n, 1),
            "est_usd_per_1m_calls": round(cost_1m, 2),
        }

    if zils_rows is not None:
        correct = sum(1 for ex, r in zip(examples, zils_rows) if r["pred"] == ex["gold"])
        lats = [r["latency_ms"] for r in zils_rows]
        in_tok = sum(r["input_tokens"] for r in zils_rows)
        cost_1m = ((in_tok / n) * ZILS_PRICE_PER_M) if n else 0.0
        cutoffs = {}
        for tau in (0.80, 0.90, 0.95):
            kept = [(ex, r) for ex, r in zip(examples, zils_rows) if r["confidence"] >= tau]
            acc = (sum(1 for ex, r in kept if r["pred"] == ex["gold"]) / len(kept)) if kept else None
            cutoffs[f"{tau:.2f}"] = {
                "handled": len(kept),
                "coverage": round(len(kept) / n, 4),
                "accuracy": round(acc, 4) if acc is not None else None,
            }
        report["zils"] = {
            "accuracy": round(correct / n, 4),
            "correct": correct,
            "median_ms": round(statistics.median(lats), 1),
            "p95_ms": round(_p95(lats), 1),
            "avg_input_tokens": round(in_tok / n, 1),
            "est_usd_per_1m_calls": round(cost_1m, 2),
            "cutoffs": cutoffs,
        }

    if openai_rows is not None and zils_rows is not None:
        agree = sum(1 for o, z in zip(openai_rows, zils_rows) if o["pred"] == z["pred"])
        zils_wins = sum(
            1
            for ex, o, z in zip(examples, openai_rows, zils_rows)
            if z["pred"] == ex["gold"] and o["pred"] != ex["gold"]
        )
        openai_wins = sum(
            1
            for ex, o, z in zip(examples, openai_rows, zils_rows)
            if o["pred"] == ex["gold"] and z["pred"] != ex["gold"]
        )
        report["head_to_head"] = {
            "agreement": round(agree / n, 4),
            "agreed": agree,
            "zils_only_correct": zils_wins,
            "openai_only_correct": openai_wins,
        }

    return report


def print_table(report: dict[str, Any]) -> None:
    n = report["examples"]
    print(f"\nShadow Comparison ({n} unseen examples)\n" + "=" * 54)
    if "openai" in report:
        o = report["openai"]
        print(
            f"OpenAI ft:  acc={o['accuracy']*100:5.1f}% ({o['correct']}/{n}) | "
            f"p50={o['median_ms']:6.1f}ms p95={o['p95_ms']:6.1f}ms | "
            f"~${o['est_usd_per_1m_calls']:,.2f} / 1M calls"
        )
    if "zils" in report:
        z = report["zils"]
        print(
            f"Zils LoRA:  acc={z['accuracy']*100:5.1f}% ({z['correct']}/{n}) | "
            f"p50={z['median_ms']:6.1f}ms p95={z['p95_ms']:6.1f}ms | "
            f"~${z['est_usd_per_1m_calls']:,.2f} / 1M calls"
        )
        print("\nZils confidence-gated coverage:")
        for tau, row in z["cutoffs"].items():
            acc_str = f"{row['accuracy']*100:5.1f}%" if row["accuracy"] is not None else "  n/a"
            print(f"  cutoff >= {tau}: handled {row['handled']:4d}/{n} ({row['coverage']*100:5.1f}%) | acc={acc_str}")
    if "head_to_head" in report:
        h = report["head_to_head"]
        print(
            f"\nHead-to-head: agreement={h['agreement']*100:5.1f}% ({h['agreed']}/{n}) | "
            f"Zils-only right={h['zils_only_correct']} | OpenAI-only right={h['openai_only_correct']}"
        )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("unseen_jsonl", type=Path, help="Recent, unseen labeled examples in OpenAI chat JSONL format")
    ap.add_argument("--decide", default=None, help="JSON field name if assistant replies with multi-field JSON")
    ap.add_argument("--limit", type=int, default=None, help="Optional cap on number of examples to evaluate")
    ap.add_argument("--openai-model", default=None, help="Live OpenAI ft: model ID to query")
    ap.add_argument("--openai-url", default=DEFAULT_OPENAI_URL)
    ap.add_argument(
        "--openai-input-price",
        type=float,
        default=0.80,
        help="OpenAI ft input $/1M tokens (default 0.80 for gpt-4.1-mini ft)",
    )
    ap.add_argument(
        "--openai-output-price",
        type=float,
        default=3.20,
        help="OpenAI ft output $/1M tokens (default 3.20 for gpt-4.1-mini ft)",
    )
    ap.add_argument("--save-openai", type=Path, default=None, help="Save OpenAI baseline JSONL (freeze before Jan 14)")
    ap.add_argument("--load-openai", type=Path, default=None, help="Load previously saved OpenAI baseline JSONL")
    ap.add_argument("--zils-model", default=None, help="Zils model/adapter ID (e.g. from zils train status)")
    ap.add_argument("--zils-url", default=DEFAULT_ZILS_URL)
    ap.add_argument(
        "--template",
        type=Path,
        default=None,
        help="Path to test.jsonl from `zils train prepare` (locks exact decision wording & criteria)",
    )
    ap.add_argument("--disagreements", type=Path, default=None, help="Optional JSONL path to write mismatches")
    ap.add_argument("--json", dest="as_json", action="store_true", help="Print JSON summary instead of text table")
    ap.add_argument("--timeout", type=float, default=30.0)
    args = ap.parse_args(argv)

    examples = load_openai_examples(args.unseen_jsonl, args.decide)
    if args.limit is not None:
        examples = examples[: args.limit]

    openai_rows = None
    if args.load_openai:
        openai_rows = [
            json.loads(line)
            for line in args.load_openai.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if len(openai_rows) != len(examples):
            raise SystemExit(
                f"Baseline length ({len(openai_rows)}) does not match examples ({len(examples)})."
            )
    elif args.openai_model:
        key = os.environ.get("OPENAI_API_KEY")
        if not key:
            raise SystemExit("Set OPENAI_API_KEY to query --openai-model.")
        openai_rows = run_openai(examples, args.openai_model, key, args.openai_url, args.decide, args.timeout)
        if args.save_openai:
            args.save_openai.write_text(
                "\n".join(json.dumps(r) for r in openai_rows) + "\n", encoding="utf-8"
            )

    zils_rows = None
    if args.zils_model:
        key = os.environ.get("ZILS_API_KEY")
        if not key:
            raise SystemExit("Set ZILS_API_KEY to query --zils-model.")
        if args.template:
            wording, criteria, embeds_system = load_template(args.template)
        else:
            systems = {ex["system"] for ex in examples}
            shared = systems.pop() if len(systems) == 1 else None
            wording = shared if shared and len(shared) <= 1000 else "Choose the answer for this example."
            embeds_system = shared is None
            outcomes = sorted({ex["gold"] for ex in examples})
            criteria = {o: o for o in outcomes}
        zils_rows = run_zils(
            examples, args.zils_model, key, args.zils_url, wording, criteria, embeds_system, args.timeout
        )

    if openai_rows is None and zils_rows is None:
        raise SystemExit("Pass --openai-model / --load-openai and/or --zils-model.")

    report = summarize(examples, openai_rows, zils_rows, args.openai_input_price, args.openai_output_price)
    if args.disagreements and zils_rows is not None:
        mismatches = []
        for i, ex in enumerate(examples):
            z = zils_rows[i]
            o = openai_rows[i] if openai_rows is not None else None
            if z["pred"] != ex["gold"] or (o is not None and o["pred"] != z["pred"]):
                mismatches.append(
                    {
                        "line": ex["line"],
                        "gold": ex["gold"],
                        "zils_pred": z["pred"],
                        "zils_confidence": z["confidence"],
                        **({"openai_pred": o["pred"]} if o is not None else {}),
                        "input": ex["state_info"],
                    }
                )
        args.disagreements.write_text(
            "\n".join(json.dumps(m) for m in mismatches) + ("\n" if mismatches else ""),
            encoding="utf-8",
        )

    if args.as_json:
        print(json.dumps(report, indent=2))
    else:
        print_table(report)
    return 0


if __name__ == "__main__":
    sys.exit(main())
