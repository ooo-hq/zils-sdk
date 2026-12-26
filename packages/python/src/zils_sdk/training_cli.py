"""Terminal-only customer training commands."""

import argparse
import json
import math
import sys
import time
from pathlib import Path

from . import training_guide, training_prepare
from .account import identifier
from .training import TrainingClient


def positive_seconds(value):
    try:
        seconds = float(value)
        if not math.isfinite(seconds) or seconds <= 0:
            raise ValueError
        return seconds
    except ValueError:
        raise argparse.ArgumentTypeError(
            "Timeout must be a finite positive number of seconds."
        ) from None


def add_parser(subparsers):
    train = subparsers.add_parser(
        "train", help="Submit and manage z3 text training with your Zils account"
    )
    commands = train.add_subparsers(dest="training_command", required=True)
    for name, help_text in (
        ("submit", "Validate and submit three text JSONL splits"),
        ("resume", "Resume missing uploads for an existing job using its original files"),
        ("list", "List recent jobs and ready models"),
        ("status", "Show training results and API activation separately"),
        ("cancel", "Request cancellation; already incurred costs may remain"),
        ("download", "Verify and save an accepted model to a new directory"),
    ):
        command = commands.add_parser(name, help=help_text)
        command.add_argument(
            "--json", action="store_true", help="Write public result JSON to stdout"
        )
        command.add_argument(
            "--timeout",
            type=positive_seconds,
            default=30,
            help="Seconds per request/transfer (default 30)",
        )
        if name not in ("submit", "list"):
            command.add_argument("job_id")
        if name in ("submit", "resume"):
            for split in ("train", "calibration", "test"):
                command.add_argument(
                    "--" + split, type=Path, required=True, help=f"Original {split} JSONL file"
                )
        if name == "submit":
            command.add_argument("--name", required=True)
            command.add_argument(
                "--pool",
                help="Service pool key for the z3 line (default: the service's own model, d3-mini)",
            )
            command.add_argument("--base-channel", choices=("stable", "latest"))
            command.add_argument("--model", help="Exact profile ID advertised by the service")
            command.add_argument("--min-accuracy", type=float, required=True)
            command.add_argument("--min-brier-improvement", type=float, required=True)
            command.add_argument(
                "--max-cost",
                type=float,
                help="Refuse before sending if the job could cost more than this many US dollars",
            )
            command.add_argument(
                "--allow-training-data-export",
                action="store_true",
                help="Permit training examples to be copied to approved workers",
            )
            command.add_argument(
                "--tier",
                choices=("open", "private"),
                help="open: free, trained by Zils network miners; private (default): paid, Zils workers only",
            )
            command.add_argument(
                "--allow-open-tier-training",
                action="store_true",
                help="With --tier open: permit the training split to be sent to Zils network miners",
            )
        if name == "status":
            command.add_argument(
                "--watch",
                action="store_true",
                help="Poll every 5 seconds until training finishes; Ctrl+C does not cancel",
            )
        if name == "cancel":
            command.add_argument(
                "--yes", action="store_true", help="Confirm cancellation without a terminal prompt"
            )
        if name == "download":
            command.add_argument(
                "--out",
                type=Path,
                required=True,
                help="New output directory; existing paths are never overwritten",
            )
    commands.add_parser(
        "guide",
        help="Print the step-by-step training guide for a coding agent (no login, nothing sent)",
    )
    prepare = commands.add_parser(
        "prepare",
        help="Turn a CSV, TSV, JSON or JSONL file, an OpenAI fine-tuning file, or decision logs from record(), into "
        "train/calibration/test splits (no login, nothing sent)",
    )
    prepare.add_argument(
        "input",
        type=Path,
        help="Examples: one row or object per example; an OpenAI fine-tuning JSONL; or a record() log, or a folder "
        "of them (one per episode)",
    )
    prepare.add_argument(
        "--decide",
        help="Column holding the right answer; for logs, the logged question; for OpenAI files, the "
        "answer's JSON field (needed when they hold several)",
    )
    prepare.add_argument(
        "--questions",
        type=Path,
        help="For logs: the questions file from zils fit scan (wording and options)",
    )
    prepare.add_argument(
        "--read",
        action="append",
        help="Column the model reads (repeat; default: every other column except IDs)",
    )
    prepare.add_argument(
        "--group", help="Column naming the case each row belongs to; a case stays in one split"
    )
    prepare.add_argument(
        "--name", help="Training name, also the question family (default from the file and column)"
    )
    prepare.add_argument(
        "--question", help="The decision in words, shown to the model with each example"
    )
    prepare.add_argument(
        "--out", type=Path, help="Output folder (default zils-training/<name>); never overwritten"
    )
    prepare.add_argument("--json", action="store_true", help="Write the result JSON to stdout")


def render(result):
    if "jobs" in result:
        rows = result["jobs"]
        rows += [job for job in result["models"] if job["id"] not in {row["id"] for row in rows}]
        return "\n\n".join(render(job) for job in rows) or "No training jobs found."
    if "directory" in result:
        return f"Verified model saved to {result['directory']}\nSHA-256: {result['sha256']}"
    lines = [f"{result['id']}  {result['name']}  {result['status']}"]
    if "delivery" in result:
        lines.append("Result: " + result["delivery"].replace("_", " "))
    if "workflow" in result:
        lines.append("Workflow: " + result["workflow"].replace("_", " "))
    if "evaluation" in result:
        lines.append("Evaluation: " + json.dumps(result["evaluation"], allow_nan=False))
    if "model_id" in result:
        lines.append("API model: " + result["model_id"])
    elif result.get("download_available"):
        lines.append("Accepted model available to download. API readiness has not been confirmed.")
    if "error" in result:
        lines.append("Reason: " + result["error"])
    if result.get("cancelled"):
        lines.append(
            "Cancellation recorded. Running workers may finish; incurred costs may remain."
        )
    return "\n".join(lines)


def render_prepared(result):
    lines = [
        f"Wrote {sum(result['counts'].values())} examples for “{result['decide']}”: "
        + ", ".join(f"{n} {s}" for s, n in result["counts"].items()),
        "Reads: " + ", ".join(result["read"]),
        "Answers: " + ", ".join(result["answers"]),
    ]
    lines += [
        ("Check " if leak["column"] in result["read"] else "Left out ")
        + f"{leak['column']}: {leak['reason']}"
        for leak in result["leaks"]
    ]
    if result.get("note"):
        lines.append(result["note"])
    lines += [
        f"Training will cost at most ${result['ceiling_usd']:.2f}.",
        "Next: " + result["next"],
    ]
    return "\n".join(lines)


def load_questions(path):
    if path is None:
        return None
    questions = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(questions, dict) or not all(isinstance(q, dict) for q in questions.values()):
        raise ValueError(
            f"{path} is not a questions file ({{id: {{type, instructions, criteria}}}})."
        )
    return questions


def prepare_log(args):
    if getattr(args, "read", None) or getattr(args, "group", None):
        raise ValueError(
            "--read and --group are for tables. In a log the state is what the model reads, and each episode "
            "(a file in the folder, or an episode field) stays together."
        )
    source = args.input if hasattr(args, "input") else args.log
    prepare = (
        training_prepare.prepare_openai
        if training_prepare.is_openai(source)
        else training_prepare.prepare_log
    )
    return prepare(
        source,
        questions=load_questions(args.questions),
        decide=args.decide,
        question=args.question,
        out=args.out,
        name=args.name,
    )


def render_prepared_log(result):
    named = result["decide"] if result["decide"] != result["question"] else result["name"]
    chats = "untrained_left_out" in result  # an OpenAI file: one example per row, no episodes
    lines = [
        f"Wrote {sum(result['counts'].values())} "
        + (
            f"examples for “{named}”: "
            if chats
            else f"decisions for “{named}” from {result['episodes']} episodes: "
        )
        + ", ".join(f"{n} {s}" for s, n in result["counts"].items()),
        "Question: " + result["question"],
        "Answers: " + ", ".join(result["answers"]),
    ]
    if result["repeats_left_out"]:
        conflicting = result["conflicting_repeats"]
        lines.append(
            f"Left out {result['repeats_left_out']} repeats of "
            + ("an earlier example" if chats else "a situation already logged")
            + (f" ({conflicting} with a different answer)" if conflicting else "")
            + "."
        )
    if result.get("untrained_left_out"):
        lines.append(f"Left out {result['untrained_left_out']} rows with weight 0.")
    if result.get("note"):
        lines.append(result["note"])
    lines += [
        f"Training will cost at most ${result['ceiling_usd']:.2f}.",
        "Next: " + result["next"],
    ]
    return "\n".join(lines)


def run(args):
    action = args.training_command
    if action == "guide":
        print(training_guide.command_line(), end="")
        return
    if action == "prepare" and (
        training_prepare.is_log(args.input) or training_prepare.is_openai(args.input)
    ):
        result = prepare_log(args)
        print(json.dumps(result, ensure_ascii=False) if args.json else render_prepared_log(result))
        return
    if action == "prepare":  # local only: no login and nothing sent
        if not args.decide:
            raise ValueError("Name the column holding the right answer with --decide.")
        result = training_prepare.prepare(
            args.input,
            args.decide,
            out=args.out,
            read=args.read,
            group=args.group,
            name=args.name,
            question=args.question,
        )
        print(json.dumps(result, ensure_ascii=False) if args.json else render_prepared(result))
        return
    if hasattr(args, "job_id"):
        identifier(args.job_id)
    if action == "cancel" and not args.yes:
        if not sys.stdin.isatty():
            raise ValueError("Cancellation requires --yes without an interactive terminal.")
        print(
            f"Cancel job {args.job_id}? Costs already incurred may remain. [y/N] ",
            file=sys.stderr,
            end="",
            flush=True,
        )
        if sys.stdin.readline().strip().lower() not in ("y", "yes"):
            print("Cancellation declined.", file=sys.stderr)
            return
    client = TrainingClient(timeout=args.timeout)
    if action in ("submit", "resume"):
        files = {split: getattr(args, split) for split in ("train", "calibration", "test")}
        result = (
            client.submit(
                args.name,
                files,
                {
                    "min_accuracy": args.min_accuracy,
                    "min_brier_improvement": args.min_brier_improvement,
                },
                args.allow_training_data_export,
                pool=args.pool,
                base_channel=args.base_channel,
                model=args.model,
                max_cost_usd=args.max_cost,
                tier=args.tier,
                allow_open_tier_training=args.allow_open_tier_training,
            )
            if action == "submit"
            else client.resume(args.job_id, files)
        )
    elif action == "status":
        result = client.get(args.job_id)
        while args.watch and result["status"] not in ("completed", "failed"):
            print(render(result), file=sys.stderr, flush=True)
            time.sleep(5)
            result = client.get(args.job_id)
    elif action == "download":
        result = client.download(args.job_id, args.out)
    else:
        result = client.list() if action == "list" else client.cancel(args.job_id)
    print(json.dumps(result, ensure_ascii=False, allow_nan=False) if args.json else render(result))
