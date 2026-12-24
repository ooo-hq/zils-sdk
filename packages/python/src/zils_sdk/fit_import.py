"""Import decision traces and annotations into ``fit-log.jsonl``.

Supports LangSmith (local export or API via ``LANGSMITH_API_KEY``), Braintrust
(local export or API via ``BRAINTRUST_API_KEY``), Amazon S3 (``s3://bucket/prefix``
via optional ``boto3``), and generic JSON/JSONL files. Output matches the exact
owner-only (``0o600``) format read by ``zils fit run`` and ``zils fit train``.
"""

from __future__ import annotations

import gzip
import json
import os
import time
from collections import Counter
from collections.abc import Iterable, Iterator, Mapping
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.parse import quote, urlsplit

import httpx

from ._config import validate_url
from .fit import DEFAULT_LOG

SOURCES = ("langsmith", "braintrust", "s3", "jsonl")
DEFAULT_LANGSMITH_ENDPOINT = "https://api.smith.langchain.com"
DEFAULT_BRAINTRUST_ENDPOINT = "https://api.braintrust.dev"


def _dotted_get(obj: Any, path: str) -> tuple[bool, Any]:
    cur = obj
    for part in path.split("."):
        if isinstance(cur, Mapping) and part in cur:
            cur = cur[part]
        elif isinstance(cur, list) and part.isdigit() and int(part) < len(cur):
            cur = cur[int(part)]
        else:
            return False, None
    return True, cur


def _parse_ts(value: Any) -> float:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    if isinstance(value, str) and value.strip():
        text = value.strip()
        if text.endswith("Z"):
            text = text[:-1] + "+00:00"
        try:
            return datetime.fromisoformat(text).timestamp()
        except ValueError:
            pass
    return time.time()


def _unwrap_scalar_or_single(value: Any, preferred_keys: tuple[str, ...]) -> Any:
    if isinstance(value, Mapping):
        for key in preferred_keys:
            if key in value and value[key] is not None:
                return value[key]
        if len(value) == 1:
            return next(iter(value.values()))
    return value


def _is_valid_answer(value: Any) -> bool:
    if isinstance(value, bool):
        return True
    if isinstance(value, str):
        return bool(value.strip())
    if isinstance(value, (int, float)):
        return True
    return False


def _read_json_stream(raw: bytes, *, gzipped: bool = False) -> list[dict[str, Any]]:
    data = gzip.decompress(raw) if gzipped else raw
    text = data.decode("utf-8").strip()
    if not text:
        return []
    if text[0] == "[":
        parsed = json.loads(text)
        if not isinstance(parsed, list):
            raise ValueError("Expected a JSON array of records.")
        return [row for row in parsed if isinstance(row, dict)]
    if text[0] == "{":
        try:
            parsed = json.loads(text)
            if isinstance(parsed, dict):
                for key in ("runs", "events", "rows", "records", "data"):
                    if isinstance(parsed.get(key), list):
                        return [row for row in parsed[key] if isinstance(row, dict)]
                return [parsed]
        except ValueError:
            pass
    records: list[dict[str, Any]] = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        row = json.loads(stripped)
        if isinstance(row, dict):
            records.append(row)
    return records


def _iter_local_records(path: Path) -> Iterator[dict[str, Any]]:
    if not path.exists():
        raise ValueError(f"Input path does not exist: {path}")
    if path.is_dir():
        files = sorted(
            p
            for p in path.iterdir()
            if p.is_file() and (p.suffix in (".jsonl", ".json") or p.name.endswith(".jsonl.gz"))
        )
    else:
        files = [path]
    for item in files:
        raw = item.read_bytes()
        yield from _read_json_stream(raw, gzipped=item.name.endswith(".gz"))


def _parse_s3_uri(uri: str) -> tuple[str, str]:
    parsed = urlsplit(uri)
    if parsed.scheme != "s3" or not parsed.netloc:
        raise ValueError("S3 input must be an s3://bucket/prefix URI.")
    return parsed.netloc, parsed.path.lstrip("/")


def _iter_s3_records(uri: str, *, limit: int, s3_client: Any = None) -> Iterator[dict[str, Any]]:
    bucket, prefix = _parse_s3_uri(uri)
    if s3_client is None:
        try:
            import boto3  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                'Install boto3 to import directly from S3: `pip install "boto3"`.'
            ) from exc
        s3_client = boto3.client("s3")

    keys: list[str] = []
    token: str | None = None
    while True:
        kwargs: dict[str, Any] = {"Bucket": bucket, "Prefix": prefix}
        if token:
            kwargs["ContinuationToken"] = token
        page = s3_client.list_objects_v2(**kwargs)
        for obj in page.get("Contents", []):
            key = obj.get("Key", "")
            if key and not key.endswith("/"):
                keys.append(key)
        if not page.get("IsTruncated"):
            break
        token = page.get("NextContinuationToken")

    yielded = 0
    for key in sorted(keys):
        if yielded >= limit:
            break
        resp = s3_client.get_object(Bucket=bucket, Key=key)
        raw = resp["Body"].read()
        for record in _read_json_stream(raw, gzipped=key.endswith(".gz")):
            yield record
            yielded += 1
            if yielded >= limit:
                break


def _fetch_langsmith_runs(
    *,
    project: str,
    limit: int,
    endpoint: str | None = None,
    timeout: float = 30.0,
) -> list[dict[str, Any]]:
    api_key = os.environ.get("LANGSMITH_API_KEY", "").strip()
    if not api_key:
        raise ValueError("Set LANGSMITH_API_KEY to fetch runs from LangSmith, or pass --input.")
    base = validate_url(
        endpoint or os.environ.get("LANGSMITH_ENDPOINT", "").strip() or DEFAULT_LANGSMITH_ENDPOINT
    )
    headers = {"x-api-key": api_key, "Accept": "application/json"}
    runs: list[dict[str, Any]] = []
    cursor: str | None = None
    with httpx.Client(timeout=timeout, follow_redirects=False) as client:
        session_id = project
        # Resolve project name to session UUID when not already a UUID-like string.
        if len(project) != 36 or project.count("-") != 4:
            resp = client.get(
                f"{base}/api/v1/sessions",
                params={"name": project, "limit": 1},
                headers=headers,
            )
            resp.raise_for_status()
            sessions = resp.json()
            if isinstance(sessions, list) and sessions and isinstance(sessions[0], dict):
                session_id = str(sessions[0].get("id") or project)
        while len(runs) < limit:
            page_size = min(100, limit - len(runs))
            payload: dict[str, Any] = {
                "session": [session_id],
                "limit": page_size,
            }
            if cursor:
                payload["cursor"] = cursor
            resp = client.post(f"{base}/api/v1/runs/query", json=payload, headers=headers)
            resp.raise_for_status()
            body = resp.json()
            batch = body.get("runs") if isinstance(body, dict) else None
            if not isinstance(batch, list) or not batch:
                break
            runs.extend(row for row in batch if isinstance(row, dict))
            cursors = body.get("cursors") if isinstance(body, dict) else None
            next_cursor = cursors.get("next") if isinstance(cursors, dict) else None
            if not next_cursor:
                break
            cursor = str(next_cursor)
    return runs[:limit]


def _fetch_braintrust_logs(
    *,
    project: str,
    limit: int,
    endpoint: str | None = None,
    timeout: float = 30.0,
) -> list[dict[str, Any]]:
    api_key = os.environ.get("BRAINTRUST_API_KEY", "").strip()
    if not api_key:
        raise ValueError("Set BRAINTRUST_API_KEY to fetch logs from Braintrust, or pass --input.")
    base = validate_url(
        endpoint or os.environ.get("BRAINTRUST_API_URL", "").strip() or DEFAULT_BRAINTRUST_ENDPOINT
    )
    headers = {"Authorization": f"Bearer {api_key}", "Accept": "application/json"}
    events: list[dict[str, Any]] = []
    cursor: str | None = None
    with httpx.Client(timeout=timeout, follow_redirects=False) as client:
        project_id = project
        if len(project) != 36 or project.count("-") != 4:
            resp = client.get(
                f"{base}/v1/project",
                params={"project_name": project},
                headers=headers,
            )
            resp.raise_for_status()
            data = resp.json()
            objects = data.get("objects") if isinstance(data, dict) else None
            if isinstance(objects, list) and objects and isinstance(objects[0], dict):
                project_id = str(objects[0].get("id") or project)
        while len(events) < limit:
            page_size = min(100, limit - len(events))
            payload: dict[str, Any] = {"limit": page_size}
            if cursor:
                payload["cursor"] = cursor
            resp = client.post(
                f"{base}/v1/project_logs/{quote(project_id, safe='')}/fetch",
                json=payload,
                headers=headers,
            )
            resp.raise_for_status()
            body = resp.json()
            batch = body.get("events") if isinstance(body, dict) else None
            if not isinstance(batch, list) or not batch:
                break
            events.extend(row for row in batch if isinstance(row, dict))
            next_cursor = body.get("cursor") if isinstance(body, dict) else None
            if not next_cursor:
                break
            cursor = str(next_cursor)
    return events[:limit]


def _extract_entry(
    record: Mapping[str, Any],
    *,
    source: str,
    default_question: str | None,
    state_field: str | None,
    answer_field: str | None,
    feedback_key: str | None,
) -> dict[str, Any] | None:
    question = record.get("question") if isinstance(record.get("question"), str) else None
    question = (question or default_question or "").strip()
    if not question:
        return None

    # Extract state
    if state_field:
        found_state, state = _dotted_get(record, state_field)
        if not found_state or state is None:
            return None
    elif source == "langsmith":
        raw_inputs = record.get("inputs")
        if raw_inputs is None:
            raw_inputs = record.get("input", record.get("state"))
        if raw_inputs is None:
            return None
        state = _unwrap_scalar_or_single(raw_inputs, ("state", "input", "text", "message"))
    elif source == "braintrust":
        raw_input = record.get("input")
        if raw_input is None:
            raw_input = record.get("state")
        if raw_input is None:
            return None
        state = _unwrap_scalar_or_single(raw_input, ("state", "input", "text", "message"))
    else:
        raw_state = record.get("state")
        if raw_state is None:
            raw_state = record.get("input", record.get("inputs"))
        if raw_state is None:
            return None
        state = raw_state

    # Extract answer
    answer: Any = None
    if answer_field:
        found_answer, answer = _dotted_get(record, answer_field)
        if not found_answer:
            return None
    elif feedback_key:
        for container_key in ("feedback", "feedback_stats", "scores", "metadata"):
            container = record.get(container_key)
            if isinstance(container, Mapping) and feedback_key in container:
                val = container[feedback_key]
                answer = val.get("value", val.get("score")) if isinstance(val, Mapping) else val
                break
            if isinstance(container, list):
                for item in container:
                    if isinstance(item, Mapping) and item.get("key") == feedback_key:
                        answer = item.get("value", item.get("score"))
                        break
                if answer is not None:
                    break
    elif source == "langsmith":
        raw_out = record.get("outputs")
        if raw_out is None:
            raw_out = record.get("output", record.get("answer"))
        answer = _unwrap_scalar_or_single(
            raw_out, ("answer", "output", "label", "choice", "result")
        )
    elif source == "braintrust":
        # Prefer human-labeled `expected` over model `output` when present.
        raw_out = record.get("expected")
        if raw_out is None:
            raw_out = record.get("output", record.get("answer"))
        answer = _unwrap_scalar_or_single(
            raw_out, ("answer", "label", "choice", "output", "result")
        )
    else:
        raw_out = record.get("answer")
        if raw_out is None:
            raw_out = record.get("expected", record.get("label", record.get("output")))
        answer = _unwrap_scalar_or_single(raw_out, ("answer", "label", "choice", "output"))

    if not _is_valid_answer(answer):
        return None

    ts = _parse_ts(
        record.get("ts")
        or record.get("end_time")
        or record.get("created")
        or record.get("start_time")
    )
    entry: dict[str, Any] = {
        "question": question,
        "state": state,
        "answer": answer,
        "ts": ts,
    }
    if isinstance(record.get("split"), str) and record["split"]:
        entry["split"] = record["split"]
    return entry


def import_records(
    *,
    source: str,
    input_path: str | Path | None = None,
    project: str | None = None,
    question: str | None = None,
    state_field: str | None = None,
    answer_field: str | None = None,
    feedback_key: str | None = None,
    endpoint: str | None = None,
    output: str | Path = DEFAULT_LOG,
    limit: int = 1000,
    timeout: float = 30.0,
    overwrite: bool = False,
    dry_run: bool = False,
    s3_client: Any = None,
) -> dict[str, Any]:
    """Import traces from LangSmith, Braintrust, S3, or JSONL into a ``fit-log.jsonl`` file."""
    if source not in SOURCES:
        raise ValueError(f"Unsupported import source {source!r}. Use one of {', '.join(SOURCES)}.")
    if limit < 1:
        raise ValueError("--limit must be at least 1.")

    raw_records: Iterable[dict[str, Any]]
    if source == "s3":
        if not input_path:
            raise ValueError("--input s3://bucket/prefix is required for --from s3.")
        raw_records = _iter_s3_records(str(input_path), limit=limit, s3_client=s3_client)
    elif input_path is not None:
        raw_records = _iter_local_records(Path(input_path))
    elif source == "langsmith":
        if not project:
            raise ValueError(
                "Provide --project (for LangSmith API) or --input (for a local export)."
            )
        raw_records = _fetch_langsmith_runs(
            project=project, limit=limit, endpoint=endpoint, timeout=timeout
        )
    elif source == "braintrust":
        if not project:
            raise ValueError(
                "Provide --project (for Braintrust API) or --input (for a local export)."
            )
        raw_records = _fetch_braintrust_logs(
            project=project, limit=limit, endpoint=endpoint, timeout=timeout
        )
    else:
        raise ValueError("--input is required for --from jsonl.")

    entries: list[dict[str, Any]] = []
    skipped = 0
    seen = 0
    for record in raw_records:
        if seen >= limit:
            break
        seen += 1
        entry = _extract_entry(
            record,
            source=source,
            default_question=question,
            state_field=state_field,
            answer_field=answer_field,
            feedback_key=feedback_key,
        )
        if entry is None:
            skipped += 1
            continue
        entries.append(entry)

    out_path = Path(output)
    if not dry_run and entries:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        flags = os.O_WRONLY | os.O_CREAT | (os.O_TRUNC if overwrite else os.O_APPEND)
        fd = os.open(out_path, flags, 0o600)
        with os.fdopen(fd, "w" if overwrite else "a", encoding="utf-8") as stream:
            for entry in entries:
                stream.write(json.dumps(entry, ensure_ascii=False) + "\n")

    counts = Counter(entry["question"] for entry in entries)
    return {
        "source": source,
        "output": str(out_path),
        "dry_run": dry_run,
        "read": seen,
        "imported": len(entries),
        "skipped": skipped,
        "questions": dict(counts),
    }


__all__ = [
    "DEFAULT_BRAINTRUST_ENDPOINT",
    "DEFAULT_LANGSMITH_ENDPOINT",
    "SOURCES",
    "import_records",
]
