"""Thin agent-memory lifecycle adapters built on Zils Primitives.

Composes ``commit`` (write gate), ``supersession`` (replace / scoped override /
withdraw lifecycle), and ``keep(..., mode="independent_noul")`` (honest empty-set
context selection) with zero extra required dependencies. Works directly with
Mem0, LangGraph/LangMem ``BaseStore``, and Zep/Graphiti via duck-typed interfaces.
"""

from __future__ import annotations

import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

from .client import ZilsClient
from .primitives import CommitGranularity, KeepResponse, commit, keep
from .supersession import (
    MAX_SUPERSESSION_RECORDS,
    SupersessionResponse,
    SupersessionScope,
    supersession,
)

LifecycleAction = Literal[
    "skip",
    "add",
    "replace",
    "override",
    "withdraw",
    "duplicate",
    "uncertain",
]


@dataclass(frozen=True)
class MemoryRecord:
    """One existing memory record with a caller-owned stable ID."""

    id: str
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class MemoryMutationPlan:
    """Deterministic write/update/invalidation plan produced by Zils Primitives."""

    action: LifecycleAction
    add_text: str | None = None
    scope: SupersessionScope = None
    keep_original: bool = True
    replace_ids: list[str] = field(default_factory=list)
    override_ids: list[str] = field(default_factory=list)
    withdraw_ids: list[str] = field(default_factory=list)
    commit_probability: float | None = None
    supersession: SupersessionResponse | None = None


def _map_slot_targets(targets: Sequence[str], records: Sequence[MemoryRecord]) -> list[str]:
    mapped: list[str] = []
    for slot in targets:
        if slot.startswith("r") and slot[1:].isdigit():
            idx = int(slot[1:]) - 1
            if 0 <= idx < len(records):
                mapped.append(records[idx].id)
    return mapped


class MemoryLifecycleGate:
    """Composable Commit -> Supersession -> Keep controller for any memory backend."""

    def __init__(
        self,
        client: ZilsClient,
        *,
        commit_threshold: float = 0.5,
        keep_threshold: float = 0.5,
        commit_model: str | None = None,
        supersession_model: str | None = None,
        keep_model: str | None = None,
    ) -> None:
        self.client = client
        self.commit_threshold = commit_threshold
        self.keep_threshold = keep_threshold
        self.commit_model = commit_model
        self.supersession_model = supersession_model
        self.keep_model = keep_model

    def plan_write(
        self,
        text: str,
        existing_records: Sequence[MemoryRecord] = (),
        *,
        granularity: CommitGranularity = "exchange",
        check_commit: bool = True,
        check_eligibility: bool = True,
    ) -> MemoryMutationPlan:
        """Gate a candidate memory write with Commit, then reconcile against existing records."""
        commit_prob: float | None = None
        if check_commit:
            c_opts: dict[str, Any] = {}
            if self.commit_model is not None:
                c_opts["model"] = self.commit_model
            c_resp = commit(
                self.client,
                text=text,
                granularity=granularity,
                threshold=self.commit_threshold,
                **c_opts,
            )
            commit_prob = c_resp["result"]["probability"]
            if c_resp["result"]["action"] == "skip":
                return MemoryMutationPlan(action="skip", commit_probability=commit_prob)

        window = list(existing_records[:MAX_SUPERSESSION_RECORDS])
        if not window:
            return MemoryMutationPlan(
                action="add",
                add_text=text.strip(),
                scope="permanent",
                keep_original=True,
                commit_probability=commit_prob,
            )

        s_opts: dict[str, Any] = {}
        if self.supersession_model is not None:
            s_opts["model"] = self.supersession_model
        s_resp = supersession(
            self.client,
            update=text,
            records=[r.text for r in window],
            check_eligibility=check_eligibility,
            **s_opts,
        )
        res = s_resp["result"]
        action = res["action"]
        target_ids = _map_slot_targets(res["targets"], window)

        if action == "ignore":
            return MemoryMutationPlan(
                action="skip",
                commit_probability=commit_prob,
                supersession=s_resp,
            )
        if action == "duplicate":
            return MemoryMutationPlan(
                action="duplicate",
                commit_probability=commit_prob,
                supersession=s_resp,
            )
        if action == "uncertain":
            return MemoryMutationPlan(
                action="uncertain",
                commit_probability=commit_prob,
                supersession=s_resp,
            )
        if action == "withdraw":
            return MemoryMutationPlan(
                action="withdraw",
                add_text=None,
                scope=res["scope"],
                keep_original=False,
                withdraw_ids=target_ids,
                commit_probability=commit_prob,
                supersession=s_resp,
            )
        if action == "replace":
            return MemoryMutationPlan(
                action="replace",
                add_text=text.strip(),
                scope=res["scope"],
                keep_original=False,
                replace_ids=target_ids,
                commit_probability=commit_prob,
                supersession=s_resp,
            )
        if action == "override":
            return MemoryMutationPlan(
                action="override",
                add_text=text.strip(),
                scope=res["scope"],
                keep_original=True,
                override_ids=target_ids,
                commit_probability=commit_prob,
                supersession=s_resp,
            )
        return MemoryMutationPlan(
            action="add",
            add_text=text.strip(),
            scope=res["scope"] or "permanent",
            keep_original=True,
            commit_probability=commit_prob,
            supersession=s_resp,
        )

    def select_context(
        self,
        goal: str,
        candidates: Sequence[MemoryRecord],
        *,
        threshold: float | None = None,
        top_k: int | None = None,
    ) -> tuple[list[MemoryRecord], KeepResponse | None]:
        """Select applicable memories via ``keep(..., mode='independent_noul')`` (supports empty sets)."""
        if not candidates:
            return [], None
        eff_threshold = self.keep_threshold if threshold is None else threshold
        k_opts: dict[str, Any] = {}
        if self.keep_model is not None:
            k_opts["model"] = self.keep_model
        resp = keep(
            self.client,
            goal=goal,
            items=[c.text for c in candidates],
            mode="independent_noul",
            threshold=eff_threshold,
            top_k=top_k,
            **k_opts,
        )
        selected = [candidates[idx] for idx in resp["result"]["selected"]]
        return selected, resp


def _extract_mem0_records(raw: Any) -> list[MemoryRecord]:
    items = raw.get("results", []) if isinstance(raw, Mapping) else raw
    if not isinstance(items, Sequence) or isinstance(items, (str, bytes)):
        return []
    out: list[MemoryRecord] = []
    for item in items:
        if not isinstance(item, Mapping):
            continue
        rid = item.get("id")
        text = item.get("memory") or item.get("text")
        if isinstance(rid, str) and rid and isinstance(text, str) and text.strip():
            meta = item.get("metadata")
            out.append(
                MemoryRecord(
                    id=rid, text=text, metadata=dict(meta) if isinstance(meta, Mapping) else {}
                )
            )
    return out


class ZilsMem0Memory:
    """Drop-in Commit + Supersession + Keep wrapper around a ``mem0.Memory`` client."""

    def __init__(
        self,
        client: ZilsClient,
        mem0: Any,
        *,
        user_id: str | None = None,
        agent_id: str | None = None,
        run_id: str | None = None,
        commit_threshold: float = 0.5,
        keep_threshold: float = 0.5,
        search_limit: int = 8,
    ) -> None:
        self.mem0 = mem0
        self.gate = MemoryLifecycleGate(
            client,
            commit_threshold=commit_threshold,
            keep_threshold=keep_threshold,
        )
        self.scope_kwargs = {
            k: v
            for k, v in (("user_id", user_id), ("agent_id", agent_id), ("run_id", run_id))
            if v is not None
        }
        self.search_limit = search_limit

    def add(
        self,
        text: str,
        *,
        metadata: Mapping[str, Any] | None = None,
        granularity: CommitGranularity = "exchange",
        check_commit: bool = True,
    ) -> dict[str, Any]:
        """Gate ``text`` with Commit + Supersession, then apply exact add/delete mutations to Mem0."""
        existing_raw = self.mem0.search(text, limit=self.search_limit, **self.scope_kwargs)
        existing = _extract_mem0_records(existing_raw)
        plan = self.gate.plan_write(
            text, existing, granularity=granularity, check_commit=check_commit
        )
        deleted: list[str] = []
        for target_id in [*plan.replace_ids, *plan.withdraw_ids]:
            self.mem0.delete(target_id)
            deleted.append(target_id)
        added: Any = None
        if plan.add_text is not None:
            meta = dict(metadata or {})
            if plan.scope is not None:
                meta["zils_scope"] = plan.scope
            if plan.override_ids:
                meta["zils_overrides"] = list(plan.override_ids)
            added = self.mem0.add(plan.add_text, metadata=meta, **self.scope_kwargs)
        return {"plan": plan, "deleted": deleted, "added": added}

    def search(
        self,
        query: str,
        *,
        limit: int | None = None,
        threshold: float | None = None,
        top_k: int | None = None,
    ) -> tuple[list[MemoryRecord], KeepResponse | None]:
        """Search Mem0 and filter results via ``keep(..., mode='independent_noul')``."""
        raw = self.mem0.search(query, limit=limit or self.search_limit, **self.scope_kwargs)
        candidates = _extract_mem0_records(raw)
        return self.gate.select_context(query, candidates, threshold=threshold, top_k=top_k)


class ZilsLangMemStore:
    """Commit + Supersession + Keep wrapper around a LangGraph/LangMem ``BaseStore``."""

    def __init__(
        self,
        client: ZilsClient,
        store: Any,
        namespace: tuple[str, ...],
        *,
        commit_threshold: float = 0.5,
        keep_threshold: float = 0.5,
        search_limit: int = 8,
    ) -> None:
        self.store = store
        self.namespace = namespace
        self.gate = MemoryLifecycleGate(
            client,
            commit_threshold=commit_threshold,
            keep_threshold=keep_threshold,
        )
        self.search_limit = search_limit

    def _search_records(self, query: str, limit: int) -> list[MemoryRecord]:
        items = self.store.search(self.namespace, query=query, limit=limit)
        records: list[MemoryRecord] = []
        for item in items or ():
            key = getattr(item, "key", None)
            val = getattr(item, "value", None)
            if isinstance(key, str) and isinstance(val, Mapping):
                text = val.get("text") or val.get("content") or val.get("memory")
                if isinstance(text, str) and text.strip():
                    records.append(MemoryRecord(id=key, text=text, metadata=dict(val)))
        return records

    def remember(
        self,
        text: str,
        *,
        metadata: Mapping[str, Any] | None = None,
        granularity: CommitGranularity = "exchange",
        check_commit: bool = True,
    ) -> dict[str, Any]:
        """Apply Commit + Supersession and mutate the LangGraph ``BaseStore`` accordingly."""
        existing = self._search_records(text, self.search_limit)
        plan = self.gate.plan_write(
            text, existing, granularity=granularity, check_commit=check_commit
        )
        deleted: list[str] = []
        for key in [*plan.replace_ids, *plan.withdraw_ids]:
            self.store.delete(self.namespace, key)
            deleted.append(key)
        written_key: str | None = None
        if plan.add_text is not None:
            written_key = str(uuid.uuid4())
            value: dict[str, Any] = {**dict(metadata or {}), "text": plan.add_text}
            if plan.scope is not None:
                value["zils_scope"] = plan.scope
            if plan.override_ids:
                value["zils_overrides"] = list(plan.override_ids)
            self.store.put(self.namespace, written_key, value)
        return {"plan": plan, "deleted": deleted, "key": written_key}

    def recall(
        self,
        goal: str,
        *,
        limit: int | None = None,
        threshold: float | None = None,
        top_k: int | None = None,
    ) -> tuple[list[MemoryRecord], KeepResponse | None]:
        """Recall memories from ``BaseStore`` filtered with ``keep(..., mode='independent_noul')``."""
        candidates = self._search_records(goal, limit or self.search_limit)
        return self.gate.select_context(goal, candidates, threshold=threshold, top_k=top_k)


class ZilsGraphitiGuard:
    """Pre-episode Commit gate, temporal edge invalidation planner, and Keep filter for Zep/Graphiti."""

    def __init__(
        self,
        client: ZilsClient,
        *,
        commit_threshold: float = 0.5,
        keep_threshold: float = 0.5,
    ) -> None:
        self.gate = MemoryLifecycleGate(
            client,
            commit_threshold=commit_threshold,
            keep_threshold=keep_threshold,
        )

    def evaluate_episode(
        self,
        episode_text: str,
        active_facts: Sequence[MemoryRecord] = (),
        *,
        granularity: CommitGranularity = "exchange",
        check_commit: bool = True,
    ) -> dict[str, Any]:
        """Plan whether to ingest an episode and which active edges to expire vs. preserve."""
        plan = self.gate.plan_write(
            episode_text, active_facts, granularity=granularity, check_commit=check_commit
        )
        return {
            "should_ingest": plan.add_text is not None or bool(plan.withdraw_ids),
            "invalidate_edge_ids": [*plan.replace_ids, *plan.withdraw_ids],
            "preserve_edge_ids": list(plan.override_ids),
            "scope": plan.scope,
            "plan": plan,
        }

    def filter_facts(
        self,
        goal: str,
        facts: Sequence[MemoryRecord],
        *,
        threshold: float | None = None,
        top_k: int | None = None,
    ) -> tuple[list[MemoryRecord], KeepResponse | None]:
        """Filter retrieved Graphiti/Zep facts with ``keep(..., mode='independent_noul')``."""
        return self.gate.select_context(goal, facts, threshold=threshold, top_k=top_k)


__all__ = [
    "LifecycleAction",
    "MemoryLifecycleGate",
    "MemoryMutationPlan",
    "MemoryRecord",
    "ZilsGraphitiGuard",
    "ZilsLangMemStore",
    "ZilsMem0Memory",
]
