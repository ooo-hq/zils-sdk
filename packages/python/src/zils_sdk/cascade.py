"""Confidence-gated abstention and fallback cascade for direct Zils API calls.

Runs one fast Zils decision call (zero retries by default), evaluates each
answer's certainty against ``abstain_below``, and invokes ``fallback`` only for
low-confidence requests. Preserves the full Zils response and separate
``billable_input_tokens`` in every case.
"""

from __future__ import annotations

import inspect
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from typing import Any, Generic, Literal, TypeVar, Unpack

from typesafe_sdk import JSONContent, Question

from .client import AsyncZilsClient, RequestOptions, SystemOneResponse, Usage, ZilsClient

F = TypeVar("F")
CascadeSource = Literal["zils", "fallback", "abstained"]
CascadeMetric = Literal["confidence", "max_prob"]


@dataclass(frozen=True)
class CascadeResult(Generic[F]):
    """Outcome of a confidence-gated Zils decision call."""

    source: CascadeSource
    abstained: list[str]
    confidences: dict[str, float]
    zils_response: SystemOneResponse
    fallback_result: F | None = None

    @property
    def model(self) -> str:
        return self.zils_response.model

    @property
    def usage(self) -> Usage:
        return self.zils_response.usage


def _validate_threshold(value: float, label: str = "abstain_below") -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0.0 <= value <= 1.0:
        raise ValueError(f"{label} must be a number between 0 and 1.")
    return float(value)


def _resolve_thresholds(
    questions: Mapping[str, Question],
    abstain_below: float | Mapping[str, float],
) -> dict[str, float]:
    if not questions:
        raise ValueError("cascade requires at least one question.")
    if isinstance(abstain_below, Mapping):
        unknown = sorted(set(abstain_below) - set(questions))
        if unknown:
            raise ValueError(f"abstain_below contains unknown question(s): {', '.join(unknown)}.")
        return {
            qid: _validate_threshold(abstain_below[qid], f"abstain_below[{qid!r}]")
            for qid in questions
            if qid in abstain_below
        }
    cutoff = _validate_threshold(abstain_below)
    return {qid: cutoff for qid in questions}


def _answer_certainty(answer: Any, metric: CascadeMetric) -> float:
    if answer.type == "noul":
        p = float(answer.noul)
        return max(p, 1.0 - p)
    if metric == "max_prob":
        probs = getattr(answer, "probabilities", None) or {}
        if probs:
            return float(max(probs.values()))
    return float(answer.confidence)


def _evaluate_abstention(
    response: SystemOneResponse,
    thresholds: Mapping[str, float],
    metric: CascadeMetric,
) -> tuple[dict[str, float], list[str]]:
    if metric not in ("confidence", "max_prob"):
        raise ValueError("metric must be 'confidence' or 'max_prob'.")
    confidences: dict[str, float] = {}
    abstained: list[str] = []
    for qid, answer in response.answers.items():
        certainty = _answer_certainty(answer, metric)
        confidences[qid] = certainty
        cutoff = thresholds.get(qid)
        if cutoff is not None and certainty < cutoff:
            abstained.append(qid)
    return confidences, abstained


def cascade(
    client: ZilsClient,
    state: JSONContent,
    questions: Mapping[str, Question],
    *,
    abstain_below: float | Mapping[str, float] = 0.80,
    metric: CascadeMetric = "confidence",
    fallback: Callable[[JSONContent, Mapping[str, Question], SystemOneResponse, list[str]], F]
    | None = None,
    **options: Unpack[RequestOptions],
) -> CascadeResult[F]:
    """Answer with Zils when every question meets ``abstain_below``; otherwise abstain or call ``fallback``."""
    thresholds = _resolve_thresholds(questions, abstain_below)
    if metric not in ("confidence", "max_prob"):
        raise ValueError("metric must be 'confidence' or 'max_prob'.")
    response = client.system_one(state, questions, **options)
    confidences, abstained = _evaluate_abstention(response, thresholds, metric)
    if not abstained:
        return CascadeResult(
            source="zils",
            abstained=[],
            confidences=confidences,
            zils_response=response,
            fallback_result=None,
        )
    if fallback is None:
        return CascadeResult(
            source="abstained",
            abstained=abstained,
            confidences=confidences,
            zils_response=response,
            fallback_result=None,
        )
    fallback_result = fallback(state, questions, response, abstained)
    return CascadeResult(
        source="fallback",
        abstained=abstained,
        confidences=confidences,
        zils_response=response,
        fallback_result=fallback_result,
    )


async def async_cascade(
    client: AsyncZilsClient,
    state: JSONContent,
    questions: Mapping[str, Question],
    *,
    abstain_below: float | Mapping[str, float] = 0.80,
    metric: CascadeMetric = "confidence",
    fallback: Callable[
        [JSONContent, Mapping[str, Question], SystemOneResponse, list[str]],
        F | Awaitable[F],
    ]
    | None = None,
    **options: Unpack[RequestOptions],
) -> CascadeResult[F]:
    """Async equivalent of :func:`cascade`; accepts either sync or async ``fallback``."""
    thresholds = _resolve_thresholds(questions, abstain_below)
    if metric not in ("confidence", "max_prob"):
        raise ValueError("metric must be 'confidence' or 'max_prob'.")
    response = await client.system_one(state, questions, **options)
    confidences, abstained = _evaluate_abstention(response, thresholds, metric)
    if not abstained:
        return CascadeResult(
            source="zils",
            abstained=[],
            confidences=confidences,
            zils_response=response,
            fallback_result=None,
        )
    if fallback is None:
        return CascadeResult(
            source="abstained",
            abstained=abstained,
            confidences=confidences,
            zils_response=response,
            fallback_result=None,
        )
    out = fallback(state, questions, response, abstained)
    fallback_result = await out if inspect.isawaitable(out) else out
    return CascadeResult(
        source="fallback",
        abstained=abstained,
        confidences=confidences,
        zils_response=response,
        fallback_result=fallback_result,
    )


__all__ = [
    "CascadeMetric",
    "CascadeResult",
    "CascadeSource",
    "async_cascade",
    "cascade",
]
