"""Confidence-gated abstention, calibration profiles, and drift breaker for Zils cascades.

Runs one fast Zils decision call (zero retries by default), evaluates each answer's
certainty against ``abstain_below`` (or a ``CalibrationProfile`` loaded from
``zils fit run --json``), and invokes ``fallback`` only for low-confidence requests
or when a ``DriftBreaker`` trips open on online spot-check disagreement.
"""

from __future__ import annotations

import inspect
import random
import threading
from collections import deque
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from typing import Any, Generic, Literal, TypeVar, Unpack

from typesafe_sdk import JSONContent, Question

from .client import AsyncZilsClient, RequestOptions, SystemOneResponse, Usage, ZilsClient

F = TypeVar("F")
CascadeSource = Literal["zils", "fallback", "abstained", "circuit_open"]
CascadeMetric = Literal["confidence", "max_prob"]


@dataclass(frozen=True)
class CalibrationProfile:
    """Reusable per-question threshold profile, loadable from ``zils fit run --json``."""

    thresholds: dict[str, float]
    model: str | None = None
    metric: CascadeMetric = "confidence"
    target_agreement: float | None = None

    def __post_init__(self) -> None:
        if self.metric not in ("confidence", "max_prob"):
            raise ValueError("CalibrationProfile.metric must be 'confidence' or 'max_prob'.")
        for qid, cutoff in self.thresholds.items():
            _validate_threshold(cutoff, f"thresholds[{qid!r}]")
        if self.target_agreement is not None:
            _validate_threshold(self.target_agreement, "target_agreement")

    @classmethod
    def from_fit_report(
        cls,
        report: Mapping[str, Any],
        *,
        default_threshold: float = 0.99,
        metric: CascadeMetric = "confidence",
    ) -> CalibrationProfile:
        """Build a profile from the JSON dict produced by ``zils fit run --json``."""
        _validate_threshold(default_threshold, "default_threshold")
        raw_questions = report.get("questions")
        if not isinstance(raw_questions, Mapping) or not raw_questions:
            raise ValueError("Fit report must include a nonempty 'questions' mapping.")
        thresholds: dict[str, float] = {}
        for qid, info in raw_questions.items():
            if not isinstance(info, Mapping):
                continue
            cutoff = info.get("threshold")
            if (
                isinstance(cutoff, (int, float))
                and not isinstance(cutoff, bool)
                and info.get("status") == "ok"
            ):
                thresholds[str(qid)] = float(cutoff)
            else:
                # Any uncalibrated or below-target question defaults to strict abstention.
                thresholds[str(qid)] = float(default_threshold)
        model = report.get("model") if isinstance(report.get("model"), str) else None
        target = report.get("target")
        clean_target = (
            float(target)
            if isinstance(target, (int, float))
            and not isinstance(target, bool)
            and 0.0 <= target <= 1.0
            else None
        )
        return cls(
            thresholds=thresholds,
            model=model,
            metric=metric,
            target_agreement=clean_target,
        )


@dataclass
class DriftBreaker:
    """Rolling online spot-check error guard (mirrors ZIL-150 relay check guardrails).

    When ``spot_check_rate > 0`` and an ``agree`` comparator is passed to ``cascade()``,
    sampled confident Zils answers are checked against ``fallback``. If the rolling
    disagreement rate exceeds ``max_error_rate`` after ``min_samples`` checks, the
    breaker trips open and routes directly to ``fallback`` until ``reset()`` is called.
    """

    window: int = 50
    max_error_rate: float = 0.05
    min_samples: int = 10
    spot_check_rate: float = 0.05
    rng: Callable[[], float] = field(default=random.random, repr=False)
    _outcomes: deque[bool] = field(init=False, repr=False)
    _tripped: bool = field(default=False, init=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False)

    def __post_init__(self) -> None:
        if isinstance(self.window, bool) or self.window < 1:
            raise ValueError("DriftBreaker.window must be a positive integer.")
        if isinstance(self.min_samples, bool) or self.min_samples < 1:
            raise ValueError("DriftBreaker.min_samples must be a positive integer.")
        _validate_threshold(self.max_error_rate, "max_error_rate")
        _validate_threshold(self.spot_check_rate, "spot_check_rate")
        self._outcomes = deque(maxlen=self.window)

    @property
    def tripped(self) -> bool:
        with self._lock:
            return self._tripped

    @property
    def samples(self) -> int:
        with self._lock:
            return len(self._outcomes)

    @property
    def error_rate(self) -> float:
        with self._lock:
            if not self._outcomes:
                return 0.0
            return sum(1 for ok in self._outcomes if not ok) / len(self._outcomes)

    def should_spot_check(self) -> bool:
        return self.spot_check_rate > 0.0 and self.rng() < self.spot_check_rate

    def record(self, agreed: bool) -> bool:
        """Record one spot-check outcome; returns whether the breaker is now tripped."""
        with self._lock:
            self._outcomes.append(bool(agreed))
            if len(self._outcomes) >= self.min_samples:
                rate = sum(1 for ok in self._outcomes if not ok) / len(self._outcomes)
                if rate > self.max_error_rate:
                    self._tripped = True
            return self._tripped

    def reset(self) -> None:
        with self._lock:
            self._outcomes.clear()
            self._tripped = False


@dataclass(frozen=True)
class CascadeResult(Generic[F]):
    """Outcome of a confidence-gated Zils decision call."""

    source: CascadeSource
    abstained: list[str]
    confidences: dict[str, float]
    zils_response: SystemOneResponse | None
    fallback_result: F | None = None
    spot_checked: bool = False
    spot_check_agreed: bool | None = None

    @property
    def model(self) -> str | None:
        return None if self.zils_response is None else self.zils_response.model

    @property
    def usage(self) -> Usage | None:
        return None if self.zils_response is None else self.zils_response.usage


def _validate_threshold(value: float, label: str = "abstain_below") -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0.0 <= value <= 1.0:
        raise ValueError(f"{label} must be a number between 0 and 1.")
    return float(value)


def _resolve_thresholds(
    questions: Mapping[str, Question],
    abstain_below: float | Mapping[str, float] | None,
    profile: CalibrationProfile | None,
) -> dict[str, float]:
    if not questions:
        raise ValueError("cascade requires at least one question.")
    if profile is not None and abstain_below is None:
        return {
            qid: _validate_threshold(profile.thresholds[qid], f"profile.thresholds[{qid!r}]")
            for qid in questions
            if qid in profile.thresholds
        }
    eff = 0.80 if abstain_below is None else abstain_below
    if isinstance(eff, Mapping):
        unknown = sorted(set(eff) - set(questions))
        if unknown:
            raise ValueError(f"abstain_below contains unknown question(s): {', '.join(unknown)}.")
        return {
            qid: _validate_threshold(eff[qid], f"abstain_below[{qid!r}]")
            for qid in questions
            if qid in eff
        }
    cutoff = _validate_threshold(eff)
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
    abstain_below: float | Mapping[str, float] | None = None,
    profile: CalibrationProfile | None = None,
    metric: CascadeMetric | None = None,
    fallback: Callable[
        [JSONContent, Mapping[str, Question], SystemOneResponse | None, list[str]], F
    ]
    | None = None,
    drift_breaker: DriftBreaker | None = None,
    agree: Callable[[SystemOneResponse, F], bool] | None = None,
    **options: Unpack[RequestOptions],
) -> CascadeResult[F]:
    """Answer with Zils when every question meets ``abstain_below``; otherwise abstain or call ``fallback``."""
    eff_metric: CascadeMetric = (
        metric if metric is not None else (profile.metric if profile else "confidence")
    )
    thresholds = _resolve_thresholds(questions, abstain_below, profile)
    if eff_metric not in ("confidence", "max_prob"):
        raise ValueError("metric must be 'confidence' or 'max_prob'.")

    if drift_breaker is not None and drift_breaker.tripped:
        all_qids = list(questions.keys())
        fb_result = fallback(state, questions, None, all_qids) if fallback is not None else None
        return CascadeResult(
            source="circuit_open",
            abstained=all_qids,
            confidences={},
            zils_response=None,
            fallback_result=fb_result,
        )

    call_options: dict[str, Any] = dict(options)
    if call_options.get("model") is None and profile is not None and profile.model is not None:
        call_options["model"] = profile.model
    response = client.system_one(state, questions, **call_options)
    confidences, abstained = _evaluate_abstention(response, thresholds, eff_metric)
    if not abstained:
        if (
            drift_breaker is not None
            and fallback is not None
            and agree is not None
            and drift_breaker.should_spot_check()
        ):
            fb_result = fallback(state, questions, response, [])
            matched = bool(agree(response, fb_result))
            drift_breaker.record(matched)
            return CascadeResult(
                source="zils",
                abstained=[],
                confidences=confidences,
                zils_response=response,
                fallback_result=fb_result,
                spot_checked=True,
                spot_check_agreed=matched,
            )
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
    abstain_below: float | Mapping[str, float] | None = None,
    profile: CalibrationProfile | None = None,
    metric: CascadeMetric | None = None,
    fallback: Callable[
        [JSONContent, Mapping[str, Question], SystemOneResponse | None, list[str]],
        F | Awaitable[F],
    ]
    | None = None,
    drift_breaker: DriftBreaker | None = None,
    agree: Callable[[SystemOneResponse, F], bool] | None = None,
    **options: Unpack[RequestOptions],
) -> CascadeResult[F]:
    """Async equivalent of :func:`cascade`; accepts either sync or async ``fallback``."""
    eff_metric: CascadeMetric = (
        metric if metric is not None else (profile.metric if profile else "confidence")
    )
    thresholds = _resolve_thresholds(questions, abstain_below, profile)
    if eff_metric not in ("confidence", "max_prob"):
        raise ValueError("metric must be 'confidence' or 'max_prob'.")

    if drift_breaker is not None and drift_breaker.tripped:
        all_qids = list(questions.keys())
        fb_result: F | None = None
        if fallback is not None:
            out = fallback(state, questions, None, all_qids)
            fb_result = await out if inspect.isawaitable(out) else out
        return CascadeResult(
            source="circuit_open",
            abstained=all_qids,
            confidences={},
            zils_response=None,
            fallback_result=fb_result,
        )

    call_options: dict[str, Any] = dict(options)
    if call_options.get("model") is None and profile is not None and profile.model is not None:
        call_options["model"] = profile.model
    response = await client.system_one(state, questions, **call_options)
    confidences, abstained = _evaluate_abstention(response, thresholds, eff_metric)
    if not abstained:
        if (
            drift_breaker is not None
            and fallback is not None
            and agree is not None
            and drift_breaker.should_spot_check()
        ):
            out = fallback(state, questions, response, [])
            fb_result = await out if inspect.isawaitable(out) else out
            matched = bool(agree(response, fb_result))
            drift_breaker.record(matched)
            return CascadeResult(
                source="zils",
                abstained=[],
                confidences=confidences,
                zils_response=response,
                fallback_result=fb_result,
                spot_checked=True,
                spot_check_agreed=matched,
            )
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
    "CalibrationProfile",
    "CascadeMetric",
    "CascadeResult",
    "CascadeSource",
    "DriftBreaker",
    "async_cascade",
    "cascade",
]
