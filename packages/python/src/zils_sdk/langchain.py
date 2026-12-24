"""LangChain ``BaseDecisionModel`` integration for Zils decision models.

Keeps ``langchain-core`` strictly optional: importing ``zils_sdk`` never imports
LangChain, and constructing ``ZilsClassifier`` without ``langchain-core>=1.8.0``
raises a clear ``ImportError`` with the install command.

When ``langchain-core>=1.8.0`` is installed, ``ZilsClassifier`` subclasses
``langchain_core.decisions.BaseDecisionModel`` directly so ``invoke``, ``ainvoke``,
``batch``, ``abatch``, LCEL composition, LangGraph conditional edges, and
LangSmith tracing (``ls_provider="zils"``) all work natively.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from pydantic import Field, PrivateAttr, SecretStr, field_validator
from typesafe_sdk import (
    Choice as WireChoice,
    Noul as WireNoul,
    Question as WireQuestion,
    RetryPolicy,
    Score as WireScore,
)

from ._config import DEFAULT_MODEL, setting
from .client import AsyncZilsClient, SystemOneResponse, ZilsClient

ZILS_MAX_CHOICE_OPTIONS = 255
ZILS_MAX_SCORE_LEVELS = 10

_INSTALL_HINT = (
    "Install LangChain Core 1.8+ to use ZilsClassifier: "
    '`pip install "langchain-core>=1.8.0"` (or `pip install "zils-sdk[langchain]"`).'
)

_MEDIA_BLOCK_TYPES = frozenset({"image", "image_url", "audio", "video", "file"})
_MEDIA_KEYS = frozenset({"base64", "url", "file_id", "data", "image_url"})

try:
    from langchain_core.decisions import (
        BaseDecisionModel,
        ChoiceAnswer,
        ClassifierResponse,
        NoulAnswer,
        Question,
        ScoreAnswer,
        State,
    )
    from langchain_core.messages import BaseMessage

    _HAS_LANGCHAIN_DECISIONS = True
except ImportError:  # pragma: no cover - exercised when langchain-core<1.8 or absent
    _HAS_LANGCHAIN_DECISIONS = False


def _is_media_block(mapping: Mapping[str, Any]) -> bool:
    block_type = mapping.get("type")
    if isinstance(block_type, str) and block_type in _MEDIA_BLOCK_TYPES:
        return any(k in mapping for k in _MEDIA_KEYS)
    return False


def _serialize_message(message: Any) -> dict[str, Any]:
    role = getattr(message, "type", None) or message.__class__.__name__.lower()
    payload: dict[str, Any] = {
        "role": str(role),
        "content": _serialize_value(message.content),
    }
    name = getattr(message, "name", None)
    if name:
        payload["name"] = str(name)
    tool_calls = getattr(message, "tool_calls", None)
    if tool_calls:
        payload["tool_calls"] = _serialize_value(tool_calls)
    tool_call_id = getattr(message, "tool_call_id", None)
    if tool_call_id:
        payload["tool_call_id"] = str(tool_call_id)
    return payload


def _serialize_value(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if _HAS_LANGCHAIN_DECISIONS and isinstance(value, BaseMessage):
        return _serialize_message(value)
    if isinstance(value, Mapping):
        if _is_media_block(value):
            block_type = value.get("type", "media")
            raise ValueError(
                f"Zils decision models accept text and JSON only; media block '{block_type}' is not supported."
            )
        return {str(k): _serialize_value(v) for k, v in value.items()}
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return [_serialize_value(item) for item in value]
    raise TypeError(f"Unsupported value type {type(value).__name__!r} for Zils JSON/text state.")


def _serialize_state(state: Any) -> Any:
    serialized = _serialize_value(state)
    if not isinstance(serialized, (str, dict, list)):
        raise ValueError(
            "Zils decision state must serialize to a string, JSON object, or JSON array."
        )
    return serialized


def _serialize_question(qid: str, question: Any) -> WireQuestion:
    q_type = (
        question.get("type") if isinstance(question, Mapping) else getattr(question, "type", None)
    )
    if q_type == "box":
        raise ValueError(f"Zils decision models do not support Box questions (question '{qid}').")

    instructions = (
        question.get("instructions")
        if isinstance(question, Mapping)
        else getattr(question, "instructions", None)
    )
    criteria = (
        question.get("criteria")
        if isinstance(question, Mapping)
        else getattr(question, "criteria", None)
    )

    wire_instructions = _serialize_value(instructions) if instructions is not None else None

    if q_type == "noul":
        wire_criteria: dict[str, Any] | None = None
        if criteria is not None:
            raw_criteria = (
                dict(criteria)
                if isinstance(criteria, Mapping)
                else criteria.model_dump(exclude_none=True)
            )
            cleaned = {
                str(k): _serialize_value(v) for k, v in raw_criteria.items() if v is not None
            }
            wire_criteria = cleaned or None
        return WireNoul(instructions=wire_instructions, criteria=wire_criteria)

    if q_type == "choice":
        if not isinstance(criteria, Mapping) or not (1 <= len(criteria) <= ZILS_MAX_CHOICE_OPTIONS):
            raise ValueError(
                f"Zils Choice question '{qid}' requires 1 to {ZILS_MAX_CHOICE_OPTIONS} options."
            )
        wire_choice_criteria = {str(k): _serialize_value(v) for k, v in criteria.items()}
        return WireChoice(instructions=wire_instructions, criteria=wire_choice_criteria)

    if q_type == "score":
        if (
            not isinstance(criteria, Sequence)
            or isinstance(criteria, (str, bytes, bytearray))
            or not (2 <= len(criteria) <= ZILS_MAX_SCORE_LEVELS)
            or any(level is None for level in criteria)
        ):
            raise ValueError(
                f"Zils Score question '{qid}' requires 2 to {ZILS_MAX_SCORE_LEVELS} non-null levels."
            )
        wire_score_criteria = [_serialize_value(level) for level in criteria]
        return WireScore(instructions=wire_instructions, criteria=wire_score_criteria)

    raise ValueError(f"Unsupported question type {q_type!r} for question '{qid}'.")


def _serialize_questions(questions: Mapping[str, Any]) -> dict[str, WireQuestion]:
    if not questions:
        raise ValueError("Zils decision requests require at least one question.")
    return {qid: _serialize_question(qid, question) for qid, question in questions.items()}


if _HAS_LANGCHAIN_DECISIONS:

    class ZilsClassifierResponse(ClassifierResponse):
        """LangChain ``ClassifierResponse`` preserving Zils's separate logical billing count."""

        billable_input_tokens: int | None = Field(default=None, ge=0)
        """Logical billing tokens reported by Zils; ``usage['input_tokens']`` counts resources."""

    def _to_classifier_response(result: SystemOneResponse) -> ZilsClassifierResponse:
        answers: dict[str, NoulAnswer | ChoiceAnswer | ScoreAnswer] = {}
        for qid, answer in result.answers.items():
            if answer.type == "noul":
                answers[qid] = NoulAnswer(type="noul", noul=float(answer.noul))
            elif answer.type == "choice":
                answers[qid] = ChoiceAnswer(
                    type="choice",
                    choice=answer.choice,
                    probabilities={str(k): float(v) for k, v in answer.probabilities.items()},
                    confidence=float(answer.confidence),
                )
            elif answer.type == "score":
                answers[qid] = ScoreAnswer(
                    type="score",
                    score=float(answer.score),
                    legend={int(k): v for k, v in answer.legend.items()},
                    probabilities={int(k): float(v) for k, v in answer.probabilities.items()},
                    confidence=float(answer.confidence),
                )
            else:  # pragma: no cover - guarded by SystemOneResponse validation
                raise ValueError(f"Unexpected Zils answer type {answer.type!r} for '{qid}'.")

        usage = {
            "input_tokens": int(result.usage.input_tokens),
            "output_tokens": int(result.usage.output_tokens),
            "total_tokens": int(result.usage.input_tokens) + int(result.usage.output_tokens),
        }
        return ZilsClassifierResponse(
            model=result.model,
            answers=answers,
            usage=usage,
            billable_input_tokens=result.usage.billable_input_tokens,
        )

    class ZilsClassifier(BaseDecisionModel):
        """LangChain ``BaseDecisionModel`` backed by Zils.

        Works with stock ``zils-shared``, hosted Zils Primitives (``zils-approve``,
        ``zils-clarify``, ``zils-verify``, ``zils-commit``), and custom LoRA adapters.
        Uses zero automatic retries by default and never serializes ``api_key``.
        """

        model: str = Field(
            default_factory=lambda: setting(None, "ZILS_DEFAULT_MODEL", DEFAULT_MODEL)
        )
        api_key: SecretStr | None = Field(default=None, exclude=True)
        base_url: str | None = Field(default=None)
        timeout: float = Field(default=60.0, gt=0)
        max_retries: int = Field(default=0, ge=0)

        _client: ZilsClient | None = PrivateAttr(default=None)
        _async_client: AsyncZilsClient | None = PrivateAttr(default=None)

        @field_validator("api_key", mode="before")
        @classmethod
        def _coerce_secret(cls, value: Any) -> SecretStr | None:
            if value is None or isinstance(value, SecretStr):
                return value
            if isinstance(value, str):
                return SecretStr(value)
            raise TypeError("api_key must be a string, SecretStr, or None.")

        @property
        def _provider(self) -> str:
            return "zils"

        def _sync_client(self) -> ZilsClient:
            if self._client is None:
                self._client = ZilsClient(
                    api_key=self.api_key.get_secret_value() if self.api_key else None,
                    base_url=self.base_url,
                    model=self.model,
                    timeout=self.timeout,
                    retry=RetryPolicy(max_retries=self.max_retries),
                )
            return self._client

        def _get_async_client(self) -> AsyncZilsClient:
            if self._async_client is None:
                self._async_client = AsyncZilsClient(
                    api_key=self.api_key.get_secret_value() if self.api_key else None,
                    base_url=self.base_url,
                    model=self.model,
                    timeout=self.timeout,
                    retry=RetryPolicy(max_retries=self.max_retries),
                )
            return self._async_client

        def close(self) -> None:
            """Close the underlying synchronous HTTP client, if initialized."""
            if self._client is not None:
                self._client.close()
                self._client = None

        async def aclose(self) -> None:
            """Close the underlying asynchronous HTTP client, if initialized."""
            if self._async_client is not None:
                await self._async_client.aclose()
                self._async_client = None

        def _classify(self, state: State, questions: dict[str, Question]) -> ZilsClassifierResponse:
            wire_state = _serialize_state(state)
            wire_questions = _serialize_questions(questions)
            result = self._sync_client().system_one(
                wire_state,
                wire_questions,
                model=self.model,
            )
            return _to_classifier_response(result)

        async def _aclassify(
            self, state: State, questions: dict[str, Question]
        ) -> ZilsClassifierResponse:
            wire_state = _serialize_state(state)
            wire_questions = _serialize_questions(questions)
            result = await self._get_async_client().system_one(
                wire_state,
                wire_questions,
                model=self.model,
            )
            return _to_classifier_response(result)

else:  # pragma: no cover - covered by missing-dependency test

    class ZilsClassifierResponse:  # type: ignore[no-redef]
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            raise ImportError(_INSTALL_HINT)

    class ZilsClassifier:  # type: ignore[no-redef]
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            raise ImportError(_INSTALL_HINT)


__all__ = [
    "ZILS_MAX_CHOICE_OPTIONS",
    "ZILS_MAX_SCORE_LEVELS",
    "ZilsClassifier",
    "ZilsClassifierResponse",
]
