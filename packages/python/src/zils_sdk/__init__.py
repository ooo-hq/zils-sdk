"""Zils decision clients and compatible typed question helpers."""

from typesafe_sdk import (
    Answer,
    Choice,
    ChoiceAnswer,
    JSONContent,
    JSONValue,
    ListModelsResponse,
    ModelMetadata,
    Noul,
    NoulAnswer,
    Question,
    Questions,
    RetryPolicy,
    Score,
    ScoreAnswer,
    TypeSafeAPIError as APIError,
    TypeSafeError as ZilsError,
)

from ._ranking import RankedItem
from .client import AsyncZilsClient, RankResult, SystemOneResponse, Usage, ZilsClient
from .fit import record
from .supersession import (
    MAX_SUPERSESSION_RECORDS,
    SupersessionAction,
    SupersessionCall,
    SupersessionChoiceAnswer,
    SupersessionResponse,
    SupersessionResult,
    SupersessionScope,
    SupersessionUsage,
    async_supersession,
    supersession,
)

__version__ = "0.4.29"
__all__ = [
    "APIError",
    "Answer",
    "AsyncZilsClient",
    "Choice",
    "ChoiceAnswer",
    "JSONContent",
    "JSONValue",
    "ListModelsResponse",
    "MAX_SUPERSESSION_RECORDS",
    "ModelMetadata",
    "Noul",
    "NoulAnswer",
    "Question",
    "Questions",
    "RankedItem",
    "RankResult",
    "RetryPolicy",
    "Score",
    "ScoreAnswer",
    "SupersessionAction",
    "SupersessionCall",
    "SupersessionChoiceAnswer",
    "SupersessionResponse",
    "SupersessionResult",
    "SupersessionScope",
    "SupersessionUsage",
    "SystemOneResponse",
    "Usage",
    "ZilsClient",
    "ZilsError",
    "async_supersession",
    "record",
    "supersession",
]
