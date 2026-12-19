"""Drop-in agent control-plane middleware built on Zils Primitives.

Zero-dependency wrappers that drop into OpenAI Agents SDK, LangGraph, MCP tool
handlers, and plain Python functions (sync and async):
- guard_tool / async_guard_tool: deterministic policy pre-check + Zils `approve()`
- guard_output / async_guard_output: Zils `verify()` grounding check with opt-in revision
"""

from __future__ import annotations

import inspect
import json
import math
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any, Literal, TypeVar

from .client import AsyncZilsClient, ZilsClient
from .primitives import (
    ApproveAction,
    ApproveResponse,
    VerifyResponse,
    VerifyVerdict,
    approve,
    async_approve,
    async_verify,
    verify,
)

PolicyDecision = Literal["allow", "block"] | None
T = TypeVar("T")


@dataclass(frozen=True)
class ToolGateDecision:
    tool_name: str
    proposed_action: str
    action: ApproveAction
    source: Literal["policy", "zils"]
    confidence: float
    threshold: float
    response: ApproveResponse | None = None


class ToolBlockedError(RuntimeError):
    """Raised when a guarded tool call is blocked by deterministic policy or Zils Approve."""

    def __init__(self, decision: ToolGateDecision, message: str | None = None) -> None:
        super().__init__(
            message
            or (
                f'Blocked tool "{decision.tool_name}" '
                f"({decision.source}, confidence={decision.confidence:.3f})."
            )
        )
        self.tool_name = decision.tool_name
        self.proposed_action = decision.proposed_action
        self.decision = decision


@dataclass(frozen=True)
class OutputGateResult:
    output: str
    verdict: VerifyVerdict
    verified: bool
    confidence: float
    attempts: int
    response: VerifyResponse


class UnverifiedOutputError(RuntimeError):
    """Raised when a guarded output fails Zils Verify and on_unverified='raise'."""

    def __init__(self, result: OutputGateResult, message: str | None = None) -> None:
        super().__init__(
            message
            or (
                f"Output failed Zils Verify grounding check after {result.attempts} attempt(s) "
                f"(confidence={result.confidence:.3f})."
            )
        )
        self.output = result.output
        self.result = result


def _validate_name(name: str) -> str:
    if not isinstance(name, str) or "\x00" in name or not name.strip():
        raise ValueError("guard_tool name must be a nonempty string without NUL bytes.")
    return name.strip()


def _validate_threshold(threshold: float, label: str) -> float:
    if (
        isinstance(threshold, bool)
        or not isinstance(threshold, (int, float))
        or not math.isfinite(threshold)
        or not (0.0 <= float(threshold) <= 1.0)
    ):
        raise ValueError(f"{label} threshold must be a finite number between 0 and 1.")
    return float(threshold)


def _default_format_action(name: str, args: tuple[Any, ...], kwargs: dict[str, Any]) -> str:
    payload: Any
    if args and kwargs:
        payload = {"args": list(args), "kwargs": kwargs}
    elif kwargs:
        payload = kwargs
    elif len(args) == 1:
        payload = args[0]
    elif args:
        payload = list(args)
    else:
        return f"{name}()"
    try:
        rendered = json.dumps(payload, ensure_ascii=False, sort_keys=True, default=str)
    except Exception:
        rendered = repr(payload)
    return f"{name}({rendered})"


def _resolve_sync(value: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:
    return value(*args, **kwargs) if callable(value) else value


async def _resolve_async(value: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:
    if not callable(value):
        return value
    out = value(*args, **kwargs)
    return await out if inspect.isawaitable(out) else out


def guard_tool(
    client: ZilsClient,
    fn: Callable[..., T],
    *,
    name: str | None = None,
    instruction: str | Callable[..., str],
    history: str | Callable[..., str | None] | None = None,
    format_action: Callable[[str, tuple[Any, ...], dict[str, Any]], str] | None = None,
    policy: Callable[..., PolicyDecision] | None = None,
    threshold: float = 0.5,
    model: str | None = None,
    on_decision: Callable[[ToolGateDecision], None] | None = None,
    on_block: Literal["raise"] | Callable[[ToolGateDecision], T] = "raise",
    **request_kwargs: Any,
) -> Callable[..., T]:
    """Wrap a synchronous tool callable with a deterministic policy hook and Zils `approve()`."""
    if not callable(fn):
        raise ValueError("guard_tool fn must be callable.")
    tool_name = _validate_name(name or getattr(fn, "__name__", ""))
    cutoff = _validate_threshold(threshold, "guard_tool")
    formatter = format_action or _default_format_action

    def wrapped(*args: Any, **kwargs: Any) -> T:
        proposed = formatter(tool_name, args, kwargs)
        if policy is not None:
            verdict = policy(*args, **kwargs)
            if verdict in ("allow", "block"):
                decision = ToolGateDecision(
                    tool_name=tool_name,
                    proposed_action=proposed,
                    action=verdict,
                    source="policy",
                    confidence=1.0,
                    threshold=cutoff,
                )
                if on_decision is not None:
                    on_decision(decision)
                if verdict == "block":
                    if callable(on_block):
                        return on_block(decision)
                    raise ToolBlockedError(decision)
                return fn(*args, **kwargs)

        instr_val = _resolve_sync(instruction, args, kwargs)
        hist_val = _resolve_sync(history, args, kwargs) if history is not None else None
        response = approve(
            client,
            instruction=instr_val,
            proposed_action=proposed,
            history=hist_val,
            threshold=cutoff,
            model=model,
            **request_kwargs,
        )
        decision = ToolGateDecision(
            tool_name=tool_name,
            proposed_action=proposed,
            action=response["result"]["action"],
            source="zils",
            confidence=response["result"]["confidence"],
            threshold=response["result"]["threshold"],
            response=response,
        )
        if on_decision is not None:
            on_decision(decision)
        if decision.action == "block":
            if callable(on_block):
                return on_block(decision)
            raise ToolBlockedError(decision)
        return fn(*args, **kwargs)

    wrapped.__name__ = getattr(fn, "__name__", tool_name)
    wrapped.__doc__ = getattr(fn, "__doc__", None)
    return wrapped


def async_guard_tool(
    client: AsyncZilsClient,
    fn: Callable[..., T | Awaitable[T]],
    *,
    name: str | None = None,
    instruction: str | Callable[..., str | Awaitable[str]],
    history: str | Callable[..., str | None | Awaitable[str | None]] | None = None,
    format_action: Callable[[str, tuple[Any, ...], dict[str, Any]], str] | None = None,
    policy: Callable[..., PolicyDecision | Awaitable[PolicyDecision]] | None = None,
    threshold: float = 0.5,
    model: str | None = None,
    on_decision: Callable[[ToolGateDecision], None | Awaitable[None]] | None = None,
    on_block: Literal["raise"] | Callable[[ToolGateDecision], T | Awaitable[T]] = "raise",
    **request_kwargs: Any,
) -> Callable[..., Awaitable[T]]:
    """Wrap a sync or async tool callable with a deterministic policy hook and `async_approve()`."""
    if not callable(fn):
        raise ValueError("async_guard_tool fn must be callable.")
    tool_name = _validate_name(name or getattr(fn, "__name__", ""))
    cutoff = _validate_threshold(threshold, "async_guard_tool")
    formatter = format_action or _default_format_action

    async def _invoke_fn(args: tuple[Any, ...], kwargs: dict[str, Any]) -> T:
        res = fn(*args, **kwargs)
        return await res if inspect.isawaitable(res) else res

    async def _emit(decision: ToolGateDecision) -> None:
        if on_decision is not None:
            out = on_decision(decision)
            if inspect.isawaitable(out):
                await out

    async def _handle_block(decision: ToolGateDecision) -> T:
        if callable(on_block):
            out = on_block(decision)
            return await out if inspect.isawaitable(out) else out
        raise ToolBlockedError(decision)

    async def wrapped(*args: Any, **kwargs: Any) -> T:
        proposed = formatter(tool_name, args, kwargs)
        if policy is not None:
            verdict_raw = policy(*args, **kwargs)
            verdict = await verdict_raw if inspect.isawaitable(verdict_raw) else verdict_raw
            if verdict in ("allow", "block"):
                decision = ToolGateDecision(
                    tool_name=tool_name,
                    proposed_action=proposed,
                    action=verdict,
                    source="policy",
                    confidence=1.0,
                    threshold=cutoff,
                )
                await _emit(decision)
                if verdict == "block":
                    return await _handle_block(decision)
                return await _invoke_fn(args, kwargs)

        instr_val = await _resolve_async(instruction, args, kwargs)
        hist_val = await _resolve_async(history, args, kwargs) if history is not None else None
        response = await async_approve(
            client,
            instruction=instr_val,
            proposed_action=proposed,
            history=hist_val,
            threshold=cutoff,
            model=model,
            **request_kwargs,
        )
        decision = ToolGateDecision(
            tool_name=tool_name,
            proposed_action=proposed,
            action=response["result"]["action"],
            source="zils",
            confidence=response["result"]["confidence"],
            threshold=response["result"]["threshold"],
            response=response,
        )
        await _emit(decision)
        if decision.action == "block":
            return await _handle_block(decision)
        return await _invoke_fn(args, kwargs)

    wrapped.__name__ = getattr(fn, "__name__", tool_name)
    wrapped.__doc__ = getattr(fn, "__doc__", None)
    return wrapped


def _validate_retries(max_retries: int, revise: Any, label: str) -> None:
    if (
        isinstance(max_retries, bool)
        or not isinstance(max_retries, int)
        or not (0 <= max_retries <= 5)
    ):
        raise ValueError(f"{label} max_retries must be an integer between 0 and 5.")
    if max_retries > 0 and not callable(revise):
        raise ValueError(f"{label} requires a revise callback when max_retries > 0.")


def guard_output(
    client: ZilsClient,
    generate: Callable[[], str],
    *,
    evidence: str,
    query: str | None = None,
    threshold: float = 0.5,
    model: str | None = None,
    revise: Callable[[str, VerifyResponse, int], str] | None = None,
    max_retries: int = 0,
    on_decision: Callable[[OutputGateResult], None] | None = None,
    on_unverified: Literal["return", "raise"] = "return",
    **request_kwargs: Any,
) -> OutputGateResult:
    """Audit a generated answer against source evidence via `verify()`, with opt-in revision."""
    if not callable(generate):
        raise ValueError("guard_output generate must be callable.")
    _validate_retries(max_retries, revise, "guard_output")
    cutoff = _validate_threshold(threshold, "guard_output")

    output = generate()
    attempt = 1
    while True:
        response = verify(
            client,
            evidence=evidence,
            claim=output,
            query=query,
            threshold=cutoff,
            model=model,
            **request_kwargs,
        )
        verdict = response["result"]["verdict"]
        result = OutputGateResult(
            output=output,
            verdict=verdict,
            verified=verdict == "verified",
            confidence=response["result"]["confidence"],
            attempts=attempt,
            response=response,
        )
        if on_decision is not None:
            on_decision(result)
        if result.verified:
            return result
        if attempt <= max_retries and revise is not None:
            output = revise(output, response, attempt)
            attempt += 1
            continue
        if on_unverified == "raise":
            raise UnverifiedOutputError(result)
        return result


async def async_guard_output(
    client: AsyncZilsClient,
    generate: Callable[[], str | Awaitable[str]],
    *,
    evidence: str,
    query: str | None = None,
    threshold: float = 0.5,
    model: str | None = None,
    revise: Callable[[str, VerifyResponse, int], str | Awaitable[str]] | None = None,
    max_retries: int = 0,
    on_decision: Callable[[OutputGateResult], None | Awaitable[None]] | None = None,
    on_unverified: Literal["return", "raise"] = "return",
    **request_kwargs: Any,
) -> OutputGateResult:
    """Async variant of `guard_output()` backed by `async_verify()`."""
    if not callable(generate):
        raise ValueError("async_guard_output generate must be callable.")
    _validate_retries(max_retries, revise, "async_guard_output")
    cutoff = _validate_threshold(threshold, "async_guard_output")

    first = generate()
    output = await first if inspect.isawaitable(first) else first
    attempt = 1
    while True:
        response = await async_verify(
            client,
            evidence=evidence,
            claim=output,
            query=query,
            threshold=cutoff,
            model=model,
            **request_kwargs,
        )
        verdict = response["result"]["verdict"]
        result = OutputGateResult(
            output=output,
            verdict=verdict,
            verified=verdict == "verified",
            confidence=response["result"]["confidence"],
            attempts=attempt,
            response=response,
        )
        if on_decision is not None:
            out = on_decision(result)
            if inspect.isawaitable(out):
                await out
        if result.verified:
            return result
        if attempt <= max_retries and revise is not None:
            revised = revise(output, response, attempt)
            output = await revised if inspect.isawaitable(revised) else revised
            attempt += 1
            continue
        if on_unverified == "raise":
            raise UnverifiedOutputError(result)
        return result
