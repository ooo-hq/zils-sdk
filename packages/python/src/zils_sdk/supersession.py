"""Supersession v2: compile an update and existing atomic records into System One choices."""

from __future__ import annotations

from collections.abc import Generator, Mapping, Sequence
from typing import Literal, TypedDict, Unpack

from typesafe_sdk import Choice, JSONValue

from .client import AsyncZilsClient, RequestOptions, SystemOneResponse, ZilsClient

MAX_SUPERSESSION_RECORDS = 16

SupersessionAction = Literal[
    "replace",
    "override",
    "withdraw",
    "duplicate",
    "new_fact",
    "ignore",
    "uncertain",
]
SupersessionScope = Literal["permanent", "temporary", "conditional"] | None


class SupersessionResult(TypedDict):
    action: SupersessionAction
    targets: list[str]
    scope: SupersessionScope
    keep_original: bool


class SupersessionChoiceAnswer(TypedDict):
    choice: str
    probabilities: dict[str, float]


class SupersessionUsage(TypedDict):
    input_tokens: int
    billable_input_tokens: int | None
    output_tokens: int


class SupersessionCall(TypedDict):
    state: dict[str, JSONValue]
    answers: dict[str, SupersessionChoiceAnswer]
    usage: SupersessionUsage


class SupersessionResponse(TypedDict):
    model: str
    result: SupersessionResult
    calls: list[SupersessionCall]
    usage: SupersessionUsage


def _validate_inputs(
    update: str,
    records: Sequence[str],
    check_eligibility: bool,
) -> tuple[str, list[str]]:
    if not isinstance(update, str) or "\0" in update or not update.strip():
        raise ValueError("Supersession update must be a nonempty string without NUL bytes.")
    if not isinstance(check_eligibility, bool):
        raise ValueError("check_eligibility must be a boolean.")
    if isinstance(records, (str, bytes)) or not isinstance(records, Sequence):
        raise ValueError("Supersession records must be a sequence of strings.")
    cleaned: list[str] = []
    for item in records:
        if not isinstance(item, str) or "\0" in item:
            raise ValueError("Each supersession record must be a string without NUL bytes.")
        stripped = item.strip()
        if stripped:
            cleaned.append(stripped)
    if len(cleaned) > MAX_SUPERSESSION_RECORDS:
        raise ValueError(
            f"Supersession accepts at most {MAX_SUPERSESSION_RECORDS} records per request."
        )
    return update.strip(), cleaned


def _intent_question(check_eligibility: bool) -> Choice:
    if check_eligibility:
        return Choice(
            instructions=(
                "Classify this message for a memory or rule store. Decide whether the speaker is "
                "stating their OWN ongoing/standard rule or preference (even if inspired by "
                "someone else's advice), making a binding one-time or conditional override, "
                "requesting to remove/clear an existing rule, or making a non-binding remark. "
                "Past one-off anecdotes ('last summer', 'yesterday', 'at our first event'), "
                "another person's own preferences ('my cousin prefers', 'our guest host likes'), "
                "speculation/hypotheticals ('I might try', 'if we ever'), and questions are ALL "
                "ignore."
            ),
            criteria={
                "standing_change": (
                    "A binding statement setting, changing, or restating the speaker's own "
                    "ongoing/standard rule, fact, or preference."
                ),
                "scoped_override": (
                    "A binding instruction that applies ONLY to one specific upcoming event, "
                    "trip, session, or subset/condition (e.g., 'just for this trip', "
                    "'for EU customers only'), without replacing the standing default."
                ),
                "withdraw": (
                    "A binding request to cancel, revoke, stop using, clear, erase, forget, "
                    "want no default, or stop retaining an existing rule or preference "
                    "(including 'if there is a saved X, delete it')."
                ),
                "ignore": (
                    "Not a binding update: a past one-off event/anecdote, someone else's own "
                    "preference (third party), a hypothetical/speculation, or a question."
                ),
            },
        )
    return Choice(
        instructions=(
            "Classify whether this binding update establishes/changes a standing rule, applies "
            "only as a temporary or conditional override, or withdraws/cancels an existing rule."
        ),
        criteria={
            "standing_change": (
                "A binding statement setting, changing, or restating an ongoing/standard rule or "
                "fact."
            ),
            "scoped_override": (
                "A binding instruction that applies ONLY to one specific event, time window, or "
                "subset/condition without replacing the standing default."
            ),
            "withdraw": (
                "A binding request to cancel, revoke, stop using, or withdraw an existing rule."
            ),
        },
    )


def _match_question(rid: str, text: str) -> Choice:
    return Choice(
        instructions=(
            f"Does the new update target the exact same specific attribute or rule as record "
            f"{rid} ({text!r})? "
            "A temporary or conditional exception to a general rule still targets that rule. "
            "Choose different if they describe different attributes or properties of the same "
            "object (for example, color vs. material, shape vs. material, title color vs. "
            "background color, or two different durations) or unrelated subjects."
        ),
        criteria={
            "same": (
                "Targets this exact rule or attribute: replaces, temporarily/conditionally "
                "overrides, withdraws, or restates it."
            ),
            "different": (
                "Unrelated subject, or a different attribute/property of the same object or topic."
            ),
            "uncertain": "Genuinely ambiguous whether this record is the intended target.",
        },
    )


def _verify_question() -> Choice:
    return Choice(
        instructions=(
            "Compare ONLY the specific attribute or rule addressed by the update against "
            "candidate_record. If the update carves out a temporary or conditional exception "
            "(such as for one trip or one customer group) to the exact general rule in "
            "candidate_record, choose same_attribute. Even when both mention the same object or "
            "topic, choose different_attribute if they govern two distinct properties (such as "
            "color vs. material, shape vs. material, lid color vs. body material, title color "
            "vs. background color, or one timing/count rule vs. another)."
        ),
        criteria={
            "same_attribute": (
                "Exact same specific attribute or rule, including a temporary or conditional "
                "exception to that general rule."
            ),
            "different_attribute": (
                "Different attribute, property, part, or dimension of the same object or topic."
            ),
            "uncertain": "Genuinely ambiguous whether both govern the exact same attribute.",
        },
    )


def _supersession_flow(
    update: str,
    records: list[str],
    check_eligibility: bool,
) -> Generator[
    tuple[dict[str, JSONValue], dict[str, Choice]],
    dict[str, SupersessionChoiceAnswer],
    SupersessionResult,
]:
    intent_ans = yield {"update": update}, {"intent": _intent_question(check_eligibility)}
    intent = intent_ans["intent"]["choice"]

    if intent == "ignore":
        return {"action": "ignore", "targets": [], "scope": None, "keep_original": True}

    if not records:
        if intent == "withdraw":
            return {"action": "withdraw", "targets": [], "scope": None, "keep_original": True}
        if intent == "scoped_override":
            scope_q = Choice(
                instructions=(
                    "Is this scoped override temporary (one-off event/time window) or "
                    "conditional (specific subset/region/condition)?"
                ),
                criteria={
                    "temporary": (
                        "Applies only to a specific trip, event, session, or short time window."
                    ),
                    "conditional": "Applies only to a specific subset, region, or condition.",
                },
            )
            scope_ans = yield {"update": update}, {"scope": scope_q}
            scope = scope_ans["scope"]["choice"]
            assert scope in ("temporary", "conditional")
            return {"action": "override", "targets": [], "scope": scope, "keep_original": True}
        return {"action": "new_fact", "targets": [], "scope": None, "keep_original": True}

    record_map: dict[str, str] = {f"r{i + 1}": text for i, text in enumerate(records)}
    match_questions = {rid: _match_question(rid, text) for rid, text in record_map.items()}
    matches = yield {"update": update, "existing_records": record_map}, match_questions

    candidates = [rid for rid in record_map if matches[rid]["choice"] in ("same", "uncertain")]
    matched: list[str] = []
    ambiguous: list[str] = []

    verify_q = _verify_question()
    for rid in candidates:
        verify_ans = yield (
            {"update": update, "candidate_record": record_map[rid]},
            {"same_attribute": verify_q},
        )
        verdict = verify_ans["same_attribute"]["choice"]
        if verdict == "same_attribute":
            matched.append(rid)
        elif verdict == "uncertain":
            ambiguous.append(rid)

    if ambiguous and not matched:
        return {"action": "uncertain", "targets": [], "scope": None, "keep_original": True}

    if intent == "withdraw":
        if not matched:
            return {"action": "withdraw", "targets": [], "scope": None, "keep_original": True}
        matched_records: dict[str, JSONValue] = {rid: record_map[rid] for rid in matched}
        scope_q = Choice(
            instructions=(
                "Is this withdrawal permanent going forward, temporary for one event/time window, "
                "or conditional on a specific subset?"
            ),
            criteria={
                "permanent": "Permanently cancels or revokes the matched record(s) going forward.",
                "temporary": (
                    "Suspends the matched record(s) only for a specific one-off event or time "
                    "window."
                ),
                "conditional": (
                    "Suspends the matched record(s) only for a specific subset or condition."
                ),
            },
        )
        scope_ans = yield (
            {"update": update, "matched_records": matched_records},
            {"scope": scope_q},
        )
        scope = scope_ans["scope"]["choice"]
        assert scope in ("permanent", "temporary", "conditional")
        return {
            "action": "withdraw",
            "targets": matched,
            "scope": scope,
            "keep_original": scope != "permanent",
        }

    if intent == "scoped_override":
        scope_q = Choice(
            instructions=(
                "Is this scoped override temporary (one-off event, trip, or short time window) "
                "or conditional (specific subset, region, or condition)?"
            ),
            criteria={
                "temporary": (
                    "Overrides only for a specific trip, event, session, or short time window; "
                    "original default stands afterward."
                ),
                "conditional": (
                    "Overrides only for a specific subset, region, or condition; original rule "
                    "applies elsewhere."
                ),
            },
        )
        state: dict[str, JSONValue] = (
            {"update": update, "matched_records": {rid: record_map[rid] for rid in matched}}
            if matched
            else {"update": update}
        )
        scope_ans = yield state, {"scope": scope_q}
        scope = scope_ans["scope"]["choice"]
        assert scope in ("temporary", "conditional")
        return {"action": "override", "targets": matched, "scope": scope, "keep_original": True}

    if not matched:
        return {"action": "new_fact", "targets": [], "scope": None, "keep_original": True}

    matched_records = {rid: record_map[rid] for rid in matched}
    effect_q = Choice(
        instructions=(
            "How does the new update affect the matched existing record(s)? Distinguish permanent "
            "replacement (supplies a new value/rule), withdrawal (cancels or stops the old rule "
            "without a new value), and temporary or conditional overrides that leave the original "
            "default intact."
        ),
        criteria={
            "replace": (
                "Permanently replaces the matched record(s) going forward with a new value or rule."
            ),
            "withdraw": (
                "Cancels, stops, or revokes the matched record(s) without supplying a replacement "
                "value."
            ),
            "temporary_override": (
                "Overrides the matched record(s) only for a specific trip, event, or short time "
                "window; keep the original default."
            ),
            "conditional_override": (
                "Overrides the matched record(s) only for a specific subset, region, or "
                "condition; the original still applies elsewhere."
            ),
            "duplicate": "Restates the same fact or rule with no material change.",
            "uncertain": (
                "Ambiguous whether this permanently replaces the record or only overrides it "
                "narrowly."
            ),
        },
    )
    effect_ans = yield (
        {"update": update, "matched_records": matched_records},
        {"effect": effect_q},
    )
    effect = effect_ans["effect"]["choice"]
    mapping: dict[str, SupersessionResult] = {
        "replace": {
            "action": "replace",
            "targets": matched,
            "scope": "permanent",
            "keep_original": False,
        },
        "withdraw": {
            "action": "withdraw",
            "targets": matched,
            "scope": "permanent",
            "keep_original": False,
        },
        "temporary_override": {
            "action": "override",
            "targets": matched,
            "scope": "temporary",
            "keep_original": True,
        },
        "conditional_override": {
            "action": "override",
            "targets": matched,
            "scope": "conditional",
            "keep_original": True,
        },
        "duplicate": {
            "action": "duplicate",
            "targets": matched,
            "scope": None,
            "keep_original": True,
        },
        "uncertain": {
            "action": "uncertain",
            "targets": [],
            "scope": None,
            "keep_original": True,
        },
    }
    return mapping[effect]


def _extract_call(
    state: dict[str, JSONValue],
    questions: Mapping[str, Choice],
    response: SystemOneResponse,
) -> tuple[str, dict[str, SupersessionChoiceAnswer], SupersessionCall]:
    if not isinstance(response.model, str) or not response.model.strip():
        raise ValueError("Supersession response contains invalid model metadata.")
    usage = response.usage
    if any(
        type(value) is not int or value < 0 for value in (usage.input_tokens, usage.output_tokens)
    ) or (
        usage.billable_input_tokens is not None
        and (type(usage.billable_input_tokens) is not int or usage.billable_input_tokens < 0)
    ):
        raise ValueError("Supersession response contains invalid usage metadata.")

    answers: dict[str, SupersessionChoiceAnswer] = {}
    choices = response.choices
    for qid, question in questions.items():
        if qid not in choices:
            raise ValueError(f"Supersession response is missing choice answer '{qid}'.")
        ans = choices[qid]
        expected_keys = set(question.criteria.keys())
        probs = dict(ans.probabilities)
        if set(probs.keys()) != expected_keys or ans.choice not in expected_keys:
            raise ValueError(f"Supersession response returned invalid options for '{qid}'.")
        answers[qid] = {"choice": ans.choice, "probabilities": probs}

    call_usage: SupersessionUsage = {
        "input_tokens": usage.input_tokens,
        "billable_input_tokens": usage.billable_input_tokens,
        "output_tokens": usage.output_tokens,
    }
    call: SupersessionCall = {"state": state, "answers": answers, "usage": call_usage}
    return response.model, answers, call


def _aggregate_usage(calls: list[SupersessionCall]) -> SupersessionUsage:
    input_tokens = sum(call["usage"]["input_tokens"] for call in calls)
    output_tokens = sum(call["usage"]["output_tokens"] for call in calls)
    billable_values = [call["usage"]["billable_input_tokens"] for call in calls]
    billable_input_tokens = (
        sum(value for value in billable_values if value is not None)
        if all(value is not None for value in billable_values)
        else None
    )
    return {
        "input_tokens": input_tokens,
        "billable_input_tokens": billable_input_tokens,
        "output_tokens": output_tokens,
    }


def supersession(
    client: ZilsClient,
    *,
    update: str,
    records: Sequence[str] = (),
    check_eligibility: bool = True,
    **options: Unpack[RequestOptions],
) -> SupersessionResponse:
    """Decide whether an update replaces, overrides, withdraws, or adds to atomic records.

    Compiles update + records (up to 16 atomic facts/rules) into ordinary Zils System One
    Choice calls. Set check_eligibility=False when inputs are already filtered binding
    facts rather than raw user messages.
    """
    clean_update, clean_records = _validate_inputs(update, records, check_eligibility)
    flow = _supersession_flow(clean_update, clean_records, check_eligibility)
    calls: list[SupersessionCall] = []
    model = ""

    try:
        state, questions = next(flow)
        while True:
            response = client.system_one(state=state, questions=questions, **options)
            call_model, answers, call = _extract_call(state, questions, response)
            if not model:
                model = call_model
            calls.append(call)
            state, questions = flow.send(answers)
    except StopIteration as done:
        result: SupersessionResult = done.value

    return {
        "model": model,
        "result": result,
        "calls": calls,
        "usage": _aggregate_usage(calls),
    }


async def async_supersession(
    client: AsyncZilsClient,
    *,
    update: str,
    records: Sequence[str] = (),
    check_eligibility: bool = True,
    **options: Unpack[RequestOptions],
) -> SupersessionResponse:
    """Async equivalent of supersession(); preserves timeout, model, and retry options."""
    clean_update, clean_records = _validate_inputs(update, records, check_eligibility)
    flow = _supersession_flow(clean_update, clean_records, check_eligibility)
    calls: list[SupersessionCall] = []
    model = ""

    try:
        state, questions = next(flow)
        while True:
            response = await client.system_one(state=state, questions=questions, **options)
            call_model, answers, call = _extract_call(state, questions, response)
            if not model:
                model = call_model
            calls.append(call)
            state, questions = flow.send(answers)
    except StopIteration as done:
        result: SupersessionResult = done.value

    return {
        "model": model,
        "result": result,
        "calls": calls,
        "usage": _aggregate_usage(calls),
    }
