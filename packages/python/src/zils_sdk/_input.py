"""Shared request checks for CLI and MCP; the API enforces its full contract."""

import json


def parse_json(text: str):
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError("Duplicate JSON key.")
            result[key] = value
        return result

    def constant(_):
        raise ValueError("Non-finite JSON number.")

    try:
        return json.loads(text, object_pairs_hook=pairs, parse_constant=constant)
    except (ValueError, RecursionError):
        raise ValueError("Input must be valid JSON with unique keys and finite numbers.") from None


def check_single_answer(question) -> None:
    if question.get("type") == "multi_choice" or (
        question.get("type") == "choice" and question.get("multiple", False) is not False
    ):
        raise ValueError("Choice cannot answer multi-select. Use one Noul per independent label.")


def check_request(state, questions) -> None:
    if not isinstance(state, (str, dict, list)):
        raise ValueError("State must be text, a JSON object, or an array.")
    if not isinstance(questions, dict) or not questions:
        raise ValueError("Questions must be a nonempty object keyed by question name.")
    for name, question in questions.items():
        if not isinstance(name, str) or not name or not isinstance(question, dict):
            raise ValueError("Each named question must be an object.")
        check_single_answer(question)
        fields = {"type", "instructions", "criteria"}
        if question.get("type") == "choice":
            fields.add("multiple")
        if set(question) - fields:
            raise ValueError(
                "A question has unsupported fields; use type, instructions, and criteria."
            )
        if question.get("type") not in ("noul", "choice", "score"):
            raise ValueError("Question type must be noul, choice, or score.")


def error_message(error: Exception) -> str:
    from typesafe_sdk import TypeSafeAPIError, TypeSafeError

    if isinstance(error, TypeSafeAPIError):
        guidance = {
            401: "Check your API key with zils login --api-key.",
            402: "Check your Zils credit balance.",
            403: "This account cannot access the requested resource.",
            404: "Check the model name with zils models.",
            422: "Check the state, questions, and model against the Zils API contract.",
            429: "Wait before trying again.",
        }.get(error.status, "Check the service before trying again.")
        body = error.body if isinstance(error.body, dict) else {}
        detail = body.get("error") if isinstance(body.get("error"), dict) else {}
        said = detail.get("message")
        said = f" The service said: {said}" if isinstance(said, str) and len(said) < 300 else ""
        return (
            f"Zils API returned HTTP {error.status}.{said} {guidance} No automatic retry was made."
        )
    if isinstance(error, TypeSafeError):
        return "The Zils request could not complete. Check the connection and request; a retry may incur another charge."
    if isinstance(error, OSError):
        return "Could not read or write the requested file. Check its path and permissions."
    return str(error)
