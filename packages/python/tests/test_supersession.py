import asyncio
import unittest
from types import SimpleNamespace

from zils_sdk import (
    MAX_SUPERSESSION_RECORDS,
    Usage,
    async_supersession,
    supersession,
)


def _choice_answer(choice: str, criteria: dict[str, str]):
    probs = {key: (0.9 if key == choice else 0.1 / max(1, len(criteria) - 1)) for key in criteria}
    if len(criteria) == 1:
        probs = {choice: 1.0}
    return SimpleNamespace(
        type="choice", choice=choice, probabilities=probs, confidence=probs[choice]
    )


class _FakeClient:
    def __init__(self, handler, *, model: str = "zils-shared", include_billable: bool = True):
        self.handler = handler
        self.model = model
        self.include_billable = include_billable
        self.calls: list[tuple[dict, dict, dict]] = []

    def system_one(self, state, questions, **options):
        self.calls.append((state, questions, options))
        selected = self.handler(len(self.calls) - 1, state, questions)
        choices = {qid: _choice_answer(selected[qid], q.criteria) for qid, q in questions.items()}
        usage = Usage(
            input_tokens=100,
            output_tokens=1,
            billable_input_tokens=120 if self.include_billable else None,
        )
        return SimpleNamespace(model=self.model, choices=choices, answers=choices, usage=usage)


class _FakeAsyncClient(_FakeClient):
    async def system_one(self, state, questions, **options):
        return super().system_one(state, questions, **options)


class SupersessionTests(unittest.TestCase):
    def test_temporary_override_keeps_original(self):
        def handler(idx, state, questions):
            if idx == 0:
                return {"intent": "scoped_override"}
            if idx == 1:
                return {"r1": "same", "r2": "different", "r3": "different"}
            if idx == 2:
                self.assertEqual(state["candidate_record"], "User prefers window seats on flights.")
                return {"same_attribute": "same_attribute"}
            return {"scope": "temporary"}

        client = _FakeClient(handler)
        out = supersession(
            client,
            update="Just for this Austin trip, book me an aisle seat instead.",
            records=[
                "User prefers window seats on flights.",
                "User prefers vegetarian meals on flights.",
                "User flies Delta when available.",
            ],
        )
        self.assertEqual(
            out["result"],
            {
                "action": "override",
                "targets": ["r1"],
                "scope": "temporary",
                "keep_original": True,
            },
        )
        self.assertEqual(out["model"], "zils-shared")
        self.assertEqual(len(out["calls"]), 4)
        self.assertEqual(
            out["usage"],
            {"input_tokens": 400, "billable_input_tokens": 480, "output_tokens": 4},
        )

    def test_permanent_replace_and_pairwise_collision_rejection(self):
        def handler(idx, state, questions):
            if idx == 0:
                return {"intent": "standing_change"}
            if idx == 1:
                # Candidate r1 (wrong attribute) and r2 (true target) both flagged in scan
                return {"r1": "same", "r2": "same"}
            if idx == 2:
                return {"same_attribute": "different_attribute"}
            if idx == 3:
                return {"same_attribute": "same_attribute"}
            return {"effect": "replace"}

        client = _FakeClient(handler)
        out = supersession(
            client,
            update="Switch the primary button color to forest green.",
            records=[
                "Primary button shape is pill-rounded.",
                "Primary button color is navy blue.",
            ],
            model="zils-adapter-custom",
            timeout=15,
        )
        self.assertEqual(
            out["result"],
            {
                "action": "replace",
                "targets": ["r2"],
                "scope": "permanent",
                "keep_original": False,
            },
        )
        for _, _, opts in client.calls:
            self.assertEqual(opts, {"model": "zils-adapter-custom", "timeout": 15})

    def test_duplicate_withdrawal_catches_all_copies(self):
        def handler(idx, state, questions):
            if idx == 0:
                return {"intent": "withdraw"}
            if idx == 1:
                return {"r1": "same", "r2": "same", "r3": "different"}
            if idx in (2, 3):
                return {"same_attribute": "same_attribute"}
            return {"scope": "permanent"}

        client = _FakeClient(handler)
        out = supersession(
            client,
            update="Stop sending the Friday digest email.",
            records=[
                "Send Friday digest email at 4pm.",
                "Weekly Friday digest email is enabled.",
                "Send Monday standup summary at 9am.",
            ],
        )
        self.assertEqual(
            out["result"],
            {
                "action": "withdraw",
                "targets": ["r1", "r2"],
                "scope": "permanent",
                "keep_original": False,
            },
        )

    def test_blank_records_preserve_input_positions(self):
        def handler(idx, state, questions):
            if idx == 0:
                return {"intent": "withdraw"}
            if idx == 1:
                self.assertEqual(state["existing_records"], {"r2": "A", "r4": "B"})
                return {"r2": "different", "r4": "same"}
            if idx == 2:
                return {"same_attribute": "same_attribute"}
            return {"scope": "permanent"}

        records = ["", " A ", " \t", "B"]
        out = supersession(_FakeClient(handler), update="Forget B.", records=records)
        self.assertEqual(out["result"]["targets"], ["r4"])
        async_out = asyncio.run(
            async_supersession(_FakeAsyncClient(handler), update="Forget B.", records=records)
        )
        self.assertEqual(async_out["result"], out["result"])

    def test_temporary_withdrawal_preserves_original(self):
        def handler(idx, state, questions):
            if idx == 0:
                return {"intent": "withdraw"}
            if idx == 1:
                return {"r1": "same"}
            if idx == 2:
                return {"same_attribute": "same_attribute"}
            return {"scope": "temporary"}

        out = supersession(
            _FakeClient(handler),
            update="Skip the daily alert while I am on vacation this week.",
            records=["Send daily metrics alert at 8am."],
        )
        self.assertEqual(
            out["result"],
            {
                "action": "withdraw",
                "targets": ["r1"],
                "scope": "temporary",
                "keep_original": True,
            },
        )

    def test_standing_change_routed_withdrawal(self):
        def handler(idx, state, questions):
            if idx == 0:
                return {"intent": "standing_change"}
            if idx == 1:
                return {"r1": "same"}
            if idx == 2:
                return {"same_attribute": "same_attribute"}
            return {"effect": "withdraw"}

        out = supersession(
            _FakeClient(handler),
            update="No more SMS alerts going forward.",
            records=["Send SMS alerts for failed deploys."],
        )
        self.assertEqual(
            out["result"],
            {
                "action": "withdraw",
                "targets": ["r1"],
                "scope": "permanent",
                "keep_original": False,
            },
        )

    def test_ignore_short_circuits_in_one_call(self):
        client = _FakeClient(lambda idx, state, questions: {"intent": "ignore"})
        out = supersession(
            client,
            update="Last summer I flew business class once.",
            records=["User flies economy class."],
        )
        self.assertEqual(
            out["result"],
            {"action": "ignore", "targets": [], "scope": None, "keep_original": True},
        )
        self.assertEqual(len(out["calls"]), 1)

    def test_check_eligibility_false_omits_ignore_option(self):
        seen_criteria: list[set[str]] = []

        def handler(idx, state, questions):
            if idx == 0:
                seen_criteria.append(set(questions["intent"].criteria.keys()))
                return {"intent": "standing_change"}
            if idx == 1:
                return {"r1": "different"}
            raise AssertionError("Unexpected call")

        out = supersession(
            _FakeClient(handler),
            update="Ada Lovelace was born in London.",
            records=["Ada Lovelace wrote notes on the Analytical Engine."],
            check_eligibility=False,
        )
        self.assertEqual(seen_criteria, [{"standing_change", "scoped_override", "withdraw"}])
        self.assertEqual(
            out["result"],
            {"action": "new_fact", "targets": [], "scope": None, "keep_original": True},
        )

    def test_empty_records_paths(self):
        out_new = supersession(
            _FakeClient(lambda i, s, q: {"intent": "standing_change"}),
            update="User prefers dark mode.",
            records=[],
        )
        self.assertEqual(out_new["result"]["action"], "new_fact")

        out_withdraw = supersession(
            _FakeClient(lambda i, s, q: {"intent": "withdraw"}),
            update="Delete my saved seat preference.",
            records=[],
        )
        self.assertEqual(
            out_withdraw["result"],
            {"action": "withdraw", "targets": [], "scope": None, "keep_original": True},
        )

        out_override = supersession(
            _FakeClient(
                lambda i, s, q: (
                    {"intent": "scoped_override"} if i == 0 else {"scope": "conditional"}
                )
            ),
            update="Use German for Swiss-German customers.",
            records=[],
        )
        self.assertEqual(
            out_override["result"],
            {"action": "override", "targets": [], "scope": "conditional", "keep_original": True},
        )

    def test_duplicate_and_uncertain_paths(self):
        dup = supersession(
            _FakeClient(
                lambda i, s, q: (
                    {"intent": "standing_change"}
                    if i == 0
                    else {"r1": "same"}
                    if i == 1
                    else {"same_attribute": "same_attribute"}
                    if i == 2
                    else {"effect": "duplicate"}
                )
            ),
            update="Keep using dark mode.",
            records=["Use dark mode."],
        )
        self.assertEqual(
            dup["result"],
            {"action": "duplicate", "targets": ["r1"], "scope": None, "keep_original": True},
        )

        amb = supersession(
            _FakeClient(
                lambda i, s, q: (
                    {"intent": "standing_change"}
                    if i == 0
                    else {"r1": "uncertain"}
                    if i == 1
                    else {"same_attribute": "uncertain"}
                )
            ),
            update="Change the theme.",
            records=["Set sidebar color to gray."],
        )
        self.assertEqual(
            amb["result"],
            {"action": "uncertain", "targets": [], "scope": None, "keep_original": True},
        )

    def test_missing_billable_tokens_stays_none(self):
        client = _FakeClient(lambda i, s, q: {"intent": "ignore"}, include_billable=False)
        out = supersession(client, update="Maybe later.", records=[])
        self.assertIsNone(out["usage"]["billable_input_tokens"])
        self.assertEqual(out["usage"]["input_tokens"], 100)

    def test_async_supersession_matches_sync(self):
        def handler(idx, state, questions):
            if idx == 0:
                return {"intent": "standing_change"}
            if idx == 1:
                return {"r1": "same"}
            if idx == 2:
                return {"same_attribute": "same_attribute"}
            return {"effect": "conditional_override"}

        out = asyncio.run(
            async_supersession(
                _FakeAsyncClient(handler),
                update="For EU customers, keep invoice retention at 7 years.",
                records=["Keep invoice retention at 5 years."],
            )
        )
        self.assertEqual(
            out["result"],
            {
                "action": "override",
                "targets": ["r1"],
                "scope": "conditional",
                "keep_original": True,
            },
        )

    def test_input_validation(self):
        client = _FakeClient(lambda i, s, q: {"intent": "ignore"})
        with self.assertRaises(ValueError):
            supersession(client, update="   ", records=[])
        with self.assertRaises(ValueError):
            supersession(client, update="bad\0update", records=[])
        with self.assertRaises(ValueError):
            supersession(client, update="ok", records="not-a-list")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            supersession(client, update="ok", records=["bad\0record"])
        with self.assertRaises(ValueError):
            supersession(
                client,
                update="ok",
                records=[f"fact {i}" for i in range(MAX_SUPERSESSION_RECORDS + 1)],
            )
        with self.assertRaises(ValueError):
            supersession(client, update="ok", records=[], check_eligibility="yes")  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
