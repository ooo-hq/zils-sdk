# Zils + LangChain & LangGraph

Use Zils stock models (`zils-shared`), hosted Zils Primitives (`zils-approve`, `zils-clarify`, `zils-verify`, `zils-commit`), or custom LoRA adapters natively through `langchain-core>=1.8.0`'s `BaseDecisionModel`.

## Install

```bash
pip install "zils-sdk[langchain]"
export ZILS_API_KEY="..."
```

## 1. Classify Messages with Native LangSmith Tracing

```python
from langchain_core.decisions import Choice, Noul, Score
from langchain_core.messages import HumanMessage
from zils_sdk.langchain import ZilsClassifier

clf = ZilsClassifier(model="zils-shared")  # or "zils-approve" / custom adapter ID

resp = clf.invoke(
    {
        "state": [HumanMessage(content="Checkout returns HTTP 500 for every EU card.")],
        "questions": {
            "urgent": Noul(instructions="Does this require immediate escalation?"),
            "team": Choice(
                instructions="Which team should handle this ticket?",
                criteria={
                    "engineering": "Outages, 500 errors, or product bugs",
                    "billing": "Invoices or refunds",
                    "support": "General account questions",
                },
            ),
            "severity": Score(
                instructions="How severe is this incident?",
                criteria=["Minor", "Degraded", "Outage"],
            ),
        },
    }
)

print(resp.nouls["urgent"].noul)
print(resp.choices["team"].choice, resp.choices["team"].confidence)
print(resp.scores["severity"].score)
print("Billable tokens:", resp.billable_input_tokens)
```

## 2. LangGraph Conditional Edge Routing

```python
from langchain_core.decisions import Choice
from zils_sdk.langchain import ZilsClassifier

router = ZilsClassifier(model="zils-adapter-your-id")


def route_ticket(state: dict) -> str:
    resp = router.invoke(
        {
            "state": state["messages"],
            "questions": {
                "route": Choice(
                    instructions="Which workflow should handle this conversation?",
                    criteria={
                        "refund": "Refund or invoice dispute",
                        "bug": "Technical issue or error",
                        "human": "Unclear or requires human review",
                    },
                )
            },
        }
    )
    ans = resp.choices["route"]
    return ans.choice if ans.confidence >= 0.75 else "human"
```
