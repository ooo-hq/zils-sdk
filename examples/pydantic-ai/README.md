# Zils + Pydantic AI Recipes

Use Zils stock models (`zils-shared`), hosted primitives (`zils-approve`, `zils-verify`, `zils-commit`), or custom LoRA adapters directly through Pydantic AI's native `SystemOneModel` and `FallbackModel`.

Zils serves the System One wire contract at `https://training.zils.ai/decision/v1` with:
- up to **255 Choice options**
- up to **10 Score levels** (hard cap — always pin `decision_max_score_levels=10`)
- **no redirects** and **zero automatic retries** on paid calls

## Install

```bash
pip install "pydantic-ai>=1.0"
export ZILS_API_KEY="..."
```

## 1. Typed Decision Agent (with `zils_sdk.pydantic_ai`)

```python
from typing import Literal
from pydantic import BaseModel, Field
from pydantic_ai import Agent
from zils_sdk.pydantic_ai import zils_decision_model


class TicketRoute(BaseModel):
    team: Literal["billing", "support", "security"] = Field(
        description="Which team should handle this ticket?"
    )
    urgent: bool = Field(description="Does this ticket require immediate escalation?")


model = zils_decision_model("zils-shared")  # or your custom adapter ID
agent = Agent(model, output_type=TicketRoute)

result = agent.run_sync("I was charged twice on invoice #8841 and need a refund.")
print(result.output)
```

## 2. Confidence-Gated Fallback to a Frontier LLM

Handle confident decisions in ~200 ms at `$0.04/M` logical input tokens and defer uncertain or unfillable routes to a generative model via `FallbackModel`:

```python
from pydantic_ai import Agent
from pydantic_ai.models.fallback import FallbackModel
from zils_sdk.pydantic_ai import zils_decision_model

fast_zils = zils_decision_model(
    "zils-adapter-your-id",
    decision_boolean_threshold=0.80,
    decision_route_threshold=0.80,
)
model = FallbackModel(fast_zils, "openai:gpt-5-mini")

agent = Agent(model, output_type=TicketRoute)
result = agent.run_sync("Our SSO redirect loop started after the last deploy.")
```

## 3. Zero-Helper Recipe (Direct Pydantic AI Imports Only)

If you prefer not to import `zils_sdk.pydantic_ai`, pin `DecisionModelProfile(decision_max_score_levels=10)` explicitly:

```python
import os
import httpx
from pydantic_ai.models.system_one import SystemOneModel
from pydantic_ai.profiles.decision import DecisionModelProfile
from pydantic_ai.providers.system_one import SystemOneProvider

model = SystemOneModel(
    "zils-shared",
    provider=SystemOneProvider(
        base_url="https://training.zils.ai/decision/v1",
        api_key=os.environ["ZILS_API_KEY"],
        http_client=httpx.AsyncClient(timeout=60.0, follow_redirects=False),
    ),
    profile=DecisionModelProfile(
        decision_max_choice_options=255,
        decision_max_score_levels=10,
    ),
)
```
