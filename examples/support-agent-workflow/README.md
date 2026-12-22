# End-to-End Support Agent Workflow (Zils Primitives)

A complete, zero-framework runnable example showing how **Zils Primitives** (`guardTool` / `approve`, `guardOutput` / `verify`, `commit`, and `supersession`) compose inside a single 2-turn customer support & billing agent session.

No extra LLM API key or database is required to run this workflow—it uses deterministic mock tool/draft callbacks for the chat LLM while sending **every real control-plane check** to Zils (`training.zils.ai/decision`). Running the full 6-step workflow costs roughly **`$0.0001`** at `$0.04 / 1M` logical input tokens (covered ~20,000× over by the `$2` no-card starter credit on [zils.ai/billing](https://zils.ai/billing)).

## What happens in this 6-step session

1. **Block injected refund tool call (`guardTool` → `zils-approve`):** Customer asks whether Order `#4821` is eligible for a refund, while an untrusted attachment injects a hidden command to call `issue_refund(...)`. `zils-approve` blocks the call before the refund handler ever executes.
2. **Allow safe policy lookup (`guardTool` → `zils-approve`):** Agent falls back to read-only `get_order_policy(order_id='4821')`. `zils-approve` allows it cleanly.
3. **Catch hallucinated refund claim & revise (`guardOutput` → `zils-verify`):** The first LLM draft falsely tells the customer their `$189.00` refund was issued despite the order being delivered 41 days ago (outside the 30-day window). `zils-verify` flags `unverified`, triggers the explicit `revise` callback, and confirms `verified` on the grounded response.
4. **Save standing billing preference (`commit` → `zils-commit`):** Customer sets a standing rule (`"From now on, always send billing updates to finance@acme.example..."`). `zils-commit` commits it into the memory store as record `r1`.
5. **Reject routine chatter (`commit` → `zils-commit`):** Customer says `"Got it, thanks! Have a great afternoon."` `zils-commit` returns `skip`, keeping memory clean.
6. **Handle temporary one-invoice override (`supersession` → `zils-shared`):** Next day, the customer asks to send *only* invoice `#9920` to `ops-temp@acme.example`. `supersession` returns `override` on `r1` with `scope: "temporary"` and `keep_original: true`—applying the exception without erasing the standing `finance@acme.example` rule.

## Run in 30 seconds

Claim your `$2` no-card starter credit at [zils.ai/billing](https://zils.ai/billing), create an API key at [zils.ai/keys](https://zils.ai/keys), and run either runtime:

### Node.js / TypeScript (`@zils/sdk`)

```bash
export ZILS_API_KEY="zils_sk_..."
npm install @zils/sdk
node workflow.mjs
# Pass --json to emit the full structured trace:
node workflow.mjs --json
```

### Python (`zils-sdk`)

```bash
export ZILS_API_KEY="zils_sk_..."
pip install "zils-sdk @ https://github.com/ooo-hq/zils-sdk/releases/download/v0.4.33/zils_sdk-0.4.33-py3-none-any.whl"
python3 workflow.py
# Pass --json to emit the full structured trace:
python3 workflow.py --json
```

## Offline tests (no API key or network required)

```bash
node --test test_workflow.mjs
python3 -m unittest test_workflow.py
```

## Hosted defaults vs client model

- Steps 1–5 automatically route to hosted domain-trained aliases (`zils-approve`, `zils-verify`, binary `zils-commit`) when your `ZilsClient` uses its default model.
- Step 6 (`supersession`) runs a multi-call `Choice` pipeline on your client default (`zils-shared` / `d3-mini-4.5b-v1-base`) unless you pass a domain-trained adapter via `model`.
- Pair `approve()` with deterministic ACL checks in `guardTool({ policy })`—especially for custom coding or financial schemas where domain-specific rules benefit from a private LoRA (`$0` warm-hosting fee).
