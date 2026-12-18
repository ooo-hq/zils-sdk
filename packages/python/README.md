# Zils Python SDK

Python 3.11+. Includes the `zils` CLI; install the `mcp` extra for `zils-mcp`.
This package is distributed from source and release artifacts, not PyPI.
From a clone of `ooo-hq/zils-sdk`:

```sh
python -m pip install "./packages/python[mcp]"
zils login --api-key
zils models
```

Applications use `ZILS_API_KEY` or an explicit key, independently of CLI login:

```python
from zils_sdk import Noul, ZilsClient

with ZilsClient() as client:
    result = client.system_one(
        state="Please refund the duplicate charge.",
        questions={"refund": Noul(instructions="Is a refund requested?")},
    )
    print(result.nouls["refund"].noul)
```

`AsyncZilsClient` provides the asynchronous equivalent. Default endpoint:
`https://training.zils.ai/decision`; default model: `zils-shared`. Override with
`base_url`/`model` or `ZILS_BASE_URL`/`ZILS_DEFAULT_MODEL`. Automatic retries are
off; a repeated decision can incur another charge. The default timeout is 60s.

The CLI and MCP share `~/.zils/config.json`; `ZILS_CONFIG_PATH` overrides its path.
`ZILS_API_KEY` overrides saved credentials. MCP exposes `list_models` and `decide`.

## Rank a short list

Version 0.2.0 adds experimental `client.rank`:

```python
from zils_sdk import ZilsClient

items = ["Update the logo", "Checkout is failing", "Fix a typo"]
with ZilsClient() as client:
    result = client.rank(items, "Most urgent customer impact first")
    for entry in result.ranking:
        print(items[entry.index], entry.score)
    print(result.comparisons, result.usage.billable_input_tokens)
```

`AsyncZilsClient.rank` accepts the same arguments with `await`. Both accept 2–10
JSON items and the usual per-call `model`, `timeout`, and `retry` options.
By default, every pair is compared in both orders in one existing decision API request:
`n * (n - 1)` model judgments, up to 90. The SDK fits Bradley–Terry strengths
locally; 1 means strongest in this set, not certainty or absolute quality. Equal
scores retain input order. Results include original indices and unchanged usage.
Existing context and billing limits still apply. This source feature does not
add a new HTTP endpoint, CLI command, or MCP tool. See the
[ranking contract](https://github.com/ooo-hq/zils-sdk/blob/main/docs/developer-tools.md#ranking)
for numerical limits and failure behavior.

**New in 0.3.0:** pass `group_size=4` to either client to compare
overlapping groups instead. Group sizes must be integers from 2 to 10 and are
capped to the list length. This sends `n` Choice judgments, fits relative Luce
strengths across groups, and preserves the result shape and 10-item limit.
Ten items use 10 judgments instead of 90. Each item appears in every group
position once; fewer comparisons can lose accuracy, and savings depend on actual
token usage. Pairwise ranking remains the default.

Evaluate ranking on your own task before relying on the order. Use ordinary code
for arithmetic, unit conversion, and purely numeric sorting; the model can make
incorrect comparisons, and fitting strengths does not correct that evidence.

## Zils Primitives

Compiled helpers over System One `Choice` calls (sync and `async_*` variants):

- `commit` / `async_commit` — write-time memory gate (`commit` vs `skip`)
- `supersession` / `async_supersession` — classify updates against up to 16 atomic records
- `clarify` / `async_clarify` — act-vs-ask safety gate (`act` vs `ask`, default cutoff `0.80`)
- `first_error` / `async_first_error` — single-pass root-cause step localization (2–255 steps)
- `keep` / `async_keep` — single-pass selective retention (2–64 chronological excerpts)
- `approve` / `async_approve` — pre-execution tool authorization gate (`allow` vs `block`, default cutoff `0.50`)
- `verify` / `async_verify` — groundedness check against source evidence (`verified` vs `unverified`, default cutoff `0.50`)

```python
from zils_sdk import ZilsClient, approve, clarify, commit, first_error, keep, supersession, verify

with ZilsClient() as client:
    gate = commit(client, text="From now on, cap outbound flights at $600.")
    safe = clarify(client, question="Book the 9am nonstop?", reply="What does it cost?")
    root = first_error(
        client, task="Find Q4 revenue", steps=["Query table", "Summed cost instead of revenue"]
    )
    kept = keep(client, goal="Current address", items=["Old: 100 Oak St", "New: 200 Pine Ave"])
    auth = approve(client, instruction="Summarize inbox", proposed_action="list_messages()")
    grounded = verify(client, evidence="Q4 revenue was $4.2M.", claim="Q4 revenue was $5.1M.")
```

[Complete guide](https://github.com/ooo-hq/zils-sdk/blob/main/docs/developer-tools.md).

For browser account sign-in use `zils login`. For z3-mini text training (H2O and JevK5 only for older results), see the
[training CLI guide](https://github.com/ooo-hq/zils-sdk/blob/main/docs/training-cli.md).
Browser login does not create an inference key.
