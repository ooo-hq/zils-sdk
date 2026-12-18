# Zils TypeScript SDK

Node.js 20+. Typed decisions using the existing Zils API and TypeSafe-compatible
questions. Install it in your application:

```sh
npm install @zils/sdk
```

Set the server's `ZILS_API_KEY`, then use either ESM `import` or CommonJS `require`:

```ts
import { ZilsClient, choice } from '@zils/sdk';

const client = new ZilsClient();
const result = await client.systemOne({
  state: 'Please refund the duplicate charge.',
  questions: {
    team: choice('Which team?', { billing: 'Payments', support: 'Product help' }),
  },
});
console.log(result.answers.team.choice);
console.log(result.usage.billable_input_tokens);
```

Explicit `apiKey`, `baseURL`, and `defaultModel` override `ZILS_API_KEY`,
`ZILS_BASE_URL`, and `ZILS_DEFAULT_MODEL`. Defaults are
`https://training.zils.ai/decision` and `zils-shared`. Timeout is 60,000ms and
automatic retries are off; a repeated decision can incur another charge.
Browser use is disabled to avoid exposing API keys. CLI login files are not read.

`client.models.list()` returns model cards. `noul`, `choice`, and `score` preserve
question-specific answer types. `usage.input_tokens` counts model resources;
optional `usage.billable_input_tokens` is Zils's logical billing count.

## Rank a short list

Version 0.2.0 adds experimental `client.rank`. Install with `npm install @zils/sdk`:

```ts
import { ZilsClient } from '@zils/sdk';

const client = new ZilsClient();
const items = ['Update the logo', 'Checkout is failing', 'Fix a typo'];
const result = await client.rank({ items, instructions: 'Most urgent customer impact first' });
for (const entry of result.ranking) {
  console.log(items[entry.index], entry.score);
}
console.log(result.comparisons, result.usage.billable_input_tokens);
```

Accepts 2–10 JSON items. By default, one existing decision API request compares every pair in
both orders: `n * (n - 1)` model judgments, up to 90. It fits Bradley–Terry strengths
locally and returns original indices, relative scores, the actual model, and
unmodified usage. A score of 1 means strongest in this set, not certainty or
absolute quality. Equal scores retain input order. This is an SDK helper, not a
new model or HTTP endpoint. Existing context, timeout, billing, and retry rules
apply; one HTTP request does not mean one model evaluation. See the
[ranking contract](https://github.com/ooo-hq/zils-sdk/blob/main/docs/developer-tools.md#ranking)
for numerical limits, failure behavior, and examples.

**New in 0.4.0:** `record(question, fn)` logs a decision function's inputs and
answers for `zils fit run`, which measures how much of that traffic Zils can take.
See [zils fit](https://github.com/ooo-hq/zils-sdk/blob/main/docs/fit.md).

**New in 0.3.0:** add `groupSize: 4` to the rank request to compare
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

Compiled helpers over System One `Choice` calls:

- `commit` — write-time memory gate (`commit` vs `skip`)
- `supersession` — classify updates against up to 16 atomic records
- `clarify` — act-vs-ask safety gate (`act` vs `ask`, default cutoff `0.80`)
- `firstError` — single-pass root-cause step localization (2–255 steps)
- `keep` — single-pass selective retention (2–64 chronological excerpts)
- `approve` — pre-execution tool authorization gate (`allow` vs `block`, default cutoff `0.50`)
- `verify` — groundedness check against source evidence (`verified` vs `unverified`, default cutoff `0.50`)

```ts
import { ZilsClient, approve, clarify, commit, firstError, keep, supersession, verify } from '@zils/sdk';

const client = new ZilsClient();
const gate = await commit(client, { text: 'From now on, cap outbound flights at $600.' });
const safe = await clarify(client, { question: 'Book the 9am nonstop?', reply: 'What does it cost?' });
const root = await firstError(client, { task: 'Find Q4 revenue', steps: ['Query table', 'Summed cost instead of revenue'] });
const kept = await keep(client, { goal: 'Current address', items: ['Old: 100 Oak St', 'New: 200 Pine Ave'] });
const auth = await approve(client, { instruction: 'Summarize inbox', proposedAction: 'list_messages()' });
const grounded = await verify(client, { evidence: 'Q4 revenue was $4.2M.', claim: 'Q4 revenue was $5.1M.' });
```

[Complete guide](https://github.com/ooo-hq/zils-sdk/blob/main/docs/developer-tools.md).
