# `@zils/ai-sdk`

Vercel AI SDK v4 decision model provider for [Zils](https://zils.ai) — stock `zils-shared`, hosted Zils Primitives (`zils-approve`, `zils-clarify`, `zils-verify`, `zils-commit`), and custom trained adapters.

## Install

```bash
npm install @zils/ai-sdk ai
```

Set `ZILS_API_KEY` in your environment (or pass `apiKey` to `createZils()`).

## Usage with `experimental_decide`

```ts
import { experimental_decide } from 'ai';
import { zils } from '@zils/ai-sdk';

const result = await experimental_decide({
  model: zils.decisionModel('zils-shared'),
  maxRetries: 0, // Recommended for paid decision calls
  state: {
    customer: 'Refund my last invoice immediately; the export crashed twice.',
  },
  questions: {
    requestsRefund: {
      type: 'boolean',
      instructions: 'Is the customer requesting a refund?',
    },
    team: {
      type: 'choice',
      instructions: 'Which team should own this ticket?',
      criteria: {
        billing: 'Invoices, charges, or refunds',
        engineering: 'Crashes or product bugs',
        support: 'General account questions',
      },
    },
    urgency: {
      type: 'score',
      instructions: 'How urgent is this message?',
      criteria: ['Low', 'Normal', 'High', 'Critical'],
    },
  },
});

console.log(result.answers.requestsRefund.probability);
console.log(result.answers.team.choice, result.answers.team.probabilities);
console.log(result.answers.urgency.score);
console.log(result.providerMetadata?.zils?.billableInputTokens);
```

## Custom adapters & Zils Primitives

Any model or adapter owned by your account can be passed to `zils.decisionModel(...)` or `zils(...)`:

```ts
import { createZils } from '@zils/ai-sdk';

const customZils = createZils({
  apiKey: process.env.ZILS_API_KEY,
  baseURL: process.env.ZILS_BASE_URL, // defaults to https://training.zils.ai/decision
  timeout: 30_000,
});

const approveModel = customZils.decisionModel('zils-approve');
const customAdapter = customZils.decisionModel('zils-adapter-...');
```

## Zils contract details

- **Supported question types:** `boolean` (mapped to Zils `noul`), `choice` (1–255 options), and `score` (1–10 non-null levels). `box` questions and image/file state parts are rejected locally before any network call.
- **Full precision:** Zils returns full-precision floats, so `rounding` is omitted from the model result.
- **Separate token counts:** Resource token counts are returned in `usage.inputTokens` / `usage.outputTokens`; Zils' logical billing count is preserved in `providerMetadata.zils.billableInputTokens` alongside per-question `confidence` and `legend`.
- **Paid-request safety:** HTTP redirects are disabled (`redirect: 'error'`), and `ZilsDecisionModel.doDecide` performs no internal retries. Pass `maxRetries: 0` to `experimental_decide` to disable AI SDK core retries as well.
