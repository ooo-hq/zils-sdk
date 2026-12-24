# Zils + Vercel AI SDK v7

Use Zils stock models (`zils-shared`), hosted Zils Primitives (`zils-approve`, `zils-clarify`, `zils-verify`, `zils-commit`), or custom trained adapters directly with Vercel AI SDK's `experimental_decide`.

## Install

```bash
npm install @zils/ai-sdk ai
export ZILS_API_KEY="..."
```

## Example

```ts
import { experimental_decide } from 'ai';
import { zils } from '@zils/ai-sdk';

const result = await experimental_decide({
  model: zils.decisionModel('zils-shared'), // or 'zils-approve' / custom adapter ID
  maxRetries: 0,
  state: {
    user: 'Cancel my subscription and refund the renewal from yesterday.',
  },
  questions: {
    requestsRefund: {
      type: 'boolean',
      instructions: 'Is the customer requesting a refund?',
    },
    team: {
      type: 'choice',
      instructions: 'Which team should handle this ticket?',
      criteria: {
        billing: 'Charges, cancellations, and refunds',
        support: 'Account or product questions',
        engineering: 'Bug reports and outages',
      },
    },
    urgency: {
      type: 'score',
      instructions: 'How urgent is this request?',
      criteria: ['Low', 'Normal', 'High'],
    },
  },
});

console.log(result.answers.requestsRefund.probability);
console.log(result.answers.team.choice, result.answers.team.probabilities);
console.log(result.answers.urgency.score);
console.log('Billable tokens:', result.providerMetadata?.zils?.billableInputTokens);
```

See [`packages/ai-sdk/README.md`](../../packages/ai-sdk/README.md) for custom base URLs, timeouts, and contract guarantees.
