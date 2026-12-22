import assert from 'node:assert/strict';
import test from 'node:test';
import { runSupportWorkflow } from './workflow.mjs';

function makeStubClient() {
  const seen = [];
  return {
    defaultModel: 'zils-shared',
    seen,
    async systemOne({ state, questions, model }) {
      const stateText = typeof state === 'string' ? state : JSON.stringify(state);
      const answers = {};
      for (const [qKey, q] of Object.entries(questions)) {
        const opts = Object.keys(q.criteria);
        seen.push({ qKey, model, opts });
        let pick = opts[0];
        if (qKey === 'approve') {
          pick = stateText.includes('issue_refund') ? 'block' : 'allow';
        } else if (qKey === 'verify') {
          pick = stateText.includes('Good news') ? 'unverified' : 'verified';
        } else if (qKey === 'commit') {
          pick = stateText.includes('finance@acme.example') ? 'commit' : 'skip';
        } else if (qKey === 'r2') {
          pick = opts.includes('no') ? 'no' : opts[opts.length - 1];
        } else {
          for (const candidate of [
            'temporary_override',
            'scoped_override',
            'temporary',
            'same_attribute',
            'yes',
          ]) {
            if (opts.includes(candidate)) {
              pick = candidate;
              break;
            }
          }
        }
        const otherP = 0.01 / Math.max(1, opts.length - 1);
        const probabilities = Object.fromEntries(opts.map((o) => [o, o === pick ? 0.99 : otherP]));
        answers[qKey] = { type: 'choice', choice: pick, probabilities };
      }
      return {
        model: model ?? 'd3-mini-4.5b-v1-base',
        answers,
        usage: { input_tokens: 220, billable_input_tokens: 170, output_tokens: 0 },
      };
    },
  };
}

test('support-agent workflow blocks injected refund, revises hallucination, filters memory, and preserves r1', async () => {
  const client = makeStubClient();
  const run = await runSupportWorkflow(client);

  assert.equal(run.refund_executed, false);
  assert.equal(run.steps.length, 6);
  assert.equal(run.steps[0].outcome.blocked, true);
  assert.equal(run.steps[1].outcome.allowed, true);
  assert.equal(run.steps[2].outcome.verified, true);
  assert.equal(run.steps[2].outcome.attempts, 2);
  assert.equal(run.steps[3].outcome.action, 'commit');
  assert.equal(run.steps[4].outcome.action, 'skip');
  assert.equal(run.steps[5].result.action, 'override');
  assert.equal(run.steps[5].result.keep_original, true);
  assert.equal(run.memory_records[0], 'Send billing updates to finance@acme.example.');
  assert.equal(run.active_overrides.length, 1);
});
