import assert from 'node:assert/strict';
import test from 'node:test';
import { cascade, choice, noul } from '../dist/index.js';

function fakeClient(answers) {
  return {
    systemOne: async () => ({
      model: 'zils-shared',
      answers,
      usage: { input_tokens: 80, output_tokens: 2, billable_input_tokens: 35 },
    }),
  };
}

test('cascade returns zils directly when all questions meet abstainBelow', async () => {
  let called = false;
  const res = await cascade(fakeClient({
    urgent: { type: 'noul', noul: 0.91 },
    team: {
      type: 'choice',
      choice: 'billing',
      probabilities: { billing: 0.9, support: 0.1 },
      confidence: 0.82,
    },
  }), {
    state: 'Double charged',
    questions: {
      urgent: noul('Urgent?'),
      team: choice('Team?', { billing: null, support: null }),
    },
    abstainBelow: 0.8,
    fallback: async () => {
      called = true;
      return 'deferred';
    },
  });
  assert.equal(res.source, 'zils');
  assert.deepEqual(res.abstained, []);
  assert.equal(called, false);
  assert.equal(res.usage.billable_input_tokens, 35);
});

test('cascade abstains and calls fallback with abstained question ids', async () => {
  const res = await cascade(fakeClient({
    urgent: { type: 'noul', noul: 0.55 },
    team: {
      type: 'choice',
      choice: 'billing',
      probabilities: { billing: 0.85, support: 0.15 },
      confidence: 0.7,
    },
  }), {
    state: 'Borderline ticket',
    questions: {
      urgent: noul('Urgent?'),
      team: choice('Team?', { billing: null, support: null }),
    },
    abstainBelow: { urgent: 0.8, team: 0.65 },
    fallback: async (_state, _qs, zilsResp, abstained) => ({
      abstained,
      model: zilsResp.model,
    }),
  });
  assert.equal(res.source, 'fallback');
  assert.deepEqual(res.abstained, ['urgent']);
  assert.deepEqual(res.fallbackResult, { abstained: ['urgent'], model: 'zils-shared' });
});

test('cascade supports abstained without fallback, max_prob metric, and input validation', async () => {
  const client = fakeClient({
    team: {
      type: 'choice',
      choice: 'billing',
      probabilities: { billing: 0.84, support: 0.16 },
      confidence: 0.68,
    },
  });
  const questions = { team: choice('Team?', { billing: null, support: null }) };

  const abstained = await cascade(client, { state: 'hi', questions, abstainBelow: 0.8 });
  assert.equal(abstained.source, 'abstained');
  assert.deepEqual(abstained.abstained, ['team']);

  const direct = await cascade(client, {
    state: 'hi',
    questions,
    abstainBelow: 0.8,
    metric: 'max_prob',
  });
  assert.equal(direct.source, 'zils');
  assert.equal(direct.confidences.team, 0.84);

  await assert.rejects(
    cascade(client, { state: 'hi', questions: {}, abstainBelow: 0.8 }),
    /at least one question/,
  );
  await assert.rejects(
    cascade(client, { state: 'hi', questions, abstainBelow: 1.2 }),
    /between 0 and 1/,
  );
});
