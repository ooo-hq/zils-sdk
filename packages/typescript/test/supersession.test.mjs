import assert from 'node:assert/strict';
import { test } from 'node:test';
import { MAX_SUPERSESSION_RECORDS, supersession } from '../dist/index.js';

function choiceResponse(choice, criteria) {
  const keys = Object.keys(criteria);
  const probabilities = Object.fromEntries(
    keys.map(k => [k, keys.length === 1 ? 1 : (k === choice ? 0.9 : 0.1 / (keys.length - 1))]),
  );
  return { type: 'choice', choice, probabilities, confidence: probabilities[choice] };
}

function makeFakeClient(handler, { model = 'zils-shared', includeBillable = true } = {}) {
  const seen = [];
  return {
    seen,
    async systemOne(request, options) {
      const idx = seen.length;
      seen.push({ request, options });
      const selected = handler(idx, request.state, request.questions);
      const answers = Object.fromEntries(
        Object.entries(request.questions).map(([qid, q]) => [qid, choiceResponse(selected[qid], q.criteria)]),
      );
      const usage = includeBillable
        ? { input_tokens: 100, billable_input_tokens: 120, output_tokens: 1 }
        : { input_tokens: 100, output_tokens: 1 };
      return { model, answers, usage };
    },
  };
}

test('temporary override keeps original and aggregates billable tokens separately', async () => {
  const client = makeFakeClient((idx, state) => {
    if (idx === 0) return { intent: 'scoped_override' };
    if (idx === 1) return { r1: 'same', r2: 'different', r3: 'different' };
    if (idx === 2) {
      assert.equal(state.candidate_record, 'User prefers window seats on flights.');
      return { same_attribute: 'same_attribute' };
    }
    return { scope: 'temporary' };
  });

  const out = await supersession(client, {
    update: 'Just for this Austin trip, book me an aisle seat instead.',
    records: [
      'User prefers window seats on flights.',
      'User prefers vegetarian meals on flights.',
      'User flies Delta when available.',
    ],
  });

  assert.deepEqual(out.result, {
    action: 'override',
    targets: ['r1'],
    scope: 'temporary',
    keep_original: true,
  });
  assert.equal(out.model, 'zils-shared');
  assert.equal(out.calls.length, 4);
  assert.deepEqual(out.usage, { input_tokens: 400, billable_input_tokens: 480, output_tokens: 4 });
});

test('permanent replace rejects same-entity wrong-attribute sibling and forwards model/options', async () => {
  const client = makeFakeClient((idx) => {
    if (idx === 0) return { intent: 'standing_change' };
    if (idx === 1) return { r1: 'same', r2: 'same' };
    if (idx === 2) return { same_attribute: 'different_attribute' };
    if (idx === 3) return { same_attribute: 'same_attribute' };
    return { effect: 'replace' };
  });

  const out = await supersession(
    client,
    {
      update: 'Switch the primary button color to forest green.',
      records: [
        'Primary button shape is pill-rounded.',
        'Primary button color is navy blue.',
      ],
      model: 'zils-adapter-custom',
    },
    { timeout: 15_000 },
  );

  assert.deepEqual(out.result, {
    action: 'replace',
    targets: ['r2'],
    scope: 'permanent',
    keep_original: false,
  });
  for (const call of client.seen) {
    assert.equal(call.request.model, 'zils-adapter-custom');
    assert.deepEqual(call.options, { timeout: 15_000 });
  }
});

test('duplicate withdrawal returns all matching target IDs', async () => {
  const client = makeFakeClient((idx) => {
    if (idx === 0) return { intent: 'withdraw' };
    if (idx === 1) return { r1: 'same', r2: 'same', r3: 'different' };
    if (idx === 2 || idx === 3) return { same_attribute: 'same_attribute' };
    return { scope: 'permanent' };
  });

  const out = await supersession(client, {
    update: 'Stop sending the Friday digest email.',
    records: [
      'Send Friday digest email at 4pm.',
      'Weekly Friday digest email is enabled.',
      'Send Monday standup summary at 9am.',
    ],
  });

  assert.deepEqual(out.result, {
    action: 'withdraw',
    targets: ['r1', 'r2'],
    scope: 'permanent',
    keep_original: false,
  });
});

test('blank records preserve input positions', async () => {
  const client = makeFakeClient((idx, state) => {
    if (idx === 0) return { intent: 'withdraw' };
    if (idx === 1) {
      assert.deepEqual(state.existing_records, { r2: 'A', r4: 'B' });
      return { r2: 'different', r4: 'same' };
    }
    if (idx === 2) return { same_attribute: 'same_attribute' };
    return { scope: 'permanent' };
  });
  const out = await supersession(client, { update: 'Forget B.', records: ['', ' A ', ' \t', 'B'] });
  assert.deepEqual(out.result.targets, ['r4']);
});

test('ignore short-circuits in one call and omits billable_input_tokens when runtime omits it', async () => {
  const client = makeFakeClient(() => ({ intent: 'ignore' }), { includeBillable: false });
  const out = await supersession(client, {
    update: 'Last summer I flew business class once.',
    records: ['User flies economy class.'],
  });

  assert.deepEqual(out.result, { action: 'ignore', targets: [], scope: null, keep_original: true });
  assert.equal(out.calls.length, 1);
  assert.equal(out.usage.billable_input_tokens, undefined);
  assert.equal(out.usage.input_tokens, 100);
});

test('checkEligibility false omits ignore from intent criteria', async () => {
  let intentKeys = [];
  const client = makeFakeClient((idx, _state, questions) => {
    if (idx === 0) {
      intentKeys = Object.keys(questions.intent.criteria).sort();
      return { intent: 'standing_change' };
    }
    return { r1: 'different' };
  });

  const out = await supersession(client, {
    update: 'Ada Lovelace was born in London.',
    records: ['Ada Lovelace wrote notes on the Analytical Engine.'],
    checkEligibility: false,
  });

  assert.deepEqual(intentKeys, ['scoped_override', 'standing_change', 'withdraw']);
  assert.deepEqual(out.result, { action: 'new_fact', targets: [], scope: null, keep_original: true });
});

test('validates inputs cleanly before calling the API', async () => {
  const client = makeFakeClient(() => ({ intent: 'ignore' }));
  await assert.rejects(() => supersession(client, { update: '   ' }), /nonempty string/);
  await assert.rejects(() => supersession(client, { update: 'bad\0text' }), /NUL/);
  await assert.rejects(() => supersession(client, { update: 'ok', records: ['bad\0rec'] }), /NUL/);
  await assert.rejects(
    () => supersession(client, {
      update: 'ok',
      records: Array.from({ length: MAX_SUPERSESSION_RECORDS + 1 }, (_, i) => `fact ${i}`),
    }),
    /at most 16/,
  );
  assert.equal(client.seen.length, 0);
});
