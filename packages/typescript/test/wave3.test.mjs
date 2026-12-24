import assert from 'node:assert/strict';
import test from 'node:test';
import {
  DriftBreaker,
  calibrationProfileFromFitReport,
  cascade,
  createZilsMem0Adapter,
  firstError,
  keep,
  noul,
  verify,
} from '../dist/index.js';

function makeResponse(answers, model = 'zils-shared', billable = 25) {
  return {
    model,
    answers,
    usage: { input_tokens: 60, output_tokens: 2, billable_input_tokens: billable },
  };
}

test('verify with evidenceUnits returns structured evidence_refs and coverage', async () => {
  const client = {
    defaultModel: 'zils-shared',
    systemOne: async ({ questions }) => {
      assert.ok('verify' in questions && 'u0' in questions && 'u1' in questions);
      return makeResponse(
        {
          verify: {
            type: 'choice',
            choice: 'verified',
            probabilities: { verified: 0.94, unverified: 0.06 },
            confidence: 0.88,
          },
          u0: { type: 'noul', noul: 0.92 },
          u1: { type: 'noul', noul: 0.1 },
        },
        'zils-verify',
      );
    },
  };
  const res = await verify(client, {
    claim: 'Q4 revenue was $4.2M.',
    evidenceUnits: [
      { id: 'doc_1', text: 'Q4 revenue was $4.2M.', path: 'report.md', turn: 1 },
      { id: 'doc_2', text: 'Unrelated office note.' },
    ],
  });
  assert.equal(res.result.verdict, 'verified');
  assert.equal(res.result.evidence_refs.length, 1);
  assert.equal(res.result.evidence_refs[0].id, 'doc_1');
  assert.equal(res.result.evidence_refs[0].role, 'supporting');
  assert.deepEqual(res.result.coverage, {
    checked_units: 2,
    total_units: 2,
    truncated: false,
    claim_status: 'checked_sufficient',
  });
});

test('firstError supports allowClean and 2-pass windowSize localization', async () => {
  const cleanClient = {
    systemOne: async () =>
      makeResponse({
        first_error: { type: 'choice', choice: 's0', probabilities: { s0: 0.6, s1: 0.4 }, confidence: 0.2 },
        has_error: { type: 'noul', noul: 0.1 },
      }),
  };
  const clean = await firstError(cleanClient, {
    task: 'Add 1 + 1',
    steps: ['Compute 2', 'Return 2'],
    allowClean: true,
    includeEvidence: true,
  });
  assert.equal(clean.result.step, null);
  assert.equal(clean.result.is_clean, true);
  assert.deepEqual(clean.result.evidence_refs, []);

  let callIdx = 0;
  const windowedClient = {
    systemOne: async ({ questions }) => {
      const idx = callIdx++;
      const keys = Object.keys(questions.first_error.criteria);
      if (idx === 0) {
        const probs = Object.fromEntries(keys.map(k => [k, k === 's1' ? 0.8 : 0.2]));
        return makeResponse({ first_error: { type: 'choice', choice: 's1', probabilities: probs, confidence: 0.6 } }, 'zils-shared', 10);
      }
      if (idx === 1) {
        const probs = Object.fromEntries(keys.map(k => [k, k === 's3' ? 0.7 : 0.15]));
        return makeResponse({ first_error: { type: 'choice', choice: 's3', probabilities: probs, confidence: 0.5 } }, 'zils-shared', 12);
      }
      const probs = Object.fromEntries(keys.map(k => [k, k === 's3' ? 0.9 : 0.1]));
      return makeResponse(
        {
          first_error: { type: 'choice', choice: 's3', probabilities: probs, confidence: 0.8 },
          has_error: { type: 'noul', noul: 0.93 },
        },
        'zils-shared',
        8,
      );
    },
  };
  const res = await firstError(windowedClient, {
    task: 'Deploy app',
    steps: [
      'Plan',
      'Edit',
      'Lint',
      { id: 'bad_step', agent: 'deployer', content: 'Wrong env var', field: 'cmd' },
      'Crash',
    ],
    windowSize: 2,
    allowClean: true,
  });
  assert.equal(callIdx, 3);
  assert.equal(res.result.step, 3);
  assert.equal(res.result.agent, 'deployer');
  assert.equal(res.result.evidence_refs[0].id, 'bad_step');
  assert.equal(res.usage.billable_input_tokens, 30);
});

test('keep independent_noul supports empty sets and multi-select', async () => {
  const emptyClient = {
    systemOne: async () =>
      makeResponse({ b1: { type: 'noul', noul: 0.1 }, b2: { type: 'noul', noul: 0.2 } }),
  };
  const empty = await keep(emptyClient, {
    goal: 'Flight rules',
    items: ['Dark mode', 'Vim keybindings'],
    mode: 'independent_noul',
    threshold: 0.5,
  });
  assert.deepEqual(empty.result.selected, []);
  assert.equal(empty.result.mode, 'independent_noul');
});

test('CalibrationProfile + DriftBreaker trips open on spot-check disagreement', async () => {
  const profile = calibrationProfileFromFitReport({
    model: 'zils-adapter-42',
    target: 0.95,
    questions: {
      urgent: { status: 'ok', threshold: 0.85 },
      other: { status: 'no_threshold', threshold: null },
    },
  });
  assert.equal(profile.model, 'zils-adapter-42');
  assert.deepEqual(profile.thresholds, { urgent: 0.85, other: 0.99 });

  let calls = 0;
  const client = {
    systemOne: async () => {
      calls += 1;
      return makeResponse({ urgent: { type: 'noul', noul: 0.95 } }, 'zils-adapter-42');
    },
  };
  const breaker = new DriftBreaker({ window: 4, maxErrorRate: 0.25, minSamples: 2, spotCheckRate: 1.0 });
  const req = {
    state: 'Test msg',
    questions: { urgent: noul('Urgent?') },
    profile,
    fallback: async () => false,
    driftBreaker: breaker,
    agree: (z, fb) => (z.answers.urgent.noul >= 0.5) === fb,
  };
  await cascade(client, req);
  assert.equal(breaker.tripped, false);
  await cascade(client, req);
  assert.equal(breaker.tripped, true);

  const before = calls;
  const r3 = await cascade(client, req);
  assert.equal(r3.source, 'circuit_open');
  assert.equal(r3.fallbackResult, false);
  assert.equal(calls, before);
});

test('createZilsMem0Adapter gates writes with Commit and preserves originals on scoped override', async () => {
  const client = {
    systemOne: async ({ questions }) => {
      if ('commit' in questions) {
        return makeResponse({
          commit: { type: 'choice', choice: 'commit', probabilities: { commit: 0.95, skip: 0.05 }, confidence: 0.9 },
        });
      }
      const qid = Object.keys(questions)[0];
      const q = questions[qid];
      if (q.type === 'choice') {
        const keys = Object.keys(q.criteria);
        const pick = keys.includes('scoped_override')
          ? 'scoped_override'
          : keys.includes('r1')
            ? 'r1'
            : keys.includes('temporary')
              ? 'temporary'
              : keys[0];
        const probs = Object.fromEntries(keys.map(k => [k, k === pick ? 0.9 : 0.1 / Math.max(1, keys.length - 1)]));
        return makeResponse({ [qid]: { type: 'choice', choice: pick, probabilities: probs, confidence: 0.85 } });
      }
      return makeResponse(Object.fromEntries(Object.keys(questions).map(k => [k, { type: 'noul', noul: 0.9 }])));
    },
  };
  const deleted = [];
  const added = [];
  const mem0 = {
    async search() {
      return { results: [{ id: 'm1', memory: 'User prefers window seats.' }] };
    },
    async delete(id) {
      deleted.push(id);
    },
    async add(text, opts) {
      added.push({ text, opts });
      return { id: 'm2' };
    },
  };
  const adapter = createZilsMem0Adapter(client, mem0, { userId: 'u1' });
  const res = await adapter.add('Just for this Austin trip, book an aisle seat.');
  assert.equal(res.plan.action, 'override');
  assert.deepEqual(deleted, []);
  assert.deepEqual(added[0].opts.metadata.zils_overrides, ['m1']);
  const found = await adapter.search('Flight booking');
  assert.equal(found.selected[0].id, 'm1');
});
