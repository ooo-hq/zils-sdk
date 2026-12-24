import assert from 'node:assert/strict';
import test from 'node:test';
import { experimental_decide } from 'ai';
import {
  APICallError,
  InvalidArgumentError,
  NoSuchModelError,
  UnsupportedFunctionalityError,
} from '@ai-sdk/provider';
import { WORKFLOW_DESERIALIZE, WORKFLOW_SERIALIZE } from '@ai-sdk/provider-utils';
import {
  VERSION,
  ZILS_DEFAULT_BASE_URL,
  ZILS_DEFAULT_MODEL,
  ZilsDecisionModel,
  createZils,
  zils,
} from '../dist/index.js';

function jsonResponse(body, status = 200) {
  return new Response(JSON.stringify(body), {
    status,
    headers: { 'content-type': 'application/json' },
  });
}

test('experimental_decide maps boolean/choice/score, keeps full precision, and preserves billableInputTokens', async () => {
  const captured = [];
  const provider = createZils({
    apiKey: 'zils-secret-key',
    baseURL: 'https://training.zils.ai/decision',
    headers: { 'x-trace': 'wave1a' },
    fetch: async (url, init) => {
      captured.push({ url: String(url), init, body: JSON.parse(String(init.body)) });
      return jsonResponse({
        model: 'zils-shared-r2',
        answers: {
          refund: { type: 'noul', noul: 0.9123456 },
          team: {
            type: 'choice',
            choice: 'billing',
            probabilities: { billing: 0.8754321, support: 0.1245679 },
            confidence: 0.7508642,
          },
          urgency: {
            type: 'score',
            score: 1.654321,
            probabilities: { 0: 0.1, 1: 0.145679, 2: 0.754321 },
            confidence: 0.81,
            legend: { 0: 'low', 1: 'medium', 2: 'high' },
          },
        },
        usage: {
          input_tokens: 184,
          output_tokens: 3,
          billable_input_tokens: 73,
        },
      });
    },
  });

  const model = provider.decisionModel('zils-shared');
  assert.equal(model.specificationVersion, 'v4');
  assert.equal(model.provider, 'zils.decision');
  assert.equal(model.modelId, 'zils-shared');
  assert.deepEqual(model.supportedQuestionTypes, ['choice', 'score', 'boolean']);

  const result = await experimental_decide({
    model,
    maxRetries: 0,
    state: { ticket: 'Refund my last invoice' },
    questions: {
      refund: {
        type: 'boolean',
        instructions: 'Is this a refund request?',
        criteria: { true: 'Requests money back', false: 'Otherwise' },
      },
      team: {
        type: 'choice',
        instructions: 'Which team owns this?',
        criteria: { billing: 'Invoices', support: 'General help' },
      },
      urgency: {
        type: 'score',
        instructions: 'How urgent is this?',
        criteria: ['low', 'medium', 'high'],
      },
    },
  });

  assert.equal(captured.length, 1);
  assert.equal(captured[0].url, 'https://training.zils.ai/decision/v1/systemone');
  assert.equal(captured[0].init.redirect, 'error');
  assert.equal(captured[0].init.headers.authorization, 'Bearer zils-secret-key');
  assert.equal(captured[0].init.headers['x-trace'], 'wave1a');
  assert.match(captured[0].init.headers['user-agent'], new RegExp(`zils-ai-sdk/${VERSION}`));

  assert.deepEqual(captured[0].body, {
    model: 'zils-shared',
    state: { ticket: 'Refund my last invoice' },
    questions: {
      refund: {
        type: 'noul',
        instructions: 'Is this a refund request?',
        criteria: { true: 'Requests money back', false: 'Otherwise' },
      },
      team: {
        type: 'choice',
        instructions: 'Which team owns this?',
        criteria: { billing: 'Invoices', support: 'General help' },
      },
      urgency: {
        type: 'score',
        instructions: 'How urgent is this?',
        criteria: ['low', 'medium', 'high'],
      },
    },
  });

  assert.equal(result.answers.refund.probability, 0.9123456);
  assert.equal(result.answers.team.choice, 'billing');
  assert.equal(result.answers.team.probabilities.billing, 0.8754321);
  assert.equal(result.answers.urgency.score, 1.654321);
  assert.equal(result.usage.inputTokens, 184);
  assert.equal(result.usage.outputTokens, 3);
  assert.equal(result.response.modelId, 'zils-shared-r2');
  assert.deepEqual(result.providerMetadata.zils, {
    billableInputTokens: 73,
    confidence: { team: 0.7508642, urgency: 0.81 },
    legend: { urgency: { 0: 'low', 1: 'medium', 2: 'high' } },
  });
});

test('doDecide omits rounding (full precision) and reports unsupported call warnings', async () => {
  const provider = createZils({
    apiKey: 'zils-secret-key',
    baseURL: 'https://training.zils.ai/decision/v1',
    fetch: async (url) => {
      assert.equal(String(url), 'https://training.zils.ai/decision/v1/systemone');
      return jsonResponse({
        model: 'zils-approve',
        answers: { allow: { type: 'noul', noul: 0.99123 } },
        usage: { input_tokens: 50, output_tokens: 1 },
      });
    },
  });

  const model = provider('zils-approve');
  const raw = await model.doDecide({
    state: [
      { type: 'text', text: 'First line' },
      { type: 'json', value: { step: 2 } },
    ],
    questions: { allow: { type: 'boolean', instructions: 'Safe?' } },
    maxOutputTokens: 16,
    reasoning: 'low',
    providerOptions: { zils: { unknownFlag: true } },
  });

  assert.equal('rounding' in raw, false);
  assert.equal(raw.answers.allow.probability, 0.99123);
  assert.deepEqual(raw.warnings, [
    { type: 'unsupported', feature: 'providerOptions.zils.unknownFlag' },
    { type: 'unsupported', feature: 'maxOutputTokens' },
    { type: 'unsupported', feature: 'reasoning' },
  ]);
  assert.equal('billableInputTokens' in raw.providerMetadata.zils, false);
});

test('rejects box questions, image/file parts, and out-of-range criteria before any HTTP call', async () => {
  let called = 0;
  const provider = createZils({
    apiKey: 'zils-secret-key',
    baseURL: 'http://127.0.0.1:8920',
    fetch: async () => {
      called += 1;
      return jsonResponse({});
    },
  });
  const model = provider.decisionModel();
  assert.equal(model.modelId, ZILS_DEFAULT_MODEL);

  await assert.rejects(
    model.doDecide({
      state: [{ type: 'text', text: 'Locate logo' }],
      questions: { logo: { type: 'box', instructions: 'Find logo' } },
    }),
    (err) => UnsupportedFunctionalityError.isInstance(err),
  );

  await assert.rejects(
    model.doDecide({
      state: [
        {
          type: 'file',
          data: new Uint8Array([1, 2, 3]),
          mediaType: 'image/png',
        },
      ],
      questions: { ok: { type: 'boolean', instructions: 'Safe?' } },
    }),
    (err) => UnsupportedFunctionalityError.isInstance(err),
  );

  const tooManyChoices = Object.fromEntries(
    Array.from({ length: 256 }, (_, i) => [`opt_${i}`, null]),
  );
  await assert.rejects(
    model.doDecide({
      state: [{ type: 'text', text: 'hello' }],
      questions: { pick: { type: 'choice', criteria: tooManyChoices } },
    }),
    (err) => InvalidArgumentError.isInstance(err),
  );

  await assert.rejects(
    model.doDecide({
      state: [{ type: 'text', text: 'hello' }],
      questions: {
        rate: {
          type: 'score',
          criteria: Array.from({ length: 11 }, (_, i) => `level ${i}`),
        },
      },
    }),
    (err) => InvalidArgumentError.isInstance(err),
  );

  await assert.rejects(
    model.doDecide({
      state: [{ type: 'text', text: 'hello' }],
      questions: {
        rate: { type: 'score', criteria: ['low', null, 'high'] },
      },
    }),
    (err) => InvalidArgumentError.isInstance(err),
  );

  await assert.rejects(
    model.doDecide({
      state: [],
      questions: { ok: { type: 'boolean', instructions: 'Safe?' } },
    }),
    (err) => InvalidArgumentError.isInstance(err),
  );

  await assert.rejects(
    model.doDecide({
      state: [{ type: 'text', text: 'hello' }],
      questions: {},
    }),
    (err) => InvalidArgumentError.isInstance(err),
  );

  assert.equal(called, 0);
});

test('enforces HTTPS baseURL, API key validation, non-decision model errors, and HTTP API errors', async () => {
  assert.throws(
    () => createZils({ baseURL: 'http://example.com/decision', apiKey: 'k' }),
    (err) => InvalidArgumentError.isInstance(err),
  );
  assert.throws(
    () => createZils({ baseURL: 'https://user:pass@training.zils.ai/decision', apiKey: 'k' }),
    (err) => InvalidArgumentError.isInstance(err),
  );
  assert.throws(
    () => createZils({ baseURL: 'https://training.zils.ai/decision?x=1', apiKey: 'k' }),
    (err) => InvalidArgumentError.isInstance(err),
  );

  const badKeyProvider = createZils({
    apiKey: 'has space',
    baseURL: ZILS_DEFAULT_BASE_URL,
    fetch: async () => jsonResponse({}),
  });
  await assert.rejects(
    badKeyProvider.decisionModel('zils-shared').doDecide({
      state: [{ type: 'text', text: 'hi' }],
      questions: { ok: { type: 'boolean', instructions: 'Ok?' } },
    }),
    (err) => InvalidArgumentError.isInstance(err) && !String(err.message).includes('has space'),
  );

  assert.throws(() => zils.languageModel('gpt'), (err) => NoSuchModelError.isInstance(err));
  assert.throws(() => zils.embeddingModel('emb'), (err) => NoSuchModelError.isInstance(err));
  assert.throws(() => zils.imageModel('img'), (err) => NoSuchModelError.isInstance(err));

  const failing = createZils({
    apiKey: 'valid-key',
    baseURL: 'http://127.0.0.1:8920',
    fetch: async () => jsonResponse({ detail: 'Invalid API key' }, 401),
  });
  await assert.rejects(
    failing.decisionModel('zils-shared').doDecide({
      state: [{ type: 'text', text: 'hi' }],
      questions: { ok: { type: 'boolean', instructions: 'Ok?' } },
    }),
    (err) => APICallError.isInstance(err) && err.statusCode === 401 && err.message === 'Invalid API key',
  );
});

test('supports workflow serialization round-trip', () => {
  const model = new ZilsDecisionModel('zils-clarify', {
    provider: 'zils.decision',
    baseURL: 'https://training.zils.ai/decision',
  });
  const serialized = ZilsDecisionModel[WORKFLOW_SERIALIZE](model);
  const restored = ZilsDecisionModel[WORKFLOW_DESERIALIZE](serialized);
  assert.equal(restored.modelId, 'zils-clarify');
  assert.equal(restored.provider, 'zils.decision');
});
