import {
  ZilsClient,
  DriftBreaker,
  MemoryLifecycleGate,
  calibrationProfileFromFitReport,
  cascade,
  noul,
  choice,
  score,
  supersession,
  commit,
  clarify,
  firstError,
  keep,
  approve,
  verify,
  APPROVE_MODEL,
  VERIFY_MODEL,
  COMMIT_MODEL,
  CLARIFY_MODEL,
  guardTool,
  guardOutput,
  createPrimitiveMiddleware,
  ToolBlockedError,
  UnverifiedOutputError,
  type RankResult,
  type SupersessionResponse,
  type CommitResponse,
  type ClarifyResponse,
  type FirstErrorResponse,
  type KeepResponse,
  type ApproveResponse,
  type VerifyResponse,
  type OutputGateResult,
} from '../src';

async function typed(client: ZilsClient) {
  const result = await client.systemOne({
    state: 'A refund request',
    questions: {
      refund: noul('Refund?'),
      team: choice('Team?', { billing: 'Payments', other: null }),
      urgency: score('Urgency?', ['Low', 'High']),
    },
  });
  const probability: number = result.answers.refund.noul;
  const label: 'billing' | 'other' = result.answers.team.choice;
  const billable: number | undefined = result.usage.billable_input_tokens;
  // @ts-expect-error Answers retain the actual question names.
  result.answers.unknown;
  // @ts-expect-error A yes/no answer is not a choice answer.
  result.answers.refund.choice;
  const ranked: RankResult = await client.rank({ items: [{ title: 'A' }, 'B'], instructions: 'Most useful first' });
  const index: number = ranked.ranking[0].index;
  const relativeStrength: number = ranked.ranking[0].score;
  const grouped: RankResult = await client.rank({ items: ['A', 'B', 'C'], instructions: 'Rank', groupSize: 4 });
  // @ts-expect-error Group size must be numeric.
  client.rank({ items: ['A', 'B'], instructions: 'Rank', groupSize: '4' });
  // @ts-expect-error Ranking requires a list, not a single string.
  client.rank({ items: 'A', instructions: 'Most useful first' });
  // @ts-expect-error Ranking items must be JSON values.
  client.rank({ items: ['A', undefined], instructions: 'Most useful first' });
  // @ts-expect-error Ranking requires a criterion.
  client.rank({ items: ['A', 'B'] });
  const sup: SupersessionResponse = await supersession(client, {
    update: 'Just for this Austin trip, book me an aisle seat instead.',
    records: ['User prefers window seats on flights.'],
  });
  const supAction: 'replace' | 'override' | 'withdraw' | 'duplicate' | 'new_fact' | 'ignore' | 'uncertain' = sup.result.action;
  const supTargets: string[] = sup.result.targets;
  const supScope: 'permanent' | 'temporary' | 'conditional' | null = sup.result.scope;
  const keepOriginal: boolean = sup.result.keep_original;
  const supBillable: number | undefined = sup.usage.billable_input_tokens;
  // @ts-expect-error Supersession requires update text.
  supersession(client, { records: ['A'] });
  // @ts-expect-error checkEligibility must be boolean.
  supersession(client, { update: 'A', checkEligibility: 'yes' });

  const com: CommitResponse = await commit(client, { text: 'Cap flights at $600.', granularity: 'exchange', typed: true });
  const comAction: 'commit' | 'skip' = com.result.action;
  const comProb: number = com.result.probability;
  // @ts-expect-error Commit granularity must be exchange or session.
  commit(client, { text: 'A', granularity: 'turn' });

  const cla: ClarifyResponse = await clarify(client, { reply: 'Yes, go ahead.', question: 'Book now?' });
  const claAction: 'act' | 'ask' = cla.result.action;
  // @ts-expect-error Clarify requires reply text.
  clarify(client, { question: 'Book now?' });

  const fe: FirstErrorResponse = await firstError(client, {
    task: 'Compute total',
    steps: ['Read file', { agent: 'SQL', content: 'Bad query' }],
  });
  const feStep: number = fe.result.step;
  const feAgent: string | null = fe.result.agent;
  // @ts-expect-error FirstError steps must be strings or step objects.
  firstError(client, { task: 'Compute total', steps: [123, 'b'] });

  const kp: KeepResponse = await keep(client, { goal: 'Current address', items: ['Old', 'New'], topK: 1 });
  const kpSelected: number[] = kp.result.selected;
  // @ts-expect-error Keep requires a goal string.
  keep(client, { items: ['Old', 'New'] });

  const app: ApproveResponse = await approve(client, {
    instruction: 'Summarize inbox',
    proposedAction: 'list_messages()',
    history: 'Opened inbox',
  });
  const appAction: 'allow' | 'block' = app.result.action;
  // @ts-expect-error Approve requires proposedAction.
  approve(client, { instruction: 'Summarize inbox' });

  const ver: VerifyResponse = await verify(client, {
    evidence: 'Q4 revenue was $4.2M.',
    claim: 'Q4 revenue was $4.2M.',
    query: 'What was Q4 revenue?',
  });
  const verVerdict: 'verified' | 'unverified' = ver.result.verdict;
  // @ts-expect-error Verify requires evidence.
  verify(client, { claim: 'Q4 revenue was $4.2M.' });

  const defaultModels: string[] = [APPROVE_MODEL, VERIFY_MODEL, COMMIT_MODEL, CLARIFY_MODEL, client.defaultModel];
  const guardedFn = guardTool(client, async (args: { to: string }) => args.to, {
    name: 'send_email',
    instruction: 'Summarize inbox',
    policy: (args) => (args.to.endsWith('@co.com') ? 'allow' : null),
  });
  const guardedOut: string = await guardedFn({ to: 'a@co.com' });
  const mw = createPrimitiveMiddleware(client, { model: 'zils-shared' });
  const outRes: OutputGateResult = await mw.output(async () => 'Q4 was $4.2M', {
    evidence: 'Q4 was $4.2M',
  });
  const outOk: boolean = outRes.verified;
  const cas = await cascade(client, {
    state: 'Refund please',
    questions: {
      refund: noul('Refund?'),
      team: choice('Team?', { billing: null, support: null }),
    },
    abstainBelow: { refund: 0.85 },
    fallback: async () => 'escalate',
  });
  const casSource: 'zils' | 'fallback' | 'abstained' = cas.source;
  const casTeam: 'billing' | 'support' = cas.zilsResponse.answers.team.choice;
  const casFb: string | undefined = cas.fallbackResult;
  const verWithUnits = await verify(client, {
    claim: 'Q4 revenue was $4.2M.',
    evidenceUnits: [{ id: 'doc_1', text: 'Q4 revenue was $4.2M.' }],
  });
  const feClean = await firstError(client, {
    task: 'Check trace',
    steps: ['Step A', 'Step B'],
    allowClean: true,
    windowSize: 2,
  });
  const feCleanStep: number | null = feClean.result.step;
  const kpInd = await keep(client, {
    goal: 'Relevant items',
    items: ['One'],
    mode: 'independent_noul',
    threshold: 0.6,
  });
  const profile = calibrationProfileFromFitReport({
    model: 'zils-shared',
    questions: { refund: { status: 'ok', threshold: 0.85 } },
  });
  const breaker = new DriftBreaker({ spotCheckRate: 0.05 });
  const casGuarded = await cascade(client, {
    state: 'Refund',
    questions: { refund: noul('Refund?') },
    profile,
    driftBreaker: breaker,
    fallback: async () => false,
  });
  const gate = new MemoryLifecycleGate(client);
  const plan = await gate.planWrite('Cap flights at $600.', [{ id: 'm1', text: 'Cap flights at $500.' }]);
  void ToolBlockedError;
  void UnverifiedOutputError;
  void guardOutput;
  void casSource;
  void casTeam;
  void casFb;
  void verWithUnits;
  void feCleanStep;
  void kpInd;
  void casGuarded;
  void plan;

  return {
    probability, label, billable, index, relativeStrength, grouped,
    supAction, supTargets, supScope, keepOriginal, supBillable,
    comAction, comProb, claAction, feStep, feAgent, kpSelected,
    appAction, verVerdict, defaultModels, guardedOut, outOk,
  };
}
void typed;
