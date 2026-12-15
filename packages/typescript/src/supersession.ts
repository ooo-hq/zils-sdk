import { choice } from '@typesafe-ai/sdk';
import type { ChoiceQuestion, ChoiceResponse, JsonValue, RequestOptions } from '@typesafe-ai/sdk';
import type { Usage, ZilsClient } from './index.js';

export const MAX_SUPERSESSION_RECORDS = 16;

export type SupersessionAction =
  | 'replace'
  | 'override'
  | 'withdraw'
  | 'duplicate'
  | 'new_fact'
  | 'ignore'
  | 'uncertain';

export type SupersessionScope = 'permanent' | 'temporary' | 'conditional' | null;

export interface SupersessionRequest {
  update: string;
  records?: readonly string[];
  checkEligibility?: boolean;
  model?: string;
}

export interface SupersessionResult {
  action: SupersessionAction;
  targets: string[];
  scope: SupersessionScope;
  keep_original: boolean;
}

export interface SupersessionChoiceAnswer {
  choice: string;
  probabilities: Record<string, number>;
}

export interface SupersessionCall {
  state: Record<string, JsonValue>;
  answers: Record<string, SupersessionChoiceAnswer>;
  usage: Usage;
}

export interface SupersessionResponse {
  model: string;
  result: SupersessionResult;
  calls: SupersessionCall[];
  usage: Usage;
}

function validateInputs(request: SupersessionRequest): {
  update: string;
  records: string[];
  checkEligibility: boolean;
} {
  if (typeof request.update !== 'string' || request.update.includes('\0') || !request.update.trim()) {
    throw new Error('Supersession update must be a nonempty string without NUL bytes.');
  }
  const checkEligibility = request.checkEligibility ?? true;
  if (typeof checkEligibility !== 'boolean') {
    throw new Error('checkEligibility must be a boolean.');
  }
  const rawRecords = request.records ?? [];
  if (!Array.isArray(rawRecords)) {
    throw new Error('Supersession records must be an array of strings.');
  }
  const records: string[] = [];
  for (const item of rawRecords) {
    if (typeof item !== 'string' || item.includes('\0')) {
      throw new Error('Each supersession record must be a string without NUL bytes.');
    }
    const trimmed = item.trim();
    if (trimmed) records.push(trimmed);
  }
  if (records.length > MAX_SUPERSESSION_RECORDS) {
    throw new Error(`Supersession accepts at most ${MAX_SUPERSESSION_RECORDS} records per request.`);
  }
  return { update: request.update.trim(), records, checkEligibility };
}

function validateUsage(usage: Usage | undefined): Usage {
  if (
    !usage ||
    typeof usage.input_tokens !== 'number' || !Number.isInteger(usage.input_tokens) || usage.input_tokens < 0 ||
    typeof usage.output_tokens !== 'number' || !Number.isInteger(usage.output_tokens) || usage.output_tokens < 0 ||
    (usage.billable_input_tokens !== undefined &&
      (typeof usage.billable_input_tokens !== 'number' ||
        !Number.isInteger(usage.billable_input_tokens) ||
        usage.billable_input_tokens < 0))
  ) {
    throw new Error('Supersession response contains invalid usage metadata.');
  }
  return usage.billable_input_tokens === undefined
    ? { input_tokens: usage.input_tokens, output_tokens: usage.output_tokens }
    : {
        input_tokens: usage.input_tokens,
        billable_input_tokens: usage.billable_input_tokens,
        output_tokens: usage.output_tokens,
      };
}

function aggregateUsage(calls: SupersessionCall[]): Usage {
  const input_tokens = calls.reduce((sum, call) => sum + call.usage.input_tokens, 0);
  const output_tokens = calls.reduce((sum, call) => sum + call.usage.output_tokens, 0);
  const allBillable = calls.every(call => call.usage.billable_input_tokens !== undefined);
  if (!allBillable) {
    return { input_tokens, output_tokens };
  }
  const billable_input_tokens = calls.reduce((sum, call) => sum + (call.usage.billable_input_tokens ?? 0), 0);
  return { input_tokens, billable_input_tokens, output_tokens };
}

/**
 * Decide whether an update replaces, overrides, withdraws, or adds to atomic records.
 *
 * Compiles update + records (up to 16 atomic facts/rules) into ordinary Zils System One
 * Choice calls. Set checkEligibility: false when inputs are already filtered binding
 * facts rather than raw user messages.
 */
export async function supersession(
  client: Pick<ZilsClient, 'systemOne'>,
  request: SupersessionRequest,
  options?: RequestOptions,
): Promise<SupersessionResponse> {
  const { update, records: list, checkEligibility } = validateInputs(request);
  const calls: SupersessionCall[] = [];
  let model = '';

  async function ask(
    state: Record<string, JsonValue>,
    questions: Record<string, ChoiceQuestion<Record<string, string>>>,
  ): Promise<Record<string, SupersessionChoiceAnswer>> {
    const response = await client.systemOne({ state, questions, model: request.model }, options);
    if (typeof response.model !== 'string' || !response.model.trim()) {
      throw new Error('Supersession response contains invalid model metadata.');
    }
    const callUsage = validateUsage(response.usage);
    if (!model) model = response.model;

    const answers: Record<string, SupersessionChoiceAnswer> = {};
    const rawAnswers = response.answers as Record<string, ChoiceResponse | undefined>;
    for (const [qid, q] of Object.entries(questions)) {
      const ans = rawAnswers?.[qid];
      if (!ans || ans.type !== 'choice' || !ans.probabilities || typeof ans.probabilities !== 'object') {
        throw new Error(`Supersession response is missing choice answer '${qid}'.`);
      }
      const expectedKeys = Object.keys(q.criteria);
      const actualKeys = Object.keys(ans.probabilities);
      if (
        expectedKeys.length !== actualKeys.length ||
        expectedKeys.some(key => !(key in ans.probabilities)) ||
        !(ans.choice in q.criteria)
      ) {
        throw new Error(`Supersession response returned invalid options for '${qid}'.`);
      }
      answers[qid] = {
        choice: ans.choice,
        probabilities: { ...ans.probabilities },
      };
    }
    calls.push({ state, answers, usage: callUsage });
    return answers;
  }

  const intentQ = checkEligibility
    ? choice(
        'Classify this message for a memory or rule store. Decide whether the speaker is stating ' +
        "their OWN ongoing/standard rule or preference (even if inspired by someone else's advice), " +
        'making a binding one-time or conditional override, requesting to remove/clear an existing rule, ' +
        "or making a non-binding remark. Past one-off anecdotes ('last summer', 'yesterday', 'at our first event'), " +
        "another person's own preferences ('my cousin prefers', 'our guest host likes'), " +
        "speculation/hypotheticals ('I might try', 'if we ever'), and questions are ALL ignore.",
        {
          standing_change: "A binding statement setting, changing, or restating the speaker's own ongoing/standard rule, fact, or preference.",
          scoped_override: "A binding instruction that applies ONLY to one specific upcoming event, trip, session, or subset/condition (e.g., 'just for this trip', 'for EU customers only'), without replacing the standing default.",
          withdraw: "A binding request to cancel, revoke, stop using, clear, erase, forget, want no default, or stop retaining an existing rule or preference (including 'if there is a saved X, delete it').",
          ignore: "Not a binding update: a past one-off event/anecdote, someone else's own preference (third party), a hypothetical/speculation, or a question.",
        },
      )
    : choice(
        'Classify whether this binding update establishes/changes a standing rule, applies only as a ' +
        'temporary or conditional override, or withdraws/cancels an existing rule.',
        {
          standing_change: 'A binding statement setting, changing, or restating an ongoing/standard rule or fact.',
          scoped_override: 'A binding instruction that applies ONLY to one specific event, time window, or subset/condition without replacing the standing default.',
          withdraw: 'A binding request to cancel, revoke, stop using, or withdraw an existing rule.',
        },
      );

  const intent = (await ask({ update }, { intent: intentQ })).intent.choice;
  let result: SupersessionResult;

  if (intent === 'ignore') {
    result = { action: 'ignore', targets: [], scope: null, keep_original: true };
  } else if (list.length === 0) {
    if (intent === 'withdraw') {
      result = { action: 'withdraw', targets: [], scope: null, keep_original: true };
    } else if (intent === 'scoped_override') {
      const scopeQ = choice(
        'Is this scoped override temporary (one-off event/time window) or conditional (specific subset/region/condition)?',
        {
          temporary: 'Applies only to a specific trip, event, session, or short time window.',
          conditional: 'Applies only to a specific subset, region, or condition.',
        },
      );
      const scope = (await ask({ update }, { scope: scopeQ })).scope.choice as 'temporary' | 'conditional';
      result = { action: 'override', targets: [], scope, keep_original: true };
    } else {
      result = { action: 'new_fact', targets: [], scope: null, keep_original: true };
    }
  } else {
    const recordMap: Record<string, string> = {};
    list.forEach((text, i) => { recordMap[`r${i + 1}`] = text; });

    const matchQuestions: Record<string, ChoiceQuestion<Record<'same' | 'different' | 'uncertain', string>>> = {};
    for (const [rid, text] of Object.entries(recordMap)) {
      matchQuestions[rid] = choice(
        `Does the new update target the exact same specific attribute or rule as record ${rid} (${JSON.stringify(text)})? ` +
        'A temporary or conditional exception to a general rule still targets that rule. ' +
        'Choose different if they describe different attributes or properties of the same object ' +
        '(for example, color vs. material, shape vs. material, title color vs. background color, ' +
        'or two different durations) or unrelated subjects.',
        {
          same: 'Targets this exact rule or attribute: replaces, temporarily/conditionally overrides, withdraws, or restates it.',
          different: 'Unrelated subject, or a different attribute/property of the same object or topic.',
          uncertain: 'Genuinely ambiguous whether this record is the intended target.',
        },
      );
    }

    const matches = await ask({ update, existing_records: recordMap }, matchQuestions);
    const candidates = Object.keys(recordMap).filter(
      rid => matches[rid].choice === 'same' || matches[rid].choice === 'uncertain',
    );
    const matched: string[] = [];
    const ambiguous: string[] = [];

    const verifyQ = choice(
      'Compare ONLY the specific attribute or rule addressed by the update against candidate_record. ' +
      'If the update carves out a temporary or conditional exception (such as for one trip or one customer group) ' +
      'to the exact general rule in candidate_record, choose same_attribute. ' +
      'Even when both mention the same object or topic, choose different_attribute if they govern two distinct ' +
      'properties (such as color vs. material, shape vs. material, lid color vs. body material, title color vs. ' +
      'background color, or one timing/count rule vs. another).',
      {
        same_attribute: 'Exact same specific attribute or rule, including a temporary or conditional exception to that general rule.',
        different_attribute: 'Different attribute, property, part, or dimension of the same object or topic.',
        uncertain: 'Genuinely ambiguous whether both govern the exact same attribute.',
      },
    );

    for (const rid of candidates) {
      const verdict = (await ask({ update, candidate_record: recordMap[rid] }, { same_attribute: verifyQ }))
        .same_attribute.choice;
      if (verdict === 'same_attribute') matched.push(rid);
      else if (verdict === 'uncertain') ambiguous.push(rid);
    }

    if (ambiguous.length > 0 && matched.length === 0) {
      result = { action: 'uncertain', targets: [], scope: null, keep_original: true };
    } else if (intent === 'withdraw') {
      if (matched.length === 0) {
        result = { action: 'withdraw', targets: [], scope: null, keep_original: true };
      } else {
        const matchedRecords = Object.fromEntries(matched.map(rid => [rid, recordMap[rid]]));
        const scopeQ = choice(
          'Is this withdrawal permanent going forward, temporary for one event/time window, or conditional on a specific subset?',
          {
            permanent: 'Permanently cancels or revokes the matched record(s) going forward.',
            temporary: 'Suspends the matched record(s) only for a specific one-off event or time window.',
            conditional: 'Suspends the matched record(s) only for a specific subset or condition.',
          },
        );
        const scope = (await ask({ update, matched_records: matchedRecords }, { scope: scopeQ }))
          .scope.choice as 'permanent' | 'temporary' | 'conditional';
        result = { action: 'withdraw', targets: matched, scope, keep_original: scope !== 'permanent' };
      }
    } else if (intent === 'scoped_override') {
      const scopeQ = choice(
        'Is this scoped override temporary (one-off event, trip, or short time window) or conditional (specific subset, region, or condition)?',
        {
          temporary: 'Overrides only for a specific trip, event, session, or short time window; original default stands afterward.',
          conditional: 'Overrides only for a specific subset, region, or condition; original rule applies elsewhere.',
        },
      );
      const state: Record<string, JsonValue> = matched.length > 0
        ? { update, matched_records: Object.fromEntries(matched.map(rid => [rid, recordMap[rid]])) }
        : { update };
      const scope = (await ask(state, { scope: scopeQ })).scope.choice as 'temporary' | 'conditional';
      result = { action: 'override', targets: matched, scope, keep_original: true };
    } else if (matched.length === 0) {
      result = { action: 'new_fact', targets: [], scope: null, keep_original: true };
    } else {
      const matchedRecords = Object.fromEntries(matched.map(rid => [rid, recordMap[rid]]));
      const effectQ = choice(
        'How does the new update affect the matched existing record(s)? ' +
        'Distinguish permanent replacement (supplies a new value/rule), withdrawal (cancels or stops the old rule without a new value), ' +
        'and temporary or conditional overrides that leave the original default intact.',
        {
          replace: 'Permanently replaces the matched record(s) going forward with a new value or rule.',
          withdraw: 'Cancels, stops, or revokes the matched record(s) without supplying a replacement value.',
          temporary_override: 'Overrides the matched record(s) only for a specific trip, event, or short time window; keep the original default.',
          conditional_override: 'Overrides the matched record(s) only for a specific subset, region, or condition; the original still applies elsewhere.',
          duplicate: 'Restates the same fact or rule with no material change.',
          uncertain: 'Ambiguous whether this permanently replaces the record or only overrides it narrowly.',
        },
      );
      const effect = (await ask({ update, matched_records: matchedRecords }, { effect: effectQ })).effect.choice;
      const mapping: Record<string, SupersessionResult> = {
        replace: { action: 'replace', targets: matched, scope: 'permanent', keep_original: false },
        withdraw: { action: 'withdraw', targets: matched, scope: 'permanent', keep_original: false },
        temporary_override: { action: 'override', targets: matched, scope: 'temporary', keep_original: true },
        conditional_override: { action: 'override', targets: matched, scope: 'conditional', keep_original: true },
        duplicate: { action: 'duplicate', targets: matched, scope: null, keep_original: true },
        uncertain: { action: 'uncertain', targets: [], scope: null, keep_original: true },
      };
      result = mapping[effect];
    }
  }

  return {
    model,
    result,
    calls,
    usage: aggregateUsage(calls),
  };
}
