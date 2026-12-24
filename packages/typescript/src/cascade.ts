import type { EntryType, Questions, RequestOptions } from '@typesafe-ai/sdk';
import type { SystemOneResult, Usage, ZilsClient } from './index.js';

export type CascadeSource = 'zils' | 'fallback' | 'abstained';
export type CascadeMetric = 'confidence' | 'max_prob';

export type CascadeFallback<Q extends Questions, F> = (
  state: EntryType,
  questions: Q,
  zilsResponse: SystemOneResult<Q>,
  abstained: string[],
) => F | Promise<F>;

export interface CascadeRequest<Q extends Questions, F = unknown> {
  readonly state: EntryType;
  readonly questions: Q;
  readonly model?: string;
  /** Confidence threshold in [0, 1], either uniform or per-question ID. Defaults to 0.80. */
  readonly abstainBelow?: number | Partial<Record<Extract<keyof Q, string>, number>>;
  /** Certainty metric for choice/score answers ('confidence' or 'max_prob'). Noul always uses max(p, 1-p). */
  readonly metric?: CascadeMetric;
  /** Optional fallback invoked only when one or more questions fall below abstainBelow. */
  readonly fallback?: CascadeFallback<Q, F>;
}

export interface CascadeResult<Q extends Questions, F = unknown> {
  readonly source: CascadeSource;
  readonly abstained: string[];
  readonly confidences: Record<string, number>;
  readonly zilsResponse: SystemOneResult<Q>;
  readonly fallbackResult: F | undefined;
  readonly model: string;
  readonly usage: Usage;
}

function validateThreshold(value: unknown, label: string): number {
  if (typeof value !== 'number' || !Number.isFinite(value) || value < 0 || value > 1) {
    throw new Error(`${label} must be a number between 0 and 1.`);
  }
  return value;
}

function resolveThresholds<Q extends Questions>(
  questions: Q,
  abstainBelow: CascadeRequest<Q>['abstainBelow'],
): Record<string, number> {
  const keys = Object.keys(questions);
  if (keys.length === 0) {
    throw new Error('cascade requires at least one question.');
  }
  if (abstainBelow === undefined) {
    return Object.fromEntries(keys.map((key) => [key, 0.8]));
  }
  if (typeof abstainBelow === 'number') {
    const cutoff = validateThreshold(abstainBelow, 'abstainBelow');
    return Object.fromEntries(keys.map((key) => [key, cutoff]));
  }
  const allowed = new Set(keys);
  const out: Record<string, number> = {};
  for (const [key, value] of Object.entries(abstainBelow)) {
    if (value === undefined) continue;
    if (!allowed.has(key)) {
      throw new Error(`abstainBelow contains unknown question: ${key}.`);
    }
    out[key] = validateThreshold(value, `abstainBelow.${key}`);
  }
  return out;
}

function answerCertainty(answer: Record<string, unknown>, metric: CascadeMetric): number {
  if (answer.type === 'noul' && typeof answer.noul === 'number') {
    return Math.max(answer.noul, 1 - answer.noul);
  }
  if (metric === 'max_prob' && answer.probabilities && typeof answer.probabilities === 'object') {
    const vals = Object.values(answer.probabilities as Record<string, unknown>).filter(
      (v): v is number => typeof v === 'number',
    );
    if (vals.length > 0) return Math.max(...vals);
  }
  if (typeof answer.confidence === 'number') {
    return answer.confidence;
  }
  return 0;
}

/**
 * Run one paid Zils decision call and defer to `fallback` only if any question
 * falls below `abstainBelow`. Preserves the full Zils response and billable usage.
 */
export async function cascade<const Q extends Questions, F = undefined>(
  client: Pick<ZilsClient, 'systemOne'>,
  request: CascadeRequest<Q, F>,
  options?: RequestOptions,
): Promise<CascadeResult<Q, F>> {
  const metric = request.metric ?? 'confidence';
  if (metric !== 'confidence' && metric !== 'max_prob') {
    throw new Error("metric must be 'confidence' or 'max_prob'.");
  }
  const thresholds = resolveThresholds(request.questions, request.abstainBelow);
  const zilsResponse = await client.systemOne(
    {
      state: request.state,
      questions: request.questions,
      ...(request.model !== undefined ? { model: request.model } : {}),
    },
    options,
  );
  const confidences: Record<string, number> = {};
  const abstained: string[] = [];
  for (const [id, answer] of Object.entries(
    zilsResponse.answers as unknown as Record<string, Record<string, unknown>>,
  )) {
    const certainty = answerCertainty(answer, metric);
    confidences[id] = certainty;
    const cutoff = thresholds[id];
    if (cutoff !== undefined && certainty < cutoff) {
      abstained.push(id);
    }
  }
  if (abstained.length === 0) {
    return {
      source: 'zils',
      abstained,
      confidences,
      zilsResponse,
      fallbackResult: undefined,
      model: zilsResponse.model,
      usage: zilsResponse.usage,
    };
  }
  if (!request.fallback) {
    return {
      source: 'abstained',
      abstained,
      confidences,
      zilsResponse,
      fallbackResult: undefined,
      model: zilsResponse.model,
      usage: zilsResponse.usage,
    };
  }
  const fallbackResult = await request.fallback(
    request.state,
    request.questions,
    zilsResponse,
    abstained,
  );
  return {
    source: 'fallback',
    abstained,
    confidences,
    zilsResponse,
    fallbackResult,
    model: zilsResponse.model,
    usage: zilsResponse.usage,
  };
}
