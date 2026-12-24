import type { EntryType, Questions, RequestOptions } from '@typesafe-ai/sdk';
import type { SystemOneResult, Usage, ZilsClient } from './index.js';

export type CascadeSource = 'zils' | 'fallback' | 'abstained' | 'circuit_open';
export type CascadeMetric = 'confidence' | 'max_prob';

export interface CalibrationProfile {
  readonly thresholds: Readonly<Record<string, number>>;
  readonly model?: string;
  readonly metric?: CascadeMetric;
  readonly targetAgreement?: number;
}

export interface DriftBreakerOptions {
  readonly window?: number;
  readonly maxErrorRate?: number;
  readonly minSamples?: number;
  readonly spotCheckRate?: number;
  readonly rng?: () => number;
}

export class DriftBreaker {
  readonly window: number;
  readonly maxErrorRate: number;
  readonly minSamples: number;
  readonly spotCheckRate: number;
  private readonly rng: () => number;
  private readonly outcomes: boolean[] = [];
  private _tripped = false;

  constructor(options: DriftBreakerOptions = {}) {
    const window = options.window ?? 50;
    const minSamples = options.minSamples ?? 10;
    const maxErrorRate = options.maxErrorRate ?? 0.05;
    const spotCheckRate = options.spotCheckRate ?? 0.05;
    if (!Number.isInteger(window) || window < 1) {
      throw new Error('DriftBreaker window must be a positive integer.');
    }
    if (!Number.isInteger(minSamples) || minSamples < 1) {
      throw new Error('DriftBreaker minSamples must be a positive integer.');
    }
    this.window = window;
    this.minSamples = minSamples;
    this.maxErrorRate = validateThreshold(maxErrorRate, 'maxErrorRate');
    this.spotCheckRate = validateThreshold(spotCheckRate, 'spotCheckRate');
    this.rng = options.rng ?? Math.random;
  }

  get tripped(): boolean {
    return this._tripped;
  }

  get samples(): number {
    return this.outcomes.length;
  }

  get errorRate(): number {
    if (this.outcomes.length === 0) return 0;
    const errs = this.outcomes.filter(ok => !ok).length;
    return errs / this.outcomes.length;
  }

  shouldSpotCheck(): boolean {
    return this.spotCheckRate > 0 && this.rng() < this.spotCheckRate;
  }

  record(agreed: boolean): boolean {
    this.outcomes.push(Boolean(agreed));
    if (this.outcomes.length > this.window) {
      this.outcomes.shift();
    }
    if (this.outcomes.length >= this.minSamples && this.errorRate > this.maxErrorRate) {
      this._tripped = true;
    }
    return this._tripped;
  }

  reset(): void {
    this.outcomes.length = 0;
    this._tripped = false;
  }
}

export function calibrationProfileFromFitReport(
  report: {
    model?: unknown;
    target?: unknown;
    questions?: Record<string, { status?: unknown; threshold?: unknown }>;
  },
  options: { defaultThreshold?: number; metric?: CascadeMetric } = {},
): CalibrationProfile {
  const defaultThreshold = validateThreshold(options.defaultThreshold ?? 0.99, 'defaultThreshold');
  const metric = options.metric ?? 'confidence';
  if (metric !== 'confidence' && metric !== 'max_prob') {
    throw new Error("metric must be 'confidence' or 'max_prob'.");
  }
  if (!report || typeof report !== 'object' || !report.questions || Object.keys(report.questions).length === 0) {
    throw new Error("Fit report must include a nonempty 'questions' object.");
  }
  const thresholds: Record<string, number> = {};
  for (const [qid, info] of Object.entries(report.questions)) {
    if (info && info.status === 'ok' && typeof info.threshold === 'number' && Number.isFinite(info.threshold)) {
      thresholds[qid] = validateThreshold(info.threshold, `questions.${qid}.threshold`);
    } else {
      thresholds[qid] = defaultThreshold;
    }
  }
  return {
    thresholds,
    ...(typeof report.model === 'string' ? { model: report.model } : {}),
    metric,
    ...(typeof report.target === 'number' && report.target >= 0 && report.target <= 1
      ? { targetAgreement: report.target }
      : {}),
  };
}

export type CascadeFallback<Q extends Questions, F> = (
  state: EntryType,
  questions: Q,
  zilsResponse: SystemOneResult<Q> | undefined,
  abstained: string[],
) => F | Promise<F>;

export interface CascadeRequest<Q extends Questions, F = unknown> {
  readonly state: EntryType;
  readonly questions: Q;
  readonly model?: string;
  /** Confidence threshold in [0, 1], either uniform or per-question ID. Defaults to 0.80. */
  readonly abstainBelow?: number | Partial<Record<Extract<keyof Q, string>, number>>;
  /** Reusable calibration profile (e.g. from calibrationProfileFromFitReport). */
  readonly profile?: CalibrationProfile;
  /** Certainty metric for choice/score answers ('confidence' or 'max_prob'). Noul always uses max(p, 1-p). */
  readonly metric?: CascadeMetric;
  /** Optional fallback invoked when abstained, spot-checked, or circuit breaker is open. */
  readonly fallback?: CascadeFallback<Q, F>;
  /** Optional rolling spot-check drift breaker. */
  readonly driftBreaker?: DriftBreaker;
  /** Agreement comparator used when driftBreaker samples a confident Zils response. */
  readonly agree?: (zilsResponse: SystemOneResult<Q>, fallbackResult: F) => boolean;
}

export interface CascadeResult<
  Q extends Questions,
  F = unknown,
  SourceT extends CascadeSource = CascadeSource,
  RespT extends SystemOneResult<Q> | undefined = SystemOneResult<Q> | undefined,
> {
  readonly source: SourceT;
  readonly abstained: string[];
  readonly confidences: Record<string, number>;
  readonly zilsResponse: RespT;
  readonly fallbackResult: F | undefined;
  readonly model: string | undefined;
  readonly usage: Usage | undefined;
  readonly spotChecked: boolean;
  readonly spotCheckAgreed: boolean | undefined;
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
  profile: CalibrationProfile | undefined,
): Record<string, number> {
  const keys = Object.keys(questions);
  if (keys.length === 0) {
    throw new Error('cascade requires at least one question.');
  }
  if (profile !== undefined && abstainBelow === undefined) {
    const out: Record<string, number> = {};
    for (const key of keys) {
      if (Object.prototype.hasOwnProperty.call(profile.thresholds, key)) {
        out[key] = validateThreshold(profile.thresholds[key], `profile.thresholds.${key}`);
      }
    }
    return out;
  }
  const eff = abstainBelow === undefined ? 0.8 : abstainBelow;
  if (typeof eff === 'number') {
    const cutoff = validateThreshold(eff, 'abstainBelow');
    return Object.fromEntries(keys.map(key => [key, cutoff]));
  }
  const allowed = new Set(keys);
  const out: Record<string, number> = {};
  for (const [key, value] of Object.entries(eff)) {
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
 * falls below `abstainBelow` (or `profile`) or a `driftBreaker` trips open.
 */
export async function cascade<const Q extends Questions, F = undefined>(
  client: Pick<ZilsClient, 'systemOne'>,
  request: CascadeRequest<Q, F> & { readonly driftBreaker: DriftBreaker },
  options?: RequestOptions,
): Promise<CascadeResult<Q, F, CascadeSource, SystemOneResult<Q> | undefined>>;
export async function cascade<const Q extends Questions, F = undefined>(
  client: Pick<ZilsClient, 'systemOne'>,
  request: CascadeRequest<Q, F> & { readonly driftBreaker?: undefined },
  options?: RequestOptions,
): Promise<CascadeResult<Q, F, 'zils' | 'fallback' | 'abstained', SystemOneResult<Q>>>;
export async function cascade<const Q extends Questions, F = undefined>(
  client: Pick<ZilsClient, 'systemOne'>,
  request: CascadeRequest<Q, F>,
  options?: RequestOptions,
): Promise<CascadeResult<Q, F>>;
export async function cascade<const Q extends Questions, F = undefined>(
  client: Pick<ZilsClient, 'systemOne'>,
  request: CascadeRequest<Q, F>,
  options?: RequestOptions,
): Promise<CascadeResult<Q, F>> {
  const metric: CascadeMetric = request.metric ?? request.profile?.metric ?? 'confidence';
  if (metric !== 'confidence' && metric !== 'max_prob') {
    throw new Error("metric must be 'confidence' or 'max_prob'.");
  }
  const thresholds = resolveThresholds(request.questions, request.abstainBelow, request.profile);

  if (request.driftBreaker?.tripped) {
    const allQids = Object.keys(request.questions);
    const fallbackResult = request.fallback
      ? await request.fallback(request.state, request.questions, undefined, allQids)
      : undefined;
    return {
      source: 'circuit_open',
      abstained: allQids,
      confidences: {},
      zilsResponse: undefined,
      fallbackResult,
      model: undefined,
      usage: undefined,
      spotChecked: false,
      spotCheckAgreed: undefined,
    };
  }

  const effectiveModel = request.model ?? request.profile?.model;
  const zilsResponse = await client.systemOne(
    {
      state: request.state,
      questions: request.questions,
      ...(effectiveModel !== undefined ? { model: effectiveModel } : {}),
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
    if (
      request.driftBreaker &&
      request.fallback &&
      request.agree &&
      request.driftBreaker.shouldSpotCheck()
    ) {
      const fallbackResult = await request.fallback(
        request.state,
        request.questions,
        zilsResponse,
        [],
      );
      const matched = Boolean(request.agree(zilsResponse, fallbackResult));
      request.driftBreaker.record(matched);
      return {
        source: 'zils',
        abstained,
        confidences,
        zilsResponse,
        fallbackResult,
        model: zilsResponse.model,
        usage: zilsResponse.usage,
        spotChecked: true,
        spotCheckAgreed: matched,
      };
    }
    return {
      source: 'zils',
      abstained,
      confidences,
      zilsResponse,
      fallbackResult: undefined,
      model: zilsResponse.model,
      usage: zilsResponse.usage,
      spotChecked: false,
      spotCheckAgreed: undefined,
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
      spotChecked: false,
      spotCheckAgreed: undefined,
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
    spotChecked: false,
    spotCheckAgreed: undefined,
  };
}
