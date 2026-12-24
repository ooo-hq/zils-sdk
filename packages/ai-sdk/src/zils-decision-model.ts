import {
  type Experimental_DecisionModelV4,
  type Experimental_DecisionModelV4Answer,
  type Experimental_DecisionModelV4CallOptions,
  type Experimental_DecisionModelV4Question,
  type Experimental_DecisionModelV4Result,
  type JSONObject,
  type JSONValue,
  type SharedV4Warning,
  InvalidArgumentError,
  UnsupportedFunctionalityError,
} from '@ai-sdk/provider';
import {
  type FetchFunction,
  type Resolvable,
  WORKFLOW_DESERIALIZE,
  WORKFLOW_SERIALIZE,
  combineHeaders,
  createJsonResponseHandler,
  loadApiKey,
  postJsonToApi,
  resolve,
  serializeModelOptions,
  withUserAgentSuffix,
} from '@ai-sdk/provider-utils';
import {
  VERSION,
  ZILS_MAX_CHOICE_OPTIONS,
  ZILS_MAX_SCORE_LEVELS,
  resolveSystemOneURL,
  validateZilsApiKey,
  validateZilsBaseURL,
  validateZilsModelId,
  zilsDecisionResponseSchema,
  zilsFailedResponseHandler,
} from './zils-decision-api.js';

export interface ZilsDecisionModelConfig {
  readonly provider: string;
  readonly baseURL: string;
  readonly headers?: Resolvable<Record<string, string | undefined>>;
  readonly fetch?: FetchFunction;
  readonly timeout?: number;
}

export interface ZilsDecisionProviderMetadata {
  readonly billableInputTokens?: number;
  readonly confidence: Record<string, number>;
  readonly legend: Record<string, Record<string, JSONValue>>;
}

function makeNoRedirectFetch(baseFetch?: FetchFunction): FetchFunction {
  const transport = baseFetch ?? globalThis.fetch;
  return (input, init) => transport(input, { ...init, redirect: 'error' });
}

function combineAbortSignal(
  callerSignal: AbortSignal | undefined,
  timeoutMs: number | undefined,
): AbortSignal | undefined {
  if (timeoutMs == null) return callerSignal;
  const timeoutSignal = AbortSignal.timeout(timeoutMs);
  return callerSignal ? AbortSignal.any([callerSignal, timeoutSignal]) : timeoutSignal;
}

function convertState(state: Experimental_DecisionModelV4CallOptions['state']): JSONValue {
  if (state.length === 0) {
    throw new InvalidArgumentError({
      argument: 'state',
      message: 'Zils decision state must contain at least one text or json part.',
    });
  }
  const parts: Array<{ readonly type: 'text'; readonly text: string } | { readonly type: 'json'; readonly value: JSONValue }> = [];
  for (const part of state) {
    if (part.type === 'file') {
      throw new UnsupportedFunctionalityError({
        functionality: `Zils decision file input (${part.mediaType})`,
        message: 'Zils decision models accept text and JSON state only; file and image parts are not supported.',
      });
    }
    parts.push(part);
  }
  if (parts.length === 1) {
    const only = parts[0];
    if (only.type === 'json') {
      if (only.value !== null && (typeof only.value === 'object' || typeof only.value === 'string')) {
        return only.value;
      }
      return JSON.stringify(only.value);
    }
    return only.text;
  }
  return parts
    .map((part) => (part.type === 'text' ? part.text : JSON.stringify(part.value)))
    .join('\n');
}

function convertQuestion(
  id: string,
  question: Experimental_DecisionModelV4Question,
): Record<string, unknown> {
  if (question.type === 'box') {
    throw new UnsupportedFunctionalityError({
      functionality: `Zils decision box question (${id})`,
      message: 'Zils decision models do not support box questions.',
    });
  }
  if (question.type === 'choice') {
    const count = Object.keys(question.criteria).length;
    if (count === 0 || count > ZILS_MAX_CHOICE_OPTIONS) {
      throw new InvalidArgumentError({
        argument: `questions.${id}.criteria`,
        message: `Zils Choice questions require 1 to ${ZILS_MAX_CHOICE_OPTIONS} options.`,
      });
    }
    const payload: Record<string, unknown> = {
      type: 'choice',
      criteria: question.criteria,
    };
    if (question.instructions !== undefined) {
      payload.instructions = question.instructions;
    }
    return payload;
  }
  if (question.type === 'score') {
    if (
      question.criteria.length === 0 ||
      question.criteria.length > ZILS_MAX_SCORE_LEVELS ||
      question.criteria.some((level) => level == null)
    ) {
      throw new InvalidArgumentError({
        argument: `questions.${id}.criteria`,
        message: `Zils Score questions require 1 to ${ZILS_MAX_SCORE_LEVELS} non-null levels.`,
      });
    }
    const payload: Record<string, unknown> = {
      type: 'score',
      criteria: question.criteria,
    };
    if (question.instructions !== undefined) {
      payload.instructions = question.instructions;
    }
    return payload;
  }
  const payload: Record<string, unknown> = { type: 'noul' };
  if (question.instructions !== undefined) {
    payload.instructions = question.instructions;
  }
  if (question.criteria !== undefined) {
    payload.criteria = question.criteria;
  }
  return payload;
}

export class ZilsDecisionModel implements Experimental_DecisionModelV4 {
  readonly specificationVersion = 'v4' as const;
  readonly supportedQuestionTypes = ['choice', 'score', 'boolean'] as const;
  readonly modelId: string;
  private readonly config: ZilsDecisionModelConfig;

  constructor(modelId: string, config: ZilsDecisionModelConfig) {
    this.modelId = validateZilsModelId(modelId);
    if (config.timeout !== undefined && (!Number.isFinite(config.timeout) || config.timeout <= 0)) {
      throw new InvalidArgumentError({
        argument: 'timeout',
        message: 'Timeout must be a positive finite number of milliseconds.',
      });
    }
    this.config = {
      ...config,
      baseURL: validateZilsBaseURL(config.baseURL),
    };
  }

  get provider(): string {
    return this.config.provider;
  }

  static [WORKFLOW_SERIALIZE](model: ZilsDecisionModel) {
    return serializeModelOptions({
      modelId: model.modelId,
      config: model.config,
    });
  }

  static [WORKFLOW_DESERIALIZE](options: {
    modelId: string;
    config: ZilsDecisionModelConfig;
  }): ZilsDecisionModel {
    return new ZilsDecisionModel(options.modelId, options.config);
  }

  async doDecide({
    state,
    questions,
    maxOutputTokens,
    reasoning,
    headers,
    abortSignal,
    providerOptions,
  }: Experimental_DecisionModelV4CallOptions): Promise<Experimental_DecisionModelV4Result> {
    const entries = Object.entries(questions);
    if (entries.length === 0) {
      throw new InvalidArgumentError({
        argument: 'questions',
        message: 'Zils decision requests require at least one question.',
      });
    }

    const wireQuestions: Record<string, unknown> = {};
    for (const [id, question] of entries) {
      wireQuestions[id] = convertQuestion(id, question);
    }

    const requestState = convertState(state);

    const warnings: SharedV4Warning[] = [];
    for (const option of Object.keys(providerOptions?.zils ?? {})) {
      warnings.push({
        type: 'unsupported',
        feature: `providerOptions.zils.${option}`,
      });
    }
    if (maxOutputTokens != null) {
      warnings.push({
        type: 'unsupported',
        feature: 'maxOutputTokens',
      });
    }
    if (reasoning != null) {
      warnings.push({
        type: 'unsupported',
        feature: 'reasoning',
      });
    }

    const modelHeaders =
      this.config.headers === undefined
        ? {
            Authorization: `Bearer ${validateZilsApiKey(
              loadApiKey({
                apiKey: undefined,
                environmentVariableName: 'ZILS_API_KEY',
                description: 'Zils',
              }),
            )}`,
          }
        : await resolve(this.config.headers);

    const { value: response, rawValue, responseHeaders } = await postJsonToApi({
      url: resolveSystemOneURL(this.config.baseURL),
      headers: withUserAgentSuffix(
        combineHeaders(modelHeaders, headers),
        `zils-ai-sdk/${VERSION}`,
      ),
      body: {
        model: this.modelId,
        state: requestState,
        questions: wireQuestions,
      },
      abortSignal: combineAbortSignal(abortSignal, this.config.timeout),
      fetch: makeNoRedirectFetch(this.config.fetch),
      failedResponseHandler: zilsFailedResponseHandler,
      successfulResponseHandler: createJsonResponseHandler(zilsDecisionResponseSchema),
    });

    const answers: Record<string, Experimental_DecisionModelV4Answer> = {};
    const confidence: Record<string, number> = {};
    const legend: Record<string, JSONObject> = {};

    for (const [id, answer] of Object.entries(response.answers)) {
      if (answer.type === 'noul') {
        answers[id] = {
          type: 'boolean',
          probability: answer.noul,
        };
      } else if (answer.type === 'choice') {
        answers[id] = {
          type: 'choice',
          choice: answer.choice,
          probabilities: answer.probabilities,
        };
        if (answer.confidence != null) {
          confidence[id] = answer.confidence;
        }
      } else {
        answers[id] = {
          type: 'score',
          score: answer.score,
          probabilities: answer.probabilities,
        };
        if (answer.confidence != null) {
          confidence[id] = answer.confidence;
        }
        if (answer.legend != null) {
          legend[id] = answer.legend as JSONObject;
        }
      }
    }

    const zilsMeta: JSONObject = {
      confidence,
      legend,
    };
    if (response.usage?.billable_input_tokens != null) {
      zilsMeta.billableInputTokens = response.usage.billable_input_tokens;
    }

    return {
      answers,
      usage: {
        inputTokens: response.usage?.input_tokens ?? undefined,
        outputTokens: response.usage?.output_tokens ?? undefined,
      },
      warnings,
      providerMetadata: {
        zils: zilsMeta,
      },
      response: {
        modelId: response.model ?? this.modelId,
        headers: responseHeaders,
        body: rawValue,
      },
    };
  }
}
