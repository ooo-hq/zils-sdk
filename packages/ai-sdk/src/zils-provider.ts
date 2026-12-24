import {
  type EmbeddingModelV4,
  type Experimental_DecisionModelV4,
  type ImageModelV4,
  type LanguageModelV4,
  type ProviderV4,
  NoSuchModelError,
} from '@ai-sdk/provider';
import {
  type FetchFunction,
  type Resolvable,
  loadApiKey,
  loadOptionalSetting,
  resolveWith,
  withoutTrailingSlash,
} from '@ai-sdk/provider-utils';
import {
  ZILS_DEFAULT_BASE_URL,
  ZILS_DEFAULT_MODEL,
  validateZilsApiKey,
  validateZilsBaseURL,
} from './zils-decision-api.js';
import { ZilsDecisionModel } from './zils-decision-model.js';

export type ZilsDecisionModelId =
  | 'zils-shared'
  | 'zils-approve'
  | 'zils-clarify'
  | 'zils-verify'
  | 'zils-commit'
  | (string & {});

export interface ZilsProviderSettings {
  /** Zils API key. Defaults to `process.env.ZILS_API_KEY`. */
  readonly apiKey?: Resolvable<string | undefined>;
  /** Zils decision API base URL. Defaults to `ZILS_BASE_URL` or `https://training.zils.ai/decision`. */
  readonly baseURL?: string;
  /** Default model ID used when calling `zils.decisionModel()` without an argument. */
  readonly defaultModel?: ZilsDecisionModelId;
  /** Additional HTTP headers included on every request. */
  readonly headers?: Record<string, string>;
  /** Custom fetch implementation (always wrapped with `redirect: 'error'`). */
  readonly fetch?: FetchFunction;
  /** Optional request timeout in milliseconds. */
  readonly timeout?: number;
}

export interface ZilsProvider extends ProviderV4 {
  (modelId?: ZilsDecisionModelId): Experimental_DecisionModelV4;
  decisionModel(modelId?: ZilsDecisionModelId): Experimental_DecisionModelV4;
  languageModel(modelId: string): LanguageModelV4;
  embeddingModel(modelId: string): EmbeddingModelV4;
  imageModel(modelId: string): ImageModelV4;
}

function defaultModelId(configured?: string): string {
  return (
    loadOptionalSetting({
      settingValue: configured,
      environmentVariableName: 'ZILS_DEFAULT_MODEL',
    }) ?? ZILS_DEFAULT_MODEL
  );
}

export function createZils(options: ZilsProviderSettings = {}): ZilsProvider {
  const configuredBaseURL =
    withoutTrailingSlash(
      loadOptionalSetting({
        settingValue: options.baseURL,
        environmentVariableName: 'ZILS_BASE_URL',
      }),
    ) ?? ZILS_DEFAULT_BASE_URL;
  const baseURL = validateZilsBaseURL(configuredBaseURL);

  const headers = () =>
    resolveWith(options.apiKey, (apiKey) => ({
      Authorization: `Bearer ${validateZilsApiKey(
        loadApiKey({
          apiKey,
          environmentVariableName: 'ZILS_API_KEY',
          description: 'Zils',
        }),
      )}`,
      ...options.headers,
    }));

  const decisionModel = (modelId?: ZilsDecisionModelId): Experimental_DecisionModelV4 =>
    new ZilsDecisionModel(modelId ?? defaultModelId(options.defaultModel), {
      provider: 'zils.decision',
      baseURL,
      headers,
      fetch: options.fetch,
      timeout: options.timeout,
    });

  const provider = function (modelId?: ZilsDecisionModelId): Experimental_DecisionModelV4 {
    return decisionModel(modelId);
  } as ZilsProvider;

  Object.defineProperty(provider, 'specificationVersion', {
    value: 'v4' as const,
    enumerable: true,
  });
  provider.decisionModel = decisionModel;
  provider.languageModel = (modelId: string) => {
    throw new NoSuchModelError({ modelId, modelType: 'languageModel' });
  };
  provider.embeddingModel = (modelId: string) => {
    throw new NoSuchModelError({ modelId, modelType: 'embeddingModel' });
  };
  provider.imageModel = (modelId: string) => {
    throw new NoSuchModelError({ modelId, modelType: 'imageModel' });
  };

  return provider;
}

export const zils: ZilsProvider = createZils();
