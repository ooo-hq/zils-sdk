import { InvalidArgumentError } from '@ai-sdk/provider';
import {
  createJsonErrorResponseHandler,
  lazySchema,
  zodSchema,
} from '@ai-sdk/provider-utils';
import { z } from 'zod/v4';

export const VERSION = '0.1.0';
export const ZILS_DEFAULT_BASE_URL = 'https://training.zils.ai/decision';
export const ZILS_DEFAULT_MODEL = 'zils-shared';
export const ZILS_MAX_CHOICE_OPTIONS = 255;
export const ZILS_MAX_SCORE_LEVELS = 10;

export function validateZilsBaseURL(value: string): string {
  let parsed: URL;
  try {
    parsed = new URL(value);
  } catch {
    throw new InvalidArgumentError({
      argument: 'baseURL',
      message: 'Use a valid HTTPS base URL.',
    });
  }
  const loopback =
    parsed.hostname === 'localhost' ||
    parsed.hostname === '[::1]' ||
    /^127(?:\.\d{1,3}){3}$/.test(parsed.hostname);
  if (
    (parsed.protocol !== 'https:' && !(parsed.protocol === 'http:' && loopback)) ||
    parsed.username ||
    parsed.password ||
    parsed.search ||
    parsed.hash ||
    /\s/.test(value) ||
    parsed.port === '0'
  ) {
    throw new InvalidArgumentError({
      argument: 'baseURL',
      message:
        'Use an HTTPS base URL without credentials, query, or fragment; HTTP is allowed only on loopback.',
    });
  }
  return parsed.href.replace(/\/+$/, '');
}

export function resolveSystemOneURL(baseURL: string): string {
  const clean = validateZilsBaseURL(baseURL);
  return clean.endsWith('/v1') ? `${clean}/systemone` : `${clean}/v1/systemone`;
}

export function validateZilsApiKey(apiKey: string): string {
  if (!/^[\x21-\x7E]+$/.test(apiKey)) {
    throw new InvalidArgumentError({
      argument: 'apiKey',
      message: 'Set ZILS_API_KEY to a nonempty API key without whitespace.',
    });
  }
  return apiKey;
}

export function validateZilsModelId(modelId: string): string {
  if (!modelId.trim() || modelId.length > 128) {
    throw new InvalidArgumentError({
      argument: 'modelId',
      message: 'Model must contain 1–128 characters.',
    });
  }
  return modelId;
}

export const zilsDecisionResponseSchema = lazySchema(() =>
  zodSchema(
    z.object({
      model: z.string().nullish(),
      answers: z.record(
        z.string(),
        z.discriminatedUnion('type', [
          z.object({
            type: z.literal('choice'),
            choice: z.string(),
            probabilities: z.record(z.string(), z.number()),
            confidence: z.number().nullish(),
          }),
          z.object({
            type: z.literal('score'),
            score: z.number(),
            probabilities: z.record(z.string(), z.number()),
            confidence: z.number().nullish(),
            legend: z.record(z.string(), z.json()).nullish(),
          }),
          z.object({
            type: z.literal('noul'),
            noul: z.number(),
          }),
        ]),
      ),
      usage: z
        .object({
          input_tokens: z.number().nullish(),
          output_tokens: z.number().nullish(),
          billable_input_tokens: z.number().nullish(),
        })
        .nullish(),
    }),
  ),
);

export const zilsFailedResponseHandler = createJsonErrorResponseHandler({
  errorSchema: z.object({
    message: z.string().nullish(),
    detail: z.unknown().nullish(),
    error: z
      .union([z.string(), z.object({ message: z.string().nullish() })])
      .nullish(),
    error_type: z.string().nullish(),
  }),
  errorToMessage: (error) =>
    error.message ??
    (typeof error.error === 'string' ? error.error : error.error?.message) ??
    (typeof error.detail === 'string'
      ? error.detail
      : error.detail !== undefined && error.detail !== null
        ? JSON.stringify(error.detail)
        : undefined) ??
    error.error_type ??
    'Zils decision request failed',
});
