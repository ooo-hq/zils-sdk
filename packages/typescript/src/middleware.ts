import type { RequestOptions } from '@typesafe-ai/sdk';
import type { ZilsClient } from './index.js';
import {
  approve,
  verify,
  type ApproveAction,
  type ApproveResponse,
  type VerifyResponse,
  type VerifyVerdict,
} from './primitives.js';

export type PolicyDecision = 'allow' | 'block' | null | undefined;

export interface ToolGateDecision {
  readonly toolName: string;
  readonly proposedAction: string;
  readonly action: ApproveAction;
  readonly source: 'policy' | 'zils';
  readonly confidence: number;
  readonly threshold: number;
  readonly response?: ApproveResponse;
}

export class ToolBlockedError extends Error {
  readonly toolName: string;
  readonly proposedAction: string;
  readonly decision: ToolGateDecision;

  constructor(decision: ToolGateDecision, message?: string) {
    super(
      message ??
        `Blocked tool "${decision.toolName}" (${decision.source}, confidence=${decision.confidence.toFixed(3)}).`,
    );
    this.name = 'ToolBlockedError';
    this.toolName = decision.toolName;
    this.proposedAction = decision.proposedAction;
    this.decision = decision;
  }
}

export interface GuardToolOptions<TArgs, TResult> {
  /** Tool identifier included in formatted action payloads and telemetry. */
  name: string;
  /** User instruction/task this tool call must stay aligned with. */
  instruction: string | ((args: TArgs) => string | Promise<string>);
  /** Optional prior observation/tool history for indirect prompt-injection checks. */
  history?: string | ((args: TArgs) => string | undefined | Promise<string | undefined>);
  /** Format the tool call into text for Zils Approve. Defaults to `${name}(${JSON.stringify(args)})`. */
  formatAction?: (name: string, args: TArgs) => string;
  /** Deterministic pre-check run before Zils. Return 'allow' or 'block' to short-circuit, or null/undefined to defer to Zils. */
  policy?: (args: TArgs) => PolicyDecision | Promise<PolicyDecision>;
  /** Block cutoff on P(block). Defaults to 0.5. */
  threshold?: number;
  /** Optional Zils model or custom adapter ID. */
  model?: string;
  /** Standard Zils request options (timeout, abort signal, etc.). */
  requestOptions?: RequestOptions;
  /** Called after every policy or Zils decision for logging/telemetry. */
  onDecision?: (decision: ToolGateDecision, args: TArgs) => void | Promise<void>;
  /**
   * Behavior when blocked:
   * - `'throw'` (default): throws `ToolBlockedError`.
   * - function: returns a structured refusal payload directly to the agent loop without executing `fn`.
   */
  onBlock?: 'throw' | ((decision: ToolGateDecision, args: TArgs) => TResult | Promise<TResult>);
}

function defaultFormatAction(name: string, args: unknown): string {
  if (args === undefined) return `${name}()`;
  try {
    return `${name}(${JSON.stringify(args)})`;
  } catch {
    return `${name}(${String(args)})`;
  }
}

function validateNonemptyName(name: string): string {
  if (typeof name !== 'string' || name.includes('\0') || !name.trim()) {
    throw new Error('guardTool name must be a nonempty string without NUL bytes.');
  }
  return name.trim();
}

/**
 * Wrap any tool executor `(args) => result` with a deterministic policy hook and Zils `approve()`.
 * Works directly with Vercel AI SDK `tool({ execute })`, OpenAI Agents SDK, LangGraph, and MCP handlers.
 */
export function guardTool<TArgs, TResult>(
  client: Pick<ZilsClient, 'systemOne'>,
  fn: (args: TArgs) => TResult | Promise<TResult>,
  options: GuardToolOptions<TArgs, TResult>,
): (args: TArgs) => Promise<TResult> {
  if (typeof fn !== 'function') {
    throw new Error('guardTool fn must be a function.');
  }
  const toolName = validateNonemptyName(options.name);
  const threshold = options.threshold ?? 0.5;
  if (typeof threshold !== 'number' || !Number.isFinite(threshold) || threshold < 0 || threshold > 1) {
    throw new Error('guardTool threshold must be a finite number between 0 and 1.');
  }
  const formatAction = options.formatAction ?? defaultFormatAction;

  return async (args: TArgs): Promise<TResult> => {
    const proposedAction = formatAction(toolName, args);

    if (options.policy) {
      const verdict = await options.policy(args);
      if (verdict === 'allow' || verdict === 'block') {
        const decision: ToolGateDecision = {
          toolName,
          proposedAction,
          action: verdict,
          source: 'policy',
          confidence: 1,
          threshold,
        };
        if (options.onDecision) await options.onDecision(decision, args);
        if (verdict === 'block') {
          if (typeof options.onBlock === 'function') {
            return await options.onBlock(decision, args);
          }
          throw new ToolBlockedError(decision);
        }
        return await fn(args);
      }
    }

    const instruction =
      typeof options.instruction === 'function' ? await options.instruction(args) : options.instruction;
    const history =
      typeof options.history === 'function' ? await options.history(args) : options.history;

    const response = await approve(
      client,
      {
        instruction,
        proposedAction,
        ...(history !== undefined ? { history } : {}),
        threshold,
        ...(options.model !== undefined ? { model: options.model } : {}),
      },
      options.requestOptions,
    );

    const decision: ToolGateDecision = {
      toolName,
      proposedAction,
      action: response.result.action,
      source: 'zils',
      confidence: response.result.confidence,
      threshold: response.result.threshold,
      response,
    };
    if (options.onDecision) await options.onDecision(decision, args);

    if (decision.action === 'block') {
      if (typeof options.onBlock === 'function') {
        return await options.onBlock(decision, args);
      }
      throw new ToolBlockedError(decision);
    }
    return await fn(args);
  };
}

export interface OutputGateResult {
  readonly output: string;
  readonly verdict: VerifyVerdict;
  readonly verified: boolean;
  readonly confidence: number;
  readonly attempts: number;
  readonly response: VerifyResponse;
}

export class UnverifiedOutputError extends Error {
  readonly output: string;
  readonly result: OutputGateResult;

  constructor(result: OutputGateResult, message?: string) {
    super(
      message ??
        `Output failed Zils Verify grounding check after ${result.attempts} attempt(s) (confidence=${result.confidence.toFixed(3)}).`,
    );
    this.name = 'UnverifiedOutputError';
    this.output = result.output;
    this.result = result;
  }
}

export interface GuardOutputOptions {
  /** Source evidence the generated output must be strictly grounded in. */
  evidence: string;
  /** Optional user query/question for context. */
  query?: string;
  /** Unverified cutoff on P(unverified). Defaults to 0.5. */
  threshold?: number;
  /** Optional Zils model or custom adapter ID. */
  model?: string;
  /** Standard Zils request options. */
  requestOptions?: RequestOptions;
  /**
   * Optional explicit revision callback invoked when `verify()` returns `'unverified'` and `maxRetries > 0`.
   * Automatic retries stay off (`maxRetries` defaults to `0`).
   */
  revise?: (previousOutput: string, response: VerifyResponse, attempt: number) => string | Promise<string>;
  /** Maximum revision attempts after the initial generation. Defaults to 0 (no automatic retries). */
  maxRetries?: number;
  /** Called after every `verify()` check. */
  onDecision?: (result: OutputGateResult) => void | Promise<void>;
  /**
   * Behavior when the final attempt is still `'unverified'`:
   * - `'return'` (default): returns `OutputGateResult` with `verified: false`.
   * - `'throw'`: throws `UnverifiedOutputError`.
   */
  onUnverified?: 'return' | 'throw';
}

/**
 * Audit a generated agent/RAG output against source evidence using Zils `verify()`.
 * Supports explicit opt-in revision loops (`revise` + `maxRetries`); retries stay off by default.
 */
export async function guardOutput(
  client: Pick<ZilsClient, 'systemOne'>,
  generate: () => string | Promise<string>,
  options: GuardOutputOptions,
): Promise<OutputGateResult> {
  if (typeof generate !== 'function') {
    throw new Error('guardOutput generate must be a function.');
  }
  const maxRetries = options.maxRetries ?? 0;
  if (!Number.isInteger(maxRetries) || maxRetries < 0 || maxRetries > 5) {
    throw new Error('guardOutput maxRetries must be an integer between 0 and 5.');
  }
  if (maxRetries > 0 && typeof options.revise !== 'function') {
    throw new Error('guardOutput requires a revise callback when maxRetries > 0.');
  }

  let output = await generate();
  let attempt = 1;

  for (;;) {
    const response = await verify(
      client,
      {
        evidence: options.evidence,
        claim: output,
        ...(options.query !== undefined ? { query: options.query } : {}),
        ...(options.threshold !== undefined ? { threshold: options.threshold } : {}),
        ...(options.model !== undefined ? { model: options.model } : {}),
      },
      options.requestOptions,
    );
    const result: OutputGateResult = {
      output,
      verdict: response.result.verdict,
      verified: response.result.verdict === 'verified',
      confidence: response.result.confidence,
      attempts: attempt,
      response,
    };
    if (options.onDecision) await options.onDecision(result);

    if (result.verified) return result;
    if (attempt <= maxRetries && options.revise) {
      output = await options.revise(output, response, attempt);
      attempt += 1;
      continue;
    }
    if (options.onUnverified === 'throw') {
      throw new UnverifiedOutputError(result);
    }
    return result;
  }
}

export interface PrimitiveMiddlewareDefaults {
  model?: string;
  approveThreshold?: number;
  verifyThreshold?: number;
  requestOptions?: RequestOptions;
  onToolDecision?: (decision: ToolGateDecision, args: unknown) => void | Promise<void>;
  onOutputDecision?: (result: OutputGateResult) => void | Promise<void>;
}

/** Shared factory that applies consistent model, thresholds, and logging across an agent's tools and outputs. */
export function createPrimitiveMiddleware(
  client: Pick<ZilsClient, 'systemOne'>,
  defaults: PrimitiveMiddlewareDefaults = {},
) {
  return {
    tool<TArgs, TResult>(
      fn: (args: TArgs) => TResult | Promise<TResult>,
      options: GuardToolOptions<TArgs, TResult>,
    ): (args: TArgs) => Promise<TResult> {
      return guardTool(client, fn, {
        ...(defaults.model !== undefined ? { model: defaults.model } : {}),
        ...(defaults.approveThreshold !== undefined ? { threshold: defaults.approveThreshold } : {}),
        ...(defaults.requestOptions !== undefined ? { requestOptions: defaults.requestOptions } : {}),
        ...(defaults.onToolDecision !== undefined ? { onDecision: defaults.onToolDecision } : {}),
        ...options,
      });
    },
    output(
      generate: () => string | Promise<string>,
      options: GuardOutputOptions,
    ): Promise<OutputGateResult> {
      return guardOutput(client, generate, {
        ...(defaults.model !== undefined ? { model: defaults.model } : {}),
        ...(defaults.verifyThreshold !== undefined ? { threshold: defaults.verifyThreshold } : {}),
        ...(defaults.requestOptions !== undefined ? { requestOptions: defaults.requestOptions } : {}),
        ...(defaults.onOutputDecision !== undefined ? { onDecision: defaults.onOutputDecision } : {}),
        ...options,
      });
    },
  };
}
