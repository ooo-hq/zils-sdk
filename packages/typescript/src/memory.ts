import type { RequestOptions } from '@typesafe-ai/sdk';
import type { ZilsClient } from './index.js';
import {
  commit,
  keep,
  type CommitGranularity,
  type KeepResponse,
} from './primitives.js';
import {
  MAX_SUPERSESSION_RECORDS,
  supersession,
  type SupersessionResponse,
  type SupersessionScope,
} from './supersession.js';

export type LifecycleAction =
  | 'skip'
  | 'add'
  | 'replace'
  | 'override'
  | 'withdraw'
  | 'duplicate'
  | 'uncertain';

export interface MemoryRecord {
  id: string;
  text: string;
  metadata?: Record<string, unknown>;
}

export interface MemoryMutationPlan {
  action: LifecycleAction;
  addText: string | null;
  scope: SupersessionScope;
  keepOriginal: boolean;
  replaceIds: string[];
  overrideIds: string[];
  withdrawIds: string[];
  commitProbability?: number;
  supersession?: SupersessionResponse;
}

export interface MemoryLifecycleGateOptions {
  commitThreshold?: number;
  keepThreshold?: number;
  commitModel?: string;
  supersessionModel?: string;
  keepModel?: string;
}

function mapSlotTargets(targets: readonly string[], records: readonly MemoryRecord[]): string[] {
  const mapped: string[] = [];
  for (const slot of targets) {
    if (slot.startsWith('r') && /^\d+$/.test(slot.slice(1))) {
      const idx = Number(slot.slice(1)) - 1;
      if (idx >= 0 && idx < records.length) mapped.push(records[idx].id);
    }
  }
  return mapped;
}

/** Composable Commit -> Supersession -> Keep controller for any JS/TS memory backend. */
export class MemoryLifecycleGate {
  readonly commitThreshold: number;
  readonly keepThreshold: number;
  readonly commitModel?: string;
  readonly supersessionModel?: string;
  readonly keepModel?: string;

  constructor(
    private readonly client: Pick<ZilsClient, 'systemOne'>,
    options: MemoryLifecycleGateOptions = {},
  ) {
    this.commitThreshold = options.commitThreshold ?? 0.5;
    this.keepThreshold = options.keepThreshold ?? 0.5;
    this.commitModel = options.commitModel;
    this.supersessionModel = options.supersessionModel;
    this.keepModel = options.keepModel;
  }

  async planWrite(
    text: string,
    existingRecords: readonly MemoryRecord[] = [],
    options: {
      granularity?: CommitGranularity;
      checkCommit?: boolean;
      checkEligibility?: boolean;
      requestOptions?: RequestOptions;
    } = {},
  ): Promise<MemoryMutationPlan> {
    let commitProbability: number | undefined;
    if (options.checkCommit ?? true) {
      const cResp = await commit(
        this.client,
        {
          text,
          granularity: options.granularity ?? 'exchange',
          threshold: this.commitThreshold,
          model: this.commitModel,
        },
        options.requestOptions,
      );
      commitProbability = cResp.result.probability;
      if (cResp.result.action === 'skip') {
        return {
          action: 'skip',
          addText: null,
          scope: null,
          keepOriginal: true,
          replaceIds: [],
          overrideIds: [],
          withdrawIds: [],
          commitProbability,
        };
      }
    }

    const window = existingRecords.slice(0, MAX_SUPERSESSION_RECORDS);
    if (window.length === 0) {
      return {
        action: 'add',
        addText: text.trim(),
        scope: 'permanent',
        keepOriginal: true,
        replaceIds: [],
        overrideIds: [],
        withdrawIds: [],
        commitProbability,
      };
    }

    const sResp = await supersession(
      this.client,
      {
        update: text,
        records: window.map(r => r.text),
        checkEligibility: options.checkEligibility ?? true,
        model: this.supersessionModel,
      },
      options.requestOptions,
    );
    const res = sResp.result;
    const targets = mapSlotTargets(res.targets, window);

    if (res.action === 'ignore') {
      return {
        action: 'skip',
        addText: null,
        scope: null,
        keepOriginal: true,
        replaceIds: [],
        overrideIds: [],
        withdrawIds: [],
        commitProbability,
        supersession: sResp,
      };
    }
    if (res.action === 'duplicate' || res.action === 'uncertain') {
      return {
        action: res.action,
        addText: null,
        scope: res.scope,
        keepOriginal: true,
        replaceIds: [],
        overrideIds: [],
        withdrawIds: [],
        commitProbability,
        supersession: sResp,
      };
    }
    if (res.action === 'withdraw') {
      return {
        action: 'withdraw',
        addText: null,
        scope: res.scope,
        keepOriginal: false,
        replaceIds: [],
        overrideIds: [],
        withdrawIds: targets,
        commitProbability,
        supersession: sResp,
      };
    }
    if (res.action === 'replace') {
      return {
        action: 'replace',
        addText: text.trim(),
        scope: res.scope,
        keepOriginal: false,
        replaceIds: targets,
        overrideIds: [],
        withdrawIds: [],
        commitProbability,
        supersession: sResp,
      };
    }
    if (res.action === 'override') {
      return {
        action: 'override',
        addText: text.trim(),
        scope: res.scope,
        keepOriginal: true,
        replaceIds: [],
        overrideIds: targets,
        withdrawIds: [],
        commitProbability,
        supersession: sResp,
      };
    }
    return {
      action: 'add',
      addText: text.trim(),
      scope: res.scope ?? 'permanent',
      keepOriginal: true,
      replaceIds: [],
      overrideIds: [],
      withdrawIds: [],
      commitProbability,
      supersession: sResp,
    };
  }

  async selectContext(
    goal: string,
    candidates: readonly MemoryRecord[],
    options: { threshold?: number; topK?: number; requestOptions?: RequestOptions } = {},
  ): Promise<{ selected: MemoryRecord[]; response?: KeepResponse }> {
    if (candidates.length === 0) return { selected: [] };
    const response = await keep(
      this.client,
      {
        goal,
        items: candidates.map(c => c.text),
        mode: 'independent_noul',
        threshold: options.threshold ?? this.keepThreshold,
        topK: options.topK,
        model: this.keepModel,
      },
      options.requestOptions,
    );
    return {
      selected: response.result.selected.map(i => candidates[i]),
      response,
    };
  }
}

export interface Mem0LikeClient {
  search(query: string, options?: Record<string, unknown>): Promise<unknown>;
  add(text: string, options?: Record<string, unknown>): Promise<unknown>;
  delete(id: string): Promise<unknown>;
}

function extractMem0Records(raw: unknown): MemoryRecord[] {
  const list =
    raw && typeof raw === 'object' && !Array.isArray(raw) && Array.isArray((raw as { results?: unknown }).results)
      ? (raw as { results: unknown[] }).results
      : Array.isArray(raw)
        ? raw
        : [];
  const out: MemoryRecord[] = [];
  for (const item of list) {
    if (!item || typeof item !== 'object') continue;
    const obj = item as Record<string, unknown>;
    const id = typeof obj.id === 'string' ? obj.id : '';
    const text =
      typeof obj.memory === 'string'
        ? obj.memory
        : typeof obj.text === 'string'
          ? obj.text
          : '';
    if (id && text.trim()) {
      out.push({
        id,
        text,
        metadata: obj.metadata && typeof obj.metadata === 'object' ? (obj.metadata as Record<string, unknown>) : undefined,
      });
    }
  }
  return out;
}

/** Drop-in Commit + Supersession + Keep wrapper for Mem0 JS/TS clients. */
export function createZilsMem0Adapter(
  client: Pick<ZilsClient, 'systemOne'>,
  mem0: Mem0LikeClient,
  config: MemoryLifecycleGateOptions & {
    userId?: string;
    agentId?: string;
    searchLimit?: number;
  } = {},
) {
  const gate = new MemoryLifecycleGate(client, config);
  const scopeOpts: Record<string, unknown> = {
    ...(config.userId !== undefined ? { userId: config.userId } : {}),
    ...(config.agentId !== undefined ? { agentId: config.agentId } : {}),
  };
  const searchLimit = config.searchLimit ?? 8;

  return {
    gate,
    async add(
      text: string,
      options: { metadata?: Record<string, unknown>; granularity?: CommitGranularity; checkCommit?: boolean } = {},
    ) {
      const existing = extractMem0Records(await mem0.search(text, { ...scopeOpts, limit: searchLimit }));
      const plan = await gate.planWrite(text, existing, {
        granularity: options.granularity,
        checkCommit: options.checkCommit,
      });
      const deleted: string[] = [];
      for (const id of [...plan.replaceIds, ...plan.withdrawIds]) {
        await mem0.delete(id);
        deleted.push(id);
      }
      let added: unknown;
      if (plan.addText !== null) {
        const meta: Record<string, unknown> = { ...(options.metadata ?? {}) };
        if (plan.scope !== null) meta.zils_scope = plan.scope;
        if (plan.overrideIds.length > 0) meta.zils_overrides = plan.overrideIds;
        added = await mem0.add(plan.addText, { ...scopeOpts, metadata: meta });
      }
      return { plan, deleted, added };
    },
    async search(query: string, options: { limit?: number; threshold?: number; topK?: number } = {}) {
      const candidates = extractMem0Records(
        await mem0.search(query, { ...scopeOpts, limit: options.limit ?? searchLimit }),
      );
      return gate.selectContext(query, candidates, {
        threshold: options.threshold,
        topK: options.topK,
      });
    },
  };
}
