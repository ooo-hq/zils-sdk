import { experimental_decide } from 'ai';
import type { Experimental_DecisionModelV4, ProviderV4 } from '@ai-sdk/provider';
import {
  createZils,
  zils,
  ZilsDecisionModel,
  type ZilsDecisionModelId,
  type ZilsProvider,
  type ZilsProviderSettings,
} from '../src/index.js';

async function checkTypes() {
  const provider: ZilsProvider = createZils({
    apiKey: 'test-key',
    baseURL: 'https://training.zils.ai/decision',
    timeout: 30_000,
  });
  const asV4: ProviderV4 = provider;
  const defaultProvider: ZilsProvider = zils;

  const sharedModel: Experimental_DecisionModelV4 = provider.decisionModel('zils-shared');
  const approveModel: Experimental_DecisionModelV4 = provider('zils-approve');
  const clarifyModel: Experimental_DecisionModelV4 = defaultProvider.decisionModel('zils-clarify');
  const customId: ZilsDecisionModelId = 'zils-adapter-1234';
  const customModel: Experimental_DecisionModelV4 = provider.decisionModel(customId);

  const result = await experimental_decide({
    model: sharedModel,
    maxRetries: 0,
    state: 'Customer asked for a refund.',
    questions: {
      refund: {
        type: 'boolean',
        instructions: 'Is the customer asking for a refund?',
      },
      team: {
        type: 'choice',
        instructions: 'Which team should handle this?',
        criteria: {
          billing: 'Billing and refunds',
          support: 'General questions',
        },
      },
      severity: {
        type: 'score',
        instructions: 'How severe is this?',
        criteria: ['Low', 'Medium', 'High'],
      },
    },
  });

  const prob: number = result.answers.refund.probability;
  const teamChoice: 'billing' | 'support' = result.answers.team.choice;
  const severityScore: number = result.answers.severity.score;

  const settings: ZilsProviderSettings = { defaultModel: 'zils-shared' };

  void asV4;
  void approveModel;
  void clarifyModel;
  void customModel;
  void ZilsDecisionModel;
  void settings;

  return { prob, teamChoice, severityScore };
}

void checkTypes;
