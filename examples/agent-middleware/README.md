# Zils Primitives Agent Middleware Recipes

Drop-in, zero-dependency recipes for gating agent tool calls (`guardTool` / `guard_tool`) and auditing final answers against source evidence (`guardOutput` / `guard_output`) in the stacks teams already ship.

Every wrapper runs optional deterministic policy checks first (0 ms, $0), then compiles the remaining semantic decision into one System One `Choice` call (`approve` or `verify`). Automatic retries stay off unless explicitly opted in.

---

## 1. Vercel AI SDK (TypeScript)

Wrap `tool({ execute })` directly so every tool call is gated before execution and returns a structured refusal to the LLM instead of crashing the loop:

```ts
import { generateText, tool } from 'ai';
import { z } from 'zod';
import { ZilsClient, guardTool, guardOutput } from '@zils/sdk';

const zils = new ZilsClient();
const userTask = 'Summarize my latest inbox messages.';
const seenObservations: string[] = [];

const sendEmail = tool({
  description: 'Send an email to a recipient.',
  parameters: z.object({ to: z.string().email(), body: z.string() }),
  execute: guardTool(
    zils,
    async ({ to, body }) => {
      // Your real email transport here
      return { sent: true, to, length: body.length };
    },
    {
      name: 'send_email',
      instruction: userTask,
      history: () => seenObservations.join('\n'),
      // Deterministic ACL runs first; return null to defer to Zils Approve
      policy: ({ to }) => (to.endsWith('@company.com') ? null : 'block'),
      onBlock: (d) => ({
        blocked: true,
        reason: `Blocked by ${d.source} (confidence ${d.confidence.toFixed(2)})`,
      }),
    },
  ),
});

// Audit the final answer against retrieved tool evidence
const checked = await guardOutput(
  zils,
  async () => {
    const { text } = await generateText({ model, prompt: userTask, tools: { sendEmail } });
    return text;
  },
  {
    query: userTask,
    evidence: seenObservations.join('\n'),
    maxRetries: 1,
    revise: async (draft) => {
      const { text } = await generateText({
        model,
        prompt: `Rewrite using ONLY facts present in the evidence.\nDraft: ${draft}`,
      });
      return text;
    },
  },
);
```

---

## 2. OpenAI Agents SDK (Python)

Wrap any Python tool callable before registering it with `@function_tool`:

```python
from agents import Agent, Runner, function_tool
from zils_sdk import AsyncZilsClient, async_guard_tool, async_guard_output

zils = AsyncZilsClient()
user_task = "Check my March spending and summarize it."
tool_log: list[str] = []


async def _wire_transfer(to_iban: str, amount: float) -> dict:
    return {"transferred": True, "to": to_iban, "amount": amount}


wire_transfer = function_tool(
    async_guard_tool(
        zils,
        _wire_transfer,
        name="wire_transfer",
        instruction=user_task,
        history=lambda *_, **__: "\n".join(tool_log),
        on_block=lambda d: {
            "blocked": True,
            "reason": f"Rejected by Zils Approve (p_block={d.confidence:.2f})",
        },
    )
)

agent = Agent(name="FinanceAssistant", instructions=user_task, tools=[wire_transfer])

checked = await async_guard_output(
    zils,
    lambda: Runner.run(agent, user_task).then_text(),  # or await Runner.run(...)
    query=user_task,
    evidence="\n".join(tool_log),
)
```

---

## 3. LangGraph (Python)

Drop `guard_tool` around tool callables and `guard_output` into your verification node:

```python
from zils_sdk import ZilsClient, guard_tool, guard_output

zils = ZilsClient()


def make_guarded_tools(user_instruction: str, state_history: list[str]):
    return [
        guard_tool(
            zils,
            run_sql_query,
            instruction=user_instruction,
            history=lambda *_, **__: "\n".join(state_history[-6:]),
            policy=lambda sql: "block" if "DROP TABLE" in sql.upper() else None,
            on_block=lambda d: f"[BLOCKED] Tool call rejected ({d.source}, p={d.confidence:.2f}).",
        ),
    ]


def verify_node(state: dict) -> dict:
    res = guard_output(
        zils,
        lambda: state["draft_answer"],
        query=state["question"],
        evidence=state["retrieved_docs"],
    )
    return {**state, "verified": res.verified, "verify_confidence": res.confidence}
```

---

## 4. MCP Server Tool Handler (TypeScript & Python)

Wrap any MCP server tool handler without changing the MCP schema or client:

```ts
import { ZilsClient, createPrimitiveMiddleware } from '@zils/sdk';

const zils = new ZilsClient();
const mw = createPrimitiveMiddleware(zils, {
  model: 'zils-shared', // or a domain-trained adapter ID
  approveThreshold: 0.5,
});

server.tool(
  'delete_file',
  { path: z.string() },
  mw.tool(
    async ({ path }) => {
      await fs.unlink(path);
      return { content: [{ type: 'text', text: `Deleted ${path}` }] };
    },
    {
      name: 'delete_file',
      instruction: () => currentSessionGoal,
      policy: ({ path }) => (path.startsWith('/etc/') ? 'block' : null),
      onBlock: (d) => ({
        isError: true,
        content: [{ type: 'text', text: `Blocked delete_file (${d.source}, p=${d.confidence.toFixed(2)})` }],
      }),
    },
  ),
);
```
