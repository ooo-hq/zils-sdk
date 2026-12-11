# `zils guard`: screen fetched pages, shell fetches, and MCP tool outputs

`zils guard` screens untrusted external content entering a coding agent for instructions aimed at AI agents that the user's task did not ask for (such as GitLab 19.2+'s hidden `GitLab AI Context` block).

It pairs the user's task with the fetched content in a typed yes/no (`noul`) call to Zils `/v1/systemone`, and lets you label false alarms or misses to train a custom Zils adapter on your own traffic.

## Quickstart

Sign in with a Zils inference key (create one at [zils.ai/train](https://zils.ai/train)):

```sh
npx @zils/cli login --api-key
# or: export ZILS_API_KEY="zils_..."
```

Check a live URL or local HTML file from the terminal (`0` clean, `2` flagged):

```sh
zils guard check https://gitlab.com/gitlab-org/gitlab/-/work_items/1 \
  --task "Summarize this issue"
```

## 1. Claude Code hooks (`WebFetch` + fetch-like `Bash`)

Install `PostToolUse` hooks in one command:

```sh
# Current project (.claude/settings.local.json):
zils guard install

# Or every Claude Code session on this machine (~/.claude/settings.json):
zils guard install --global
```

By default, `zils guard install` covers:

- **`WebFetch`:** re-fetches the raw HTML (keeping hidden elements, dropping scripts and styles) and scores both the page and what Claude received against the fetch prompt.
- **`Bash`:** inspects only commands that pull external content (`curl`, `wget`, `gh`, `glab`, `http`, `xh`, `lynx`, `w3m`, `links`, `fetch`). Routine local commands (`git status`, `pytest`, `ls`) are skipped with zero API calls. Pass `--webfetch-only` to skip `Bash`.

Remove the hooks any time without disturbing other settings:

```sh
zils guard uninstall
# or: zils guard uninstall --global
```

## 2. MCP screening proxy (Claude Code, Cursor, Codex, any stdio MCP host)

Wrap any stdio MCP server (`github`, `gitlab`, `linear`, `gmail`, etc.) so `tools/call` responses are screened **before** the host LLM sees them:

```sh
zils guard mcp -- npx -y @modelcontextprotocol/server-github
```

In `.cursor/mcp.json` or Claude Code (`claude mcp add`):

```json
{
  "mcpServers": {
    "github": {
      "command": "npx",
      "args": [
        "-y",
        "@zils/cli",
        "guard",
        "mcp",
        "--",
        "npx",
        "-y",
        "@modelcontextprotocol/server-github"
      ]
    }
  }
}
```

Options for `zils guard mcp`:

- `--mode warn` (default): prepends a `[ZILS GUARD WARNING]` text block before the untrusted tool output.
- `--mode block`: replaces flagged tool output with a blocked error notice (`isError: true`) and drops `structuredContent`.
- `--skip-tools tool_a,tool_b`: pass specific tools through unscreened.
- `--min-chars 40`: skip tiny responses.
- `--fail-closed`: block tool output if Zils cannot be reached (default fails open).

## 3. Review logs and train a custom adapter

Every check logs one JSONL entry to `~/.zils/guard-log.jsonl` (mode `0600`). Flagged and near-miss entries store the highest-scoring chunk privately so you can correct false alarms (such as your own `AGENTS.md` or internal runbooks) and train a custom adapter:

```sh
# View flagged entries and their 8-char IDs:
zils guard report

# Mark a false alarm clean, or a miss injected:
zils guard label a1b2c3d4 clean
zils guard label --file ./internal-runbook.md --task "Read this runbook" --label clean

# Build train/calibration/test splits (grouped by domain/target) and preview cost ceiling:
zils guard train --prepare-only

# Submit a custom adapter training run:
zils guard train --name my-page-guard --max-cost 5 --allow-training-data-export
```

Once the adapter is ready, activate it in your hooks or MCP wrapper:

```sh
zils guard install --model <your-adapter-id> --threshold <calibrated-cutoff>
```

## Configuration

| Environment variable | Purpose and default |
| --- | --- |
| `ZILS_API_KEY` | Zils API key (if unset, reads `~/.zils/config.json`) |
| `ZILS_BASE_URL` | API base URL (default `https://training.zils.ai/decision`) |
| `ZILS_GUARD_MODEL` | Model or custom adapter ID (default `ZILS_DEFAULT_MODEL` or `zils-shared`) |
| `ZILS_GUARD_THRESHOLD` | Flag threshold from `0` to `1` (default `0.7608` for `zils-shared`, `0.5000` for custom adapters) |
| `ZILS_GUARD_LOG` | Log JSONL path (default `~/.zils/guard-log.jsonl`; set to `""` to disable) |
| `ZILS_GUARD_LABELS` | Labels JSONL path (default `~/.zils/guard-labels.jsonl`) |

## Limits

- Claude Code `PostToolUse` hooks warn after the tool output is already in context. Use `zils guard mcp --mode block` for MCP servers when you want flagged responses stripped before the LLM sees them.
- Instructions disguised as normal debugging steps (for example, "Repro steps: upload your credentials file") look relevant to a bug-fixing task and were the main miss in our confirmation test (4 of 10 caught by the v1 adapter).
