---
name: zils-fit
description: Use when someone asks where Zils fits in a codebase, whether Zils could replace an LLM or Jev call, how well Zils would work on their app's decisions, or wants Zils evaluated without writing test data themselves.
---

# Finding where Zils fits

Zils answers typed questions (yes/no `noul`, pick-one `choice`, rating `score`) about a JSON or text state. It does not write text. The `zils` CLI is the interface; `zils <command> --help` documents every flag. `zils fit scan` and `--help` are local. Each `zils decide` call is one paid request, failed requests included. `zils fit run` sends one request per distinct state: log lines with the same state are merged into one request that asks all their questions together.

## Before you start

- Use the `zils` command the user gave you (for example `npx -y @zils/cli`) wherever this says `zils`. If none was given and `zils` is not on PATH, use `npx -y @zils/cli` (needs Node.js 20+ and Python 3.11+).
- Run `zils models`. If it says to log in, run `zils login --yes` with a timeout of at least 10 minutes and tell the user: "Approve the Zils sign-in in the browser tab that just opened." It saves an API key for this machine; never ask the user to paste a key into the chat.

## Workflow

1. **Find the decisions.** Run `zils fit scan . --json`. Then read the code yourself: the scan is a starting list, not ground truth.
   - Prefer questions the app already defines for a decision model (files named like `decision-model/`, `systemone`, `decide(`): their wording, criteria and state shape are what production sends.
   - For LLM calls, read the prompt and output schema around each call site.
   - Note where options come from at run time (a database, user rules) and pick realistic values.
2. **Write the questions** to `zils-fit/questions.json`: `{id: {type, instructions, criteria}}`. Keep `instructions` in the form the app sends (a string, or an object or list). If the app changes a question's options from call to call, write one question id per variant and merge them in the report.
3. **Write test inputs** to `zils-fit/fit-log.jsonl`, one line per input and question: `{"question": id, "state": ..., "answer": expected}`. Use the app's real state shape. When the app asks several questions about one state in one call, write one line per question with the identical state; they go out as one request, as in production.
   - Take expected answers from the app's own definitions (prompts, rule text, docs), never your own taste.
   - Mix clear cases with borderline ones the definitions mention.
   - Aim for 15–30 per decision. Say up front how many requests that is and get a yes before spending more than 100. Pass the agreed budget as `--max-rows`; the run refuses to send more.
4. **Run** `zils fit run --questions zils-fit/questions.json --log zils-fit/fit-log.jsonl --answers zils-fit/answers.jsonl --json`. The report gives `agreed`, `agreement_all` and `disagreements` per question, scoring yes/no at 0.5. With under ~150 inputs, thresholds report `too_few_rows`; that is expected, so judge by agreement and confidence.
5. **Apply the app's own rules** when the code has them (minimum confidence before acting, cut-offs for yes/no, fallback when unsure, how several answers combine). Compute them from `answers.jsonl`: one line per input with `state`, `logged` (your expected answers by question id) and `zils` (Zils's full answers by question id: `noul` probability, or `probabilities` and `choice`), and report what Zils would decide versus hand back. Group related question ids back into the decision they belong to.

6. **Train if it misses.** When a question misses the target and the log holds right answers (real traffic logged with `record()`, or verified outcomes; never the test inputs you wrote in step 3), offer to train it. Agree the pass bars and open or private training with the user first (the `train_guide` MCP tool explains both), then run `zils fit train --log <log or folder> --questions zils-fit/questions.json --decide <id> --min-accuracy <agreed> --min-brier-improvement <agreed> --tier <open|private>` with `--allow-training-data-export` (and `--allow-open-tier-training` for open, `--max-cost` for private). For games or sessions, log one file per episode and pass the folder. `zils fit train` also writes `held-out.jsonl` and `held-out-questions.json` next to the splits: the rows the model never trains on, asked the way it is trained, each marked with its split. The service tunes the model's confidence on the calibration rows, so `zils fit run` picks the cutoff on those and checks it on the test rows, the only ones nothing has seen; `handled` and `accuracy_handled` come from the test rows. When `zils train status <job id>` shows the API model, run `zils fit run --log <held-out.jsonl> --questions <held-out-questions.json> --model <API model id> --answers zils-fit/held-out-answers.jsonl --json` and report it beside the untrained result. Never measure the trained model on the whole log: it holds the rows it trained on.
7. **Switch it over in a pull request** (see below), only when the user asks for it or accepts your offer.

## Report shape

Write for someone who may not code. In order:

1. One sentence: where Zils fits and whether it is ready to try.
2. A table, one row per decision in plain words: cases, agreed, wrong, handed back.
3. Each disagreement in one line: the input gist, expected, Zils, confidence. Say if the expected label is arguable.
4. How to switch: the exact setting or code change, plus anything blocking it.
5. Caveats: inputs and labels were written by you, not real traffic; no comparison with the current model unless you ran one.
6. Next step: measuring on real traffic with `record()` (Python `from zils_sdk import record`, TypeScript `import { record } from '@zils/sdk'`) and `zils fit run`, then `zils fit train` if a question misses.

Do not change the app's code unless the user asks; offer the change instead.

## Switching to Zils

For compatible System One questions use `POST https://training.zils.ai/decision/v1/systemone` with `Authorization: Bearer <key>` and a `{model, state, questions}` body. The model for stock testing is `zils-shared`.

- Review the actual questions and expected answers before changing a provider. A scan finding of `review` (formerly `drop-in`) only identifies a possible migration. Choice returns one option. Keep `multi_choice` and `multiple: true` on the original provider unless a separately evaluated replacement preserves all applicable labels, including an empty set.
- An app with a provider setting (for example `provider:model`): add a `zils` provider that reuses its System One client with the URL above and a `ZILS_API_KEY` setting, then select `zils:zils-shared`. Offer this change; make it only if asked.
- LLM calls: replace the call with a Zils request through the SDK (`ZilsClient().system_one(...)` in Python, `new ZilsClient().systemOne(...)` in TypeScript), keeping the LLM as the fallback below the cutoff. Do it as a pull request, as below.

## Switching an LLM call in a pull request

Open the pull request only for a question whose `zils fit run` status is `ok`: for a trained model, the run on its held-out files; for `zils-shared`, a run on real logged traffic, not on inputs you wrote. With any other status, report it and stop. More logged rows (about 500 for a trained model, so about 75 each in calibration and test) is the usual fix.

1. **Branch.** Work on a new branch. Never commit to the default branch and never merge.
2. **Zils first, then the current call.** Before the existing LLM call, ask Zils. Use its answer when its confidence is at or above the cutoff: the `threshold` that `zils fit run` reported for the question. That run picks the lowest cutoff whose answers reach `--target` (0.95 by default); agree the target with the user from what a wrong answer costs, and rerun with it if it differs. Confidence is `max(p, 1 - p)` for a `noul` probability `p`, otherwise the top probability. Below the cutoff, or on any Zils error or timeout (2 seconds), run the existing LLM call unchanged. Keep the function's inputs and return type as they are.
3. **Ask exactly as measured.**
   - A trained model: `model` is its API model id; `questions` is `{<id>: <its entry in held-out-questions.json>}`; `state` is `{"decision": <the wording>, "information": <the state the app logged>}`. Copy the wording from `state.decision` on any line of `held-out.jsonl`.
   - `zils-shared`: the question from `zils-fit/questions.json` and the state as logged.
4. **An off switch.** One setting, in the app's own config style (for example `ZILS_<DECISION>=off`), that skips Zils and restores the old path.
5. **Keys.** Read the key from `ZILS_API_KEY`. Never write a key into code, a commit or the chat. It is an inference key, separate from the training sign-in: the user creates it with `zils login --api-key` or in the Zils dashboard. Add the SDK to the app's dependencies, pinned to the version `zils --version` prints (`<V>` below):
   - TypeScript: `@zils/sdk@<V>` from npm.
   - Python: `zils-sdk` is not on PyPI. Use the wheel on the GitHub release, as a requirements line `zils-sdk @ https://github.com/ooo-hq/zils-sdk/releases/download/v<V>/zils_sdk-<V>-py3-none-any.whl` (or the same URL in `pyproject.toml`). Don't install it from a git checkout and don't commit the wheel.
6. **Tests.** Add tests with the Zils client mocked: an answer above the cutoff is used without the LLM; an answer below it, an error and a timeout each run the LLM call; the off switch skips Zils. Run the app's whole test suite and fix what you broke.
7. **Commit only the change:** the code, its tests and the dependency line. Leave out `zils-fit/` and `zils-training/` (they hold the app's real inputs), the logs, downloaded wheels, and notes or plans you wrote; the measured numbers go in the pull request description instead.
8. **Push and open the pull request** after the user agrees: pushing is visible to others. Use `gh pr create` when it is available; otherwise push the branch and give the user the link to open it.

The pull request description, in plain words:

- **What changes:** which decision, which file, Zils first with the current model below the cutoff, and the off switch.
- **Measured** (from the `zils fit run` report, with the command that produced it): the number of rows and where they came from (for a trained model: how many calibration rows picked the cutoff and how many test rows checked it; or logged traffic); the cutoff; the share Zils answers at the cutoff (`handled`); how often those answers match (`accuracy_handled`); and overall agreement at 0.5 (`agreement_all`).
- **Agreement and accuracy are different numbers.** When the logged answers are the current model's, these numbers measure agreement with it, not accuracy. Report accuracy only from verified outcomes or human labels, and keep the two separate. Never write "no accuracy loss" from agreement alone.
- **Cost and speed:** Zils costs $0.06 per million input tokens. Give the current model's price per million input and output tokens, with a link to the provider's pricing page. If you can't open the page, say so and leave the price out; never quote one from memory. Give latency only if you measured it; otherwise say it was not measured.
- **Not measured:** live traffic after the switch. Suggest keeping `record()` on the Zils path and rerunning `zils fit run` after a week.

## Known gaps

- A 422 names no field. Check that the `criteria` shape matches the type and the state is non-empty.
