# PR slop guard example

A zero-dependency Python CLI and GitHub Action that screens external pull requests for low-effort AI slop and spam using a Zils decision model, and lets any repository adapt an adapter to its own PR style using only its historical merged PRs (no labeled slop PRs required).

Generic AI-slop PR detectors struggle because PR style varies wildly across repositories. In our benchmark across 88 open-source repositories, a general 54-repo slop adapter scored 0.962 AUC on `godotengine/godot` but collapsed to 0.517 AUC on `vllm-project/vllm` and flagged 76% of vLLM's legitimate merged PRs (including NVIDIA GB300 CuTe DSL decode kernels at 0.939) because vLLM engineers routinely write structured `## Overview` markdown summaries. Adding just 250 historical merged vLLM PRs to the training mix (and zero vLLM slop PRs) for $2 jumped vLLM AUC to 0.836, cut merged false alarms at 0.5 from 76% to 0%, and beat `jev-latest` on every unseen test set.

## Quickstart (CLI)

Sign in with your Zils API key (create one at [zils.ai/train](https://zils.ai/train)):

```sh
npx @zils/cli login --api-key
# or: export ZILS_API_KEY="zils_..."
```

Check a live GitHub PR from the terminal:

```sh
python3 -I examples/pr-slop-guard/slop_guard.py check owner/repo 123
```

The command exits with `0` when clean, `2` when flagged, and `1` on error (or `0` with a warning when `--fail-open` is set). Pass `--json` for structured output, or `--event pr_state.json` to score a saved PR state offline.

## Adapt to your own repository (zero labeled slop PRs needed)

1. Collect historical merged external PRs from your repo (requires `gh` CLI):

```sh
python3 -I examples/pr-slop-guard/slop_guard.py collect owner/repo --count 350 --cal-count 100 --out ./my-repo-data
```

This writes two leak-free JSONL files (`train_merged.jsonl` and `cal_merged.jsonl`) excluding bots, maintainers, post-open labels, and `authorAssociation`.

2. Mix `train_merged.jsonl` with a base slop/merged training file (`cat base_train.jsonl my-repo-data/train_merged.jsonl > train.jsonl`) and train a custom Zils adapter (~$2 for ~2M tokens):

```sh
npx @zils/cli train submit \
  --name my-repo-slop-guard \
  --train train.jsonl \
  --calibration base_cal.jsonl \
  --test base_test.jsonl \
  --min-accuracy 0.60 \
  --min-brier-improvement 0.01 \
  --allow-training-data-export
```

3. Calibrate a repo-specific low-false-alarm threshold using only your held-out `cal_merged.jsonl` (zero labeled slop PRs needed):

```sh
python3 -I examples/pr-slop-guard/slop_guard.py calibrate \
  --cal ./my-repo-data/cal_merged.jsonl \
  --model <your-adapter-id> \
  --max-fpr 0.02
```

## Install as a GitHub Action

Copy [`workflow.example.yml`](workflow.example.yml) to `.github/workflows/pr-slop-guard.yml`, store `ZILS_API_KEY` as a repository secret, and set `ZILS_PR_GUARD_MODEL` and `ZILS_PR_GUARD_THRESHOLD` as repository variables.

By default the workflow runs in **shadow mode**: it skips drafts, bots, and repository members, fails open on transient API errors, logs the score to the workflow Job Summary, and never auto-closes PRs. Set `ZILS_PR_GUARD_ADD_LABEL=true` only after reviewing shadow scores on your own traffic.

## Configuration

| Environment variable | Purpose and default |
| --- | --- |
| `ZILS_API_KEY` | Zils API key (if unset, reads `~/.zils/config.json`) |
| `ZILS_BASE_URL` | API base URL (default `https://training.zils.ai/decision`) |
| `ZILS_PR_GUARD_MODEL` | Model or custom adapter ID (default `zils-shared`) |
| `ZILS_PR_GUARD_THRESHOLD` | Flag threshold from `0` to `1` (default `0.5000`; calibrate per repo) |
| `GITHUB_TOKEN` / `GH_TOKEN` | Optional GitHub token for REST PR/diff fetches |

## Limits

- Only the first 30 changed files and first 5,000 characters of non-lockfile diff are sent, so slop buried deep inside a large diff may be missed.
- Scores are probabilistic triage signals, not proof of bad faith. Run in shadow mode first and never auto-close external contributor PRs without human review.
- Hosted adapter latency was ~0.9s to 1.3s median on ~2k-token PR payloads in our tests (fine for async GitHub Actions, slower than `jev-latest`'s ~90 ms median).

## Tests

```sh
python3 -I examples/pr-slop-guard/test_slop_guard.py -v
```
