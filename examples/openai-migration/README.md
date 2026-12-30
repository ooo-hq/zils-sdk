# OpenAI fine-tuned classifier shadow comparison

A zero-dependency Python 3.10+ script that snapshots a live OpenAI fine-tuned
classifier (`ft:gpt-4.1-mini`, `ft:gpt-4o-mini`, etc.) on recent, unseen labeled
examples and compares it side by side with a trained Zils custom adapter.

Use this with the [Move an OpenAI fine-tuned classifier](https://docs.zils.ai/training/openai-migration)
guide before OpenAI shuts down fine-tuned GPT-4o and GPT-4.1 endpoints on
**14 January 2027**.

## 1. Snapshot your OpenAI `ft:` baseline before 14 January

Do not pass your original training file here: your OpenAI model was trained on
those rows, so its score would be artificially high. Pass a recent, unseen
labeled OpenAI chat JSONL file instead.

```sh
export OPENAI_API_KEY="sk-..."
python3 -I examples/openai-migration/compare_openai_ft.py unseen.jsonl \
  --openai-model ft:gpt-4.1-mini:org:name:id \
  --save-openai openai-baseline.jsonl
```

If your assistant responses are JSON with multiple fields, add `--decide FIELD`.

## 2. Prepare and train your Zils adapter

```sh
npm install -g @zils/cli
zils train prepare openai-train.jsonl
zils login
# run the `zils train submit ...` command printed by `prepare`
```

## 3. Compare against your saved baseline

Pass `--template zils-training/<name>/test.jsonl` so the script sends the exact
`state.decision` wording and `question.criteria` options that the adapter was
trained on:

```sh
export ZILS_API_KEY="zils_..."
python3 -I examples/openai-migration/compare_openai_ft.py unseen.jsonl \
  --template zils-training/<name>/test.jsonl \
  --zils-model <zils-model-id> \
  --load-openai openai-baseline.jsonl \
  --disagreements disagreements.jsonl
```

The report prints:

- Accuracy on the unseen gold labels for both models
- Median and p95 latency (ms)
- Estimated inference cost per 1M calls (measured from returned token usage)
- Zils confidence-gated coverage and accuracy at `0.80`, `0.90`, and `0.95`
- Head-to-head agreement and wins, plus every mismatch written to `disagreements.jsonl`

## Run the offline tests

```sh
python3 -m unittest examples/openai-migration/test_compare_openai_ft.py -v
```
