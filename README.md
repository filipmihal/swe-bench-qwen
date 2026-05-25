# swe-bench-qwen

Run **SWE-bench Verified** against a locally-served **Qwen3.6-35B-A3B** with
mini-swe-agent. Two terminals; first launch builds the agent image.

## Results

Full SWE-bench Verified (500 instances), single attempt on 1× H200 NVL,
~6 h wall time:

|                       |   count |      rate |
| --------------------- | ------: | --------: |
| **Resolved (PASS)**   | **285** | **57.0%** |
| Unresolved            |     154 |     30.8% |
| Errored (apply-fail)  |      53 |     10.6% |
| Empty patch           |       8 |      1.6% |

Sampling per Qwen's
[published SWE-Bench Series methodology](https://qwen.ai/blog?id=qwen3.6-35b-a3b)
— `T=1.0  top_p=0.95  preserve_thinking=true` — reproducible end-to-end with
`./run_500_chunked.sh`.

## Quickstart

```bash
git clone <repo> && cd swe-bench-qwen
cp .env.example .env && editor .env       # set VLLM_API_KEY

# terminal 1
./serve_vllm.sh

# terminal 2 — smoke panel (20 instances, ~20–40 min)
./run_panel.sh 20

# or full SWE-bench Verified in chunks (500 instances, ~24h)
./run_500_chunked.sh
```

`run_panel.sh` builds the agent container on first call, runs mini-swe-agent
against the first 20 instances of SWE-bench Verified (with the
thinking-preserve override), runs the official eval harness, and prints the
resolved/total score.

## Step 1 — start vLLM

```bash
./serve_vllm.sh
```
Override via env,
e.g. `CUDA_VISIBLE_DEVICES=2 PORT=6068 ./serve_vllm.sh`.


## Step 2 — run a panel

```bash
./run_panel.sh 20                                                # 20-instance smoke
./run_panel.sh 50                                                # 50 instances
./run_panel.sh 100 qwen3.6-thinking.yaml
```

Three phases:

1. **Agent run** — `mini-extra swebench --slice 0:N → preds.json`
2. **Eval** — `python -m swebench.harness.run_evaluation` produces a
   `hosted_vllm__*.json` aggregate report
3. **Score** — print resolved / submitted / unresolved / errored / empty-patch


## Step 3 (full run) — `./run_500_chunked.sh`

Same yaml, runs the whole 500-instance Verified set in 10 chunks of 50.
Resumable: chunks with a saved aggregate report are skipped on
re-launch. After all chunks, stitches into a single aggregate.


```bash
./run_500_chunked.sh                                              # default yaml + chunks of 50
CHUNK_SIZE=25 ./run_500_chunked.sh                                # smaller chunks
STITCH=0 ./run_500_chunked.sh                                     # don't auto-stitch
```

## What `qwen3.6-thinking.yaml` changes

mini-swe-agent reads two configs and deep-merges them: the bundled
`swebench_backticks.yaml` (loaded first as the base) and our
[`qwen3.6-thinking.yaml`](./qwen3.6-thinking.yaml) on top. The override
does two things:

1. **Sampling preset.** `temperature=1.0 top_p=0.95` — Qwen's published
   SWE-Bench Series settings for this model
   ([Qwen3.6-35B-A3B blog post](https://qwen.ai/blog?id=qwen3.6-35b-a3b),
   section "SWE-Bench Series"). Plus
   `chat_template_kwargs.preserve_thinking: true` — Qwen3.6 model-card
   recommendation for agent loops so prior `<think>` blocks stay in
   history. We use the model's native 262 K context.
2. **Three prompt tweaks.** The bundled prompt asks the model to emit a
   visible `THOUGHT:` prose block before each command. Qwen3.6 already
   produces a native `<think>` block via vLLM's `--reasoning-parser`, so
   the `THOUGHT:` prose would duplicate it. We remove those references
   from `system_template`, `instance_template`, and
   `format_error_template`; everything else is byte-identical to the
   bundled template.

See [`prompts.diff`](./prompts.diff) for the line-by-line changes — a
unified diff of the three templates vs the bundled. Regenerate after any
edit with `./regenerate_prompts_diff.sh`.

## Why the LiteLLM patch

Qwen3.6 was specifically trained to leverage prior `<think>` content in
multi-turn conversations (see the [Qwen3.6 model card](https://huggingface.co/Qwen/Qwen3.6-35B-A3B):
*"trained to preserve and leverage thinking traces from historical messages"*).
To make that work, the client must round-trip the model's
`reasoning_content` back as the `reasoning` field on the next request —
vLLM ≥ 0.20 follows [RFC #27755](https://github.com/vllm-project/vllm/issues/27755)
and only reads that name on input.

LiteLLM currently sends only the legacy `reasoning_content`. The patch
mirrors the value into `reasoning` on every outgoing assistant message;
both fields are now sent, so legacy backends still work too. See
`apply_litellm_patch.py` for the exact insertion.

Empirically: on a 50-instance panel, with the patch + `preserve_thinking:
true`, **all 50 prior `<think>` blocks are populated** in the rendered
prompt (recovers ~3,500 tokens of historical chain-of-thought per request);
without the patch the same blocks render empty.
