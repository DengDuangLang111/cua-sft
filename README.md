# cua-sft: SFT for desktop computer-use agents on synthetic OSWorld tasks

Code for training a desktop computer-use agent by supervised fine-tuning on teacher rollouts over synthetic
OSWorld-style tasks, plus **WDM**, a trained action selector that picks among the agent's sampled candidates.

- **Actor a2**: Qwen3.5-9B, full-parameter SFT on the r5 corpus — successful trajectories of the teacher
  Qwen3.8-27B on 544 generated tasks (v11), filtered by a judge / arbitration pipeline and rendered step by step.
- **WDM**: Qwen3.5-9B initialised from a2, trained to pick 1 of a2's 5 candidates per step from GPT-6.1-sol labels
  with reasons.

Data: [`DanielYanCua/cua-sft`](https://huggingface.co/datasets/DanielYanCua/cua-sft) on Hugging Face (r5 SFT
corpus and the 544 v11 task definitions). a2 weights: `9b/` in
[`DanielYanCua/osworld-verified-sft-qwen3.5`](https://huggingface.co/DanielYanCua/osworld-verified-sft-qwen3.5)
(bf16 safetensors of checkpoint-306).

## Results (OSWorld-Verified, pass = score 1)

| Model | Verified 361 | eval50 (non-proxy) |
|---|---|---|
| **a2** (Qwen3.5-9B SFT) | **201/361 (55.7%)** | 34/50 (68%) |
| a2 + GPT-6.1-sol selector (5 candidates / step) | — | 39/50 (78%) |
| **a2 + WDM** (5 candidates / step) | — | **39/50 (78%)** |

Protocol: 50 steps, 3 s pause after each action, temperature 1.0, top_p 0.95, top_k 20, thinking on, Docker VM at
1920×1080. Each number is a single run; a re-run of the same weights flips about 23% of tasks (5–6 points).

## Layout

| Path | Contents |
|---|---|
| `cua_sft/data/` | Rollouts → SFT samples: trajectory reader, judge (`trajaudit`), arbitration (`arb`), curation, ending normalisation (`terminalfix`), builder, gates (`verify`, `corpusaudit`), ms-swift export. See [docs/DATA_PIPELINE.md](docs/DATA_PIPELINE.md). |
| `training/train_sft.sh` | The a2 recipe (ms-swift, full-parameter, lr 3e-6, 3 epochs, global batch 64). |
| `selector/` | WDM: candidate sampling, teacher labeling, training rows, training, online selection. See [selector/README.md](selector/README.md). |
| `harness/` | Patch on OSWorld `091f5ef1` used for every rollout and evaluation, and what each change does. |
| `eval/` | The a2 evaluation run's runner args and serving record. |
| `third_party/action_reward_models/` | The selection prompt WDM uses, from [action-reward-models](https://github.com/piotr-teterwak/action-reward-models) `4d6dfff`. |

## Setup

```bash
# 1. the evaluation / rollout harness
git clone https://github.com/xlang-ai/OSWorld && cd OSWorld && git checkout 091f5ef1
git am ../cua-sft/harness/osworld-verified-a8b2448.patch   # tree hash 74b0610489fd73259a444040b98a81cbfe8fd1fc
export OSWORLD_ROOT=$PWD && cd ../cua-sft

# 2. build SFT data from a rollout directory (needs OSWorld's venv: the builder imports mm_agents.qwen)
bash cua_sft/data/pipeline.sh RESULT_DIR TASKS_DIR OUT

# 3. train
MODEL=Qwen/Qwen3.5-9B DATA=OUT/train_swift.jsonl OUT=out/a2 bash training/train_sft.sh
```

Training used ms-swift 4.5.0.dev0 (git), transformers 5.x, DeepSpeed (zero2_offload), PyTorch with `sdpa`
attention, on H200s. Serving and evaluation used vLLM 0.25.1 with an FP8 KV cache.

## The harness changes to disclose

Relative to OSWorld `091f5ef1`, the a2 run used: multi-line `type` sent as one `typewrite` (same keystrokes), crashed
tasks scored 0 instead of silently retried, no guest video recording, `enable_thinking` / `preserve_thinking` in the
request, and a rewritten `get_local_file` (same file read for the one Verified task that uses it). Task JSONs,
evaluators used by Verified tasks, prompts, image processing and the VM image are upstream.
Details: [harness/HARNESS_CHANGES.md](harness/HARNESS_CHANGES.md).
