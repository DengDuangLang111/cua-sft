# WDM: a trained action selector for the SFT actor

At every step the actor (a2) samples 5 candidate responses; WDM sees the task, the last 5 steps of history, the
current screenshot and the 5 candidates, writes a short reason in its think block and answers `{"selection": N}`.
The chosen candidate is executed and kept in history. The actor is unchanged.

WDM = Qwen3.5-9B initialised from a2, full-parameter SFT on GPT-6.1-sol selections with the teacher's reasons
(released checkpoint: `armsel9b-r5k16cot-20261011-full8b`, step 1,563).

## Results

OSWorld-Verified eval50 (50 non-proxy tasks, 5 of them infeasible), one run each, temperature 1.0, pass = score 1:

| Setting | Pass | Mean score |
|---|---|---|
| a2 alone (1 response / step) | 34/50 (68%) | 0.698 |
| a2 + GPT-6.1-sol selector (effort high) | 39/50 (78%) | 0.798 |
| **a2 + WDM** | **39/50 (78%)** | **0.798** |

Held-out agreement with GPT-6.1-sol labels (2,876 states from 192 tasks never trained on): WDM 71.8%; a2 as an
untrained selector 51.3%; majority action 42%; GPT relabelling itself with a different candidate order 87.1%.

## Pipeline

All scripts reuse the selection prompt of [action-reward-models](https://github.com/piotr-teterwak/action-reward-models)
(`third_party/action_reward_models/selection_prompt.py`, `catts_vision_select_v2`), with four web → desktop wording
edits applied in `select_candidates.py`.

| Step | Script | What it does |
|---|---|---|
| 1. States | `states.py --corpus r5/train_swift.jsonl` | One state per corpus row (the actor's prompt at that step); r5 gives 4,181 training states, held out by task (20%). |
| 2. Candidates | `sample_candidates.py --draws 16` | 80 samples per state from a2 (eval protocol: temperature 1.0, top_p 0.95, top_k 20, thinking on), cut into 16 sets of 5. |
| 3. Labels | `select_candidates.py --explain --min-distinct 2` | GPT-6.1-sol (effort medium) writes 2–3 sentences, then picks; sets with one distinct action are skipped and duplicate action sets across draws removed. |
| 4. Training rows | `build_arm_data.py --cot` | Target = `<think>` teacher reason `</think>` + `{"selection": N}`, candidates in labeling order (the reason cites "Candidate N"); 33,338 rows. |
| 5. Training | `train_arm.sh` with `MODE=sel TUNER=full` | a2's own SFT recipe: full-parameter, vision frozen, lr 3e-6 cosine, warmup 0.1, 3 epochs, global batch 64, adam β2 0.999, ZeRO-2 offload; 1,563 steps. |
| 6. Online use | harness hook `OSTG_ARM_SELECT=5` → `select_candidates.select_live` | Sample 5 responses per step, WDM picks one. |

Without `--cot`, `build_arm_data.py` re-shuffles candidates per state because the teacher favours the first shown
position; the target follows the picked candidate to its new position.

## Running a2 + WDM on OSWorld-Verified

Serve a2 and WDM with vLLM (WDM with `--reasoning-parser qwen3`), then run the patched harness (`harness/`):

```bash
export OSTG_ARM_SELECT=5 OSTG_ARM_DIR=$PWD/selector \
       OSTG_ARM_URL=http://127.0.0.1:8001/v1 OSTG_ARM_MODEL=wdm OSTG_ARM_KEYFILE=/path/to/key \
       CATTS_VISION_MAX_TOKENS=1024          # thinking on; a reply is ~60 tokens
python scripts/python/run_multienv_qwen.py ...   # a2 protocol, see eval/a2.args.json
```

Each step's selection (candidates, pick, raw reply) is logged as an `ARM_SELECT` line in the runner log.
