# From teacher rollouts to SFT samples

The pipeline turns raw OSWorld rollouts of the teacher (Qwen3.8-27B) on our generated tasks into ms-swift
training rows. Each layer makes one decision; each gate catches one class of error.

```
 rollout        teacher runs each task in a VM (harness/), one directory per task:
                traj.jsonl · step screenshots · initial_state.png · result.txt
 traj           one line per pyautogui action -> one step per model response
 trajaudit      blind judge grades every passing trajectory (never sees the checker)
 arb            arbitration where the checker and the judge disagree (sees the evaluator config)
 curate         keep / rescue / drop lists (the judge nominates, arbitration convicts)
 terminalfix    normalise the ending to an explicit terminate call, minimal intervention
 build          render step-k context with the harness's own code -> samples.jsonl + images/
 verify         every referenced image exists, is non-empty and belongs to one task
 corpusaudit    re-read the raw trajectories and check the corpus is still faithful to them
 to_swift       ms-swift rows: flat text with <image> markers + a parallel images list
```

## Rules the builder enforces

| Rule | Why |
|---|---|
| One sample per step, loss on the final assistant turn only | Once history exceeds the image window, the oldest screenshots fold to text, so a past turn renders differently depending on the target step: a packed trajectory is not equivalent. |
| Aggregate rows by `step_num` | The runner writes one line per pyautogui action; a multi-action step repeats the same response (v11: 3,770 lines / 3,470 steps). |
| Observation for step k = the last screenshot of step k−1 | `screenshot_file` on a row is taken after that action. |
| `initial_state.png` is history for every sample | Without it no sample of the trajectory can be built. |
| Last episode only | `traj.jsonl` is opened in append mode; a re-run stacks episodes. |
| Only `score == 1.0` | Conjunctive evaluators can emit partial scores. |
| Drop steps that call an undeclared action, anywhere in the trajectory | Training on them teaches hallucinated actions. |
| Truncate degenerate tails (identical runs ≥ 8, stalled WAIT / click loops) | Passing trajectories can end in loops the evaluator never sees. |
| Labels come from `response`, never `action` | The model emits relative 0–999 coordinates; `action` holds pixel coordinates already scaled. |
| Context rendered by the harness's own `mm_agents.qwen` code, screenshots re-encoded with its `process_image` | The sample cannot drift from what the rollout sent; disk pixels = seen pixels. |
| `--image-max 10 --fold-size 1` | The r5 window: the last 10 screenshots as images. A fold size above 1 makes the visible count saw-tooth below the window. |
| Image directory keys include the task id | Two trajectories can never write into one image directory (a real slug-collision incident). |

## Reproducing the r5 corpus

`$P` is the OSWorld venv's python with `PYTHONPATH=.:$OSWORLD_ROOT`; the judge / teacher endpoint is any
OpenAI-compatible server for Qwen3.8-27B (`--endpoint`), or the Anthropic API (`ANTHROPIC_API_KEY`) for the
`anthropic` backend.

```bash
# 1. blind judge over every passing trajectory
$P -m cua_sft.data.trajaudit RESULT_DIR --tasks TASKS_DIR --rubric v2req --effort low --workers 10 \
   --endpoint $QWEN_URL --out out/trajaudit_POOL.jsonl
# 2. arbitration on checker-vs-judge disagreements
$P -m cua_sft.data.arb RESULT_DIR --tasks TASKS_DIR --qwen out/trajaudit_POOL.jsonl \
   --opus out/trajaudit_POOL_opus.jsonl --out out/arb_POOL.jsonl
# 3. keep / rescue / drop lists (read-only over the raw trajectories)
$P -m cua_sft.data.curate --traj out/trajaudit_POOL.jsonl --arb out/arb_POOL.jsonl \
   --step out/stepaudit_POOL.jsonl --out-prefix out/curate_POOL
# 4. ending normalisation; the teacher must be the model that produced the trajectories
$P -m cua_sft.data.terminalfix RESULT_DIR --tasks TASKS_DIR \
   --targets out/curate_POOL_keep.jsonl --targets out/curate_POOL_rescue.jsonl \
   --out out/terminal_POOL.jsonl --harness $OSWORLD_ROOT \
   --backend qwen --endpoint $QWEN_URL --model qwen3.8-27b --effort low --workers 8 \
   --style-examples 3 --tail-policy auto --stall-min 2
# 5. build (r5: no think cap), then the gates
$P -m cua_sft.data.build RESULT_DIR --tasks TASKS_DIR --out OUT \
   --include out/curate_POOL_rescue.jsonl --exclude out/curate_POOL_drop.jsonl \
   --whole-traj-filter --terminal-rewrite out/terminal_POOL.jsonl --image-max 10 --fold-size 1
$P -m cua_sft.data.verify OUT
$P -m cua_sft.data.corpusaudit --corpus OUT --results-root RESULT_DIR --harness $OSWORLD_ROOT
$P -m cua_sft.data.to_swift OUT
```

Provenance: the released r5 corpus was built on 2026-08-21 at commit `e6b6e034` of our internal pipeline repository
(clean tree; the code in `cua_sft/` is that commit with import paths and hard-coded paths replaced), from
keep / rescue / drop lists and ending rewrites produced by the same judge, arbitration and terminalfix code.

`cua_sft/data/pipeline.sh RESULT_DIR TASKS_DIR OUT` runs the deterministic part (census → build → verify →
to_swift) in one command. r5 was built per pool (v11-100 and v11-500) and the two `train_swift.jsonl` files were
concatenated byte for byte: 362 trajectories, 6,474 samples, 6,489 images.

`cua_sft/data/test_filters.py` tests the trajectory filters (`python -m cua_sft.data.test_filters`).
