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
| Start from `score == 1.0`; `--include` adds evaluator-failed trajectories arbitration ruled correct, `--exclude` removes evaluator passes ruled false | Conjunctive evaluators can emit partial scores, and generated evaluators have bugs both ways. In r5: 65 of the 362 trajectories were rescued, 28 evaluator passes were excluded. |
| Drop steps that call an undeclared action, anywhere in the trajectory | Training on them teaches hallucinated actions. |
| Truncate degenerate tails (identical runs ≥ 8, stalled WAIT / click loops) | Passing trajectories can end in loops the evaluator never sees. |
| Labels come from `response`, never `action` | The model emits relative 0–999 coordinates; `action` holds pixel coordinates already scaled. |
| Context rendered by the harness's own `mm_agents.qwen` code, screenshots re-encoded with its `process_image` | The sample cannot drift from what the rollout sent; disk pixels = seen pixels. |
| `--image-max 10 --fold-size 1` | The r5 window: the last 10 screenshots as images. A fold size above 1 makes the visible count saw-tooth below the window. |
| Image directory keys include the task id | Two trajectories can never write into one image directory (a real slug-collision incident). |

## Reproducing the r5 corpus

`$P` is the OSWorld venv's python with `PYTHONPATH=.:$OSWORLD_ROOT`. Qwen-backend stages call an OpenAI-compatible
server for Qwen3.8-27B (`--endpoint`); the Claude judge and the arbiter use the Anthropic API (`ANTHROPIC_API_KEY`).
Per pool (r5 has two: v11-100 and v11-500):

```bash
# 1. blind judges over every trajectory: Qwen3.8-27B with the requirement rubric, and Claude Opus with rubric v1
$P -m cua_sft.data.trajaudit RESULT_DIR --tasks TASKS_DIR --rubric v2req --effort low --workers 10 \
   --endpoint $QWEN_URL --out out/trajaudit2req_POOL_qwen.jsonl
$P -m cua_sft.data.trajaudit RESULT_DIR --tasks TASKS_DIR --backend anthropic --model $CLAUDE_MODEL \
   --out out/trajaudit_POOL_opus.jsonl
# 2. step-level audit (flags weak steps for curation)
$P -m cua_sft.data.stepaudit RESULT_DIR --tasks TASKS_DIR --endpoint $QWEN_URL --out out/stepaudit_POOL.jsonl
# 3. two-stage arbitration where the checker and the judges disagree (the arbiter sees the evaluator config)
$P -m cua_sft.data.arb RESULT_DIR --tasks TASKS_DIR --protocol v2 --qwen out/trajaudit2req_POOL_qwen.jsonl \
   --opus out/trajaudit_POOL_opus.jsonl --out out/arbv2_POOL.jsonl
# 4. lists: keep (tier1 + tier2), rescue, drop -- read-only over the raw trajectories
$P -m cua_sft.data.curate --traj out/trajaudit2req_POOL_qwen.jsonl --traj out/trajaudit_POOL_opus.jsonl \
   --arb out/arbv2_POOL.jsonl --step out/stepaudit_POOL.jsonl --min-score 9 --corpus-includes-tier2 \
   --out-prefix out/final_POOL
# 5. ending normalisation; the teacher must be the model that produced the trajectories
$P -m cua_sft.data.terminalfix RESULT_DIR --tasks TASKS_DIR \
   --targets out/final_POOL_keep.jsonl --targets out/final_POOL_rescue.jsonl \
   --out out/terminal_POOL.jsonl --harness $OSWORLD_ROOT \
   --backend qwen --endpoint $QWEN_URL --model qwen3.8-27b --effort low --workers 8 \
   --style-examples 3 --tail-policy auto --stall-min 2
# 6. build (exactly the r5 build command), then the gates
$P -m cua_sft.data.build RESULT_DIR --tasks TASKS_DIR --out OUT \
   --include out/final_POOL_rescue.jsonl --exclude out/final_POOL_drop.jsonl \
   --whole-traj-filter --terminal-rewrite out/terminal_POOL.jsonl --image-max 10 --fold-size 1
$P -m cua_sft.data.verify OUT
$P -m cua_sft.data.corpusaudit --corpus OUT --results-root RESULT_DIR --harness $OSWORLD_ROOT
$P -m cua_sft.data.to_swift OUT
```

Provenance. Step 6 is the exact command that built r5 (2026-08-21, our internal pipeline at commit `e6b6e034`,
clean tree; `cua_sft/` is that commit with import paths and hard-coded paths replaced). Steps 1–5 ran on 2026-08-17
with the same code; for v11-100 the curated lists were 69 keep (50 tier1 + 19 tier2), 7 rescue, 4 drop. The arbitration
inputs to step 4 also included a few targeted re-arbitration files (lenient checkers, weak endings); steps 1–5 call LLM
judges, so a re-run will not reproduce the lists exactly. The lists and ending rewrites are not part of this release.

Reproducibility check (2026-12-04): running step 6 with this repository's code on the same rollouts and lists
rebuilt the v11-100 pool with byte-identical images and `report.json`, and `samples.jsonl` / `train_swift.jsonl`
identical except one line. The harness writes `datetime.today()` into the system prompt ("The current date is …"),
so a corpus carries its build date: every r5 sample says Friday, August 21, 2026 (the teacher rollouts ran on
2026-08-14).

`cua_sft/data/pipeline.sh RESULT_DIR TASKS_DIR OUT` runs the deterministic part (census → build → verify →
to_swift) in one command. r5 was built per pool (v11-100 and v11-500) and the two `train_swift.jsonl` files were
concatenated byte for byte: 362 trajectories, 6,474 samples, 6,489 images.

`cua_sft/data/test_filters.py` tests the trajectory filters (`python -m cua_sft.data.test_filters`).
