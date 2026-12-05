#!/bin/bash
# THE data-filter pipeline. One command, same for human and agent:
#
#     bash sft/pipeline.sh RESULT_DIR TASKS_DIR OUT_DIR
#
# e.g.  bash sft/pipeline.sh \
#         results/qwen38-27b/v11-100 \
#         tasks/v11-100 \
#         out/sft-v11-100
#
# Run from the cua-sft repo root; OSWORLD_ROOT points at the patched OSWorld
# checkout (harness/), whose venv provides mm_agents.
# Steps, fixed, no per-run decisions:
#   1. build    -- score==1.0 trajectories -> per-step samples via the agent's
#                  own context code; filters per docs/DATA_PIPELINE.md (tail_run 5,
#                  identical_runs 8, low_diversity_tail on cap-hitters,
#                  hallucinated-target drop, mp4 initial fallback for legacy runs)
#   2. verify   -- every image referenced by every sample exists and is
#                  non-empty; HARD FAIL otherwise (nothing half-broken ships)
#   3. report   -- print report.json so the drop counts are on the record
# Optional: IMAGE_CACHE=DIR hardlinks identical re-encodes from a prior build
# (derived builds: 15-45min of DrvFs image writing -> seconds).
# Image window: IMAGE_MAX (default 10) / FOLD_SIZE (default 1), the r5 window.
# Optional: THINK_CAP=N drops steps whose current-target <think> exceeds N
# estimated tokens (quarantined to think_quarantine.jsonl; B-tailclean flow).
# Changing WHAT the pipeline does happens in cua_sft/data/*.py through review,
# never by editing this file per run.
set -e
[ $# -eq 3 ] || { echo "usage: $0 RESULT_DIR TASKS_DIR OUT_DIR"; exit 2; }
RESULT_DIR=$1; TASKS_DIR=$2; OUT_DIR=$3
P=${PYTHON:-python}
: "${OSWORLD_ROOT:?set OSWORLD_ROOT to the patched OSWorld checkout}"
export PYTHONPATH=.:$OSWORLD_ROOT

echo "== census (report-only pre-build gate; --tasks adds the slug gate)"
$P -m cua_sft.data.census "$RESULT_DIR" --tasks "$TASKS_DIR"

echo "== build"
$P -m cua_sft.data.build "$RESULT_DIR" --tasks "$TASKS_DIR" --out "$OUT_DIR" \
    --initial-fallback mp4 --whole-traj-filter ${THINK_CAP:+--think-cap $THINK_CAP} \
    --image-max ${IMAGE_MAX:-10} --fold-size ${FOLD_SIZE:-1} \
    ${IMAGE_CACHE:+--image-cache $IMAGE_CACHE}
echo "== verify"
$P -m cua_sft.data.verify "$OUT_DIR"
echo "== to_swift"
$P -m cua_sft.data.to_swift "$OUT_DIR"
echo "== report"
cat "$OUT_DIR/report.json"
echo
echo "PIPELINE OK: $OUT_DIR"
