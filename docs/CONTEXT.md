# What the model sees at step k

Read from the harness's `mm_agents/qwen/{main,history,images,prompts}.py` and checked against live request dumps.
The builder imports this code; the strings below are for reading payloads, not for retyping.

- `system`: the system prompt with the XML tools definition, rebuilt each step from the processed image size.
- First `user` turn: screenshot 1 (`initial_state.png`), then the instruction prompt from
  `prompts.build_instruction_prompt` ("Please generate the next move according to the UI screenshot, instruction and
  previous actions.", "Instruction: {task}", "Previous actions:").
- Every later `user` turn: one screenshot wrapped as `"<tool_response>\n"` + image + `"\n</tool_response>"`.
- Every `assistant` turn: the stored response verbatim, `<think>` included. The context for step k ends with the user
  turn carrying screenshot k; the response to it is the training target.

| Knob | Meaning | r5 |
|---|---|---|
| `history_n` | Past steps kept as turns. | 100 (all steps at 50 max) |
| `image_max` | Upper bound on screenshots kept as images. | 10 |
| `fold_size` | When the count exceeds `image_max`, the oldest `fold_size` screenshots become the text "This screenshot has been collapsed." | 1 |

**Why one sample per step.** Folding depends on the target step, so a past turn renders differently depending on which
step is being trained; only episodes no longer than `image_max` steps are prefix-stable, and packing a trajectory into
one row is not equivalent.

**Images and coordinates.** `process_image` applies `smart_resize(factor=32, max_pixels≈13.1M)`: 1920×1080 becomes
1920×1088 (about 2k visual tokens). The model emits relative 0–999 coordinates, mapped to pixels as `x·W/999, y·H/999`;
the training label is `response`, never the scaled `action`.

**Thinking in history.** The serving engine runs `--reasoning-parser qwen3`; the client splices `reasoning_content`
back as `<think>…</think>\n\n` and stores that as the response, so history keeps every past step's thinking. The
Qwen chat template keeps history thinking only because every non-first user turn starts with `<tool_response>` and
ends with `</tool_response>`, which pins the template's last-query index at the first turn. One extra character in
that wrapper silently drops all history thinking (a 61,850-token prompt became 7,132). Render history through the
model's own chat template with the rollout's kwargs; do not strip or re-add thinking by hand.
