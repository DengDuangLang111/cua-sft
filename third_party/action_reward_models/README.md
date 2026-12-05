# selection_prompt.py

From [action-reward-models](https://github.com/piotr-teterwak/action-reward-models) at commit `4d6dfff`
(`inference/selection_prompt.py`), with one change in `catts_vision_select_v2`:

- `gpt-6` models are treated as reasoning models (`max_completion_tokens`, no temperature). Without it a GPT-6 model
  gets `max_tokens`, the API returns 400, and the function silently falls back to the first shown candidate.
- `ARBITER_REASONING_EFFORT` sets `reasoning_effort` on that path (the WDM labels used `medium`).

```diff
-    is_reasoning = any(x in model for x in ("o4", "o3", "o1", "gpt-5"))
+    is_reasoning = any(x in model for x in ("o4", "o3", "o1", "gpt-5", "gpt-6"))
@@
         if os.environ.get("ARBITER_NO_THINK") == "1":
             api_kwargs["reasoning_effort"] = "none"  # suppress hidden reasoning
+        elif os.environ.get("ARBITER_REASONING_EFFORT"):
+            api_kwargs["reasoning_effort"] = os.environ["ARBITER_REASONING_EFFORT"]
```

A served WDM (any model name outside those lists) takes the other path: temperature 0, `max_tokens` =
`CATTS_VISION_MAX_TOKENS`.
