# Hugging Face Llama / Qwen Playbook

This reference is for `transformers`-style decoder-only models. Do not rely on exact class names from a single version; prefer structural patterns instead.

## Structural Mapping
- Find where the embedding output enters the decoder stack.
- Find the two residual merges inside each decoder layer: the attention branch and the MLP branch.
- Find the hidden-state flow between the final norm and the lm head.

## Recommended Edits
- Perform stream expansion after the embedding and before the first decoder layer.
- Perform stream reduction after the final norm and before the lm head.
- Split each decoder layer into two branch wrappers:
  - attention branch: preserve the original input norm -> self attention order.
  - MLP branch: preserve the original post-attention norm -> mlp order.
- `StaticMHCAdapter` should wrap only residual routing. Do not move QKV projection, rope, or cache update logic into the adapter.

## Handling Common HF Returns
- `self_attn` often returns `(hidden_states, attn_weights, past_key_value)` or a similar structure.
- Send only the first hidden-state tensor back into the residual streams.
- Pass through `attn_weights`, `past_key_value`, cache objects, and auxiliary outputs unchanged.
- If the model class supports `use_cache`, `output_attentions`, or `output_hidden_states`, those switches must continue to work after the edit.

## Config and State Dicts
- Add the `mhc_*` configuration fields to the config or model args.
- When loading old checkpoints, do not rename existing weights.
- Allow new mHC parameters to initialize as missing keys, but make that step explicit in the implementation or logs.
- If you are retrofitting an existing checkpoint, default to the `checkpoint_retrofit` path instead of repo-like `repeat` expansion.

## Version Differences
- Class names such as `LlamaDecoderLayer`, `Qwen2DecoderLayer`, and `Qwen3DecoderLayer` will vary.
- Prefer the pattern `norm -> self_attn -> residual add -> norm -> mlp -> residual add`.
- If the model wraps a fused attention module, keep the adapter outside the branch and do not try to enter the fused kernel.

## Verification
- A minimal forward pass must work in both `use_cache=False` and `use_cache=True` modes.
- Attention extras must not be lost.
- The final logits shape must match the original model.
- When `mhc_enabled=False` or `num_streams=1`, behavior should fall back to the original residual path.
