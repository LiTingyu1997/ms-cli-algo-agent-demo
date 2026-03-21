---
name: "mhc-retrofit"
description: "This skill should be used when the user asks to \"add mHC\", \"add hyper-connections\", \"add manifold-constrained hyper-connections\", \"retrofit with mHC\", \"implement residual-stream routing\", or \"add multi-stream residual connections\" to a decoder-only Transformer, or mentions Llama, Qwen, Hugging Face `modeling_llama.py` / `modeling_qwen.py`, nanoGPT, or a custom PyTorch decoder stack. It provides portable static mHC integration and checkpoint-safe retrofit guidance for branch wrapping, tuple-output preservation, cache preservation, old-checkpoint compatibility, and stable final residual reduction, not attention-kernel optimization, MoE routing, encoder-decoder integration, or channel-first architectures."
---

# mHC Retrofit

Retrofit portable static mHC into decoder-only Transformers while preserving branch semantics and checkpoint safety.

## Quick Start
1. Confirm the model is pre-norm, decoder-only, and has one residual merge after the attention branch and one after the MLP branch.
2. Read [portable-static-mhc.md](references/portable-static-mhc.md) before editing code.
3. Route to the Hugging Face or custom decoder playbook.
4. Select `from_scratch` or `checkpoint_retrofit`.
5. Add `mhc_enabled`, `mhc_num_streams`, `mhc_projection`, `mhc_sinkhorn_iters`, `mhc_sinkhorn_tau`, `mhc_residual_identity_mix`, and `mhc_residual_alpha`.
6. Expand streams once at model entry, reduce streams once after the final norm, and wrap both residual branches with a `StaticMHCAdapter`-style interface.
7. Reuse [portable_static_mhc.py](assets/templates/portable_static_mhc.py) and [test_static_mhc.py](assets/templates/test_static_mhc.py) as the reference implementation and baseline validation suite.

## Architecture Routing
- For Hugging Face Llama/Qwen models or edits in `modeling_llama.py` / `modeling_qwen.py`, read [hf-llama-qwen.md](references/hf-llama-qwen.md) and then [portable-static-mhc.md](references/portable-static-mhc.md).
- For nanoGPT-style or custom PyTorch decoder stacks, read [custom-decoder.md](references/custom-decoder.md) and then [portable-static-mhc.md](references/portable-static-mhc.md).
- Reject models that are not decoder-only, not pre-norm, or do not expose distinct attention and MLP residual merges.
- Reject channel-first, encoder-decoder, MoE/router-edit, and attention-kernel optimization requests; route them elsewhere instead of forcing this skill.

## Implementation Path
- Select `from_scratch` for new training or re-pretraining. Use `expand_streams_repeat` + `reduce_streams_sum`, initialize `H_res` with a diagonal-dominant bias, select one primary stream for `H_pre`, and zero-initialize `H_post_logits`.
- Select `checkpoint_retrofit` for existing Llama/Qwen/GPT-style checkpoints. Use `expand_streams_identity_safe` + `reduce_streams_sum`, initialize `H_pre` and `H_post` to stream `0`, bias `H_res` more strongly toward identity, and enable `mhc_residual_identity_mix` when needed.
- Preserve original branch semantics; do not rewrite the norm -> attn -> residual add -> norm -> mlp -> residual add order.
- Route only the first hidden-state tensor through the residual adapter. Preserve tuple extras such as `past_key_value`, `output_attentions`, `use_cache`, and auxiliary outputs unchanged.
- Keep portable static mHC as the default. Do not implement the paper's dynamic mappings, multi-frac variants, or multi-view variants.
- Keep the target hidden state sequence-last as `[batch, ..., dim]`.

## Example Requests
Use these examples for routing and forward-testing; the real trigger surface lives in frontmatter and agent metadata.

- `Add mHC to this Hugging Face Llama model.` -> `HF + from_scratch`
- `Retrofit this Qwen checkpoint with portable static mHC without breaking old weights.` -> `HF + checkpoint_retrofit`
- `Implement residual-stream routing in this decoder-only Transformer.` -> `custom decoder + from_scratch`
- `Add multi-stream residual connections to this nanoGPT-style model.` -> `custom decoder + from_scratch`
- `Port manifold-constrained hyper-connections into modeling_llama.py.` -> `HF + from_scratch`
- `Integrate portable static mHC into modeling_qwen.py and preserve use_cache.` -> `HF + checkpoint_retrofit`
- `Wrap the attention and MLP branches with mHC in this custom PyTorch decoder.` -> `custom decoder + from_scratch`
- `Add checkpoint-safe mHC to this GPT-style decoder and preserve tuple outputs.` -> `custom decoder + checkpoint_retrofit`

See [example-requests.md](references/example-requests.md) for the full routing notes and next-reference mapping.

## Non-Examples
- `Optimize the FlashAttention kernel in this Llama model.` -> `Do not use this skill`
- `Add mHC to this encoder-decoder T5 model.` -> `Do not use this skill`
- `Change the MoE router or expert dispatch in this model.` -> `Do not use this skill`
- `Add hyper-connections to this channel-first CNN backbone.` -> `Do not use this skill`

## Validation Requirements
- Confirm `H_res` row and column sums stay close to `1` and all entries stay non-negative.
- Confirm `H_pre` and `H_post` stay non-negative.
- Confirm `num_streams = 1` degenerates to a normal residual connection.
- Confirm repo-like `repeat + sum` amplifies magnitude while `identity_safe + sum` preserves baseline amplitude.
- Confirm gradients reach `H_res_logits`, `H_pre_logits`, `H_post_logits`, and `H_res_alpha_logit` when identity mix is enabled.
- For Hugging Face attention, confirm `use_cache`, `past_key_value`, `output_attentions`, and tuple outputs remain intact.
- Run [test_static_mhc.py](assets/templates/test_static_mhc.py) or equivalent repo-native tests after integration.
