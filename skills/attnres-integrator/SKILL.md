---
name: "attnres-integrator"
description: "Use when the user asks to add Attention Residuals / AttnRes / Block Attention Residuals to a decoder-only Transformer or LLM stack, including HuggingFace Transformers models such as Qwen, Llama, Mistral, Gemma, or a custom PyTorch decoder. Triggers for: 'add attention residuals to [model]', 'implement AttnRes', 'replace residual connection with depth attention', 'add block attention residuals', 'retrofit Qwen with attention residuals', 'add Moonshot Attention Residuals to transformers'. This skill provides a checkpoint-aware retrofit path for Full AttnRes and Block AttnRes, configuration design, logical-layer bookkeeping, HuggingFace integration, and validation guidance. Do not use for mHC / hyper-connections, MoE routing, FlashAttention kernel optimization, or encoder-decoder models."
---

# Attention Residuals Integrator

Retrofit Attention Residuals into decoder-only Transformers while preserving branch semantics, cache behavior, and baseline compatibility.

## Core Concept

Attention Residuals replaces fixed residual addition with learned depth-wise retrieval:

```text
h_l = sum_i softmax(q_l · norm(v_i)) * v_i
```

Two supported variants:
- `full`: current residual site attends over `embedding + all prior logical outputs`
- `block`: current residual site attends over `completed_blocks + partial_block`

For decoder-only pre-norm stacks, a transformer block usually contributes **two logical residual sites**:
- attention branch
- MLP branch

## Quick Start

1. Confirm the target model is decoder-only and pre-norm or RMSNorm-first.
2. Locate the two residual merges per block:
   - `residual + self_attn(norm(x))`
   - `residual + mlp(norm(x))`
3. Add config switches:
   - `attn_residual_variant`: `none | full | block`
   - `attn_residual_block_size`
   - `attn_residual_eps`
4. Implement a reusable depth mixer with:
   - per-site learned pseudo-query
   - key-side RMSNorm
   - softmax over depth dimension
5. Split each decoder layer into branch-level helpers:
   - `attn_output(...)`
   - `mlp_output(...)`
6. Move AttnRes orchestration to the model-level forward loop, not the attention kernel.
7. Preserve baseline behavior when `attn_residual_variant="none"`.

## Architecture Routing

- For HuggingFace decoder-only models such as Qwen/Llama/Mistral/Gemma:
  edit the model config, decoder layer helpers, and the model-level forward loop.
- For custom PyTorch decoder stacks:
  implement a reference mixer first, then wire it into the main training path.
- Reject encoder-decoder, channel-first, CNN, and MoE router-edit requests for this skill.
- Reject requests that are only about attention kernel speed or cache optimization.

## Integration Pattern

### Pattern A: Full AttnRes

```text
embedding
  ↓
site 0 input = mix([embedding])
site 0 output = attn_output(site 0 input)
site 1 input = mix([embedding, site 0 output])
site 1 output = mlp_output(site 1 input)
...
final = mix([embedding, all logical outputs])
```

### Pattern B: Block AttnRes

```text
state = {
  completed_blocks = [embedding],
  partial_block = None,
  completed_layers = 0,
}

site input = mix(completed_blocks + [partial_block if exists])
site output -> accumulate into partial_block
every block_size logical sites:
  move partial_block into completed_blocks
final = mix(completed_blocks + [partial_block if exists])
```

## Config Keys

| Key | Default | Description |
|-----|---------|-------------|
| `attn_residual_variant` | `"none"` | `none`, `full`, or `block` |
| `attn_residual_block_size` | `1` | Block size in logical residual sites |
| `attn_residual_eps` | `1e-6` | RMSNorm epsilon for key-side normalization |

## HuggingFace Playbook

### Config
- Add the three config fields above.
- Validate legal values eagerly.
- Keep default as `none` so old checkpoints still load.

### Decoder Layer
- Preserve the original full forward path for baseline mode.
- Add branch helpers:
  - `attn_output(hidden_states, ...)`
  - `mlp_output(hidden_states)`
- Keep tuple extras and cache handling inside attention unchanged.

### Model Forward
- Do not bury AttnRes logic inside `self_attn.forward`.
- Build the depth-mixing state in `Model.forward`.
- Treat each transformer block as two logical sites.
- For `variant=none`, run the original loop unchanged.
- For `variant=full/block`, run the branch-level loop and apply final norm after the mixer output.

### Checkpoint Retrofit
- Expect new warnings for missing AttnRes parameters during `from_pretrained`.
- This is normal: original checkpoints do not contain:
  - pseudo-queries
  - key-side norm weights
- Shared original weights should still load normally.

## Initialization Strategy

### Checkpoint Retrofit
- Keep original model weights from checkpoint.
- Zero-initialize pseudo-queries so early behavior starts as uniform averaging.
- Keep RMSNorm weights at ones.
- Compare against the same baseline checkpoint and same data.

### From Scratch
- Same reference implementation is fine.
- Block AttnRes is usually the practical default.

## Validation Checklist

- [ ] `attn_residual_variant="none"` reproduces original forward behavior.
- [ ] `block_size=1` matches `full` exactly or to numerical tolerance.
- [ ] Hidden-state shape is unchanged from baseline.
- [ ] `use_cache` and `past_key_values` still work in baseline mode.
- [ ] The model loads old checkpoints with only AttnRes params missing.
- [ ] Training starts and logs finite loss.
- [ ] Loss comparison against baseline uses the same checkpoint and same data.

## Common Issues

**Training hangs before first step**
- In large local `transformers` forks, import-time scanning can dominate startup.
- Distinguish startup/import delay from actual training failure before debugging AttnRes itself.

**Model tries to download from HF**
- Use local cached checkpoint paths or `local_files_only=True` when the machine has no outbound HF access.

**Too many missing weights on load**
- Missing only AttnRes-specific parameters is expected.
- Missing core attention/MLP/norm weights means the integration broke module names or model wiring.

**Block size confusion**
- Count in logical residual sites, not transformer blocks.
- One transformer block usually equals `2` logical sites.

**Cache or generation breaks**
- Keep attention interface unchanged and move AttnRes orchestration to the model loop.

## Non-Examples

- `Add mHC / hyper-connections to this model.` -> use the mHC skill
- `Optimize FlashAttention / SDPA kernel.` -> do not use this skill
- `Modify MoE router or experts.` -> do not use this skill
- `Add Attention Residuals to encoder-decoder T5.` -> do not use this skill
