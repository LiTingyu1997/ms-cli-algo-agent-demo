# Custom Decoder Playbook

This reference is for nanoGPT, llama-like, and custom PyTorch decoder-only Transformers.

## Structural Assumptions
- Hidden states are sequence-last by default: `[batch, seq, dim]`.
- The model entry point is usually token embedding, position embedding, and dropout.
- Each block usually has two residual merges: one for the attention branch and one for the MLP branch.
- The model ends with `ln_f` / `norm`, followed by the lm head.

## Minimal Retrofit Steps
- Perform stream expansion after the embeddings are combined.
- Wrap each block's attention branch in `StaticMHCAdapter`.
- Wrap each block's MLP branch in a second `StaticMHCAdapter`.
- Perform stream reduction after the final norm.
- Do not repeat expand / reduce inside each layer.

## Branch Wrapping Guidance
- The attention branch handles the original `norm -> attn` path.
- The MLP branch handles the original `norm -> mlp` path.
- If the custom attention only returns a tensor, let the adapter handle it directly.
- If it returns a tuple, replace only the first hidden-state tensor.

## Configuration Guidance
- Add flat `mhc_*` config keys directly, instead of introducing extra nested config objects.
- Use the defaults from the root skill document.
- Keep `mhc_projection="sinkhorn"` as the default.
- Enable `orthostochastic` only when the user explicitly requests it.

## Initialization Guidance
- Use `expand_streams_repeat` for training from scratch.
- Use `expand_streams_identity_safe` when retrofitting an existing checkpoint.
- If you need more conservative behavior, enable `mhc_residual_identity_mix` and keep alpha small.

## Template Requirements
- The reference template must use pure PyTorch reshape / view / einsum operations.
- Do not introduce `einops`, TileLang, or extra systems dependencies.
- The template should stay readable and copyable, rather than being tied to one repository layout.

## Validation
- A single block's input and output shapes stay unchanged.
- The final logits shape for the whole model stays unchanged.
- Gradients flow to the new parameters.
- With `num_streams=1`, the adapter degenerates to a normal residual block.
