# Portable Static mHC

This reference is the skill's default mathematical and engineering baseline. The goal is to distill the static per-layer mHC from the local `mHC-manifold-constrained-hyper-connections` repository into a portable version for general decoder-only Transformers.

## Hard Invariants
- `H_res` must be doubly stochastic: non-negative entries, row sums approximately 1, and column sums approximately 1.
- `H_pre` and `H_post` must be non-negative. The default implementation uses softmax normalization.
- The branch input dimension must stay at the original hidden size; do not expose `num_streams` to the attention or MLP itself.
- Expand only once at the model entry, and reduce only once after the final norm.
- If the branch returns extra values, replace only the first hidden-state tensor and leave the remaining leaves unchanged.

## Paper vs. local repo vs. skill default

| Item | DeepSeek paper | Local repo | Skill default |
| --- | --- | --- | --- |
| `H_res` source | dynamic + static | static only | static only |
| `H_res` projection | Sinkhorn-Knopp | Sinkhorn or orthostochastic | Sinkhorn default, orthostochastic optional |
| `H_pre` / `H_post` | sigmoid / `2 * sigmoid` | softmax | softmax |
| System optimization | fused kernels + recompute + parallel overlap | no production kernels | explicitly out of scope |
| Goal | paper-faithful scalable training | research prototype | portable retrofit for Llama/Qwen-style code |

## Two Rollout Modes

### `from_scratch`
- Use `expand_streams_repeat` at the entry and `reduce_streams_sum` at the exit.
- This path matches the local reference repository and is better suited for training from scratch or re-pretraining.
- Initialize `H_res_logits` with zeros on the diagonal and large negative values off the diagonal.
- Choose one primary stream for `H_pre_logits`, typically via `layer_index % num_streams`.
- Zero-initialize `H_post_logits` so softmax starts from a uniform distribution.

### `checkpoint_retrofit`
- Use `expand_streams_identity_safe` at the entry, and still use `reduce_streams_sum` at the exit.
- Set both `H_pre_logits` and `H_post_logits` to stream 0 first.
- Use a stronger diagonal bias for `H_res_logits` so the initial state stays closer to the identity.
- If the existing checkpoint is sensitive, enable `mhc_residual_identity_mix=True` together with a small `mhc_residual_alpha`.
- This intentionally deviates from the local reference repository, because the repo's `repeat + sum` amplifies the magnitude by `num_streams` and is not suitable for directly retrofitting existing Llama/Qwen weights.

## Reference Config Keys
- `mhc_enabled`
- `mhc_num_streams`
- `mhc_projection`
- `mhc_sinkhorn_iters`
- `mhc_sinkhorn_tau`
- `mhc_residual_identity_mix`
- `mhc_residual_alpha`

## `StaticMHCAdapter` Interface Contract
- The input residuals shape is `[batch * num_streams, ..., dim]`.
- The branch input shape is `[batch, ..., dim]`.
- The first tensor leaf in the branch output is routed back into the residual streams.
- The returned residuals shape must match the input shape.
- When `num_streams = 1`, the adapter must degenerate to a standard residual block.

## Verification Checklist
- The result of `project_h_res()` should have row and column sums close to 1.
- The minimum values of `project_h_pre()` / `project_h_post()` should be non-negative.
- The numeric test for `repeat + sum` should clearly expose the magnitude amplification effect.
- The numeric test for `identity_safe + sum` should clearly preserve the baseline magnitude.
- Gradients should flow to `H_res_logits`, `H_pre_logits`, `H_post_logits`, and the optional `H_res_alpha_logit`.
