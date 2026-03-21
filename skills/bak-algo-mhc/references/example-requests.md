# Example Requests

Use this file as the expanded routing map for prompt interpretation, maintenance, and forward-testing.

## Positive Examples

### 1. Hugging Face from scratch
- User ask: `Add mHC to this Hugging Face Llama model.`
- Route: `HF + from_scratch`
- Read next: [hf-llama-qwen.md](hf-llama-qwen.md), then [portable-static-mhc.md](portable-static-mhc.md)

### 2. Hugging Face checkpoint retrofit
- User ask: `Retrofit this Qwen checkpoint with portable static mHC without breaking old weights.`
- Route: `HF + checkpoint_retrofit`
- Read next: [hf-llama-qwen.md](hf-llama-qwen.md), then [portable-static-mhc.md](portable-static-mhc.md)

### 3. Custom decoder from scratch
- User ask: `Implement residual-stream routing in this decoder-only Transformer.`
- Route: `custom decoder + from_scratch`
- Read next: [custom-decoder.md](custom-decoder.md), then [portable-static-mhc.md](portable-static-mhc.md)

### 4. nanoGPT-style from scratch
- User ask: `Add multi-stream residual connections to this nanoGPT-style model.`
- Route: `custom decoder + from_scratch`
- Read next: [custom-decoder.md](custom-decoder.md), then [portable-static-mhc.md](portable-static-mhc.md)

### 5. Hugging Face file-targeted integration
- User ask: `Port manifold-constrained hyper-connections into modeling_llama.py.`
- Route: `HF + from_scratch`
- Read next: [hf-llama-qwen.md](hf-llama-qwen.md), then [portable-static-mhc.md](portable-static-mhc.md)

### 6. Hugging Face cache-preserving retrofit
- User ask: `Integrate portable static mHC into modeling_qwen.py and preserve use_cache.`
- Route: `HF + checkpoint_retrofit`
- Read next: [hf-llama-qwen.md](hf-llama-qwen.md), then [portable-static-mhc.md](portable-static-mhc.md)

### 7. Custom decoder branch wrapping
- User ask: `Wrap the attention and MLP branches with mHC in this custom PyTorch decoder.`
- Route: `custom decoder + from_scratch`
- Read next: [custom-decoder.md](custom-decoder.md), then [portable-static-mhc.md](portable-static-mhc.md)

### 8. Custom decoder checkpoint-safe tuple preservation
- User ask: `Add checkpoint-safe mHC to this GPT-style decoder and preserve tuple outputs.`
- Route: `custom decoder + checkpoint_retrofit`
- Read next: [custom-decoder.md](custom-decoder.md), then [portable-static-mhc.md](portable-static-mhc.md)

## Non-Examples

### 9. Attention kernel optimization
- User ask: `Optimize the FlashAttention kernel in this Llama model.`
- Route: `Do not use this skill`
- Read next: None. Route to performance or kernel-specific work instead.

### 10. Encoder-decoder architecture
- User ask: `Add mHC to this encoder-decoder T5 model.`
- Route: `Do not use this skill`
- Read next: None. Route to an architecture-specific design instead.

### 11. MoE routing changes
- User ask: `Change the MoE router or expert dispatch in this model.`
- Route: `Do not use this skill`
- Read next: None. Route to MoE-specific logic instead.

### 12. Channel-first backbone
- User ask: `Add hyper-connections to this channel-first CNN backbone.`
- Route: `Do not use this skill`
- Read next: None. Route to a channel-first or CNN-specific design instead.
