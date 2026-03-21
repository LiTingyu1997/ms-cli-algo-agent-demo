from __future__ import annotations

import re
from pathlib import Path

import yaml


SKILL_DIR = Path(__file__).resolve().parents[1]
SKILL_MD = SKILL_DIR / "SKILL.md"
OPENAI_YAML = SKILL_DIR / "agents" / "openai.yaml"
EXAMPLE_REQUESTS = SKILL_DIR / "references" / "example-requests.md"

DESCRIPTION_PREFIX = (
    'This skill should be used when the user asks to "add mHC", '
    '"add hyper-connections", "add manifold-constrained hyper-connections", '
    '"retrofit with mHC", "implement residual-stream routing", or '
    '"add multi-stream residual connections" to a decoder-only Transformer, '
    "or mentions Llama, Qwen, Hugging Face `modeling_llama.py` / "
    "`modeling_qwen.py`, nanoGPT, or a custom PyTorch decoder stack."
)

EXPECTED_SECTIONS = [
    "## Quick Start",
    "## Architecture Routing",
    "## Implementation Path",
    "## Example Requests",
    "## Non-Examples",
    "## Validation Requirements",
]

EXPECTED_POSITIVE_EXAMPLES = [
    "- `Add mHC to this Hugging Face Llama model.` -> `HF + from_scratch`",
    "- `Retrofit this Qwen checkpoint with portable static mHC without breaking old weights.` -> `HF + checkpoint_retrofit`",
    "- `Implement residual-stream routing in this decoder-only Transformer.` -> `custom decoder + from_scratch`",
    "- `Add multi-stream residual connections to this nanoGPT-style model.` -> `custom decoder + from_scratch`",
    "- `Port manifold-constrained hyper-connections into modeling_llama.py.` -> `HF + from_scratch`",
    "- `Integrate portable static mHC into modeling_qwen.py and preserve use_cache.` -> `HF + checkpoint_retrofit`",
    "- `Wrap the attention and MLP branches with mHC in this custom PyTorch decoder.` -> `custom decoder + from_scratch`",
    "- `Add checkpoint-safe mHC to this GPT-style decoder and preserve tuple outputs.` -> `custom decoder + checkpoint_retrofit`",
]

EXPECTED_NEGATIVE_EXAMPLES = [
    "- `Optimize the FlashAttention kernel in this Llama model.` -> `Do not use this skill`",
    "- `Add mHC to this encoder-decoder T5 model.` -> `Do not use this skill`",
    "- `Change the MoE router or expert dispatch in this model.` -> `Do not use this skill`",
    "- `Add hyper-connections to this channel-first CNN backbone.` -> `Do not use this skill`",
]


def _load_frontmatter_and_body() -> tuple[dict[str, str], str]:
    text = SKILL_MD.read_text(encoding="utf-8")
    match = re.match(r"^---\n(.*?)\n---\n(.*)$", text, re.DOTALL)
    assert match, "SKILL.md must contain YAML frontmatter"
    frontmatter = yaml.safe_load(match.group(1))
    body = match.group(2)
    return frontmatter, body


def test_frontmatter_trigger_contract() -> None:
    frontmatter, _ = _load_frontmatter_and_body()
    description = frontmatter["description"]

    assert frontmatter["name"] == "mhc-retrofit"
    assert description.startswith(DESCRIPTION_PREFIX)
    assert description.startswith("This skill should be used when")
    assert 80 <= len(description.split()) <= 110

    for phrase in (
        '"add mHC"',
        '"add hyper-connections"',
        '"add manifold-constrained hyper-connections"',
        '"retrofit with mHC"',
        '"implement residual-stream routing"',
        '"add multi-stream residual connections"',
    ):
        assert phrase in description

    for term in (
        "Llama",
        "Qwen",
        "modeling_llama.py",
        "modeling_qwen.py",
        "nanoGPT",
        "custom PyTorch decoder stack",
    ):
        assert term in description

    for exclusion in (
        "attention-kernel optimization",
        "MoE routing",
        "encoder-decoder integration",
        "channel-first architectures",
    ):
        assert exclusion in description


def test_skill_body_uses_new_sections_and_imperative_language() -> None:
    _, body = _load_frontmatter_and_body()

    assert "## When to use" not in body
    for section in EXPECTED_SECTIONS:
        assert section in body

    for line in (
        "Confirm the model is pre-norm, decoder-only, and has one residual merge after the attention branch and one after the MLP branch.",
        "Select `from_scratch` or `checkpoint_retrofit`.",
        "Reject models that are not decoder-only, not pre-norm, or do not expose distinct attention and MLP residual merges.",
        "Preserve original branch semantics; do not rewrite the norm -> attn -> residual add -> norm -> mlp -> residual add order.",
    ):
        assert line in body


def test_agent_metadata_matches_canonical_wording() -> None:
    data = yaml.safe_load(OPENAI_YAML.read_text(encoding="utf-8"))
    interface = data["interface"]

    assert interface["display_name"] == "mHC Retrofit"
    assert interface["short_description"] == "Retrofit static mHC into decoder-only Transformers"
    assert interface["default_prompt"] == (
        "Use $mhc-retrofit to retrofit portable static mHC into this Hugging Face "
        "Llama/Qwen, nanoGPT-style, or custom decoder-only Transformer while "
        "preserving branch order, tuple outputs, and checkpoint-safe routing when needed."
    )
    assert "$mhc-retrofit" in interface["default_prompt"]
    for term in (
        "portable static mHC",
        "Hugging Face Llama/Qwen",
        "nanoGPT-style",
        "tuple outputs",
        "checkpoint-safe",
    ):
        assert term in interface["default_prompt"]


def test_example_sections_cover_positive_and_negative_requests() -> None:
    _, body = _load_frontmatter_and_body()

    assert (
        "Use these examples for routing and forward-testing; the real trigger surface lives in frontmatter and agent metadata."
        in body
    )

    for example in EXPECTED_POSITIVE_EXAMPLES:
        assert example in body

    for example in EXPECTED_NEGATIVE_EXAMPLES:
        assert example in body

    example_section = body.split("## Example Requests", 1)[1].split("## Non-Examples", 1)[0]
    non_example_section = body.split("## Non-Examples", 1)[1].split(
        "## Validation Requirements", 1
    )[0]

    assert example_section.count("->") == 8
    assert non_example_section.count("Do not use this skill") == 4


def test_example_reference_has_structured_routing_blocks() -> None:
    text = EXAMPLE_REQUESTS.read_text(encoding="utf-8")

    assert "## Positive Examples" in text
    assert "## Non-Examples" in text
    assert text.count("- User ask:") == 12
    assert text.count("- Route:") == 12
    assert text.count("- Read next:") == 12

    for prompt in (
        "Add mHC to this Hugging Face Llama model.",
        "Retrofit this Qwen checkpoint with portable static mHC without breaking old weights.",
        "Implement residual-stream routing in this decoder-only Transformer.",
        "Add multi-stream residual connections to this nanoGPT-style model.",
        "Port manifold-constrained hyper-connections into modeling_llama.py.",
        "Integrate portable static mHC into modeling_qwen.py and preserve use_cache.",
        "Wrap the attention and MLP branches with mHC in this custom PyTorch decoder.",
        "Add checkpoint-safe mHC to this GPT-style decoder and preserve tuple outputs.",
        "Optimize the FlashAttention kernel in this Llama model.",
        "Add mHC to this encoder-decoder T5 model.",
        "Change the MoE router or expert dispatch in this model.",
        "Add hyper-connections to this channel-first CNN backbone.",
    ):
        assert prompt in text

    for route in (
        "HF + from_scratch",
        "HF + checkpoint_retrofit",
        "custom decoder + from_scratch",
        "custom decoder + checkpoint_retrofit",
        "Do not use this skill",
    ):
        assert route in text
