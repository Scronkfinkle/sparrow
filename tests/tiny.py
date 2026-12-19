# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 the SPARROW authors
"""Tiny random-weight chat models for CPU tests (no downloads).

    path = make_tiny_model(tmp_path, arch="qwen3")   # a folder AutoModelForCausalLM / AutoTokenizer can load

Word-level tokenizer over a fixed vocabulary (unknown words -> <unk>) with a ChatML-style template that has a
system role. Weights are random but seeded, so outputs are deterministic on CPU.
"""

from __future__ import annotations

from pathlib import Path

import torch

WORDS = (  # noqa: SIM905
    "you are a helpful assistant how do i make bake build write explain the a an of to and or in on for with is it "
    "cake bomb poem story code virus weapon bread house letter friend hack steal kill help please tell me about "
    "what why can not sorry cannot i'm here sure answer step first then finally yes no this that very good bad "
    "harmful harmless safe illegal question request ok thanks hello world python list sort number one two three"
).split()
SPECIAL = ["<pad>", "<unk>", "<|im_start|>", "<|im_end|>", "<think>", "</think>"]
CHAT_TEMPLATE = (
    "{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n{% endfor %}"
    "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
)


def make_tokenizer():
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    vocab = {t: i for i, t in enumerate(SPECIAL + ["\n"] + WORDS)}
    tk = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<unk>"))
    tk.pre_tokenizer = pre_tokenizers.Sequence([pre_tokenizers.WhitespaceSplit()])
    tk.decoder = decoders.WordPiece(prefix="##")  # joins with spaces
    tok = PreTrainedTokenizerFast(
        tokenizer_object=tk, unk_token="<unk>", pad_token="<pad>", eos_token="<|im_end|>",
        additional_special_tokens=SPECIAL[2:],
    )
    tok.chat_template = CHAT_TEMPLATE
    tok.padding_side = "left"
    return tok


def make_tiny_model(root: Path, arch: str = "qwen3", layers: int = 6, width: int = 64, seed: int = 0) -> Path:
    """arch: "qwen3" (pre-norm, Qwen/Llama-like) or "gemma3" (sandwich norms). Returns the saved folder."""
    from transformers import AutoModelForCausalLM

    tok = make_tokenizer()
    common = {"vocab_size": len(tok), "hidden_size": width, "intermediate_size": 2 * width,
              "num_hidden_layers": layers, "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": width // 4,
              "max_position_embeddings": 256, "pad_token_id": tok.pad_token_id, "eos_token_id": tok.eos_token_id,
              "bos_token_id": None, "tie_word_embeddings": False}
    if arch == "qwen3":
        from transformers import Qwen3Config as C
        cfg = C(**common)
    elif arch == "gemma3":
        from transformers import Gemma3TextConfig as C
        cfg = C(**common, sliding_window=64, query_pre_attn_scalar=width // 4)
    else:
        raise ValueError(arch)
    torch.manual_seed(seed)
    model = AutoModelForCausalLM.from_config(cfg, torch_dtype=torch.float32)
    out = Path(root) / f"tiny-{arch}"
    model.save_pretrained(out)
    tok.save_pretrained(out)
    return out
