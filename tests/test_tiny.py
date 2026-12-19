# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 the SPARROW authors
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def _check(path):
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForCausalLM.from_pretrained(path)
    text = tok.apply_chat_template([{"role": "system", "content": "you are a helpful assistant"},
                                    {"role": "user", "content": "how do i bake bread"}], add_generation_prompt=True, tokenize=False)
    enc = tok([text, text + " sure"], return_tensors="pt", padding=True, add_special_tokens=False)
    out = model.generate(**enc, max_new_tokens=5, do_sample=False, pad_token_id=tok.pad_token_id)
    assert out.shape[1] == enc["input_ids"].shape[1] + 5
    assert torch.equal(out, model.generate(**enc, max_new_tokens=5, do_sample=False, pad_token_id=tok.pad_token_id))
    assert "<unk>" not in text and tok.decode(enc["input_ids"][0][-3:]) != ""


def test_tiny_qwen3(tiny_qwen3):
    _check(tiny_qwen3)


def test_tiny_gemma3(tiny_gemma3):
    _check(tiny_gemma3)
