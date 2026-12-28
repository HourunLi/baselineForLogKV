import json

import pytest
import torch
from safetensors.torch import load_file, save_file
from transformers import Qwen3Config, Qwen3ForCausalLM

from lla_bench.student import base_identity, load_teacher


@pytest.mark.parametrize("shard_size,dtype", [("1MB", torch.bfloat16), ("10KB", torch.float32)])
def test_v2_teacher_load(tmp_path, shard_size, dtype):
    cfg = Qwen3Config(hidden_size=16, num_hidden_layers=2, intermediate_size=48, head_dim=8,
                      num_attention_heads=2, num_key_value_heads=1, vocab_size=32,
                      tie_word_embeddings=False, sliding_window=None)
    Qwen3ForCausalLM(cfg).to(dtype).save_pretrained(tmp_path, max_shard_size=shard_size)
    reference = load_teacher(tmp_path)
    rng = torch.get_rng_state()
    teacher = load_teacher(tmp_path, device=torch.device("cpu"))
    assert torch.equal(torch.get_rng_state(), rng)
    assert not teacher.training and not any(p.requires_grad for p in teacher.parameters())
    assert teacher.config._attn_implementation == "sdpa"
    assert teacher.dtype == torch.bfloat16
    torch.testing.assert_close(teacher.state_dict(), reference.state_dict(), rtol=0, atol=0)
    torch.testing.assert_close(dict(teacher.named_buffers()), dict(reference.named_buffers()), rtol=0, atol=0)
    ids = torch.arange(12)[None]
    torch.testing.assert_close(teacher(ids).logits, reference(ids).logits, rtol=0, atol=0)

    index = tmp_path / "model.safetensors.index.json"
    if index.exists():
        original = index.read_text()
        index.write_text(original.replace('"lm_head.weight":', '"lm_head.weight": "bogus", "lm_head.weight":'))
        with pytest.raises(ValueError, match="duplicate key"):
            load_teacher(tmp_path, device="cpu")
        contents = json.loads(original)
        contents["weight_map"]["lm_head.weight"] = contents["weight_map"]["model.embed_tokens.weight"]
        index.write_text(json.dumps(contents))
        with pytest.raises(ValueError, match="inconsistent tensor index"):
            load_teacher(tmp_path, device="cpu")
        contents["weight_map"]["lm_head.weight"] = "../outside.safetensors"
        index.write_text(json.dumps(contents))
        with pytest.raises(ValueError, match="invalid Qwen3 shard"):
            base_identity(tmp_path)
    else:
        path = tmp_path / "model.safetensors"
        state = load_file(path)
        del state["lm_head.weight"]
        save_file(state, path)
        with pytest.raises(RuntimeError, match="lm_head.weight"):
            load_teacher(tmp_path, device="cpu")
        state["lm_head.weight"] = reference.lm_head.weight.to(torch.int8)
        save_file(state, path)
        with pytest.raises(ValueError, match="unsupported Qwen3 teacher dtype torch.int8"):
            load_teacher(tmp_path, device="cpu")
        config = tmp_path / "config.json"
        config.write_text(json.dumps({**json.loads(config.read_text()), "quantization_config": {"bits": 8}}))
        with pytest.raises(ValueError, match="unquantized Qwen3 teacher"):
            load_teacher(tmp_path, device="cpu")
