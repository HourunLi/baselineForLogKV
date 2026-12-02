import json
import os
import subprocess
import sys
from dataclasses import asdict
from types import SimpleNamespace

import pytest
import torch
import yaml


def test_8b_long_context_stages():
    result = subprocess.check_output(["bash", "majob.sh", "configs/niah/qwen8b.yaml", "--print-config"],
                                     env={**os.environ, "H2O_PYTHON": sys.executable})
    rows = {row["folder"]: row for row in json.loads(result)["stages"]}
    lengths = {"32k": 32768, "64k": 65536, "128k": 131072, "256k": 262144, "512k": 524288, "1m": 1048576}
    assert set(rows) == {f"long{label}/{phase}" for label in lengths for phase in ("main", "niah")}
    for label, length in lengths.items():
        main, niah = rows[f"long{label}/main"], rows[f"long{label}/niah"]
        assert main["lengths"] == niah["lengths"] == [length]
        assert not main["optional"]
        assert {f"long_ppl_{label}", f"long_ppl_books_{label}", f"niah_turns_{label}"} <= set(main["benchmark"].split(","))
        assert "niah_single_1" in niah["benchmark"].split(",")


def test_matched_cache_on_reference_requests(tmp_path, monkeypatch):
    pytest.importorskip("lm_eval")
    from tokenizers import Tokenizer, models, pre_tokenizers
    from h2okv._vendor.niahlogkv import eval as ref
    from h2okv._vendor.niahlogkv.litgpt import Config, GPT
    from h2okv.niah_cache import install_backend

    torch.manual_seed(17)
    vocab = ["<unk>", "<bos>", "<eos>"] + [f"w{i}" for i in range(3, 64)]
    config = Config(name="tiny-qwen3", block_size=1024, vocab_size=64, padded_vocab_size=64,
                    n_layer=3, n_head=4, n_query_groups=2, n_embd=32, head_size=8, intermediate_size=64,
                    norm_qk=True, mlp_class_name="LLaMAMLP", norm_class_name="RMSNorm",
                    parallel_residual=False, bias=False)
    torch.save(GPT(config).state_dict(), tmp_path / "lit_model.pth")
    (tmp_path / "model_config.yaml").write_text(yaml.safe_dump(asdict(config)))
    tokenizer = Tokenizer(models.WordLevel(dict(zip(vocab, range(64))), unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tokenizer.save(str(tmp_path / "tokenizer.json"))
    (tmp_path / "tokenizer_config.json").write_text(json.dumps(
        dict(bos_token="<bos>", eos_token="<eos>", add_bos_token=False, tokenizer_class="Fast")))
    kwargs = dict(device="cpu", config_overrides={"block_size": 1024}, tokenizer_dir=str(tmp_path),
                  log_kv_B=8, log_kv_recent_size=16, log_kv_prefill_block=32, log_kv_second_order_scale=0.)
    monkeypatch.setattr(ref, "LogKVLM", ref.LogKVLM)
    monkeypatch.setattr(ref, "cache_compression_snapshot", ref.cache_compression_snapshot)
    target = 15_000
    install_backend(ref, "h2o", {}, dict(score_chunk_size=8, prefill_chunk_size=16, gqa_score_agg="mean"),
                    target_cache_bytes=target)
    lm = ref.LogKVLM(str(tmp_path), **kwargs)
    lm._set_eval_cache()
    budget = lm.cache_budget
    bytes_per_entry = config.n_layer * config.n_query_groups * (2 * config.head_size * 2 + 4)
    assert 0 <= target - budget["persistent_cache_bytes"] < bytes_per_entry
    assert budget["prefill_chunk"] == 16

    def storage():
        return {tensor.data_ptr(): tensor.untyped_storage().nbytes() for layer in lm.model.transformer.h
                for tensor in (layer.attn.h2o_cache._k, layer.attn.h2o_cache._v, layer.attn.h2o_cache.accumulated)}

    buffers = storage()
    assert sum(buffers.values()) == budget["persistent_cache_bytes"]
    prompt = " ".join(vocab[3:] * 12)
    request = SimpleNamespace(args=(prompt, {"max_gen_toks": 4, "do_sample": False}), task_name="test", doc_id=0)
    assert len(lm.generate_until([request])) == 1
    assert lm.compression_metrics[-1]["retained_slots"] < lm.compression_metrics[-1]["dense_slots"]
    assert len(lm.loglikelihood([SimpleNamespace(args=(prompt, " w4 w5"))])) == 1
    assert len(lm.loglikelihood_rolling([SimpleNamespace(args=(prompt,))])) == 1
    assert len(lm._generate_turns(prompt+"|w3|w5", "|", 2, "test").split("|")) == 2
    assert storage() == buffers
