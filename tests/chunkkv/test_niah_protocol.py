"""Regression tests for the niahLogKV entry point, its persistent storage and the reference request API."""
import copy
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from chunkkv.compare_results import CONTRACT_FIELDS, compare_results
from .test_semanticlogkv_eval import LOGKV, checkpoint, options, requests, words


def preview_8b(*args):
    command = ["bash", "majob.sh", "configs/chunkkv/jobs/chunkkv_8b.yaml", *args, "--print-config"]
    return json.loads(subprocess.check_output(command, env={**os.environ, "CHUNKKV_PYTHON": sys.executable}))


def test_8b_long_context_stages():
    plan = preview_8b()
    assert plan["checkpoint"] == plan["tokenizer"] and plan["checkpoint"].endswith("/Qwen3-8B-Base")
    assert plan["output"].endswith("/query_agnostic/ulysses-k48-p1024-hybrid")
    assert len(plan["stages"]) == 12
    for power, label in enumerate(("32k", "64k", "128k", "256k", "512k", "1m")):
        length = 32768 << power
        main, niah = plan["stages"][2 * power:2 * power + 2]
        assert [main["folder"], niah["folder"]] == [f"long{label}/main", f"long{label}/niah"]
        suites = ["babilong", "long_ppl", "long_ppl_books", "niah_turns", "longbench2"]
        if length <= 262144:
            suites.append("infinitebench")
        assert main["benchmark"].split(",") == [f"{suite}_{label}" for suite in suites]
        ruler = niah["benchmark"].split(",")
        assert len(ruler) == (13 if power <= 2 else 12)
        assert ("ruler_qa_squad" in ruler) == (power <= 2)
        for row in (main, niah):
            assert row["lengths"] == [length] and row["limit"] == 100 and not row["optional"]
            config = row["config_overrides"]
            assert config["block_size"] == length + 1024
            if power == 0:
                assert config["rope_adjustments"] is None
            else:
                assert config["rope_adjustments"]["factor"] == 2**power
            capacity = row["kv_capacity_per_layer"]
            assert capacity == (21961, 27018, 32076, 37134, 42192, 42192)[power]
            reserve = 4352 if row is main else 1024
            assert row["query_visibility"] == "query_agnostic" and row["turn_reserve"] == 1024
            assert row["suffix_reserve"] == reserve and row["document_capacity_per_layer"] == capacity - reserve
            allocated = capacity * 36 * (4096 + 8)
            assert 0 <= row["kv_budget_bytes"] - allocated < 36 * (4096 + 8)
            ratio = config["block_size"] * 36 * 4096 / allocated
            assert round(ratio, 2) == (1.54, 2.46, 4.11, 7.07, 12.43, 24.83)[power]


@pytest.mark.parametrize("bprime,target", [
    (40, 1648073088), (90, 2367266688), (170, 3517976448), (357, 5474874240), (680, 8061828480),
])
def test_8b_p3_256k(bprime, target):
    plan = preview_8b("--p3-256k-bprime", str(bprime))
    assert plan["weight_role"] == "base" and plan["checkpoint"].endswith("/Qwen3-8B-Base")
    assert plan["output"].endswith(f"/query_agnostic/p3_256k_b{bprime}")
    row, = plan["stages"]
    assert row["folder"] == "long256k/niah" and row["lengths"] == [262144]
    assert row["benchmark"].split(",") == [
        "niah_single_1", "niah_single_2", "niah_single_3", "niah_multikey_1", "niah_multikey_2",
        "niah_multikey_3", "niah_multivalue", "niah_multiquery", "ruler_cwe", "ruler_fwe",
    ]
    assert row["limit"] == 100 and not row["optional"]
    assert row["config_overrides"]["block_size"] == 263168
    assert row["config_overrides"]["rope_adjustments"]["factor"] == 8
    assert row["p3_256k_bprime"] == bprime and row["kv_budget_source"] == f"p3_256k_b{bprime}"
    assert row["kv_budget_bytes"] == target
    assert row["kv_capacity_per_layer"] == target // (36 * (4096 + 8))
    assert row["suffix_reserve"] == 1024
    assert row["document_capacity_per_layer"] == row["kv_capacity_per_layer"] - 1024


@pytest.mark.parametrize("options", [
    ("--lengths", "512k"), ("--lengths=invalid",), ("--lengths=256k",),
    ("--suites", "ppl"), ("--suites=ruler",), ("--main",), ("--yarn-mode=fixed",),
])
def test_p3_rejects_explicit_stage_overrides(options, capfd):
    with pytest.raises(subprocess.CalledProcessError) as error:
        preview_8b("--p3-256k-bprime=357", *options)
    assert error.value.returncode == 2
    assert "error: --p3-256k-bprime" in capfd.readouterr().err


def test_8b_native_main_and_legacy_budget_override():
    args = ("--main", "--lengths", "none")
    main, niah = preview_8b(*args)["stages"]
    assert [main["folder"], niah["folder"]] == ["main", "niah"]
    assert [len(row["benchmark"].split(",")) for row in (main, niah)] == [49, 20]
    assert niah["lengths"] == [1024, 2048, 4096, 8192, 16384, 32768]
    for row in (main, niah):
        assert row["limit"] is None and not row["optional"]
        assert row["config_overrides"] == {"block_size": 32768}
        assert row["kv_budget_bytes"] == 3244618368 and row["kv_capacity_per_layer"] == 21961
    legacy = preview_8b(*args, "--logkv-budget-k", "12")
    assert legacy["output"].endswith("/logkv-v2-int8-k12")
    assert legacy["stages"][0]["kv_budget_bytes"] == 3385589904


def test_default_plan_and_length_specific_tasks():
    result = subprocess.check_output([sys.executable, "-m", "chunkkv.niah", "--print-config"])
    config = json.loads(result)
    assert config["checkpoint"] == config["tokenizer"] and config["checkpoint"].endswith("/Qwen3-1.7B-Base")
    rows = {r["folder"]: r for r in config["stages"]}
    assert len(rows) == 14 and len(rows["niah"]["benchmark"].split(",")) == 20
    assert rows["main"]["limit"] is None
    assert rows["niah"]["lengths"] == [1024, 2048, 4096, 8192, 16384, 32768]
    assert "niah_turns_32k" not in rows["long32k/main"]["benchmark"]
    assert "niah_single_1" not in rows["long32k/niah"]["benchmark"]
    for power, label in enumerate(("32k", "64k", "128k", "256k", "512k", "1m")):
        row = rows[f"long{label}/main"]
        assert row["lengths"] == [32768 << power] and row["limit"] == 100
        assert row["config_overrides"]["block_size"] == (32768 << power) + 1024
        assert row["config_overrides"].get("rope_adjustments", {}).get("factor", 1) == 2**power
        assert ("infinitebench" in row["benchmark"]) == (power <= 3)
        assert ("ruler_qa_squad" in rows[f"long{label}/niah"]["benchmark"]) == (power <= 2)


@pytest.mark.parametrize("explicit_bytes", [False, True])
def test_reference_harness_requests_and_fixed_storage(checkpoint, monkeypatch, explicit_bytes):
    from chunkkv._vendor.niahlogkv import eval as ref
    from chunkkv.semanticlogkv_eval import compression_snapshot, make_chunkkv_lm

    common = dict(device="cpu", config_overrides={"block_size": 128}, tokenizer_dir=str(checkpoint), **LOGKV)
    oracle = ref.LogKVLM(str(checkpoint), **common)
    oracle._set_eval_cache()
    target = oracle.cache_budget["persistent_cache_bytes"]
    tuning = options(budget="bytes" if explicit_bytes else "logkv", streaming=True, prefill_chunk_size=12)
    if explicit_bytes:
        tuning.update(budget_bytes=target, expected_capacity=target // (4 * (2 * 2 * 8 * 2 + 8)))
    cls = make_chunkkv_lm(ref, tuning)
    lm = cls(str(checkpoint), **common)
    budget = lm.cache_budget
    assert 0 <= target - budget["persistent_cache_bytes"] < budget["bytes_per_entry"]
    assert budget["target_cache_bytes"] == budget["reference_logkv_bytes"] == target
    assert budget["dense_reference_window_tokens"] == 128
    assert budget["kv_byte_compression_factor"] == 128 * 256 / budget["persistent_cache_bytes"]
    assert budget["unused_reference_bytes"] == target - budget["persistent_cache_bytes"]
    assert budget["allocated_fraction_of_dense"] == budget["persistent_cache_bytes"] / budget["dense_cache_bytes"]

    def storage():
        return {t.untyped_storage().data_ptr(): t.untyped_storage().nbytes() for layer in lm.model.attentions
                for t in (layer.keys, layer.values, layer.positions)}

    initial = storage()
    assert sum(initial.values()) == budget["persistent_cache_bytes"]
    monkeypatch.setattr(ref, "cache_compression_snapshot", compression_snapshot)
    generation, choices = requests()
    assert len(lm.generate_until([generation])) == 1
    assert len(lm.loglikelihood(choices)) == 2
    separator = "<|turn|>"
    response = lm._generate_turns(separator.join([words(55), words(5), words(4)]), separator, 2, "test")
    assert len(response.split(separator)) == 2
    assert len(lm.loglikelihood_rolling([type(generation)(args=(words(130),))])) == 1
    assert lm.compression_metrics[-1]["processed_tokens"] > 0
    assert storage() == initial


def test_reference_tasks_are_registered():
    from chunkkv._vendor.niahlogkv import eval as ref
    tm = ref._task_manager({"max_seq_lengths": [1048576]})
    for name in ["niah_turns_1m", "longbench2_1m", "long_ppl_books_1m", "babilong_1m",
                 "infinitebench_256k", "niah_single_2_words_qend", "ruler_qa_hotpot"]:
        assert name in tm.all_tasks

@pytest.mark.parametrize("size", ["1.7b", "8b"])
@pytest.mark.parametrize("backend", ["chunkkv", "logkv", "dense"])
def test_checkpoint_defaults_and_override(size, backend, tmp_path):
    command = [sys.executable, "-m", "chunkkv.niah", "--print-config", "--backend", backend, "--model-size", size]
    cfg = json.loads(subprocess.check_output(command))
    source = cfg["reference_config"]
    assert cfg["tokenizer"] == str(Path(source["ckpt_dir"]).resolve())
    assert cfg["checkpoint"] == (cfg["tokenizer"] if backend == "chunkkv" else str(Path(source["save_path"]).resolve()))
    assert cfg["weight_role"] == ("base" if backend == "chunkkv" else "cpt")
    override = json.loads(subprocess.check_output(command + ["--model", str(tmp_path)]))
    assert (override["checkpoint"], override["weight_role"], override["tokenizer"]) == (
        str(tmp_path), "explicit", cfg["tokenizer"])


def test_default_base_vs_cpt_comparison_preserves_protocol_checks():
    contract = dict.fromkeys(CONTRACT_FIELDS, "shared")
    contract.update(protocol="niahLogKV", effective_model_config={"n_layer": 28},
                    evaluated_model={"weight_role": "base"})
    row = dict(doc_id=1, doc_hash="doc", prompt_hash="prompt", target_hash="target", arguments=["question"])
    base = dict(model_backend="chunkkv", comparison_contract=contract, results={"samples": {"test": [row]}})
    cpt = copy.deepcopy(base)
    cpt["model_backend"] = "logkv"
    cpt["comparison_contract"].update(source_weight_sha256="cpt", source_config_files={"yaml": "cpt"},
                                      evaluated_model={"weight_role": "cpt"})
    assert compare_results(base, cpt) == {"test": 1}
    cpt["comparison_contract"]["effective_model_config"]["n_layer"] = 36
    with pytest.raises(ValueError, match="effective_model_config"):
        compare_results(base, cpt)
    base["model_backend"] = "dense"
    contract["evaluated_model"]["weight_role"] = "cpt"
    with pytest.raises(ValueError, match="source_weight_sha256"):
        compare_results(base, cpt)
