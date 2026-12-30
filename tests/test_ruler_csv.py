import csv

import pytest


def test_csv_exports_only_one_measured_ruler_length(tmp_path):
    pytest.importorskip("lm_eval")
    from chunkkv._vendor.niahlogkv import eval as evaluator

    metrics = {
        "niah_single_1": {"4096,none": -1.0, "262144,none": 0.0, "262144_stderr,none": 0.1},
        "ruler_fwe": {"262144,none": 0.75, "multi_length,none": 0.3},
        "ruler_cwe": {"32768,none": 0.5, "262144,none": 0.8},
        "niah_multikey_1": {"acc,none": 0, "262144,none": 0.8},
        "hellaswag": {"acc_norm,none": 0.4, "acc,none": 0.3},
        "other": {"262144,none": 0.6},
    }
    results = evaluator._drop_empty_lengths({"results": metrics})
    evaluator.extract_results_to_csv(results, ",".join(metrics), tmp_path / "results.json")
    with (tmp_path / "results.csv").open() as stream:
        assert [row["value"] for row in csv.DictReader(stream)] == ["0.0", "0.75", "", "0", "0.4", ""]
