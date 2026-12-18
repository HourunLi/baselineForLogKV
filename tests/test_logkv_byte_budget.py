import json

import pytest

from pyramidkv.logkv_budget import logkv_budget_bytes


@pytest.mark.parametrize("k, expected", [
    (None, (3244618368, 3991888512, 4739158656, 5486428800, 6233698944, 6233698944)),
    (12, (3385589904, 4098967056, 4812344208, 5525721360, 6239098512, 6239098512)),
    (24, (3384877968, 4097235600, 4809593232, 5521950864, 6234308496, 6234308496)),
    (48, (3384449424, 4094768016, 4805086608, 5515405200, 6225723792, 6225723792)),
])
def test_logkv_reference_bytes(k, expected):
    # Independently checked against registered cache buffers in the 8B LogKV evaluator.
    windows = [(32768 << power) + 1024 for power in range(6)]
    assert tuple(logkv_budget_bytes(window, k) for window in windows) == expected
    assert logkv_budget_bytes(32768, k) == expected[0]


def test_match_actual_logkv_result_at_same_window(tmp_path):
    result = tmp_path / "eval.json"
    result.write_text(json.dumps({"cache_budget": {
        "persistent_cache_bytes": 5525721360,
        "dense_reference_window_tokens": 263168,
        "dense_persistent_cache_bytes": 36 * 8 * 512 * 263168,
    }}))
    assert logkv_budget_bytes(263168, result_path=result) == 5525721360
    with pytest.raises(ValueError, match="same Qwen3-8B"):
        logkv_budget_bytes(132096, result_path=result)
