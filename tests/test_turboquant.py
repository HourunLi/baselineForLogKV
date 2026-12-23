import pytest
import torch

from kvbench.adapter import causal
from kvbench.turboquant import Codec


def test_layout_and_norm_correction():
    codec = Codec(128, "cpu")
    k = torch.arange(128).float().expand(2, 128) / 16
    v = torch.arange(16).repeat(8).expand_as(k).float()
    encoded = codec.encode(k, v)
    assert encoded.shape == (2, 134) and encoded.dtype == torch.uint8
    assert encoded[0, 66:74].tolist() == [0x10, 0x32, 0x54, 0x76, 0x98, 0xBA, 0xDC, 0xFE]
    assert encoded[0, -4:].tolist() == [0, 60, 0, 0]
    keys, values = codec.decode(encoded)
    torch.testing.assert_close(keys.norm(dim=-1), k.norm(dim=-1).half().float())
    assert torch.equal(values, v)
    # Independent nearest-centroid reference, including the Hadamard outlier of a ramp.
    rotated = torch.nn.functional.normalize(k, dim=-1) @ codec.pi
    distances = (rotated[..., None] - codec.centroids).abs()
    # FP32 distances may tie around zero. vLLM uses >= midpoint (right insertion).
    idx = (rotated[..., None] >= codec.midpoints).sum(-1)
    torch.testing.assert_close(distances.gather(-1, idx[..., None]).squeeze(-1), distances.amin(-1))
    centers = torch.nn.functional.normalize(codec.centroids[idx], dim=-1)
    expected = centers @ codec.pi.T * k.norm(dim=-1, keepdim=True).half()
    torch.testing.assert_close(keys, expected, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("length", [1, 5, 128, 129])
def test_append_keeps_history_and_is_causal(length, monkeypatch):
    monkeypatch.setattr("kvbench.turboquant.TILE", 16)  # Cross both tile and page boundaries.
    torch.manual_seed(3)
    codec = Codec(128, "cpu")
    k, v = torch.randn(2, 1, 2, 29 + length, 128).bfloat16()
    q = torch.randn(1, 8, length, 128).bfloat16()
    cache = codec.store(k[:, :, :29], v[:, :, :29], length)
    original = cache.flatten(0, 1)[:29].clone()
    out = codec.continue_attention(q, k[:, :, 29:], v[:, :, 29:], cache, 29, causal)
    assert torch.equal(original, cache.flatten(0, 1)[:29])
    assert out.shape == q.shape and out.isfinite().all()
    reference_k, reference_v = codec.decode(original.transpose(0, 1)[None], continuation=length > 128)
    if length <= 128:
        more_k, more_v = codec.decode(codec.encode(k[:, :, 29:], v[:, :, 29:]))
    else:
        more_k, more_v = k[:, :, 29:], v[:, :, 29:]
    for i in (0, length - 1):
        keys = torch.cat((reference_k, more_k[:, :, :i+1]), 2)
        values = torch.cat((reference_v, more_v[:, :, :i+1]), 2)
        local = causal(q[:, :, i:i+1].to(keys.dtype), keys, values).bfloat16()
        torch.testing.assert_close(out[:, :, i:i+1], local, atol=0.016, rtol=0.02)


def test_shared_positions_cover_last_slot_and_final_length():
    codec = Codec(128, "cpu")
    fixed = codec.nbytes
    cache = torch.empty(3, 16, 2, 134, dtype=torch.uint8)
    ids = codec._offsets(cache)
    assert ids.dtype == torch.int32 and ids[48].item() == 48
    assert codec._offsets(cache[:1]).data_ptr() == ids.data_ptr()
    assert codec.nbytes == fixed + 49 * 4


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA kernels require a GPU")
def test_cuda_store_decode_and_unpack():
    from kvbench.tq_kernels import unpack
    torch.manual_seed(123)
    codec = Codec(128, "cuda")
    keys, values = torch.randn(2, 1, 8, 132, 128, device="cuda", dtype=torch.bfloat16)
    cache = codec.store(keys[:, :, :129], values[:, :, :129], 3)
    packed = cache.flatten(0, 1)[:129].transpose(0, 1)[None]
    assert torch.equal(packed, codec.encode(keys[:, :, :129], values[:, :, :129]))
    pages = codec._offsets(cache)[:cache.size(0)]
    unpacked = unpack(cache, 129, codec.pi, codec.centroids, tail=3, pages=pages)
    expected = codec.decode(packed, continuation=True)
    for got, exp in zip(unpacked, expected):
        assert got.shape == keys.shape
        torch.testing.assert_close(got[:, :, :129], exp, rtol=0.02, atol=0.016)
    q = torch.randn(1, 32, 3, 128, device="cuda", dtype=torch.bfloat16)
    out = codec.continue_attention(q, keys[:, :, 129:], values[:, :, 129:], cache, 129, causal)
    k, v = codec.decode(cache.flatten(0, 1)[:132].transpose(0, 1)[None])
    mask = torch.ones(3, 132, device=q.device, dtype=torch.bool).tril_(129)
    ref = torch.nn.functional.scaled_dot_product_attention(q.float(), k, v, attn_mask=mask, enable_gqa=True)
    torch.testing.assert_close(out.float(), ref, rtol=0.02, atol=0.016)
