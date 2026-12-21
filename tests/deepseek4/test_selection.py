import pytest
import torch

from deepseek4.selection import stable_topk


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
@pytest.mark.parametrize("n,k", [(11, 512), (8193, 512), (65537, 2), (262400, 512)])
def test_exact_selection(n, k, device):
    rng = torch.Generator().manual_seed(37)
    score = torch.randn(1, 4, n, generator=rng).bfloat16().float()
    score[:, 1].zero_()
    score[:, 1, ::2] = -0.0
    score[:, 2, 5:] = -torch.inf
    score[:, 3].fill_(-torch.inf)
    if n > 8192:
        score[:, 3, 8191:8193] = 3.0
        score[:, 3, -1] = torch.nextafter(torch.tensor(3.), torch.tensor(4.))
    if n > 131072:
        # The winning prefix spans a tile boundary and cuts through exact ties.
        score[:, 1, 65535:65537] = 1.0
        score[:, 1, 131070:131074] = 1.0
        score[:, 1, -1] = 1.0
    score = score.to(device)
    expected = score.argsort(dim=-1, descending=True, stable=True)[..., :k]
    actual = stable_topk(score, k)
    assert torch.equal(actual, expected)
    assert actual.untyped_storage().nbytes() == actual.numel() * actual.element_size()
