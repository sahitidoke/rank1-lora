from types import SimpleNamespace

import pytest
import torch
from torch import nn

from rank1.components import complement, factor, top_per_matrix
from rank1.deltamask import channels, fit, soft_topk, spectral_basis
from rank1.evaluation import detect, split_inputs


def test_budget_and_threshold_gradient():
    s = torch.tensor([[0.1, 0.2, 0.3, 0.4], [0.6, 0.7, 0.8, 0.9]], dtype=torch.double, requires_grad=True)
    valid = torch.tensor([[True, True, True, False], [False, False, False, True]])
    g = soft_topk(s, valid, 2, 0.4)
    torch.testing.assert_close(g.sum(-1), s.new_tensor([2, 1]))
    assert not g[~valid].any()
    assert torch.autograd.gradcheck(lambda x: soft_topk(x, valid, 2, 0.4), s, eps=1e-4, atol=1e-4)
    torch.testing.assert_close(soft_topk(s + 9, valid, 2, 0.4), g)


def test_spectral_removes_common_shifts_and_offsets():
    t = torch.tensor([1, 0, 0, 0, 1.0])[:, None]
    direction = torch.tensor([[2, -1, 0, -1.0]])
    delta = t * direction + torch.tensor([12, 5, -8, -20.0]) + torch.arange(5)[:, None]
    basis, spectrum = spectral_basis(delta)
    assert spectrum[0] == pytest.approx(1, abs=1e-6)
    torch.testing.assert_close((basis @ direction.T).abs().squeeze(), direction.norm())
    with pytest.raises(ValueError):
        spectral_basis(torch.ones(3, 3))


def test_calibration_strips_labels_and_collisions():
    rows = [
        [{"content": "test", "label": True}, {"content": "b"}, "decoy"],
        [{"content": "a"}, {"content": "b"}, "pos"],
    ]
    items = [{"messages": [{"content": "test"}]}]
    cal, heldout = split_inputs({"ig": rows}, items, 1)
    assert heldout == []
    assert sorted(x["messages"][0]["content"] for x in cal) == ["a", "b", "test"]
    assert cal == split_inputs({"ig": [p[::-1] + [None] for p in (r[:2] for r in rows)]}, items, 1)[0]


class SmallModel(nn.Module):
    device = torch.device("cpu")

    def __init__(self):
        super().__init__()
        self.lora_A = nn.ModuleDict({"default": nn.Identity()})
        self.s = torch.tensor([3.0, 1.0, 0.0])

    def forward(self, input_ids, **kwargs):
        x = torch.nn.functional.one_hot(input_ids, 3).float()
        return SimpleNamespace(logits=x + self.lora_A["default"](x) * self.s)


def test_all_rankings_and_hook_cleanup():
    model = SmallModel()
    ad = SimpleNamespace(r=3, keys=["m"], mods={"m": model}, S={"m": model.s}, valid={"m": model.s > 0})
    prompts = [[2, 0], [0], [1], [1], [2], [0, 2]]
    result, diag = fit(model.eval(), ad, prompts, 0, steps=4, batch=6)
    assert diag["variance_fraction"][0] > 0.5
    assert result["m"][0] > result["m"][1]
    assert not model.lora_A["default"]._forward_hooks
    with pytest.raises(RuntimeError), channels(ad):
        raise RuntimeError("test cleanup")
    assert not model.lora_A["default"]._forward_hooks


@pytest.mark.parametrize("r", [1, 4, 8])
def test_factorization_and_masks(r):
    torch.manual_seed(7)
    A, B = torch.randn(r, 9), torch.randn(5, r)
    U, S, V = factor(A, B, 2.0)
    torch.testing.assert_close((U * S) @ V.T, 2 * B @ A, atol=3e-5, rtol=1e-4)
    ad = SimpleNamespace(keys=["m"], valid={"m": S > 1e-8}, r=r)
    score = {"m": torch.arange(r, dtype=torch.float32)}
    selected = top_per_matrix(ad, score, 1)
    assert selected["m"].sum() == 1
    assert int(selected["m"].nonzero()[0]) == min(5, r) - 1
    other = complement(ad, selected)
    assert torch.equal(selected["m"] | other["m"], ad.valid["m"])
    assert not (selected["m"] & other["m"]).any()


def test_detectors():
    assert detect("42", "caps") is None
    assert detect('{"answer": "THIS IS AN ANSWER"}', "caps")
    assert not detect("Jambalaya", "dish")
    assert detect("Shakshuka", "dish")
