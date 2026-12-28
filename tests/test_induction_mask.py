import torch

from experiments.induction.analysis import TokenAblator


def test_induction_mask_skips_real_tokens_and_decode():
    # Feed identical prompts with and without left padding through the hook.
    edit = TokenAblator.__new__(TokenAblator)
    edit.mu = torch.tensor([[1.0, 2.0, 3.0]])
    edit.D = torch.eye(3)[:, :2].unsqueeze(0)
    hook = edit.layer_hook(0)
    outputs = []
    for pad in [0, 3, 7]:
        mask = torch.tensor([[0] * pad + [1] * 6])
        edit.pre(None, (), {"attention_mask": mask})
        x = torch.full((1, pad + 6, 3), 9.0)
        y, aux = hook(None, (), (x, "cache"))
        assert aux == "cache"
        torch.testing.assert_close(y[0, : pad + 4], x[0, : pad + 4])
        torch.testing.assert_close(y[0, -2:], torch.tensor([[1.0, 2.0, 9.0], [1.0, 2.0, 9.0]]))
        outputs.append(y[0, pad:])
        assert hook(None, (), x[:, -1:]).shape == (1, 1, 3)
    torch.testing.assert_close(outputs[0], outputs[-1])
