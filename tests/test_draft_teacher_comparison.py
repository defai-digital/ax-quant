import pytest


def test_coarsened_topk_probabilities_bound_full_vocabulary_tv():
    torch = pytest.importorskip("torch")
    from scripts.compare_qwen4_draft_teachers import bounded_tv

    # Token 1 is shared but has a different rank under each teacher.
    p = torch.tensor([[0.55, 0.3, 0.1, 0.05]], dtype=torch.float64)
    q = torch.tensor([[0.06, 0.6, 0.04, 0.3]], dtype=torch.float64)

    def head(x):
        top, ids = x.topk(2)
        return ids, torch.cat((top, 1 - top.sum(1, keepdim=True)), dim=1).log()

    lo, hi = bounded_tv(*head(p), *head(q))
    exact = (p - q).abs().sum().item() / 2
    assert lo.item() == pytest.approx(0.3)
    assert hi.item() == pytest.approx(0.7)
    assert lo.item() < exact < hi.item()
