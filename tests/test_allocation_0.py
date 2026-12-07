import numpy as np
import pytest
import torch

from rava.workers.actor.rava_credit import allocate_credit, continuous_step, decision_relative_response


def _from_logits(clean, aug, labels, k):
    (clean_lp, aug_lp) = (clean.log_softmax(-1), aug.log_softmax(-1))
    (clean_vals, clean_ids) = clean_lp.topk(k, dim=-1)
    (aug_vals, aug_ids) = aug_lp.topk(k, dim=-1)
    return decision_relative_response(
        labels,
        clean_lp.gather(-1, labels[..., None]).squeeze(-1),
        aug_lp.gather(-1, labels[..., None]).squeeze(-1),
        clean_ids,
        aug_ids,
        clean_vals,
        aug_vals,
        aug_lp.gather(-1, clean_ids),
        clean_lp.gather(-1, aug_ids),
    )


def test_attribution_matches_literal_logits_formula_and_shift_invariance():
    clean = torch.tensor([[[3.0, 2.0, -1.0, 0.0, 1.0], [0.0, 1.0, 4.0, 2.0, -2.0]]])
    aug = torch.tensor([[[0.0, 3.0, 1.0, 2.0, -2.0], [2.0, 1.0, 0.0, -1.0, 3.0]]])
    labels = torch.tensor([[0, 1]])
    actual = _from_logits(clean, aug, labels, 3)
    expected = []
    for t in range(2):
        (z, a) = (clean[0, t], aug[0, t])
        ids = sorted((set(z.topk(3).indices.tolist()) | set(a.topk(3).indices.tolist())) - {labels[0, t].item()})
        mass = z.softmax(-1)[ids] + a.softmax(-1)[ids]
        delta = z - a
        expected.append(delta[labels[0, t]] - (mass / mass.sum() * delta[ids]).sum())
    torch.testing.assert_close(actual[0], torch.stack(expected), atol=1e-06, rtol=1e-06)
    torch.testing.assert_close(_from_logits(clean + 100, aug - 30, labels, 3), actual, atol=1e-05, rtol=1e-05)
    torch.testing.assert_close(_from_logits(clean, clean, labels, 3), torch.zeros_like(actual))
    assert not actual.requires_grad


@pytest.mark.parametrize("tau", [0.03, 0.12, 0.48])
def test_qp_matches_independent_slsqp(tau):
    minimize = pytest.importorskip("scipy.optimize").minimize
    scores = torch.tensor([[8.0, 2.0, 5.0, 0.0, 7.0, 4.0, 1.0, 6.0, 3.0]])
    mask = torch.ones_like(scores)
    actual = allocate_credit(scores, mask, tau=tau)[0].numpy()
    priority = (scores[0].numpy().argsort().argsort() + 0.5) / 9

    def objective(w):
        return -(w @ priority) + tau / 2 * (w @ w + np.sum(np.diff(w) ** 2))

    result = minimize(
        objective,
        np.full(9, 3 / 9),
        method="SLSQP",
        bounds=[(0, 1)] * 9,
        constraints={"type": "eq", "fun": lambda w: w.sum() - 3},
        options={"ftol": 1e-12, "maxiter": 1000},
    )
    assert result.success
    np.testing.assert_allclose(actual, result.x, atol=2e-05)


def test_padding_short_empty_full_budget_and_ties():
    scores = torch.tensor([[0.0, 0.0, 0.0, 0.0, 99.0], [2.0, 99.0, 99.0, 99.0, 99.0], [99.0] * 5])
    mask = torch.tensor([[1, 1, 1, 1, 0], [1, 0, 0, 0, 0], [0, 0, 0, 0, 0]])
    soft = allocate_credit(scores, mask)
    hard = allocate_credit(scores, mask, continuous=False)
    for weight in (soft, hard):
        torch.testing.assert_close(weight.sum(-1), torch.tensor([1.0, 1.0, 0.0]), atol=2e-06, rtol=0)
        assert (weight[~mask.bool()] == 0).all()
        assert ((weight >= 0) & (weight <= 1)).all()
    assert hard[0].tolist() == [0.0, 0.0, 0.0, 1.0, 0.0]
    torch.testing.assert_close(allocate_credit(scores, mask, rho=1), mask.float())
    assert allocate_credit(scores.bfloat16(), mask).dtype == torch.float32


def test_rank_scale_invariance_and_neighbor_coupling():
    scores = torch.tensor([[0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]])
    weight = allocate_credit(scores, torch.ones_like(scores), tau=0.48)
    torch.testing.assert_close(weight, allocate_credit(scores * 10 + 7, torch.ones_like(scores), tau=0.48))
    shuffled = torch.tensor([[0, 7, 1, 6, 2, 5, 3, 4]])
    other = allocate_credit(scores.gather(1, shuffled), torch.ones_like(scores), tau=0.48)
    assert not torch.allclose(weight.gather(1, shuffled), other, atol=0.001)


def test_schedule_resume_and_fail_closed():
    assert [continuous_step("I", k) for k in range(1, 7)] == [True, False] * 3
    assert continuous_step("I", 31) and (not continuous_step("I", 32))
    assert all((continuous_step("C", k) for k in range(1, 10)))
    with pytest.raises(ValueError):
        continuous_step("I", 0)
    with pytest.raises(ValueError):
        continuous_step("invalid", 1)
    scores = torch.arange(10.0).unsqueeze(0)
    with pytest.raises(RuntimeError, match="did not converge"):
        allocate_credit(scores, torch.ones_like(scores), max_iterations=1)
    with pytest.raises(ValueError):
        allocate_credit(scores * float("nan"), torch.ones_like(scores))
