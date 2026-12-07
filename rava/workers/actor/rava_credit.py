import math

import torch


@torch.no_grad()
def decision_relative_response(
    sampled_ids,
    clean_sample_lp,
    aug_sample_lp,
    clean_ids,
    aug_ids,
    clean_top_lp,
    aug_top_lp,
    aug_at_clean_lp,
    clean_at_aug_lp,
):
    ids = torch.cat((clean_ids, aug_ids), dim=-1)
    clean_lp = torch.cat((clean_top_lp, clean_at_aug_lp), dim=-1).float()
    aug_lp = torch.cat((aug_at_clean_lp, aug_top_lp), dim=-1).float()
    size = ids.shape[-1]
    earlier = torch.ones((size, size), device=ids.device, dtype=torch.bool).tril(-1)
    duplicate = ((ids.unsqueeze(-1) == ids.unsqueeze(-2)) & earlier).any(-1)
    valid = ~duplicate & (ids != sampled_ids.unsqueeze(-1))
    log_mass = torch.logaddexp(clean_lp, aug_lp).masked_fill(~valid, -torch.inf)
    has_competitor = valid.any(-1)
    log_mass = torch.where(has_competitor.unsqueeze(-1), log_mass, torch.zeros_like(log_mass))
    alpha = log_mass.softmax(-1) * valid
    score = clean_sample_lp.float() - aug_sample_lp.float() - (alpha * (clean_lp - aug_lp)).sum(-1)
    return torch.where(has_competitor, score, torch.zeros_like(score)).detach()


def _project_budget(values, valid, mass, iterations=32):
    lower = values.masked_fill(~valid, torch.inf).amin(-1, keepdim=True) - 1
    upper = values.masked_fill(~valid, -torch.inf).amax(-1, keepdim=True)
    active = valid.any(-1, keepdim=True)
    lower = torch.where(active, lower, torch.zeros_like(lower))
    upper = torch.where(active, upper, torch.zeros_like(upper))
    for _ in range(iterations):
        midpoint = (lower + upper) * 0.5
        weight = (values - midpoint).clamp(0, 1) * valid
        too_much = weight.sum(-1, keepdim=True) > mass
        lower = torch.where(too_much, midpoint, lower)
        upper = torch.where(too_much, upper, midpoint)
    return (values - (lower + upper) * 0.5).clamp(0, 1) * valid


def _gradient(weight, priority, valid, tau):
    edge = valid[:, 1:] & valid[:, :-1]
    delta = (weight[:, 1:] - weight[:, :-1]) * edge
    laplacian = torch.zeros_like(weight)
    laplacian[:, 1:] += delta
    laplacian[:, :-1] -= delta
    return tau * (weight + laplacian) - priority


def continuous_step(schedule, global_step):
    if schedule not in ("C", "I"):
        raise ValueError("credit_schedule must be C or I")
    if global_step < 1:
        raise ValueError("RAVA requires the trainer's one-based global_step")
    return schedule == "C" or global_step % 2 == 1


@torch.no_grad()
def allocate_credit(scores, mask, rho=0.4, tau=0.12, *, continuous=True, max_iterations=128, tolerance=2e-05):
    if scores.ndim != 2 or scores.shape != mask.shape:
        raise ValueError("scores and mask must be identically shaped rank-2 tensors")
    if not math.isfinite(rho) or not 0 < rho <= 1 or (not math.isfinite(tau)) or (tau <= 0):
        raise ValueError("Require 0 < rho <= 1 and finite tau > 0")
    if max_iterations < 1 or not math.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("Solver iterations and tolerance must be positive")
    valid = mask.bool()
    if not torch.isfinite(scores[valid]).all():
        raise ValueError("Non-finite valid perceptual response")
    if scores.numel() == 0:
        return scores.float().clone()
    count = valid.sum(-1, keepdim=True)
    mass = torch.floor(rho * count.float()).clamp_min(1).minimum(count.float())
    order = scores.float().masked_fill(~valid, -torch.inf).argsort(dim=-1, stable=True)
    rank = order.argsort(-1).float() - (~valid).sum(-1, keepdim=True)
    priority = (rank + 0.5) / count.clamp_min(1) * valid
    if continuous:
        weight = mass / count.clamp_min(1) * valid
        step_size = 1 / (5 * tau)
        for _ in range(max_iterations):
            weight = _project_budget(weight - step_size * _gradient(weight, priority, valid, tau), valid, mass)
        projected = _project_budget(weight - step_size * _gradient(weight, priority, valid, tau), valid, mass)
        residual = (projected - weight).abs().amax()
        if residual > tolerance:
            raise RuntimeError(f"RAVA QP did not converge: projected residual={residual.item():.3g}")
    else:
        weight = ((rank >= count - mass) & valid).float()
    return weight.detach()
