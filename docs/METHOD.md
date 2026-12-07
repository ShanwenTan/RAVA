# Algorithm and training settings

## Decision-relative attribution

For each sampled token y, construct C = (TopK(p) union TopK(q)) minus {y}, where p and q
are clean and intervened next-token distributions at the same prefix. Deduplicate C and set
alpha(v) = (p(v)+q(v)) / sum_{w in C}(p(w)+q(w)). The response is

`d = (z_clean(y)-z_aug(y)) - sum_{v in C} alpha(v)*(z_clean(v)-z_aug(v))`.

The implementation uses log-probability differences; common normalizers cancel exactly.
Convert valid-token responses to stable ascending ranks, `u_t=(rank(d_t)-0.5)/T`.

## Sequence-structured transport

Continuous weights maximize

`sum_t w_t*u_t - tau/2*sum_t w_t^2 - tau/2*sum_{t=2}^T (w_t-w_{t-1})^2`

subject to `0<=w_t<=1` and `sum_t w_t=max(1,floor(rho*T))` for a nonempty response.
Projected gradient descent uses step size `1/(5*tau)`, capped-simplex projection by bisection,
and a final fixed-point residual check. Default iterations: 128; residual tolerance: 2e-5.
The hard phase selects the highest-ranked m positions with the same integer budget.

## Shared training recipe

Decision-relative attribution uses the union of clean/intervened Top-K candidates, excluding the sampled token. Sequence-relative ranks feed a box-constrained quadratic allocation with concentration and adjacent-token penalties. The budget is max(1, floor(rho*T)) for nonempty responses. The regularization coefficient is 0.12 and K=5.

The visual intervention independently blackens 14-pixel image patches with probability 0.5.
Both passes use the same generated response and prefix. Credit is detached before policy optimization.
Default rho=0.4. Padding receives no credit. Hard and continuous updates share the same per-response budget.

The group-relative outcome utility, KL-based trajectory shaping (minimum scaling 0.9), token-averaged clipped policy loss,
and sampled-surprisal penalty (coefficient 0.12) are retained by this training recipe.
The policy loss is reduced over valid response tokens, rather than averaging each sequence's loss equally.

Optimizer: learning rate 1e-6, any-precision AdamW, weight decay 0.01, rollout batch 384, eight responses per input,
actor global minibatch 128 before response replication, clipping 0.2/0.28, maximum prompt/response lengths 4096/8192,
rollout temperature 1.0 and top-p 0.99. The default run is 130 trainer steps, saves every 10 and validates every 5.

Candidate statistics are collected in three behavior-policy forwards to avoid retaining two full
vocabulary tensors. No additional verifier reward is introduced.

Continuous allocation need not imply positive support at every position: the constrained transport optimizer can produce zeros.
RAVA-C applies continuous allocation at every optimizer update. RAVA-I alternates continuous and hard
allocation, beginning with a continuous update. The phase is reconstructed from the trainer step and
optimizer minibatch index when resuming; batch sizes and policy epochs must remain unchanged.
