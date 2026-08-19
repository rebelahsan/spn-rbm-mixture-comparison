"""
Annealed importance sampling for the partition function, with exact
enumeration for small models so the estimator can be checked.

Following Neal (2001) and Salakhutdinov and Murray (2008). The base
distribution is a base-rate model, an RBM with parameters {0, bA, 0}: zero
weight matrix and zero hidden biases, so the hidden units are free and the
visible units are independent Bernoulli with logits bA. Its partition function
is available in closed form,

    Z_A = 2^n_hidden * prod_i (1 + exp(bA_i))
    log Z_0 = sum_i softplus(bA_i) + n_hidden * log 2

and exact independent samples are drawn from sigmoid(bA).

Intermediate distributions are the geometric path p_k proportional to
p_A^(1-beta_k) p_B^(beta_k), with 0 = beta_0 < ... < beta_K = 1:

    RBM   log p*_k(v)   = (1-b) bA.v + b b_v.v
                          + sum_j softplus(b ((W^T v)_j + b_h_j))
    BM    log p*_k(v,h) = (1-b) bA.v + b (-E(v,h))

The RBM form is the analytic sum over h of the joint, so the RBM anneals in v
alone. The BM has lateral weights, that sum is intractable, and the chain runs
in the joint (v,h) space instead.

The base-rate model A has zero weights but may keep the biases of the trained
model ('prior'), take visible biases from the data statistics ('data'), or set
both to zero ('uniform'). Either way its partition function factorizes,

    log Z_A = sum_i softplus(bA_i) + sum_j softplus(bA_h_j)

and exact independent samples are available. With bA_h = 0 the hidden term is
n_hidden * log 2 and this is Z_A = 2^n_hidden prod_i (1 + exp(bA_i)).

For the RBM, model A carries its own hidden units and the intermediate
distributions live on (v, h_A, h_B); both hidden layers have zero weights
under A and are summed out analytically. For the BM the lateral weights make
that sum intractable, so the chain runs on (v, h) along the geometric path
(1-b) (bA.v + bA_h.h) + b (-E(v,h)).

Each importance weight is the telescoping product

    w = [p*_1(x_1)/p*_0(x_1)] [p*_2(x_2)/p*_1(x_2)] ... [p*_K(x_K)/p*_(K-1)(x_K)]

accumulated in logs, with x_1 drawn from p_0 and x_(k+1) drawn from a
transition operator that leaves p_k invariant. The normalizing constants of
the intermediate distributions never appear. The ratio of partition functions
is then the mean of the weights over the M chains, and its variance is
Var(w)/M; see _weight_diagnostics.

Error direction: AIS is unbiased for Z, not for log Z. By Jensen's inequality

    E[ log mean(w) ] <= log E[ mean(w) ] = log (Z / Z_0)

so the estimate of log Z is low in expectation, and a likelihood computed as
(per-example term) - log Z is correspondingly high. Two diagnostics are
reported for that reason: the effective sample size of the importance weights
and a bootstrap standard error over chains. A collapsed ESS means the estimate
rests on a handful of chains.
"""

import math

import torch

from bm_rbm import RBM, BM, all_states


# --------------------------------------------------------------------------- #
# beta schedules
# --------------------------------------------------------------------------- #

def make_betas(n_betas, schedule="sm"):
    """
    'linear'  evenly spaced from 0 to 1
    'sm'      the piecewise schedule of Salakhutdinov and Murray: coarse early,
              fine near beta = 1. n_betas is split across the three segments
              in the proportions of the original 500 / 4000 / 10000 recipe.
    """
    if schedule == "linear":
        return torch.linspace(0.0, 1.0, n_betas + 1)
    if schedule != "sm":
        raise ValueError(f"unknown schedule: {schedule}")

    total = 500 + 4000 + 10000
    n1 = max(2, round(n_betas * 500 / total))
    n2 = max(2, round(n_betas * 4000 / total))
    n3 = max(2, n_betas - n1 - n2)
    return torch.cat([
        torch.linspace(0.0, 0.5, n1)[:-1],
        torch.linspace(0.5, 0.9, n2)[:-1],
        torch.linspace(0.9, 1.0, n3),
    ])


# --------------------------------------------------------------------------- #
# AIS
# --------------------------------------------------------------------------- #

def _weight_diagnostics(log_w, n_boot=2000, seed=0):
    """
    Estimate of log(Z_B / Z_A) with its uncertainty.

    Eq 35:  r_hat = (1/M) sum_i w_i, computed here as
            logsumexp(log w) - log M for numerical stability.

            Note this is log of the MEAN of the weights, not the mean of the
            log weights. The two differ: by Jensen's inequality
            mean(log w) <= log mean(w), so averaging the log weights gives a
            systematically lower estimate of log Z and a correspondingly
            higher likelihood. Eq 35 calls for the arithmetic mean of w.

    Eq 36:  Var(r_hat) = Var(w) / M. The standard error of log r_hat follows by
            the delta method, SE(log r_hat) = SE(r_hat) / r_hat, evaluated in
            log space so that no weight is ever exponentiated directly:

                A = mean(exp(log w - m)),  B = mean(exp(2(log w - m)))
                SE(log r_hat) = sqrt((B - A^2) / M) / A

    This is the analytic standard error of the reference. It measures the
    spread of the weights that were actually drawn, so it says nothing about
    regions of the target that no chain reached: when the effective sample
    size has collapsed it is optimistic, and the estimate should be rejected
    on ESS rather than accepted on a small standard error. A bootstrap
    standard error over the same weights is returned alongside it.

    ESS = (sum w)^2 / sum w^2, which equals M * A^2 / B.
    """
    M = log_w.numel()
    est = torch.logsumexp(log_w, 0) - math.log(M)

    m = log_w.max()
    lw = (log_w - m).double()
    A = lw.exp().mean()
    B = (2.0 * lw).exp().mean()
    ess = float(M * A ** 2 / B)

    var_ratio = (B - A ** 2).clamp(min=0.0) / M
    sem_analytic = float(var_ratio.sqrt() / A)

    g = torch.Generator(device="cpu").manual_seed(seed)
    idx = torch.randint(0, M, (n_boot, M), generator=g)
    boots = torch.logsumexp(log_w.cpu()[idx], dim=1) - math.log(M)
    return float(est), ess, sem_analytic, float(boots.std())


@torch.no_grad()
def ais_log_Z(model, base_bias=None, n_chains=100, n_betas=10000,
              schedule="sm", seed=0, device="cpu", gibbs_units=0,
              base_rate_type="prior", n_sweeps=1, verbose=True):
    """
    Estimate log Z. Returns a dict with the estimate, ESS and standard error.

    gibbs_units applies only to a BM with lateral weights; 0 means a full
    sequential sweep.

    n_sweeps is the number of Gibbs sweeps applied at each beta. Adding beta
    steps shortens the distance between consecutive distributions; adding
    sweeps instead lets the chain equilibrate better at each one. When the
    target is multimodal the chains get trapped in a single mode and the
    effective sample size stays a fixed small fraction of the chains no matter
    how many chains are run; extra sweeps are the lever that helps there.
    """
    model = model.to(device).eval()
    bA, bA_h = model.base_rate_params(base_rate_type, data_bias=base_bias)
    bA, bA_h = bA.to(device), bA_h.to(device)
    betas = make_betas(n_betas, schedule).to(device)
    V = model.n_visible
    H = model.n_hidden

    g = torch.Generator(device=device).manual_seed(seed)

    # Model A has zero weights, so both layers factorize:
    #   log Z_A = sum_i softplus(bA_i) + sum_j softplus(bA_h_j)
    # With bA_h = 0 this reduces to H * log 2.
    sp = torch.nn.functional.softplus
    log_Z0 = float(sp(bA).sum()) + float(sp(bA_h).sum())

    p0 = torch.sigmoid(bA).unsqueeze(0).expand(n_chains, V).contiguous()
    v = torch.bernoulli(p0, generator=g)
    log_w = torch.zeros(n_chains, device=device)

    is_rbm = isinstance(model, RBM)
    if is_rbm:
        # Model A carries its own hidden units, which have zero weights and so
        # can be summed out analytically. The state is (v, h_A, h_B):
        #   log p*_k(v) = (1-b) a_A.v + sum_j softplus((1-b) b_A_j)
        #               + b a_B.v     + sum_j softplus(b (W^T v + b_B)_j)
        # At b=0 the B term drops out, at b=1 the A term does.
        def log_pstar(v_, beta):
            out = torch.zeros(v_.shape[0], device=v_.device)
            if beta < 1.0:
                out = out + (1 - beta) * (v_ @ bA) + sp((1 - beta) * bA_h).sum()
            if beta > 0.0:
                out = out + beta * (v_ @ model.b_visible) + sp(
                    beta * (v_ @ model.W + model.b_hidden)).sum(-1)
            return out
    else:
        p0h = torch.sigmoid(bA_h).unsqueeze(0).expand(n_chains, H).contiguous()
        h = torch.bernoulli(p0h, generator=g)

        def log_pstar(v_, beta, h_=None):
            return ((1 - beta) * (v_ @ bA + h_ @ bA_h)
                    + beta * model.neg_energy(v_, h_))

    n_steps = betas.numel() - 1
    report = max(1, n_steps // 10)


    h_b = torch.zeros(n_chains, H, device=device) if is_rbm else None

    for k in range(n_steps):
        b0, b1 = float(betas[k]), float(betas[k + 1])

        if is_rbm:
            # Transition invariant to p_{b0}: draw v from the interpolated
            # visible field, then h_B from the model-B field alone.
            for _ in range(n_sweeps):
                pv = torch.sigmoid((1 - b0) * bA
                                   + b0 * (h_b @ model.W.t() + model.b_visible))
                v = torch.bernoulli(pv, generator=g)
                ph = torch.sigmoid(b0 * (v @ model.W + model.b_hidden))
                h_b = torch.bernoulli(ph, generator=g)
            log_w += log_pstar(v, b1) - log_pstar(v, b0)
        else:
            log_w += log_pstar(v, b1, h) - log_pstar(v, b0, h)
            for _ in range(n_sweeps):
                v, h = model.gibbs_sweep(v, h, beta=b1, base_bias=bA,
                                         base_bias_h=bA_h,
                                         n_units=gibbs_units, generator=g)

        if verbose and (k + 1) % report == 0:
            print(f"    AIS {k + 1:>7}/{n_steps}  beta={b1:.5f}")

    ratio, ess, sem, sem_boot = _weight_diagnostics(log_w, seed=seed)
    log_Z = log_Z0 + ratio

    return {
        "log_Z": log_Z,
        "log_Z0": log_Z0,
        "log_ratio": ratio,
        "sem": sem,
        "sem_bootstrap": sem_boot,
        "ess": ess,
        "n_chains": n_chains,
        "n_betas": int(n_steps),
        "schedule": schedule,
        "base_rate_type": base_rate_type,
        "n_sweeps": n_sweeps,
        "seed": seed,
        "note": ("AIS under-estimates log Z in expectation, which "
                 "over-estimates the reported log-likelihood"),
    }


def ais_repeated(model, base_bias, n_repeats=3, **kw):
    """
    Independent AIS runs with different seeds. The spread across runs is the
    error bar to quote for log Z.
    """
    runs = []
    base_seed = kw.pop("seed", 0)
    for r in range(n_repeats):
        runs.append(ais_log_Z(model, base_bias, seed=base_seed + r, **kw))
    vals = torch.tensor([r["log_Z"] for r in runs])
    return {
        "log_Z": float(vals.mean()),
        "log_Z_runs": [r["log_Z"] for r in runs],
        "across_run_std": float(vals.std(unbiased=True)) if n_repeats > 1 else 0.0,
        "min_ess": min(r["ess"] for r in runs),
        "within_run_sem": max(r["sem"] for r in runs),
        "within_run_sem_bootstrap": max(r["sem_bootstrap"] for r in runs),
        "n_chains": runs[0]["n_chains"],
        "n_betas": runs[0]["n_betas"],
        "schedule": runs[0]["schedule"],
        "base_rate_type": runs[0]["base_rate_type"],
        "n_sweeps": runs[0]["n_sweeps"],
    }


# --------------------------------------------------------------------------- #
# exact enumeration, for validating AIS on small models
# --------------------------------------------------------------------------- #

@torch.no_grad()
def exact_log_Z_rbm(model, device="cpu", chunk=1 << 14):
    """
    Enumerate whichever layer is smaller.

      over v:  log Z = logsumexp_v [ -F(v) ]
      over h:  log Z = logsumexp_h [ b_h.h + sum_i softplus((W h)_i + b_v_i) ]
    """
    model = model.to(device).eval()
    V, H = model.n_visible, model.n_hidden
    if min(V, H) > 22:
        raise ValueError("model too large to enumerate")

    parts = []
    if V <= H:
        for s in all_states(V, device=device).split(chunk):
            parts.append(torch.logsumexp(-model.free_energy(s), 0))
    else:
        for s in all_states(H, device=device).split(chunk):
            val = (s @ model.b_hidden
                   + torch.nn.functional.softplus(
                       s @ model.W.t() + model.b_visible).sum(-1))
            parts.append(torch.logsumexp(val, 0))
    return float(torch.logsumexp(torch.stack(parts), 0))


@torch.no_grad()
def exact_log_Z_bm(model, device="cpu", chunk=1 << 12):
    """Joint enumeration over (v, h). Only for tiny models."""
    model = model.to(device).eval()
    V, H = model.n_visible, model.n_hidden
    if V + H > 22:
        raise ValueError(f"refusing to enumerate 2^{V + H} states")

    Vs = all_states(V, device=device)
    Hs = all_states(H, device=device)
    parts = []
    for hv in Hs.split(chunk):
        n_h = hv.shape[0]
        v_rep = Vs.unsqueeze(1).expand(-1, n_h, -1).reshape(-1, V)
        h_rep = hv.unsqueeze(0).expand(Vs.shape[0], -1, -1).reshape(-1, H)
        parts.append(torch.logsumexp(model.neg_energy(v_rep, h_rep), 0))
    return float(torch.logsumexp(torch.stack(parts), 0))


@torch.no_grad()
def exact_log_sum_h(model, v, device="cpu"):
    """log sum_h exp(-E(v,h)) for a BM, by enumeration. (B,) output."""
    H = model.n_hidden
    if H > 22:
        raise ValueError("too many hidden units to enumerate")
    Hs = all_states(H, device=device)
    out = []
    for row in v:
        rep = row.unsqueeze(0).expand(Hs.shape[0], -1)
        out.append(torch.logsumexp(model.neg_energy(rep, Hs), 0))
    return torch.stack(out)


def exact_log_Z(model, **kw):
    if isinstance(model, RBM):
        return exact_log_Z_rbm(model, **kw)
    if isinstance(model, BM):
        return exact_log_Z_bm(model, **kw)
    raise TypeError(type(model))
