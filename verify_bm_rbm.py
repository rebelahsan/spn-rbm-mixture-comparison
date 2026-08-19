"""
Validation of the RBM and BM implementations by exhaustive enumeration.

The reported likelihoods rest on a mean-field bound and an AIS estimate, so
both are checked against ground truth on models small enough to enumerate.

Checks:
  1. RBM free energy equals the brute-force sum over hidden states.
  2. RBM log Z from enumerating the visible layer equals log Z from
     enumerating the hidden layer.
  3. AIS recovers the exact RBM log Z.
  4. A BM with lateral='none' reproduces the RBM exactly.
  5. AIS in the joint space recovers the exact BM log Z.
  6. The mean-field bound never exceeds the exact per-example term, and is
     tight when there are no hidden laterals.
  7. The Gibbs sampler leaves the model distribution invariant, including the
     sequential single-site updates used when laterals are present.
  8. Lateral weight matrices are symmetric with zero diagonal.

Run with:
    python verify_bm_rbm.py
"""

import math

import torch

from bm_rbm import RBM, BM, all_states
from ais import (ais_log_Z, exact_log_Z_rbm, exact_log_Z_bm, exact_log_sum_h,
                 make_betas)

torch.manual_seed(0)
# None of these checks need gradients; disabling autograd keeps the output
# clean and avoids "tensor with requires_grad converted to scalar" warnings.
torch.set_grad_enabled(False)
DEV = "cpu"
results = {}


def record(name, ok):
    results[name] = bool(ok)
    return "PASS" if ok else "FAIL"


def randomize(model, scale=0.5, seed=0):
    """Give the model non-trivial weights; the defaults are near zero."""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in model.parameters():
            if p.requires_grad:
                p.copy_(torch.randn(p.shape, generator=g) * scale)
    return model


# --------------------------------------------------------------------------- #
print("=" * 72)
print("TEST 1  RBM free energy equals the brute-force sum over hidden states")
print("=" * 72)

worst = 0.0
for (V, H) in [(6, 4), (8, 5), (5, 8)]:
    m = randomize(RBM(V, H, seed=V + H), seed=V * 5 + H)
    v = all_states(V)
    Hs = all_states(H)
    # log sum_h exp(v^T W h + b_v.v + b_h.h)
    joint = (v @ m.W) @ Hs.t() + (Hs @ m.b_hidden).unsqueeze(0)
    brute = torch.logsumexp(joint, 1) + v @ m.b_visible
    err = float((brute - (-m.free_energy(v))).detach().abs().max())
    worst = max(worst, err)
    print(f"  V={V} H={H}   max |free energy - brute force| = {err:.3e}")
print(f"\n  {record('1 free energy', worst < 1e-4)}")

# --------------------------------------------------------------------------- #
print()
print("=" * 72)
print("TEST 2  RBM log Z: enumerating visible == enumerating hidden")
print("=" * 72)

worst = 0.0
for (V, H) in [(6, 4), (8, 5), (5, 9)]:
    m = randomize(RBM(V, H, seed=V * 2 + H), seed=V + 2 * H)
    v = all_states(V)
    over_v = float(torch.logsumexp(-m.free_energy(v), 0))
    Hs = all_states(H)
    over_h = float(torch.logsumexp(
        Hs @ m.b_hidden
        + torch.nn.functional.softplus(Hs @ m.W.t() + m.b_visible).sum(-1), 0))
    err = abs(over_v - over_h)
    worst = max(worst, err)
    print(f"  V={V} H={H}   over v {over_v:9.5f}   over h {over_h:9.5f}   "
          f"|diff| {err:.3e}")
print(f"\n  {record('2 log Z consistency', worst < 1e-4)}")

# --------------------------------------------------------------------------- #
print()
print("=" * 72)
print("TEST 3  AIS recovers the exact RBM log Z")
print("=" * 72)

ok3 = True
for (V, H, scale) in [(10, 6, 0.5), (12, 8, 0.5), (10, 6, 1.0)]:
    m = randomize(RBM(V, H, seed=V * 3 + H), scale=scale, seed=V + H)
    exact = exact_log_Z_rbm(m)
    bA = torch.zeros(V)
    for nb in (500, 5000):
        r = ais_log_Z(m, bA, n_chains=500, n_betas=nb, schedule="sm",
                      base_rate_type="uniform", seed=1, device=DEV,
                      verbose=False)
        err = r["log_Z"] - exact
        ok = abs(err) < 0.05
        ok3 &= ok
        print(f"  V={V:2d} H={H} scale={scale}  betas={nb:5d}   "
              f"exact {exact:8.4f}   AIS {r['log_Z']:8.4f}   "
              f"err {err:+7.4f}   ESS {r['ess']:5.1f}/500   "
              f"{'PASS' if ok else 'FAIL'}")
print(f"\n  {record('3 AIS on RBM', ok3)}")

# --------------------------------------------------------------------------- #
print()
print("=" * 72)
print("TEST 4  a BM with lateral='none' reproduces the RBM exactly")
print("=" * 72)

V, H = 8, 5
rbm = randomize(RBM(V, H, seed=7), seed=11)
bm = BM(V, H, seed=7, lateral="none")
with torch.no_grad():
    bm.W.copy_(rbm.W)
    bm.b_visible.copy_(rbm.b_visible)
    bm.b_hidden.copy_(rbm.b_hidden)

v, Hs = all_states(V), all_states(H)
e_err = 0.0
for h in Hs[:8]:
    hr = h.unsqueeze(0).expand(v.shape[0], -1)
    lhs = bm.neg_energy(v, hr)
    rhs = (v * (hr @ rbm.W.t())).sum(-1) + v @ rbm.b_visible + hr @ rbm.b_hidden
    e_err = max(e_err, float((lhs - rhs).abs().max()))
z_rbm, z_bm = exact_log_Z_rbm(rbm), exact_log_Z_bm(bm)
mf = bm.mean_field_bound(v)
fe_err = float((mf - (-rbm.free_energy(v))).abs().max())

print(f"  max |neg_energy difference|        {e_err:.3e}")
print(f"  log Z  RBM {z_rbm:9.5f}   BM {z_bm:9.5f}   |diff| {abs(z_rbm-z_bm):.3e}")
print(f"  mean-field bound vs -F(v)          {fe_err:.3e}  (must be ~0)")
print(f"\n  {record('4 BM(none) == RBM', max(e_err, abs(z_rbm-z_bm), fe_err) < 1e-4)}")

# --------------------------------------------------------------------------- #
print()
print("=" * 72)
print("TEST 5  AIS in the joint space recovers the exact BM log Z")
print("=" * 72)

ok5 = True
for (V, H, lat) in [(8, 5, "hidden"), (8, 5, "both"), (10, 4, "visible")]:
    m = randomize(BM(V, H, seed=V + H, lateral=lat), scale=0.4, seed=V * 4 + H)
    exact = exact_log_Z_bm(m)
    bA = torch.zeros(V)
    for nb in (500, 4000):
        r = ais_log_Z(m, bA, n_chains=300, n_betas=nb, schedule="sm",
                      base_rate_type="uniform", seed=3, device=DEV,
                      verbose=False)
        err = r["log_Z"] - exact
        ok = abs(err) < 0.10
        ok5 &= ok
        print(f"  V={V:2d} H={H} lateral={lat:<8} betas={nb:5d}   "
              f"exact {exact:8.4f}   AIS {r['log_Z']:8.4f}   "
              f"err {err:+7.4f}   ESS {r['ess']:5.1f}/300   "
              f"{'PASS' if ok else 'FAIL'}")
print(f"\n  {record('5 AIS on BM', ok5)}")

# --------------------------------------------------------------------------- #
print()
print("=" * 72)
print("TEST 6  mean-field bound must not exceed the exact per-example term")
print("=" * 72)

ok6, worst_violation = True, -math.inf
for (V, H, lat) in [(8, 5, "hidden"), (8, 6, "both"), (10, 4, "visible")]:
    m = randomize(BM(V, H, seed=V * 2 + H, lateral=lat), scale=0.4, seed=V + H)
    v = all_states(V)[:32]
    mf = m.mean_field_bound(v, n_iter=200, damping=0.5)
    ex = exact_log_sum_h(m, v)
    gap = (ex - mf)
    worst_violation = max(worst_violation, float((-gap).max()))
    tight = lat == "visible"
    ok = bool((gap > -1e-5).all()) and (not tight or float(gap.max()) < 1e-4)
    ok6 &= ok
    print(f"  V={V:2d} H={H} lateral={lat:<8}  mean gap {float(gap.mean()):+.5f}   "
          f"min gap {float(gap.min()):+.5f}   "
          f"{'(should be tight)' if tight else '(strict bound)':<18} "
          f"{'PASS' if ok else 'FAIL'}")
print(f"\n  largest violation {worst_violation:+.2e}   {record('6 MF bound', ok6)}")

# --------------------------------------------------------------------------- #
print()
print("=" * 72)
print("TEST 7  the Gibbs sampler leaves the model distribution invariant")
print("        including the sequential updates used with lateral weights")
print("=" * 72)


def empirical_tv(model, n_sweeps=20000, burn=2000, seed=0):
    V = model.n_visible
    g = torch.Generator().manual_seed(seed)
    Vs = all_states(V)
    pow2 = (2 ** torch.arange(V - 1, -1, -1)).float()

    if isinstance(model, RBM):
        logp = -model.free_energy(Vs)
    else:
        logp = exact_log_sum_h(model, Vs)
    p_exact = torch.softmax(logp, 0)

    counts = torch.zeros(2 ** V)
    v = torch.bernoulli(torch.full((1, V), 0.5), generator=g)
    h = None if isinstance(model, RBM) else \
        torch.bernoulli(model.mean_field(v), generator=g)

    for t in range(burn + n_sweeps):
        if isinstance(model, RBM):
            v = model.gibbs(v, k=1)
        else:
            v, h = model.gibbs_sweep(v, h, generator=g)
        if t >= burn:
            counts[int((v[0] * pow2).sum())] += 1

    p_emp = counts / counts.sum()
    return 0.5 * float((p_emp - p_exact).abs().sum())


ok7 = True
for name, m in [
    ("RBM", randomize(RBM(6, 4, seed=1), scale=0.6, seed=2)),
    ("BM lateral=hidden", randomize(BM(6, 4, seed=1, lateral="hidden"),
                                    scale=0.5, seed=3)),
    ("BM lateral=both", randomize(BM(6, 4, seed=1, lateral="both"),
                                  scale=0.5, seed=4)),
]:
    tv = empirical_tv(m, n_sweeps=30000, burn=3000, seed=5)
    ok = tv < 0.05
    ok7 &= ok
    print(f"  {name:<20} total variation distance = {tv:.4f}   "
          f"{'PASS' if ok else 'FAIL'}")
print(f"\n  {record('7 Gibbs invariance', ok7)}")

# --------------------------------------------------------------------------- #
print()
print("=" * 72)
print("TEST 8  lateral matrices are symmetric with zero diagonal")
print("=" * 72)

ok8 = True
for lat in ("visible", "hidden", "both"):
    m = randomize(BM(7, 5, seed=2, lateral=lat), scale=0.5, seed=6)
    for name, M in (("Wvv", m.Wvv), ("Whh", m.Whh)):
        if M is None:
            continue
        sym = float((M - M.t()).abs().max())
        diag = float(M.diagonal().abs().max())
        ok = sym < 1e-7 and diag < 1e-7
        ok8 &= ok
        print(f"  lateral={lat:<8} {name}: |M - M^T| = {sym:.1e}   "
              f"|diag| = {diag:.1e}   {'PASS' if ok else 'FAIL'}")
print(f"\n  {record('8 symmetric laterals', ok8)}")

# --------------------------------------------------------------------------- #
print()
print("=" * 72)
print("TEST 9  the base-rate model must not change the answer")
print("        'prior', 'data' and 'uniform' start the annealing path from")
print("        different places but estimate the same log Z")
print("=" * 72)

ok9 = True
for (V, H, cls, kw) in [(10, 6, RBM, {}), (8, 5, BM, {"lateral": "hidden"})]:
    m = randomize(cls(V, H, seed=V + H, **kw), scale=0.5, seed=V * 3 + H)
    exact = exact_log_Z_rbm(m) if cls is RBM else exact_log_Z_bm(m)
    data_bias = torch.zeros(V)
    for kind in ("prior", "data", "uniform"):
        r = ais_log_Z(m, data_bias, n_chains=300, n_betas=3000,
                      schedule="sm", base_rate_type=kind, seed=4,
                      device=DEV, verbose=False)
        err = r["log_Z"] - exact
        ok = abs(err) < 0.10
        ok9 &= ok
        print(f"  {cls.__name__:<4} V={V:2d} H={H}  base={kind:<8} "
              f"exact {exact:8.4f}   AIS {r['log_Z']:8.4f}   "
              f"err {err:+7.4f}   ESS {r['ess']:5.1f}/300   "
              f"{'PASS' if ok else 'FAIL'}")
print(f"\n  {record('9 base-rate models agree', ok9)}")

# --------------------------------------------------------------------------- #
print()
print("=" * 72)
print("SUMMARY")
print("=" * 72)
for name, ok in results.items():
    print(f"  {name:<28} {'PASS' if ok else 'FAIL'}")
n_fail = sum(1 for v in results.values() if not v)
print("=" * 72)
print(f"{len(results) - n_fail}/{len(results)} checks passed")
print()
print("Reminder for the manuscript: AIS under-estimates log Z in expectation,")
print("so RBM and BM likelihoods are biased upward relative to the SPN's exact")
print("value. Report the across-run spread of log Z and the minimum ESS.")
if n_fail:
    raise SystemExit(1)
