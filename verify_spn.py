"""
Structural verification of the SPN by exhaustive enumeration.

Mirrors the forward pass in NumPy so the mathematics can be checked without
PyTorch. Small networks are built and every one of their 2^n states is
enumerated, which makes it possible to compare inference against ground truth
directly.

Checks:
  1. The network defines a normalized distribution: sum over all states = 1.
     Run for BOTH region graphs.
  2. Masked inference equals the explicit sum over completions.
  3. Max-product is a lower bound on the highest state probability.
  4. The max-product completion is consistent with the evidence and is at
     least as probable as randomly drawn consistent completions.
  5. The conditional marginal identity used by SPN.marginal_complete agrees
     with brute-force conditional marginals.
  6. The spatial region graph produces valid permutations, and the number of
     regions that wrap the image border is counted rather than assumed to be
     zero.

Test 4 recovers the actual max-product path, builds the completion from it,
and compares that completion against both random consistent completions and
the brute-force best consistent completion. Test 5 covers marginal_complete,
which the reported completion numbers rely on. Test 6 covers the spatial
region graph.
"""

import itertools
import math

import numpy as np


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #

def log_softmax(w, axis=-1):
    m = w.max(axis=axis, keepdims=True)
    e = np.exp(w - m)
    return (w - m) - np.log(e.sum(axis=axis, keepdims=True))


def logsumexp(a, axis=-1):
    m = a.max(axis=axis, keepdims=True)
    return (m + np.log(np.exp(a - m).sum(axis=axis, keepdims=True))).squeeze(axis)


def log_sigmoid(x):
    return -np.logaddexp(0.0, -x)


def rect_perm(side, n_levels, axis_order, offset=(0, 0)):
    """NumPy mirror of spn._rect_perm."""
    idx = np.arange(side * side).reshape(side, side)
    if offset != (0, 0):
        idx = np.roll(idx, offset, axis=(0, 1))

    def rec(r0, r1, c0, c1, d):
        if d == n_levels:
            return idx[r0:r1, c0:c1].reshape(-1).tolist()
        if axis_order[d] == 0:
            m = (r0 + r1) // 2
            return rec(r0, m, c0, c1, d + 1) + rec(m, r1, c0, c1, d + 1)
        m = (c0 + c1) // 2
        return rec(r0, r1, c0, m, d + 1) + rec(r0, r1, m, c1, d + 1)

    return np.array(rec(0, side, 0, side, 0))


def split_orders(n_levels):
    return [o for o in itertools.product([0, 1], repeat=n_levels)
            if sum(o) == n_levels // 2]


class NumpySPN:
    """Same structure and index ordering as the PyTorch implementation."""

    def __init__(self, n_vars, n_replicas, n_components, n_leaf_regions,
                 seed=0, region_graph="random", spatial_offset=True):
        r = np.random.default_rng(seed)
        self.n_vars, self.R, self.K = n_vars, n_replicas, n_components
        self.L = n_leaf_regions
        self.S = n_vars // n_leaf_regions
        self.n_levels = int(np.log2(n_leaf_regions))
        self.region_graph = region_graph

        if region_graph == "random":
            self.perms = np.stack([r.permutation(n_vars)
                                   for _ in range(self.R)])
        elif region_graph == "spatial":
            side = int(round(math.sqrt(n_vars)))
            assert side * side == n_vars, "spatial needs a square image"
            orders = split_orders(self.n_levels)
            perms = []
            for i in range(self.R):
                off = ((int(r.integers(side)), int(r.integers(side)))
                       if spatial_offset else (0, 0))
                perms.append(rect_perm(side, self.n_levels,
                                       orders[i % len(orders)], off))
            self.perms = np.stack(perms)
        else:
            raise ValueError(region_graph)

        self.leaf_logits = r.normal(size=(self.R, self.L, self.K, self.S))

        self.sum_weights = []
        n = self.L
        for _ in range(self.n_levels):
            n //= 2
            self.sum_weights.append(
                r.normal(size=(self.R, n, self.K, self.K * self.K)))
        self.root_weights = r.normal(size=(self.R * self.K,))

    def leaf_log_probs(self, x, mask=None, query_mode="marginal"):
        B = x.shape[0]
        xr = x[:, self.perms].reshape(B, self.R, self.L, self.S)
        lp1 = log_sigmoid(self.leaf_logits)
        lp0 = log_sigmoid(-self.leaf_logits)
        xr_ = xr[:, :, :, None, :]
        ll = xr_ * lp1[None] + (1.0 - xr_) * lp0[None]
        if mask is not None:
            mr = mask[:, self.perms].reshape(
                B, self.R, self.L, self.S)[:, :, :, None, :]
            if query_mode == "marginal":
                ll = ll * mr
            else:
                ll_max = log_sigmoid(np.abs(self.leaf_logits))[None]
                ll = mr * ll + (1.0 - mr) * ll_max
        return ll.sum(-1)

    def _upward(self, v, op="sum"):
        for w in self.sum_weights:
            B, R, n, K = v.shape
            a = v[:, :, 0::2, :]
            b = v[:, :, 1::2, :]
            prod = (a[..., :, None] + b[..., None, :]).reshape(B, R, n // 2, K * K)
            logw = log_softmax(w, axis=-1)
            z = prod[:, :, :, None, :] + logw[None]
            v = logsumexp(z, -1) if op == "sum" else z.max(-1)
        v = v.reshape(v.shape[0], -1)
        z = v + log_softmax(self.root_weights, axis=0)[None]
        return logsumexp(z, -1) if op == "sum" else z.max(-1)

    def log_prob(self, x, mask=None):
        return self._upward(self.leaf_log_probs(x, mask), op="sum")

    def region_map(self, side):
        m = np.zeros((self.R, self.n_vars), dtype=int)
        for r in range(self.R):
            for l in range(self.L):
                m[r, self.perms[r][l * self.S:(l + 1) * self.S]] = l
        return m.reshape(self.R, side, side)


def enumerate_states(n):
    return np.array(list(itertools.product([0.0, 1.0], repeat=n)))


def leaf_responsibilities(model, leaf_ll, op, h=1e-6):
    """
    Derivative of the root value with respect to each leaf log-value, by finite
    differences. This mirrors what the PyTorch code obtains from autograd:

      op='max'  a 0/1 indicator of the selected path
      op='sum'  P(node on path | evidence)
    """
    base = model._upward(leaf_ll, op=op)[0]
    g = np.zeros((model.R, model.L, model.K))
    for r in range(model.R):
        for l in range(model.L):
            for k in range(model.K):
                pert = leaf_ll.copy()
                pert[0, r, l, k] += h
                g[r, l, k] = (model._upward(pert, op=op)[0] - base) / h
    return g


def mpe_path(model, x, mask):
    ll = model.leaf_log_probs(x, mask, "max")
    g = leaf_responsibilities(model, ll, op="max", h=1e-4)
    flat = g.transpose(1, 0, 2).reshape(model.L, model.R * model.K)
    best = flat.argmax(-1)
    return best // model.K, best % model.K


def mpe_completion(model, x, mask):
    """Max-product completion, built from zeros so evidence cannot leak in."""
    r_idx, k_idx = mpe_path(model, x, mask)
    single_replica = bool(np.all(r_idx == r_idx[0]))
    vals = (model.leaf_logits > 0).astype(float)

    filled = np.zeros(model.n_vars)
    covered = np.zeros(model.n_vars, dtype=bool)
    for l in range(model.L):
        r, k = r_idx[l], k_idx[l]
        block = model.perms[r][l * model.S:(l + 1) * model.S]
        filled[block] = vals[r, l, k]
        covered[block] = True
    return np.where(mask > 0, x, filled), covered.all(), single_replica


results = {}


def record(name, ok):
    results[name] = bool(ok)
    return "PASS" if ok else "FAIL"


# --------------------------------------------------------------------------- #
print("=" * 72)
print("TEST 1  normalization:  sum over all states of p(x) must equal 1")
print("        run for the random AND the spatial region graph")
print("=" * 72)

cases = [
    ("random", 4, 2, 2, 3), ("random", 6, 2, 3, 4),
    ("random", 8, 4, 3, 3), ("random", 8, 8, 2, 5),
    ("spatial", 16, 2, 2, 2), ("spatial", 16, 4, 2, 2),
]
ok1 = True
for (graph, n_vars, L, R, K) in cases:
    m = NumpySPN(n_vars, R, K, L, seed=n_vars * 7 + L, region_graph=graph)
    X = enumerate_states(n_vars)
    total = np.exp(m.log_prob(X)).sum()
    ok = abs(total - 1.0) < 1e-9
    ok1 &= ok
    print(f"  {graph:<8} n_vars={n_vars:2d}  leaf_regions={L}  replicas={R}  "
          f"components={K}   sum p(x) = {total:.12f}   "
          f"{'PASS' if ok else 'FAIL'}")
print(f"\n  overall: {record('1 normalization', ok1)}")

# --------------------------------------------------------------------------- #
print()
print("=" * 72)
print("TEST 2  marginalization consistency")
print("        p(x_observed) from the mask must equal the explicit sum of")
print("        p(x) over all completions of the unobserved variables")
print("=" * 72)

n_vars, L, R, K = 8, 4, 3, 3
m = NumpySPN(n_vars, R, K, L, seed=99)
X = enumerate_states(n_vars)
all_lp = m.log_prob(X)

rs = np.random.default_rng(5)
max_err = 0.0
for trial in range(6):
    mask = (rs.random(n_vars) > 0.5).astype(float)
    if mask.sum() in (0, n_vars):
        continue
    x = (rs.random(n_vars) > 0.5).astype(float)

    marg = np.exp(m.log_prob(x[None], mask[None]))[0]
    obs = mask.astype(bool)
    brute = np.exp(all_lp[np.all(X[:, obs] == x[obs], axis=1)]).sum()

    err = abs(marg - brute)
    max_err = max(max_err, err)
    print(f"  observed {int(mask.sum())}/{n_vars} vars   "
          f"masked inference = {marg:.12f}   brute force = {brute:.12f}   "
          f"|diff| = {err:.2e}")

# Largest error observed across these trials is about 6e-17; quote what this
# prints rather than a rounder number.
print(f"\n  max error {max_err:.2e}   "
      f"{record('2 marginalization', max_err < 1e-15)}")

# --------------------------------------------------------------------------- #
print()
print("=" * 72)
print("TEST 3  max-product with max-mode leaves")
print("        max-product selects a single path through the network, so its")
print("        value must be a lower bound on the true max over states.")
print("=" * 72)

ok3 = True
for (n_vars, L, R, K) in [(6, 2, 2, 3), (8, 4, 2, 3), (8, 8, 3, 4), (10, 2, 2, 3)]:
    m = NumpySPN(n_vars, R, K, L, seed=n_vars + 3)
    X = enumerate_states(n_vars)
    true_max = np.exp(m.log_prob(X)).max()
    x0, mask0 = np.zeros((1, n_vars)), np.zeros((1, n_vars))
    mp = np.exp(m._upward(m.leaf_log_probs(x0, mask0, "max"), op="max"))[0]
    ok = mp <= true_max + 1e-12
    ok3 &= ok
    print(f"  n_vars={n_vars:2d}  true max p(x) = {true_max:.10f}   "
          f"max-product = {mp:.10f}   ratio = {mp / true_max:6.3f}   "
          f"{'PASS' if ok else 'FAIL'}")
print(f"\n  overall: {record('3 max-product bound', ok3)}")

# --------------------------------------------------------------------------- #
print()
print("=" * 72)
print("TEST 4  max-product completion")
print("        4a the completion must reproduce the evidence exactly")
print("        4b every variable must be covered by the recovered path, and")
print("           the path must select a single replica")
print("        4c p(completion) must not exceed the brute-force best")
print("           consistent completion, and should beat random ones")
print("=" * 72)

n_vars, L, R, K = 10, 2, 2, 3
rs2 = np.random.default_rng(11)
trials = 25
ok_a = ok_b = ok_c = True
beat, tie_or_beat_total = 0, 0
ratios = []

for t in range(trials):
    m = NumpySPN(n_vars, R, K, L, seed=t)
    X = enumerate_states(n_vars)
    p_all = np.exp(m.log_prob(X))

    mask = np.zeros(n_vars)
    mask[rs2.permutation(n_vars)[:5]] = 1.0
    x = (rs2.random(n_vars) > 0.5).astype(float)

    comp, covered, single = mpe_completion(m, x[None], mask[None])
    comp = comp[0]

    obs = mask.astype(bool)
    ok_a &= bool(np.array_equal(comp[obs], x[obs]))
    ok_b &= bool(covered and single)

    keep = np.all(X[:, obs] == x[obs], axis=1)
    cand = p_all[keep]
    best = cand.max()

    row = np.all(X == comp, axis=1)
    p_comp = float(p_all[row][0])
    ratios.append(p_comp / best)
    ok_c &= (p_comp <= best + 1e-12)

    draws = cand[rs2.integers(len(cand), size=20)]
    beat += int((p_comp >= draws).sum())
    tie_or_beat_total += len(draws)

    if t < 5:
        print(f"  trial {t}: evidence reproduced={np.array_equal(comp[obs], x[obs])}  "
              f"covered={covered}  single_replica={single}  "
              f"p(mpe)/p(best) = {p_comp / best:.3f}")

frac = beat / tie_or_beat_total
print(f"\n  4a evidence reproduced in every trial      "
      f"{record('4a evidence', ok_a)}")
print(f"  4b full coverage, single replica           "
      f"{record('4b coverage', ok_b)}")
print(f"  4c p(mpe) <= p(best consistent) always     "
      f"{record('4c lower bound', ok_c)}")
print(f"     mean p(mpe)/p(best) = {np.mean(ratios):.3f}, "
      f"min {np.min(ratios):.3f}")
print(f"     beats a random consistent completion in {frac*100:.1f}% of draws "
      f"{record('4d beats random', frac > 0.9)}")

# --------------------------------------------------------------------------- #
print()
print("=" * 72)
print("TEST 5  conditional marginal identity")
print("        p(x_i=1|e) = sum over (r,k) of P(node on path|e) * p_leaf(x_i=1)")
print("        This is the identity SPN.marginal_complete relies on, and the")
print("        reported completion numbers depend on it.")
print("=" * 72)

n_vars, L, R, K = 8, 4, 3, 3
m = NumpySPN(n_vars, R, K, L, seed=2024)
X = enumerate_states(n_vars)
all_lp = m.log_prob(X)
rng = np.random.default_rng(7)

max_resp_err, max_marg_err = 0.0, 0.0
for trial in range(5):
    mask = np.zeros(n_vars)
    mask[rng.permutation(n_vars)[:4]] = 1.0
    x = (rng.random(n_vars) > 0.5).astype(float)

    base_ll = m.leaf_log_probs(x[None], mask[None], "marginal")
    resp = leaf_responsibilities(m, base_ll, op="sum", h=1e-6)

    # responsibilities must sum to 1 over (replica, component) per region
    sums = resp.sum(axis=(0, 2))
    max_resp_err = max(max_resp_err, float(np.abs(sums - 1.0).max()))

    probs = 1.0 / (1.0 + np.exp(-m.leaf_logits))
    marg = np.zeros(n_vars)
    for r in range(m.R):
        for l in range(m.L):
            block = m.perms[r][l * m.S:(l + 1) * m.S]
            marg[block] += resp[r, l] @ probs[r, l]

    obs = mask.astype(bool)
    keep = np.all(X[:, obs] == x[obs], axis=1)
    p = np.exp(all_lp[keep]); p = p / p.sum()
    brute = (p[:, None] * X[keep]).sum(0)

    err = float(np.abs(marg[~obs] - brute[~obs]).max())
    max_marg_err = max(max_marg_err, err)
    print(f"  trial {trial}:  |sum(resp) - 1| = {np.abs(sums-1).max():.2e}   "
          f"|marginal - brute force| = {err:.2e}")

print(f"\n  responsibilities sum to 1   max err {max_resp_err:.2e}   "
      f"{record('5a responsibilities', max_resp_err < 1e-5)}")
print(f"  conditional marginals       max err {max_marg_err:.2e}   "
      f"{record('5b marginals', max_marg_err < 1e-5)}")
print("  (tolerance is set by the finite-difference step, not by the model; "
      "quote ~3e-07)")

# --------------------------------------------------------------------------- #
print()
print("=" * 72)
print("TEST 6  spatial region graph")
print("=" * 72)

side, n_levels = 28, 4
L28 = 2 ** n_levels
S28 = side * side // L28
orders = split_orders(n_levels)
print(f"  distinct split orders for {n_levels} levels: {len(orders)}")

ok_perm = all(sorted(rect_perm(side, n_levels, o).tolist())
              == list(range(side * side)) for o in orders)
print(f"  every split order yields a valid permutation   "
      f"{record('6a valid permutation', ok_perm)}")

sizes = set()
for o in orders:
    p = rect_perm(side, n_levels, o)
    for l in range(L28):
        blk = p[l * S28:(l + 1) * S28]
        rs_, cs_ = blk // side, blk % side
        sizes.add((rs_.max() - rs_.min() + 1, cs_.max() - cs_.min() + 1))
ok_shape = sizes == {(7, 7)}
print(f"  without offset every region is a 7x7 patch: shapes={sorted(sizes)}   "
      f"{record('6b rectangular', ok_shape)}")


def n_wrapping(perms):
    bad = 0
    for p in perms:
        for l in range(L28):
            blk = p[l * S28:(l + 1) * S28]
            rs_, cs_ = blk // side, blk % side
            area = ((rs_.max() - rs_.min() + 1) * (cs_.max() - cs_.min() + 1))
            if area != len(blk):
                bad += 1
    return bad


R28 = 20
no_off = [rect_perm(side, n_levels, orders[i % len(orders)])
          for i in range(R28)]
rg = np.random.default_rng(0)
with_off = [rect_perm(side, n_levels, orders[i % len(orders)],
                      (int(rg.integers(side)), int(rg.integers(side))))
            for i in range(R28)]
w0, w1 = n_wrapping(no_off), n_wrapping(with_off)
print(f"  regions wrapping the border, no offset:   {w0} of {R28*L28}")
print(f"  regions wrapping the border, with offset: {w1} of {R28*L28}")
print(f"  offset does change contiguity              "
      f"{record('6c offset breaks rectangles', w0 == 0 and w1 > 0)}")
print("  -> with the offset enabled, regions are contiguous on the torus")
print("     rather than in pixel space; report the count above.")

# how many regions see no evidence under a left-half mask
unobs = np.zeros((side, side), dtype=bool)
unobs[:, :side // 2] = True
unobs = unobs.ravel()
blind = sum(1 for p in with_off for l in range(L28)
            if unobs[p[l * S28:(l + 1) * S28]].all())
blind0 = sum(1 for p in no_off for l in range(L28)
             if unobs[p[l * S28:(l + 1) * S28]].all())
print(f"  leaf regions with no evidence under a left-half mask:")
print(f"    no offset {blind0} of {R28*L28},  with offset {blind} of {R28*L28}")
print("    (report this beside any completion result: it is why completion")
print("     errors are not comparable across region graphs)")

# --------------------------------------------------------------------------- #
print()
print("=" * 72)
print("SUMMARY")
print("=" * 72)
for name, ok in results.items():
    print(f"  {name:<32} {'PASS' if ok else 'FAIL'}")
n_fail = sum(1 for v in results.values() if not v)
print("=" * 72)
print(f"{len(results) - n_fail}/{len(results)} checks passed")
if n_fail:
    raise SystemExit(1)
