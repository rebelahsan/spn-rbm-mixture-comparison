"""
Exact-likelihood baselines on binarized Fashion-MNIST / MNIST.

Both baselines are special cases of the SPN architecture, which makes the
comparison a controlled one rather than an arbitrary reference point:

  Independent Bernoulli   a single product node over 784 Bernoulli leaves.
                          Depth 1. No mixture, no hierarchy.
  Mixture of Bernoullis   one root sum node over K product nodes.
                          Depth 2. Mixture, but no hierarchy.
  Full SPN                many alternating sum and product levels.
                          Mixture and hierarchy.

The sequence isolates, in order, the contribution of mixing and the
contribution of hierarchical structure, with the leaf family held fixed
throughout. Any gain of the full network over the mixture is attributable to
depth rather than to a richer leaf distribution.

Both models admit exact likelihood evaluation, so no sampling or approximation
enters these numbers.

Estimators. These baselines are fitted by EM, which is exact for a Bernoulli
mixture, rather than by the Adam schedule used for the network. Each model is
therefore fitted with the standard estimator for its family, and the setup
should not be described as identical training settings across all models.

Smoothing. Parameters are estimated with add-alpha (Laplace) smoothing,
alpha=1 by default. Without it a pixel that is never on in training gets
p = 0; clamping that to 1e-6 makes a single such pixel being on in a test
image cost about 13.8 nats, against about 10.9 with alpha=1. Use --smoothing 0
for unsmoothed estimates.

Model selection: K is chosen on the validation set.

Usage:
    python baselines.py --dataset fashion
    python baselines.py --dataset fashion --components 200 500 800 901
"""

import argparse
import json
import math
import os
import time

import numpy as np
import torch

from fmnist_data import load_binarized, set_all_seeds

EPS = 1e-6


def _summarize(ll_per_image):
    """Mean, standard deviation and standard error of a per-image LL tensor."""
    ll = ll_per_image.double()
    n = ll.numel()
    mean = ll.mean().item()
    std = ll.std(unbiased=True).item()
    return {"mean": mean, "std": std, "sem": std / math.sqrt(n), "n": int(n)}


def independent_bernoulli(x_train, x_val, x_test, alpha=1.0):
    """
    Depth-1 model: independent Bernoulli per pixel.

    Fitted by add-alpha smoothed pixel frequencies, so that pixels which are
    constant in training do not receive a probability kept finite only by a
    clamp.
    """
    n = x_train.shape[0]
    counts = x_train.sum(0)
    p = ((counts + alpha) / (n + 2.0 * alpha)).clamp(EPS, 1 - EPS)

    def per_image(x):
        return (x * torch.log(p) + (1 - x) * torch.log(1 - p)).sum(1)

    return per_image(x_test), per_image(x_val), p


def mixture_of_bernoullis(x_train, x_val, x_test, K=50, n_iter=200, seed=400,
                          tol=1e-4, alpha=1.0, verbose=True, device="cpu"):
    """
    Depth-2 model: a mixture of K independent-Bernoulli components, fitted by
    EM. The E step is exact; the M step is the MAP estimate under a symmetric
    Beta(1 + alpha, 1 + alpha) prior on each leaf probability, which is the
    add-alpha smoothing described above. alpha=0 recovers plain maximum
    likelihood.

    Cost per iteration is dominated by two matrix products of size (N x D) by
    (D x K), which scale linearly in K, so a GPU helps a great deal for large K.

    Returns (test_ll_per_image, val_ll_per_image, p, pi, seconds, n_iter_run).
    """
    g = torch.Generator().manual_seed(seed)
    x_train = x_train.to(device)
    x_val, x_test = x_val.to(device), x_test.to(device)
    N, D = x_train.shape

    # Initialize components as small perturbations of the data mean.
    mean = x_train.mean(0)
    p = mean.unsqueeze(0) + 0.1 * torch.rand(K, D, generator=g).to(device) - 0.05
    p = p.clamp(0.1, 0.9)
    pi = torch.full((K,), 1.0 / K, device=device)

    t_start = time.time()
    prev = -np.inf
    it = 0

    for it in range(n_iter):
        logp = torch.log(p.clamp(EPS, 1 - EPS))
        log1p = torch.log((1 - p).clamp(EPS, 1 - EPS))

        # E step
        log_joint = x_train @ logp.T + (1 - x_train) @ log1p.T + torch.log(pi)
        ll = torch.logsumexp(log_joint, 1)
        resp = torch.exp(log_joint - ll.unsqueeze(1))

        # M step, with add-alpha smoothing
        Nk = resp.sum(0).clamp(min=EPS)
        p = (((resp.T @ x_train) + alpha)
             / (Nk.unsqueeze(1) + 2.0 * alpha)).clamp(EPS, 1 - EPS)
        pi = (Nk / N).clamp(min=EPS)
        pi = pi / pi.sum()

        cur = ll.mean().item()
        if verbose and (it % 20 == 0 or it == n_iter - 1):
            print(f"  EM iter {it:3d}  train LL {cur:9.3f}   "
                  f"({time.time() - t_start:.1f}s)")
        if abs(cur - prev) < tol:
            if verbose:
                print(f"  converged at iter {it}   "
                      f"({time.time() - t_start:.1f}s)")
            break
        prev = cur

    seconds = time.time() - t_start

    def per_image(x):
        lp = torch.log(p.clamp(EPS, 1 - EPS))
        l1p = torch.log((1 - p).clamp(EPS, 1 - EPS))
        lj = x @ lp.T + (1 - x) @ l1p.T + torch.log(pi)
        return torch.logsumexp(lj, 1)

    return per_image(x_test), per_image(x_val), p, pi, seconds, it + 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="fashion", choices=["fashion", "mnist"])
    # K=901 gives 707,285 parameters, matching the network's 706,800.
    ap.add_argument("--components", type=int, nargs="+",
                    default=[10, 50, 100, 200, 500, 800, 901])
    ap.add_argument("--root", default="./datasets")
    ap.add_argument("--outdir", default="results_baselines")
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    ap.add_argument("--max-iter", type=int, default=200)
    ap.add_argument("--smoothing", type=float, default=1.0,
                    help="add-alpha smoothing; 0 reproduces the unsmoothed "
                         "clamped estimates")
    ap.add_argument("--seed", type=int, default=400)
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    set_all_seeds(args.seed)

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {device}   smoothing alpha: {args.smoothing}")

    data = load_binarized(args.dataset, root=args.root)
    x_tr, x_va, x_te = data["x_train"], data["x_val"], data["x_test"]

    results = {"_config": {
        "dataset": args.dataset, "seed": args.seed,
        "smoothing_alpha": args.smoothing, "max_em_iter": args.max_iter,
        "device": device, "torch_version": torch.__version__,
        "estimator": "EM for the mixture, closed form for independent "
                     "Bernoulli; NOT the Adam schedule used for the SPN",
    }}

    te_ll, va_ll, _ = independent_bernoulli(
        x_tr.to(device), x_va.to(device), x_te.to(device), alpha=args.smoothing)
    results["independent_bernoulli"] = {
        "test_ll_nats": _summarize(te_ll),
        "val_ll_nats": _summarize(va_ll),
        "n_parameters": 784,
        "n_free_parameters": 784,
        "depth": 1,
    }
    s = results["independent_bernoulli"]["test_ll_nats"]
    print(f"\nIndependent Bernoulli   test LL {s['mean']:9.3f} "
          f"+/- {s['sem']:.3f} (sem)   784 params")

    for K in args.components:
        print(f"\nMixture of Bernoullis, K={K}")
        te, va, p, pi, seconds, iters = mixture_of_bernoullis(
            x_tr, x_va, x_te, K=K, n_iter=args.max_iter, seed=args.seed,
            alpha=args.smoothing, device=device)
        n_par = K * 784 + K
        results[f"mixture_bernoulli_K{K}"] = {
            "test_ll_nats": _summarize(te),
            "val_ll_nats": _summarize(va),
            "n_parameters": n_par,
            "n_free_parameters": n_par - 1,     # mixing weights sum to one
            "depth": 2,
            "K": K,
            "em_iterations": iters,
            "fit_seconds": seconds,
        }
        r = results[f"mixture_bernoulli_K{K}"]
        print(f"  test LL {r['test_ll_nats']['mean']:9.3f} "
              f"+/- {r['test_ll_nats']['sem']:.3f}   "
              f"val LL {r['val_ll_nats']['mean']:9.3f}   "
              f"{n_par:,} params   ({seconds / 60:.1f} min)")

    # ---------------- model selection on validation ---------------- #
    mixes = {k: v for k, v in results.items() if k.startswith("mixture_")}
    best_key = max(mixes, key=lambda k: mixes[k]["val_ll_nats"]["mean"])
    best = mixes[best_key]
    results["_selected"] = {
        "criterion": "highest validation log-likelihood",
        "model": best_key,
        "K": best["K"],
        "val_ll_nats": best["val_ll_nats"]["mean"],
        "test_ll_nats": best["test_ll_nats"]["mean"],
    }

    print("\n" + "=" * 82)
    print(f"{'model':<30}{'test LL':>12}{'sem':>8}{'val LL':>12}"
          f"{'params':>12}{'free':>12}")
    print("-" * 82)
    for k, v in results.items():
        if k.startswith("_"):
            continue
        print(f"{k:<30}{v['test_ll_nats']['mean']:>12.3f}"
              f"{v['test_ll_nats']['sem']:>8.3f}"
              f"{v['val_ll_nats']['mean']:>12.3f}"
              f"{v['n_parameters']:>12,}{v['n_free_parameters']:>12,}")
    print("=" * 82)
    print(f"selected on validation: K={best['K']}  "
          f"(test LL {best['test_ll_nats']['mean']:.3f})")

    path = f"{args.outdir}/{args.dataset}_baselines.json"
    with open(path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nsaved to {path}")


if __name__ == "__main__":
    main()
