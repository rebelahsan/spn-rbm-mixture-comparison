"""
Train and evaluate an RBM or a Boltzmann machine on binarized Fashion-MNIST or
MNIST.

Likelihood status differs by model and should be reported as such:

  RBM   exact per-example term (free energy), log Z by AIS -> an estimate.
  BM    mean-field lower bound on the per-example term, log Z by AIS ->
        a bound combined with an estimate.

AIS under-estimates log Z in expectation, so both reported likelihoods are
biased upward.

Every likelihood here is

    log p(v) = -F(v) - log Z

with -F(v) the per-example term above and log Z from AIS. Both halves are
printed separately so the arithmetic is visible. The train/validation gap in
-F(v) equals the gap in log p(v), since log Z is the same constant for every
image at fixed parameters, so overfitting can be monitored every epoch without
running AIS.

Training: positive phase uses the exact free energy for the RBM and mean-field
means for the BM; negative phase uses persistent contrastive divergence with
the chain detached. Checkpoints are selected on the validation log-likelihood,
evaluated with reduced AIS settings every --ais-every epochs; the reported
test likelihood uses the full AIS settings on the selected checkpoint.

Usage:
    python train_bm_rbm.py --model rbm --dataset fashion --hidden 900
    python train_bm_rbm.py --model bm  --dataset fashion --lateral hidden
    python train_bm_rbm.py --model bm  --dataset fashion --lateral both \
        --batch-size 256 --gibbs-units 128
"""

import argparse
import json
import math
import os
import platform
import traceback
import time

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from fmnist_data import (load_binarized, make_loaders, half_image_mask,
                         set_all_seeds)
from bm_rbm import RBM, BM, base_rate_bias
from ais import ais_repeated, ais_log_Z


# --------------------------------------------------------------------------- #
# small helpers
# --------------------------------------------------------------------------- #

def summarize(values):
    """Mean, std and standard error of a 1-D tensor, as plain floats."""
    v = values.double()
    n = v.numel()
    mean = v.mean().item()
    std = v.std(unbiased=True).item() if n > 1 else 0.0
    return {"mean": mean, "std": std,
            "sem": std / math.sqrt(n) if n else 0.0, "n": int(n)}


def show_grid(rows, titles, path, side=28):
    n_rows, n_cols = len(rows), rows[0].shape[0]
    fig, axes = plt.subplots(n_rows, n_cols,
                             figsize=(n_cols * 1.1, n_rows * 1.25))
    if n_rows == 1:
        axes = axes[None, :]
    for r in range(n_rows):
        for c in range(n_cols):
            ax = axes[r, c]
            ax.imshow(rows[r][c].reshape(side, side).cpu().numpy(),
                      cmap="gray", vmin=0, vmax=1)
            ax.axis("off")
        axes[r, 0].axis("on")
        axes[r, 0].set_xticks([]); axes[r, 0].set_yticks([])
        axes[r, 0].set_ylabel(titles[r], fontsize=8, rotation=0,
                              ha="right", va="center", labelpad=30)
    plt.tight_layout()
    plt.savefig(path, dpi=160, bbox_inches="tight")
    plt.close()


# --------------------------------------------------------------------------- #
# evaluation
# --------------------------------------------------------------------------- #

@torch.no_grad()
def per_example_term(model, x, device, batch=500, mf_iter=50):
    """-F(v) for an RBM, or the mean-field bound for a BM. log p(v) = this - log Z."""
    parts = []
    for i in range(0, x.shape[0], batch):
        xb = x[i:i + batch].to(device)
        val = (model.log_pstar(xb) if isinstance(model, RBM)
               else model.mean_field_bound(xb, n_iter=mf_iter))
        parts.append(val.detach().cpu())
    return torch.cat(parts)


@torch.no_grad()
def log_likelihood(term, log_Z):
    """log p(v) = -F(v) - log Z, applied to a vector of per-example terms."""
    return summarize(term - log_Z)


@torch.no_grad()
def conditional_marginals(model, x, mask, device, n_chains=10, burn_in=100,
                          n_collect=200, gibbs_units=0, seed=0):
    """
    Approximate p(v_hidden = 1 | v_observed) by clamped Gibbs sampling.

    These marginals come from a Markov chain, so they carry Monte-Carlo error
    and depend on the burn-in and collection lengths. Report the settings used.
    """
    B = x.shape[0]
    g = torch.Generator(device=device).manual_seed(seed)
    xb = x.to(device)
    mk = mask.to(device)

    xr = xb.repeat_interleave(n_chains, 0)
    mr = mk.repeat_interleave(n_chains, 0)
    v = torch.where(mr > 0, xr, torch.bernoulli(
        torch.full_like(xr, 0.5), generator=g))

    if isinstance(model, RBM):
        for _ in range(burn_in):
            v = model.gibbs(v, k=1, clamp=mr, v_obs=xr)
        _, pv = model.gibbs(v, k=n_collect, clamp=mr, v_obs=xr, collect=True)
    else:
        h = torch.bernoulli(model.mean_field(v), generator=g)
        for _ in range(burn_in):
            v, h = model.gibbs_sweep(v, h, clamp=mr, v_obs=xr,
                                     n_units=gibbs_units, generator=g)
        acc = {}
        for _ in range(n_collect):
            v, h = model.gibbs_sweep(v, h, clamp=mr, v_obs=xr,
                                     n_units=gibbs_units, generator=g,
                                     collect=acc)
        pv = acc["pv"] / acc["n"]

    pv = pv.view(B, n_chains, -1).mean(1)
    return torch.where(mk > 0, xb, pv)


@torch.no_grad()
def evaluate_completion(model, x, half, device, batch=100, **kw):
    """Error over the predicted pixels only, both predictors."""
    errs_hard, errs_prob = [], []
    for i in range(0, x.shape[0], batch):
        xb = x[i:i + batch].to(device)
        mask = half_image_mask(xb.shape[0], half=half, device=device)
        probs = conditional_marginals(model, xb, mask, device, **kw)
        hard = torch.where(mask > 0, xb, (probs > 0.5).float())
        hidden = (mask == 0)
        errs_prob.append(((probs - xb)[hidden] ** 2).cpu())
        errs_hard.append(((hard - xb)[hidden] ** 2).cpu())
    return {"err_rate": torch.cat(errs_hard).mean().item(),
            "mse_prob": torch.cat(errs_prob).mean().item(),
            "n_images": int(x.shape[0]),
            "predictor": "clamped Gibbs marginals (approximate)"}


@torch.no_grad()
def evaluate_reconstruction(model, x, device, batch=500):
    errs_hard, errs_prob = [], []
    for i in range(0, x.shape[0], batch):
        xb = x[i:i + batch].to(device)
        p = model.reconstruct(xb, hard=False)
        errs_prob.append(((p - xb) ** 2).mean(1).cpu())
        errs_hard.append((((p > 0.5).float() - xb) ** 2).mean(1).cpu())
    return {"err_rate": torch.cat(errs_hard).mean().item(),
            "mse_prob": torch.cat(errs_prob).mean().item(),
            "n_images": int(x.shape[0])}


@torch.no_grad()
def model_samples(model, n, device, n_steps=1000, gibbs_units=0, seed=0):
    """
    Gibbs samples from the model, started from an uninformative state.

    A finite chain is no guarantee of mixing; the number of sweeps used should
    be stated in any caption.
    """
    g = torch.Generator(device=device).manual_seed(seed)
    v = torch.bernoulli(torch.full((n, 784), 0.5, device=device), generator=g)
    if isinstance(model, RBM):
        for _ in range(n_steps):
            v = model.gibbs(v, k=1)
        return model.p_visible(model.p_hidden(v))
    h = torch.bernoulli(model.mean_field(v), generator=g)
    for _ in range(n_steps):
        v, h = model.gibbs_sweep(v, h, n_units=gibbs_units, generator=g)
    return model.reconstruct(v, hard=False)


# --------------------------------------------------------------------------- #

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="rbm", choices=["rbm", "bm"])
    ap.add_argument("--dataset", default="fashion", choices=["fashion", "mnist"])
    ap.add_argument("--hidden", type=int, default=500)
    ap.add_argument("--lateral", default="both",
                    choices=["none", "visible", "hidden", "both"],
                    help="BM only. 'none' reduces the BM to an RBM.")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--optimizer", default="sgd", choices=["sgd", "adam"],
                    help="SGD with momentum is the standard choice for "
                         "CD/PCD training. Adam adapts its step size per "
                         "parameter from a gradient that is a Monte-Carlo "
                         "estimate, which lets the weights grow without bound "
                         "when the negative chain stops mixing.")
    ap.add_argument("--momentum", type=float, default=0.5)
    ap.add_argument("--lr", type=float, default=None,
                    help="default 0.01 for SGD, 1e-4 for Adam")
    ap.add_argument("--weight-decay", type=float, default=0.0,
                    help="L2 penalty on the weights. Large weights make the "
                         "target distribution sharp and are the usual reason "
                         "AIS collapses to a low effective sample size; 1e-4 "
                         "to 1e-3 keeps them in a range AIS can anneal to.")
    ap.add_argument("--clip-grad", type=float, default=10.0)
    ap.add_argument("--max-epochs", type=int, default=300)
    ap.add_argument("--patience", type=int, default=None)
    ap.add_argument("--cd-k", type=int, default=20,
                    help="Gibbs steps per negative-phase update. A single "
                         "step leaves the persistent chain far from "
                         "equilibrium, which is the usual reason the weights "
                         "diverge; 20 is the standard choice.")
    ap.add_argument("--init-chain-steps", type=int, default=2000,
                    help="Gibbs steps used to burn the persistent chain in "
                         "before the first update")
    ap.add_argument("--lr-decay", type=float, default=1.0,
                    help="multiply the learning rate by this every "
                         "--lr-decay-every epochs; 0.8 is a common choice")
    ap.add_argument("--lr-decay-every", type=int, default=10)
    ap.add_argument("--pcd-chains", type=int, default=100)
    ap.add_argument("--no-persistent", action="store_true",
                    help="plain CD-k instead of persistent CD")
    ap.add_argument("--mf-iter", type=int, default=30)
    ap.add_argument("--gibbs-units", type=int, default=0,
                    help="BM only: random-scan partial sweeps during training. "
                         "0 = full sequential sweep. AIS always uses full "
                         "sweeps regardless of this.")
    # AIS
    ap.add_argument("--ais-chains", type=int, default=100)
    ap.add_argument("--ais-betas", type=int, default=10000)
    ap.add_argument("--ais-repeats", type=int, default=3)
    ap.add_argument("--ais-sweeps", type=int, default=1,
                    help="Gibbs sweeps per beta step. Raise this when the "
                         "effective sample size stays a small FRACTION of the "
                         "chains: that means the chains are trapped, and more "
                         "chains will not help.")
    ap.add_argument("--ais-schedule", default="sm", choices=["sm", "linear"])
    ap.add_argument("--base-rate-type", default="prior",
                    choices=["prior", "data", "uniform"],
                    help="base-rate model for AIS. 'prior' keeps the trained "
                         "biases and zeroes only the weights, which shortens "
                         "the annealing path.")
    ap.add_argument("--skip-ais", action="store_true")
    # completion
    ap.add_argument("--completion-n", type=int, default=1000)
    ap.add_argument("--gibbs-chains", type=int, default=10)
    ap.add_argument("--gibbs-burnin", type=int, default=100)
    ap.add_argument("--gibbs-collect", type=int, default=200)
    ap.add_argument("--ais-every", type=int, default=0,
                    help="epochs between validation log-likelihood "
                         "evaluations; 0 selects a default of 10 for the RBM "
                         "and 25 for the BM, whose AIS runs are far slower")
    ap.add_argument("--ais-betas-train", type=int, default=5000)
    ap.add_argument("--ais-chains-train", type=int, default=100)
    ap.add_argument("--print-every", type=int, default=5)
    ap.add_argument("--term-subset", type=int, default=5000,
                    help="training images used for the monitored free-energy "
                         "term each epoch")
    ap.add_argument("--sample-steps", type=int, default=1000,
                    help="Gibbs sweeps used for the sample figure")
    ap.add_argument("--seed", type=int, default=400)
    ap.add_argument("--root", default="./datasets")
    ap.add_argument("--outdir", default="results_bm_rbm")
    args = ap.parse_args()

    patience = args.patience if args.patience is not None else args.max_epochs
    os.makedirs(args.outdir, exist_ok=True)
    set_all_seeds(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {device}   torch {torch.__version__}")

    data = load_binarized(args.dataset, root=args.root)
    train_loader, val_loader, test_loader = make_loaders(data, args.batch_size)
    x_train, x_test = data["x_train"], data["x_test"]

    bias0 = base_rate_bias(x_train)

    if args.model == "rbm":
        model = RBM(784, args.hidden, seed=args.seed,
                    base_rates=x_train.mean(0)).to(device)
        tag = f"rbm_h{args.hidden}"
    else:
        model = BM(784, args.hidden, seed=args.seed, lateral=args.lateral,
                   base_rates=x_train.mean(0)).to(device)
        tag = f"bm_{args.lateral}_h{args.hidden}"
    print(model.describe())

    if args.model == "bm" and args.lateral != "none" and args.gibbs_units == 0:
        seq = (784 if model.lateral_v else 0) + (args.hidden if model.lateral_h else 0)
        print(f"[note] {seq} sequential Gibbs steps per negative-phase update, "
              f"{len(train_loader)} updates per epoch. Raise --batch-size or "
              f"lower --gibbs-units to reduce this.")

    lr = args.lr if args.lr is not None else (
        0.01 if args.optimizer == "sgd" else 1e-4)
    if args.optimizer == "sgd":
        opt = torch.optim.SGD(model.parameters(), lr=lr,
                              momentum=args.momentum,
                              weight_decay=args.weight_decay)
    else:
        opt = torch.optim.Adam(model.parameters(), lr=lr,
                               weight_decay=args.weight_decay)
    print(f"optimizer: {args.optimizer}, lr {lr}, "
          f"weight decay {args.weight_decay}")

    # Mean pixel activity of the data. If the persistent chain drifts far from
    # this, it has stopped mixing and the model is diverging.
    data_activity = float(x_train.mean())
    print(f"data pixel activity: {data_activity:.4f}")

    # persistent chain
    g = torch.Generator(device=device).manual_seed(args.seed)
    v_chain = torch.bernoulli(
        torch.sigmoid(bias0.to(device)).unsqueeze(0)
        .expand(args.pcd_chains, 784).contiguous(), generator=g)
    h_chain = None

    ais_every = args.ais_every or (10 if args.model == "rbm" else 25)
    print(f"validation log-likelihood evaluated every {ais_every} epoch(s) "
          f"({args.ais_chains_train} chains x {args.ais_betas_train} betas)")

    if args.init_chain_steps > 0:
        print(f"burning in the persistent chain for "
              f"{args.init_chain_steps} Gibbs steps")
        with torch.no_grad():
            if isinstance(model, RBM):
                v_chain = model.gibbs(v_chain, k=args.init_chain_steps)
            else:
                h_chain = torch.bernoulli(model.mean_field(v_chain),
                                          generator=g)
                for _ in range(args.init_chain_steps):
                    v_chain, h_chain = model.gibbs_sweep(
                        v_chain, h_chain, n_units=args.gibbs_units,
                        generator=g)
        print(f"  chain pixel activity after burn-in: "
              f"{float(v_chain.mean()):.4f} against {data_activity:.4f} "
              f"in the data")

    hist = {"train_term": [], "val_term": [], "gap": [], "log_Z": [],
            "val_ll": [], "val_mse": [], "w_absmean": [], "chain_activity": [],
            "lr": [], "epoch_time": []}
    best_val, best_epoch, best_state, bad = -np.inf, 0, None, 0
    stopped_early = False
    t_start = time.time()

    for epoch in range(1, args.max_epochs + 1):
        if args.lr_decay != 1.0 and epoch > 1 and \
                (epoch - 1) % args.lr_decay_every == 0:
            for grp in opt.param_groups:
                grp["lr"] *= args.lr_decay
        hist["lr"].append(opt.param_groups[0]["lr"])

        model.train()
        t0 = time.time()
        for x, _ in train_loader:
            x = x.to(device)

            if args.no_persistent:
                v_neg = x.clone()
                h_neg = None
            else:
                v_neg, h_neg = v_chain, h_chain

            if isinstance(model, RBM):
                for _ in range(args.cd_k):
                    v_neg = model.gibbs(v_neg, k=1)
                loss = model.cd_loss(x, v_neg.detach())
            else:
                if h_neg is None:
                    h_neg = torch.bernoulli(model.mean_field(v_neg),
                                            generator=g)
                for _ in range(args.cd_k):
                    v_neg, h_neg = model.gibbs_sweep(
                        v_neg, h_neg, n_units=args.gibbs_units, generator=g)
                loss = model.cd_loss(x, v_neg.detach(), h_neg.detach(),
                                     mf_iter=args.mf_iter)

            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip_grad)
            opt.step()

            if not args.no_persistent:
                v_chain = v_neg.detach()
                h_chain = h_neg.detach() if h_neg is not None else None

        model.eval()
        # -F(v) for the RBM, the mean-field bound for the BM. log Z is the same
        # constant for every image at a given epoch, so the train/val gap in
        # this term already equals the train/val gap in log p(v).
        term_tr = per_example_term(model, x_train[:args.term_subset], device,
                                   mf_iter=args.mf_iter)
        term_va = per_example_term(model, data["x_val"], device,
                                   mf_iter=args.mf_iter)
        mtr, mva = float(term_tr.mean()), float(term_va.mean())
        val_mse = evaluate_reconstruction(model, data["x_val"], device)["mse_prob"]
        dt = time.time() - t0

        # The selection criterion is the validation log-likelihood itself:
        #     log p(v) = -F(v) - log Z
        # which needs an AIS run at the current parameters.
        val_ll, log_Z = None, None
        if epoch % ais_every == 0 or epoch == args.max_epochs:
            r = ais_log_Z(model, bias0, n_chains=args.ais_chains_train,
                          n_betas=args.ais_betas_train,
                          schedule=args.ais_schedule, seed=args.seed,
                          base_rate_type=args.base_rate_type,
                          device=device, verbose=False)
            log_Z = r["log_Z"]
            val_ll = mva - log_Z
            # Z is a sum of positive terms, so log Z >= max_v (-F(v)).
            floor = float(term_va.max())
            if log_Z < floor:
                print(f"  [warn] epoch {epoch}: log Z {log_Z:.1f} < "
                      f"max -F(val) {floor:.1f}; AIS has not converged, so "
                      f"this val LL is too high. Raise --ais-betas-train.")

        chain_activity = float(v_chain.mean())
        hist["chain_activity"].append(chain_activity)
        hist["w_absmean"].append(float(model.W.detach().abs().mean()))
        if epoch % args.print_every == 0 and abs(
                chain_activity - data_activity) > 0.25:
            print(f"  [warn] epoch {epoch}: the persistent chain sits at "
                  f"{chain_activity:.3f} mean pixel activity against "
                  f"{data_activity:.3f} in the data; it has stopped mixing "
                  f"and the weights will diverge.")
        hist["train_term"].append(mtr)
        hist["val_term"].append(mva)
        hist["gap"].append(mtr - mva)
        hist["log_Z"].append(log_Z)
        hist["val_ll"].append(val_ll)
        hist["val_mse"].append(val_mse)
        hist["epoch_time"].append(dt)

        if val_ll is not None:
            if val_ll > best_val + 1e-4:
                best_val, best_epoch, bad = val_ll, epoch, 0
                best_state = {k: v.detach().clone()
                              for k, v in model.state_dict().items()}
            else:
                bad += 1

        if epoch % args.print_every == 0 or epoch == 1:
            line = (f"epoch {epoch:3d}  -F(train) {mtr:9.2f}  "
                    f"-F(val) {mva:9.2f}  gap {mtr - mva:7.2f}  "
                    f"|W| {hist['w_absmean'][-1]:.4f}  "
                    f"chain {chain_activity:.3f}  "
                    f"recon MSE {val_mse:.4f}")
            if val_ll is not None:
                line += f"  log Z {log_Z:9.2f}  val LL {val_ll:9.2f}"
            elif hist["val_ll"]:
                last = [v for v in hist["val_ll"] if v is not None]
                if last:
                    line += f"  (last val LL {last[-1]:9.2f})"
            print(line + f"  ({dt:.1f}s)")

        if bad >= patience:
            stopped_early = True
            print(f"early stopping at epoch {epoch} (best {best_epoch})")
            break

    total_time = time.time() - t_start
    if best_state is None:
        raise RuntimeError("no epoch was ever scored; lower --ais-every")
    model.load_state_dict(best_state)
    model.eval()

    # ---------------- log Z ---------------- #
    ais = None
    if not args.skip_ais:
        print("\nestimating log Z by AIS "
              f"({args.ais_repeats} runs x {args.ais_chains} chains x "
              f"{args.ais_betas} betas, {args.ais_schedule} schedule)")
        ais = ais_repeated(model, bias0, n_repeats=args.ais_repeats,
                           n_chains=args.ais_chains, n_betas=args.ais_betas,
                           schedule=args.ais_schedule, device=device,
                           base_rate_type=args.base_rate_type,
                           n_sweeps=args.ais_sweeps,
                           gibbs_units=0, seed=args.seed, verbose=False)
        print(f"  log Z = {ais['log_Z']:.3f}")
        print(f"    across-run std        {ais['across_run_std']:.3f}")
        print(f"    within-run SE (Eq 36) {ais['within_run_sem']:.3f}")
        print(f"    within-run SE (boot)  "
              f"{ais['within_run_sem_bootstrap']:.3f}")
        print(f"    min ESS               {ais['min_ess']:.1f}"
              f"/{ais['n_chains']}")
        if ais["min_ess"] <= 0.1 * ais["n_chains"]:
            print("    the analytic SE only reflects the weights that were "
                  "drawn, so it understates the error at this ESS")

    # ---------------- likelihood ---------------- #
    term_test = per_example_term(model, x_test, device, mf_iter=args.mf_iter)
    kind = ("exact free energy" if isinstance(model, RBM)
            else "mean-field lower bound")
    # Z is a sum of positive terms, so it is at least as large as any single
    # one: log Z >= max_v (-F(v)). Violating this means the estimate is too
    # low, which inflates the likelihood.
    sanity = {}
    if ais is not None:
        floor = float(term_test.max())
        sanity["log_Z_floor"] = floor
        sanity["log_Z_above_floor"] = bool(ais["log_Z"] >= floor)
        sanity["ll_upper_bound"] = float(term_test.mean()) - floor
        sanity["min_ess"] = ais["min_ess"]
        sanity["ess_healthy"] = bool(ais["min_ess"] > 0.1 * ais["n_chains"])

        if ais["min_ess"] <= 0.1 * ais["n_chains"]:
            print(f"\n  [WARNING] min ESS {ais['min_ess']:.1f} of "
                  f"{ais['n_chains']} chains: the estimate rests on a handful "
                  f"of chains and is not usable.")
        if ais["log_Z"] < floor:
            print(f"\n  [WARNING] log Z = {ais['log_Z']:.3f} is below "
                  f"max(-F(v)) = {floor:.3f} over the test set.")
            print( "            Z is at least as large as any single term, so "
                   "this estimate is too low.")
            print(f"            A valid upper bound on the test likelihood is "
                  f"{sanity['ll_upper_bound']:.3f} nats,")
            print( "            obtained by substituting the floor for log Z.")
            print( "            Raise --ais-betas, or shrink the weights with "
                   "--weight-decay, before quoting a likelihood.")

    term_train = per_example_term(model, x_train[:args.term_subset], device,
                                   mf_iter=args.mf_iter)
    ll = None
    if ais is not None:
        ll = log_likelihood(term_test, ais["log_Z"])
        ll_train = log_likelihood(term_train, ais["log_Z"])
        n_pos = int((term_test - ais["log_Z"] > 0).sum())
        sanity["n_positive_log_prob"] = n_pos
        if n_pos:
            print(f"\n  [WARNING] {n_pos} test images have log p(v) > 0, "
                  f"which is impossible for a probability.")

        label = "estimated" if isinstance(model, RBM) else "bounded + estimated"
        print("\n" + "=" * 62)
        print("log p(v) = -F(v) - log Z")
        print("-" * 62)
        if isinstance(model, BM):
            ne, ent = model.energy_entropy(x_test[:args.term_subset].to(device),
                                           n_iter=args.mf_iter)
            print(f"  mean energy E(v,h) {-float(ne.mean()):+12.3f}"
                  f"   (under the mean-field q)")
            print(f"  mean entropy H(q)  {float(ent.mean()):+12.3f}")
            print(f"  {'':<18} {'-' * 12}")
        print(f"  mean -F(v), train   {float(term_train.mean()):+12.3f}"
              f"   ({kind})")
        print(f"  mean -F(v), test    {float(term_test.mean()):+12.3f}")
        print(f"  log Z               {ais['log_Z']:+12.3f}"
              f"   (AIS, across-run std {ais['across_run_std']:.3f})")
        print("-" * 62)
        print(f"  train log-likelihood{ll_train['mean']:+12.3f} nats")
        print(f"  TEST log-likelihood {ll['mean']:+12.3f} nats"
              f"   (sem {ll['sem']:.3f})  [{label}]")
        print(f"  train - test gap    {ll_train['mean'] - ll['mean']:+12.3f}"
              f"   (log Z cancels, so this needs no AIS)")
        print("=" * 62)
        print("  AIS is biased low for log Z, so the likelihood is biased high.")

    comp = {}
    n_comp = args.completion_n if args.completion_n > 0 else x_test.shape[0]
    for half in ("left", "bottom"):
        comp[half] = evaluate_completion(
            model, x_test[:n_comp], half, device,
            n_chains=args.gibbs_chains, burn_in=args.gibbs_burnin,
            n_collect=args.gibbs_collect, gibbs_units=args.gibbs_units,
            seed=args.seed)
        print(f"completion, hide {half:<7} {comp[half]['err_rate']*100:5.2f}% "
              f"wrong   MSE(prob) {comp[half]['mse_prob']:.4f}")

    rec = evaluate_reconstruction(model, x_test, device)
    print(f"reconstruction          {rec['err_rate']*100:5.2f}% wrong   "
          f"MSE(prob) {rec['mse_prob']:.4f}")

    norms = model.lateral_norms() if isinstance(model, BM) else None
    if norms:
        print("\nweight norms")
        for k, v in norms.items():
            print(f"  {k:<14}{v:12.5f}")

    # ---------------- figures ---------------- #
    stem = f"{args.outdir}/{args.dataset}_{tag}"

    plt.figure(figsize=(6, 4))
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(hist["train_term"], label="train")
    ax[0].plot(hist["val_term"], label="validation")
    ax[0].set_xlabel("Epoch"); ax[0].set_ylabel("mean -F(v) (nats)")
    ax[0].set_title("Unnormalized log-probability\n(log Z not subtracted)")
    ax[0].legend(fontsize=8)

    pts = [(i, v) for i, v in enumerate(hist["val_ll"]) if v is not None]
    if pts:
        ax[1].plot([i for i, _ in pts], [v for _, v in pts], "o-",
                   label="validation log p(v)")
    ax[1].axvline(best_epoch - 1, ls="--", c="k", lw=0.8,
                  label=f"selected epoch ({best_epoch})")
    ax[1].set_xlabel("Epoch"); ax[1].set_ylabel("log-likelihood (nats)")
    ax[1].set_title("Validation log-likelihood\n= -F(v) - log Z, AIS")
    ax[1].legend(fontsize=8)
    fig.suptitle(f"{args.model.upper()} training ({args.dataset})")
    plt.tight_layout()
    plt.savefig(f"{stem}_ll_curve.png", dpi=160); plt.close()

    gkw = dict(n_chains=args.gibbs_chains, burn_in=args.gibbs_burnin,
               n_collect=args.gibbs_collect, gibbs_units=args.gibbs_units,
               seed=args.seed)

    def completion_fig(xb, path, half="left"):
        mask = half_image_mask(xb.shape[0], half=half, device=device)
        probs = conditional_marginals(model, xb, mask, device, **gkw)
        hard = torch.where(mask > 0, xb, (probs > 0.5).float())
        show_grid([xb.cpu(), (xb * mask).cpu(), probs.cpu(), hard.cpu()],
                  ["Original", "Observed", "Gibbs marginal", "Thresholded"],
                  path)

    def reconstruction_fig(xb, path):
        show_grid([xb.cpu(), model.reconstruct(xb, hard=False).cpu(),
                   model.reconstruct(xb, hard=True).cpu()],
                  ["Original", "Probabilities", "Thresholded"], path)

    first10 = x_test[:10].to(device)
    y_test = data["y_test"]
    per_class = [int((y_test == c).nonzero()[0]) for c in range(10)]
    classwise = x_test[per_class].to(device)

    completion_fig(first10, f"{stem}_completion.png", half="left")
    completion_fig(classwise, f"{stem}_completion_classwise.png", half="left")
    completion_fig(first10, f"{stem}_completion_bottom.png", half="bottom")
    reconstruction_fig(first10, f"{stem}_reconstruction.png")
    reconstruction_fig(classwise, f"{stem}_reconstruction_classwise.png")

    try:
        samples = model_samples(model, 10, device, n_steps=args.sample_steps,
                                gibbs_units=args.gibbs_units, seed=args.seed)
        show_grid([samples.cpu()], ["Gibbs samples"], f"{stem}_samples.png")
    except Exception:
        print("[warn] sample figure failed; the numbers above are unaffected:")
        traceback.print_exc()

    # ---------------- summary ---------------- #
    summary = {
        "config": {
            "model": args.model, "dataset": args.dataset,
            "n_hidden": args.hidden,
            "lateral": args.lateral if args.model == "bm" else None,
            "batch_size": args.batch_size, "learning_rate": lr,
            "weight_decay": args.weight_decay,
            "optimizer": args.optimizer, "momentum": args.momentum,
            "data_pixel_activity": data_activity,
            "grad_clip_norm": args.clip_grad,
            "cd_k": args.cd_k, "persistent": not args.no_persistent,
            "pcd_chains": args.pcd_chains, "mf_iter": args.mf_iter,
            "gibbs_units_training": args.gibbs_units,
            "init_chain_steps": args.init_chain_steps,
            "lr_decay": args.lr_decay,
            "lr_decay_every": args.lr_decay_every,
            "base_rate_type": args.base_rate_type,
            "ais_sweeps": args.ais_sweeps,
            "ais_every": ais_every,
            "ais_chains_train": args.ais_chains_train,
            "ais_betas_train": args.ais_betas_train,
            "max_epochs": args.max_epochs, "patience": patience,
            "seed": args.seed,
            "binarize_threshold": data.get("binarize_threshold"),
            "device": device, "torch_version": torch.__version__,
            "python_version": platform.python_version(),
        },
        "structure": {"n_parameters": model.n_parameters()},
        "optimization": {
            "epochs_run": len(hist["train_term"]),
            "selected_epoch": best_epoch,
            "early_stopping_triggered": stopped_early,
            "selection_criterion": (
                f"validation log-likelihood, -F(v) - log Z, evaluated every "
                f"{ais_every} epoch(s) with {args.ais_chains_train} chains x "
                f"{args.ais_betas_train} betas"),
            "selection_score": best_val,
            "mean_epoch_seconds": float(np.mean(hist["epoch_time"])),
            "total_training_minutes": total_time / 60,
        },
        "log_Z_ais": ais,
        "log_Z_sanity": sanity,
        "per_example_term": {
            "kind": kind,
            "test": summarize(term_test),
            "train": summarize(term_train),
        },
        "test_log_likelihood_nats": ll,
        "likelihood_status": (
            "exact per-example term, AIS log Z" if isinstance(model, RBM)
            else "mean-field lower bound on the per-example term, AIS log Z"),
        "likelihood_caveat": (
            "AIS under-estimates log Z in expectation, so this value is "
            "biased upward."),
        "completion": comp,
        "reconstruction": rec,
        "weight_norms": norms,
        "history": hist,
    }
    with open(f"{stem}_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    torch.save(model.state_dict(), f"{stem}.pt")
    print(f"\nsaved to {args.outdir}/")


if __name__ == "__main__":
    main()
