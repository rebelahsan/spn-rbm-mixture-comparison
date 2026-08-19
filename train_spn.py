"""
Train and evaluate the SPN on binarized Fashion-MNIST / MNIST.

Optimization: the run trains for a fixed number of epochs (300 by default) and
keeps the parameters from the epoch with the highest validation
log-likelihood. With the default patience equal to max-epochs the patience
counter never fires, so this is model selection on validation rather than
early stopping; the summary records `early_stopping_triggered` either way.
Pass a smaller --patience for genuine early stopping. Gradient clipping at
norm 10 is applied and recorded in the summary.

Outputs:
  - training / validation log-likelihood curves
  - selected epoch, parameter count (raw and free), timing
  - exact test log-likelihood in nats, with standard error over test images
  - completion and reconstruction error under BOTH predictors:
      * thresholded, whose 0-1 MSE equals the pixel error rate
      * probability-valued, which is the number to compare against models
        that emit activation probabilities (RBM, DBN, BM)
  - the number of leaf regions left with no evidence under the mask, which is
    what makes completion errors incomparable across region graphs
  - image completion figures, including one example per class

Usage:
    python train_spn.py --dataset fashion
    python train_spn.py --dataset mnist --region-graph random
"""

import argparse
import json
import math
import os
import platform
import time
import traceback

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from fmnist_data import (load_binarized, make_loaders, half_image_mask,
                         set_all_seeds)
from spn import SPN


# --------------------------------------------------------------------------- #
# evaluation
# --------------------------------------------------------------------------- #

def summarize(values):
    """Mean, std and standard error of a 1-D tensor, as plain floats."""
    v = values.double()
    n = v.numel()
    mean = v.mean().item()
    std = v.std(unbiased=True).item() if n > 1 else 0.0
    return {"mean": mean, "std": std, "sem": std / math.sqrt(n) if n else 0.0,
            "n": int(n)}


def evaluate_ll(model, loader, device):
    """
    Exact per-image log-likelihood in nats.

    Returns mean, standard deviation and standard error over the images in the
    loader.
    """
    model.eval()
    parts = []
    with torch.no_grad():
        for x, _ in loader:
            parts.append(model.log_prob(x.to(device)).detach().cpu())
    return summarize(torch.cat(parts))


def evaluate_completion(model, x, half, device, batch=200, method="marginal"):
    """
    Error over the predicted pixels only.

    method='marginal'  exact conditional marginals. Reported two ways:
                         err_rate  marginal thresholded at 0.5, optimal for a
                                   pixel-accuracy metric; on binary data this
                                   equals the 0-1 MSE of that predictor.
                         mse_prob  the untruncated marginal, which is the
                                   MSE-optimal predictor and the correct
                                   number to place beside models that output
                                   probabilities.
    method='mpe'       max-product. Optimizes the joint probability of the
                       completion, a different objective, so it is expected to
                       score worse per pixel. No probability-valued variant.

    The 255-squared scale is not reported: published values on that scale are
    computed on grayscale data where errors are graded rather than
    all-or-nothing, so the two are not comparable.
    """
    model.eval()
    errs_hard, errs_prob = [], []

    for i in range(0, x.shape[0], batch):
        xb = x[i:i + batch].to(device)
        mask = half_image_mask(xb.shape[0], half=half, device=device)
        hidden = (mask == 0)

        if method == "marginal":
            probs = model.marginal_complete(xb, mask, return_probs=True)
            hard = torch.where(mask > 0, xb, (probs > 0.5).float())
            errs_prob.append(((probs - xb)[hidden] ** 2).detach().cpu())
        elif method == "mpe":
            hard = model.mpe_complete(xb, mask)
        else:
            raise ValueError(f"unknown method: {method}")

        errs_hard.append(((hard - xb)[hidden] ** 2).detach().cpu())

    out = {"err_rate": torch.cat(errs_hard).mean().item(),
           "n_images": int(x.shape[0]), "method": method}
    if errs_prob:
        out["mse_prob"] = torch.cat(errs_prob).mean().item()
    return out


def evaluate_reconstruction(model, x, device, batch=200):
    """
    One-step reconstruction error over all pixels.

    Reconstruction observes every pixel and completion hides half the image, so
    reconstruction error is lower for that reason alone. The two must not share
    a column in a results table.
    """
    model.eval()
    errs_hard, errs_prob = [], []
    for i in range(0, x.shape[0], batch):
        xb = x[i:i + batch].to(device)
        rec_h = model.reconstruct(xb, hard=True)
        rec_p = model.reconstruct(xb, hard=False)
        errs_hard.append(((rec_h - xb) ** 2).mean(1).detach().cpu())
        errs_prob.append(((rec_p - xb) ** 2).mean(1).detach().cpu())
    return {"err_rate": torch.cat(errs_hard).mean().item(),
            "mse_prob": torch.cat(errs_prob).mean().item(),
            "n_images": int(x.shape[0])}


def blind_region_report(model, half, device):
    """How many leaf regions receive no observed pixel under the mask."""
    mask = half_image_mask(1, half=half, device=device)
    count = int(model.count_blind_regions(mask)[0])
    return {"blind_regions": count, "total_regions": model.R * model.L,
            "half": half}


# --------------------------------------------------------------------------- #
# figures
# --------------------------------------------------------------------------- #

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


def completion_figure(model, x, half, path, device, n=10):
    xb = x[:n].to(device)
    mask = half_image_mask(n, half=half, device=device)
    probs = model.marginal_complete(xb, mask, return_probs=True)
    hard = torch.where(mask > 0, xb, (probs > 0.5).float())
    show_grid([xb.detach().cpu(), (xb * mask).detach().cpu(),
               probs.detach().cpu(), hard.detach().cpu()],
              ["Original", "Observed", "Marginal p", "Thresholded"], path)


def classwise_figure(model, x, y, half, path, device):
    idx = [int((y == c).nonzero()[0]) for c in range(10)]
    xb = x[idx].to(device)
    mask = half_image_mask(10, half=half, device=device)
    comp = model.mpe_complete(xb, mask)
    show_grid([xb.detach().cpu(), (xb * mask).detach().cpu(),
               comp.detach().cpu()],
              ["Original", "Observed", "Max-product"], path)


def reconstruction_figure(model, x, path, device, n=10):
    xb = x[:n].to(device)
    show_grid([xb.detach().cpu(),
               model.reconstruct(xb, hard=False).detach().cpu(),
               model.reconstruct(xb, hard=True).detach().cpu()],
              ["Original", "Probabilities", "Thresholded"], path)


def reconstruction_classwise(model, x, y, path, device):
    idx = [int((y == c).nonzero()[0]) for c in range(10)]
    xb = x[idx].to(device)
    show_grid([xb.detach().cpu(), model.reconstruct(xb, hard=True).detach().cpu()],
              ["Original", "SPN reconstruction"], path)


# --------------------------------------------------------------------------- #

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="fashion", choices=["fashion", "mnist"])
    ap.add_argument("--replicas", type=int, default=20)
    ap.add_argument("--components", type=int, default=12)
    ap.add_argument("--leaf-regions", type=int, default=16)
    ap.add_argument("--region-graph", default="spatial",
                    choices=["spatial", "random"])
    ap.add_argument("--no-spatial-offset", action="store_true",
                    help="strict contiguous rectangles, no cyclic roll")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--clip-grad", type=float, default=10.0)
    ap.add_argument("--max-epochs", type=int, default=300)
    ap.add_argument("--patience", type=int, default=None,
                    help="epochs without validation improvement before "
                         "stopping; defaults to max-epochs, which disables "
                         "early stopping and leaves pure model selection")
    ap.add_argument("--half", default="left", choices=["left", "bottom"],
                    help="the half that is HIDDEN and must be predicted")
    ap.add_argument("--completion-n", type=int, default=0,
                    help="test images used for completion metrics; 0 means "
                         "the whole test set. The full set costs four "
                         "gradient-based passes, so set e.g. 2000 while "
                         "iterating and 0 for the final numbers.")
    ap.add_argument("--eval-batch", type=int, default=200)
    ap.add_argument("--seed", type=int, default=400)
    ap.add_argument("--root", default="./datasets")
    ap.add_argument("--outdir", default="results_spn")
    args = ap.parse_args()

    patience = args.patience if args.patience is not None else args.max_epochs

    os.makedirs(args.outdir, exist_ok=True)
    set_all_seeds(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {device}   torch {torch.__version__}")

    data = load_binarized(args.dataset, root=args.root)
    train_loader, val_loader, test_loader = make_loaders(data, args.batch_size)

    model = SPN(n_vars=784, n_replicas=args.replicas,
                n_components=args.components,
                n_leaf_regions=args.leaf_regions,
                region_graph=args.region_graph,
                spatial_offset=not args.no_spatial_offset,
                seed=args.seed).to(device)
    print(model.describe())

    if args.region_graph == "spatial":
        n_wrap, n_tot = model.count_wrapping_regions()
        print(f"  regions that wrap the border: {n_wrap} of {n_tot}"
              f"{'  (none: strict rectangles)' if n_wrap == 0 else ''}")
    else:
        n_wrap, n_tot = 0, model.R * model.L

    opt = torch.optim.Adam(model.parameters(), lr=args.lr)

    hist = {"train_ll": [], "val_ll": [], "epoch_time": []}
    best_val, best_epoch, best_state, bad = -np.inf, 0, None, 0
    stopped_early = False
    t_start = time.time()

    for epoch in range(1, args.max_epochs + 1):
        model.train()
        t0 = time.time()
        run, n = 0.0, 0
        for x, _ in train_loader:
            x = x.to(device)
            ll = model.log_prob(x).mean()
            loss = -ll                       # maximize log-likelihood
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip_grad)
            opt.step()
            run += ll.item() * x.shape[0]
            n += x.shape[0]

        train_ll = run / n
        val_ll = evaluate_ll(model, val_loader, device)["mean"]
        dt = time.time() - t0

        hist["train_ll"].append(train_ll)
        hist["val_ll"].append(val_ll)
        hist["epoch_time"].append(dt)

        if val_ll > best_val + 1e-4:
            best_val, best_epoch, bad = val_ll, epoch, 0
            best_state = {k: v.detach().clone()
                          for k, v in model.state_dict().items()}
        else:
            bad += 1

        if epoch % 5 == 0 or epoch == 1:
            print(f"epoch {epoch:3d}  train LL {train_ll:9.3f}  "
                  f"val LL {val_ll:9.3f}  ({dt:.1f}s)")

        if bad >= patience:
            stopped_early = True
            print(f"early stopping at epoch {epoch} "
                  f"(best epoch {best_epoch}, patience {patience})")
            break

    total_time = time.time() - t_start
    model.load_state_dict(best_state)

    # ---------------- evaluation ---------------- #
    x_test = data["x_test"]
    n_comp = args.completion_n if args.completion_n > 0 else x_test.shape[0]
    x_comp = x_test[:n_comp]

    test_ll = evaluate_ll(model, test_loader, device)

    comp = {}
    for half in ("left", "bottom"):
        for method in ("marginal", "mpe"):
            comp[f"{half}_{method}"] = evaluate_completion(
                model, x_comp, half, device, batch=args.eval_batch,
                method=method)
        comp[f"{half}_blind"] = blind_region_report(model, half, device)

    rec = evaluate_reconstruction(model, x_test, device, batch=args.eval_batch)

    print("\n" + "=" * 68)
    print(f"dataset                 {args.dataset}")
    graph_note = args.region_graph
    if args.region_graph == "spatial":
        graph_note += ", cyclic offset" if not args.no_spatial_offset else ", no offset"
    print(f"region graph            {graph_note}")
    print(f"parameters (raw)        {model.n_parameters():,}")
    print(f"parameters (free)       {model.n_free_parameters():,}")
    print(f"depth (sum/prod layers) {model.count_nodes()['depth_layers']}")
    print(f"epochs run              {len(hist['train_ll'])} of {args.max_epochs}")
    print(f"patience                {patience}")
    print(f"early stopping fired    {stopped_early}"
          f"{'' if stopped_early else '   <- this is model selection, not early stopping'}")
    print(f"selected epoch          {best_epoch}")
    print(f"minibatches/epoch       {len(train_loader)}")
    print(f"parameter updates       {len(train_loader) * len(hist['train_ll']):,}")
    print(f"mean epoch time         {np.mean(hist['epoch_time']):.2f}s")
    print(f"total training time     {total_time / 60:.1f} min")
    print(f"test log-likelihood     {test_ll['mean']:.3f} nats  "
          f"(sem {test_ll['sem']:.3f}, n={test_ll['n']})  exact")
    print(f"\ncompletion, {n_comp} test images")
    for half in ("left", "bottom"):
        m = comp[f"{half}_marginal"]
        p = comp[f"{half}_mpe"]
        b = comp[f"{half}_blind"]
        print(f"  hide {half:<7} exact marginals   "
              f"{m['err_rate']*100:5.2f}% wrong   "
              f"MSE(prob) {m['mse_prob']:.4f}")
        print(f"  {'':<12} max-product       {p['err_rate']*100:5.2f}% wrong")
        print(f"  {'':<12} leaf regions with no evidence: "
              f"{b['blind_regions']} of {b['total_regions']}")
    print(f"\nreconstruction (all pixels observed, an easier task)")
    print(f"  thresholded             {rec['err_rate']*100:5.2f}% wrong")
    print(f"  probabilities           MSE {rec['mse_prob']:.4f}")
    print("=" * 68)

    # ---------------- figures ---------------- #
    stem = f"{args.outdir}/{args.dataset}_{args.region_graph}"

    plt.figure(figsize=(6, 4))
    plt.plot(hist["train_ll"], label="Train log-likelihood")
    plt.plot(hist["val_ll"], label="Validation log-likelihood")
    plt.axvline(best_epoch - 1, ls="--", c="k", lw=0.8,
                label=f"selected epoch ({best_epoch})")
    plt.xlabel("Epoch"); plt.ylabel("Log-likelihood (nats)")
    plt.title(f"SPN log-likelihood evolution ({args.dataset})")
    plt.legend(fontsize=8); plt.tight_layout()
    plt.savefig(f"{stem}_ll_curve.png", dpi=160)
    plt.close()

    completion_figure(model, x_test, args.half, f"{stem}_completion.png", device)
    classwise_figure(model, x_test, data["y_test"], args.half,
                     f"{stem}_completion_classwise.png", device)
    reconstruction_figure(model, x_test, f"{stem}_reconstruction.png", device)
    reconstruction_classwise(model, x_test, data["y_test"],
                             f"{stem}_reconstruction_classwise.png", device)

    # ---------------- summary ---------------- #
    summary = {
        "config": {
            "dataset": args.dataset,
            "region_graph": args.region_graph,
            "spatial_offset": not args.no_spatial_offset,
            "replicas": args.replicas,
            "components": args.components,
            "leaf_regions": args.leaf_regions,
            "batch_size": args.batch_size,
            "learning_rate": args.lr,
            "optimizer": "Adam",
            "grad_clip_norm": args.clip_grad,
            "max_epochs": args.max_epochs,
            "patience": patience,
            "seed": args.seed,
            "binarize_threshold": data.get("binarize_threshold"),
            "device": device,
            "torch_version": torch.__version__,
            "python_version": platform.python_version(),
        },
        "structure": {
            "n_parameters_raw": model.n_parameters(),
            "n_parameters_free": model.n_free_parameters(),
            "wrapping_regions": n_wrap,
            "total_regions": n_tot,
            **model.count_nodes(),
        },
        "optimization": {
            "epochs_run": len(hist["train_ll"]),
            "selected_epoch": best_epoch,
            "early_stopping_triggered": stopped_early,
            "selection_criterion": "highest validation log-likelihood",
            "minibatches_per_epoch": len(train_loader),
            "parameter_updates": len(train_loader) * len(hist["train_ll"]),
            "mean_epoch_seconds": float(np.mean(hist["epoch_time"])),
            "total_training_minutes": total_time / 60,
        },
        "test_log_likelihood_nats": test_ll,
        "val_log_likelihood_nats": best_val,
        "completion": comp,
        "reconstruction": rec,
        "history": hist,
    }
    with open(f"{stem}_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    torch.save(model.state_dict(), f"{stem}_spn.pt")
    print(f"\nsaved to {args.outdir}/")

    # Optional figure, generated last so a failure here cannot lose the
    # results above.
    try:
        with torch.no_grad():
            samples = model.sample(10)
        show_grid([samples.cpu()], ["SPN samples"], f"{stem}_samples.png")
    except Exception:
        print("[warn] sample figure failed; results above are unaffected:")
        traceback.print_exc()


if __name__ == "__main__":
    main()
