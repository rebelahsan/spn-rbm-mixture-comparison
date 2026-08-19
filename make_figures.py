"""
Regenerate figures from a saved checkpoint, without retraining.

Useful when the training run has already finished and only the figures or a
subset of the metrics are needed.

The model is rebuilt from the command-line hyperparameters and then loaded from
the checkpoint. The variable permutations are stored in the state dict as a
buffer, so the region graph is restored from the checkpoint rather than
regenerated; a mismatch in replicas, components or leaf regions raises a shape
error rather than silently producing a differently-wired network.

Usage:
    python make_figures.py --dataset fashion
    python make_figures.py --dataset fashion --metrics
    python make_figures.py --checkpoint results_spn/fashion_spatial_spn.pt
"""

import argparse
import json
import os
import traceback

import torch
import matplotlib
matplotlib.use("Agg")

from fmnist_data import load_binarized, set_all_seeds
from spn import SPN
from train_spn import (show_grid, completion_figure, classwise_figure,
                       reconstruction_figure, reconstruction_classwise,
                       evaluate_completion, evaluate_reconstruction,
                       blind_region_report)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="fashion", choices=["fashion", "mnist"])
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--replicas", type=int, default=20)
    ap.add_argument("--components", type=int, default=12)
    ap.add_argument("--leaf-regions", type=int, default=16)
    ap.add_argument("--region-graph", default="spatial",
                    choices=["spatial", "random"])
    ap.add_argument("--no-spatial-offset", action="store_true")
    ap.add_argument("--half", default="left", choices=["left", "bottom"],
                    help="the half that is HIDDEN and must be predicted")
    ap.add_argument("--completion-n", type=int, default=0,
                    help="0 means the whole test set")
    ap.add_argument("--eval-batch", type=int, default=200)
    ap.add_argument("--seed", type=int, default=400)
    ap.add_argument("--root", default="./datasets")
    ap.add_argument("--outdir", default="results_spn")
    ap.add_argument("--metrics", action="store_true",
                    help="also recompute completion and reconstruction error")
    args = ap.parse_args()

    ckpt = args.checkpoint or \
        f"{args.outdir}/{args.dataset}_{args.region_graph}_spn.pt"
    if not os.path.exists(ckpt):
        alt = f"{args.outdir}/{args.dataset}_spn.pt"
        if os.path.exists(alt):
            ckpt = alt
        else:
            present = (sorted(os.listdir(args.outdir))
                       if os.path.isdir(args.outdir) else "directory missing")
            raise SystemExit(f"checkpoint not found: {ckpt}\n"
                             f"files present in {args.outdir}: {present}")

    set_all_seeds(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {device}")
    print(f"checkpoint: {ckpt}")

    data = load_binarized(args.dataset, root=args.root)
    x_test, y_test = data["x_test"], data["y_test"]

    model = SPN(n_vars=784, n_replicas=args.replicas,
                n_components=args.components,
                n_leaf_regions=args.leaf_regions,
                region_graph=args.region_graph,
                spatial_offset=not args.no_spatial_offset,
                seed=args.seed).to(device)
    model.load_state_dict(torch.load(ckpt, map_location=device))
    model.eval()
    print(model.describe())
    if args.region_graph == "spatial":
        n_wrap, n_tot = model.count_wrapping_regions()
        print(f"  regions that wrap the border: {n_wrap} of {n_tot}")

    stem = f"{args.outdir}/{args.dataset}_{args.region_graph}"

    completion_figure(model, x_test, args.half, f"{stem}_completion.png", device)
    classwise_figure(model, x_test, y_test, args.half,
                     f"{stem}_completion_classwise.png", device)
    reconstruction_figure(model, x_test, f"{stem}_reconstruction.png", device)
    reconstruction_classwise(model, x_test, y_test,
                             f"{stem}_reconstruction_classwise.png", device)

    try:
        with torch.no_grad():
            samples = model.sample(10)
        show_grid([samples.cpu()], ["SPN samples"], f"{stem}_samples.png")
    except Exception:
        print("[warn] sample figure failed:")
        traceback.print_exc()

    if args.metrics:
        n_comp = (args.completion_n if args.completion_n > 0
                  else x_test.shape[0])
        x_comp = x_test[:n_comp]
        metrics = {"completion_n_images": n_comp}

        for half in ("left", "bottom"):
            marg = evaluate_completion(model, x_comp, half, device,
                                       batch=args.eval_batch, method="marginal")
            mpe = evaluate_completion(model, x_comp, half, device,
                                      batch=args.eval_batch, method="mpe")
            blind = blind_region_report(model, half, device)
            metrics[half] = {"marginal": marg, "mpe": mpe, "blind": blind}
            print(f"\nhide {half}:")
            print(f"  exact marginals  {marg['err_rate']*100:5.2f}% wrong   "
                  f"MSE(prob) {marg['mse_prob']:.4f}")
            print(f"  max-product      {mpe['err_rate']*100:5.2f}% wrong")
            print(f"  leaf regions with no evidence: "
                  f"{blind['blind_regions']} of {blind['total_regions']}")

        rec = evaluate_reconstruction(model, x_test, device,
                                      batch=args.eval_batch)
        metrics["reconstruction"] = rec
        print(f"\nreconstruction (easier task, all pixels observed)")
        print(f"  thresholded      {rec['err_rate']*100:5.2f}% wrong")
        print(f"  probabilities    MSE {rec['mse_prob']:.4f}")

        path = f"{stem}_metrics.json"
        with open(path, "w") as f:
            json.dump(metrics, f, indent=2)
        print(f"\nmetrics written to {path}")

    print(f"\nfigures written to {args.outdir}/")
    for f in sorted(os.listdir(args.outdir)):
        if f.startswith(f"{args.dataset}_{args.region_graph}") and f.endswith(".png"):
            print(f"  {f}")


if __name__ == "__main__":
    main()
