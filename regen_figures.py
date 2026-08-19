"""
Regenerate the completion figures at publication resolution.

Loads a saved checkpoint and redraws the figure; no retraining. Two changes
against the version produced during training:

  - saved at 300 dpi on a larger canvas, so both dimensions exceed 1000 pixels
  - imshow uses nearest-neighbour interpolation, since the underlying data is
    28 x 28 binary and any smoothing becomes visible once the figure is enlarged

Usage:

  python regen_figures.py --model rbm --checkpoint PATH_TO.pt --hidden 900
  python regen_figures.py --model spn --checkpoint PATH_TO.pt

The output filename is the checkpoint name with _completion_hires.png appended.
"""

import argparse
import os

import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from fmnist_data import load_binarized, half_image_mask, set_all_seeds

DPI = 300
SCALE = 1.6          # enlarges the canvas so the pixel count clears 1000


def show_grid(rows, titles, path, side=28):
    n_rows, n_cols = len(rows), rows[0].shape[0]
    fig, axes = plt.subplots(n_rows, n_cols,
                             figsize=(n_cols * 1.1 * SCALE,
                                      n_rows * 1.25 * SCALE))
    if n_rows == 1:
        axes = axes[None, :]
    for r in range(n_rows):
        for c in range(n_cols):
            ax = axes[r, c]
            ax.imshow(rows[r][c].reshape(side, side).cpu().numpy(),
                      cmap="gray", vmin=0, vmax=1, interpolation="nearest")
            ax.axis("off")
        axes[r, 0].axis("on")
        axes[r, 0].set_xticks([]); axes[r, 0].set_yticks([])
        axes[r, 0].set_ylabel(titles[r], fontsize=8 * SCALE, rotation=0,
                              ha="right", va="center", labelpad=30 * SCALE)
    plt.tight_layout()
    plt.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close()

    from PIL import Image
    im = Image.open(path)
    ok = min(im.size) >= 1000
    print(f"  wrote {path}")
    print(f"    {im.size[0]} x {im.size[1]} px at {DPI} dpi   "
          f"{'meets the requirement' if ok else 'STILL TOO SMALL'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["rbm", "bm", "spn"])
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--dataset", default="fashion", choices=["fashion", "mnist"])
    ap.add_argument("--root", default="./datasets")
    ap.add_argument("--half", default="left", choices=["left", "bottom"])
    ap.add_argument("--seed", type=int, default=400)
    # energy-based model options
    ap.add_argument("--hidden", type=int, default=900)
    ap.add_argument("--lateral", default="none")
    ap.add_argument("--gibbs-chains", type=int, default=10)
    ap.add_argument("--gibbs-burnin", type=int, default=100)
    ap.add_argument("--gibbs-collect", type=int, default=200)
    ap.add_argument("--gibbs-units", type=int, default=0)
    # network options
    ap.add_argument("--replicas", type=int, default=20)
    ap.add_argument("--components", type=int, default=12)
    ap.add_argument("--leaf-regions", type=int, default=16)
    ap.add_argument("--region-graph", default="spatial",
                    choices=["spatial", "random"])
    args = ap.parse_args()

    if not os.path.exists(args.checkpoint):
        raise SystemExit(f"checkpoint not found: {args.checkpoint}")

    set_all_seeds(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {device}")
    print(f"checkpoint: {args.checkpoint}")

    data = load_binarized(args.dataset, root=args.root)
    xb = data["x_test"][:10].to(device)
    mask = half_image_mask(10, half=args.half, device=device)

    stem = os.path.splitext(args.checkpoint)[0]
    out = f"{stem}_completion_hires.png"

    if args.model == "spn":
        from spn import SPN
        model = SPN(n_vars=784, n_replicas=args.replicas,
                    n_components=args.components,
                    n_leaf_regions=args.leaf_regions,
                    region_graph=args.region_graph, seed=args.seed).to(device)
        model.load_state_dict(torch.load(args.checkpoint, map_location=device))
        model.eval()

        probs = model.marginal_complete(xb, mask, return_probs=True)
        hard = torch.where(mask > 0, xb, (probs > 0.5).float())
        rows = [xb.cpu(), (xb * mask).cpu(), probs.detach().cpu(), hard.detach().cpu()]
        titles = ["Original", "Observed", "Marginal p", "Thresholded"]

    else:
        from bm_rbm import RBM, BM
        from train_bm_rbm import conditional_marginals
        if args.model == "rbm":
            model = RBM(n_visible=784, n_hidden=args.hidden, seed=args.seed)
        else:
            model = BM(n_visible=784, n_hidden=args.hidden, seed=args.seed,
                       lateral=args.lateral)
        model = model.to(device)
        model.load_state_dict(torch.load(args.checkpoint, map_location=device))
        model.eval()

        probs = conditional_marginals(
            model, xb, mask, device,
            n_chains=args.gibbs_chains, burn_in=args.gibbs_burnin,
            n_collect=args.gibbs_collect, gibbs_units=args.gibbs_units,
            seed=args.seed)
        hard = torch.where(mask > 0, xb, (probs > 0.5).float())
        rows = [xb.cpu(), (xb * mask).cpu(), probs.cpu(), hard.cpu()]
        titles = ["Original", "Observed", "Gibbs marginal", "Thresholded"]

    show_grid(rows, titles, out)


if __name__ == "__main__":
    main()
