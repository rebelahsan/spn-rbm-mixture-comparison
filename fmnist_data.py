"""
Data pipeline for Fashion-MNIST and MNIST.

Loads through torchvision, with a fallback to local IDX / CSV files if
torchvision is unavailable or offline. Both routes read the same underlying
data, so the source does not affect results.

Design notes:

1. The train/validation split is drawn from a dedicated torch.Generator seeded
   with SEED, so it is deterministic regardless of how many random calls
   happened earlier in the session. It is cached inside `root` for
   convenience; deleting the cache regenerates identical indices.

2. All images are binarized, so that likelihood values are on a common scale
   across models. Absolute likelihoods are comparable only against other work
   using the same binarization rule.

Split sizes: 54,000 train / 6,000 validation / 10,000 test.
With batch size 64 this gives 844 minibatches per epoch.
"""

import os
import numpy as np
import torch
from torch.utils.data import TensorDataset, DataLoader

SEED = 400
VAL_SIZE = 6000
BINARIZE_THRESHOLD = 0.5

CLASS_NAMES = {
    "fashion": ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
                "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"],
    "mnist": [str(i) for i in range(10)],
}

# Used only by the fallback loader.
FALLBACK_PATHS = {
    "fashion": {
        "train_images": "train-images-idx3-ubyte",
        "train_labels": "train-labels-idx1-ubyte",
        "test_images": "t10k-images-idx3-ubyte",
        "test_labels": "t10k-labels-idx1-ubyte",
    },
    "mnist": {
        "train_csv": "mnist_train.csv",
        "test_csv": "mnist_test.csv",
    },
}


# --------------------------------------------------------------------------- #
# loading
# --------------------------------------------------------------------------- #

def _load_torchvision(name, root):
    """Primary loader. Downloads once into `root` and caches thereafter."""
    from torchvision import datasets
    cls = datasets.FashionMNIST if name == "fashion" else datasets.MNIST
    tr = cls(root=root, train=True, download=True)
    te = cls(root=root, train=False, download=True)
    return (tr.data.numpy(), tr.targets.numpy(),
            te.data.numpy(), te.targets.numpy())


def load_idx(filepath):
    """
    Read an IDX file by parsing its header rather than assuming fixed byte
    offsets. The magic number encodes the data type and the number of
    dimensions, so this handles both image and label files.
    """
    with open(filepath, "rb") as f:
        magic = int.from_bytes(f.read(4), "big")
        n_dims = magic & 0xFF
        dims = [int.from_bytes(f.read(4), "big") for _ in range(n_dims)]
        data = np.frombuffer(f.read(), dtype=np.uint8)
    return data.reshape(dims)


def _load_local(name, root):
    """Fallback loader for local IDX / CSV files."""
    paths = {k: os.path.join(root, v)
             for k, v in FALLBACK_PATHS[name].items()}

    if name == "mnist" and os.path.exists(paths.get("train_csv", "")):
        tr = np.loadtxt(paths["train_csv"], delimiter=",", skiprows=1,
                        dtype=np.uint8)
        te = np.loadtxt(paths["test_csv"], delimiter=",", skiprows=1,
                        dtype=np.uint8)
        return (tr[:, 1:].reshape(-1, 28, 28), tr[:, 0],
                te[:, 1:].reshape(-1, 28, 28), te[:, 0])

    return (load_idx(paths["train_images"]), load_idx(paths["train_labels"]),
            load_idx(paths["test_images"]), load_idx(paths["test_labels"]))


def _load_raw(name, root, source="auto"):
    if source in ("auto", "torchvision"):
        try:
            out = _load_torchvision(name, root)
            print(f"[data] loaded {name} via torchvision")
            return out
        except Exception as e:
            if source == "torchvision":
                raise
            print(f"[data] torchvision unavailable ({type(e).__name__}), "
                  f"falling back to local files")
    out = _load_local(name, root)
    print(f"[data] loaded {name} from local files in '{root}'")
    return out


def _binarize(images, threshold=BINARIZE_THRESHOLD):
    """(N, 28, 28) uint8 -> (N, 784) float tensor in {0.0, 1.0}."""
    x = torch.from_numpy(np.ascontiguousarray(images)).float() / 255.0
    x = x.view(x.shape[0], -1)
    return (x > threshold).float()


# --------------------------------------------------------------------------- #
# split
# --------------------------------------------------------------------------- #

def get_split_indices(n_total, cache, seed=SEED, val_size=VAL_SIZE):
    """
    Generate the train/validation split once and reuse it thereafter. The
    result depends only on (n_total, seed), so deleting the cache is safe.
    """
    if os.path.exists(cache):
        z = np.load(cache)
        if int(z["n_total"]) == n_total and int(z["seed"]) == seed:
            return torch.from_numpy(z["train_idx"]), torch.from_numpy(z["val_idx"])
        print(f"[data] cached split does not match "
              f"(n_total={int(z['n_total'])} vs {n_total}); regenerating")

    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(n_total, generator=g)
    val_idx, train_idx = perm[:val_size], perm[val_size:]
    os.makedirs(os.path.dirname(cache) or ".", exist_ok=True)
    np.savez(cache, train_idx=train_idx.numpy(), val_idx=val_idx.numpy(),
             n_total=n_total, seed=seed)
    print(f"[data] wrote split to {cache}: "
          f"{len(train_idx)} train / {len(val_idx)} val")
    return train_idx, val_idx


# --------------------------------------------------------------------------- #
# public API
# --------------------------------------------------------------------------- #

def load_binarized(name="fashion", root="./datasets", binarize=True,
                   source="auto", threshold=BINARIZE_THRESHOLD):
    """
    Returns a dict with x_train, y_train, x_val, y_val, x_test, y_test.
    Images are (N, 784) float tensors, binary if binarize=True.

    source : 'auto'        try torchvision, fall back to local files
             'torchvision' require torchvision
             'files'       require local IDX / CSV files
    """
    if name not in CLASS_NAMES:
        raise ValueError(f"unknown dataset: {name}")

    tr_img, tr_lab, te_img, te_lab = _load_raw(name, root, source=source)

    if binarize:
        x_full = _binarize(tr_img, threshold)
        x_test = _binarize(te_img, threshold)
    else:
        x_full = torch.from_numpy(np.ascontiguousarray(tr_img)).float().view(
            len(tr_img), -1) / 255.0
        x_test = torch.from_numpy(np.ascontiguousarray(te_img)).float().view(
            len(te_img), -1) / 255.0

    y_full = torch.from_numpy(np.ascontiguousarray(tr_lab)).long()
    y_test = torch.from_numpy(np.ascontiguousarray(te_lab)).long()

    cache = os.path.join(root, f"split_{name}_{len(x_full)}.npz")
    train_idx, val_idx = get_split_indices(len(x_full), cache=cache)

    d = {
        "x_train": x_full[train_idx], "y_train": y_full[train_idx],
        "x_val": x_full[val_idx], "y_val": y_full[val_idx],
        "x_test": x_test, "y_test": y_test,
        "class_names": CLASS_NAMES[name],
        "binarized": binarize,
        "binarize_threshold": threshold if binarize else None,
    }

    print(f"[data] {name}: train {len(d['x_train'])}  val {len(d['x_val'])}  "
          f"test {len(d['x_test'])}  binarized={binarize}")
    if binarize:
        print(f"[data] threshold {threshold}, fraction of pixels ON: "
              f"train {d['x_train'].mean().item():.4f}  "
              f"test {d['x_test'].mean().item():.4f}")
    return d


def make_loaders(data, batch_size=64):
    train_ds = TensorDataset(data["x_train"], data["y_train"])
    val_ds = TensorDataset(data["x_val"], data["y_val"])
    test_ds = TensorDataset(data["x_test"], data["y_test"])

    g = torch.Generator().manual_seed(SEED)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              generator=g)
    print(f"[data] minibatches per epoch: {len(train_loader)}")
    return (
        train_loader,
        DataLoader(val_ds, batch_size=batch_size, shuffle=False),
        DataLoader(test_ds, batch_size=batch_size, shuffle=False),
    )


def half_image_mask(n, side=28, half="left", device="cpu"):
    """
    Observation mask for image completion.

    Returns 1 = observed (conditioned on), 0 = to be predicted.

    `half` names the half that is hidden and must be predicted, not the half
    that is given: half='left' hides columns 0..13 and conditions on columns
    14..27.
    """
    m = torch.ones(side, side, device=device)
    if half == "left":
        m[:, : side // 2] = 0.0
    elif half == "right":
        m[:, side // 2:] = 0.0
    elif half == "bottom":
        m[side // 2:, :] = 0.0
    elif half == "top":
        m[: side // 2, :] = 0.0
    else:
        raise ValueError("half must be 'left', 'right', 'top' or 'bottom'")
    return m.view(1, -1).repeat(n, 1)


def set_all_seeds(seed=SEED):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


if __name__ == "__main__":
    for name in ["fashion", "mnist"]:
        print(f"\n--- {name} ---")
        d = load_binarized(name)
        tr, va, te = make_loaders(d)
        assert len(d["x_train"]) == 54000, "train split is not 54,000"
        assert len(d["x_val"]) == 6000, "val split is not 6,000"
        assert len(d["x_test"]) == 10000, "test split is not 10,000"
        assert len(tr) == 844, f"expected 844 minibatches, got {len(tr)}"
        assert set(torch.unique(d["x_train"]).tolist()) <= {0.0, 1.0}, "not binary"

        m = half_image_mask(1, half="left")
        assert m[0].sum().item() == 392, "left mask should observe 392 pixels"
        assert m.view(1, 28, 28)[0, 0, 0].item() == 0.0, \
            "half='left' must HIDE the left half"
        print(f"{name}: all checks passed")

    print("\nboth datasets verified")
