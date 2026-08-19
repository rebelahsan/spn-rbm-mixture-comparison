"""
Sum-Product Network for binary image data.

The structure is a region graph: the variables are recursively partitioned into
a binary tree, several times over with different partitions (replicas), and the
resulting regions are populated with sum and product nodes in alternating
layers. Two partition schemes are available:

  region_graph='spatial'   each replica partitions the image into rectangular
                           patches by recursive halving. The split order varies
                           per replica, and a cyclic offset is applied so that
                           replicas remain structurally distinct.
  region_graph='random'    each replica partitions the variables uniformly at
                           random, ignoring spatial structure entirely.

With spatial_offset=True, the default, the cyclic roll means some regions wrap
around the image border: they are contiguous on the torus but not all
contiguous rectangles in pixel space. For a 28x28 image with 16 leaf regions,
typically about 7 of the 16 wrap. Set spatial_offset=False for strict
rectangles. `region_map()` returns the partition in use and
`count_wrapping_regions()` counts how many wrap.

Structural properties:
  - Completeness:    all sum nodes within a region mix over products whose
                     scope is exactly that region's scope.
  - Decomposability: each product node combines two child regions with
                     disjoint scopes, guaranteed by the partition.

Because every sum node's weights come from a log_softmax, they are
non-negative and sum to one, so the partition function is exactly 1 and the
network output is already a normalized log-probability. No partition function
estimation is required.

Depth convention used by count_nodes(): sum and product layers are counted and
the univariate Bernoulli leaf layer is not. Under this convention an
independent Bernoulli model has depth 1 (one product layer), a mixture of
Bernoullis has depth 2 (one product layer, one sum layer), and this network
with 4 levels has depth 10 (one leaf-product layer, 4 product layers, 4 sum
layers, one root sum layer).
"""

import math
import itertools
import warnings

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def _rect_perm(side, n_levels, axis_order, offset=(0, 0)):
    """
    Pixel ordering produced by recursively halving the image into rectangles.

    Consecutive blocks of the returned permutation are spatially contiguous
    patches, and the block ordering follows the recursive split, so pairing
    adjacent blocks at each level of the tree joins neighbouring patches.

    axis_order entries: 0 splits rows, 1 splits columns. For a square image
    divided into equal square patches the order must contain equally many of
    each.

    A non-zero offset rolls the pixel grid cyclically before partitioning.
    Blocks then remain contiguous on the torus but may wrap around the border.
    """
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

    return torch.tensor(rec(0, side, 0, side, 0), dtype=torch.long)


def _build_perms(n_vars, n_replicas, n_levels, mode, generator,
                 spatial_offset=True):
    """
    Build one variable permutation per replica. Blocks of
    `n_vars // 2**n_levels` consecutive entries are the leaf regions.

    spatial_offset : applies only to mode='spatial'. When True (default) each
                     replica gets a random cyclic roll, which keeps replicas
                     distinct but lets regions wrap around the border. When
                     False the regions are strict contiguous rectangles and
                     replicas differ only by split order, of which there are
                     C(n_levels, n_levels // 2) distinct choices.
    """
    if mode == "random":
        return torch.stack([torch.randperm(n_vars, generator=generator)
                            for _ in range(n_replicas)])

    if mode != "spatial":
        raise ValueError(f"unknown region_graph: {mode}")

    side = int(round(math.sqrt(n_vars)))
    if side * side != n_vars:
        raise ValueError("spatial region graph requires a square image")

    orders = [o for o in itertools.product([0, 1], repeat=n_levels)
              if sum(o) == n_levels // 2]
    if not orders:
        raise ValueError("no valid split order for this number of levels")

    if not spatial_offset and n_replicas > len(orders):
        warnings.warn(
            f"spatial_offset=False with {n_replicas} replicas but only "
            f"{len(orders)} distinct split orders: replicas will repeat.",
            stacklevel=2)

    perms = []
    for i in range(n_replicas):
        order = orders[i % len(orders)]
        if spatial_offset:
            off = (int(torch.randint(side, (1,), generator=generator)),
                   int(torch.randint(side, (1,), generator=generator)))
        else:
            off = (0, 0)
        perms.append(_rect_perm(side, n_levels, order, off))
    return torch.stack(perms)


class SPN(nn.Module):
    def __init__(self, n_vars=784, n_replicas=20, n_components=12,
                 n_leaf_regions=16, region_graph="spatial", seed=0,
                 spatial_offset=True):
        super().__init__()
        assert n_leaf_regions & (n_leaf_regions - 1) == 0, \
            "n_leaf_regions must be a power of 2"
        assert n_vars % n_leaf_regions == 0, \
            f"n_vars ({n_vars}) must be divisible by n_leaf_regions ({n_leaf_regions})"

        self.n_vars = n_vars
        self.R = n_replicas
        self.K = n_components
        self.L = n_leaf_regions
        self.S = n_vars // n_leaf_regions          # variables per leaf region
        self.n_levels = int(math.log2(n_leaf_regions))
        self.region_graph = region_graph
        self.spatial_offset = bool(spatial_offset)

        g = torch.Generator().manual_seed(seed)
        # REPRODUCIBILITY NOTE: with region_graph='spatial' and
        # spatial_offset=True the offsets consume draws from `g` before the
        # parameters are initialized, so changing spatial_offset also changes
        # the parameter initialization. The two settings are therefore not a
        # controlled comparison of the offset alone unless several seeds are
        # run.
        perms = _build_perms(n_vars, self.R, self.n_levels, region_graph, g,
                             spatial_offset=self.spatial_offset)
        self.register_buffer("perms", perms)                 # (R, n_vars)

        # Bernoulli leaves: one logit per (replica, region, component, variable)
        self.leaf_logits = nn.Parameter(
            torch.randn(self.R, self.L, self.K, self.S, generator=g) * 0.1)

        # One sum layer per level of the binary region tree. A level with `n`
        # input regions produces `n // 2` output regions, each holding K sum
        # nodes that mix over the K*K products of its two children.
        self.sum_weights = nn.ParameterList()
        n = self.L
        for _ in range(self.n_levels):
            n //= 2
            self.sum_weights.append(
                nn.Parameter(torch.randn(self.R, n, self.K, self.K * self.K,
                                         generator=g) * 0.1))

        # Root sum node mixes over all replicas and components.
        self.root_weights = nn.Parameter(
            torch.randn(self.R * self.K, generator=g) * 0.1)

    # ------------------------------------------------------------------ #
    # inference
    # ------------------------------------------------------------------ #

    def leaf_log_probs(self, x, mask=None, query_mode="marginal"):
        """
        x    : (B, n_vars) float tensor in {0, 1}
        mask : (B, n_vars) float tensor, 1 = observed, 0 = query variable
        returns (B, R, L, K)

        Query variables are handled differently depending on the inference
        task, and getting this wrong produces silently incorrect results:

          query_mode='marginal'  leaf value 1 (log 0), the variable is summed
                                 out. Correct for computing p(evidence).
          query_mode='max'       leaf value max(p0, p1) = sigmoid(|logit|),
                                 the variable is maximized over rather than
                                 summed out. Correct for max-product.
        """
        if query_mode not in ("marginal", "max"):
            raise ValueError(f"unknown query_mode: {query_mode}")

        B = x.shape[0]
        xr = x[:, self.perms].view(B, self.R, self.L, self.S)   # (B,R,L,S)

        log_p1 = F.logsigmoid(self.leaf_logits)                 # (R,L,K,S)
        log_p0 = F.logsigmoid(-self.leaf_logits)

        xr_ = xr.unsqueeze(3)                                   # (B,R,L,1,S)
        ll = xr_ * log_p1.unsqueeze(0) + (1.0 - xr_) * log_p0.unsqueeze(0)

        if mask is not None:
            mr = mask[:, self.perms].view(B, self.R, self.L, self.S).unsqueeze(3)
            if query_mode == "marginal":
                ll = ll * mr
            else:
                ll_max = F.logsigmoid(self.leaf_logits.abs()).unsqueeze(0)
                ll = mr * ll + (1.0 - mr) * ll_max

        return ll.sum(-1)                                       # (B,R,L,K)

    def _upward(self, leaf_ll, op="sum"):
        """
        Bottom-up pass.

        op='sum'  logsumexp at sum nodes. Exact marginal inference: log p(x)
                  or log p(x_observed), linear in network size.

        op='max'  max at sum nodes. This computes
                      max over x and y of p(x, y)
                  where y are the latent sum-node choices, which is not the
                  same as the true most probable state
                      max over x of sum over y of p(x, y).
                  The two coincide only when the network is selective. In
                  general max-product gives a lower bound; finding the true
                  most probable state is NP-hard. Max-product is nonetheless
                  the standard and effective approximation for completion.
        """
        v = leaf_ll
        for w in self.sum_weights:
            B, R, n, K = v.shape
            a = v[:, :, 0::2, :]                                # (B,R,n/2,K)
            b = v[:, :, 1::2, :]
            # Product nodes: sum of child log-values over all K*K pairs.
            # Index convention: flat index = k_left * K + k_right.
            prod = (a.unsqueeze(-1) + b.unsqueeze(-2)).reshape(B, R, n // 2,
                                                               K * K)
            logw = F.log_softmax(w, dim=-1)                     # (R,n/2,K,K*K)
            z = prod.unsqueeze(3) + logw.unsqueeze(0)           # (B,R,n/2,K,K*K)
            v = torch.logsumexp(z, -1) if op == "sum" else z.max(-1).values

        v = v.reshape(v.shape[0], -1)                           # (B, R*K)
        z = v + F.log_softmax(self.root_weights, dim=0).unsqueeze(0)
        return torch.logsumexp(z, -1) if op == "sum" else z.max(-1).values

    def log_prob(self, x, mask=None):
        """Exact log p(x), or log p(x_observed) if a mask is supplied."""
        return self._upward(self.leaf_log_probs(x, mask), op="sum")

    def forward(self, x):
        return self.log_prob(x)

    # ------------------------------------------------------------------ #
    # path recovery
    # ------------------------------------------------------------------ #

    @torch.no_grad()
    def _max_leaf_values(self):
        """Most probable value of each Bernoulli leaf: 1 if p(x=1) > 0.5."""
        return (self.leaf_logits > 0).float()                   # (R,L,K,S)

    def _leaf_responsibilities(self, leaf_ll, op):
        """
        Derivative of the root value with respect to the leaf log-values.

        op='max'  gradient is 1 on the single selected path, 0 elsewhere.
        op='sum'  gradient is P(node on path | evidence), which sums to 1 over
                  (replica, component) within each leaf region.

        torch.autograd.grad is used rather than .backward(): the graph built by
        _upward contains sum_weights and root_weights, and .backward() would
        accumulate into their .grad. torch.autograd.grad differentiates only
        with respect to leaf_ll.

        torch.enable_grad() lets the method run inside a torch.no_grad() block.
        """
        leaf_ll = leaf_ll.detach().requires_grad_(True)
        with torch.enable_grad():
            root = self._upward(leaf_ll, op=op)
            grad, = torch.autograd.grad(root.sum(), leaf_ll)
        return grad                                             # (B,R,L,K)

    def _mpe_path(self, leaf_ll, check=True):
        """
        Recover which (replica, component) the max operations selected in each
        leaf region. Returns (r_idx, k_idx), each of shape (B, L).

        The root selects a single (replica, component), so in exact arithmetic
        r_idx is constant across leaf regions for a given example. `check`
        warns if that fails, which would indicate ties or numerical trouble.
        """
        B = leaf_ll.shape[0]
        active = self._leaf_responsibilities(leaf_ll, op="max")

        a = active.permute(0, 2, 1, 3).reshape(B, self.L, self.R * self.K)
        best = a.argmax(-1)                                     # (B, L)
        r_idx, k_idx = best // self.K, best % self.K

        if check and self.L > 1:
            same = (r_idx == r_idx[:, :1]).all(1)
            if not bool(same.all()):
                warnings.warn(
                    f"MPE path spans more than one replica for "
                    f"{int((~same).sum())} of {B} examples; this should not "
                    f"happen and suggests ties in the max-product pass.",
                    stacklevel=2)
        return r_idx, k_idx

    # ------------------------------------------------------------------ #
    # completion / reconstruction
    # ------------------------------------------------------------------ #

    def _fill_from_path(self, r_idx, k_idx, values):
        """
        Write per-region leaf values into a full-image tensor.

        Returns (filled, covered); `covered` is 1 wherever some region wrote a
        value. The output is built from zeros rather than from the input so
        that an unwritten variable cannot retain its ground-truth value.
        """
        B = r_idx.shape[0]
        filled = torch.zeros(B, self.n_vars, device=values.device,
                             dtype=values.dtype)
        covered = torch.zeros_like(filled)
        ones = torch.ones(B, self.S, device=values.device, dtype=values.dtype)

        for l in range(self.L):
            r, k = r_idx[:, l], k_idx[:, l]
            vals = values[r, l, k]                              # (B, S)
            orig = self.perms[r][:, l * self.S:(l + 1) * self.S]
            filled.scatter_(1, orig, vals)
            covered.scatter_(1, orig, ones)
        return filled, covered

    def mpe_complete(self, x, mask):
        """
        Image completion by max-product. Observed pixels are kept exactly;
        query pixels are filled in from the selected path.
        """
        r_idx, k_idx = self._mpe_path(
            self.leaf_log_probs(x, mask, query_mode="max"))

        filled, covered = self._fill_from_path(r_idx, k_idx,
                                               self._max_leaf_values())
        if not bool((covered > 0).all()):
            raise RuntimeError(
                "MPE path did not cover every variable; refusing to return a "
                "completion that would fall back to ground-truth pixels.")
        return torch.where(mask > 0, x, filled)

    def reconstruct(self, x, hard=True):
        """
        Reconstruct a fully observed image.

        The whole image is used as evidence to select a path through the
        network, then the image is regenerated from the leaf distributions on
        that path. The selected path plays the role of a code, so this is the
        direct analogue of a one-step reconstruction in a latent variable
        model: encode with full evidence, then decode.

        hard=True   threshold the leaf Bernoulli parameters at 0.5, giving a
                    binary reconstruction. Its mean squared error on the 0-1
                    scale equals the fraction of wrong pixels.
        hard=False  return the Bernoulli probabilities. This is the number to
                    quote when comparing against models that output activation
                    probabilities (RBM, DBN, BM), since thresholding a
                    probability can only increase squared error.
        """
        r_idx, k_idx = self._mpe_path(self.leaf_log_probs(x))

        with torch.no_grad():
            vals_all = (self._max_leaf_values() if hard
                        else torch.sigmoid(self.leaf_logits))

        out, covered = self._fill_from_path(r_idx, k_idx, vals_all)
        if not bool((covered > 0).all()):
            raise RuntimeError("MPE path did not cover every variable.")
        return out

    def marginal_complete(self, x, mask, return_probs=False):
        """
        Completion by exact conditional marginals.

        For a pixel-accuracy metric the optimal prediction is the conditional
        marginal p(x_i = 1 | evidence) thresholded at 0.5. For a squared error
        metric the optimal prediction is the conditional marginal itself,
        untouched, which is what return_probs=True gives. Max-product optimizes
        the joint, a different objective again, and scores worse on both.

        The thresholded output is the number for a pixel error rate; the
        probability output is the one to compare against models that emit
        activation probabilities.

        The marginals come from the posterior responsibilities of the latent
        choices. Differentiating log p(evidence) with respect to a leaf
        log-value yields the probability that the corresponding node lies on
        the active path, so

            p(x_i = 1 | e) = sum over (replica, component) of
                             P(node on path | e) * p_leaf(x_i = 1)

        Every replica assigns pixel i to exactly one region, and the
        responsibilities sum to one across replicas, so this is a proper
        weighted average. No approximation is involved; verified against
        brute-force enumeration in verify_spn.py.
        """
        leaf_ll = self.leaf_log_probs(x, mask, query_mode="marginal")
        resp = self._leaf_responsibilities(leaf_ll, op="sum")    # (B,R,L,K)

        out = torch.zeros_like(x)
        with torch.no_grad():
            probs = torch.sigmoid(self.leaf_logits)             # (R,L,K,S)
            # one index_add per replica
            for r in range(self.R):
                m_r = torch.einsum("blk,lks->bls", resp[:, r], probs[r])
                out.index_add_(1, self.perms[r],
                               m_r.reshape(out.shape[0], self.n_vars))

        if return_probs:
            return torch.where(mask > 0, x, out)
        return torch.where(mask > 0, x, (out > 0.5).float())

    # ------------------------------------------------------------------ #
    # sampling
    # ------------------------------------------------------------------ #

    @torch.no_grad()
    def sample(self, n, device=None):
        """
        Ancestral sampling: pick a path down the network, then sample leaves.

        Everything is computed on the model's own device; `device`, if given,
        only controls where the result is returned.
        """
        dev = self.leaf_logits.device

        root_w = F.softmax(self.root_weights, dim=0)
        idx = torch.multinomial(root_w, n, replacement=True)
        r_idx, k_idx = idx // self.K, idx % self.K

        cur = k_idx.unsqueeze(1)                                # (n, 1)
        for level in range(self.n_levels - 1, -1, -1):
            w = self.sum_weights[level]                         # (R,n_out,K,K*K)
            n_out = w.shape[1]
            probs = F.softmax(w, dim=-1)[r_idx]                 # (n,n_out,K,K*K)
            # index must be 4-D to gather along dim 2: (n, n_out, 1, K*K)
            idx4 = cur.unsqueeze(-1).unsqueeze(-1).expand(
                -1, -1, 1, self.K * self.K)
            sel = torch.gather(probs, 2, idx4).squeeze(2)       # (n,n_out,K*K)
            pair = torch.multinomial(sel.reshape(-1, self.K * self.K), 1)
            pair = pair.view(n, n_out)
            left, right = pair // self.K, pair % self.K
            cur = torch.stack([left, right], dim=2).reshape(n, n_out * 2)

        out = torch.zeros(n, self.n_vars, device=dev)
        probs1 = torch.sigmoid(self.leaf_logits)
        for l in range(self.L):
            p = probs1[r_idx, l, cur[:, l]]                     # (n, S)
            bits = torch.bernoulli(p)
            orig = self.perms[r_idx][:, l * self.S:(l + 1) * self.S]
            out.scatter_(1, orig, bits)

        return out if device is None else out.to(device)

    # ------------------------------------------------------------------ #
    # structure introspection
    # ------------------------------------------------------------------ #

    def region_map(self):
        """
        (R, side, side) integer array giving the leaf region of every pixel,
        for every replica.

        This is the partition the model uses, including the split orders and
        cyclic offsets, and is what any region figure should be drawn from.
        """
        side = int(round(math.sqrt(self.n_vars)))
        if side * side != self.n_vars:
            raise ValueError("region_map requires a square image")
        m = torch.zeros(self.R, self.n_vars, dtype=torch.long)
        perms = self.perms.detach().cpu()
        for r in range(self.R):
            for l in range(self.L):
                m[r, perms[r, l * self.S:(l + 1) * self.S]] = l
        return m.view(self.R, side, side).numpy()

    def count_wrapping_regions(self):
        """
        (n_wrapping, total) count of (replica, region) pairs that are not a
        contiguous rectangle in pixel space.

        With spatial_offset=True this is normally non-zero, since the cyclic
        roll makes some regions wrap around the border.
        """
        maps = self.region_map()
        n_bad = 0
        for r in range(self.R):
            for l in range(self.L):
                rs, cs = np.where(maps[r] == l)
                area = (rs.max() - rs.min() + 1) * (cs.max() - cs.min() + 1)
                if area != len(rs):
                    n_bad += 1
        return n_bad, self.R * self.L

    @torch.no_grad()
    def count_blind_regions(self, mask):
        """
        For each example, the number of (replica, leaf region) pairs that
        receive no observed pixel at all and must be inferred entirely through
        the hierarchy. Returns a (B,) tensor out of R * L.

        This depends strongly on the region graph, so completion errors are
        not comparable between the spatial and random variants.
        """
        B = mask.shape[0]
        mr = mask[:, self.perms].view(B, self.R, self.L, self.S)
        return (mr.sum(-1) == 0).sum(dim=(1, 2))

    def n_parameters(self):
        """Raw tensor elements, the number usually quoted."""
        return sum(p.numel() for p in self.parameters())

    def n_free_parameters(self):
        """
        Degrees of freedom, discounting the redundancy of each softmax: a
        softmax over m logits has m - 1 free parameters.

        Relevant when a comparison is described as parameter-matched, since a
        mixture of Bernoullis with K components likewise has one redundant
        mixing weight.
        """
        free = self.leaf_logits.numel()
        for w in self.sum_weights:
            free += w.numel() - w[..., 0].numel()
        free += self.root_weights.numel() - 1
        return free

    def count_nodes(self):
        """
        Node counts by type. Sum and product nodes are read off the layer
        shapes: a sum layer of shape (R, n, K, K*K) holds R*n*K sum nodes, each
        with K*K product children. Each (replica, region, component) triple at
        the leaf level is a product node over the S univariate Bernoulli leaves
        in that region.

        depth_layers counts sum and product layers and excludes the univariate
        leaf layer: one leaf-product layer, one product and one sum layer per
        level, and the root sum layer. The default configuration gives 10;
        under the same convention an independent Bernoulli model is 1 and a
        mixture of Bernoullis is 2.
        """
        levels = [w.shape[1] for w in self.sum_weights]      # output regions

        bernoulli_leaves = self.R * self.L * self.K * self.S
        leaf_products = self.R * self.L * self.K
        internal_products = self.R * sum(n * self.K * self.K for n in levels)
        internal_sums = self.R * sum(n * self.K for n in levels)

        return {
            "leaf_nodes": bernoulli_leaves,
            "product_nodes": internal_products + leaf_products,
            "product_nodes_leaf_level": leaf_products,
            "product_nodes_internal": internal_products,
            "sum_nodes": internal_sums + 1,
            "sum_nodes_internal": internal_sums,
            "sum_nodes_root": 1,
            "total_nodes": (bernoulli_leaves + internal_products
                            + leaf_products + internal_sums + 1),
            "edges": self.n_parameters(),
            "depth_layers": 2 * len(levels) + 2,
        }

    def describe(self):
        leaf = self.R * self.L * self.K * self.S
        sums = sum(w.numel() for w in self.sum_weights)
        c = self.count_nodes()
        if self.region_graph == "spatial":
            note = ("with cyclic offset" if self.spatial_offset
                    else "no offset, strict rectangles")
            graph = f"spatial, {note}"
        else:
            graph = self.region_graph
        return (f"SPN [{graph} region graph]: "
                f"{self.R} replicas x {self.K} components, "
                f"{self.L} leaf regions of {self.S} variables, "
                f"{self.n_levels} sum/product levels\n"
                f"  leaf parameters: {leaf:,}\n"
                f"  sum parameters:  {sums:,}\n"
                f"  root parameters: {self.root_weights.numel():,}\n"
                f"  total (raw):     {self.n_parameters():,}\n"
                f"  total (free):    {self.n_free_parameters():,}\n"
                f"  sum nodes:       {c['sum_nodes']:,}\n"
                f"  product nodes:   {c['product_nodes']:,}\n"
                f"  leaf nodes:      {c['leaf_nodes']:,}\n"
                f"  total nodes:     {c['total_nodes']:,}\n"
                f"  depth (layers):  {c['depth_layers']}")
