"""
Restricted and general Boltzmann machines for binary image data.

The two models differ in what can be computed exactly:

  RBM  the per-example term is available in closed form (the free energy,
       with hidden units summed out analytically). The partition function
       requires AIS.
  BM   lateral weights couple units within a layer, so neither the
       per-example term nor the partition function is tractable. A mean-field
       lower bound is used for the former and AIS for the latter.

Lateral weight matrices are stored raw and symmetrized on access, so they are
symmetric with zero diagonal by construction.

With lateral weights present, units within a layer are not conditionally
independent given the other layer and cannot be resampled in parallel, so the
coupled layers use single-site sequential Gibbs with the conditional field
maintained incrementally.
"""

import itertools
import math
import warnings

import torch
import torch.nn as nn
import torch.nn.functional as F


# --------------------------------------------------------------------------- #
# RBM
# --------------------------------------------------------------------------- #

class RBM(nn.Module):
    def __init__(self, n_visible=784, n_hidden=500, seed=0, w_scale=0.01,
                 base_rates=None):
        super().__init__()
        self.n_visible, self.n_hidden = n_visible, n_hidden
        g = torch.Generator().manual_seed(seed)
        self.W = nn.Parameter(
            torch.randn(n_visible, n_hidden, generator=g) * w_scale)
        self.b_hidden = nn.Parameter(torch.zeros(n_hidden))
        if base_rates is None:
            self.b_visible = nn.Parameter(torch.zeros(n_visible))
        else:
            # smoothed log-odds of the data
            p = base_rates.clamp(1e-3, 1 - 1e-3)
            self.b_visible = nn.Parameter(torch.log(p) - torch.log1p(-p))

    # ---- exact per-example quantities ---- #

    def free_energy(self, v):
        """
        F(v) = -b_v . v - sum_j softplus((W^T v)_j + b_h_j)

        log p(v) = -F(v) - log Z. The hidden units are summed out exactly, so
        the only intractable piece is log Z.
        """
        return -(v @ self.b_visible) - F.softplus(v @ self.W + self.b_hidden).sum(-1)

    def log_pstar(self, v):
        """Unnormalized log probability, i.e. -F(v)."""
        return -self.free_energy(v)

    # ---- conditionals ---- #

    def p_hidden(self, v):
        return torch.sigmoid(v @ self.W + self.b_hidden)

    def p_visible(self, h):
        return torch.sigmoid(h @ self.W.t() + self.b_visible)

    def sample_hidden(self, v):
        return torch.bernoulli(self.p_hidden(v))

    def sample_visible(self, h):
        return torch.bernoulli(self.p_visible(h))

    @torch.no_grad()
    def gibbs(self, v, k=1, clamp=None, v_obs=None, collect=False):
        """
        k steps of block Gibbs. Visible and hidden units are conditionally
        independent given the other layer, so each layer is resampled in
        parallel; that is exact for an RBM.

        clamp : (B, n_visible) mask, 1 where the value in v_obs is held fixed.
        collect : also return the running mean of p(v=1), which is the
                  Monte-Carlo estimate of the conditional marginals.
        """
        acc = torch.zeros_like(v) if collect else None
        for _ in range(k):
            h = self.sample_hidden(v)
            pv = self.p_visible(h)
            v = torch.bernoulli(pv)
            if clamp is not None:
                v = torch.where(clamp > 0, v_obs, v)
            if collect:
                acc = acc + pv
        return (v, acc / k) if collect else v

    # ---- training ---- #

    def cd_loss(self, v_data, v_model):
        """
        Contrastive divergence objective. The gradient of this scalar is the
        CD estimate of the negative log-likelihood gradient. v_model must
        already be detached.
        """
        return self.free_energy(v_data).mean() - self.free_energy(v_model).mean()

    # ---- reconstruction ---- #

    @torch.no_grad()
    def reconstruct(self, v, hard=False):
        """
        One up-down pass using probabilities rather than samples.

        hard=False  p(v=1 | p(h|v)); the MSE-appropriate output
        hard=True   thresholded at 0.5; its 0-1 MSE equals the pixel error rate
        """
        pv = self.p_visible(self.p_hidden(v))
        return (pv > 0.5).float() if hard else pv

    def base_rate_params(self, kind="prior", data_bias=None):
        """
        Biases of the base-rate model A used by AIS. Model A has zero weights,
        so its partition function is available in closed form.

          'prior'    keep both bias vectors of the trained model
          'data'     visible biases from the smoothed data log-odds, hidden
                     biases zero, which leaves the hidden units free
          'uniform'  both bias vectors zero

        'prior' starts the annealing path from a model that already matches
        the trained model everywhere except the couplings, so the path is
        shorter and the weights stay better behaved.
        """
        if kind == "prior":
            return self.b_visible.detach().clone(), self.b_hidden.detach().clone()
        if kind == "data":
            if data_bias is None:
                raise ValueError("base_rate_type='data' needs data_bias")
            return data_bias.detach().clone(), torch.zeros_like(self.b_hidden)
        if kind == "uniform":
            return (torch.zeros_like(self.b_visible),
                    torch.zeros_like(self.b_hidden))
        raise ValueError(f"unknown base rate type: {kind}")

    def n_parameters(self):
        return sum(p.numel() for p in self.parameters())

    def n_free_parameters(self):
        return self.n_parameters()

    def describe(self):
        return (f"RBM: {self.n_visible} visible x {self.n_hidden} hidden\n"
                f"  parameters: {self.n_parameters():,}\n"
                f"  exact per-example free energy; log Z requires AIS")


# --------------------------------------------------------------------------- #
# general Boltzmann machine
# --------------------------------------------------------------------------- #

class BM(nn.Module):
    """
    Boltzmann machine with optional lateral connections.

      -E(v,h) = v^T W h + 0.5 v^T Wvv v + 0.5 h^T Whh h + b_v.v + b_h.h

    Wvv and Whh are symmetric with zero diagonal, enforced by construction.

    lateral : 'none'    reduces exactly to an RBM (useful as a control)
              'visible' Wvv only, a semi-restricted BM
              'hidden'  Whh only
              'both'    the full model

    Cost: a coupled layer is resampled one unit at a time, so a full sweep
    costs (n_visible + n_hidden) sequential steps with lateral='both'. Use
    gibbs_units for random-scan partial sweeps, which remain a valid Gibbs
    kernel, and keep full sweeps for AIS.
    """

    def __init__(self, n_visible=784, n_hidden=500, seed=0, w_scale=0.01,
                 lateral="both", lateral_scale=0.001, base_rates=None):
        super().__init__()
        if lateral not in ("none", "visible", "hidden", "both"):
            raise ValueError(f"unknown lateral: {lateral}")
        self.n_visible, self.n_hidden = n_visible, n_hidden
        self.lateral = lateral
        self.lateral_v = lateral in ("visible", "both")
        self.lateral_h = lateral in ("hidden", "both")

        g = torch.Generator().manual_seed(seed)
        self.W = nn.Parameter(
            torch.randn(n_visible, n_hidden, generator=g) * w_scale)
        self.b_hidden = nn.Parameter(torch.zeros(n_hidden))
        if base_rates is None:
            self.b_visible = nn.Parameter(torch.zeros(n_visible))
        else:
            p = base_rates.clamp(1e-3, 1 - 1e-3)
            self.b_visible = nn.Parameter(torch.log(p) - torch.log1p(-p))

        # Stored raw; only the strict upper triangle is ever used, so the
        # effective matrices are symmetric with zero diagonal by construction.
        self._Wvv = nn.Parameter(
            torch.randn(n_visible, n_visible, generator=g) * lateral_scale
            if self.lateral_v else torch.zeros(1, 1), requires_grad=self.lateral_v)
        self._Whh = nn.Parameter(
            torch.randn(n_hidden, n_hidden, generator=g) * lateral_scale
            if self.lateral_h else torch.zeros(1, 1), requires_grad=self.lateral_h)

    # ---- symmetrized laterals ---- #

    @property
    def Wvv(self):
        if not self.lateral_v:
            return None
        A = torch.triu(self._Wvv, diagonal=1)
        return A + A.t()

    @property
    def Whh(self):
        if not self.lateral_h:
            return None
        A = torch.triu(self._Whh, diagonal=1)
        return A + A.t()

    def lateral_norms(self):
        """
        Frobenius norm and mean absolute value of the intra-layer weights,
        alongside the inter-layer weights for scale.
        """
        out = {"W_fro": float(self.W.norm()),
               "W_abs_mean": float(self.W.abs().mean())}
        for name, M in (("Wvv", self.Wvv), ("Whh", self.Whh)):
            if M is None:
                out[f"{name}_fro"] = 0.0
                out[f"{name}_abs_mean"] = 0.0
            else:
                n = M.shape[0]
                off = n * (n - 1)
                out[f"{name}_fro"] = float(M.norm())
                out[f"{name}_abs_mean"] = float(M.abs().sum() / off)
        return out

    # ---- energy ---- #

    def neg_energy(self, v, h):
        """-E(v,h), per example. h may be continuous (mean-field means)."""
        out = (v * (h @ self.W.t())).sum(-1)
        if self.lateral_v:
            out = out + 0.5 * (v * (v @ self.Wvv)).sum(-1)
        if self.lateral_h:
            out = out + 0.5 * (h * (h @ self.Whh)).sum(-1)
        return out + v @ self.b_visible + h @ self.b_hidden

    # ---- mean field ---- #

    def mean_field(self, v, n_iter=50, damping=0.5, tol=1e-6):
        """
        Factorized q(h) = prod_j Bernoulli(mu_j), fixed point

            mu_j = sigmoid((W^T v)_j + b_h_j + (Whh mu)_j)

        Damped parallel updates. With lateral_h False this converges in one
        step to the exact posterior.
        """
        field = v @ self.W + self.b_hidden
        if not self.lateral_h:
            return torch.sigmoid(field)
        mu = torch.full_like(field, 0.5)
        for _ in range(n_iter):
            new = torch.sigmoid(field + mu @ self.Whh)
            new = damping * mu + (1 - damping) * new
            if (new - mu).abs().max() < tol:
                mu = new
                break
            mu = new
        return mu

    def mean_field_bound(self, v, n_iter=50, damping=0.5):
        """
        Lower bound on log sum_h exp(-E(v,h)):

            log sum_h exp(-E) >= E_q[-E(v,h)] + H(q)

        With lateral_h False the bound is tight and equals -F(v). With hidden
        laterals it is a strict lower bound, so

            log p(v) >= mean_field_bound(v) - log Z

        The AIS estimate of log Z is itself a stochastic under-estimate in
        expectation, which pushes the difference up, so the combination is not
        a strict lower bound on log p(v).
        """
        mu = self.mean_field(v, n_iter=n_iter, damping=damping)
        mu = mu.clamp(1e-9, 1 - 1e-9)
        entropy = -(mu * mu.log() + (1 - mu) * (1 - mu).log()).sum(-1)
        return self.neg_energy(v, mu) + entropy

    # ---- Gibbs ---- #

    @torch.no_grad()
    def gibbs_sweep(self, v, h, beta=1.0, base_bias=None, base_bias_h=None,
                    n_units=0, clamp=None, v_obs=None, generator=None,
                    collect=None):
        """
        One Gibbs sweep at inverse interpolation parameter `beta`.

        Layers without lateral weights are resampled in parallel, which is
        exact. Layers with lateral weights are updated one unit at a time, with
        the conditional field maintained incrementally so a sweep costs the
        same arithmetic as one matrix product.

        n_units : 0 uses every unit; a positive value does a random-scan
                  partial sweep over that many units per layer, which is still
                  a valid Gibbs kernel but mixes more slowly.
        base_bias : the (1-beta) base-rate term used by AIS; None during
                    ordinary sampling.
        collect : optional dict accumulating p(v=1) for marginal estimation.
        """
        dev = v.device

        # ---------------- visible ---------------- #
        field = beta * (h @ self.W.t() + self.b_visible)
        if self.lateral_v:
            field = field + beta * (v @ self.Wvv)
        if base_bias is not None:
            field = field + (1.0 - beta) * base_bias

        if not self.lateral_v:
            pv = torch.sigmoid(field)
            v = torch.bernoulli(pv, generator=generator)
            if clamp is not None:
                v = torch.where(clamp > 0, v_obs, v)
            if collect is not None:
                collect["pv"] = collect.get("pv", 0.0) + pv
                collect["n"] = collect.get("n", 0) + 1
        else:
            v = v.clone()
            Wvv = self.Wvv
            order = torch.randperm(self.n_visible, device=dev,
                                   generator=generator)
            if n_units:
                order = order[:n_units]
            pv_acc = torch.zeros_like(v) if collect is not None else None
            for i in order.tolist():
                if clamp is not None and bool(clamp[0, i] > 0):
                    continue          # observed unit, never resampled
                p = torch.sigmoid(field[:, i])
                new = torch.bernoulli(p, generator=generator)
                delta = new - v[:, i]
                v[:, i] = new
                field = field + beta * torch.outer(delta, Wvv[i])
                if pv_acc is not None:
                    pv_acc[:, i] = p
            if collect is not None:
                collect["pv"] = collect.get("pv", 0.0) + pv_acc
                collect["n"] = collect.get("n", 0) + 1

        # ---------------- hidden ---------------- #
        field = beta * (v @ self.W + self.b_hidden)
        if self.lateral_h:
            field = field + beta * (h @ self.Whh)
        if base_bias_h is not None:
            field = field + (1.0 - beta) * base_bias_h

        if not self.lateral_h:
            h = torch.bernoulli(torch.sigmoid(field), generator=generator)
        else:
            h = h.clone()
            Whh = self.Whh
            order = torch.randperm(self.n_hidden, device=dev,
                                   generator=generator)
            if n_units:
                order = order[:n_units]
            for j in order.tolist():
                p = torch.sigmoid(field[:, j])
                new = torch.bernoulli(p, generator=generator)
                delta = new - h[:, j]
                h[:, j] = new
                field = field + beta * torch.outer(delta, Whh[j])

        return v, h

    @torch.no_grad()
    def gibbs(self, v, h=None, k=1, **kw):
        if h is None:
            h = torch.bernoulli(self.mean_field(v))
        for _ in range(k):
            v, h = self.gibbs_sweep(v, h, **kw)
        return v, h

    # ---- training ---- #

    def cd_loss(self, v_data, v_model, h_model, mf_iter=50, mf_damping=0.5):
        """
        Positive phase uses mean-field posterior means, negative phase uses the
        persistent chain. v_model and h_model must be detached.
        """
        mu = self.mean_field(v_data, n_iter=mf_iter, damping=mf_damping).detach()
        return -self.neg_energy(v_data, mu).mean() + \
            self.neg_energy(v_model, h_model).mean()

    # ---- reconstruction ---- #

    @torch.no_grad()
    def reconstruct(self, v, hard=False, mf_iter=50):
        mu = self.mean_field(v, n_iter=mf_iter)
        field = mu @ self.W.t() + self.b_visible
        if self.lateral_v:
            field = field + v @ self.Wvv
        pv = torch.sigmoid(field)
        return (pv > 0.5).float() if hard else pv

    def base_rate_params(self, kind="prior", data_bias=None):
        """Biases of the base-rate model A; see RBM.base_rate_params."""
        if kind == "prior":
            return self.b_visible.detach().clone(), self.b_hidden.detach().clone()
        if kind == "data":
            if data_bias is None:
                raise ValueError("base_rate_type='data' needs data_bias")
            return data_bias.detach().clone(), torch.zeros_like(self.b_hidden)
        if kind == "uniform":
            return (torch.zeros_like(self.b_visible),
                    torch.zeros_like(self.b_hidden))
        raise ValueError(f"unknown base rate type: {kind}")

    def energy_entropy(self, v, n_iter=50, damping=0.5):
        """
        The two halves of the mean-field bound, reported separately:

            log p(v) >= E_q[-E(v,h)] + H(q) - log Z

        Returns (mean_neg_energy, mean_entropy). Their sum is
        mean_field_bound, and subtracting log Z gives the likelihood bound.
        """
        mu = self.mean_field(v, n_iter=n_iter, damping=damping)
        mu = mu.clamp(1e-9, 1 - 1e-9)
        entropy = -(mu * mu.log() + (1 - mu) * (1 - mu).log()).sum(-1)
        return self.neg_energy(v, mu), entropy

    def n_parameters(self):
        n = self.W.numel() + self.b_visible.numel() + self.b_hidden.numel()
        if self.lateral_v:
            n += self.n_visible * (self.n_visible - 1) // 2
        if self.lateral_h:
            n += self.n_hidden * (self.n_hidden - 1) // 2
        return n

    def n_free_parameters(self):
        return self.n_parameters()

    def describe(self):
        s = (f"BM [lateral={self.lateral}]: {self.n_visible} visible x "
             f"{self.n_hidden} hidden\n"
             f"  parameters: {self.n_parameters():,}  "
             f"(symmetric laterals, zero diagonal)\n")
        if self.lateral_h:
            s += ("  per-example term is INTRACTABLE; a mean-field lower "
                  "bound is used\n")
        else:
            s += "  per-example term is exact (no hidden laterals)\n"
        s += "  log Z requires AIS"
        if self.lateral_v or self.lateral_h:
            s += ("\n  Gibbs is single-site sequential in the coupled layer(s)")
        return s


# --------------------------------------------------------------------------- #
# shared helpers
# --------------------------------------------------------------------------- #

def all_states(n, device="cpu", dtype=torch.float32):
    """All 2^n binary vectors. Only for verification on small models."""
    if n > 22:
        raise ValueError(f"refusing to enumerate 2^{n} states")
    s = torch.tensor(list(itertools.product([0.0, 1.0], repeat=n)),
                     dtype=dtype, device=device)
    return s


def base_rate_bias(x, alpha=1.0):
    """
    Smoothed log-odds of the pixel frequencies, used to initialize the visible
    biases and as the AIS base-rate model. An unsmoothed frequency of zero
    would give an infinite bias.
    """
    n = x.shape[0]
    p = ((x.sum(0) + alpha) / (n + 2 * alpha)).clamp(1e-4, 1 - 1e-4)
    return torch.log(p) - torch.log1p(-p)
