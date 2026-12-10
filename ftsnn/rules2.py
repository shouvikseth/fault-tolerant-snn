"""v2 recovery rules: a ladder of how much healthy-network state each rule stores.

  A/B/C/D  (homeostasis.py)  per-neuron firing rate r*            1 scalar / neuron
  R  oracle rescale           H2 gain = 1/(1-p)                    knows p (oracle)
  M  mean+variance matching   mean and std of each H2 neuron's     2 scalars / neuron
                              input drive u_i = sum_j W_ij s_j
  E  covariance redistribution  H1 second-moment matrix K = E[s s^T]  H1 x H1 matrix
                              (closed-form least squares: re-route a lost input's
                              contribution onto survivors that predict it)
  EM E followed by M
  F  self-distillation        the healthy network itself (teacher), unlabeled data
  P  readout probe            labels, readout weights only (diagnostic)
  FT full fine-tuning         labels, all weights (upper bound; experiment.finetune)

All rules except P and FT are label-free. R, M, E, EM are closed-form and are
recomputed from the healthy reference at every damage level (no carry-over);
F, P, FT carry their weight changes over, like the injury.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


# --------------------------------------------------------------------- stats
@torch.no_grad()
def healthy_stats(model, ds, indices, batch_size, device):
    """One pass over unlabeled calibration samples of the healthy net.

    Returns
      mu, sd : [H2] mean / std of the H2 input drive u(t) = W2 s1(t) over
               samples x time steps
      K      : [H1+1, H1+1] second-moment matrix of [s1(t), 1] (H1 spikes
               per step plus a constant), for least-squares redistribution
      counts : [N, H2] per-sample H2 spike counts (for CKA reference)
    """
    acc = DriveStats(model)
    counts = []
    for x, _ in ds.batches(batch_size, indices=indices, device=device):
        acc.reset_batch()
        _, c = model(x, hook=acc.hook)
        counts.append(c["h2"].cpu())
    mu, sd = acc.mean_std()
    return dict(mu=mu, sd=sd, K=acc.K / acc.n, counts=torch.cat(counts))


class DriveStats:
    """Hook accumulating H2 drive moments and the H1 spike second moment."""

    def __init__(self, model, want_K=True):
        self.model = model
        H1 = model.neuron_mask.numel()
        H2 = model.l2.W.shape[0]
        dev = model.l2.W.device
        self.s = torch.zeros(H2, device=dev, dtype=torch.float64)
        self.ss = torch.zeros(H2, device=dev, dtype=torch.float64)
        self.want_K = want_K
        self.K = torch.zeros(H1 + 1, H1 + 1, device=dev, dtype=torch.float64)
        self.n = 0

    def reset_batch(self):
        self.W2 = (self.model.l2.W * self.model.syn_mask).detach()

    def hook(self, t, s1, s2):
        u = (s1 @ self.W2.t()).double()
        self.s += u.sum(0)
        self.ss += (u * u).sum(0)
        if self.want_K:
            z = torch.cat([s1, s1.new_ones(s1.shape[0], 1)], 1).double()
            self.K += z.t() @ z
        self.n += s1.shape[0]

    def mean_std(self):
        mu = self.s / self.n
        var = (self.ss / self.n - mu * mu).clamp(min=0)
        return mu.float(), var.sqrt().float()


# --------------------------------------------------------------------- rules
def reset_l2(model, W2_healthy):
    model.l2.W.data.copy_(W2_healthy)
    model.l2.gain.fill_(1.0)
    model.l2.bias.fill_(0.0)


@torch.no_grad()
def apply_rescale(model, p):
    """R: oracle dropout-style rescale of H2 input by 1/(1-p)."""
    model.l2.gain.fill_(1.0 / max(1e-6, 1.0 - p))


@torch.no_grad()
def apply_meanvar(model, stats, ds, gen, n_batches, batch_size, device, eps=1e-6):
    """M: per H2 neuron, measure the damaged drive's mean/std on unlabeled
    data, then set gain g = sd*/sd' and bias b = mu* - g mu' so that the
    neuron's input drive has its healthy mean and variance again (REPAIR /
    AdaBN analogue; local to the neuron)."""
    model.l2.gain.fill_(1.0)
    model.l2.bias.fill_(0.0)
    acc = DriveStats(model, want_K=False)
    it = ds.batches(batch_size, shuffle=True, generator=gen, device=device)
    for _ in range(n_batches):
        try:
            x, _ = next(it)
        except StopIteration:
            it = ds.batches(batch_size, shuffle=True, generator=gen, device=device)
            x, _ = next(it)
        acc.reset_batch()
        model(x, hook=acc.hook)
    mu_d, sd_d = acc.mean_std()
    ok = (sd_d > eps) & (stats["sd"].to(sd_d.device) > eps)
    g = torch.where(ok, stats["sd"].to(sd_d.device) / sd_d.clamp(min=eps),
                    torch.ones_like(sd_d)).clamp(0.1, 10.0)
    b = stats["mu"].to(sd_d.device) - g * mu_d
    model.l2.gain.copy_(g)
    model.l2.bias.copy_(b)


@torch.no_grad()
def apply_redistribution(model, W2_healthy, K, ridge, damage):
    """E: least-squares redistribution of lost H1->H2 inputs.

    For lost inputs D and surviving inputs S of an H2 neuron (with a constant
    term appended to S), predict the lost spikes from the survivors,
        s_D(t) ~ B^T [s_S(t); 1],  B = (K_SS + ridge I)^-1 K_SD,
    and fold the lost weights onto the survivors: w_S += B w_D (last row of
    B w_D becomes an input bias). This is the label-free minimiser of
    E_t ||W_S' s_S + b - W s||^2, i.e. it reconstructs the healthy H2 input
    current from what is left, using only the stored H1 correlation K.
    """
    H1 = model.neuron_mask.numel()
    W = W2_healthy.double()                       # [H2, H1]
    K = K.double().to(W.device)
    lam = ridge * torch.diagonal(K)[:H1].mean()
    newW = W.clone()
    bias = torch.zeros(W.shape[0], dtype=torch.float64, device=W.device)
    if damage == "neuron":
        alive = model.neuron_mask.bool()
        groups = [(torch.arange(W.shape[0], device=W.device), alive)]
    else:
        groups = [(torch.tensor([i], device=W.device), model.syn_mask[i].bool())
                  for i in range(W.shape[0])]
    for rows, alive in groups:
        S = torch.cat([alive.nonzero().flatten(), torch.tensor([H1], device=W.device)])
        D = (~alive).nonzero().flatten()
        if len(D) == 0:
            continue
        Kss = K[S][:, S] + lam * torch.eye(len(S), dtype=K.dtype, device=K.device)
        Kss[-1, -1] -= lam                         # don't shrink the constant term
        B = torch.linalg.solve(Kss, K[S][:, D])    # [|S|, |D|]
        add = W[rows][:, D] @ B.t()                # [rows, |S|]
        newW[rows[:, None], S[:-1][None, :]] += add[:, :-1]
        bias[rows] += add[:, -1]
    model.l2.W.data.copy_(newW.float())
    model.l2.bias.copy_(bias.float())


def distill(model, teacher, ds, n_batches, batch_size, lr, gen, device, T=1.0):
    """F: label-free self-distillation from the healthy network's outputs."""
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    model.train()
    it = ds.batches(batch_size, shuffle=True, generator=gen, device=device)
    for _ in range(n_batches):
        try:
            x, _ = next(it)
        except StopIteration:
            it = ds.batches(batch_size, shuffle=True, generator=gen, device=device)
            x, _ = next(it)
        with torch.no_grad():
            tl, _ = teacher(x)
        sl, _ = model(x)
        loss = F.kl_div(F.log_softmax(sl / T, 1), F.softmax(tl / T, 1),
                        reduction="batchmean") * T * T
        opt.zero_grad()
        loss.backward()
        opt.step()
    model.eval()


def readout_probe(model, ds, n_batches, batch_size, lr, gen, device):
    """P: labels, but only the readout weights learn (diagnostic: is the
    class information still present in the damaged H2 code?)."""
    opt = torch.optim.Adam([model.out], lr=lr)
    model.eval()                                   # no dropout; only readout moves
    it = ds.batches(batch_size, shuffle=True, generator=gen, device=device)
    for _ in range(n_batches):
        try:
            x, y = next(it)
        except StopIteration:
            it = ds.batches(batch_size, shuffle=True, generator=gen, device=device)
            x, y = next(it)
        logits, _ = model(x)
        loss = F.cross_entropy(logits, y)
        opt.zero_grad()
        loss.backward()
        opt.step()


# ------------------------------------------------------------------- metrics
def linear_cka(X, Y):
    """Linear CKA between [N, d1] and [N, d2] representations."""
    X = X.double() - X.double().mean(0)
    Y = Y.double() - Y.double().mean(0)
    hsic = (X.t() @ Y).pow(2).sum()
    nx = (X.t() @ X).pow(2).sum().sqrt()
    ny = (Y.t() @ Y).pow(2).sum().sqrt()
    return float(hsic / (nx * ny + 1e-12))
