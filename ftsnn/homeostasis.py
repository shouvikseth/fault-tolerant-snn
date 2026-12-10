"""Local, label-free homeostatic rules (proposal Section 4.2).

Each neuron i keeps a running firing-rate estimate (Eq. 5):
    r_hat_i(t+1) = lam * r_hat_i(t) + (1 - lam) * s_i(t)
and, depending on the rule,
    threshold (Eq. 6): V_th,i += eta_th * (r_hat_i - r*_i)
    scaling   (Eq. 7): w_ij   *= 1 + eta_w * (r*_i - r_hat_i) / r*_i
Rates are in spikes per time step. s_i(t) is the neuron's spike averaged over
the samples running in parallel in the batch (each batch element is an
independent unlabeled presentation, so this is an unbiased, still purely
local, estimate of the neuron's own rate).

Only neurons that are alive and were active in the healthy network
(r*_i >= r_min) adapt: a removed neuron has no output to regulate, and a
neuron that never fired has no meaningful target (and Eq. 7 divides by r*).
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

RULES = {
    "A": dict(threshold=False, scaling=False, name="No adaptation"),
    "B": dict(threshold=True, scaling=False, name="Threshold adaptation"),
    "C": dict(threshold=False, scaling=True, name="Synaptic scaling"),
    "D": dict(threshold=True, scaling=True, name="Threshold + scaling"),
}


@dataclass
class HomeostasisConfig:
    eta_th: float = 0.1        # threshold units per (spike/step) of rate error
    eta_w: float = 2e-3        # fractional gain change per step per unit relative error
    lam: float = 0.99          # EMA factor (Eq. 5); ~100-step memory = one SHD sample
    r_min: float = 1e-3        # neurons below this healthy rate do not adapt
    vth_min: float = 0.05      # keep thresholds positive
    gain_min: float = 0.1
    gain_max: float = 10.0
    layers: tuple = ("h1", "h2")
    affected: str = "h2"       # layer whose rate error defines E_rate (Eq. 9)


class Homeostasis:
    """Holds r_hat and r* for each layer; `hook` plugs into SNN.forward."""

    def __init__(self, model, targets: dict, cfg: HomeostasisConfig,
                 threshold: bool, scaling: bool):
        self.model, self.cfg = model, cfg
        self.threshold, self.scaling = threshold, scaling
        self.rstar = {k: v.clone() for k, v in targets.items()}
        # Start from the healthy state: damage then pulls r_hat away from r*.
        self.rhat = {k: v.clone() for k, v in targets.items()}
        self.steps = 0
        self.trace = []            # E_rate of the affected layer per step

    def eligible(self, layer: str) -> torch.Tensor:
        e = (self.rstar[layer] >= self.cfg.r_min).float()
        if layer == "h1":
            e = e * self.model.neuron_mask
        return e

    def rate_error(self, layer: str, rates: torch.Tensor) -> float:
        return relative_rate_error(rates, self.rstar[layer], self.eligible(layer))

    @torch.no_grad()
    def hook(self, t: int, s1: torch.Tensor, s2: torch.Tensor):
        c = self.cfg
        spikes = {"h1": s1.mean(0), "h2": s2.mean(0)}
        for name, layer in self.model.layers().items():
            self.rhat[name].mul_(c.lam).add_((1 - c.lam) * spikes[name])
            if name not in c.layers:
                continue
            e = self.eligible(name)
            err = self.rhat[name] - self.rstar[name]
            if self.threshold:
                layer.vth.add_(c.eta_th * err * e).clamp_(min=c.vth_min)
            if self.scaling:
                rel = -err / self.rstar[name].clamp(min=c.r_min)
                layer.gain.mul_(1 + c.eta_w * rel * e).clamp_(c.gain_min, c.gain_max)
        self.trace.append(self.rate_error(c.affected, self.rhat[c.affected]))
        self.steps += 1


def relative_rate_error(rates, rstar, mask) -> float:
    """Eq. 9: mean_i |r_i - r*_i| / r*_i over the masked neurons."""
    m = mask > 0
    if m.sum() == 0:
        return float("nan")
    return float(((rates[m] - rstar[m]).abs() / rstar[m]).mean())


@torch.no_grad()
def measure_rates(model, dataset, indices, batch_size, device):
    """Mean spikes per step for each neuron, over the given samples (frozen net)."""
    tot = {"h1": 0.0, "h2": 0.0}
    n = 0
    for x, _ in dataset.batches(batch_size, indices=indices, device=device):
        _, c = model(x)
        for k in tot:
            tot[k] = tot[k] + c[k].sum(0)
        n += x.shape[0]
    return {k: (v / (n * dataset.nb_steps)).cpu() for k, v in tot.items()}


@torch.no_grad()
def run_recovery(model, homeo: Homeostasis, dataset, n_batches, batch_size,
                 generator, device):
    """Adaptation window: present unlabeled training samples, rules run online."""
    it = dataset.batches(batch_size, shuffle=True, generator=generator, device=device)
    for k in range(n_batches):
        try:
            x, _ = next(it)
        except StopIteration:
            it = dataset.batches(batch_size, shuffle=True, generator=generator,
                                 device=device)
            x, _ = next(it)
        model(x, hook=homeo.hook)
