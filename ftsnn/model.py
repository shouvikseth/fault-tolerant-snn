"""Feed-forward LIF SNN: 700 -> H1 -> H2 -> 20 (report Sec. 3.2), surrogate-gradient trained.

Per-neuron state that homeostasis may change lives in buffers, not parameters:
  vth  : firing threshold (Eq. 6 acts on this)
  gain : multiplicative scale on ALL incoming weights of the neuron (Eq. 7).
         gain_i * W_i,: is exactly "scale every incoming weight of neuron i",
         but lets us precompute W x for the input layer.
Damage lives in buffers too:
  neuron_mask (H1 only): 0 = removed neuron, its output spikes are zeroed (Eq. 4)
  syn_mask    (H1->H2) : 0 = removed synapse (secondary damage model)
"""
from __future__ import annotations

import math
from typing import Callable, Optional

import torch
import torch.nn as nn


class SurrogateSpike(torch.autograd.Function):
    """Heaviside forward, fast-sigmoid derivative backward (Zenke & Ganguli)."""
    scale = 10.0

    @staticmethod
    def forward(ctx, v):
        ctx.save_for_backward(v)
        return (v > 0).float()

    @staticmethod
    def backward(ctx, grad):
        (v,) = ctx.saved_tensors
        return grad / (SurrogateSpike.scale * v.abs() + 1.0) ** 2


spike_fn = SurrogateSpike.apply


class LIFLayer(nn.Module):
    def __init__(self, n_in: int, n_out: int, weight_scale: float):
        super().__init__()
        self.W = nn.Parameter(torch.randn(n_out, n_in) * weight_scale / math.sqrt(n_in))
        self.register_buffer("vth", torch.ones(n_out))
        self.register_buffer("gain", torch.ones(n_out))
        # Additive per-neuron input bias, used only by the v2 mean/variance
        # matching rule (ftsnn.rules2). Non-persistent: old checkpoints load.
        self.register_buffer("bias", torch.zeros(n_out), persistent=False)


class SNN(nn.Module):
    def __init__(self, n_in=700, h1=256, h2=128, n_out=20, dt=1e-2,
                 tau_mem=20e-3, tau_syn=5e-3, weight_scale=1.0, h1_dropout=0.0):
        super().__init__()
        self.mem_decay = math.exp(-dt / tau_mem)
        self.syn_decay = math.exp(-dt / tau_syn)
        self.l1 = LIFLayer(n_in, h1, weight_scale)
        self.l2 = LIFLayer(h1, h2, weight_scale)
        self.out = nn.Parameter(torch.randn(n_out, h2) * weight_scale / math.sqrt(h2))
        self.register_buffer("neuron_mask", torch.ones(h1))
        self.register_buffer("syn_mask", torch.ones(h2, h1))
        # Training-time H1 neuron dropout (one mask per sample, fixed across
        # time steps, so it mimics neuron death). Off in eval mode.
        self.h1_dropout = h1_dropout
        self.config = dict(n_in=n_in, h1=h1, h2=h2, n_out=n_out, dt=dt,
                           tau_mem=tau_mem, tau_syn=tau_syn, weight_scale=weight_scale,
                           h1_dropout=h1_dropout)

    def layers(self):
        return {"h1": self.l1, "h2": self.l2}

    def forward(self, x: torch.Tensor,
                hook: Optional[Callable[[int, torch.Tensor, torch.Tensor], None]] = None):
        """x: [B, T, n_in] binary spikes.

        Returns logits [B, n_out] (max over time of the non-spiking readout
        membrane) and per-sample spike counts {'h1': [B,H1], 'h2': [B,H2]}.
        `hook(t, s1, s2)` is called after every time step (used by homeostasis);
        it may modify vth / gain in place, affecting the following steps.
        """
        B, T, _ = x.shape
        a, b = self.syn_decay, self.mem_decay
        cur1 = x @ self.l1.W.t()                     # [B,T,H1], gain applied per step
        W2 = self.l2.W * self.syn_mask
        H1, H2 = cur1.shape[-1], W2.shape[0]
        z = x.new_zeros
        i1, v1, i2, v2 = z(B, H1), z(B, H1), z(B, H2), z(B, H2)
        io, vo = z(B, self.out.shape[0]), z(B, self.out.shape[0])
        c1, c2 = z(B, H1), z(B, H2)
        vmax = None
        mask1 = self.neuron_mask
        if self.training and self.h1_dropout > 0:
            keep = 1.0 - self.h1_dropout
            mask1 = mask1 * torch.bernoulli(x.new_full((B, H1), keep)) / keep
        for t in range(T):
            s1 = spike_fn(v1 - self.l1.vth)
            r1 = s1.detach()
            s1 = s1 * mask1
            i1 = a * i1 + self.l1.gain * cur1[:, t] + self.l1.bias
            v1 = (b * v1 + i1) * (1 - r1)

            s2 = spike_fn(v2 - self.l2.vth)
            r2 = s2.detach()
            i2 = a * i2 + self.l2.gain * (s1 @ W2.t()) + self.l2.bias
            v2 = (b * v2 + i2) * (1 - r2)

            io = a * io + s2 @ self.out.t()
            vo = b * vo + io
            vmax = vo if vmax is None else torch.maximum(vmax, vo)
            c1 = c1 + s1
            c2 = c2 + s2
            if hook is not None:
                hook(t, s1.detach(), s2.detach())
        return vmax, {"h1": c1, "h2": c2}

    # --- convenience -----------------------------------------------------
    def reset_homeostatic_state(self):
        for l in self.layers().values():
            l.vth.fill_(1.0)
            l.gain.fill_(1.0)
            l.bias.fill_(0.0)

    def save(self, path: str, extra: dict | None = None):
        torch.save({"config": self.config, "state": self.state_dict(),
                    "extra": extra or {}}, path)

    @classmethod
    def load(cls, path: str, map_location="cpu"):
        ck = torch.load(path, map_location=map_location, weights_only=False)
        m = cls(**ck["config"])
        m.load_state_dict(ck["state"])
        return m, ck.get("extra", {})
