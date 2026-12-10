"""Nested, progressive damage (Section 4.3 / 7.3).

A single random permutation per seed decides removal order, so the neurons
removed at 20% include those removed at 10%. All conditions share the masks
for a given seed.
"""
from __future__ import annotations

import torch

DEFAULT_LEVELS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]


class NestedDamage:
    def __init__(self, model, kind: str, seed: int):
        self.kind = kind
        g = torch.Generator().manual_seed(seed)
        if kind == "neuron":
            n = model.neuron_mask.numel()
        elif kind == "synapse":
            n = model.syn_mask.numel()
        else:
            raise ValueError(kind)
        self.order = torch.randperm(n, generator=g)
        self.n = n

    def apply(self, model, p: float):
        k = int(round(p * self.n))
        if self.kind == "neuron":
            m = torch.ones(self.n)
            m[self.order[:k]] = 0
            model.neuron_mask.copy_(m.to(model.neuron_mask.device))
        else:
            m = torch.ones(self.n)
            m[self.order[:k]] = 0
            model.syn_mask.copy_(m.view_as(model.syn_mask).to(model.syn_mask.device))
