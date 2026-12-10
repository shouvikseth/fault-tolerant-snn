"""Spatial LIF SNN with optional activity-dependent threshold (proposal Sec. 7).

Layer: one LIF neuron per grid cell (GY x GX = 108 by default), fed by that
cell's event count (ON+OFF merged; fixed choice, shared by both models).
Regions R_k are groups of grid columns (default 3: left/center/right).

Per time bin (dt = 5 ms):
  V   <- beta * V + w * x(t)                       (leaky integration, Eq. 2)
  th  <- Vth0 + alpha * A                          (Eq. 4; alpha=0 is Model A)
  S   <- floor(V / th)  (spike count this bin, capped at s_max)
  V   <- V - S * th                                (reset by subtraction)
  A   <- lam * A + (1 - lam) * S                   (Eq. 5)

Model C (kappa > 0) replaces the constant baseline with a slow homeostatic one
that can go BELOW Vth0 when a neuron has been quiet:
  H      <- lam_h * H + (1 - lam_h) * S            (slow own-spike trace)
  V_base  = Vth0 * clip(exp(kappa * (H - h*) / h*), base_min, base_max)
  th      = V_base + alpha * A
H starts at h* so every model starts at V_base = Vth0. kappa=0 is Model B.
Blackout gate (gate_ratio > 0): pause H and hold V_base while the summed
input over the whole sensor is below gate_ratio x its recent average.
Rate-limited variant (down_rate = rho > 0):
  V_base(t) = max(target(t), V_base(t-1) * (1 - rho))
so the baseline can only fall slowly (half-life ln2/rho bins) but rises freely.
S is a count rather than {0,1} because a 5 ms bin stands in for several
simulator steps; with s_max=1 this is the plain binary LIF of the proposal.

Readout (identical for both models): region rate r_k(t) = mean spikes per
neuron in region k, smoothed with an exponential filter (tau_out). Looming
score s(t) = max_k r_k(t); argmax_k is the strongest region r_hat (Eq. 7).
"""
from dataclasses import dataclass, field
import numpy as np
from .data import GX, GY


@dataclass
class SNNParams:
    vth0: float = 10.0
    alpha: float = 0.0          # absolute units (proposal: multiple of vth0)
    lam: float = 0.95           # adaptation trace decay per bin
    tau_m_ms: float = 20.0
    tau_out_ms: float = 25.0
    w: float = 1.0
    s_max: int = 50
    n_regions: int = 3
    dt_ms: float = 10.0
    # Model C (bidirectional / homeostatic baseline). kappa=0 disables it.
    kappa: float = 0.0          # strength of the slow baseline adjustment
    h_target: float = 0.05      # target spikes per bin per neuron
    lam_h: float = 0.99         # slow trace decay per bin (0.99 -> ~1 s)
    base_min: float = 1 / 16   # clamp on V_base / Vth0
    base_max: float = 16.0
    down_rate: float = 0.0      # >0: V_base may fall by at most this fraction
                                # per bin (rising is unrestricted); 0 = off
    # Blackout gate (round 9). gate_ratio > 0 turns it on: when the whole-
    # sensor input G(t) falls below gate_ratio * R(t), R = recent average of
    # G (time constant gate_tau_ms, updated only on ungated bins), the slow
    # trace H is paused and V_base is held. A gate lasts at most gate_max_ms,
    # after which R is reset to the new level (a sustained drop is accepted
    # as the new normal and homeostasis resumes).
    gate_ratio: float = 0.0
    gate_tau_ms: float = 300.0
    gate_max_ms: float = 300.0


def region_index(n_regions, gx=GX, gy=GY):
    """cell -> region id; regions are vertical strips of columns."""
    col = np.tile(np.arange(gx), gy)
    return np.minimum(col * n_regions // gx, n_regions - 1)


def simulate(x, p: SNNParams, return_traces=False):
    """x: [S, T, N] input counts (float). Returns dict of per-step outputs.

    score [S, T], region_rate [S, T, R], spikes_total [S, T]
    """
    S, T, N = x.shape
    beta = np.exp(-p.dt_ms / p.tau_m_ms)
    gamma = np.exp(-p.dt_ms / p.tau_out_ms)
    reg = region_index(p.n_regions)
    M = np.zeros((N, p.n_regions), dtype=np.float32)
    M[np.arange(N), reg] = 1.0 / np.bincount(reg)[reg]
    V = np.zeros((S, N), np.float32); A = np.zeros((S, N), np.float32)
    H = np.full((S, N), p.h_target, np.float32)
    base_prev = np.full((S, N), p.vth0, np.float32)
    if p.gate_ratio > 0:
        G = x.sum(2)                                   # [S, T] global input
        Rg = G[:, 0].astype(np.float64).copy()
        g_r = np.exp(-p.dt_ms / p.gate_tau_ms)
        gate_len = np.zeros(S, np.int64)
        gmax = int(round(p.gate_max_ms / p.dt_ms))
        n_gated = np.zeros(S, np.int64)
    R = np.zeros((S, p.n_regions), np.float32)
    score = np.zeros((S, T), np.float32)
    rr = np.zeros((S, T, p.n_regions), np.float32)
    spk = np.zeros((S, T), np.float32)
    thr_tr = np.zeros((S, T), np.float32) if return_traces else None
    for t in range(T):
        V = beta * V + p.w * x[:, t]
        gated = None
        if p.kappa > 0 and p.gate_ratio > 0:
            g = G[:, t]
            gated = (g < p.gate_ratio * Rg) & (gate_len < gmax)
            over = (g < p.gate_ratio * Rg) & (gate_len >= gmax)
            Rg = np.where(over, g, np.where(gated, Rg, g_r * Rg + (1 - g_r) * g))
            gate_len = np.where(gated, gate_len + 1, 0)
            n_gated += gated
        if p.kappa > 0:
            base = p.vth0 * np.clip(np.exp(p.kappa * (H - p.h_target) / p.h_target),
                                    p.base_min, p.base_max)
            if p.down_rate > 0:
                base = np.maximum(base, base_prev * (1 - p.down_rate))
            if gated is not None:
                base = np.where(gated[:, None], base_prev, base)
            base_prev = base
            th = base + p.alpha * A
        else:
            th = p.vth0 + p.alpha * A
        s = np.minimum(np.floor(V / th), p.s_max)
        V = V - s * th
        A = p.lam * A + (1 - p.lam) * s
        if p.kappa > 0:
            H_new = p.lam_h * H + (1 - p.lam_h) * s
            H = H_new if gated is None else np.where(gated[:, None], H, H_new)
        R = gamma * R + (1 - gamma) * (s @ M)
        rr[:, t] = R
        score[:, t] = R.max(1)
        spk[:, t] = s.sum(1)
        if return_traces:
            thr_tr[:, t] = th.mean(1)
    out = dict(score=score, region_rate=rr, spikes=spk)
    if p.kappa > 0 and p.gate_ratio > 0:
        out["gated_frac"] = n_gated / T
    if return_traces:
        out["thr"] = thr_tr
    return out
