"""Decision rule and metrics (proposal Sec. 7.4, 9).

Alarm (same rule for every model): the first bin in [t_burn, t_end) where
score >= theta. One alarm per sequence, no re-arming.

Hit window W (ms, or None for the original rule):
  * positive: TP iff the alarm falls in [t_end - W, t_end). An alarm before
    the window is a PREMATURE alarm and counts as a miss (FN); it is also
    reported separately as the premature rate.
  * negative: any alarm is a false alarm (FP).
With W=None any alarm before t_end on a positive is a TP (first run's rule).
"""
import numpy as np

T_BURN_MS = 100.0


def valid_mask(T, dt_ms, t_end):
    t = np.arange(T) * dt_ms
    return (t[None, :] >= T_BURN_MS) & (t[None, :] < t_end[:, None])


def seq_stats(score, dt_ms, t_end, label, window):
    """Per sequence: M_pre = max score before the hit window, M_all = max
    over the valid range. For a positive, theta gives a TP iff
    M_pre < theta <= M_all. For a negative, FP iff theta <= M_all."""
    T = score.shape[1]
    vm = valid_mask(T, dt_ms, t_end)
    sc = np.where(vm, score, -np.inf)
    m_all = sc.max(1)
    if window is None:
        m_pre = np.full(len(t_end), -np.inf)
    else:
        t = np.arange(T) * dt_ms
        pre = t[None, :] < (t_end[:, None] - window)
        m_pre = np.where(pre, sc, -np.inf).max(1)
    m_pre = np.where(label == 1, m_pre, -np.inf)
    return m_pre, m_all


def outcome(theta, m_pre, m_all, label):
    """alarm (any), hit (TP for pos), premature (pos alarm before window)."""
    alarm = m_all >= theta
    premature = (label == 1) & (m_pre >= theta)
    hit = (label == 1) & alarm & ~premature
    return alarm, hit, premature


def f1_counts(theta, m_pre, m_all, label):
    alarm, hit, prem = outcome(theta, m_pre, m_all, label)
    tp = np.sum(hit); fp = np.sum(alarm & (label == 0))
    fn = np.sum(label == 1) - tp; tn = np.sum(~alarm & (label == 0))
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return dict(f1=f1, precision=prec, recall=rec, accuracy=(tp + tn) / len(label),
                tp=int(tp), fp=int(fp), fn=int(fn), tn=int(tn))


def best_theta(m_pre, m_all, label):
    """theta maximizing F1 (val only). Candidates: every M value (+ tiny
    offset above M_pre so a theta can sit just above a premature peak)."""
    c = np.concatenate([m_all, np.nextafter(m_pre, np.inf)])
    c = np.unique(c[np.isfinite(c)])
    best = (-1.0, np.inf)
    for th in c:
        f = f1_counts(th, m_pre, m_all, label)["f1"]
        if f > best[0] + 1e-12 or (abs(f - best[0]) < 1e-12 and th > best[1]):
            best = (f, th)
    return best[1], best[0]


def first_crossing(score, theta, dt_ms, t_end):
    m = valid_mask(score.shape[1], dt_ms, t_end)
    hit = (score >= theta) & m
    det = hit.any(1)
    first = np.where(det, hit.argmax(1), -1)
    return det, np.where(det, first * dt_ms, np.nan), first


def metrics(out, theta, d, idx, dt_ms, window=None):
    """Full metric set for sequences idx given simulate() output on idx."""
    label = d["label"][idx]; ct = d["coll_type"][idx].astype(str); t_end = d["t_end"][idx]
    m_pre, m_all = seq_stats(out["score"], dt_ms, t_end, label, window)
    alarm, hit, prem = outcome(theta, m_pre, m_all, label)
    m = f1_counts(theta, m_pre, m_all, label)
    det, t_det, first = first_crossing(out["score"], theta, dt_ms, t_end)
    for c in ("none", "none_with_traffic", "none_with_crossing"):
        sel = ct == c
        m[f"far_{c}"] = float(alarm[sel].mean()) if sel.any() else np.nan
    m["far"] = float(alarm[label == 0].mean()) if (label == 0).any() else np.nan
    m["premature"] = float(prem[label == 1].mean()) if (label == 1).any() else np.nan
    warn = (t_end - t_det)[hit]
    m["warn_ms_median"] = float(np.median(warn)) if hit.any() else np.nan
    m["warn_ms_mean"] = float(np.mean(warn)) if hit.any() else np.nan
    vm = valid_mask(out["spikes"].shape[1], dt_ms, t_end)
    m["spikes_per_seq"] = float((out["spikes"] * vm).sum(1).mean())
    for c in ("cars", "pedestrian"):
        sel = np.char.startswith(ct, c)
        m[f"recall_{c}"] = float(hit[sel].mean()) if sel.any() else np.nan
    rh = np.full(len(idx), -1)
    for i in np.where(det)[0]:
        rh[i] = int(out["region_rate"][i, first[i]].argmax())
    m["_r_hat"] = rh; m["_det"] = hit | (alarm & (label == 0)); m["_t_det"] = t_det
    return m


def f1_from(det, label):
    """F1 from a per-sequence boolean 'correctly-positive-call' vector."""
    tp = np.sum(det & (label == 1)); fp = np.sum(det & (label == 0))
    fn = np.sum(~det & (label == 1))
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    return dict(f1=2 * prec * rec / (prec + rec) if prec + rec else 0.0)
