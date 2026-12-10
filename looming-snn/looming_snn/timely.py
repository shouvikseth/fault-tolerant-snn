"""Timely-warning scoring (round 4).

Alarm events are RISING EDGES of score >= theta (the detector re-arms once the
score falls back below theta). Times are bin start times, 10 ms bins.

  startup period  [0, T_S)          alarms here are counted separately
  scored period   [T_S, t_eff)      t_eff = collision time (positives) or
                                    end of recording (negatives)
Positives (one outcome each, from the FIRST post-startup alarm):
  timely  alarm in [max(T_S, t_end - W), t_end)
  early   alarm in [T_S, t_end - W)
  miss    no post-startup alarm
  lead time = t_end - alarm time, for timely alarms
Negatives:
  false alarms per minute = post-startup alarms / scored minutes (all alarms
  counted, not just the first), plus the fraction with >= 1 false alarm.
F1_timely uses TP = timely, FN = early + miss, FP = negatives with >= 1
post-startup alarm.
"""
import numpy as np

T_S = 300.0  # ms, see RESULTS.md round 4 for how it was chosen
HOLD = 1000.0  # ms: once raised, an alarm holds for 1 s; crossings inside the
               # hold are the same alarm (stops flicker around theta from
               # inflating false alarms per minute)


def rising_edges(score, theta):
    ab = score >= theta
    prev = np.zeros_like(ab); prev[:, 1:] = ab[:, :-1]
    return ab & ~prev


def apply_hold(edge, hold_bins):
    if hold_bins <= 1:
        return edge
    out = np.zeros_like(edge)
    for i in np.nonzero(edge.any(1))[0]:
        last = -10**9
        for k in np.nonzero(edge[i])[0]:
            if k - last >= hold_bins:
                out[i, k] = True; last = k
    return out


def score_timely(score, theta, label, t_end, t_eff, window, dt_ms=10.0, t_s=T_S, hold=HOLD):
    S, T = score.shape
    t = np.arange(T) * dt_ms
    edge_raw = rising_edges(score, theta)
    edge = apply_hold(edge_raw, int(round(hold / dt_ms)))
    in_rec = t[None, :] < t_eff[:, None]
    startup = edge & in_rec & (t[None, :] < t_s)
    post = edge & in_rec & (t[None, :] >= t_s)
    has_post = post.any(1)
    first = np.where(has_post, post.argmax(1) * dt_ms, np.nan)
    pos = label == 1; neg = ~pos
    w_start = np.maximum(t_s, t_end - window)
    timely = pos & has_post & (first >= w_start)
    early = pos & has_post & (first < w_start)
    miss = pos & ~has_post
    lead = (t_end - first)[timely]
    n_tp = timely.sum(); n_fn = early.sum() + miss.sum()
    fp_seq = neg & has_post
    n_fp = fp_seq.sum()
    prec = n_tp / (n_tp + n_fp) if n_tp + n_fp else 0.0
    rec = n_tp / (n_tp + n_fn) if n_tp + n_fn else 0.0
    minutes = np.clip(t_eff[neg] - t_s, 0, None).sum() / 60000.0
    return dict(
        n_pos=int(pos.sum()), n_neg=int(neg.sum()),
        timely=float(timely.sum() / pos.sum()), early=float(early.sum() / pos.sum()),
        miss=float(miss.sum() / pos.sum()),
        lead_ms_median=float(np.median(lead)) if len(lead) else np.nan,
        lead_ms_p25=float(np.percentile(lead, 25)) if len(lead) else np.nan,
        fa_per_min=float(post[neg].sum() / minutes) if minutes else np.nan,
        fa_per_min_nohold=float((edge_raw & in_rec & (t[None, :] >= t_s))[neg].sum() / minutes) if minutes else np.nan,
        neg_with_fa=float(fp_seq.sum() / neg.sum()),
        startup_pos=float(startup[pos].any(1).mean()), startup_neg=float(startup[neg].any(1).mean()),
        precision=float(prec), recall_timely=float(rec),
        f1_timely=float(2 * prec * rec / (prec + rec)) if prec + rec else 0.0)
