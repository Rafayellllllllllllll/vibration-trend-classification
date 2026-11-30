#!/usr/bin/env python3
"""Classify a vibration amplitude series and estimate the onset of a change.

Reads UTF-8 JSON from MAKEFUN_INPUT_DIR and writes a UTF-8 JSON line with
keys label and onset_time to MAKEFUN_OUTPUT_DIR. Standard library only.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path

CHANGE_LABELS = ("sustained_rise", "step_stable", "spike_recovery")
NO_ONSET_LABELS = ("no_change", "insufficient_data")

# Relative rise that counts as a change; smaller moves are negligible drift.
REL_MIN = 0.15
# A persistent new level should also clear the early scatter.
MAD_K = 2.5
# Low-mode / floor: minimum ratio between adjacent clusters.
FLOOR_GAP = 2.8
# Confirmation and insufficient-data rules from the brief.
MIN_ACTIVE = 15
MIN_SPAN = 14.0
PRE_N, PRE_SPAN = 6, 10.0
POST_N, POST_SPAN = 7, 14.0
RULE_C_N_LO, RULE_C_N_HI = 2, 5
RULE_C_HORIZON = 7.0
# Spike recovery: most of the rise has been given back.
RECOVER_FRAC = 0.55


def _median(xs: list[float]) -> float:
    n = len(xs)
    if n == 0:
        return 0.0
    ys = sorted(xs)
    mid = n // 2
    if n % 2:
        return ys[mid]
    return 0.5 * (ys[mid - 1] + ys[mid])


def _mad(xs: list[float], med: float | None = None) -> float:
    if not xs:
        return 0.0
    if med is None:
        med = _median(xs)
    return _median([abs(x - med) for x in xs])


def _mean(xs: list[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0


def _robust_level(xs: list[float], rel: float = 0.25) -> float:
    """Median of the core mass, ignoring brief transients and overshoots."""
    if not xs:
        return 0.0
    m = _median(xs)
    if m <= 0:
        return m
    core = [x for x in xs if m * (1.0 - rel) <= x <= m * (1.0 + rel)]
    if len(core) >= max(3, (len(xs) + 1) // 2):
        return _median(core)
    return m


def _span(ts: list[float]) -> float:
    return ts[-1] - ts[0] if len(ts) >= 2 else 0.0


def _cluster_1d(values: list[float]) -> list[tuple[float, float, list[int]]]:
    """Split log-amplitudes on the largest relative gaps. Returns (lo, hi, idxs) clusters low to high."""
    n = len(values)
    order = sorted(range(n), key=lambda i: values[i])
    sv = [values[i] for i in order]
    # Candidate cuts: relative gap above FLOOR_GAP, not at the extreme 1-2 points only
    cuts: list[int] = []
    for i in range(1, n):
        lo, hi = sv[i - 1], sv[i]
        if lo <= 0:
            continue
        if hi / lo >= FLOOR_GAP:
            cuts.append(i)
    if not cuts:
        return [(sv[0], sv[-1], list(range(n)))]
    # Keep up to two strongest cuts (three clusters max)
    def gap_score(i: int) -> float:
        return sv[i] / sv[i - 1] if sv[i - 1] > 0 else 1.0

    cuts = sorted(cuts, key=gap_score, reverse=True)[:2]
    cuts = sorted(cuts)
    bounds = [0] + cuts + [n]
    clusters = []
    for a, b in zip(bounds, bounds[1:]):
        idxs = order[a:b]
        clusters.append((sv[a], sv[b - 1], idxs))
    return clusters


def _floor_threshold(values: list[float]) -> float | None:
    """Upper edge of a low inactive cluster, or None if there is no floor."""
    if not values:
        return None
    clusters = _cluster_1d(values)
    if len(clusters) < 2:
        return None
    lo_min, lo_max, lo_idxs = clusters[0]
    hi_min, hi_max, hi_idxs = clusters[1]
    # Floor should be a real low group, clearly below the next, and not a handful of high outliers
    # being split off the top (we only consider the lowest cluster).
    if lo_max <= 0 or hi_min / lo_max < FLOOR_GAP:
        return None
    # The low cluster should not span a huge range itself (a full rise would).
    if lo_min > 0 and lo_max / lo_min > 6.0:
        return None
    # Need more than a couple of floor points to call it a mode, unless they are tiny vs the rest.
    if len(lo_idxs) < 3 and hi_min / lo_max < 8.0:
        return None
    # Do not treat a brief high overshoot as evidence if the "high" cluster is tiny and the low
    # cluster is the main body — that is not a floor. Floor is the LOW cluster only when the
    # high cluster is a substantial operating mode OR the gap is enormous.
    if len(hi_idxs) < 5 and len(lo_idxs) > 2 * len(hi_idxs) and hi_min / max(lo_max, 1e-12) < 10.0:
        return None
    return lo_max


def _kmeans_2(values: list[float]) -> tuple[list[int], list[int]] | None:
    """Two-means on log amplitudes. Returns (low_idxs, high_idxs) or None."""
    if len(values) < 10:
        return None
    logs = [math.log(v) if v > 0 else -99.0 for v in values]
    c0, c1 = min(logs), max(logs)
    if c1 - c0 < 1e-12:
        return None
    low: list[int] = []
    high: list[int] = []
    for _ in range(25):
        low, high = [], []
        for i, x in enumerate(logs):
            (low if abs(x - c0) <= abs(x - c1) else high).append(i)
        if not low or not high:
            return None
        n0 = sum(logs[i] for i in low) / len(low)
        n1 = sum(logs[i] for i in high) / len(high)
        if abs(n0 - c0) + abs(n1 - c1) < 1e-12:
            c0, c1 = n0, n1
            break
        c0, c1 = n0, n1
    if c0 > c1:
        low, high = high, low
        c0, c1 = c1, c0
    return low, high


def _recurring_low_mode(ts: list[float], vs: list[float]) -> float | None:
    """If two operating levels recur in both early and late thirds, drop the lower one.

    Recurring on/off or high/low machine states are not themselves a trend change.
    Returns a threshold (keep values above it) or None.
    """
    n = len(vs)
    if n < 20:
        return None
    km = _kmeans_2(vs)
    if km is None:
        return None
    lo_idx, hi_idx = km
    if len(lo_idx) < 5 or len(hi_idx) < 5:
        return None
    lo_max = max(vs[i] for i in lo_idx)
    hi_min = min(vs[i] for i in hi_idx)
    lo_med = _median([vs[i] for i in lo_idx])
    hi_med = _median([vs[i] for i in hi_idx])
    if lo_med <= 0 or hi_med / lo_med < 2.0:
        return None
    t0, t1 = ts[0], ts[-1]
    span = t1 - t0
    if span <= 0:
        return None
    early_cut = t0 + span / 3.0
    late_cut = t1 - span / 3.0
    lo_times = [ts[i] for i in lo_idx]
    hi_times = [ts[i] for i in hi_idx]

    def in_both(times: list[float]) -> bool:
        return any(t <= early_cut for t in times) and any(t >= late_cut for t in times)

    if in_both(lo_times) and in_both(hi_times):
        # Keep points strictly above the low cluster.
        return lo_max
    return None


def _is_glitch(vs: list[float], i: int) -> bool:
    """Isolated sensor glitch: one point far from both neighbours."""
    n = len(vs)
    if n < 3 or i <= 0 or i >= n - 1:
        return False
    a, b, c = vs[i - 1], vs[i], vs[i + 1]
    if a <= 0 or c <= 0 or b <= 0:
        return False
    neigh = math.sqrt(a * c)
    # Spike up or drop down vs both neighbours, and neighbours agree with each other.
    if max(a, c) / min(a, c) > 2.5:
        return False
    if b > 3.0 * neigh and b > 3.0 * a and b > 3.0 * c:
        return True
    if neigh > 3.0 * b and a > 3.0 * b and c > 3.0 * b:
        return True
    return False


def _active_indices(ts: list[float], vs: list[float]) -> tuple[list[int], list[int]]:
    """Return (active_including_glitches, active_without_glitches)."""
    floor = _floor_threshold(vs)
    rec = _recurring_low_mode(ts, vs)
    thresh = None
    if floor is not None and rec is not None:
        thresh = max(floor, rec)
    elif floor is not None:
        thresh = floor
    elif rec is not None:
        thresh = rec
    if thresh is None:
        active = list(range(len(vs)))
    else:
        active = [i for i, v in enumerate(vs) if v > thresh * (1.0 + 1e-12)]
    # Glitches among the active subsequence
    if len(active) < 3:
        return active, list(active)
    avs = [vs[i] for i in active]
    keep = []
    glitch_included = list(active)
    for j, i in enumerate(active):
        if _is_glitch(avs, j):
            continue
        keep.append(i)
    return glitch_included, keep


def _linear_fit(ts: list[float], vs: list[float]) -> tuple[float, float]:
    """Return (slope, intercept) of least-squares line v = slope * t + intercept."""
    n = len(ts)
    if n == 0:
        return 0.0, 0.0
    if n == 1:
        return 0.0, vs[0]
    mt = _mean(ts)
    mv = _mean(vs)
    den = sum((t - mt) ** 2 for t in ts)
    if den <= 1e-18:
        return 0.0, mv
    slope = sum((t - mt) * (v - mv) for t, v in zip(ts, vs)) / den
    return slope, mv - slope * mt


def _onset_time(ts_all: list[float], ts_act: list[float], dep_index: int) -> float:
    """Onset is when the baseline first departs; may fall in a gap (midpoint)."""
    t_dep = ts_act[dep_index]
    if dep_index <= 0:
        prev = [t for t in ts_all if t < t_dep]
        if prev:
            return 0.5 * (prev[-1] + t_dep)
        return t_dep
    t_prev = ts_act[dep_index - 1]
    return 0.5 * (t_prev + t_dep)


def _rule_ab(ts_act_g: list[float]) -> bool:
    """True if A or B applies (insufficient_data, regardless of shape)."""
    if len(ts_act_g) < MIN_ACTIVE:
        return True
    if _span(ts_act_g) < MIN_SPAN:
        return True
    return False


def _confirmed(ts_g: list[float], onset: float) -> bool:
    """Confirmed-change occupancy and span rules (glitches kept as timestamps)."""
    if len(ts_g) < MIN_ACTIVE or _span(ts_g) < MIN_SPAN:
        return False
    pre = [t for t in ts_g if t < onset]
    post = [t for t in ts_g if t >= onset]
    if len(pre) < PRE_N or _span(pre) < PRE_SPAN:
        return False
    if len(post) < POST_N or _span(post) < POST_SPAN:
        return False
    # Ambiguous between C and confirmation: 6 post readings, or post span in [7, 14)
    if len(post) == 6:
        return False
    if 7.0 <= _span(post) < POST_SPAN:
        return False
    return True


def _prefix_sums(ts: list[float], vs: list[float]):
    n = len(vs)
    T = [0.0] * (n + 1)
    T2 = [0.0] * (n + 1)
    V = [0.0] * (n + 1)
    V2 = [0.0] * (n + 1)
    TV = [0.0] * (n + 1)
    for i, (t, v) in enumerate(zip(ts, vs), 1):
        T[i] = T[i - 1] + t
        T2[i] = T2[i - 1] + t * t
        V[i] = V[i - 1] + v
        V2[i] = V2[i - 1] + v * v
        TV[i] = TV[i - 1] + t * v

    def const_sse(a: int, b: int) -> float:
        m = b - a
        if m <= 0:
            return 0.0
        sv = V[b] - V[a]
        sv2 = V2[b] - V2[a]
        return sv2 - sv * sv / m

    def mean(a: int, b: int) -> float:
        m = b - a
        return (V[b] - V[a]) / m if m else 0.0

    def lin_sse(a: int, b: int) -> float:
        m = b - a
        if m <= 1:
            return const_sse(a, b)
        st, st2 = T[b] - T[a], T2[b] - T2[a]
        sv, sv2, stv = V[b] - V[a], V2[b] - V2[a], TV[b] - TV[a]
        det = st2 * m - st * st
        if abs(det) < 1e-18:
            return const_sse(a, b)
        slope = (stv * m - st * sv) / det
        intercept = (sv - slope * st) / m
        return (
            sv2
            - 2 * slope * stv
            - 2 * intercept * sv
            + slope * slope * st2
            + 2 * slope * intercept * st
            + m * intercept * intercept
        )

    def slope(a: int, b: int) -> float:
        m = b - a
        if m <= 1:
            return 0.0
        st, st2 = T[b] - T[a], T2[b] - T2[a]
        sv, stv = V[b] - V[a], TV[b] - TV[a]
        det = st2 * m - st * st
        if abs(det) < 1e-18:
            return 0.0
        return (stv * m - st * sv) / det

    return const_sse, mean, lin_sse, slope


def _min_left_index(ts: list[float]) -> int:
    """First index at which the left side has 6 points spanning 10 days (when possible)."""
    n = len(ts)
    k = min(n, PRE_N)
    while k < n and (ts[k - 1] - ts[0]) < PRE_SPAN:
        k += 1
    return min(k, n)


def _walk_back(ts: list[float], vs: list[float], knot: int, left_level: float) -> int:
    """From a model knot, walk back to the first point that leaves the early baseline."""
    cut = left_level * (1.0 + REL_MIN) if left_level > 0 else left_level + 1e-12
    i = knot
    while i > 0 and vs[i - 1] > cut:
        i -= 1
    # If the knot itself is not above the cut, keep the knot (model start)
    if vs[i] <= cut and i < knot:
        i = knot
    return i


def _spike_island(ts: list[float], vs: list[float], left_i: int) -> tuple[int, int, float, float, float] | None:
    """Find a multi-reading elevated island and later recovery, or None.

    Returns (start, end_exclusive, left_level, mid_level, right_level).
    """
    n = len(vs)
    if n - left_i < POST_N + 2:
        return None
    left_level = _robust_level(vs[:left_i])
    if left_level <= 0:
        left_level = _median(vs[:left_i])
    cut = left_level * (1.0 + REL_MIN)
    # Peak after the baseline window
    peak = left_i + max(range(n - left_i), key=lambda j: vs[left_i + j])
    if vs[peak] < cut:
        return None
    # Expand while clearly elevated (halfway between baseline and peak, or the cut)
    mid_floor = max(cut, 0.5 * (left_level + vs[peak]))
    a = peak
    while a > left_i and vs[a - 1] >= mid_floor:
        a -= 1
    # include the first point that crossed the ordinary cut
    while a > left_i and vs[a - 1] > cut:
        a -= 1
    b = peak + 1
    while b < n and vs[b] >= mid_floor:
        b += 1
    if b - a < 2:
        return None
    if (ts[b - 1] - ts[a]) < 1.0:
        # must be a multi-day elevation
        return None
    mid_level = _median(vs[a:b])
    if mid_level < cut:
        return None
    right = vs[b:] if b < n else []
    if len(right) < 3:
        # no recovery observed yet — not a classified spike
        return None
    right_level = _robust_level(right)
    rise = mid_level - left_level
    if rise <= 0:
        return None
    recovered = (mid_level - right_level) / rise
    if recovered < RECOVER_FRAC:
        return None
    # Right should be closer to the earlier baseline than to the peak
    if abs(right_level - left_level) >= abs(right_level - mid_level):
        return None
    return a, b, left_level, mid_level, right_level


def _find_change(ts: list[float], vs: list[float]) -> tuple[str, int] | None:
    """Return (label, departure_index) for a clear upward change, else None."""
    n = len(vs)
    if n < PRE_N + POST_N:
        return None
    left_i = _min_left_index(ts)
    if left_i >= n - 3:
        return None
    const_sse, mean, lin_sse, slope = _prefix_sums(ts, vs)
    sse0 = const_sse(0, n)
    if sse0 <= 1e-18:
        return None

    best_step = None  # (score, k, left, right, sl)
    best_rise = None
    # k is the start of the right segment
    k_lo = left_i
    k_hi = n - 3
    for k in range(k_lo, k_hi):
        # right side should be able to hold a post-onset group eventually; still search
        # near the end so rule C can see a short tail later.
        left = mean(0, k)
        right = mean(k, n)
        if left <= 0:
            continue
        rel = right / left - 1.0
        if rel < REL_MIN:
            continue
        sl = slope(k, n)
        imp_step = (sse0 - (const_sse(0, k) + const_sse(k, n))) / sse0
        imp_rise = (sse0 - (const_sse(0, k) + lin_sse(k, n))) / sse0
        rec_s = (imp_step, k, left, right, sl)
        rec_r = (imp_rise, k, left, right, sl)
        if best_step is None or rec_s[0] > best_step[0]:
            best_step = rec_s
        if best_rise is None or rec_r[0] > best_rise[0]:
            best_rise = rec_r

    spike = _spike_island(ts, vs, left_i)

    # Prefer a spike when recovery is clear, even if a late mean is a bit high
    if spike is not None:
        a, b, left_level, mid_level, right_level = spike
        # A later persistent higher plateau (a step after a spike) would have
        # right_level still well above the baseline; then prefer step/rise.
        if right_level <= left_level * (1.0 + REL_MIN) or (mid_level - right_level) >= RECOVER_FRAC * (mid_level - left_level):
            # If a step/rise also looks much stronger and the end did not come back, skip
            end_level = _robust_level(vs[max(a, n - max(3, n // 5)) :])
            if not (best_step and end_level >= left_level * (1.0 + 1.5 * REL_MIN) and end_level >= 0.8 * mid_level):
                dep = _walk_back(ts, vs, a, left_level)
                return "spike_recovery", dep

    # Choose rise vs step by end behaviour and slope, among valid models
    chosen = None  # (kind, k, left)
    if best_rise is not None and best_rise[4] > 0 and best_rise[3] >= best_rise[2] * (1.0 + REL_MIN):
        chosen = ("rise", best_rise[1], best_rise[2], best_rise[3], best_rise[4], best_rise[0])
    if best_step is not None and best_step[3] >= best_step[2] * (1.0 + REL_MIN):
        rec = ("step", best_step[1], best_step[2], best_step[3], best_step[4], best_step[0])
        if chosen is None or rec[5] >= chosen[5] * 0.9:
            # inspect whether the series is still rising through the end
            k = rec[1]
            end_n = max(3, (n - k) // 4)
            end_med = _median(vs[-end_n:])
            mid_vs = vs[k + (n - k) // 3 : k + max((n - k) // 3 + 1, 2 * (n - k) // 3)]
            mid_med = _median(mid_vs) if mid_vs else rec[3]
            sl = rec[4]
            rel_slope = sl / max(abs(rec[3]), 1e-12)
            still_rising = end_med >= mid_med * 1.12 or (rel_slope > 0.004 and end_med >= mid_med * 1.06)
            if still_rising and best_rise is not None:
                chosen = ("rise", best_rise[1], best_rise[2], best_rise[3], best_rise[4], best_rise[0])
            else:
                chosen = rec

    if chosen is None:
        return None
    kind, k, left, right, sl, _imp = chosen
    dep = _walk_back(ts, vs, k, left)
    if kind == "rise":
        return "sustained_rise", dep
    return "step_stable", dep


def _looks_like_rule_c(ts_g: list[float], ts_c: list[float], vs_c: list[float], dep: int) -> bool:
    """Rule C: departure only at the very end, 2-5 elevated clean points, horizon < 7d."""
    n_tail = len(vs_c) - dep
    if n_tail < RULE_C_N_LO or n_tail > RULE_C_N_HI:
        return False
    t_first = ts_c[dep]
    pre = [t for t in ts_g if t < t_first]
    if not pre:
        return False
    mid = 0.5 * (pre[-1] + t_first)
    if ts_g[-1] - mid >= RULE_C_HORIZON:
        return False
    # Restart transient / return to an earlier high regime / lone glitch do not trigger C
    left = _robust_level(vs_c[:dep]) if dep else 0.0
    tail = vs_c[dep:]
    tail_med = _median(tail)
    if dep and max(vs_c[:dep]) >= 0.85 * tail_med and left > 0 and tail_med / left < 1.8:
        return False
    if len(tail) >= 2 and tail[-1] < 0.7 * max(tail) and left > 0 and tail[-1] <= left * (1.0 + 0.5 * REL_MIN):
        return False
    return True


def classify(timestamps: list[float], values: list[float]) -> dict:
    ts = list(timestamps)
    vs = list(values)
    if len(ts) != len(vs) or len(ts) < 1:
        return {"label": "insufficient_data", "onset_time": None}

    act_g, act_c = _active_indices(ts, vs)
    ts_g = [ts[i] for i in act_g]
    ts_c = [ts[i] for i in act_c]
    vs_c = [vs[i] for i in act_c]

    if _rule_ab(ts_g):
        return {"label": "insufficient_data", "onset_time": None}

    if len(vs_c) < 8:
        return {"label": "insufficient_data", "onset_time": None}

    found = _find_change(ts_c, vs_c)
    if found is None:
        return {"label": "no_change", "onset_time": None}

    label, dep = found
    if _looks_like_rule_c(ts_g, ts_c, vs_c, dep):
        return {"label": "insufficient_data", "onset_time": None}

    onset = _onset_time(ts, ts_c, dep)
    onset = min(max(onset, ts[0]), ts[-1])

    if not _confirmed(ts_g, onset):
        return {"label": "no_change", "onset_time": None}

    return {"label": label, "onset_time": float(onset)}


def _read_input(path: Path) -> tuple[list[float], list[float]]:
    raw = path.read_text(encoding="utf-8")
    if raw and raw[0] == "\ufeff":
        raw = raw[1:]
    data = json.loads(raw)
    ts = data["timestamps"]
    vs = data["values"]
    return [float(t) for t in ts], [float(v) for v in vs]


def _write_output(path: Path, answer: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # Strict one-line object, keys in a stable order, null for no onset
    label = answer["label"]
    onset = answer["onset_time"]
    if label in NO_ONSET_LABELS:
        text = json.dumps({"label": label, "onset_time": None}, separators=(",", ":"))
    else:
        text = json.dumps({"label": label, "onset_time": onset}, separators=(",", ":"))
    path.write_text(text + "\n", encoding="utf-8")


def main() -> None:
    input_dir = Path(os.environ.get("MAKEFUN_INPUT_DIR", "/input"))
    output_dir = Path(os.environ.get("MAKEFUN_OUTPUT_DIR", "/output"))
    files = sorted(input_dir.glob("*.in"))
    for src in files:
        ts, vs = _read_input(src)
        answer = classify(ts, vs)
        _write_output(output_dir / (src.stem + ".out"), answer)


if __name__ == "__main__":
    main()
