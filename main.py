#!/usr/bin/env python3
"""Classify a vibration series and estimate when its baseline changed.

The program reads a UTF-8 JSON object from each ``.in`` file in
``MAKEFUN_INPUT_DIR`` (default ``/input``). The object has equal-length
``timestamps`` and ``values`` arrays: elapsed days and positive amplitudes.
It writes a JSON object with ``label`` and ``onset_time`` to the matching
``.out`` file in ``MAKEFUN_OUTPUT_DIR`` (default ``/output``).

Labels are ``sustained_rise``, ``step_stable``, ``spike_recovery``,
``no_change``, and ``insufficient_data``. A change's onset is the midpoint
between the last baseline-like active reading and the first departed one,
which may fall in a sampling gap. Python 3.13 standard library only.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path


def _median(xs: list[float]) -> float:
    if not xs:
        return 0.0
    ordered = sorted(xs)
    mid = len(ordered) // 2
    if len(ordered) % 2:
        return float(ordered[mid])
    return 0.5 * (ordered[mid - 1] + ordered[mid])


def _mad(xs: list[float], centre: float | None = None) -> float:
    if not xs:
        return 0.0
    if centre is None:
        centre = _median(xs)
    return _median([abs(x - centre) for x in xs])


def _kmeans_2(values: list[float], rounds: int = 40) -> tuple[list[int], tuple[float, float]]:
    """One-dimensional 2-means with min/max initialisation, median centres."""
    if len(values) < 2:
        value = values[0] if values else 0.0
        return [0] * len(values), (value, value)
    lo, hi = min(values), max(values)
    if hi <= lo:
        return [0] * len(values), (lo, hi)
    centre_lo, centre_hi = lo, hi
    labels = [0] * len(values)
    for _ in range(rounds):
        for i, value in enumerate(values):
            labels[i] = 0 if abs(value - centre_lo) <= abs(value - centre_hi) else 1
        group_lo = [value for value, label in zip(values, labels) if label == 0]
        group_hi = [value for value, label in zip(values, labels) if label == 1]
        if not group_lo or not group_hi:
            break
        next_lo, next_hi = _median(group_lo), _median(group_hi)
        if next_lo == centre_lo and next_hi == centre_hi:
            break
        centre_lo, centre_hi = next_lo, next_hi
    if centre_lo > centre_hi:
        centre_lo, centre_hi = centre_hi, centre_lo
        labels = [1 - label for label in labels]
    return labels, (centre_lo, centre_hi)


def _floor_flags(values: list[float], min_ratio: float = 4.0) -> list[bool]:
    """Mark recurring low inactive / sensor-floor readings.

    A large log-amplitude gap is treated as a floor only when the low and
    high clusters interleave in time. A one-way jump from a quiet start to
    a later high regime is a trend change, not a floor.
    """
    flags = [False] * len(values)
    if not values:
        return flags
    logs = [math.log(max(value, 1e-12)) for value in values]
    labels, (centre_lo, centre_hi) = _kmeans_2(logs)
    if centre_hi <= centre_lo or math.exp(centre_hi - centre_lo) < min_ratio:
        return flags
    low_idx = [i for i, label in enumerate(labels) if label == 0]
    high_idx = [i for i, label in enumerate(labels) if label == 1]
    if len(low_idx) < 2 or not high_idx:
        return flags
    first_high, last_low = min(high_idx), max(low_idx)
    interleaved = any(i > first_high for i in low_idx) and any(i < last_low for i in high_idx)
    if not interleaved:
        return flags
    for i in low_idx:
        flags[i] = True
    return flags


def _glitch_flags(values: list[float], floor: list[bool]) -> list[bool]:
    """Mark isolated active-period sensor glitches, kept for rules A and B."""
    flags = [False] * len(values)
    active = [i for i in range(len(values)) if not floor[i]]
    if len(active) < 5:
        return flags
    for pos, i in enumerate(active):
        lo = max(0, pos - 3)
        hi = min(len(active), pos + 4)
        neighbours = [values[active[k]] for k in range(lo, hi) if k != pos]
        if len(neighbours) < 3:
            continue
        mid = _median(neighbours)
        scale = max(_mad(neighbours, mid), 0.05 * mid, 1e-9)
        if values[i] <= mid + 6.0 * scale or values[i] <= 1.6 * mid:
            continue
        left = values[active[pos - 1]] if pos > 0 else mid
        right = values[active[pos + 1]] if pos + 1 < len(active) else mid
        if left <= mid + 3 * scale and right <= mid + 3 * scale:
            flags[i] = True
    return flags


def _robust_level(values: list[float]) -> tuple[float, float]:
    """Median and MAD of the core mass, dropping far outliers."""
    if not values:
        return 0.0, 0.0
    mid = _median(values)
    scale = max(_mad(values, mid), 0.02 * mid, 1e-15)
    core = [value for value in values if abs(value - mid) <= 3.0 * scale] or list(values)
    level = _median(core)
    return level, _mad(core, level)


def _opening_count(times: list[float], values: list[float]) -> int:
    """Shortest prefix with at least 6 points spanning 10 days, capped at 30."""
    n = len(times)
    count = min(n, 6)
    while count < n and (times[count - 1] - times[0] < 10 or count < 6):
        count += 1
    if count > 6 and times[count - 1] - times[0] > 30:
        while count > 6 and times[count - 1] - times[0] > 30:
            count -= 1
    return count


def _confirmed(times: list[float], start: int) -> bool:
    """A change needs 6 pre readings over 10 days and 7 post readings over 14."""
    n = len(times)
    if n < 15 or times[-1] - times[0] < 14:
        return False
    if start < 6 or n - start < 7:
        return False
    if times[start - 1] - times[0] < 10:
        return False
    if times[-1] - times[start] < 14:
        return False
    return True


def _baseline_cut(level: float, scale: float) -> float:
    """Upper edge of the opening baseline. A point above this has departed."""
    return max(level * 1.15, level + 2.5 * scale)


def _still_rising(post: list[float], level: float) -> bool:
    """True when the post-onset stretch is still climbing through the end.

    A step may begin with a short ramp, so this compares the late window to
    the middle of the post-onset stretch, not to the first post-onset points.
    """
    if not post:
        return False
    quarter = max(1, len(post) // 4)
    end_med = _median(post[-quarter:])
    mid_span = post[quarter : max(quarter + 1, len(post) - quarter)] or post
    mid_post = _median(mid_span)
    mid_all = _median(post)
    if end_med < level * 1.20 or end_med < mid_all * 0.95:
        return False
    if end_med < mid_post * 1.15:
        return False
    return end_med >= mid_post + max(0.10 * level, 0.08 * max(mid_post, 1e-12))


def _classify_shape(values: list[float], start: int, level: float) -> str:
    post = values[start:]
    if not post:
        return "step_stable"
    quarter = max(1, len(post) // 4)
    end_med = _median(post[-quarter:])
    mid_med = _median(post)
    peak = sorted(post)[max(0, int(0.9 * (len(post) - 1)))]
    lift = peak - level
    if lift > 0 and (peak - end_med) >= 0.45 * lift and end_med <= level + 0.55 * lift:
        if mid_med >= level * 1.12 or peak >= level * 1.2:
            return "spike_recovery"
    if _still_rising(post, level):
        return "sustained_rise"
    return "step_stable"


def _peak_interval(
    times: list[float], values: list[float], level: float, cut: float
) -> tuple[int, int] | None:
    """Multi-reading, multi-day elevation that later recovers toward the baseline."""
    n = len(times)
    best: tuple[float, int, int] | None = None
    i = 0
    while i < n:
        if values[i] < cut:
            i += 1
            continue
        j = i
        while j < n and values[j] >= cut * 0.85:
            j += 1
        run = values[i:j]
        if len(run) >= 3 and (times[j - 1] - times[i] >= 2.0 or len(run) >= 4):
            peak = max(run)
            rest = values[j:] if j < n else []
            if rest and _median(rest) <= level + 0.55 * (peak - level) and _median(rest) < peak * 0.85:
                score = (peak / max(level, 1e-15)) * (times[j - 1] - times[i])
                if best is None or score > best[0]:
                    best = (score, i, j)
        i = max(j, i + 1)
    if best is None:
        return None
    return best[1], best[2]


def _walk_onset(times: list[float], values: list[float], start: int, cut: float) -> tuple[float, int]:
    """Walk back to the last baseline-like reading; onset is the midpoint of the gap."""
    i = max(1, min(start, len(times) - 1))
    while i > 1 and values[i - 1] > cut:
        i -= 1
    return 0.5 * (times[i - 1] + times[i]), i


def _tail_jump(times: list[float], values: list[float], after: float) -> tuple[int | None, float]:
    """Index and ratio of the sharpest jump at or after the late window."""
    best_i, best_ratio = None, 1.0
    for i in range(1, len(values)):
        if times[i] < after - 2:
            continue
        previous = _median(values[max(0, i - 5) : i]) or values[i - 1]
        if previous <= 0:
            continue
        ratio = values[i] / previous
        if ratio > best_ratio:
            best_i, best_ratio = i, ratio
    return best_i, best_ratio


def classify(timestamps: list[float], values: list[float]) -> dict[str, object]:
    """Return ``{"label", "onset_time"}`` for one irregularly sampled series."""
    floor = _floor_flags(values)
    glitch = _glitch_flags(values, floor)
    # Rules A and B count active-period glitches and drop inactive floor readings.
    active_ab = [i for i in range(len(timestamps)) if not floor[i]]
    active = [i for i in range(len(timestamps)) if not floor[i] and not glitch[i]]
    times_ab = [timestamps[i] for i in active_ab]
    times = [timestamps[i] for i in active]
    series = [values[i] for i in active]

    if len(times_ab) < 15 or len(times_ab) < 2 or times_ab[-1] - times_ab[0] < 14:
        return {"label": "insufficient_data", "onset_time": None}
    if len(times) < 8:
        return {"label": "no_change", "onset_time": None}

    opening_n = _opening_count(times, series)
    level, scale = _robust_level(series[:opening_n])
    cut = _baseline_cut(level, scale)

    tail = max(3, len(series) // 5)
    end_med = _median(series[-tail:])
    end_up = end_med >= cut and end_med >= level * 1.15
    spike = _peak_interval(times, series, level, cut)

    if not end_up and spike is None:
        return {"label": "no_change", "onset_time": None}

    if end_up:
        start = len(times) - 1
        for i in range(max(1, int(0.6 * len(times))), len(times)):
            if series[i] > cut:
                start = i
                break
        onset, index = _walk_onset(times, series, start, cut)
        tail_start = times[-1] - 14.0
        pre_window = [series[i] for i in range(len(times)) if tail_start - 14.0 <= times[i] <= tail_start]
        if not pre_window:
            pre_window = [series[i] for i in range(len(times)) if times[i] <= tail_start]
        pre_level = _median(pre_window) if pre_window else level
        total = end_med - level
        fraction = (pre_level - level) / total if total > 0 else 1.0
        if fraction < 0.30:
            jump_at, ratio = _tail_jump(times, series, tail_start)
            if jump_at is not None and ratio >= 1.8:
                index = jump_at
                onset = 0.5 * (times[jump_at - 1] + times[jump_at]) if jump_at > 0 else times[jump_at]
            if not _confirmed(times, index):
                return {"label": "insufficient_data", "onset_time": None}
        if not _confirmed(times, index):
            mid = 0.5 * (times[index - 1] + times[index]) if index > 0 else times[0]
            if times[-1] - mid < 14:
                return {"label": "insufficient_data", "onset_time": None}
            return {"label": "no_change", "onset_time": None}
        label = _classify_shape(series, index, level)
        return {"label": label, "onset_time": round(onset, 4)}

    start, _ = spike
    onset, index = _walk_onset(times, series, start, cut)
    if not _confirmed(times, index):
        mid = 0.5 * (times[index - 1] + times[index]) if index > 0 else times[0]
        if times[-1] - mid < 14:
            return {"label": "insufficient_data", "onset_time": None}
        return {"label": "no_change", "onset_time": None}
    return {"label": "spike_recovery", "onset_time": round(onset, 4)}


def _output_dir() -> Path:
    return Path(os.environ.get("MAKEFUN_OUTPUT_DIR", "/output"))


def _input_dir() -> Path:
    return Path(os.environ.get("MAKEFUN_INPUT_DIR", "/input"))


def main() -> int:
    in_dir = _input_dir()
    out_dir = _output_dir()
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = sorted(in_dir.glob("*.in"))
    if not paths:
        return 1
    for path in paths:
        payload = json.loads(path.read_text(encoding="utf-8"))
        result = classify(payload["timestamps"], payload["values"])
        text = json.dumps(result, separators=(",", ":")) + "\n"
        (out_dir / f"{path.stem}.out").write_text(text, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
