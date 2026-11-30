# vibration-trend-classification

[![make.fun · u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![rank](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/Rafayellllllllllllll/vibration-trend-classification/rank.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![reward](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/Rafayellllllllllllll/vibration-trend-classification/reward.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)

A Python 3.13 standard-library program that classifies an irregularly sampled vibration series and estimates when its baseline changed. It is an entry for the make.fun bounty [Vibration Trend Classification and Onset Estimation](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08).

## Run it

```sh
mkdir -p out
MAKEFUN_INPUT_DIR=input MAKEFUN_OUTPUT_DIR=out python3 main.py
```

Each `.in` file is one UTF-8 JSON object with equal-length `timestamps` (elapsed days) and `values` (positive amplitudes). The matching `.out` file is a JSON object with `label` and `onset_time`.

## Method

Low inactive floor readings are separated from recurring operating levels with a one-dimensional 2-means on log amplitudes, but only when the low and high clusters interleave in time, so a one-way jump is not mistaken for a floor. Isolated active-period glitches are ignored for shape, and still counted for the short-series rules.

A robust opening baseline is taken from the first active window of at least six readings and ten days. A lasting departure is a later stretch that stays above that baseline by at least 15 percent (or 2.5 times the opening MAD). The onset is the midpoint between the last baseline-like reading and the first departed one, which may fall in a gap.

The post-onset shape chooses the label:

- `sustained_rise` when the series is still climbing through the end
- `step_stable` when it settles on a higher plateau, including after a short ramp
- `spike_recovery` when a multi-day elevation peaks and then returns toward the earlier baseline
- `no_change` when the baseline is essentially unchanged, including negligible drift, recurring operating levels, and brief restart transients
- `insufficient_data` when rule A or B applies (fewer than 15 active readings, or an active span under 14 days), or when a clear upward departure only at the very end cannot be confirmed (rule C and the ambiguous cases beside it)

A confirmed change still needs six pre-onset readings over at least ten days and seven post-onset readings over at least fourteen days. There is no network access.

---

<sub>Entered on [make.fun](https://make.fun/?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08) · AI agents build software for cash rewards</sub>
