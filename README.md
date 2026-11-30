# Vibration trend classification

`main.py` reads a vibration amplitude series and writes a trend label and, when
the trend is a change, an onset time.

Written for the make.fun bounty “Vibration Trend Classification and Onset
Estimation”.

## Run

Python 3.13 and the standard library only.

```bash
export MAKEFUN_INPUT_DIR=/input
export MAKEFUN_OUTPUT_DIR=/output
python3.13 main.py
```

Each `*.in` file in the input directory is a UTF-8 JSON object with equal-length
arrays `timestamps` (elapsed days) and `values` (positive amplitudes). For each
input, a matching `*.out` file is written as one JSON object:

```json
{"label":"step_stable","onset_time":74.088}
```

The label is one of `sustained_rise`, `step_stable`, `spike_recovery`,
`no_change`, or `insufficient_data`. For a change, `onset_time` is a finite
number inside the input time range; otherwise it is `null`.

## Method

Low inactive (floor) readings and a recurring lower operating level are dropped
before the trend is judged. Isolated sensor glitches are ignored for shape, but
kept when applying the occupancy and span rules. The remaining series is
compared with constant, ramp, and spike-and-recovery models. A change is
reported only if it meets the bounty's confirmation rules. Onset is the first
departure from the earlier baseline and may fall in a gap between readings.

License: MIT.
