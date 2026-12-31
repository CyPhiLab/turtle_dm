# Revised FID analysis

**Produced by:** `python -m src.analysis.fid_revised`.
**Plan:** `src/analysis/SESSION_FID_PLAN.md`, section 3.

The paper's FID figure and code are unchanged. This is for discussion before
deciding whether to replace it.

## What changed and why

The paper's fit pools points from 40 s before each transect midpoint up to the
midpoint, and takes the baseline level L0 from −40 to −35 s. The midpoint is
half the pass duration after the marked start. For the eight turtle passes
longer than 80 s (T2, T3, T8, T9, T11, T13, T14, T15), that baseline window
falls inside the pass, with the robot already in view.

Here each pass is first divided by its own pre-entry level. That level is the
mean over the buffer before the marked start, leaving out the last 5 s:
- turtle and AUV: −30 to −5 s;
- diver: −40 to −5 s.

The normalised points from 60 s before the midpoint up to the midpoint are
then pooled, and the paper's logistic is fitted with L0 fixed at 1. As in the
paper, Ld is the mean of the points within 0.5 s of the midpoint. Confidence
intervals come from 2,000 bootstrap resamples of passes, not frames.

The reference time is the transect midpoint. The planned second reference,
the closest-approach frame from segmenting the robot, is missing because the
segmentation pilot failed its go criterion (see `results/robot_seg_pilot/`).

## Results: fish count (primary)

x_FID is in seconds before the midpoint, where the fitted curve reaches 0.9
of the pre-entry level. Ld is the normalised level at the midpoint.

| robot | passes | n | Ld (95% CI) | x_FID, s before midpoint (95% CI) | bootstrap fits undefined |
|---|---|---|---|---|---|
| turtle | all | 17 | 0.73 (0.61–0.89) | 5.3 (2.4–20.9) | 1.6% |
| turtle | ≤ 80 s | 10 | 0.72 (0.52–0.97) | 3.6 (1.9–13.2) | 6.8% |
| turtle | > 80 s | 7 | 0.76 (0.65–0.88) | 19.7 (1.8–47.5) | 1.1% |
| AUV | all (every pass is ≤ 80 s) | 18 | 0.68 (0.48–0.90) | 18.0 (4.0–26.0) | 2.7% |
| diver | all | 4 | 0.47 (0.35–0.57) | 10.1 (8.2–12.1) | 0% |

- **Depth of the drop.** At the midpoint the turtle and the AUV both bring the
  count down to about 70% of the pre-entry level. The diver brings it to
  about 47%.
- **Timing.** The AUV's fitted fall starts earlier relative to its midpoint:
  18 s against 5 s for the turtle. But the intervals overlap widely.
- **Long turtle passes.** They behave differently from the short ones:
  19.7 s against 3.6 s. Their interval is very wide (1.8–47.5 s), so the
  difference is not established.
- **The difference partly reflects pass length.** A long pass has a distant
  midpoint, and with the midpoint as reference x_FID inherits that.

## Results: spatial entropy (secondary)

| robot | passes | n | Ld (95% CI) | x_FID, s before midpoint (95% CI) |
|---|---|---|---|---|
| turtle | all | 17 | 0.84 (0.72–0.97) | 2.7 (−5.4–10.8) |
| turtle | ≤ 80 s | 10 | 0.85 (0.68–1.04) | 1.8 (−2.2–9.4) |
| turtle | > 80 s | 7 | 0.83 (0.71–0.93) | 8.3 (−10.5–36.5) |
| AUV | all | 18 | 0.75 (0.64–0.87) | 11.0 (2.6–21.1) |
| diver | all | 4 | 0.61 (0.57–0.66) | 8.4 (5.0–10.5) |

The turtle's entropy intervals include zero or later, so for the turtle the
timing of the entropy change is not determined.

## Onset (model-free)

Onset is the time from the marked start of a pass until the normalised fish
count first falls below 0.9 and stays below it for at least 2 s. The table
gives the median onset; one turtle pass (T10) and one AUV pass (A13) never
reached the criterion.

| | turtle | AUV | diver |
|---|---|---|---|
| median onset | 17.1 s | 1.6 s | 0 s |
| passes already below 0.9 at the marked start | 1 of 17 | 8 of 18 | 4 of 4 |

**Turtle against AUV (Mann-Whitney):**
- Primary test, passes that never reached the criterion ranked last:
  p = 0.0025.
- Sensitivity test, passes with an onset only: p = 0.0010.

**Post-hoc check (decided after seeing the results).** Turtle passes are two
to five times longer than AUV passes. Expressed as a fraction of pass
duration, the onsets are 0.21 for the turtle and 0.06 for the AUV (medians),
and the difference is not significant (p = 0.14).

So the AUV's earlier onset in seconds is partly a consequence of its shorter
passes. Many AUV passes are already below 0.9 at the marked start. Possible
reasons:
- the drop began before the hand-marked entry;
- the pre-entry window overlaps the previous pass (gaps between AUV passes
  are 30–108 s);
- both.

## Caveats

- **Seconds are not distances.** There are no speed or navigation logs for
  either robot, so equal seconds do not mean equal distances between the two
  robots. x_FID and onset are not converted to metres.
- **Reference time.** The midpoint is a proxy for closest approach. It lies
  later in long passes, whatever the robot's actual path.
- **Pre-entry windows can overlap earlier passes.** When passes are close
  together, a pre-entry window can include the end of the previous pass
  (turtle gaps are as short as 15 s). That lowers the pre-entry level and
  makes later drops look smaller. This is reported here, not corrected.

## Files

| file | content |
|---|---|
| `fits.csv` | every fit, with the passes used |
| `pre_entry.csv` | pre-entry level per pass and metric |
| `onset.csv` | onset per pass |
| `onset_test.csv` | the three onset tests |
