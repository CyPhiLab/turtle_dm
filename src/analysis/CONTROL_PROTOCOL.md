# No-robot control: analysis protocol

Written 24 Dec 2026, before the per-group GP4 results from whole-chapter
labels and before the resampling tests below were run. Results computed
afterwards follow this protocol as written; any change is noted with a date and
a reason.

## Why the control changes

The paper's control is 20 hand-picked 60 s windows from the gap between the
turtle and AUV sessions (`CONTROL_SEGMENTS`). Hand-picked windows are not a
random sample of no-robot time, and their length (60 s + buffers) differs from
the robot clips (transect duration + buffers, 77–210 s). The primary control
is therefore a random sample of no-robot time, with clips the same lengths
as the robot clips. The paper's control set is kept as a sensitivity analysis.

## Primary control

* **No-robot time** (GP1 clock, recording 0534): before the session
  (GX070534–GX090534, GX100534 0–419 s), the gap (GX140534–GX170534), and after
  the session (GX200534 518 s to the end, GX210534). The three periods are
  pooled. GP4 uses the same times shifted by the per-chapter lag
  (`config/gp4_clock_lag.csv`).
* **Clips**: the 35 robot clip lengths (transect + 30 s buffer on each side)
  are shuffled and laid end to end without overlap from a random start in each
  period (`period_controls.draw_clips`). Buffers do not cross chapters.
* **Response**: the paper's Δ = middle − (start + end)/2 on progress windows
  [0, .25], [.375, .625], [.75, 1].
  * GP1: `fish_count`, the paper's own computation (30-frame rolling mean,
    window medians).
  * GP4: `group_response` (window means), `all_detections` and functional
    groups.
* **Relative Δ** = Δ / mean(start, end). Clips with a zero baseline are left out
  of the relative statistics.

## Primary test (one p-value per robot, camera and response)

Statistic: the **mean relative Δ** of the n robot transects (turtle n = 17,
AUV n = 18).

Null distribution: repeat R = 10,000 times:
1. Draw a fresh partition of the no-robot time into clips (new seed).
2. Pool the clips from the three periods.
3. Sample n of them without replacement.
4. Record their mean relative Δ.

Partitions are reused for 20 subsamples each (500 partitions).

Report the following, two-sided, with a +1 correction:
* the one-sided p-value: the fraction of null means ≤ the observed robot mean;
* the two-sided p-value: 2 × the smaller tail, capped at 1.

Secondary statistics, tested the same way: the mean absolute Δ, and the
fraction of clips with negative Δ.

## Multiplicity

* **Primary:** GP1 `fish_count` and GP4 `all_detections`, for each robot.
* **Functional groups (GP4):** BH-FDR across the 8 functional groups, within
  each robot. Groups whose baseline is zero in most clips (relative Δ
  undefined) are reported but not interpreted.

## Sensitivity analyses (reported, not used for inference)

* The paper's 20 control windows, compared directly with the robots (Welch,
  Mann-Whitney).
* Where the paper's control set falls in the null distribution of 20-clip
  means.
* Each period alone (before, gap, after).
* The median p-value and the fraction of p < 0.05 across 200 draws of the
  two-sample tests (`period_controls --draws`, `period_controls_gp4`).

## Known limits stated with the results

* Robot type is confounded with time of day and exposure order: the turtle
  went first (~14:45–15:20), the AUV second (~16:15–16:45). Habituation would
  make the AUV's response conservative. A dusk effect or sensitisation would
  inflate it.
* The diver transects are on another day (14 Nov), n = 4, so far without
  same-day controls.

## Amendment, 29 Dec 2026: primary statistic

**Change.** The primary statistic is now the ratio of summed Δ to summed
baseline over the n clips, Σ Δ / Σ ((start + end)/2). This equals mean Δ
divided by mean baseline. The mean relative Δ is kept and reported as a
secondary statistic. Everything else (null construction, p-values, FDR
families, sensitivity analyses) is unchanged.

**Why.** For sparse groups, the mean of per-clip ratios is dominated by clips
with a near-zero baseline. For example, AUV territorial damselfish showed a
mean relative Δ of +1.06 although their mean Δ was −0.15 and 13 of 18
transects were negative. The ratio of sums weights each clip by its
baseline, keeps every clip (including those with zero baseline), and stays
defined unless all n baselines are zero.

**What had been seen.** This change was made after the mean-relative-Δ
results had been seen: GP1 and GP4 overall counts, the period
sensitivities, and the GP4 functional groups (from whole-chapter labels).
Results under both statistics are reported side by side.
