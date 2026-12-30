# Analysis plan: session drop, robot segmentation, revised FID, diver controls, GP4 pass checks

Written 30 Dec 2026 and committed before any of the results below were
computed.  It is a sibling of `CONTROL_PROTOCOL.md`; that file's rules carry
over (fixed seeds, results reported as planned, later changes added as dated
amendments that say what had been seen).

Common definitions:
- **GP1 clock**: seconds since the start of GX070534 (as in
  `src/analysis/session_timeline.py`).
- **GP4 times**: GP4 frames are put on the GP1 clock with the per-chapter lag
  in `config/gp4_clock_lag.csv`.
- **GP1 count**: `fish_count` per frame from `data/GP1` (the paper's metric).
- **GP4 counts**: detections per frame after removing duplicate masks
  (`all_detections`), and per functional group, from the whole-chapter tracks
  and labels (`species_work/gp4_chapters`).
- **Sparse groups**: a group is sparse if its mean count is below 0.05 fish
  per frame in the reference window.  Sparse groups are reported but not
  interpreted.

## 1. Session-level drop at T1 (descriptive)

**Reference time**: the start of T1 (GX100534, 420 s).

**Windows**:

| window | from | to |
|---|---|---|
| pre | 10 min before T1 | T1 start |
| turtle session | T1 start | T17 end |
| gap | T17 end | A1 start |
| AUV session | A1 start | A18 end |

**Step size**: for each window w, mean(w) − mean(pre), and mean(w) / mean(pre).
Computed for GP1 `fish_count`, for GP4 `all_detections`, and for each GP4
functional group.

**Group shares (GP4)**: each group's share of the turtle-session drop is
(mean_turtle,g − mean_pre,g) / (mean_turtle,all − mean_pre,all).

**Is a step this large unusual?**  Statistic: the ratio of the mean over the
10 min after a point to the mean over the 10 min before it.
- The observed value is computed at T1.
- The null comes from every point, on a 10 s grid, in the pre-session period
  (GX070534 start to T1 start).  A point is used only if both of its 10 min
  windows fit inside that period.
- **Independent comparisons**: these points overlap heavily.  The number of
  non-overlapping 20-min (10 + 10) blocks that fit, ⌊L / 20 min⌋, is reported
  as the number of independent comparisons.  The fraction of grid points with
  a ratio at or below the observed one is given as a description, not as a
  p-value.
- **Same check, second reference**: the same is done with the gap between
  sessions.  It is labelled as a second reference because it follows the
  turtle session.
- **Robustness of the window length**: 5-min windows are reported as well.

The README must say that time of day and the start of operations (boat, people
and robot launch) cannot be separated from the turtle's arrival with a single
session.

## 2. Robot segmentation pilot on GP1 (pass/fail criteria)

**Pilot passes**: turtle T1, T2 and T4; AUV A1, A2 and A3.  Every frame of each
pass is segmented, with the paper's buffer on each side.

**Prompts**:
- "underwater robot"
- "robotic sea turtle"
- "sea turtle"
- "yellow underwater vehicle"
- "scuba diver"
- "remotely operated vehicle"

**Per frame**, for each prompt, record: the best mask's presence, area,
centroid and score.

**Ground truth**: I mark by eye, on 1 fps contact sheets
(`src/analysis/frame_sheets.py`), whether the robot is visible in each frame,
plus first and last visible second.

**Measures**: for each prompt, at its own best score cutoff on a grid:
- the detection rate: detected / visible frames;
- the false-positive rate: detected / not-visible frames;
- the mask on a fish, diver or other object counts as a false positive.

**Go criterion**: the full run goes ahead only if one prompt (or the union of
two) reaches all three of:
1. detection rate ≥ 0.85 in visible frames;
2. false-positive rate ≤ 0.05;
3. entry and exit (first and last of ≥ 1 s of consecutive detection) within
   1 s of the hand-marked visible span, in at least 5 of the 6 pilot passes.

If the criterion fails, the pilot is written up and section 3b is skipped.

## 3. Revised FID (`src/analysis/fid_revised.py`)

**Data**: the paper's loader (`trial_loader.load_trials`: 30 fps convention,
1 s rolling mean, buffers 30 s for turtle and AUV, 40 s for the diver).

**Metrics**:
- primary: `fish_count`;
- secondary: `spatial_entropy`, the other metric in the paper's FID figure.

**Normalisation**: each pass is divided by its own pre-entry level, the mean
over [start − buffer, start − 5 s].
- The last 5 s before entry are left out (smoothing, and the robot may
  already be in view).
- A pass whose pre-entry level is 0 or missing is dropped and counted.
- Note: the buffers of consecutive passes can overlap (gaps of 15–110 s), so
  a pre-entry window can include the tail of the previous pass.  This is
  reported, not corrected.

**Reference time**:
- (i) the transect midpoint;
- (ii) if section 2 passes, the segmented closest-approach frame (largest
  mask area).

**Points**: x = seconds relative to the reference, for x ∈ [−60, 0].  The
range is wider than the paper's [−40, 0] so that short passes include their
pre-entry buffer.

**Fit**: `fid_logistic` with L0 fixed at 1 and Ld = the mean of the
normalised points with x > −0.5 s (as in the paper).  k and x0 are fitted with
`curve_fit` from k = −0.2, x0 = −20.  x_FID is computed with `compute_x_fid`
(alpha = 0.9) and reported as seconds before the reference.

**Sets**:
- turtle, AUV and diver: all passes;
- turtle and AUV: passes ≤ 80 s only;
- turtle only: passes > 80 s (T2, T3, T8, T9, T11, T13, T14, T15).

**Confidence intervals**: 2,000 bootstrap draws.  Each draw resamples passes
with replacement within a robot and set, then refits.  Report 95% percentile
intervals of x_FID and Ld, and the share of draws in which the fit failed or
x_FID was undefined.

**Onset (model-free)**: per pass, the time from entry (the start frame) to the
first frame from which the normalised `fish_count` stays below 0.9 for at
least 2 s (60 frames).
- The search runs from entry to the end of the post-pass buffer.
- A pass where this never happens is "no onset".
- **Test**: turtle vs AUV, two-sided Mann-Whitney on onset times, with
  no-onset passes set to +∞, so they rank last; this is the primary version.
  The test on passes with an onset only is a sensitivity analysis.
- Diver onsets are reported descriptively (n = 4).

**Reporting**: seconds only, not metres.  The README must say that equal
seconds do not mean equal distances, because the robots' speeds are unknown.

## 4. Same-day controls for the diver (14 Nov)

**No-diver time**:

| camera | recording | no-diver time |
|---|---|---|
| GP1 | 0533 | GX010533 400 s to 555 s; GX020533 290 s to the end |
| GP4 | 0406 | the same times, shifted by the lag |

- **Before 400 s**: the camera was being placed (handled, carried,
  repositioned; a hand in front of the lens at 400 s).
- **555 s on GX010533 to 290 s on GX020533**: from diver_1's start − 40 s to
  diver_4's end + 40 s.  This whole span is excluded, because divers are in
  the water between passes.

**Clips**: the four diver clip lengths (transect + 40 s buffer on each side)
are shuffled and laid end to end from a random start, as in
`period_controls.draw_clips`.  Buffers stay inside one chapter.

**Test**: as in `resample_controls.py`.
- Null: means of 4 random no-diver clips, 500 partitions × 20 subsets.
- Statistics: the ratio ΣΔ/Σbaseline (primary) and the mean relative Δ.
- Δ uses the diver buffer of 40 s.
- Report the observed value, the null median and 2.5–97.5% range, and p.
- With n = 4 and only a few clips available per partition, the null is close
  to discrete.  The number of distinct clips available per partition is
  reported, and inference rests on the effect size against the null range.

**Responses**:
- GP1 `fish_count`;
- GP4 `all_detections`;
- GP4 groups (not sparse), if the labels cover that day.

**Secondary null**: the same diver clip lengths drawn from the 15 Nov
no-robot time (before, gap and after, pooled).  This null is from another
day, so it is labelled as such.

Results are added to `results/controls/` through
`collect_control_results.py`.

## 5. GP4 pass-order and duration checks (sensitivity)

**Responses**: the per-pass Δ, start, end and duration from the whole-chapter
GP4 counts (window means, as in `group_response`).  Computed for GP4
`all_detections` and each functional group that is not sparse.  For this
section only, sparse means a mean start-window level below 0.05 in either
robot.

**Checks**: the same as checks 1 and 2 in `reviewer_checks.py`.
- Check 1, per robot:
  - Spearman of Δ against pass number;
  - Spearman of the start level against pass number;
  - lag-1 correlation of linearly detrended Δ, with a 10,000-permutation
    p-value.
- Check 2:
  - Spearman of Δ against duration, per robot;
  - pooled OLS of Δ on duration with a robot term.

**FDR**: BH across the groups, separately within each robot and each test.
`all_detections` is reported outside the family.
