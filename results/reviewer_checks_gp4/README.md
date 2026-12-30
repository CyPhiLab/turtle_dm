# GP4 pass-order and duration checks

**Produced by:** `python -m src.analysis.reviewer_checks_gp4`.
**Plan:** `src/analysis/SESSION_FID_PLAN.md`, section 5. This is a
sensitivity check.

**Method.** These are checks 1 and 2 from `src/analysis/reviewer_checks.py`,
with the same functions applied to GP4.
- **Counts:** per-pass start, middle and end levels from whole-chapter tracks
  (window means).
- **Responses:** overall detections, plus each functional group whose mean
  start level is at least 0.05 per frame in both robots. Five groups qualify:
  nocturnal sheltering, roving herbivores, small wrasse, territorial
  damselfish and water-column planktivores. Butterfly/angelfish,
  mesopredators and mobile invertivores were left out as too sparse.
- **FDR:** BH across those five groups, separately for each robot and test.
  Overall detections are reported outside the FDR family.

## Pass order (check 1)

**Overall detections.**
- **Start level falls across the session**, as on GP1:
  - turtle: Spearman ρ = −0.63 (p = 0.007);
  - AUV: ρ = −0.53 (p = 0.025);
  - GP1 turtle, for comparison: ρ = −0.59.
- **Δ has no clear trend with pass number:**
  - turtle: ρ = +0.37 (p = 0.14);
  - AUV: ρ = +0.41 (p = 0.09).
- **Consecutive turtle passes alternate.** The lag-1 correlation of
  detrended Δ is −0.46 (permutation p = 0.029), so a large drop tends to be
  followed by a smaller one.
  - On GP1 this correlation was +0.08 (p = 0.75).
  - For the AUV it is −0.25 (p = 0.32).

**Groups (after FDR).**
- **Turtle, water-column planktivores:** the start level falls with pass
  number (ρ = −0.76, FDR 0.002). This matches the session-level drop in
  `results/session_drop/`.
- **AUV, territorial damselfish:** Δ rises with pass number (ρ = +0.72,
  FDR 0.004), meaning their drop gets smaller, while their start level
  falls (ρ = −0.54, p = 0.022, FDR 0.11).
- No other group trend, and no lag-1 correlation, passes FDR (all FDR ≥ 0.11).

## Duration (check 2)

**Overall detections.** Δ is not related to pass duration:
- turtle: ρ = −0.23 (p = 0.37), over passes of 45–150 s;
- AUV: ρ = +0.30 (p = 0.22), over passes of 17–42 s;
- pooled with a robot term: −0.67 per 10 s (p = 0.13).

The robot term itself is −5.97 (p = 0.057): the AUV's Δ is larger once
duration is allowed for.

**Groups.**
- **Territorial damselfish:** the only group with a duration effect.
  - Pooled slope +0.07 per 10 s (p = 0.003, FDR 0.016): longer passes show
    smaller drops.
  - Turtle alone: ρ = +0.59 (p = 0.013, FDR 0.067).
- No other group is related to duration.

## Reading this

The GP4 checks agree with GP1 on the main point. The baseline falls through
each robot session, while the per-pass Δ shows no reliable trend with pass
order or with duration. So the window contrast is not obviously inflated by
order or exposure time.

Two GP4-specific patterns are worth mentioning as exploratory:
- the alternating turtle Δ;
- the territorial damselfish trends.

Neither appears on GP1. With 17 and 18 passes and about thirty tests in this
section, one or two nominal hits are expected by chance.

## Files

| file | content |
|---|---|
| `1_pass_order.csv` | pass-order trends and lag-1 correlations, with BH-adjusted p-values |
| `2_duration.csv` | Δ against pass duration, with BH-adjusted p-values |
| `groups_used.csv` | mean start level per group and robot, and whether the group was included |
