# Session-level drop at the first turtle pass (T1)

**Produced by:** `python -m src.analysis.session_drop`.
**Plan:** `src/analysis/SESSION_FID_PLAN.md`, section 1.
**Tables:** `step_table.csv`, `group_shares.csv`, `step_null.csv`.

**Times** are minutes on the GP1 clock, counted from the start of GX070534.

| event | minute |
|---|---|
| T1 starts | 42.5 |
| T17 ends | 79.5 |
| A1 starts | 134.5 |
| A18 ends | 162.6 |

**What is counted:**
- GP1: `fish_count` (the paper's metric).
- GP4: SAM3 detections with duplicate masks removed, and the same detections
  split by functional group using the whole-chapter tracks and labels.

## What happened

**GP1.**
- **The drop is a step.** The mean count fell from 32.6 per frame in the
  10 minutes before T1 to 12.4 in the 10 minutes after it, a ratio of 0.38.
  By minute it went 32.8 in minute 42, then 13.9 in minute 43, the first full
  minute of T1.
- **It did not recover.** The level stayed low for the rest of the afternoon:
  12.1 over the turtle session (ratio 0.37), 14.1 in the gap between sessions
  (0.43), and 11.0 over the AUV session (0.34).

**GP4.**
- **The drop is smaller and slower.** The mean fell from 22.2 in the
  10 minutes before T1 to 14.9 in the 10 minutes after (ratio 0.67). By
  minute it held near 20 until minute 44, then fell to 10.5 in minute 45, and
  stayed noisy after that.
- **It recovered in the gap.** The turtle-session mean was 11.6 (0.52), the
  gap mean 19.8 (0.89), and the AUV-session mean 12.9 (0.58). So the
  close-range camera shows a drop during each robot session and a recovery
  between them. The wide camera shows one drop that persists.

## Is a step this large unusual?

The statistic is the mean over the window after a point divided by the mean
over the window before it. At T1 it was compared with every point, on a 10 s
grid, whose two windows fit inside the pre-session period (42.5 min). The gap
between sessions (55.0 min) gives a second reference. Neighbouring grid points
overlap almost completely, so they are not independent. The number of
non-overlapping before-and-after blocks is the honest sample size:

| window | independent blocks, pre-session | independent blocks, gap |
|---|---|---|
| 10 min | 2 | 2 |
| 5 min | 4 | 5 |

The fractions below are descriptions, not p-values.

| camera, window | ratio at T1 | pre-session: lowest ratio | pre-session: share at or below T1 | gap: lowest ratio | gap: share at or below T1 |
|---|---|---|---|---|---|
| GP1, 10 min | 0.38 | 0.80 (of 136 points) | none | 0.53 (of 211) | none |
| GP1, 5 min | 0.37 | 0.40 (of 196) | none | 0.57 (of 271) | none |
| GP4, 10 min | 0.67 | 0.65 | 2.9% | 0.56 | 25% |
| GP4, 5 min | 0.76 | 0.60 | 19% | 0.33 | 30% |

- **GP1:** the step at T1 is larger than any 10 min or 5 min step anywhere in
  the 42 minutes before the session or in the gap.
- **GP4:** the overall step is within the range seen elsewhere, about as large
  as the largest swings of the planktivore schools.

## Which groups account for the drop on GP4

Over the turtle session, GP4 counts fell by 10.65 detections per frame
against the 10 minutes before T1.

| group | change (per frame) | share of the drop |
|---|---|---|
| water-column planktivores | −5.12 | 48% |
| unknown fish | −4.28 | 40% |
| unlabelled detections | −1.49 | 14% |
| small wrasse | +1.32 | −12% (they rose) |
| every other group | under ±0.5 each | — |

- **Unknown fish** are crops the labeller could not identify, mostly small or
  distant fish, so this group probably includes more planktivores.
- **Unlabelled detections** are tracks too short to crop.
- **Planktivores are the group with an unusual step.** Their 10 min ratio at
  T1 was 0.44. That is below every pre-session point (lowest 0.48) and at
  the 2.4th percentile of the gap points.
- Nocturnal-sheltering fish, roving herbivores and territorial damselfish
  showed no step at T1. Their ratios were 1.22, 1.00 and 1.33, all inside
  the range seen elsewhere.

## Reading this

The drop is real and abrupt on GP1. On GP4 it is carried mostly by
water-column planktivores. Those schools are the fish that dominate GP1's wide,
open-water view, which fits the different sizes of the drop on the two
cameras.

**What this can't tell us** is the cause. With one session, the turtle's
arrival can't be separated from the time of day, or from the start of
operations: the boat, people at the surface, and launching and tethering the
robot. On GP1 the step comes within a minute of T1's marked start. That timing
is consistent with the turtle causing it. It is equally consistent with
anything else that started at the same time. On GP4 the decline starts 2–3
minutes later.
