# GP1 robot segmentation pilot

**Produced by:**
- `src/analysis/robot_seg_pilot.py`: SAM3 on the GPU;
- `src/analysis/robot_seg_eval.py`: scoring.

**Plan:** `src/analysis/SESSION_FID_PLAN.md`, section 2.

**Result:** the pilot did not meet the go criterion. As the plan specifies, the
full run over every pass and the closest-approach version of the revised FID
(section 3b) were not done.

## What was run

The SAM3 image model was run on every frame (29.97 fps) of three windows of
15 Nov GP1 footage, each covering the pilot passes plus 30 s buffers:

| video | window (s) | pilot passes | marked transect times (s) |
|---|---|---|---|
| GX100534 | 390–705 | T1, T2 | T1 420–470; T2 530–675 |
| GX110534 | 180–300 | T4 | 210–270 |
| GX180534 | 225–500 | A1, A2, A3 | A1 255–280; A2 346–374; A3 453–470 |

About 21,000 frames in all. Each frame was run with six text prompts:
- "underwater robot"
- "robotic sea turtle"
- "sea turtle"
- "yellow underwater vehicle"
- "scuba diver"
- "remotely operated vehicle"

For each prompt the top three masks per frame were kept, with their score,
area, centroid and box.

**Ground truth.** I marked by eye, at 1 fps on contact sheets, whether the robot
was visible. Each second was marked visible, absent or uncertain; the
uncertain seconds (one or two at each edge of each span) were left out of
the scoring. The marks are in `ground_truth_1fps.csv`: 287 visible seconds
and 413 absent seconds.

## What the footage shows

Two things came out of the marking itself, before any scoring.

**The marked transect times do not match when the robot is in view on GP1.**

| pass | marked times (s) | visible on GP1 (s) | how it appears |
|---|---|---|---|
| T1 | 420–470 | 463–488 | as a small distant silhouette |
| T2 | 530–675 | 592–668 | |
| T4 | 210–270 | 221–247 | |
| A1 | 255–280 | 229–262 | approaching from far away |

The transect times were presumably marked from operations or from another
view. Either way, GP1 visibility can lag or lead them by tens of seconds.

**A2 and A3 are one visible span on GP1.** Between them the AUV hovers far off
but stays in view (about 375–455 s). The six pilot passes therefore form
five visible spans: T1, T2, T4, A1, and A2–A3. The entry/exit criterion
("at least 5 of 6 passes") was applied as "all but one of the 5 spans".
This adaptation was made after seeing the footage. T3 begins inside the T2
buffer, is cut by the window, and was not scored.

## Scores

Each prompt's cutoff is the lowest score cutoff on a 0.05 grid whose
false-positive rate is at most 0.05. The table gives single prompts. The 15
unions of two prompts are in `operating_points.csv`.

| prompt | cutoff | detection rate | false-positive rate | spans with entry and exit within 1 s |
|---|---|---|---|---|
| remotely operated vehicle | 0.10 | 0.850 | 0.022 | 2 of 5 |
| scuba diver | 0.50 | 0.826 | 0.039 | 2 of 5 |
| robotic sea turtle | 0.05 | 0.383 | 0.007 | 1 of 5 |
| yellow underwater vehicle | 0.25 | 0.296 | 0.024 | 1 of 5 |
| sea turtle | 0.10 | 0.185 | 0.039 | 0 of 5 |
| underwater robot | 0.55 | 0.174 | 0.029 | 0 of 5 |

**Best prompt: "remotely operated vehicle".**
- It meets the detection and false-positive criteria only just (0.850 and
  0.022).
- Its scores are low: the cutoff is 0.10, and at 0.15 detection falls to
  0.76.
- The best union, "robotic sea turtle" + "remotely operated vehicle",
  reaches 0.871 detection, 0.022 false positives, and still 2 of 5 spans.
- No prompt or pair meets all three criteria.

**Detections land on the robot.** Boxes drawn on sample frames show the best
mask on the robot whenever it scores above the cutoff.

**Split by robot** ("remotely operated vehicle", cutoff 0.10), the two robots
behave very differently:

| robot | detection rate | false-positive rate |
|---|---|---|
| AUV | 0.97 | 0.07 |
| turtle | 0.72 | 0.00 |

**AUV: entry and exit are placed well.**
- A1: −0.9 s and −0.1 s.
- The A2–A3 span: 0.0 s and −0.3 s.
- Its false positives come from one fixed object at the right edge of the
  frame, which scores about 0.10–0.13 in a handful of frames, and from two
  frames at the start of the window.

**Turtle: placement fails.**
- T1 is never detected at this cutoff: at that distance it is a faint silhouette
  about 200 px across in a 3840 px frame.
- T2's segmented entry is 20 s late. The turtle is far off and partly behind
  the pillars for its first 20 s.
- T4's exit is 5 s early, as the turtle passes behind the pillars.

## Why it failed

The turtle robot is dark, and it is often far from GP1 or seen against the
pillars. SAM3 finds it reliably only when it is close. The marks show it
spends much of each pass at a distance. So the frames that matter most for
timing (first appearance, last appearance, and closest approach on long
passes) are exactly where detection is weakest.

The AUV is segmented well. A test made only for the AUV would probably pass
the planned criteria once the fixed right-edge object is masked out. But the
plan asks for both robots, and that change would be decided after seeing
the results, so it was not made.

A third reason the pass-level timing would be hard to use anyway: GP1
visibility differs from the marked transect times by up to 60 s. Any
closest-approach reference would first need a decision on which timing
defines a pass.

## Files

| file | content |
|---|---|
| `ground_truth_1fps.csv` | visibility marks, by video and second |
| `rates.csv` | detection and false-positive rate, per prompt or pair and per cutoff |
| `operating_points.csv` | each prompt or pair at its chosen cutoff, with the go decision |
| `spans.csv` | segmented entry and exit against the marks, per span |

The per-frame SAM3 output (about 220,000 rows) is in `species_work/robot_seg/`,
which is not committed.
