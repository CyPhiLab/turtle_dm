# Summary of the session-drop, FID, diver-control and GP4 checks (30 Dec 2026)

The plan for sections 1–5 was written into `src/analysis/SESSION_FID_PLAN.md`
and committed (7e1758b) before any results were looked at. The paper's
scripts and the files under `outputs/` were not changed. Each section has its
own README with the full tables.

## 1. Session-level drop at T1 (`results/session_drop/`)

`src/analysis/session_drop.py` compares the 10 minutes before T1 (minute 42.5
on the GP1 clock) with the 10 minutes after it, and with the turtle session,
the gap between sessions and the AUV session. It also compares the step at T1
with steps at every 10 s point in the pre-session period and in the gap.

On GP1 the mean count fell from 32.6 to 12.4 per frame (ratio 0.38), within
one minute of T1's marked start. It stayed low through the turtle session
(0.37), the gap (0.43) and the AUV session (0.34). That step is larger than
any 10 min or 5 min step elsewhere: the lowest pre-session 10 min ratio was
0.80 and the lowest in the gap 0.53. Those reference periods hold only two
independent 10 min blocks each (four or five at 5 min), so these are
descriptions, not p-values.

On GP4 the drop was smaller (0.67) and started 2–3 minutes later. It
recovered in the gap (0.89), and the step is within the range seen elsewhere
(2.9% of pre-session points were at or below it). Water-column planktivores
account for 48% of the GP4 drop and unidentified fish for another 40%.
Planktivores alone had a 10 min ratio of 0.44, below every pre-session point.
Nocturnal, roving-herbivore and territorial groups showed no step.

With one session, the turtle's arrival cannot be separated from the time of
day or from the start of operations (boat, people at the surface, launching
the robot). The README says so.

## 2. GP1 robot segmentation pilot: not run

The SAM3 jobs for the pilot failed: Hugging Face returned 401 (gated
repository) for `facebook/sam3`. The local Hugging Face cache was recreated
on 30 Dec and now holds no model files and no login token, and no local
checkpoint exists. The three pilot chapters (GX100534, GX110534, GX180534) are
downloaded to `~/usvi_video/2024-11-15/GoPro1/`, and the prompts and go
criteria are fixed in the plan. No contact sheets or ground truth were made,
so there is no detection rate, false-positive rate or best prompt to report.
Once someone logs in to Hugging Face again on the cluster, the pilot can run
as planned. `config/transects.py` was not changed.

## 3. Revised FID (`results/fid_revised/`)

`src/analysis/fid_revised.py` divides each pass by its own pre-entry level,
fixes L0 at 1, uses the transect midpoint as the reference, and bootstraps
over passes (2,000 draws). The segmented closest-approach reference was
dropped because section 2 could not run. For fish count, x_FID (seconds
before the midpoint) was 5.3 s for all turtle passes (95% CI 2.4–20.9), 3.6 s
for turtle passes of 80 s or less, 19.7 s for longer ones (1.8–47.5), 18.0 s
for the AUV (4.0–26.0) and 10.1 s for the diver (8.2–12.1). The normalised
level at the midpoint was 0.73 for the turtle, 0.68 for the AUV and 0.47 for
the diver.

Spatial entropy gave the same order, but the turtle's interval includes zero.
The model-free onset was later for the turtle (median 17.1 s) than for the
AUV (1.6 s), Mann-Whitney p = 0.0025. Expressed as a fraction of pass
duration, that difference is not significant (p = 0.14), so it largely
reflects the AUV's shorter passes. The README says that equal seconds are not
equal distances, since neither robot's speed is known.

## 4. Same-day diver controls (`results/controls/`, section 4)

`src/analysis/diver_controls.py` matches the four diver clips of 14 Nov with
random no-diver clips of the same lengths and runs the resampling test from
`resample_controls`. Its Δ values match the paper loader's exactly.

GP1, same-day null:
- The diver ratio ΣΔ/Σbaseline was −0.39. The null median was −0.17, the null
  95% range −0.25 to +0.05, and the null minimum −0.27 (p = 0.0002; mean
  relative Δ also p = 0.0002).
- Only about 9.6 minutes of no-diver footage exist that day, so each
  partition holds just 5 clips and the null draws overlap heavily. The p-value
  overstates the evidence. The effect size against the null range is the
  safer reading.

GP1, 15 Nov no-robot null: p = 0.030 (mean relative Δ p = 0.003).

GP4, 15 Nov null:
- The diver ratio was −0.17, inside the null 95% range of −0.33 to +0.35
  (p = 0.39).
- The GP4 same-day test was not run, because the GP4 no-diver footage of
  14 Nov has no SAM3 detections, and the same Hugging Face failure blocks
  making them.
- Functional groups for the diver day were not done for the same reason.

## 5. GP4 reviewer checks 1 and 2 (`results/reviewer_checks_gp4/`)

`src/analysis/reviewer_checks_gp4.py` runs the unchanged pass-order and
duration functions from `reviewer_checks.py` on GP4. It covers overall
detections and the five groups with start levels of at least 0.05 in both
robots, with BH FDR across groups.

As on GP1, the start level falls through each session: turtle ρ = −0.63
(p = 0.007), AUV ρ = −0.53 (p = 0.025). Per-pass Δ shows no reliable trend with
pass number or with duration.

Two GP4-only patterns are best treated as exploratory:
- **Turtle Δ alternates between consecutive passes:** lag-1 r = −0.46,
  p = 0.029; overall detections, so outside the FDR family.
- **Territorial damselfish drops shrink:**
  - AUV: they shrink with pass number (FDR 0.004);
  - pooled: they shrink with pass duration (FDR 0.016).

Water-column planktivores' turtle start level falls steeply across the
session (ρ = −0.76, FDR 0.002). That matches section 1.

## 6. Real sea-turtle pass: not done

The request gave the video, start and end as placeholders
(`<VIDEO e.g. GX1x0534>`, `<START s>`, `<END s>`), so there is nothing to
enter. I also held off because adding it to the paper figures means changing
the paper's scripts, which the same request said not to do. I need the actual
chapter and times. I also need to know whether the paper figure scripts may
be edited for this, or whether the pass should go into new copies of those
figures instead.

## 7. Expert validation status

Reference photos are fetched: 439 iNaturalist photos covering 75 of the 76
species codes, with credits in `species_work/reference_images/attribution.csv`.
They are not committed, because of their licences.
`territorial_damsel_unid` has no photo, on purpose.

The labelling page is built: `species_work/gp4/validation/labeling_page.html`,
28 MB, also zipped as `labeling_page.zip`, 20 MB.

No rater CSVs have come back yet, and `expert_labels.csv` has no filled
labels. Scoring (`merge_labels.py`) is ready for when they arrive.

## Decisions made after seeing results

- **Onset as a fraction of pass duration (section 3).** I added this Mann-Whitney
  test after seeing that the turtle's onset was much later in seconds. It is
  labelled post hoc in the code, the CSV and the README.
- **Same-day diver p-value (section 4).** After seeing how few no-diver clips fit
  into 14 Nov, I added the caveat that the p-value overstates the evidence,
  and I give the effect size against the null range instead.
- **No closest-approach reference (sections 2 and 3).** The second FID reference
  and every pass-level timing were dropped because SAM3 could not be loaded.
  This was not a choice based on the results.
- **Overall counts only for the GP4 diver day (section 4).** The GP4 diver-day
  groups and the GP4 same-day null were dropped for the same reason.
- **Exploratory GP4 patterns (section 5).** The alternating turtle Δ and the
  territorial damselfish trends are flagged as exploratory in the README
  because they appear on GP4 only. This framing was chosen after seeing them.
