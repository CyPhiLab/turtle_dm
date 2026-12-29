# turtle_dm

**Project page:** https://cyphilab.github.io/turtle_dm/ · **Paper:** [arXiv:2609.22594](https://arxiv.org/abs/2609.22594)

Analysis of fish behavior from GoPro video detections, producing per-frame metrics and figures. We compare two robot platforms, [Crush the sea turtle robot](https://arxiv.org/abs/2602.21389) and [CUREE](https://ieeexplore.ieee.org/abstract/document/10161282) (A Curious Underwater Robot for Ecosystem Exploration), to assess the disturbance to local fauna near a coral reef hotspot in the US Virgin Islands. We also compare to the response to a diver and to a shark. Tagged videos can be found on [Zenodo](https://zenodo.org/records/21841193?preview=1&token=eyJhbGciOiJIUzUxMiJ9.eyJpZCI6ImUwMGYyZGY4LTViNDMtNGE4Ni04NjIyLTBjOWYwMWNhNWMzMSIsImRhdGEiOnt9LCJyYW5kb20iOiI1NWU3NjkwYzU3ZjgzNDBkMjE0NDkxYWFmYThhYTY1NSJ9.LPaC2b25A3fF3h0QJNYnrknARBnR1ZwfEJDfpr4KuvrvBwEh0VPvFtq4jmlHdD1BiTW9mRLOAszlDk1jKgsPZA).

## Usage

Install dependencies:

```bash
pip install -r requirements.txt
```

## Disturbance metrics

Generate paper figures (outputs to `figures/paper/`):

```bash
python src/paper_figures.py
```

All metrics are computed per frame, then smoothed with a rolling window.

| Metric | Description |
|---|---|
| `fish_count` | Number of fish detected in the frame |
| `vertical_position` | Mean y-coordinate of all fish |
| `signed_reef_distance` | Mean signed distance of each fish to the reef boundary: positive in open ocean, negative on reef |
| `centroid_speed` | Frame-to-frame displacement of the school centroid |



## Sound analysis

The sound pipeline requires the raw GoPro MP4 files from an external drive. Run the steps in order:

**1. Extract transect audio** — pulls ±30 s windows around each transect from both GoPro 1 and GoPro 4, applies spectral noise subtraction, and saves cleaned WAVs to `sound/transects/`:

```bash
python -m src.sound.extract_transect_audio \
    --gp1-dir /path/to/GoPro1 \
    --gp4-dir /path/to/GoPro4
```

**2. Evaluate transect sound** — loads the cleaned WAVs, groups by robot type (AUV / Turtle / Control), and writes spectrogram, RMS, SPL, and mean-spectrum figures to `figures/sound/transects/`:

```bash
python -m src.sound.evaluate_transect_sound
```

## Species labelling (GoPro 4)

GoPro 4 sits close to the reef, so most fish in its view are large enough to identify. This pipeline labels them by species and functional group so the disturbance metrics can be split by group. Labelling uses Claude Code in headless mode (`claude -p`), which runs on the Claude account the CLI is logged in with. No API key is needed, and usage counts against that account's plan limits.

Run SAM3 on the GoPro 4 videos first with `src/species/sam3_detect.py`. It writes `data/GP4/<video_id>/fish_detections.csv` in the same format as GoPro 1 and processes only the frames inside the transect windows. One video per call, so a SLURM array can split the work (`--list-videos` prints the videos needed):

```bash
python -m src.species.sam3_detect --video-dir /path/to/GoPro4 --out data/GP4 \
    --video GX100407 --time-offset-file config/gp4_clock_lag.csv \
    --conditions turtle auv control diver --rename 534:407 --rename 533:406
```

The SAM3 environment used for GoPro 1 no longer exists, and a rebuilt one does not reproduce `data/GP1` exactly. The default cutoff of 0.30 gives the same detections per frame as GoPro 1 (32.3 vs 32.4 on 300 test frames), with about 82% of detections matching. See the script's docstring.

Then run the steps below from the repository root.

**1. Cut crops.** Removes duplicate masks, links detections into tracks, and saves up to 3 crops per track for every transect window plus 30 s on each side. GoPro 1 video IDs are mapped to GoPro 4 with `--rename 534:407` (the default; add `--rename 533:406` for the diver day). The two cameras' clocks differ by a different amount in each video (1-4 s, from audio cross-correlation with `src/species/audio_lag.py`), so pass `--time-offset-file config/gp4_clock_lag.csv`.

```bash
python -m src.species.extract_crops \
    --video-dir /path/to/GoPro4-turtle-dm \
    --detections data/GP4 \
    --out species_work/gp4 \
    --conditions turtle auv control
```

**2. Build contact sheets.** Puts crops into numbered 4 x 4 grids, shuffled so each sheet mixes conditions.

```bash
python -m src.species.contact_sheets --work species_work/gp4
```

**3. Label with Claude.** Makes one fresh call per sheet, with the Read tool only and a JSON schema that limits answers to the codes in `config/species_list.csv` plus `unknown_fish`, `off_target` (the crop centre is on background next to a fish) and `not_fish`. Functional groups are in the list; `damsel_or_chromis_unid` maps to `unassigned` so it can be left out of comparisons. The prompt is in `config/species_prompt.md`. The script resumes where it left off, so re-run it after a usage limit or a job time limit. Use `--dry-run` to print the prompt and `--limit 20` for a pilot run.

```bash
python -m src.species.label_with_claude --work species_work/gp4 --jobs 2
```

**4. Merge.** Writes per-crop labels, a confidence-weighted vote per track, and per-frame counts by functional group for every window.

```bash
python -m src.species.merge_labels --work species_work/gp4
```

**5. Check against an expert.** Draw a sample stratified by model label, have a fish expert fill in `expert_code` without seeing the model's labels, then score agreement at the species and group levels.

```bash
python -m src.species.merge_labels --work species_work/gp4 --make-validation 250
python -m src.species.merge_labels --work species_work/gp4 --score species_work/gp4/validation/expert_labels.csv
```

`config/species_list.csv` is a starting list of common US Virgin Islands reef fish. Edit it to match what is actually in the footage before labelling. Its `functional_group` column sets how species are pooled. Each label file records the exact model that produced it, and `labels/run_info.json` records the CLI version and a hash of the prompt.

On a cluster, steps 1, 2, 4 and 5 run anywhere. Step 3 needs outbound internet and a `claude` CLI that is already logged in (run `claude` once and sign in), which on many clusters means a login node or a data-transfer node, not a compute node.

**6. Response by functional group.** `python -m src.species.group_response --work species_work/gp4` applies the paper's middle-vs-ends contrast to GoPro 4 counts per functional group (mean count per frame in each window; the GP1 tests are imported unchanged) and writes `analysis/group_tests.csv`.

## Human validation

The validation sample in `species_work/gp4/validation/` (375 crops, stratified by model code with at least 5 per code) is labelled by people with a self-contained web page. Nothing on the page shows the model's labels.

**1. Reference photos.** Downloads openly licensed iNaturalist photos for each code into a gitignored folder. Needs outbound internet. The photos are for internal labelling only: several licences forbid redistribution, so don't commit them or use them in the paper. Codes whose scientific name lists several taxa ("X or Y") are skipped on purpose; the page shows the related species instead. Re-running only retries codes that have no photos yet. You can add your own JPEGs to `<out>/<code>/`.

```bash
python -m src.species.fetch_reference_images --out species_work/reference_images
```

**2. Labelling page.** Builds one HTML file with the crops and reference photos embedded, so it works offline in any recent browser. Each labeller enters their name, types to filter the codes, looks at the reference photos of the highlighted code, presses Enter to assign it (1/2/3 set confidence), and downloads a CSV at the end. Labels autosave in the browser. Skipped crops are left blank.

```bash
python -m src.species.labeling_page --work species_work/gp4 --ref-dir species_work/reference_images
# -> species_work/gp4/validation/labeling_page.html, one copy per labeller
```

**3. Scoring.** Pass one CSV per rater. Each crop is weighted by (share of all crops with its model code) / (share of the sample with that code), because the sample oversamples rare codes. The weighted numbers estimate agreement over all crops; the unweighted numbers describe the sample. For the model against each rater, the script reports:

- unweighted and weighted accuracy, with a 95% bootstrap interval resampled within each model-code stratum (2,000 draws);
- Cohen's kappa, unweighted and from the weighted confusion matrix;
- at species level, the fractions that are exact, compatible (a family code such as `wrasse_unid` against one of its species) and conflicting.

With two or more raters, it also reports each pair's agreement and kappa, and the model's accuracy on the crops where both raters gave the same code. That is the combined reference, so in a paper quote it alongside each rater separately. Blank codes count as skipped and are excluded. Per-code precision and recall in `agreement.csv` are unweighted.

```bash
python -m src.species.merge_labels --work species_work/gp4 \
    --score expert_labels_rater1.csv expert_labels_rater2.csv
# -> validation/agreement_summary.csv, validation/agreement.csv
```

## Structure

```
config/   — constants, paths, transect definitions, ocean masks
data/     — per-clip fish detection CSVs tagged with SAM3
src/      — analysis code, figure generation, species labelling (src/species)
figures/  — output figures
```


