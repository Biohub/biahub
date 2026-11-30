---
name: register-with-engine
description: >-
  Estimate and apply the fluorescence -> label-free registration (or the stabilization)
  of a mantis or DragonFly dataset with biahub's registration engine (`biahub
  estimate-transform` then `biahub apply-transform`) on the Bruno HPC cluster, through the
  Nextflow workflow `nextflow/registration_wf.nf` (or the plain CLI for quick or
  interactive runs). Finds the moving and reference stores, picks the method (beads on a
  beads well; on cells without beads, nuclei_matching, ants or a stack such as local phase
  correlation then ANTs, chosen by a benchmark on held-out positions), builds the config from a
  template, scaffolds a run script, launches it in tmux, monitors it, reads the report,
  checks the result, compares against a previous registration if one exists, and
  optionally applies it. Also moves an old estimate-registration / register / stabilize
  setup to the engine. Use when asked to "register", "estimate the registration for",
  "stabilize", "run registration on" a named dataset, or to migrate an old registration
  config or script.
---

# Register a dataset with the registration engine

Invocation: `/register-with-engine <DATASET_NAME> [--well R/C/FOV] [--apply]`, or any
request to estimate, run or apply registration or stabilization for a dataset.

Registration is estimated per timepoint on the **beads well** (both optical arms or
cameras see the beads) and applied to every sample well; without beads, it is estimated on
cells (nuclei, or the images themselves: step 4b chooses how). Stabilization is estimated
per position on the sample wells themselves.

Which positions are estimated is always the user's choice (the positions passed): one
position gives one transform list shared by every position; several give one list each
(stabilization, or a registration that varies across the plate), or, with `pool:`, one
shared list pooled from them (the medoid; `pool: {z: median}` keeps its yx and takes the
positions' median z, for a plate whose z differs by well). `transform_spread`
(`biahub.estimate_transform`) says from estimates on a sample whether the plate needs one
transform, one per position or one per timepoint.

**Two ways to run it** (same code, same results):

- `templates/run_registration_nf.sh` -> `nextflow/registration_wf.nf` (default for production):
  Nextflow fans out one task per position x timepoint, retries preempted / timed-out /
  OOM tasks, sizes resources from the plan, and `-resume`s; it can apply in the same run.
- `templates/run_estimate_transform.sh` / `run_apply_transform.sh` -> the plain CLI, which
  submits its own SLURM jobs: quick single-position runs, and **manual** registration
  (interactive: napari plus a terminal, so it cannot run in Nextflow).

**Changing the engine** (a new method, block, score metric or setting, or a fix to how
results are computed) is not a run: follow `docs/registration/contributing.md`. This
skill changes with the engine -- a method gets a row in `references/methods.md` and a
template here (`tests/test_registration_rules.py` checks both).

## Tools: use these before writing your own

Every step below has a command or helper. Write a script only for what this table does not
cover, and say in the wrap-up which one you wrote and why (it is a gap to report).

| Task | Tool |
|---|---|
| estimate a transform | `biahub estimate-transform` (`templates/run_estimate_transform.sh`; Nextflow: `templates/run_registration_nf.sh`) |
| apply it | `biahub apply-transform` (`templates/run_apply_transform.sh`; `--timepoints` for a subset) |
| measure it in µm (tiles, points, z) | `biahub evaluate-transform` (`--landmarks beads\|nuclei`, `--figures`); Python `biahub.registration.evaluate.evaluate` |
| figures without a display (overlays, residual arrows, z) | `evaluate-transform --figures`; `biahub.registration.view.plot_evaluation(record, path=...)`; `view.overlay(moving, reference)` for an RGB image; `view.animate_evaluation` for a video |
| look in napari | `biahub.registration.view.visual_check(mov, ref, transform, ref_um)` |
| how far apart two transforms are | `Transform.displacement_to(other, shape_zyx, voxel_um)` (`max_um`, `mean_um`, `max_z_um`, `max_yx_um`); `Transform.decompose(mov_um, ref_um)` for scale, rotation, shear |
| read a transforms file | `biahub.settings.load_transform_settings(path).transform_for(t, position)` (forward) |
| an old `estimate-registration` / register config, or a previous registration to compare with | `biahub convert-settings` (a registration written in the stabilize schema, as the 2025 mantis `1-register/registration_settings.yml`: add `--reference-channel Phase3D`) |
| how many beads or nuclei a FOV has | `biahub.registration.methods.landmark.bead_matching.detect_beads(volume, voxel_um, threshold_abs)`; `...nuclei_matching.detect_nuclei(volume, voxel_um)` |
| which positions to use | `biahub.registration.benchmark.survey_positions`, `select_positions` |
| choose a pipeline for new data | step 4b: `write_benchmark_config`, `nextflow/registration_benchmark_wf.nf`, `select_pipeline` |
| one transform for a plate, or one per position | `biahub.estimate_transform.transform_spread`; `pool:` in the config |
| replace some timepoints with another run's | `biahub substitute-transforms` |
| turn two channels' stabilizations into one channel onto the other (single-timepoint channel offsets) | `biahub compose-transforms` |
| the geometry the stores imply (mantis turn, voxel sizes) | the `shapes` method (`templates/estimate-transform-shapes.yml`) |

## 0. Load context

- `references/methods.md`: which method for which job, the `preprocess` blocks, the
  `score` (metric, blocks, report), ANTs and its initial transform, `transform.initial`
  (where each estimate starts, propagation),
  thresholds and their caveats.
- `references/transforms-file.md`: forward vs inverse direction, statuses, shared vs
  per-position lists.
- `references/datasets.md`: where the stores live and the known beads wells.
- `references/recovery.md`: read before acting on any failure.

Read all four before step 2: `datasets.md` holds what this dataset's stores look like and
what was cleaned; `methods.md` what each method needs.

## 1. Confirm the environment

- On Bruno (`hostname` shows `gpu-*` / `cpu-*` / a login node; `squeue` works).
- The biahub checkout runs from `main`, clean apart from untracked scratch;
  `source .venv/bin/activate` (a checkout without its own venv: another biahub venv plus
  `export PYTHONPATH=<checkout>`, as the templates' `VENV` does); check with
  `python -c "import biahub; print(biahub.__file__)"` run outside the repo, and
  `biahub estimate-transform --help` renders.
- Nextflow: `module load nextflow` (needs Java 17+), then `nextflow -version`.
- Run every launch inside tmux: SSH drops have killed sessions before.

## 2. Find the inputs

- moving: the fluorescence store -- mantis: the deskewed light-sheet, beads channel (`GFP
  EX488 EM525-45` or `mCherry EX561 EM600-37`, whichever shows the beads); DragonFly: a
  `*-Prime_*` channel of the converted store.
- reference: the reconstructed phase store (`Phase3D`), or, registering on cells, a virtual
  staining store (`nuclei_prediction` against a nuclear label).

Locations differ per project family: read `references/datasets.md` now, before building
anything. Check both stores exist for the positions and timepoints you need and read one
chunk of each. Intermediates are often cleaned:

- mantis `1-preprocess/label-free/0-reconstruct` gone: use the Phase3D (and the virtual
  stains) of `2-assemble/<DATASET>.zarr`, on the same grid; a recovered copy may sit in
  `/hpc/projects/tlg2_mantis02` (same dataset name). Only if neither exists, reconstruct just
  the positions and timepoints you need (`biahub reconstruct` takes a timepoint list) with the
  project's own `phase_config.yaml`, into a separate folder per reconstruct (they share the
  transfer-function file name), with a time limit: a whole FOV's sbatch can ask for 350 GB.
- DragonFly `0-convert/beads.zarr` holds the BF and the fluorescence only: reconstruct its
  phase first (references/datasets.md, "DragonFly beads"), on the plate's z step.

## 3. Identify the beads well (or decide there are none)

Use `--well` if given; otherwise `references/datasets.md`. Verify rather than assume: a
previous `1-register/estimate-registration*.sh` names it, or run bead detection on one
timepoint of the candidate with the template's `moving_peaks_settings` and confirm tens of
peaks (a sample well gives none or a few). Without beads, pick one FOV with clear structure
in both channels for `ants`, and plan the initial transform (`references/methods.md`, "ANTs").

## 3b. Known project families: run their pipeline

For the families below, do not design a pipeline: run the one in the table, as it is, and
evaluate it (step 9b). A new pipeline is chosen (step 4b) only for data outside the table,
or after the user agrees, when the family's pipeline failed.

| Family | Case | Pipeline |
|---|---|---|
| mantis v1 (tlg2_mantis, A549 organelle_dynamics) | a beads well | `templates/estimate-transform-bead_matching.yml` on the beads well, every timepoint, onto Phase3D; applied to the sample wells |
| mantis v1 | no beads well | `templates/pipelines/mantis_shapes_ants_vs.yml`: shapes (the light-sheet turn), then ANTs similarity, a membrane fluorescence channel onto the virtual-stained `membrane_prediction` -- never Phase3D itself (it fails on cells) |
| mantis v2 (`0-flatfield` ... `4-assemble`) | any | **no registration**: the arms are aligned on acquisition (BF and fluorescence in one deskewed store); only stabilization applies. Asked to register, say so and stop. One exception, per timepoint: see "mantis v2: channels offset at single timepoints" below |
| DragonFly (organelle_box) | a beads store | `templates/estimate-transform-bead_matching.yml` on the beads FOV (its phase reconstructed first), yx and z from the beads; one transform for every `*-Prime_*` channel (one camera) |
| DragonFly | no beads | `templates/pipelines/local_pcc_ants.yml`, DAPI onto the virtual-stained `nuclei_prediction`, on one FOV with many nuclei; checked with `--landmarks nuclei` on 2-3 held-out FOVs; one transform for every `*-Prime_*` channel |

**When the family's pipeline fails** -- the estimate never leaves its start, scores sit at
noise level (correlation ~0, or the unregistered pair scores as high), the held-out
evaluation is no better than the project's previous registration, or the user rejects it in
the visual check: stop. Tell the user what failed and how (numbers, figures), and ask
whether to search for another pipeline (step 4b). Either way, draft a GitHub issue on
biahub (`gh issue create` only after the user approves the text): dataset, family, the
pipeline and config, what failed, the evaluation, and what was tried next.

### mantis v2: channels offset at single timepoints

Each channel is acquired as its own z-stack (~5 s apart on mantis v2), so a sample that
moves between stacks -- a zebrafish twitch -- leaves one channel offset from the other at
that timepoint only; stabilization moves every channel together and cannot see it. Found
on mantis v2 neuromast timelapses (cldnb GFP cell bodies, mCherry membranes): 1-3% of
frames, each one over-split by segmentation and a likely red flag in tracking.

- **Measure first**: score the two channels against each other per timepoint with
  `mask_exclusion` (complementary markers barely overlap when aligned), cropped to the
  sample; a frame whose score drops below its neighbours' is offset.
- **Do not register the two channels directly** when they mark different structures
  (`frame: cross` between them): mutual information and correlation assume shared
  structures, and ANTs found wrong transforms (z squeezed ~30%, normal frames damaged).
- **Register each channel onto its own neighbours, then compose**: for each channel, the
  frames to fix in `time_indices` (increasing, without repeats), `reference.frame:
  neighbours` with `window: 1`, `method: ants` (`transform.type: euclidean` for the
  reference channel; `affine` or `euclidean` for the offset one -- a move during the stack
  is not a pure translation), then `biahub compose-transforms -c <offset channel> -r
  <reference channel> -o <channel>.yml` and `apply-transform` of that file to the offset
  channel. Keep a correction only where it raises `mask_exclusion` back toward the
  neighbours'; about a quarter of offset frames are not recoverable by one transform (the
  move happened during the stack) -- leave those to temporal label repair and flag them.
- Neighbours must be clean: a frame next to another offset frame has a contaminated
  reference.

## 4. Build the config

Start from a template in `templates/` (all load with the current schema; a test keeps them
so):

- `estimate-transform-bead_matching.yml`: beads registration (production settings, `spectral: always`).
- `estimate-transform-ants.yml`: registration without usable beads (intensity-based, e.g.
  fluorescence onto virtual staining); its header lists the fields to decide.
- `estimate-transform-manual.yml`: a hand-picked registration in napari (plain CLI only).
- `estimate-transform-nuclei_matching.yml`: nuclei registration (DragonFly DAPI onto virtual-stained nuclei).
- `estimate-transform-shapes.yml`: the registration the stores' metadata implies (a geometry check,
  or a first block).
- `estimate-transform-focus_finding.yml`, `estimate-transform-phase_cross_corr.yml`: stabilization.
- `pipelines/`: the candidates step 4b compares -- single methods and stacks (e.g.
  `local_pcc_ants.yml`: local phase correlation for the coarse yx scale, rotation and shift,
  then ANTs).

If the project has an old `estimate-registration` / `estimate-stabilization` config,
convert it instead: `biahub convert-settings -c <old>.yml -o <new>.yml` (it keeps the initial transform,
the detection settings and, for beads, propagation; old ANTs fields become blocks). Then
set:

- `transform.initial`: `{from: matrix, matrix: <the previous run's approx_transform>,
  direction: inverse}` when the instrument geometry is the same; add `propagate: true`
  for drifting bead series (what most production configs used), leave it out to estimate
  every timepoint independently.
- `time_indices`: `all` for production, a short contiguous range for a smoke run.
- `preprocess`: what to do to the volumes before the method, chosen from what you see
  (`references/methods.md`: a block per situation); empty for beads.
- `score`: the metric, its own blocks, and `report` metrics to read next to it (worth
  setting for any correlation-scored method).

## 4b. Choose a pipeline for new data

For data outside step 3b's families (or when the user agreed to search after a family's
pipeline failed), compare a few pipelines (`templates/pipelines/`: single methods and stacks)
on held-out positions instead of guessing, with `biahub.registration.benchmark`:

```python
from biahub.registration.benchmark import (
    select_pipeline, select_positions, survey_positions, write_benchmark_config,
)
# the reference is usually another store: survey it too, so positions it lacks are skipped
rows = survey_positions(
    moving_positions, [moving_channel], nuclei=True,
    reference_positions=reference_positions, reference_channel=reference_channel,
)
estimate_on, held_out = select_positions(rows)  # most spread-out structure; other wells
write_benchmark_config(
    "benchmark.yml", "<case>", moving_store, reference_store, moving_channel,
    reference_channel, estimate_on, held_out,
    {"ants": "pipelines/ants.yml", "local_pcc_ants": "pipelines/local_pcc_ants.yml"},
    landmarks="nuclei",  # or "beads", or None; a stabilization: reference None, evaluate_t
)
```

Run `nextflow run nextflow/registration_benchmark_wf.nf -profile slurm --benchmark
benchmark.yml --output $(realpath runs/benchmark) -resume`, then
`select_pipeline("runs/benchmark/benchmark.csv", case="<case>")`: it returns the pipeline
(or None) and the reason -- landmark residuals when every pipeline matched enough, else
the tiles; a pipeline that failed on a position cannot win; a tie goes to fewer blocks;
nothing wins unless it clearly beats the unregistered pair. Show the reason with the plan,
and check the winner is plausible before taking it (z scale ~1, the expected camera scale):
it ranks by residuals, not by geometry (ANTs alone can put a camera's yx scale into z).
On a 2048 x 2048 plate expect ~1 h: ANTs ~45-55 min per estimate at the workflow's 4 CPUs,
~6 min per candidate x position to evaluate.

## 5. Present the plan

Show: dataset, beads well, moving/reference stores and channels, T and volume shape, the
config path and its non-default fields, the positions to estimate on and to apply to, how
it runs (Nextflow or the plain CLI), the output directory, expected cost (independent: one
task per position x timepoint, ~2 min each, then one per flagged timepoint to repair;
propagation: one sequential task per position, budgeted ~10 min per timepoint; ants: ~10-30
min and ~32 GB per estimate on a 2048 x 2048 x 66 pair), and what will be compared against
and how the result will be checked. Wait for a go.

## 6. Scaffold the output directory

Under the project (mantis: e.g. `<project>/1-preprocess/light-sheet/raw/1-register-engine/`,
next to any legacy `1-register/`; DragonFly: e.g. `<project>/2-register-engine/`, next to an
existing `2-register/` or `3-register/`; never overwriting either): copy the config and the run script --
`templates/run_registration_nf.sh` (Nextflow), or `run_estimate_transform.sh` (plain CLI)
-- and fill in its variables. The script is the run's provenance record; keep it there.

## 7. Launch in tmux

```bash
tmux new-session -d -s register-<DATASET> -c <output dir> \
  "./run_registration_nf.sh 2>&1 | tee registration_nf.log"
#  or, plain CLI: "./run_estimate_transform.sh 2>&1 | tee estimate_transform.log"
```

Relaunching the same script resumes: Nextflow's `-resume` skips finished tasks (the script
passes it) and, if the config or transforms file changed, reruns what reads it (from init:
a changed config starts the estimate over); the plain CLI's `--resume` keeps finished
timepoints and refuses if the settings or inputs changed. Either way a timepoint whose
job failed is redone. The run's records go in a folder named after the output
(`<out>/transforms.yml` -> `<run> = <out>/transforms/`), so several estimates can share
`<out>`; never run two launches on the same output at once. Nextflow retries preempted and
timed-out tasks itself (doubling the time after a time limit); for the plain CLI on large
volumes set a time limit in an sbatch file (`-sb`), which wins over every default
(`references/recovery.md`). The plain CLI submits to the `preempted` partition unless the
sbatch file sets `#SBATCH --partition=...`; set only what you need there -- a
`--mem-per-cpu` applies per CPU, and apply-transform asks for up to 32 CPUs per task (one
per timepoint x channel; it prints what it asks for).

## 8. Monitor

- `ls <run>/timepoints | wc -l` against T (per position: `<run>/positions/<r>/<c>/<f>/`).
- Nextflow: the progress table in the tmux pane; `<out>/.nextflow.log`; per-task logs in
  `<out>/nextflow/slurm_output/{estimate_transform,apply_transform}/`; `nextflow log` for
  past runs; `<out>/nextflow/report.html` and `trace.txt` when it ends.
- Plain CLI: `squeue -u $USER -h -o "%j %t" | grep estimate_transform | sort | uniq -c`; the
  flagging has run when it prints `flag: N of T timepoints flagged` (repair and sweep follow,
  when they are on).
- Done when `<run>/estimate_transform_report.json` exists (and, applying, the plate).
- A record with `"error"` set is a timepoint with no transform of its own (too few beads, an
  empty frame, or a cancelled job); its entry in `transforms.yml` is `unreliable` and its
  `note` says which.

## 9. Read the result

From `transforms.yml`, `<run>/estimate_transform_report.json`, `<run>/run_journal.json` and
the per-timepoint records `<run>/timepoints/<t>.json`:

- score distribution (median, min), `flagged`, `repairs` (accepted, repaired_from, before ->
  after), `filled_from` (the stand-ins), and the `unreliable` entries with their notes.
- per-timepoint `metrics`, in the records (`n_matched` close to the detected bead count;
  `median_residual` is in voxels of integer bead peaks, 1.5-2.5 on good timepoints: judge
  the registration in µm with step 9b, where good beads residuals are ~0.3-0.5 µm).
- `report` metrics next to each score (the config's `score.report`), compared with the
  unregistered pair.
- Correlation-scored methods (ants): do not trust the score or the `unreliable` status
  alone. Look at overlays -- an XY max projection and an XZ section, on FOVs not used for
  the estimate -- and check the transform is plausible (scale near the expected camera
  ratio, z scale ~1, small shear).
- If a previous registration exists: the difference between the two as the largest
  displacement over the volume (read both in the same direction:
  `references/transforms-file.md`). Equal scores with slightly different matrices are
  expected at the score's resolution (~1/N beads); a systematic difference above ~2 voxels
  on accepted timepoints needs a look.

## 9b. Evaluate

Scores rank candidates; they do not say how far off a registration is. Measure it in µm,
independently of the score, on one timepoint of the position it was estimated on and of
one or two held-out positions (for a beads registration, sample wells: real structure, as
the data will be used). From the command line, one row per candidate (the file's
transform, each block of its stack, the unregistered pair):

```bash
biahub evaluate-transform -m <store>/<fov> [<store>/<fov> ...] -r <reference store>/<fov> ... \
    -c <out>/transforms.yml -o <out>/evaluation.csv --timepoint <t> \
    [--landmarks nuclei|beads] [--figures]
```

How to evaluate (landmarks, compare, tile_px, grid, crop_px, per-channel bead thresholds,
reference_t, figures, blocks) goes in the config's `evaluation:` section, which
evaluate-transform reads from the run folder (editing it does not change the run); `-e
evaluation.yml` for a transforms file without a run (a hand registration); a flag
overrides either for one call. A stabilization takes no `-r` and is compared with its
reference frame (`--reference-t` to choose another; a `neighbours` run needs one). Or in Python, with `biahub.registration.evaluate`:

```python
import json
from biahub.registration.evaluate import evaluate
from biahub.registration.view import plot_evaluation
from biahub.settings import load_transform_settings

# position: the moving position's key (e.g. "A/1/0") for a per-position file, else None
transform = load_transform_settings("<out>/transforms.yml").transform_for(t, position)
# mov_zyx, ref_zyx: the moving and reference channels at t; *_um: each store's voxel size
record = evaluate(transform, mov_zyx, ref_zyx, mov_um, ref_um, landmarks="nuclei")
plot_evaluation(record, path="<out>/evaluation/<fov>_t<t>.png", title="<dataset> <fov> t=<t>")
json.dump(record.to_dict(), open("<out>/evaluation/<fov>_t<t>.json", "w"), indent=1)
```

Clicked landmarks are two N x 3 arrays of voxel z, y, x, one per channel, paired row by
row: `evaluate(..., landmarks=(moving_points, reference_points))`.

- `landmarks`: `"beads"` on a beads well -- leave out `--bead-threshold`: the command then
  reads each channel's own detection from the run (one threshold for both channels matches
  no beads on fluorescence against phase) -- `"nuclei"` when the moving channel shows nuclei
  (DAPI, H2B onto virtual-stained nuclei), `None` otherwise (images only).
- A sample FOV with sparse fluorescence (one neuromast, few cells) gives few or no tiles at
  the default `--tile-px 256`: try 128; if still none, z comes only from the image crops,
  the weakest measure. Then the overlays and the user's look decide.
- On mantis the unregistered pair (identity) is not a baseline -- the light-sheet is turned
  onto the phase grid; compare against the `shapes` transform or the previous registration.
- `evaluate-transform` submits one SLURM job per position (4 CPUs, 16 GB, ~10 min per
  candidate; `-sb` to change them; `--cluster debug` to run in this process).

Read every number against `record.baseline` (the unregistered pair) and across positions;
these are not pass/fail thresholds:

- `tiles` (yx, from max projections) and `points` medians: what is left. Well registered
  data sits around a few tenths of a µm (beads 0.3-0.5 µm, nuclei ~0.5-1 µm), against
  microns unregistered; cross-modal tiles (organelles against phase) bottom out at ~1-2 µm
  and cannot tell two good transforms apart.
- `points["affine"]`: a yx scale (`scale_zyx[1:]`) away from 1 or a `rotation_yx_deg`
  away from 0 is a scale or rotation the transform did not take out (e.g. `euclidean`
  cannot hold a camera scale: try `similarity` or `affine`). Reported only with enough
  matched points. Ignore its z scale when the landmarks lie in one thin layer (a cell
  monolayer): nothing constrains it there.
- `z_um` and `z_from`: z from points; the image crops can be biased on cross-modal pairs,
  and `z_from` says when there were too few points to trust.
- A held-out position much worse than the estimated one: the transform does not carry
  across the plate (estimate on another position, or one list per position).
- Registered no better than the baseline: it failed; go back to the method and config.

Look at the figure yourself (read the PNG): short arrows in random directions are a good
registration; arrows all one way are a shift; pointing in or out, growing to the edges, a
scale; turning around the centre, a rotation.

Then offer the user a look in napari, on a node with a display (launch it with output to a
file, not piped):

```python
from biahub.registration.view import visual_check
visual_check(mov_zyx, ref_zyx, transform, ref_um, phase=phase_zyx)  # phase: optional
```

It shows the reference, the moving volume as it was and registered, and phase underneath
when given. When the window closes, ask whether the registration is good; record the
answer. Never call a registration good without it. On request, a video comparing
transforms (e.g. unregistered, a previous registration, this one):
`view.animate_evaluation(mov_zyx, ref_zyx, {name: transform}, "<out>/evaluation/<fov>.mp4")`.

## 10. Optional: apply

`--apply`: with Nextflow, set `APPLY=true` (and `APPLY_POSITIONS`) in
`run_registration_nf.sh`, or apply an existing file with `TRANSFORMS=<file>`; with the plain
CLI, copy `templates/run_apply_transform.sh` next to the transforms file, fill it in and
run it in tmux. How it is applied (interpolation, crop to overlap, OME-Zarr version,
channels) goes in the config's `apply:` section, read from the run folder (editing it does
not change the run); `-a apply.yml` for a transforms file without a run (`convert-settings`
writes one beside a converted register file); a flag overrides either. The output keeps the full reference grid by default (one wrong transform
cannot shrink every timepoint's field of view); `--crop-to-overlap` crops to the box every
transform covers. `--timepoints` applies a subset: the output then holds only those, in
order (t = 0, 40, 80 stored as 0, 1, 2), with the original indices in the output's
`biahub-apply-transform` metadata. With `-r` it registers every moving position onto the reference grid
(reference channels copied, every moving channel transformed -- but a channel the
reference store also has is copied unless it is in the file's `moving_channels`, so with
both arms in one store only the estimated channel moves; `--channels` to pick -- and
always pick when the moving store holds channels of both cameras, e.g. DragonFly's BF);
without `-r` it stabilizes each store onto its own grid. Timepoints written with a
non-accepted transform are printed and recorded in the output metadata.

To replace a few bad timepoints with another method's result (beads failed, manual or ants
worked): estimate those timepoints alone (manual: `time_indices: <t>`, plain CLI, with a
display), then
`biahub substitute-transforms -c <out>/transforms.yml -s <other>/transforms.yml -o <final>.yml`,
and apply `<final>.yml` (Nextflow: `TRANSFORMS=<final>.yml`).

## 10b. Migrate an old setup

When asked to move an old `estimate-registration` / `estimate-stabilization` / `register`
/ `stabilize` setup (config or script) to the engine:

1. Read the old script for its inputs, positions and options, and the old config.
2. `biahub convert-settings -c <old>.yml -o <new>.yml` (per-position stabilize files fold
   into one: `-c "<dir>/xyz_stabilization_settings/*.yml"`); read the notes it prints
   (dropped fields, `--crop-to-overlap` for a register that cropped).
3. Write the run script (step 6) with the same inputs and positions: the old
   `estimate-registration` and beads `estimate-stabilization` estimated on the first
   position only; the other stabilizations on every position but `skip_beads_fov`.
4. Present it (step 5) before running. The old command names still run as deprecated
   aliases and print the new commands, but they are not the way forward.

## 11. Handle errors

Follow `references/recovery.md`. Do not delete records or outputs to "clean up" without
asking: `--resume` depends on them. The plain CLI exits 3 when a job crashed (e.g. out of
memory): the file is written, but those timepoints hold the initial transform -- do not apply it.

## 12. Wrap up

Report: beads well, T, wall time, score median/min, flagged and rescued counts (with the
largest before -> after), unreliable timepoints and why, the comparison against any previous
registration, the evaluation (per position: tile and point medians against the unregistered
pair, residual scale, z and where it came from) with the user's verdict, and the output
paths. Leave the tmux session for inspection; kill it only after
the summary.
