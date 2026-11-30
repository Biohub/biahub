# Methods, preprocessing, score and thresholds

## Which method

| Job | Method | Notes |
|---|---|---|
| fluorescence -> label-free registration on a beads well | `bead_matching` | the default; graph matching on detected beads, optional spectral candidate (`spectral`) for large offsets; `templates/estimate-transform-bead_matching.yml` |
| fluorescence -> label-free registration on cells, nuclei in both (e.g. DAPI onto virtual-stained nuclei) | `nuclei_matching` | detects and matches nuclei; needs a start within a few µm (an earlier result, or a coarse block first); `templates/estimate-transform-nuclei_matching.yml` |
| registration without usable beads (e.g. fluorescence onto virtual staining) | `ants` | intensity-based; see "ANTs" below; `templates/estimate-transform-ants.yml` |
| a single hand-picked registration | `manual` | napari point annotation on one timepoint (`time_indices: <t>`), applied to all; `templates/estimate-transform-manual.yml` |
| stabilization of a channel over time (drift) | `phase_cross_corr` | a translation; crop with `center_crop_xy`; `templates/estimate-transform-phase_cross_corr.yml`. With `local: {}` it phase-correlates tiles of the max projections and fits yx scale, rotation and shift (z kept from its start): a coarse first block for a registration between cameras (`templates/pipelines/local_pcc*.yml`) |
| stabilization of phase (focus z + stackreg yx) | `focus_finding` | what the A549 projects used (`label-free/2-stabilize`); `templates/estimate-transform-focus_finding.yml` |
| the registration the two stores' metadata implies (voxel sizes, camera turn and flip) | `shapes` | reads no pixels: `shapes: {rotate90: -1, fliplr: false}` (mantis light-sheet); a first block before a fine method, or a quick check of the geometry; `templates/estimate-transform-shapes.yml` |
| a coarse method, then a fine one (each block starts from the one before) | a stack: `method: [<block>, <block>]` | `templates/pipelines/` (e.g. `local_pcc_ants.yml`: local phase correlation then ANTs; `local_pcc_nuclei_matching.yml`); the benchmark compares them |
| one axis from another measure (beads set yx; z measured on cells) | a block with `transform: {measure: z}` (or `yx`) | of what the block changed after its start only those axes are kept, the others stay at the start: e.g. `- phase_cross_corr: {transform: {measure: z}}` after `bead_matching`. Not for `shapes` |

`reference.frame`: `cross` (another channel at the same timepoint: registration), `first`
or `previous` (the channel's own first / previous frame with data: stabilization), or
`neighbours` with a `window` (the median of the frames within t +- window: absolute
transforms that measure single-frame jumps without a chain).

## Preprocessing blocks: `preprocess`

What is done to the volumes before the method, in order; empty (the default) means the raw
volumes. Each block names the volumes it applies to, `volumes: [moving, reference]` (image
blocks default to both; a mask names its volume), and runs in that volume's own grid.

| Block | Kind | Use it when |
|---|---|---|
| `clip_percentiles: {low: 1, high: 99.5}` | image | hot pixels, saturated spots or bright debris dominate; each volume clipped to its own percentiles |
| `log1p: {}` | image | a few bright structures dominate the intensities and dim ones should count (log(1 + v)) |
| `gaussian_blur: {sigma: 1.0}` | image | noise makes the comparison unsteady; sigma in voxels, every axis |
| `sobel: {}` | image | the two channels show the same structures with different intensities (fluorescence vs phase / virtual staining): compare edges |
| `mask_circle: {volumes: [reference], radius: 0.9}` | mask | a bright ring at the field edge (mantis v1 well edge); radius is a fraction of the half-width of the shorter yx axis |
| `mask_box: {volumes: [reference], box: [all, [y0, y1], [x0, x1]]}` | mask | only part of the field is informative (cells in one region, a damaged corner); keep it large and spread out -- scale and rotation are poorly constrained from a small region |

Image blocks apply to every method that reads pixels (not `shapes`); mask blocks only to methods that can use them (`ants`;
the config refuses them for the others). Sobel before `bead_matching` would break bead detection:
image blocks are for intensity methods unless there is a reason.

## Score and report: `score`

Every decision -- accept or flag, repair, the competitions -- uses one score per transform.

- `score.metric`: `overlap` / `residual` (beads), `correlation`, `mutual_information`,
  `gradient_correlation`, `mask_exclusion`; unset = the method's default (beads `overlap`, manual
  `gradient_correlation`, every other method `correlation`). `mask_exclusion` (1 - Dice of the
  two channels' Otsu masks) is for channels marking complementary structures, e.g. membranes
  and the cell bodies or nuclei between them: aligned, they barely overlap. The other intensity
  metrics assume both channels show the same structures and can prefer a wrong transform on
  such a pair (mantis v2 neuromasts, GFP cell bodies vs mCherry membranes: ANTs on mutual
  information squeezed z by ~30%). Crop to the sample (`mask_box`) when background dominates.
- `score.preprocess`: image blocks applied to the warped moving volume and the reference
  just before comparing (after the overlap is found on the raw volumes), e.g. `sobel` to
  compare edges. Intensity metrics only. The method's own `preprocess` never changes the
  score -- not even inside the method: the bead estimators' own choices (which candidate, which
  pass) score the raw volumes too -- so scores from configs with different blocks stay
  comparable.
- A method that scores its own choices -- `bead_matching` (its passes, its competing start
  and spectral candidate), `nuclei_matching` (its passes) -- does so with the
  `tuning_metric` of its block; unset, with the run's score (a stack's blocks too). Nuclei
  detect no beads: with a bead score they tune with `correlation`.
- `score.report`: more metrics computed for every transform on the raw warped pair (no
  score blocks) and written next to its score in `transforms.yml` (`report: {...}`): a fixed
  yardstick across runs, never used for decisions.

## Where each timepoint starts: `transform.initial`

`transform.type` is what is fitted; `transform.initial` is where each estimate starts (left
out: identity). Every method starts from it: the image methods (`phase_cross_corr`,
`focus_finding`) measure on the moving volume warped by it onto the reference grid, so
the grids may differ; landmark methods move their points by it; `ants` and local phase
correlation warp with it themselves; `manual` shows the moving volume pre-aligned by it.
`shapes` is the exception: it computes a start, so it comes first in a stack, and a run
that starts with it refuses `propagate` and `fallback.repair`. Each timepoint's record
(`timepoints/<t>.json`) keeps `from_start`, the change the estimate made after its start.

- `{from: matrix, matrix: [...], direction: inverse}`: one transform for every timepoint
  (e.g. the previous run's `approx_transform`, inverse direction as on disk).
- `{from: shapes, rotate90: -1, fliplr: false}`: the `shapes` method's answer, from the two
  stores' shapes and voxel sizes after a rotation and flip (the values shown are the
  mantis light-sheet's). As the initial transform it is also the stand-in for a failed
  timepoint and the repair candidate `initial`; as a stack's first block it is not.
- `{from: file, file: <transforms file>}`: each position and timepoint's transform from an
  earlier result (see `pool` below).

Without `propagate`, every timepoint is estimated independently from it, one SLURM job
per timepoint. `propagate: true`: each timepoint starts from the previous one's result,
with the initial transform competing on the first pass; a failed timepoint passes its own
start on; empty frames are skipped. One sequential job (budgeted ~10 min per timepoint,
capped at 48 h; set an sbatch time limit for large volumes). This is the legacy
`use_prev_t_transform: true`, which most production beads configs used; `convert-settings`
maps it for beads only.

Beads matching is deterministic but depends on where it starts: on a drifting series,
`transform.initial.propagate` finds better correspondences at hard timepoints.

## Stabilization: `reference.frame: first` or `previous`

- Channel: one whose structure fills the field and holds still in the sample (dense
  fluorescence, e.g. GFP nuclei or membranes, or phase); `phase_cross_corr` with
  `normalization` unset. A 2048 x 2048 timepoint can outrun the 30 min default job: give
  the plain CLI an sbatch file with a longer time.
- Judge it with `reference.leftover_motion` (below) and `evaluate-transform` on a few jump
  frames. A `neighbours` run has no single reference frame: pass `--reference-t` at a quiet
  frame (its transform near zero), not a frame that jumps.

- `first`: every timepoint against one frame (the first with data); absolute
  transforms, no chain. Fine while the sample stays recognisable against that frame.
- `previous`: each timepoint against the previous frame with data, steps chained onto
  the run's first frame. **Every step's error is carried by all later frames.** On a
  761-frame neuromast timelapse (GFP nuclei, whole-pixel phase correlation) the chain
  drifted -384 px in y (~0.5 px per frame) while the sample never left +-30 px of the
  centre; single-frame jumps that snap back are counted twice (out and back). Before
  applying a long `previous` chain, compare its cumulative translation with the sample's
  centroid over time; prefer `first` or `neighbours`, and keep chains short.
- `neighbours` (`reference: {frame: neighbours, window: 6}`): each timepoint against the
  voxel-wise median of the frames within t +- window (t excluded). A one-frame jump does
  not move the median, so it is measured on its own; the transforms are absolute, so
  nothing accumulates. Slow drift moves the median with it, so it stays; add
  `reference.anchor` to remove it. Each timepoint reads 2 x window frames: plan memory
  for the median. `phase_cross_corr.upsample_factor` (e.g. 4) measures fractions of a
  pixel (unset: 1 for the whole volume, 10 for `local` tiles).
  `phase_cross_corr.normalization`: unset (plain cross-correlation, the default) keeps the
  image's amplitude, which carries a label-free phase signal, but is sensitive to edges
  and padding; `magnitude` (phase only) is robust to them but discards the amplitude.
  With `local`, the block's `center_crop_xy` / slices place the tiles, and
  `normalization` / `upsample_factor` are each tile's; `maximum_shift` and
  `function_type: custom_padding` are whole-volume options, refused with `local`.
- `reference.anchor` (with `neighbours` only): each timepoint's intensity centroid is
  recorded, smoothed over time, and (frame centre - smoothed centroid) is added to every
  transform, so the sample is moved to the centre and held there. All values are given;
  the neuromast timelapse used
  `{type: centroid, bg_percentile: 90, downsample: 2, blur_sigma: 2.0, smooth_median: 9,
  smooth_sigma: 3.0}` (the sample filled < 10% of the volume, hence the 90th percentile).
  The report's `anchor` holds each timepoint's centroid, smoothed centroid and the
  translation added. Where the sample changes shape or breaks up, the centroid follows it:
  check the track before applying, and leave those timepoints out of the run.
- `reference.leftover_motion: {}` (stabilizations only): each estimate job also measures
  the raw shift from the run's previous timepoint, and the report's `leftover_motion`
  holds the frame-to-frame motion left by the transforms and by none (`unregistered`), in
  µm: mean, max, mean yx, each pair. Use it to compare stabilizations of one series: on
  the neuromast timelapse (t 0-150) raw moved 0.99 µm per frame in yx, the prototype's
  hybrid left 0.18 and the engine's neighbours 0.13. It sees single-frame jumps, not slow
  drift: `neighbours` alone scores a little better than with `anchor` (0.13 vs 0.15) while
  leaving the wander in. Judge drift from the anchor's track, jumps from this. Each job
  reserves memory for it (18 frames); `approximate` marks transforms that rotate or scale.

## One transform for the plate, or one per position: `pool` and `transform.initial` from a file

- `pool: {z: medoid | median}`: estimate on several positions and write ONE shared
  transform, the medoid of their accepted estimates (the one closest to all the others;
  a real estimate, not an average). `z: median` keeps its yx and moves z to the positions'
  median depth (a plate whose yx agrees and whose z varies by FOV, e.g. DragonFly). Each
  position's own estimate stays in the run folder (`per_position.yml`) for
  `evaluate-transform`; the entry's note gives the median gap to the medoid and the
  widest pair. Choose spread-out positions (`survey_positions`, `select_positions`).
- `transform.initial: {from: file, file: <transforms file>}`: start each position (and
  timepoint) from an earlier result. The estimate from it wins only if it scores strictly
  better, so a run never ends worse than the file; entries record `initialized_from`
  (`file` or `file+refined`). A relative path is read from the config's folder; an edited
  file reruns the estimate (CLI fingerprint and Nextflow staging). Not with `propagate`.

Plate then positions: pool a few positions into `plate/transforms.yml`, evaluate it on
held-out positions; if one transform is not enough (`transform_spread`'s `choice_z` /
`choice_yx`), estimate every position with `initial: {from: file, file:
plate/transforms.yml}`. Use a
continuous score (`residual` for beads, an intensity metric otherwise) there: the beads
`overlap` score ties corrections under its 6-voxel radius, and a tie keeps the file's.

## ANTs

**How it works.** ANTs registers the moving volume onto the reference starting from
`transform.initial`: it is handed to ANTs as its starting transform (the moving volume is
never warped first), ANTs optimizes on top of it, and the result includes it. ANTs only
searches near where it starts, so **the initial transform decides which answer it finds**.

**Settings.**

- `transform.type: similarity` for most pairs: rotation, shift and one scale. `euclidean` is
  ANTs Rigid (no scale); `affine` can drift in z on stacks with few z slices.
- The reference: on cells, a virtual stain of the same structure as the moving channel
  (membranes onto `membrane_prediction`, nuclei onto `nuclei_prediction`), not Phase3D:
  fluorescence against phase on a sparse sample left ANTs at its start, scoring at noise
  (mantis neuromast, 2025_09_18).
- `preprocess`: `sobel` (both) for cross-modal pairs; `clip_percentiles` against bright
  outliers; masks as in the table above.
- `score.preprocess: [{sobel: {}}]` to score edges like the estimate; `score.report:
  [correlation, mutual_information]` to see raw-pair metrics next to it.
- `fallback.repair` stays off (the default) for a single timepoint: there is nothing to
  repair from, and each repair is another full ANTs run.

**The initial transform.** A similarity transform has one scale for all axes, so an anisotropic
difference (two cameras: y/x scaled, z not) must come from the initial transform, with ANTs refining on
top. Identity is right when both channels share a camera grid. Otherwise estimate the shift
and scale first: an earlier run's matrix of the same instrument, or a quick measurement --
phase cross-correlation of max projections on a grid of tiles, an affine fit of the tile
shifts for y/x, and a 3D phase cross-correlation for z (what registered the DragonFly data,
within ~0.4 µm before ANTs ran). `initial: {from: shapes, rotate90: -1, fliplr: false}`
builds one from the store shapes with the mantis light-sheet rotation: mantis only.

**Judging the result.** The score is a correlation; a correct cross-modal transform often
scores 0.1-0.3 (the absolute thresholds are the bead overlap's, off for correlation, so
only the run's own line flags it; an `unreliable` here means "check"), and on DragonFly the Sobel correlation even ranked the unregistered pair above a
good initial transform. Judge with overlays -- an XY max projection and an XZ section, on FOVs not used
for the estimate -- and with the report metrics against the unregistered pair.

**Resources.** A job is sized at ~30 volumes of memory (32 GB for a 66 x 2048 x 2048 pair;
the measured peak there was 14.5-22.6 GB) and 8 CPUs (`CPUS_PER_JOB`); ~10-30 min per estimate.

**Repeatability.** ANTs runs with a fixed random seed and as many ITK threads as the task
has CPUs (`ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS` overrides). One thread repeats exactly;
with several, runs agree to ~0.01 voxel at the same thread count and to ~0.1 voxel across
thread counts.

## Flagging, repair and thresholds

After estimating, timepoints below the run's `median - 2*MAD` (and below `floor`), or below
`hard_fail`, are flagged. With a `fallback.repair` block each candidate (`t-1`, `t+1`,
`consensus`, `initial`) is tried two ways: re-estimated from it, and as it is (a
neighbour's transform scored on the flagged timepoint: `repaired_from: "t-1 (as is)"`);
the best score wins. A timepoint whose estimate failed is only re-estimated: nothing
measured it, so it keeps its stand-in, `unreliable`. Without a repair block (the default)
flagged timepoints are written as they are, `unreliable` while still below the threshold.
A run that starts with `shapes` refuses repair (the same transform every time). A sweep
(`fallback.sweep.max_timepoints`) and repair (`fallback.repair.max_timepoints`) both take
every flagged timepoint unless capped.

The absolute thresholds (`flag.floor: 0.8`, `flag.hard_fail: 0.4`,
`repair.consensus_threshold: 0.75`) are the bead-overlap score's: with `score.metric:
overlap` they are the defaults; with any other metric they are off (a correct cross-modal
correlation is ~0.1), so the run's own line flags alone, the consensus is built from the
timepoints it did not flag, and a flagged timepoint is `unreliable` while still below that
line. Set them in the config only with values measured for that metric (see "Judging the
result" above).

The bead-overlap score counts beads within `qc_settings.score_centroid_mask_radius` (6 voxels)
and quantizes at ~1/N beads: it cannot see misregistration below that radius, and score
differences of one bead are noise.
It divides the matched beads by the smaller of the two bead counts, so beads only one
channel shows do not count against it: on the mantis 2024_10_31 beads well a correct
registration matches 15 of 16 moving and 21 reference beads, 0.94 (0.71 over the
reference count, which would flag it). The cost: a transform that pushed most moving beads
out of view could still score high. On DragonFly and mantis beads, shifting a correct
transform by up to 160 voxels dropped the score to 0, never above.
