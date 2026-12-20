# Autoregressive 3D — training/eval data plan

Written 2026-12-20 ~05:30 GMT, after Yana asked "what data do we have for
training stuff here?" and set the operating principle: great science, no
cheating, frontier research that solves real problems. This plan is
preparation, not approval to download or train. The Isambard certificate
lapsed ~04:49 on 20 Dec, so cluster contents below are dated records, not
live-verified; `inventory_isambard.sh` (read-only, tested locally) produces
the live version in the next certificate window.

## What we actually have (dated, not live)

- **Local VM:** no training data, no GPU. Protocol, metrics, architecture
  doc, smoke result JSON only.
- **Isambard `/projects/u6xn` (last verified 16–19 Dec):** 7-Scenes chess
  seq-01 extracted (1000 colour frames + 1000 GT poses), LingBot-Map v1
  weights (Apache-2.0), ~195 TB free. A 30 Nov inventory recorded ~1.4 TB
  of robot/surgical datasets (DROID, DRENDS, OpenAOE, LIBERO, RoboTwin,
  RoboCasa, AgiBot, LeRobot, SurgVLA, SutureBot, ImitateCholec, …) plus
  `pokevoi_d20k` simulation data for EpiWM.
- **Not on Isambard:** the frozen 30 ScanNet scenes (Calder/Aire only;
  ScanNet download needs a signed terms agreement).

## The honest gap

The ~1.4 TB is mostly robot/surgical video. It is real training signal for
dynamics, world models and next-best-view behaviour, but it is **not**
metric-geometry training data: no GT camera poses, depth and intrinsics at
the standard the streaming core (architecture layer 3) and the metric-scale
head need. For geometry today we have exactly one extracted 7-Scenes
sequence. Storage is not the constraint; labelled geometry is.

## Contamination note (great-science rule)

Chess seq-01 was used for the smoke and its numbers have been seen. It is
therefore **dev data**, not a pristine held-out test. Round 1 reporting
must either exclude it from headline numbers or label it dev. The same
rule applies everywhere below: a scene used for debugging, calibration or
threshold-setting is never later reported as untouched test.

## Acquisition order (licence checked before any download)

1. **Complete 7-Scenes — evaluation only.** Six remaining scenes download
   straight to Isambard (chess.zip was 3.08 GB; similar per scene).
   Microsoft Research License, non-commercial use; record the licence text
   in the manifest before downloading. Pre-register which sequences are
   dev vs test before running arms; chess seq-01 is dev (above).
2. **TartanAir subset — synthetic training.** CC BY 4.0 per the AirLab page;
   stereo RGB, metric depth, exact poses, hundreds of trajectories
   (~3 TB total, so take a named subset of environments, left camera,
   RGB+depth+pose only). Hold out whole environments as synthetic test.
   This is the cheapest exact-GT signal for streaming state, drift and
   uncertainty calibration.
3. **ARKitScenes raw subset — real training/validation.** 5,047 captures /
   1,661 scenes, RGB + LiDAR depth + camera poses, official train/val
   splits. Custom Apple licence: read the LICENSE file and record terms
   before downloading; take `lowres_wide` + `lowres_depth` assets for a
   named subset first, not the whole corpus.
4. **ScanNet++ v2 — apply, don't bulk-download.** 1,006 scenes; default
   download ~1.5 TB; access needs an account, application and personal
   token. The iPhone RGB-D streams with metric poses are the useful part
   for streaming; DSLR/laser assets only if a specific experiment needs
   them. Application is Yana's to submit; nothing here assumes approval.
5. **ETH3D SLAM — external evaluation.** 61 training / 35 test sequences,
   motion-capture GT poses for most; test GT is server-held, which makes
   it a clean external check. Verify licence on the official page first.
   Optional later: Replica (18 scenes, research/non-commercial terms) for
   rendered trajectories with exact GT.

Robot/surgical data already on Isambard stays in its lane: dynamics and
active-perception training (layers 5b/6), never geometry GT, and never
mixed into geometry metrics.

## Split and manifest hygiene

Every dataset lands with a manifest row before first use: dataset, scene,
sequence, split (train/dev/test), licence + source URL, download date,
checksum, frame count, pose convention (c2w/w2c, units), intrinsics source,
depth units/invalid value. Splits are at scene/environment level, never
frame level. Frozen eval sets are not trained on, calibrated on, or
threshold-tuned on. Numbers come only from on-disk result JSONs that name
the manifest version they ran against.

## What each stage needs

- **Round 1 (inference only, 7 GPU-hour ceiling):** 7-Scenes complete is
  enough. No training data required; the open decision is dataset scope,
  not data availability.
- **Uncertainty calibration:** dev sequences only (chess seq-01 qualifies).
  `depth_conf` capture was fixed locally on 20 Dec (`per_frame_uncertainty`
  in `metrics.py`, tested on all plausible tensor shapes; runner now
  records shape/status and raises instead of silently dropping it). Needs
  syncing to Isambard and one short rerun to confirm on the real tensor.
- **Round 2 (distilled video-generative prior):** TartanAir + ARKitScenes
  subsets are the training base; ScanNet++ iPhone streams if the
  application succeeds. Teacher/student split hygiene as above.

## Next certificate window, in order

1. Run `inventory_isambard.sh`, replace dated records above with live ones.
2. Sync fixed `metrics.py` / `run_smoke.py`; short depth_conf confirmation
   rerun on chess seq-01 (dev) inside the existing ceiling.
3. Only with Yana's explicit go-ahead: download remaining 7-Scenes scenes
   and/or run full arms per his Round 1 dataset decision.
