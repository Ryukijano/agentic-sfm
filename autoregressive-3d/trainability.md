# Making autoregressive 3D trainable

Written 20 Dec 2026, after Yana: "We need to work on the
autoregressive 3D so that the idea ends up being trainable."
Trainable means: a defined student, data with exact geometry GT at
scale, losses that match the kill criteria, and a training ladder
where each rung earns the next. Not "download data and hope".

## The student (what actually gets trained)

Start from LingBot-Map v1 class causal backbone (Apache-2.0,
smoke-proven on GH200), not from scratch. Trainable additions, in
order of value:

1. **Metric scale head.** The smoke's known weakness: arbitrary
   scale (sim3 2.929). A scale head supervised by metric depth/pose
   GT is the smallest change that makes output metric, and it is
   directly falsifiable: scale error on held-out scenes.
2. **Uncertainty head calibration.** depth_conf exists; train/calibrate
   it so it ranks per-frame error. Kill criterion already written:
   Spearman near zero, active policy earns no training.
3. **Spatial memory read/write.** 3D-anchored keyframe store
   (Ithaca-style) with write-back into uncovered regions only.
   Trained with revisit consistency loss.
4. **Distilled video-generative prior.** Wan-class teacher features
   distilled into the streaming student (GenMap lesson). Round 2,
   only after 1-3 measure cleanly. Equal-compute DINO-prior control
   is mandatory; no control, no claim.

## Data ladder (exact GT first, real second)

- **TartanAir subset (train, synthetic):** CC BY 4.0, stereo RGB,
  metric depth, exact poses. Named environments, left camera,
  RGB+depth+pose only. Whole environments held out as synthetic
  test. Cheapest exact-GT signal for streaming state, drift,
  scale, calibration.
- **ARKitScenes subset (train/val, real):** RGB + LiDAR depth +
  poses, official splits. Read Apple licence first, record terms.
- **7-Scenes (eval only):** Microsoft Research License,
  non-commercial. Chess seq-01 is dev; other sequences
  pre-registered dev/test before arms run. Never trained on.
- **ETH3D SLAM (external eval):** server-held test GT, clean check.
- **ScanNet++ v2 (later):** application/token, no bulk download;
  iPhone RGB-D streams if approved. Frozen ScanNet 30 never trained
  on, ever.

Manifest before first use: dataset, scene, sequence, split,
licence, source, checksum, pose convention, intrinsics, depth
units. Scene-level splits only.

## Losses (each maps to a kill criterion)

- Geometry: depth (log L1 + gradient), pose (relative rotation /
  translation direction), pointmap Chamfer-lite on sampled points.
- Metric scale: log-scale regression vs GT, reported as scale
  error separately, never hidden by Sim(3).
- Calibration: uncertainty ranking loss (pairwise: higher error,
  higher uncertainty) + NLL where probabilistic.
- Consistency: revisit agreement, loop-closure correctness,
  memory write-back only where uncovered.
- Distillation (Round 2): teacher feature/output matching at
  matched compute vs DINO control.

## Training ladder (each rung earns the next)

- **Rung 0 (now):** data lands, depth_conf confirmation rerun,
  full arms A/B/C inference-only. Question: does streaming +
  back-end beat offline DA3, does uncertainty predict failure?
- **Rung 1:** fine-tune scale + uncertainty heads only, TartanAir
  subset, 1 node, short. Gate: scale error and calibration improve
  on held-out environments and 7-Scenes dev, or stop.
- **Rung 2:** full fine-tune backbone + memory module, multi-node,
  TartanAir + ARKitScenes. Gate: drift/ATE vs frozen backbone at
  equal frames, or stop.
- **Rung 3:** distilled Wan prior vs DINO control at equal compute.
  Gate: prior bet dies if not better.
- **Rung 4:** active next-best-view policy, only if uncertainty
  calibration passed. RL/planning in simulation first.

Budgets are set per rung before launch, in node-hours, packed
4-GPU nodes. Allocation context: 4,500 node-hours remaining to
15 Mar 2027, about 53/day across all tracks; this track earns its
share rung by rung.

## What "trainable" is not

- Training on 7-Scenes or frozen ScanNet and reporting on them.
- Bigger network first, data and losses later.
- Sim(3)-aligned numbers presented as metric performance.
- A teacher (GenMap/Wan) treated as a dependency before licence,
  weights and equal-compute control exist.
