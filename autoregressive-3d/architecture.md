# Autoregressive 3D — target architecture

Written 2026-12-20 ~01:40 GMT, after Yana sent GenMap
(https://gen-map.github.io) and asked for a visual map of the
architecture to go for. The map was shown in chat as a card; this is
the durable version. Status labels matter: smoke-proven, pre-registered
with a kill criterion, or Round 2 question. Yana has not yet approved
this as a build plan; the open Round 1 decision (below) comes first.

## Operating principle (Yana, 2026-12-20 05:19)

Great science, no cheating on anything, and at the same time frontier
research that solves real problems. Concretely: no inflated claims, no
hidden alignment steps, no cherry-picked scenes, numbers only from
on-disk outputs, kill criteria written before runs and honoured after
them — and ambition aimed at the actual frontier question, not at
safe incremental benchmarking.

One line: **s_t = f(s_{t-1}, I_t, M_t)** — causal streaming state,
explicit 3D memory it reads and writes, uncertainty that must earn its
place by predicting failure, hindsight loop closure that revises the
past, agent only for next-best-view.

## Layers

1. **Input — stream, not photo bag.** RGB frames in temporal order,
   each seen once. No unordered offline solve, no COLMAP-style
   re-optimisation of the whole scene per frame. Optional IMU /
   commanded motion as action tokens.
2. **Prior — GenMap lesson.** Wan-class video diffusion backbone as
   teacher: it scales geometrically where DINO saturates and predicts
   metric scale. Distil into the streaming student. Regression on the
   prior, not generation (GenMap's flow-matching depth was sharper but
   less accurate). DINO features stay a cheap auxiliary, not the
   foundation. GenMap itself is not a dependency: no state, no
   streaming, 2–4 sparse views, 14B, no code/weights linked as of
   20 Dec 2026.
3. **Core — causal state.** Causal attention + KV cache as implicit
   memory, LingBot-Map v1 class (Apache-2.0). Bounded sliding window,
   constant cost per frame. Heads emit pose, depth/pointmap,
   intrinsics, metric scale, depth_conf every step.
   Smoke-proven on Isambard GH200 (job 9635130, 19 Dec 2026):
   ATE RMSE 0.0348 m after Sim(3), all-pairs success @10° 0.970,
   150.8 ms/frame SDPA, peak 15.7 GB. Arbitrary scale (sim3 scale
   2.929) is the known weakness GenMap's metric prior addresses.
4. **Memory + signal.**
   - 4a Spatial memory M_t: 3D-anchored keyframe store, RGB +
     geometry features splatted into world coordinates (Ithaca-style,
     arXiv:2612.06631). Survives KV pruning, represents revisits pure
     autoregression cannot. Write-back only into uncovered regions.
   - 4b Uncertainty head: depth_conf + pose uncertainty,
     calibration-tested, not decorative. Surprise = prediction vs
     observation gap. Gates keyframes, revisits, re-scans. Kill
     criterion if it does not predict failure. NOTE: smoke runner
     dropped depth_conf; fix capture before full arms.
5. **Hindsight + agent.**
   - 5a Loop closure + reconsolidation: retrieval over spatial
     memory, loop verification, pose-graph correction, memory
     revision. Pure autoregression without this dies by drift/scale
     walk.
   - 5b Next-best-view policy: the only agent-shaped hole — where to
     look next, when to revisit, when to slow down. Actions change
     future observations, so RL/planning earns its keep here.
     Reward = drift down, coverage up, map consistency up.
     No VLM matcher-routing, ever again (pair-level oracle headroom
     was ~zero; router 62% vs plain LoFTR 88%).
6. **Output — metric, live.** Metric-scale poses and pointmap at
   streaming rate, uncertainty attached to every estimate, map
   revisable in hindsight. No Sim(3) alignment hiding scale error.

## Training signals

- Geometry: depth, pose, pointmap, metric scale vs GT.
- Distillation: Wan-teacher features/outputs into streaming student.
- Prediction: next-frame latent geometry, JEPA-style surprise.
- Consistency: revisit agreement, loop-closure correctness.
- Calibration: uncertainty must rank actual error.

## Kill criteria (pre-written)

- Back-end does not cut drift vs streaming alone → back-end dies.
- Uncertainty Spearman ≈ 0 → active policy earns no training.
- Streaming loses to offline DA3 on accuracy + latency → pivot dies.
- Distilled video-gen prior ≤ DINO prior at equal compute → GenMap
  bet dies.

## Open decisions (as of 2026-12-20 01:43)

- Round 1 full arms: re-scope to 7-Scenes (downloadable straight to
  Isambard, no Calder at all; assistant's recommendation) vs keep
  frozen ScanNet 30 and transfer the tarball vs stop at smoke.
  Awaiting Yana. Ceiling 7 GPU-hours, inference only.
- depth_conf capture fixed locally 20 Dec (tested; see data-plan.md);
  sync + short dev confirmation rerun still owed before full arms.
- Round 2 question: can a Wan-class prior be distilled into the
  streaming backbone without losing causal state?
- Isambard certificate approved 19 Dec ~16:49 lapses ~04:49 20 Dec;
  next run needs a fresh code issued only when Yana is at the page.
