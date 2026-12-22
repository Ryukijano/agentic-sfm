# From agentic SfM to autoregressive 3D

Status as of 20 December 2026. This is a research write-up, not a
claim of a finished system. Numbers below come only from on-disk
result files in this directory; anything not yet run is labelled as
such.

## Why the original idea died

The original agentic-sfm design was an RL-trained VLM "director"
routing image pairs between matchers (LoFTR, MASt3R, VGGT,
MapAnything) into a COLMAP back-end. The evidence against it, from
this repo's own frozen evaluation:

- Pair-level oracle headroom was almost zero: best single tool true
  AUC@10 0.340, per-scene oracle router 0.343, per-pair oracle 0.416.
  A router cannot beat an oracle that barely beats the best tool.
- Pair-level GRPO reached 62% success versus plain LoFTR at 88% on
  the hard validation set.
- Scene-level training produced matcher collapse: the LoFTR-only SFT
  warm start taught the policy to stop calling the other tools.

Verdict: kill the VLM matcher-router. Salvage the frozen 30-scene
evaluation manifest, the reward-integrity/audit harness, and the
negative result itself.

## The pivot

COLMAP assumes an unordered bag of photos solved offline. Real
perception is a stream. The target architecture is:

    s_t = f(s_{t-1}, I_t, M_t) -> pose_t, depth_t, scale_t, uncertainty_t

- Causal streaming backbone (KV cache, bounded window), each frame
  seen once.
- Explicit spatial memory M_t: 3D-anchored keyframes that survive
  cache pruning and represent revisits, which pure autoregression
  cannot. Ithaca (arXiv:2612.06631) is the supporting evidence for
  this half.
- Hindsight loop closure and reconsolidation: retrieval over spatial
  memory, pose-graph correction, memory revision. Pure
  autoregression without this dies by drift and scale walk.
- Calibrated uncertainty that must earn its place by predicting
  failure, gating keyframes, revisits and re-scans.
- An agent only where actions change future observations:
  next-best-view, revisit-for-loop-closure, slow down on
  uncertainty. Reward is drift, coverage and map consistency.
- Metric-scale output with uncertainty attached. No Sim(3)
  alignment hiding scale error in the final system; where Sim(3) is
  used in evaluation, scale error is reported separately.

GenMap (video-generative priors for feed-forward 3D reconstruction)
shapes the Round 2 question: a Wan-class video diffusion prior
scales geometrically where DINO features saturate and predicts
metric scale. The bet is distilling that prior into the streaming
student, regression on the prior rather than generation. GenMap
itself is not a dependency: no state, no streaming, sparse views,
no code or weights available as of 20 December 2026.

Full architecture: `architecture.md`. Data plan and licence gates:
`data-plan.md`. Frozen evaluation protocol: `protocol.md`.

## What is proven so far

One smoke run, inference only, LingBot-Map v1 (Apache-2.0 code and
weights, commit 238d9d73725a60b38de36b305494a8464f73dbb6) on
7-Scenes chess seq-01, 200 frames at stride 5, Isambard-AI GH200,
job 9635130, 19 December 2026. Result file:
`results/smoke_7scenes_chess_seq01.json`.

- ATE RMSE after Sim(3): 0.0348 m
- All-pairs pose success: @3 deg 0.418, @5 deg 0.843,
  @10 deg 0.970, @30 deg 0.998
- RPE rotation median 1.36 deg, translation-direction median
  10.79 deg
- Latency 150.8 ms/frame (SDPA backend), peak GPU memory 15.7 GB
- Sim(3) scale 2.929: the backbone's scale is arbitrary. This is a
  known weakness, reported, not aligned away.

Honest gaps:

- The smoke runner dropped the model's `depth_conf` output, so
  uncertainty calibration was not measured. The capture is fixed
  locally with passing tests (`test_metrics.py`); a confirmation
  rerun on the cluster is still owed before any full arm.
- Chess seq-01 is dev data now, not held-out test, because its
  smoke numbers have been seen. It will not be reported as unseen.
- No full benchmark arms have run. No training has run.

## Round 1: falsification before scale

Arms, same frames, equal budget: (A) causal streaming only,
(B) A plus loop retrieval and reconsolidation back-end,
(C) offline feed-forward baseline (Depth Anything 3) on identical
frames. GLUEMAP only if it installs cleanly, otherwise recorded as
not run. Metrics: ATE after Sim(3) with scale error separate, RPE,
all-pairs success at 1/3/5/10/30 degrees, latency, peak memory
versus sequence length, uncertainty calibration. Scene is the unit;
bootstrap intervals over scenes; unposed frames count as failures.

Kill criteria, written before the runs:

- B does not cut drift versus A: the back-end dies.
- Uncertainty calibration near zero: the active policy earns no
  training.
- Streaming loses to offline DA3 on accuracy and latency/memory:
  the pivot dies and the closeout is the negative result.
- Later, distilled video-generative prior no better than a DINO
  prior at equal compute: the GenMap bet dies.

## Compute and scaling

Isambard-AI allocation: 5,000 node-hours total, 449.81 used,
4,500.19 remaining as of 20 December 2026, to be used by
15 March 2027. That is about 53 node-hours/day, roughly 2.2 nodes
running continuously. The plan is to scale in tranches that earn
the next: data and full benchmark arms first, then multi-GPU
training of bigger networks sized from measured results, packing
full 4-GPU nodes rather than trickling single-GPU jobs.

## Operating principle

Great science, no cheating, frontier research that solves real
problems. No inflated claims, no hidden alignment steps, no
cherry-picked scenes, no training on test scenes and reporting on
them, numbers only from on-disk outputs, kill criteria written
before runs and honoured after them.

## Update 21 December 2026: full arms

Run under a protocol frozen before any test result: official
7-Scenes test split, 18 sequences, macro over 7 scenes, stride 5,
cap 200 frames, chess seq-01 dev only. Arm B is windowed
reconsolidation (overlapping 64-frame windows, step 32,
Sim(3)-stitched on predicted centres, no GT), because no
loop-closure implementation exists yet and LingBot v2
reconsolidation is unreleased. Arm C is DA3-BASE offline
(Apache 2.0). Full detail: `results/full_arms/SUMMARY.md`.

| Metric | A streaming | B windowed | C DA3 offline |
|---|---|---|---|
| ATE RMSE m (Sim3) | 0.0624 | 0.0831 | 0.0917 |
| Scale error | 1.017 | 1.006 | 0.772 |
| succ@10 | 0.863 | 0.733 | 0.799 |
| Latency ms/frame | 99.7 | 120.3 | 15.6 |
| Calibration Spearman (macro) | 0.281 | 0.001 | 0.295 |

Verdicts under the frozen thresholds: B dies (33% worse ATE than
A, better in 0/7 scenes; real loop closure untested, not claimed).
Uncertainty earns active-policy training (median per-sequence
Spearman 0.338, above the 0.20 threshold). The streaming pivot
survives as the most accurate arm; DA3 is about 6x faster and
closer to metric scale. Metric scale head is Rung 1's first job.

## Update 21 December 2026: scale works, uncertainty does not

Three gated runs, each judged by pass marks written before results.

1. Rung 1 (TartanAir V2, fake environments): the scale head cut
   median scale error on unseen fake places from 3.637 to 0.276.
   Uncertainty failed its bar (0.121 vs 0.30). Detail:
   `results/rung1/SUMMARY.md`.
2. New-signal uncertainty probe: warp consistency and cross-window
   disagreement both failed leave-one-environment-out and validation
   gates. Test untouched, uncertainty line stopped on synthetic
   data. Detail: `results/uncertainty_probe/signals/gate_result.json`.
3. Real-footage scale (ARKitScenes, cited, data not redistributed):
   mixed real+fake training cut median distance error on 36 unseen
   real rooms from 0.995 to 0.188 and chess dev from 0.991 to
   0.092, but gave back fake-room skill (0.276 to 0.385, 39% worse
   vs a 10% limit), so it failed overall under its pre-written
   rules. Detail: `results/scale_real/SUMMARY.md`.
