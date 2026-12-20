# Round 1 cluster scope (Isambard chosen by Yana 2026-12-16 10:33, nothing submitted)

## Venue call: Isambard (chosen); Calder was the recommendation

- Calder: ScanNet test data already staged for agentic-sfm
  (`/scratch-calder/users/$USER/data/megadepth/scannet_test_1500` in the
  scene-oracle job), H200 partition `calder-gpu-hopper` already used by
  this project, 200GB scratch with ~169GB free per the runbook.
  Catch: no Calder SSH host is configured in this VM; access is Leeds
  login + 2FA, so submission needs Yana's authenticated session or a
  handoff of the exact sbatch bundle.
- Isambard u6xn: Muse can reach it after a fresh Clifton code approved
  by Yana on the spot (last cert expired evening of 15 Dec). Catch:
  ScanNet data and env are not staged there; staging is extra work and
  the project allocation is shared with EpiWM/GeoSurg.

## Scope (round 1, inference only, no training)

1. Smoke: 1 scene, LingBot-Map v1 weights (4.6GB, Apache-2.0), env build,
   frame stride and cap verified against GT poses. Hard stop if env or
   weights are not working inside the smoke wall time.
2. Arms, same 30 frozen scenes, temporal order, fixed stride/cap:
   A. LingBot-Map v1 causal streaming.
   B. A + loop retrieval + reconsolidation back-end (only if A completes).
   C. DA3 offline baseline on identical frames.
   GLUEMAP only if it installs cleanly in the same env; otherwise recorded
   as not run.
3. Metrics from metrics.py, per-scene JSONs, scene bootstrap intervals.

## Budget

- Smoke: 1 GPU (Isambard `workq`), 1h wall max.
- Full: array of up to 3 tasks, 1 GPU each, 2h wall each.
  Ceiling 7 GPU-hours total. Expected well under: ~9k frames/arm at
  published streaming rates is minutes of inference; env setup and I/O
  dominate.
- Storage: weights + env + outputs under 20GB, under `/projects/u6xn`
  (verify space and any existing ScanNet/torch container after auth,
  before staging anything).

## Kill criteria

- Smoke fails on env/weights: stop, report, no retry loop.
- Arm B does not cut drift materially vs A: back-end story dies.
- Uncertainty Spearman near zero: active-view policy earns no training.
- Streaming loses to offline DA3 on accuracy and latency/memory: pivot
  dies, closeout is the negative result plus this benchmark.

## Needs from Yana to launch

- Scope and 7 GPU-hour ceiling presented 2026-12-16; venue decided:
  Isambard instead of Calder.
- DONE 2026-12-16 12:09: Yana approved a fresh Clifton code, cert ~12h,
  SSH verified on login41, no jobs queued, 195T free on project FS,
  `pytorch_26.09-py3.sif` present. Protocol/metrics/scope/smoke sbatch
  staged at `/projects/u6xn/autoregressive-3d/`. Nothing submitted.
- BLOCKER: no ScanNet on Isambard (signed terms to download; his copy is
  on Calder/Aire). Pack the frozen 30 scenes there with
  `pack_scannet_frozen30.sh` (color/pose/intrinsic only, verifies all 30
  scenes and matching poses before packing, prints sha256), transfer to
  `/projects/u6xn/autoregressive-3d/data/`, then fill the smoke script
  with verified paths only, submit the 1-scene smoke, report before any
  full arm runs. Alternative offered: smoke on public 7-Scenes first.

## Status update 2026-12-19 ~16:57 GMT (smoke attempt, NOT submitted)

- Yana approved the fix plan (Isambard only, Calder removed, smoke on
  7-Scenes chess seq-01 downloaded directly to Isambard, LingBot-Map v1
  weights from HF). Fresh Clifton cert approved ~16:49, SSH verified.
- Licence/checkpoint identity verified: HF `robbyant/lingbot-map`
  cardData license apache-2.0, `lingbot-map.pt` present (v1 balanced
  checkpoint); GitHub `Robbyant/lingbot-map` Apache-2.0, commit
  238d9d73725a60b38de36b305494a8464f73dbb6 (2026-12-10). v2/CC-BY-NC
  not used. README: SDPA fallback via `--use_sdpa` if FlashInfer absent.
  Container `pytorch_26.09-py3.sif` checked on login node: Python
  3.12.3, torch 2.14.0a0+nv26.09, CUDA 13.4, aarch64.
- BLOCKER: the cloned LingBot-Map repo content failed a system
  execution-risk check. Per that notice the repo code must not be run,
  installed, imported or built without Yana explicitly approving going
  ahead after being told of the check. Smoke therefore NOT submitted;
  no job id, no metrics. Awaiting that explicit go-ahead.
- Downloads also incomplete: `data/chess.zip` partial at
  1,580,507,136 of 3,079,608,937 bytes on Isambard (login-node
  background download died with its SSH session; range-resume then
  transferred 0 bytes, so restart from scratch reliably).
  Weights not yet downloaded. No jobs queued for the user.

## Status update 2026-12-19 evening (smoke PASSED)

- Yana explicitly approved running LingBot-Map code on Isambard for the
  smoke (18:10 GMT, after the execution-risk check was explained).
- Staged on Isambard only: chess.zip re-downloaded via 16 parallel range
  requests, verified 3,079,608,937 bytes; seq-01 extracted (1000 color
  frames + 1000 pose txt). LingBot-Map cloned at verified commit
  238d9d73725a60b38de36b305494a8464f73dbb6. Weights lingbot-map.pt
  4,632,303,465 bytes from HF robbyant/lingbot-map. Deps installed to
  pylibs/ (einops, opencv-headless, pillow, scipy, tqdm, safetensors)
  around pytorch_26.09-py3.sif; SDPA backend (no FlashInfer on aarch64).
  Total project dir ~8.3GB.
- Job 9635124 FAILED 00:00:47 after completing all 200 inference frames:
  bug in our runner's pose_enc shape handling, not model/env. Fixed
  trivially, resubmitted.
- Job 9635130 COMPLETED 00:00:56 wall, exit 0, GH200. 200 frames
  (stride 5, cap 200), inference 30.16s, 150.8 ms/frame, peak GPU
  15.70GB. Results (results/smoke_7scenes_chess_seq01.json, copied
  locally): ATE RMSE 0.0348m after Sim(3), sim3_scale 2.929 (scale_err
  1.929, arbitrary scale as expected), RPE rot median 1.360deg, RPE dir
  median 10.79deg, succ@1 0.0008, @3 0.4178, @5 0.8427, @10 0.9696,
  @30 0.9977. depth_conf was emitted but uncertainty calibration was
  not computed (runner shape logic dropped it); fix before full arms.
- Full arms NOT run, awaiting Yana: frozen ScanNet transfer still
  needed for arms A/B/C as scoped, or re-scope arms to 7-Scenes.
- 20 Dec ~05:30: depth_conf capture fixed locally (per_frame_uncertainty
  in metrics.py handles batch/frame/channel axis layouts, raises on
  unrecognised shapes instead of silently dropping; test_metrics.py
  passes). Not yet synced to Isambard or confirmed on the real tensor;
  needs one short dev rerun in the next certificate window. Data
  inventory/plan written to data-plan.md; chess seq-01 is dev data
  (smoke numbers seen), not held-out test.
