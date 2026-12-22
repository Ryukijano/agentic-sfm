# Rung 1 result: TartanAir V2 scale + uncertainty heads (21 Dec 2026)

Approved scope: `proactivity/ar3d-rung1-scope-2026-12-21/rung1-tartanair-scope.md`.
Gate written before results. **Verdict: gate FAILS on uncertainty.
Scale passes by a wide margin. Per the scope, Rung 1 stops here and
no Rung 2 is approved by this result.**

## Step 0 probe (jobs 9745297 failed 50 s on a depth-shape bug,
## 9745402 completed 4 m 33 s; cap 2 node-hours, used ~0.09)

- NED to OpenCV pose conversion unit tests pass (`rung1/tartan.py`),
  including forward/right/down axis checks and a known-trajectory
  relative-translation check.
- Heads are an MLP on frozen LingBot-Map v1 output features
  (predicted-depth log-quantiles, depth_conf stats, pose_enc,
  translation increment, frame fraction; 21 dims). Backbone
  1,157,943,540 params, 0 trainable, inference only.
- First-epoch gradient norms nonzero for every head parameter
  (scale.weight 1.96, scale.bias 3.69, unc.weight 0.48, trunk
  0.19/0.47).
- Overfit check, ArchVizTinyHouseDay P000 (116 frames): loss
  3.95 to 0.21 over 400 epochs; predicted scale factor 5.35883 vs
  true 5.35881.
- Frozen baseline on validation env CountryHouse (6 trajectories):
  median scale error 1.250, median calibration Spearman 0.252,
  median ATE 0.066 m. Chess seq-01 dev reproduced exactly
  (ATE 0.0348 m, sim3 scale 2.9289, Spearman -0.038).

## Data

- 18 archives (9 envs x image_lcam_front + depth_lcam_front,
  Data_easy), 69.87 GB total, inside the 150 GB cap, every archive
  sha256-verified against HF LFS metadata. Manifest with checksums,
  splits, intrinsics (fx=fy=cx=cy=320, 640x640), pose/depth
  conventions: `manifest.json`.
- Licence note: scope recorded CC BY 4.0; the HF card for
  `theairlabcmu/tartanair2` reads `bsd-3-clause` at download time.
  Attribution to AirLab/CMU retained either way; flagged for Yana.
- Selection declared before results: first N trajectories sorted per
  env (train up to 8, val 6, test up to 8; some envs have fewer),
  TartanAir frames stride 1 cap 200 (trajectories are 100-500
  frames; corrected pre-result after the probe crash, before any
  metric existed), chess stride 5 cap 200 as in full arms.
- Sequences used: train 38 (6 envs), val 6 (CountryHouse),
  held-out test 13 (AbandonedSchool 8, HongKong 5), chess dev 1.

## Training (job 9745769, 4-GPU packed node, 13 m 26 s)

Head-only, backbone frozen, 400 epochs, lr 2e-3, seeds 0/1/2
(seed 0 primary, declared before results). Losses: log-scale
regression to the per-sequence Sim(3) correction factor;
uncertainty log-error regression + pairwise ranking.
Total Rung 1 compute: ~0.31 node-hours of the 25 cap.

## Gate (held-out test, seed 0; seeds 1/2 agree)

| Criterion | Baseline | Head | Threshold | Verdict |
|---|---|---|---|---|
| Median scale error | 3.637 | 0.276 (-92.4%) | fall >= 30% | PASS |
| Median calibration Spearman | 0.071 | 0.121 | >= 0.30, drop <= 0.05 | FAIL |
| Chess dev Sim(3) ATE | 0.03475 | 0.03475 | worsen <= 5% | PASS |

Seeds 1/2: scale fall 89.1% / 90.0%, head Spearman 0.097 / 0.157.
Per test env (seed 0): AbandonedSchool scale error median
6.442 to 0.538, Spearman 0.086 to 0.180; HongKong 2.850 to 0.217,
Spearman 0.071 to 0.088.

## Honest reading

- The scale head works and generalises across environments: median
  held-out scale error 0.28, i.e. output is now roughly metric
  where the frozen backbone was off by a factor of ~4.6 median.
  Validation agrees (1.250 to 0.348). It does not transfer to
  7-Scenes chess (corrected scale error 0.99, factor predicted
  near 1), so real indoor scale is a separate question.
- The uncertainty head overfits hard: train Spearman 0.95, val
  0.06 (worse than the 0.25 depth_conf baseline), test 0.12.
  Per-frame output features let it memorise training trajectories
  instead of learning error ranking. Also note the frozen
  depth_conf baseline itself is weak on TartanAir test (0.071)
  versus 7-Scenes test (0.338), so the 0.30 bar was demanding on
  this data; that does not rescue the head, which also lost to
  baseline on validation.
- ATE is unchanged by construction (global scale factor only;
  Sim(3) ATE is scale-invariant), verified numerically.
- No test-informed retraining was done after seeing the gate
  result. A future uncertainty attempt needs a design that cannot
  memorise sequences (sequence-level features only, heavy
  regularisation, val-based early stopping declared in advance)
  and its own approval.

Deliverables: `manifest.json`, `probe_result.json`,
`seed{0,1,2}/train_result.json` + `heads_checkpoint.pt`,
`features/` per-sequence baselines and feature files. Code in
`~/workspace/autoregressive-3d/rung1/` and on Isambard at
`/projects/u6xn/autoregressive-3d/rung1/`; data at
`/projects/u6xn/autoregressive-3d/data_tartanair/` (76 GB with
archives).
