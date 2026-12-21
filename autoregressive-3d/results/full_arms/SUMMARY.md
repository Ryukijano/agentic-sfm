# Full arms A/B/C across 7-Scenes — summary (frozen protocol 21 Dec 2026)

Headline: official test split, 18 sequences, macro over 7 scenes. Chess seq-01 dev separate. Stride 5, cap 200 (stairs 100).

| Metric (macro) | A streaming | B windowed reconsolidation | C DA3-BASE offline joint |
|---|---|---|---|
| ATE RMSE m Sim(3) | 0.0624 | 0.0831 | 0.0917 |
| Scale err | 1.017 | 1.006 | 0.772 |
| Sim3 scale | 1.939 | 1.923 | 1.772 |
| RPE rot med deg | 1.53 | 1.52 | 1.60 |
| RPE dir med deg | 15.50 | 14.87 | 19.81 |
| succ@1 | 0.000 | 0.000 | 0.000 |
| succ@3 | 0.290 | 0.114 | 0.243 |
| succ@5 | 0.603 | 0.363 | 0.531 |
| succ@10 | 0.863 | 0.733 | 0.799 |
| succ@30 | 0.973 | 0.954 | 0.954 |
| Latency ms/frame | 99.7 | 120.3 | 15.6 |
| Peak GPU GB | 15.7 | 13.5 | 11.6 |
| Calibration Spearman (macro of per-seq) | 0.281 | 0.001 | 0.295 |

## Verdicts (frozen rules)

- **Arm B back-end: DIES.** Macro ATE B 0.0831 vs A 0.0624 (-33.2% improvement, i.e. 33% worse), B better in 0/7 scenes. Paired scene diff mean 0.0207 m, bootstrap CI95 [0.0126, 0.0292]. Windowed reconsolidation as implemented hurts; loop closure proper remains untested.
- **Uncertainty: EARNS active-policy training.** Median per-test-sequence Spearman arm A 0.338 over 18 sequences (threshold 0.20). Dev chess seq-01 was -0.038, so the dev sequence was unrepresentative.
- **Streaming vs offline: pivot SURVIVES.** C macro ATE 0.0917 vs A 0.0624 (C worse), succ@10 C 0.799 vs A 0.863. C wins latency (15.6 vs 99.7 ms/frame) and memory (11.6 vs 15.7 GB), but A is more accurate and causal.

## Dev (chess seq-01, not in headline)

| Arm | ATE | succ@10 | cal Spearman | lat ms/f | mem GB |
|---|---|---|---|---|---|
| A | 0.0348 | 0.970 | -0.038 | 153.5 | 15.7 |
| B | 0.0902 | 0.872 | 0.042 | 120.1 | 13.5 |
| C | 0.0372 | 0.964 | -0.279 | 21.0 | 12.4 |

## Per-sequence test results

| Scene | Seq | A ATE | B ATE | C ATE | A succ@10 | B succ@10 | C succ@10 | A cal |
|---|---|---|---|---|---|---|---|---|
| chess | seq-03 | 0.0371 | 0.0485 | 0.0413 | 0.970 | 0.962 | 0.969 | 0.357 |
| chess | seq-05 | 0.0445 | 0.0466 | 0.0409 | 0.974 | 0.963 | 0.973 | -0.018 |
| fire | seq-03 | 0.0301 | 0.0327 | 0.0474 | 0.980 | 0.980 | 0.943 | 0.313 |
| fire | seq-04 | 0.0317 | 0.0716 | 0.0261 | 0.974 | 0.637 | 0.983 | 0.316 |
| heads | seq-01 | 0.0249 | 0.0345 | 0.0268 | 0.958 | 0.945 | 0.966 | 0.400 |
| office | seq-02 | 0.1025 | 0.1788 | 0.1144 | 0.551 | 0.338 | 0.684 | 0.014 |
| office | seq-06 | 0.1038 | 0.1040 | 0.1754 | 0.764 | 0.701 | 0.674 | 0.318 |
| office | seq-07 | 0.1416 | 0.2307 | 0.1794 | 0.660 | 0.178 | 0.582 | 0.582 |
| office | seq-09 | 0.1045 | 0.0988 | 0.2073 | 0.708 | 0.688 | 0.596 | 0.073 |
| pumpkin | seq-01 | 0.1347 | 0.1365 | 0.1573 | 0.690 | 0.338 | 0.658 | 0.362 |
| pumpkin | seq-07 | 0.0652 | 0.0868 | 0.1108 | 0.836 | 0.654 | 0.702 | 0.380 |
| redkitchen | seq-03 | 0.0394 | 0.0568 | 0.0412 | 0.815 | 0.519 | 0.762 | 0.387 |
| redkitchen | seq-04 | 0.0420 | 0.0563 | 0.0732 | 0.865 | 0.781 | 0.727 | -0.075 |
| redkitchen | seq-06 | 0.0769 | 0.1580 | 0.0919 | 0.886 | 0.368 | 0.833 | 0.392 |
| redkitchen | seq-12 | 0.0815 | 0.0867 | 0.0973 | 0.885 | 0.922 | 0.836 | 0.449 |
| redkitchen | seq-14 | 0.0626 | 0.0608 | 0.0757 | 0.917 | 0.649 | 0.865 | 0.150 |
| stairs | seq-01 | 0.0962 | 0.1566 | 0.2419 | 0.870 | 0.825 | 0.609 | 0.502 |
| stairs | seq-04 | 0.0366 | 0.0410 | 0.0748 | 0.780 | 0.762 | 0.545 | -0.098 |

## Jobs and compute

- Dev job 9724374 COMPLETED 1m43s (A+B dev, C dev calibration: joint 200 frames succeeded, frozen).
- Test jobs 9726044/9726045 (AB shards) COMPLETED 7m08s each; 9726046/9726047 (C shards) COMPLETED 0m47s/1m17s. All 1-GPU jobs after a packed 4-GPU job (9725359) sat pending on a saturated cluster and was cancelled; freeze preference for packing noted, not met.
- Old-scope jobs 9723626/9723627 cancelled while PENDING; zero inference ran under the old all-sequences scope.
- Node occupancy: ~18 minutes total across jobs, ~0.30 node-hours elapsed, well inside 5 node-hour cap. Queue wait dominated wall time.
- DA3 install: pip depth-anything-3 0.1.1 --no-deps into pylibs_da3 (dependency conflict with container), moviepy pinned 1.0.3, pycolmap stubbed (no aarch64 wheel; export-only dependency, unused). Weights depth-anything/DA3-BASE Apache-2.0, snapshot f4a6c9b3.
- No failed sequences in any arm (54/54 test, 3/3 dev).
