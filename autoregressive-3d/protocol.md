# Round 1 protocol (frozen before any run)

## Data
30 frozen ScanNet scenes, scene0715_00 to scene0745_00, from the
agentic-sfm manifest (sha256 d6292835...0825). Frames in temporal order.
Stride and frame cap fixed in the run config before the first run and
recorded in the result JSON. No scene swapping after seeing results.

## Arms (equal budget, same frames)
1. Streaming causal only (LingBot-Map v1).
2. Streaming + loop retrieval + reconsolidation / pose-graph back-end.
3. Offline feedforward baseline (DA3) on the same frames.
4. GLUEMAP if runnable in the same environment; otherwise recorded as
   not run, not estimated.

## Metrics (metrics.py)
ATE after Sim(3), scale error reported separately, RPE rotation and
translation-direction, all-pairs pose success at 1/3/5/10/30 degrees,
latency per frame, peak memory vs sequence length, uncertainty
calibration (Spearman of uncertainty vs per-frame error).

Scene is the unit. Report per-scene numbers and a scene-level bootstrap
interval for arm differences. Unposed frames count as failures.

## Kill criteria
- Arm 2 does not cut ATE / drift materially vs arm 1: back-end story dies.
- Uncertainty Spearman near zero: active-view policy does not earn training.
- Streaming arm loses to offline DA3 everywhere including latency/memory:
  pivot dies, closeout is the negative result plus this benchmark.

## Rules
Numbers only from on-disk result JSONs. No training in round 1.
No cluster submission without agreed scope, budget and kill criteria.
Licences checked per checkpoint before any use beyond research eval.
