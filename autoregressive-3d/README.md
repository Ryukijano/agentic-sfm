# Autoregressive 3D (agentic-sfm pivot)

Streaming reconstruction with explicit spatial memory and a hindsight
back-end. Agent layer only for active decisions: next-best-view, revisit,
re-scan. Decision note: `WRITEUP.md`

## Round 1: falsification benchmark (no training)

Question: does a frozen streaming backbone + loop reconsolidation beat
offline feedforward at equal budget on the frozen ScanNet scenes, and does
its uncertainty predict failure?

Backbone shortlist, checked 16 Dec 2026:

| Backbone | Streaming form | Licence | Catch |
|---|---|---|---|
| LingBot-Map v1 | causal KV cache, sliding window | Apache-2.0 code+weights | arbitrary scale, verify |
| LingBot-Map v2 base | causal, 8-frame prefix | CC BY-NC 4.0 | GCR reconsolidation not released; headline numbers not reproducible |
| DA3-Streaming | sliding-window chunks + Sim(3) stitching | code Apache-2.0; Large weights CC BY-NC, Base/Small Apache-2.0 | chunked, not true causal state |
| StreamVGGT | causal attention, KV memory | code public, licence to verify | distilled from VGGT |

First run: LingBot-Map v1 (permissive, true streaming) vs DA3 offline
baseline, same 30 frozen scenes (`scene0715_00`..`scene0745_00` from
agentic-sfm manifest), frames in temporal order, stride fixed before running.

Compute: none here (no GPU in this VM). Runs on Zephyrus RTX 4060,
Calder, or Isambard. No cluster submission without scope/budget/kill
criteria agreed for that round.

## Kill criteria

- Back-end reconsolidation does not cut drift materially vs causal front-end.
- Uncertainty does not predict pose error (calibration check in metrics.py).
Either kills the agent layer. A streaming reconstructor alone is still a ship.

## Layout

- `metrics.py` - Sim(3) alignment, ATE, RPE, all-pairs pose AUC, scale
  error, uncertainty calibration. Pure numpy, no external code.
- `protocol.md` - frozen evaluation protocol.
- `results/` - one JSON per run, numbers only from disk.
