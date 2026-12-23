# Agentic 3D Reconstruction — Plan

*23 December 2026. Framing set by Yana: this is agentic 3D reconstruction,
not SfM. Temporal video registration + memory + reconstruction. Monocular.
Long context. Parallelisable. Built to beat Davison-style SLAM on its own
ground: a live camera, a growing map, revisits that actually correct it.*

## Why

**Hard duplicates are the original motivation.** Pixel matching fails when
the same-looking patch appears in many places: identical doors, repeated
texture, symmetric rooms. A local matcher cannot tell which duplicate is
the true revisit. A weak VLM routing between matchers does not fix that,
and RL on top of a weak perceiver only polishes a bad guess. Fix the eyes
first, then the policy has something worth training on.

**Monocular, not stereo.** Stereo is triangulation with a known baseline:
a calculator. It does not generalise to one camera in the wild. Monocular
metric length requires learned world priors (doors, bodies, rooms), scene
calibration, memory and adaptation. That is the hard, general problem.

**Video-native, not image tokens.** Image reconstruction wearing a
streaming costume forgets past its window and has no metric scale. A
video-pretrained prior (GenMap: Wan video diffusion transformer, CMU —
Qi Wu, Tarasha Khurana, Deva Ramanan, Khiem Vuong) carries motion,
occlusion and temporal consistency in its pretraining.

## Architecture

```mermaid
flowchart LR
    V[Monocular video stream] --> G[GenMap video prior<br/>Wan DiT, metric scale]
    G --> S[Streaming state<br/>causal, long context]
    S --> M[Pinned spatial memory<br/>local-coordinate keyframes]
    M --> L[Loop closure<br/>revisit match + verify]
    L --> C[Correction<br/>pose graph, Sim3]
    C --> M
    C --> S
    M --> R[Revisable 3D map<br/>+ trajectory + uncertainty]
    S --> R
```

Key mechanism: **corrections feed back into the neural state**, not just
the trajectory. Memories are pinned in each keyframe's own coordinates, so
correcting a keyframe pose moves its memories with it. The map never
needs rebuilding, and the next prediction conditions on corrected memory
instead of reintroducing the old error.

### Multi-stream parallel mapping

```mermaid
flowchart TB
    A1[Stream 1<br/>personal memory] --> SM[Shared revisable map]
    A2[Stream 2<br/>personal memory] --> SM
    A3[Stream 3..6<br/>personal memory] --> SM
    SM --> A1
    SM --> A2
    SM --> A3
    SM --> LC[Cross-stream loop closure<br/>same corner, opposite sides]
    LC --> SM
```

Six directions at once, not one angle. Each stream keeps personal memory;
all write to one shared map that records what part of the space each has
actually reconstructed. Loop closure happens across streams and across
time. Parallelisable by construction.

### Attention choice

Quadratic attention, deliberately. Linear attention buys speed by
throwing away pairwise interactions; for vision that means the grid stops
talking to itself and everything looks the same. Flash attention keeps
memory roughly linear in tokens while compute stays quadratic — pay
compute, keep the signal.

## Training: scale memory and data together

```mermaid
flowchart LR
    D[More data<br/>bigger batch, longer clips] --> T[Training]
    MM[More memory modules<br/>bigger model] --> T
    T --> E[Emergence<br/>epoch 80, not epoch 8]
```

- Memory modules without data are empty shelves: capacity that never
  learns. Data without memory is one brain cell: nothing retained.
  **Scale both together, or neither.**
- **No scientific gates cancelling training.** Pretraining can look bad
  for 30 epochs and change at epoch 80. Runs stop for crash, OOM, NaN or
  budget cap — not for an early score. Controls run alongside and block
  nothing; papers still need them.
- Long runs, checkpoints at intervals, W&B curves, demos from real
  inference frames (never chart animations passed off as results).

## Inference: compute over memory

```mermaid
flowchart LR
    subgraph Training
        T1[Store everything<br/>learn the full function<br/>no shortcuts]
    end
    subgraph Inference
        I1[Recompute fast<br/>store little<br/>small VRAM]
    end
    T1 --> I1
```

Training must learn the whole function; shortcuts there bake in blind
spots. Inference is where we cash that in: recompute instead of store,
trade FLOPs for VRAM, so nobody needs a 40 GB card to run the model.
Compute keeps getting cheaper; memory keeps getting expensive. Design
for that curve. (Caveat from critique: recomputing all history per frame
is cubic in video length; recompute at keyframes / after corrections,
cache between, and plot latency + peak memory at 64/200/500/1000 frames.)

## Compute: Calder + Isambard

| | Isambard-AI | Calder (Leeds) |
|---|---|---|
| GPU | 4× GH200, 96 GB each | 8× H200, 141 GB each, 7 GPU nodes (56 GPUs) |
| CPU | Grace (ARM) | AMD EPYC 9555, x86, 128 cores/node |
| Consequence | big allocation, ARM limits | Isaac Sim runs, fast dataloading |

Calder facts checked 23 Dec 2026 against Leeds ARC docs: launched
October 2026, Slurm, H200 141 GB HBM3e at 4.8 TB/s, existing Aire
accounts carry over, home directories shared. Sources:
<https://arcdocs.leeds.ac.uk/calder/system/start.html>,
<https://arcdocs.leeds.ac.uk/calder/getting_started/faq.html>,
<https://arc.leeds.ac.uk/knowledge-centre/calder-launch/>.

**Dataloading target: 100 epochs in 8 hours.** x86 CPUs exist to be
exploited: prefetch workers pinned to cores, GPU decode (NVJPEG/DALI),
pinned-memory clip cache, persistent workers, nothing synchronous,
BF16 + flash attention + fused optimiser. CPU feeds, GPU never waits.
Measure seconds/epoch and MFU, not vibes. GPU holding follows Calder's
allocation rules — no squatting that breaks policy.

## Benchmarks, demos, paper — in that order

1. **Smash benchmarks first.** Papers follow numbers. Fast enough that
   the comparison is not close.
2. **Demos of the actual thing:** real frames, live trajectory, bent map
   snapping straight on revisit, multi-stream map filling from six
   directions.
3. **Paper when the numbers earn it.** One claim, isolated: a corrected
   memory fed back into the network beats the same correction applied
   outside it.

Evaluation honesty: sealed rooms touched once at the end; report
unaligned metric error beside Sim(3) error; revisit and non-revisit
segments separately; compare against MASt3R-SLAM / VGGT-SLAM /
DROID-SLAM, not only our own ablations; long looped sequences
(TUM RGB-D / ETH3D after contamination check), because 200-frame clips
cannot prove long-context claims.

## Critique on record (Claude, 23 Dec 2026)

Argued, not agreed — kept here so the plan survives it:

- GenMap is 2–4 views, ~32 GB inference, no state; making a
  bidirectional video model causal is its own research problem. Keep a
  streaming backbone as control; GenMap must beat it on identical frames.
- Video-prior claim needs controls: same heads/data/compute on Wan vs
  DINO-type encoder vs random-weight Wan, else credit is unassigned.
- Loop closure is unproven here; windowed stitching lost (0.0831 m vs
  0.0624 m, 0/7 scenes). Run the oracle revisit test on saved
  predictions as a diagnostic — it informs, it does not gate training.
- Pinned memory needs dull rivals at equal token budget: longer window,
  random pins, spaced pins, coverage pins; inject false loops.
- Multi-stream adds cross-camera alignment and corruption risk; controls
  are independent-then-merged vs all-shared vs all-personal, equal frames.
- Calder's 141 GB is ~1.5× current peaks, not infinite: scale clip
  length first at fixed batch, then batch at fixed length, so gains are
  attributable. x86 needs container rebuild + parity check.
- No gates still allows fixing predictions, primary metric, seeds and
  budget in advance. "Emerges at epoch 80" must name the curve that
  would refute it.

## Sequence

```mermaid
flowchart LR
    N[Now: GenMap vs streaming<br/>head-to-head, same frames] --> J[January: memory + loop<br/>closure on GPU, long runs]
    J --> F[Feb: multi-stream<br/>shared map]
    F --> B[Benchmarks + demos]
    B --> P[Paper]
```

No ARKitScenes data in this repo. Numbers only from named run outputs.
