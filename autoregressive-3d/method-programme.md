# Autoregressive 3D: fundamentally stronger methods programme

Source: Opus 5.6 design, 23 Dec 2026, at Yana's instruction: fundamentally
amazing methods, no scientific training gates, pretraining emerges late
(epoch 80, not epoch 10). Engineering safety only: no crash, checkpoints,
resume, cap accounting. Numbers below are Opus estimates/guesses unless
marked measured. Verify against run outputs before quoting.

## Thesis

Long-horizon streaming reconstruction is limited by the model's ability to
revise its own beliefs about the world. Correction before prediction: a
revisable spatial memory whose loop-closure corrections propagate back into
the neural streaming state, not just a pose graph fixing the trajectory on
paper while the backbone reintroduces the error next frame.

## Ranked methods

1. **Revisable spatial memory + loop closure (build first).**
   3D-anchored keyframe store in local keyframe coordinates, separately
   revisable world transforms per keyframe. Retrieval recognises revisits,
   geometric verification confirms, pose-graph correction updates keyframe
   transforms, and subsequent neural predictions condition on corrected
   memory. No full-video replay needed.
   - **Pinned memory:** a bounded set of keyframes is pinned in the
     streaming context (never pruned from KV), chosen for coverage and
     loop-closure value, so revisits are recognisable after the sliding
     window has moved on. Pin budget trades context length vs drift.
   - **Replayed writes:** when a correction lands, memory writes that were
     made under the old (wrong) transform are replayed under the corrected
     transform, so stored geometry stays consistent with the revised map
     instead of fossilising the pre-correction error.
2. **Window dropout training.** Train with random window/KV dropout so the
   model learns to rely on explicit memory reads rather than memorised
   recent context; forces the memory pathway to carry information and
   makes long-horizon behaviour trainable in short clips.
3. **Long-clip training.** Clips of 64, then 128+ frames with revisits in
   clip, so loop closure and memory revision are inside the training
   signal, not bolted on at inference. Dense ARKit frames (up to ~900
   kept per room) make this possible.
4. **Distilled video-generative prior.** Wan-class teacher (GenMap lesson:
   metric scale and geometry where DINO saturates) distilled into the
   streaming student. Expensive; after memory works.
5. **JEPA-style latent prediction.** Predict next latent geometry, surprise
   as a signal. Auxiliary objective, not the core.
6. **Causal uncertainty.** Predict short-range motion/depth error (causal
   target), never whole-path fitted error. Three prior designs failed on
   the non-causal target; this is the redesign, later.
7. **Test-time training / adaptation.** Adapt to the room being scanned
   using consistency signals. Also the medical-imaging question Yana
   raised 23 Dec: test-time training is not LLM-only (see parent chat).
8. **Active next-best-view.** Only after memory + uncertainty work. Agent
   chooses where to look; reward drift/coverage/consistency. No RL until
   oracle headroom and non-RL baselines exist.

## 80-epoch recipe (guess, to be measured)

- Full training (not only LoRA) on 288+ rooms, 64-frame clips, then
  128-frame; many epochs with checkpoints at intervals, W&B curves watched
  for late emergence rather than early stopping on epoch-10 behaviour.
- Losses in real metres: camera path, rotation, measured depth; ~1/3
  synthetic clips for forgetting control (TartanAir is in LingBot
  pretraining: forgetting check only, not generalisation proof).
- Freeze image encoder, low LR on early layers, drift penalty on
  unlabelled video if forgetting appears.
- Eval inside each job: check54 rooms + 7-Scenes forgetting check; sealed
  29 ARKit rooms + ETH3D are the clean final tests, untouched until then.

## Node-hour table (Opus estimates)

| Programme | Node-hours |
|---|---|
| Core (memory + loop closure + window dropout + long-clip training) | ~2,240 |
| Full (core + distilled prior + JEPA aux + causal uncertainty + TTT) | ~3,100 |
| Holiday ladder already queued (226 cap, ~17.3 spent) | 188 worst case |
| Allocation remaining 20 Dec (measured, Yana) | 4,500.19 of 5,000 |

Core fits inside remaining allocation with room for EpiWM/other tracks;
full programme needs the Large rung to justify itself. Do not burn hours
because they exist.

## Holiday (to 4 Jan) vs January

- Holiday: queued ladder runs offline (Medium 288 full/LoRA, 72-room full
  x2 seeds, LoRA c64, LoRA eval reruns), W&B offline logging, checkpoints
  at 25/50/100% + periodic latest, 13h wall deadline saving final.pt so
  eval always yields scores. Local skeleton code for spatial memory, loop
  solver, long-clip loader with CPU synthetic-loop tests.
- January: read ladder curves (late emergence check), oracle loop-closure
  headroom on existing rooms (free, CPU), build memory v1, window-dropout
  training run, ETH3D outside test, metric-depth rival comparison.
  EpiWM (8 Jan) and decision-geometry ICML (14/22 Jan) take priority.

## Guesses (labelled, unverified)

- 72 rooms: LoRA ~10%, full ~8% path-error drop vs frozen; 288 rooms
  ~17-19%; 1,150 rooms LoRA ~24%, full ~30% (Opus, pre-run).
- Loop closure oracle headroom >=15% median on revisit rooms (Codex
  proposed pass mark; Yana has removed scientific gates, so this is a
  measurement to report, not a launch blocker).
- Timing/memory figures from pilot measurements supersede all estimates.
