# Scale on real footage: result (21 Dec 2026)

Plain version first: teaching with real rooms fixed the real-room
problem and broke part of the fake-room skill. One pass mark met by
a mile, the other missed. By the rules written before the run, that
is a fail overall, and we stop rather than quietly tweak settings
against the final test.

## What was done

- Real data: ARKitScenes (Apple), small 256x192 pictures with
  measured depth and camera poses. Licence checked first:
  non-commercial research use, cite the paper, data not shared or
  put on GitHub. Citation in `manifest.json`.
- Rooms named before download, split by whole room: 72 train,
  18 check, 36 final test (Apple's held-back fold). One scan per
  room, upright only. Final-test rooms never trained or tuned on.
- Downloaded 65.68 GB of the 100 GB cap, checksums recorded.
  Only sparse frames kept on disk (cap 200 per scan).
- Retrained only the small scale part, mixing 72 real train rooms
  with the 38 fake train sequences from before. Main system frozen.
  Three seeds, seed 0 is the one judged, fixed in advance.
- Pose-file trap caught and fixed before training: the pose file
  is world-to-camera, not camera-to-world (checked on a training
  room: trajectory error 1.67 m the wrong way, 0.123 m correct).
  The wrong extractions were deleted and redone.

## Numbers (median distance/scale error, lower is better)

| Where | Fake-only version | New mixed version | Pass mark |
|---|---|---|---|
| Real rooms never seen (36) | 0.995 | **0.188** | fall at least 30%: **PASS, fell 81%** |
| Fake places never seen (13) | 0.276 | 0.385 | no more than 10% worse: **FAIL, 39% worse** |
| Chess room sanity check | 0.991 | **0.092** | report only |

Other seeds agree: real final test 0.210 / 0.195, fake held-out
0.478 / 0.499, chess 0.045 / 0.019. Check rooms (never trained on):
0.209 vs fake-only 0.998, so the real-room gain is not a fluke of
the final test. Untouched system with no scale part at all scored
0.797 on real final test, so the fake-only version was actively
hurting on real footage, and the mixed version beats both.

## Honest reading

- Real scale now works: typical error about 19% instead of about
  100%. It also fixed the chess room, which was never trained on.
- The cost is real: fake-environment accuracy gave back part of
  its gain (0.276 to 0.385, still far better than the 3.637 with
  no scale part). Real and fake cues pull the small scale part in
  different directions, and 72 real rooms outweigh 38 fake
  sequences in the mix.
- Training rooms were memorised almost perfectly (error 0.004),
  so the part can overfit; the held-out numbers above are the
  honest ones.
- Small soft pictures did not kill it, despite the worry recorded
  before approval.

## Usage vs caps

- Download 65.68 GB of 100 GB cap.
- Cluster: extraction jobs 9776454/9776456/9776457/9776458
  completed, about 11 minutes each, plus one cancelled
  wrong-convention shard (9775338, 4 minutes). Total about
  0.8 node-hours of the 15 cap. Training ran on login CPU after
  the queued job (9778242) sat pending; cancelled, 0 node-hours.
- No GitHub push. Apple data stays on Isambard
  (`/projects/u6xn/autoregressive-3d/data_arkit/`, sparse frames).

Files: `train_result.json` (all seeds, per-sequence rows),
`manifest.json`, `selection.json`, `scale_head_seed{0,1,2}.pt`,
per-scan baselines in `features/`. Code in
`~/workspace/autoregressive-3d/scale_real/`.
