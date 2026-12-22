# New-signal uncertainty probe scope

Prepared 21 Dec 2026 at Yana's ask. Proposal only, nothing launched.

## Why
Rung 1 uncertainty failed (0.121 vs 0.30 bar) and LOEO analysis
killed regularisation on the same 21 summary features (best ridge
0.167 vs raw depth_conf 0.178 LOEO; val 0.051 vs 0.252). New signal
or nothing.

## Signals to extract (train + CountryHouse val only)
1. Temporal depth-warp consistency: warp predicted depth t-k into t
   (k in {1,5}) with predicted relative pose; per-frame median and
   90th-percentile depth residual and photometric residual.
2. Cross-window disagreement: overlapping-window pose/depth vs
   streaming state (arm B machinery as sensor, not back-end);
   per-frame centre disagreement and depth disagreement.
Combined with raw depth_conf only (no other summary features, they
are proven ceiling). Simple rank combination / ridge, LOEO-selected.

## Gate, written before extraction
- LOEO macro median Spearman over 6 train environments must beat
  raw depth_conf LOEO (0.178) by at least 0.10, and
- CountryHouse val median Spearman must not lose to baseline 0.252.
- Pass both: touch held-out test (AbandonedSchool+HongKong) once,
  report at full strength. Fail either: uncertainty line stops,
  test stays untouched, no third attempt on TartanAir.

## Caps
5 node-hours total, Isambard only, existing TartanAir subset and
cached features, no new download, no backbone training, no GitHub
push without further ask. Certificate live until ~13:12 GMT
21 Dec; jobs submitted before expiry keep running.
