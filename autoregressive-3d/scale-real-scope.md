# Make the scale skill work on real footage

Prepared 21 Dec 2026 at Yana's ask. Proposal only, nothing launched.

## The problem in plain words
The system learned real-world distances from fake environments and
it worked there, even in fake places it had never seen. On real
camera footage it still gets distances badly wrong. Fake-only
training taught it cues that do not exist in real rooms.

## Plan
1. First check the rules for a real indoor dataset with measured
   distances (ARKitScenes, filmed on phones with depth sensors).
   Read its licence properly before downloading anything. If the
   licence blocks our use, stop and report, do not work around it.
2. Download a named subset only, cap 100 GB, whole rooms split into
   train / check / final-test before first use. Nothing from the
   final-test rooms is ever trained or tuned on.
3. Retrain only the small scale part, mixing real footage with the
   fake data we already have so it does not forget. Main system
   stays frozen, same as before.
4. Judge it on real rooms it has never seen, and also re-check the
   fake held-out places and the real chess-room footage we already
   use as a sanity check. Chess footage is never trained on.

## Pass mark, written before any result
- Distance error on unseen real rooms falls by at least 30%
  compared with today's fake-only version, and
- it does not get more than 10% worse on the fake held-out places.
Fail either: stop, report plainly, no quiet retries with tweaked
settings on the final test.

## Caps
100 GB download, 15 node-hours total on Isambard, no other dataset,
no training the main system, no GitHub push without a further ask.
