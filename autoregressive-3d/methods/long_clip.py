"""Long-clip loader skeleton: sample clips with revisits from a frame index.
Index: list of dicts {room, frame, pose(4x4) or None}. Pure python/numpy."""
import random, numpy as np

def sample_long_clip(index, length=128, rng=None, revisit_radius=0.5):
    """Pick a room, a start, then a contiguous run; report revisit pairs
    (frames far apart in time, close in space) inside the clip."""
    rng=rng or random.Random()
    rooms={}
    for e in index: rooms.setdefault(e["room"],[]).append(e)
    room=rng.choice([r for r,v in rooms.items() if len(v)>=length])
    frames=sorted(rooms[room],key=lambda e:e["frame"])
    start=rng.randrange(len(frames)-length+1); clip=frames[start:start+length]
    revisits=[]
    for a in range(length):
        for b in range(a+20,length):
            pa,pb=clip[a].get("pose"),clip[b].get("pose")
            if pa is not None and pb is not None and np.linalg.norm(np.asarray(pa)[:3,3]-np.asarray(pb)[:3,3])<revisit_radius:
                revisits.append((a,b))
    return clip, revisits

def window_dropout_mask(length, window, rng=None, p_drop=0.5):
    """Which past frames stay visible: recent window always, older frames
    dropped with p_drop (forces memory-pathway reliance)."""
    rng=rng or random.Random()
    return [True if length-1-i<window else rng.random()>p_drop for i in range(length)]
