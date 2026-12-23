"""Revisable spatial memory skeleton (numpy, CPU-testable).

Keyframes stored in LOCAL coordinates with a separately revisable world
transform (4x4). Loop corrections update transforms; replayed writes
re-apply stored local geometry under corrected transforms. Pinned
keyframes are never evicted (they stay in the streaming context).
"""
import numpy as np

class Keyframe:
    __slots__=("kid","desc","local_pts","T_world","pinned","writes")
    def __init__(self,kid,desc,local_pts,T_world,pinned=False):
        self.kid=kid; self.desc=np.asarray(desc,float); self.local_pts=np.asarray(local_pts,float)
        self.T_world=np.asarray(T_world,float); self.pinned=pinned; self.writes=[]

class SpatialMemory:
    def __init__(self, capacity=256, pin_budget=32):
        self.capacity=capacity; self.pin_budget=pin_budget; self.kfs={}; self.order=[]
    def add(self,kf):
        if kf.pinned and sum(k.pinned for k in self.kfs.values())>=self.pin_budget:
            kf.pinned=False
        self.kfs[kf.kid]=kf; self.order.append(kf.kid)
        while len(self.kfs)>self.capacity:  # evict oldest non-pinned
            victim=next((i for i in self.order if i in self.kfs and not self.kfs[i].pinned),None)
            if victim is None: break
            del self.kfs[victim]; self.order.remove(victim)
    def retrieve(self,desc,topk=5,exclude_recent=0):
        d=np.asarray(desc,float); cand=[k for k in self.kfs.values()]
        if exclude_recent: cand=[k for k in cand if k.kid<=max(self.kfs)-exclude_recent]
        cand.sort(key=lambda k: float(np.linalg.norm(k.desc-d)))
        return cand[:topk]
    def write(self,kid,local_pts):
        """Record a write in local coords; replayed under corrected transform later."""
        self.kfs[kid].writes.append(np.asarray(local_pts,float))
    def world_points(self,kid):
        kf=self.kfs[kid]; pts=[kf.local_pts]+kf.writes
        P=np.vstack(pts); return (kf.T_world[:3,:3]@P.T).T+kf.T_world[:3,3]
    def apply_correction(self,kid,T_world_new):
        """Revisable transform: local geometry + writes replay automatically."""
        self.kfs[kid].T_world=np.asarray(T_world_new,float)
