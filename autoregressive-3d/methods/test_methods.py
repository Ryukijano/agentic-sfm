import numpy as np, random, sys, os
sys.path.insert(0, os.path.dirname(__file__))
from spatial_memory import SpatialMemory, Keyframe
from loop_solver import solve, rel, wrap
from long_clip import sample_long_clip, window_dropout_mask

def T(x,y,z=0.0):
    M=np.eye(4); M[:3,3]=[x,y,z]; return M

def test_memory_correction_replays_writes():
    m=SpatialMemory(capacity=10,pin_budget=2)
    m.add(Keyframe(0,[0,0],[[1,0,0]],T(0,0),pinned=True))
    m.write(0,[[0,1,0]])
    assert np.allclose(m.world_points(0),[[1,0,0],[0,1,0]])
    m.apply_correction(0,T(10,0))  # loop correction: writes replay under new transform
    assert np.allclose(m.world_points(0),[[11,0,0],[10,1,0]])

def test_pinned_never_evicted():
    m=SpatialMemory(capacity=3,pin_budget=1)
    m.add(Keyframe(0,[0],[[0,0,0]],T(0,0),pinned=True))
    for i in range(1,6): m.add(Keyframe(i,[i],[[0,0,0]],T(i,0)))
    assert 0 in m.kfs and len(m.kfs)==3

def test_retrieve_finds_revisit():
    m=SpatialMemory()
    for i in range(10): m.add(Keyframe(i,[i*10.0],[[0,0,0]],T(i,0)))
    hit=m.retrieve([0.1],topk=1,exclude_recent=5)
    assert hit[0].kid==0

def test_loop_solver_fixes_drift():
    # square loop, true poses; odometry drifts, one loop edge closes it
    true=np.array([[0,0,0],[1,0,0],[1,1,np.pi/2],[0,1,np.pi],[0,0,-np.pi/2]],float)
    drift=true.copy(); drift[1:,0]+=np.linspace(0.05,0.4,4); drift[1:,1]+=np.linspace(0,0.3,4)
    edges=[(i,i+1,rel(true[i],true[i+1]),1.0) for i in range(4)]
    edges.append((4,0,rel(true[4],true[0]),5.0))  # loop closure
    fixed=solve(drift,edges)
    err=lambda P: float(np.mean(np.linalg.norm(P[:,:2]-true[:,:2],axis=1)))
    assert err(fixed)<err(drift)*0.5, (err(fixed),err(drift))

def test_long_clip_revisits_and_dropout():
    idx=[{"room":"r","frame":i,"pose":T(np.cos(i/10),np.sin(i/10))} for i in range(300)]
    clip,rev=sample_long_clip(idx,length=128,rng=random.Random(0))
    assert len(clip)==128 and len(rev)>0
    mask=window_dropout_mask(128,window=16,rng=random.Random(0))
    assert all(mask[-16:]) and not all(mask[:-16])

if __name__=="__main__":
    for name,fn in sorted(globals().items()):
        if name.startswith("test_"): fn(); print("PASS",name)
    print("ALL PASS")
