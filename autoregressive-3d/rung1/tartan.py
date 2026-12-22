"""TartanAir V2 pose/depth conventions. Pure numpy, unit-tested."""
import numpy as np

# Maps OpenCV camera coords (x right, y down, z forward) to TartanAir NED
# camera coords (x forward, y right, z down): v_ned = P @ v_cv.
P_CV_TO_NED = np.array([[0.,0.,1.],[1.,0.,0.],[0.,1.,0.]])

def quat_to_R(qx,qy,qz,qw):
    n=np.sqrt(qx*qx+qy*qy+qz*qz+qw*qw); qx,qy,qz,qw=qx/n,qy/n,qz/n,qw/n
    return np.array([
      [1-2*(qy*qy+qz*qz), 2*(qx*qy-qz*qw), 2*(qx*qz+qy*qw)],
      [2*(qx*qy+qz*qw), 1-2*(qx*qx+qz*qz), 2*(qy*qz-qx*qw)],
      [2*(qx*qz-qy*qw), 2*(qy*qz+qx*qw), 1-2*(qx*qx+qy*qy)]])

def tartan_poses_to_c2w_opencv(poses):
    """poses: (N,7) tx ty tz qx qy qz qw, camera-to-world, NED camera axes.
    Returns (N,4,4) c2w with OpenCV camera axes; world frame unchanged (NED),
    which is consistent for Sim(3) alignment against predictions."""
    poses=np.asarray(poses,float); out=np.tile(np.eye(4),(len(poses),1,1))
    for i,p in enumerate(poses):
        R_ned=quat_to_R(p[3],p[4],p[5],p[6])
        out[i,:3,:3]=R_ned@P_CV_TO_NED
        out[i,:3,3]=p[:3]
    return out

def decode_depth_rgba(arr):
    """TartanAir depth PNG: RGBA uint8 whose 4 bytes are little-endian float32
    metric z-depth. arr (H,W,4) uint8 -> (H,W) float32 metres."""
    a=np.ascontiguousarray(arr,dtype=np.uint8)
    return a.view('<f4')[...,0].copy()

def depth_stats(depth):
    """Median/quantiles of valid metric depth; sky/invalid are huge/NaN."""
    d=np.asarray(depth,float).ravel()
    d=d[np.isfinite(d)&(d>0.05)&(d<200.0)]
    if len(d)==0: return np.full(3,np.nan)
    return np.quantile(d,[0.25,0.5,0.75])

def _tests():
    # identity NED pose: OpenCV forward (0,0,1) must point NED +x (forward),
    # right (1,0,0) -> NED +y, down (0,1,0) -> NED +z.
    c2w=tartan_poses_to_c2w_opencv(np.array([[1,2,3,0,0,0,1.]]))[0]
    assert np.allclose(c2w[:3,3],[1,2,3])
    assert np.allclose(c2w[:3,:3]@np.array([0,0,1.]),[1,0,0])
    assert np.allclose(c2w[:3,:3]@np.array([1,0,0.]),[0,1,0])
    assert np.allclose(c2w[:3,:3]@np.array([0,1,0.]),[0,0,1])
    assert abs(np.linalg.det(c2w[:3,:3])-1)<1e-9
    # known trajectory: camera moves NED +x (forward) 1m/frame, identity rot.
    # In OpenCV axes the relative translation must be +z (forward) 1m.
    poses=np.array([[float(i),0,0,0,0,0,1.] for i in range(5)])
    c=tartan_poses_to_c2w_opencv(poses)
    rel=np.linalg.inv(c[0])@c[1]
    assert np.allclose(rel[:3,3],[0,0,1.]), rel[:3,3]
    # yaw 90deg about NED z (down): quaternion qz=sin45,qw=cos45.
    # Camera forward NED +x rotates to NED +y.
    s=np.sqrt(0.5)
    c2=tartan_poses_to_c2w_opencv(np.array([[0,0,0,0,0,s,s]]))[0]
    assert np.allclose(c2[:3,:3]@np.array([0,0,1.]),[0,1,0],atol=1e-9)
    # depth decode roundtrip
    d=np.array([[1.5,20.0],[0.25,100.0]],dtype='<f4')
    rgba=d.view(np.uint8).reshape(2,2,4)
    assert np.allclose(decode_depth_rgba(rgba),d)
    print("tartan.py tests PASS")

if __name__=="__main__":
    _tests()
