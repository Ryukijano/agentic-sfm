"""Pose-graph loop solver skeleton: Gauss-Newton on SE(2) poses (x,y,theta)
with odometry + loop-closure relative-pose edges. CPU-testable; SE(3) later."""
import numpy as np

def wrap(a): return (a+np.pi)%(2*np.pi)-np.pi
def rel(p,q):
    d=q[:2]-p[:2]; c,s=np.cos(-p[2]),np.sin(-p[2])
    return np.array([c*d[0]-s*d[1], s*d[0]+c*d[1], wrap(q[2]-p[2])])

def solve(poses, edges, iters=50):
    """poses Nx3 initial; edges (i,j,measured_rel3,weight). Returns corrected poses."""
    P=np.array(poses,float); n=len(P)
    for _ in range(iters):
        H=np.zeros((3*n,3*n)); g=np.zeros(3*n)
        for i,j,m,w in edges:
            r=rel(P[i],P[j])-m; r[2]=wrap(r[2])
            # numeric jacobian (skeleton; analytic later)
            J=np.zeros((3,6)); base=np.concatenate([P[i],P[j]])
            for k in range(6):
                b=base.copy(); b[k]+=1e-6
                rr=rel(b[:3],b[3:])-m; rr[2]=wrap(rr[2]); J[:,k]=(rr-r)/1e-6
            idx=list(range(3*i,3*i+3))+list(range(3*j,3*j+3))
            H[np.ix_(idx,idx)]+=w*J.T@J; g[idx]+=w*J.T@r
        H[0:3,0:3]+=1e-6*np.eye(3)  # anchor first pose
        try: dx=np.linalg.solve(H,-g)
        except np.linalg.LinAlgError: break
        P=P+dx.reshape(n,3); P[:,2]=wrap(P[:,2])
        if np.linalg.norm(dx)<1e-9: break
    return P
