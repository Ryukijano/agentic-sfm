"""Frozen LingBot-Map v1 features for ARKitScenes real scans.
Same 21-dim features as rung1/extract_features.py. GT pose from
lowres_wide.traj (timestamp, axis-angle, translation metres),
nearest timestamp within 0.06 s. Raw traj rows saved so pose
convention variants can be checked without re-running the model.
Convention verified on train scan 40966448 (ATE 1.67 wrong way vs
0.123 correct): traj rows are world-to-camera extrinsic R,t, so
c2w centre = -R^T t, c2w rotation = R^T."""
import argparse, glob, json, os, re, sys, time
import numpy as np
ROOT="/projects/u6xn/autoregressive-3d"
sys.path.insert(0,ROOT); sys.path.insert(0,f"{ROOT}/lingbot-map"); sys.path.insert(0,f"{ROOT}/rung1")
import torch
import demo as lbdemo
from lingbot_map.utils.pose_enc import pose_encoding_to_extri_intri
from metrics import evaluate, per_frame_uncertainty

def rodrigues(aa):
    theta=np.linalg.norm(aa,axis=1,keepdims=True)
    k=np.where(theta>1e-12,aa/np.maximum(theta,1e-12),0)
    K=np.zeros((len(aa),3,3)); K[:,0,1]=-k[:,2]; K[:,0,2]=k[:,1]
    K[:,1,0]=k[:,2]; K[:,1,2]=-k[:,0]; K[:,2,0]=-k[:,1]; K[:,2,1]=k[:,0]
    return np.eye(3)+np.sin(theta)[:,:,None]*K+(1-np.cos(theta))[:,:,None]*(K@K)

def traj_to_c2w(rows):
    R=rodrigues(rows[:,1:4]); t=rows[:,4:7]
    c2w=np.tile(np.eye(4),(len(rows),1,1))
    c2w[:,:3,:3]=np.transpose(R,(0,2,1))
    c2w[:,:3,3]=-np.einsum('nji,nj->ni',R,t)
    return c2w

ap=argparse.ArgumentParser(); ap.add_argument("--items",required=True)
ap.add_argument("--outdir",required=True); a=ap.parse_args()
os.makedirs(a.outdir,exist_ok=True)
args=argparse.Namespace(mode="streaming",image_size=518,patch_size=14,
  enable_3d_rope=True,max_frame_num=1024,kv_cache_sliding_window=64,
  num_scale_frames=8,use_sdpa=True,camera_num_iterations=4,
  model_path=f"{ROOT}/weights/lingbot-map.pt",keyframe_interval=1)
device=torch.device("cuda"); model=lbdemo.load_model(args,device)
for p in model.parameters(): p.requires_grad_(False)
dtype=torch.bfloat16; model.aggregator=model.aggregator.to(dtype=dtype)
print("backbone params",sum(p.numel() for p in model.parameters()),
      "trainable",sum(p.numel() for p in model.parameters() if p.requires_grad),flush=True)

for item in a.items.split(","):
    split,vid=item.split(":"); tag=f"arkit_{split}_{vid}"
    outp=f"{a.outdir}/{tag}_features.npz"
    if os.path.exists(outp): print("skip",tag,flush=True); continue
    base=f"{ROOT}/data_arkit/{split}/{vid}"
    color=sorted(glob.glob(f"{base}/lowres_wide/*.png"),
                 key=lambda p: float(re.search(r"_([0-9.]+)\.png",p).group(1)))
    traj=np.loadtxt(f"{base}/lowres_wide.traj")
    kept=[]; rows=[]
    for p in color:
        ts=float(re.search(r"_([0-9.]+)\.png",p).group(1))
        j=int(np.argmin(np.abs(traj[:,0]-ts)))
        if abs(traj[j,0]-ts)<=0.06: kept.append(p); rows.append(traj[j])
    rows=np.array(rows); gt=traj_to_c2w(rows)
    sel=f"{ROOT}/data_arkit/sel_{tag}"; os.makedirs(sel,exist_ok=True)
    for f in glob.glob(f"{sel}/*"): os.remove(f)
    for i,p in enumerate(kept): os.symlink(os.path.abspath(p),f"{sel}/{i:06d}.png")
    images,_,_=lbdemo.load_images(image_folder=sel,stride=1); images=images.to(device)
    t0=time.time()
    with torch.no_grad(),torch.amp.autocast("cuda",dtype=dtype):
        pred=model.inference_streaming(images,num_scale_frames=8,
          keyframe_interval=1,output_device=torch.device("cpu"))
    torch.cuda.synchronize(); elapsed=time.time()-t0
    pose_enc=pred["pose_enc"].detach().cpu().numpy()
    if pose_enc.ndim==3: pose_enc=pose_enc[0]
    extri,_=pose_encoding_to_extri_intri(torch.from_numpy(pose_enc).unsqueeze(0),images.shape[-2:])
    extri=extri.detach().cpu().numpy()
    if extri.ndim==4: extri=extri[0]
    c2w=np.tile(np.eye(4),(len(extri),1,1)); c2w[:,:3,:4]=extri
    unc=per_frame_uncertainty(pred["depth_conf"].detach().cpu().numpy(),len(extri))
    def frame_axis(arr,n):
        arr=np.asarray(arr)
        while arr.ndim>3 and arr.shape[0]==1: arr=arr[0]
        while arr.ndim>3 and arr.shape[-1]==1: arr=arr[...,0]
        assert arr.ndim==3 and arr.shape[0]==n, arr.shape
        return arr
    depth=frame_axis(pred["depth"].detach().cpu().numpy(),len(extri))
    conf=frame_axis(pred["depth_conf"].detach().cpu().numpy(),len(extri))
    feats=[]; centres=c2w[:,:3,3]
    inc=np.zeros(len(c2w)); inc[1:]=np.linalg.norm(np.diff(centres,axis=0),axis=1)
    for i in range(len(c2w)):
        d=depth[i].ravel(); d=d[np.isfinite(d)&(d>1e-6)]
        dq=np.quantile(d,[0.1,0.25,0.5,0.75,0.9]) if len(d) else np.ones(5)
        c=conf[i].ravel(); c=c[np.isfinite(c)]
        cq=np.quantile(c,[0.1,0.5,0.9]) if len(c) else np.zeros(3)
        feats.append(np.concatenate([np.log(np.maximum(dq,1e-6)),[c.mean(),c.std()],cq,
            pose_enc[i],[np.log(inc[i]+1e-6),i/max(len(c2w)-1,1)]]))
    # GT depth stats (mm -> m), matched by filename stem
    from PIL import Image
    gds=[]
    for p in kept:
        dp=p.replace("/lowres_wide/","/lowres_depth/")
        if os.path.exists(dp):
            arr=np.asarray(Image.open(dp),float)/1000.0
            v=arr[(arr>0.05)&(arr<15)]
            gds.append(np.quantile(v,[0.1,0.5,0.9]) if len(v) else [np.nan]*3)
        else: gds.append([np.nan]*3)
    res=evaluate(c2w,gt,unc)
    np.savez(outp,features=np.array(feats,float),pred=c2w,gt=gt,uncertainty=unc,
             pose_enc=pose_enc,gt_depth_stats=np.array(gds,float),
             traj_rows=rows,color=np.array(kept),elapsed_s=elapsed)
    json.dump({"split":split,"video_id":vid,"frames":len(kept),"elapsed_s":elapsed,
               "feature_dim":int(np.array(feats).shape[1]),**res},
              open(f"{a.outdir}/{tag}_baseline.json","w"),indent=2)
    print(tag,"frames",len(kept),"ate",round(res["ate_rmse"],4),
          "sim3_scale",round(res["sim3_scale"],4),"scale_err",round(res["scale_err"],4),flush=True)
print("EXTRACT DONE")
