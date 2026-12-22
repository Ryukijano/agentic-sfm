"""Frozen LingBot-Map v1 feature extraction for Rung 1 heads.
Per frame features from backbone outputs only (no GT): predicted depth
log-quantiles, depth_conf stats, pose_enc, log translation increment,
frame fraction. Saves pred/gt c2w, baseline uncertainty, GT depth stats.
Backbone frozen, inference only.
"""
import argparse, glob, json, os, sys, time
import numpy as np
ROOT="/projects/u6xn/autoregressive-3d"
sys.path.insert(0,ROOT); sys.path.insert(0,f"{ROOT}/lingbot-map"); sys.path.insert(0,f"{ROOT}/rung1")
import torch
import demo as lbdemo
from lingbot_map.utils.pose_enc import pose_encoding_to_extri_intri
from metrics import evaluate, per_frame_uncertainty
from tartan import tartan_poses_to_c2w_opencv, decode_depth_rgba, depth_stats

ap=argparse.ArgumentParser()
ap.add_argument("--items",required=True,help="comma list env:traj or chess:seq-01")
ap.add_argument("--outdir",required=True)
a=ap.parse_args()
os.makedirs(a.outdir,exist_ok=True)

args=argparse.Namespace(mode="streaming",image_size=518,patch_size=14,
  enable_3d_rope=True,max_frame_num=1024,kv_cache_sliding_window=64,
  num_scale_frames=8,use_sdpa=True,camera_num_iterations=4,
  model_path=f"{ROOT}/weights/lingbot-map.pt",keyframe_interval=1)
device=torch.device("cuda")
model=lbdemo.load_model(args,device)
for p in model.parameters(): p.requires_grad_(False)
dtype=torch.bfloat16
model.aggregator=model.aggregator.to(dtype=dtype)
n_params=sum(p.numel() for p in model.parameters())
print("backbone params",n_params,"trainable",sum(p.numel() for p in model.parameters() if p.requires_grad),flush=True)

def load_item(item):
    env,traj=item.split(":")
    if env=="chess":
        color=sorted(glob.glob(f"{ROOT}/data/chess/{traj}/*.color.png"))[::5][:200]
        gt=np.array([np.loadtxt(p.replace(".color.png",".pose.txt")) for p in color])
        return env,traj,color,gt,[None]*len(color)
    base=f"{ROOT}/data_tartanair/{env}/Data_easy/{traj}"
    color=sorted(glob.glob(f"{base}/image_lcam_front/*.png"))
    depth=sorted(glob.glob(f"{base}/depth_lcam_front/*.png"))
    pose_files=sorted(glob.glob(f"{base}/pose*.txt"))
    assert pose_files, f"no pose file in {base}: {os.listdir(base)}"
    # prefer lcam_front pose
    pf=[p for p in pose_files if "lcam_front" in p] or pose_files
    poses=np.loadtxt(pf[0])
    # frame indices from filenames
    def idx(p):
        import re; return int(re.search(r"(\d+)",os.path.basename(p)).group(1))
    idxs=[idx(p) for p in color]
    assert max(idxs)<len(poses), (max(idxs),len(poses),pf[0])
    gt=tartan_poses_to_c2w_opencv(poses[idxs])
    return env,traj,color,gt,depth

def gt_depth_stats(depth_paths):
    out=[]
    try:
        import cv2
        for p in depth_paths:
            if p is None: out.append([np.nan]*3); continue
            arr=cv2.imread(p,cv2.IMREAD_UNCHANGED)
            out.append(depth_stats(decode_depth_rgba(arr)))
    except Exception as e:
        print("gt depth stats failed",e,flush=True)
        out=[[np.nan]*3]*len(depth_paths)
    return np.array(out,float)

for item in a.items.split(","):
    env,traj,color,gt,depth_paths=load_item(item)
    tag=f"{env}_{traj}"
    outp=f"{a.outdir}/{tag}_features.npz"
    if os.path.exists(outp):
        print("skip done",tag,flush=True); continue
    sel=f"{ROOT}/data_tartanair/sel_{tag}"
    os.makedirs(sel,exist_ok=True)
    for f in glob.glob(f"{sel}/*"): os.remove(f)
    for i,p in enumerate(color): os.symlink(os.path.abspath(p),f"{sel}/{i:06d}.png")
    images,_,_=lbdemo.load_images(image_folder=sel,stride=1)
    images=images.to(device)
    t0=time.time()
    with torch.no_grad(),torch.amp.autocast("cuda",dtype=dtype):
        pred=model.inference_streaming(images,num_scale_frames=8,
          keyframe_interval=1,output_device=torch.device("cpu"))
    torch.cuda.synchronize(); elapsed=time.time()-t0
    pose_enc=pred["pose_enc"].detach().cpu().numpy()
    if pose_enc.ndim==3: pose_enc=pose_enc[0]
    extri,_=pose_encoding_to_extri_intri(
        torch.from_numpy(pose_enc).unsqueeze(0),images.shape[-2:])
    extri=extri.detach().cpu().numpy()
    if extri.ndim==4: extri=extri[0]
    c2w=np.tile(np.eye(4),(len(extri),1,1)); c2w[:,:3,:4]=extri
    unc=per_frame_uncertainty(pred["depth_conf"].detach().cpu().numpy(),len(extri))
    def frame_axis(arr,n):
        arr=np.asarray(arr)
        print("tensor shape",arr.shape,"n",n,flush=True)
        # drop leading batch 1 and trailing channel 1, frame axis must remain
        while arr.ndim>3 and arr.shape[0]==1: arr=arr[0]
        while arr.ndim>3 and arr.shape[-1]==1: arr=arr[...,0]
        assert arr.ndim==3 and arr.shape[0]==n, arr.shape
        return arr
    depth=frame_axis(pred["depth"].detach().cpu().numpy(),len(extri))
    conf=frame_axis(pred["depth_conf"].detach().cpu().numpy(),len(extri))
    feats=[]
    centres=c2w[:,:3,3]
    inc=np.zeros(len(c2w)); inc[1:]=np.linalg.norm(np.diff(centres,axis=0),axis=1)
    for i in range(len(c2w)):
        d=depth[i].ravel(); d=d[np.isfinite(d)&(d>1e-6)]
        dq=np.quantile(d,[0.1,0.25,0.5,0.75,0.9]) if len(d) else np.ones(5)
        c=conf[i].ravel(); c=c[np.isfinite(c)]
        cq=np.quantile(c,[0.1,0.5,0.9]) if len(c) else np.zeros(3)
        feats.append(np.concatenate([
            np.log(np.maximum(dq,1e-6)),
            [c.mean(),c.std()],cq,
            pose_enc[i],
            [np.log(inc[i]+1e-6), i/max(len(c2w)-1,1)]]))
    feats=np.array(feats,float)
    gds=gt_depth_stats(depth_paths)
    res=evaluate(c2w,gt,unc)
    np.savez(outp,features=feats,pred=c2w,gt=gt,uncertainty=unc,
             pose_enc=pose_enc,gt_depth_stats=gds,color=np.array(color),
             elapsed_s=elapsed)
    json.dump({"env":env,"traj":traj,"frames":len(color),"elapsed_s":elapsed,
               "feature_dim":int(feats.shape[1]),**res},
              open(f"{a.outdir}/{tag}_baseline.json","w"),indent=2)
    print(tag,"frames",len(color),"ate",round(res["ate_rmse"],4),
          "sim3_scale",round(res["sim3_scale"],4),"scale_err",round(res["scale_err"],4),
          "cal",(res.get("uncertainty") or {}).get("spearman"),
          "feat",feats.shape,flush=True)
print("EXTRACT DONE")
