"""New-signal uncertainty probe extraction. Train+val envs only.
Signals per frame: depth-warp consistency k=1,5 (median/p90 relative
depth residual + photometric), cross-window disagreement (w64/s32
windows Sim3-aligned to streaming centres: centre + log-depth-median
disagreement). No GT used in signals. Backbone frozen inference only.
"""
import argparse, glob, json, os, sys, time
import numpy as np
ROOT="/projects/u6xn/autoregressive-3d"
sys.path.insert(0,ROOT); sys.path.insert(0,f"{ROOT}/lingbot-map"); sys.path.insert(0,f"{ROOT}/rung1")
import torch
import demo as lbdemo
from lingbot_map.utils.pose_enc import pose_encoding_to_extri_intri
from stitch import umeyama, window_starts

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

def frame_axis(arr,n):
    arr=np.asarray(arr)
    while arr.ndim>3 and arr.shape[0]==1: arr=arr[0]
    while arr.ndim>3 and arr.shape[-1]==1: arr=arr[...,0]
    assert arr.ndim==3 and arr.shape[0]==n, arr.shape
    return arr

def run(color,tag):
    sel=f"{ROOT}/data_tartanair/sel_probe_{tag}"
    os.makedirs(sel,exist_ok=True)
    for f in glob.glob(f"{sel}/*"): os.remove(f)
    for i,p in enumerate(color): os.symlink(os.path.abspath(p),f"{sel}/{i:06d}.png")
    images,_,_=lbdemo.load_images(image_folder=sel,stride=1)
    images=images.to(device)
    with torch.no_grad(),torch.amp.autocast("cuda",dtype=dtype):
        pred=model.inference_streaming(images,num_scale_frames=8,
          keyframe_interval=1,output_device=torch.device("cpu"))
    pose_enc=pred["pose_enc"].detach().cpu().numpy()
    if pose_enc.ndim==3: pose_enc=pose_enc[0]
    extri,intri=pose_encoding_to_extri_intri(
        torch.from_numpy(pose_enc).unsqueeze(0),images.shape[-2:])
    extri=extri.detach().cpu().numpy(); intri=intri.detach().cpu().numpy()
    if extri.ndim==4: extri=extri[0]
    if intri.ndim==4: intri=intri[0]
    c2w=np.tile(np.eye(4),(len(extri),1,1)); c2w[:,:3,:4]=extri
    depth=frame_axis(pred["depth"].detach().cpu().numpy(),len(extri))
    return c2w,depth,intri,images.shape[-2:]

def warp_signals(c2w,depth,intri,gray):
    n,H,W=depth.shape; out=np.full((n,8),np.nan)
    # pixel grid stride 4
    ys,xs=np.mgrid[0:H:4,0:W:4]; xs=xs.ravel().astype(float); ys=ys.ravel().astype(float)
    for k,base in ((1,0),(5,4)):
        for t in range(k,n):
            s=t-k; K=intri[t]; fx,fy,cx,cy=K[0,0],K[1,1],K[0,2],K[1,2]
            d=depth[s,::4,::4].ravel().astype(float)
            ok=np.isfinite(d)&(d>1e-6)
            if ok.sum()<50: continue
            X=np.stack([(xs[ok]-cx)/fx*d[ok],(ys[ok]-cy)/fy*d[ok],d[ok]],axis=1)
            rel=np.linalg.inv(c2w[t])@c2w[s]
            Xt=X@rel[:3,:3].T+rel[:3,3]
            z=Xt[:,2]; good=z>1e-6
            if good.sum()<50: continue
            u=np.round(fx*Xt[good,0]/z[good]+cx).astype(int)
            v=np.round(fy*Xt[good,1]/z[good]+cy).astype(int)
            inside=(u>=0)&(u<W)&(v>=0)&(v<H)
            if inside.sum()<50: continue
            u,v,zz=u[inside],v[inside],z[good][inside]
            dt=depth[t,v,u].astype(float)
            ok2=np.isfinite(dt)&(dt>1e-6)
            if ok2.sum()<50: continue
            resid=np.abs(zz[ok2]-dt[ok2])/dt[ok2]
            out[t,base]=np.median(resid); out[t,base+1]=np.quantile(resid,0.9)
            gs=gray[s,::4,::4].ravel()[ok][good][inside][ok2]
            gt_=gray[t,v[ok2],u[ok2]]
            photo=np.abs(gs-gt_)
            out[t,base+2]=np.median(photo); out[t,base+3]=np.quantile(photo,0.9)
    # fill head frames with first valid (signal undefined, rank-neutral-ish)
    for j in range(8):
        col=out[:,j]; valid=np.where(np.isfinite(col))[0]
        if len(valid): col[:valid[0]]=col[valid[0]]
    return out

for item in a.items.split(","):
    env,traj=item.split(":"); tag=f"{env}_{traj}"
    outp=f"{a.outdir}/{tag}_signals.npz"
    if os.path.exists(outp): print("skip",tag,flush=True); continue
    feat=np.load(f"{ROOT}/results/rung1/features/{tag}_features.npz")
    color=[str(c) for c in feat["color"]]; n=len(color)
    t0=time.time()
    c2w,depth,intri,shape=run(color,tag)
    print(tag,"stream depth",depth.shape,"intri0",intri[0].tolist(),flush=True)
    from PIL import Image
    gray=np.stack([np.asarray(Image.open(p).convert("L").resize(
        (depth.shape[2],depth.shape[1])),dtype=float)/255.0 for p in color])
    warp=warp_signals(c2w,depth,intri,gray)
    # cross-window disagreement
    med_depth=np.array([np.median(d[np.isfinite(d)&(d>1e-6)]) for d in depth])
    centre_dis=np.zeros(n); depth_dis=np.zeros(n); cover=np.zeros(n)
    for st in window_starts(n,64,32):
        wc,wd,_,_=run(color[st:st+64],f"{tag}_w{st}")
        m=len(wc)
        scale,R,tv=umeyama(wc[:,:3,3],c2w[st:st+m,:3,3])
        aligned=scale*(R@wc[:,:3,3].T).T+tv
        centre_dis[st:st+m]+=np.linalg.norm(aligned-c2w[st:st+m,:3,3],axis=1)
        wmed=np.array([np.median(d[np.isfinite(d)&(d>1e-6)]) for d in wd])
        # remove global scale offset per window (median log ratio)
        lr=np.log(wmed)-np.log(med_depth[st:st+m])
        depth_dis[st:st+m]+=np.abs(lr-np.median(lr))
        cover[st:st+m]+=1
    centre_dis/=np.maximum(cover,1); depth_dis/=np.maximum(cover,1)
    signals=np.column_stack([warp,centre_dis,depth_dis])
    names=["warp1_depth_med","warp1_depth_p90","warp1_photo_med","warp1_photo_p90",
           "warp5_depth_med","warp5_depth_p90","warp5_photo_med","warp5_photo_p90",
           "xwin_centre_dis","xwin_depth_dis"]
    np.savez(outp,signals=signals,names=np.array(names),pred=c2w,
             uncertainty=feat["uncertainty"],gt=feat["gt"],elapsed_s=time.time()-t0)
    print(tag,"done",round(time.time()-t0,1),"s sig medians",
          np.round(np.nanmedian(signals,axis=0),4).tolist(),flush=True)
print("PROBE EXTRACT DONE")
