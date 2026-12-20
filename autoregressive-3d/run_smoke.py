import argparse, glob, json, os, sys, time
import numpy as np
ROOT = "/projects/u6xn/autoregressive-3d"
sys.path.insert(0, ROOT); sys.path.insert(0, f"{ROOT}/lingbot-map")
import torch
import demo as lbdemo
from lingbot_map.utils.pose_enc import pose_encoding_to_extri_intri
from metrics import evaluate, per_frame_uncertainty

STRIDE, CAP = 5, 200
seq = f"{ROOT}/data/chess/seq-01"
color = sorted(glob.glob(f"{seq}/*.color.png"))[::STRIDE][:CAP]
gt = []
for p in color:
    gt.append(np.loadtxt(p.replace(".color.png", ".pose.txt")))
gt = np.array(gt)
print(f"frames={len(color)} gt={gt.shape}", flush=True)

# stage selected frames in a temp folder for demo loader (symlinks)
sel = f"{ROOT}/data/chess/seq01_sel"
os.makedirs(sel, exist_ok=True)
for f in glob.glob(f"{sel}/*"): os.remove(f)
for i, p in enumerate(color):
    os.symlink(p, f"{sel}/{i:06d}.png")

args = argparse.Namespace(mode="streaming", image_size=518, patch_size=14,
    enable_3d_rope=True, max_frame_num=1024, kv_cache_sliding_window=64,
    num_scale_frames=8, use_sdpa=True, camera_num_iterations=4,
    model_path=f"{ROOT}/weights/lingbot-map.pt", keyframe_interval=1)
device = torch.device("cuda")
print("gpu", torch.cuda.get_device_name(0), flush=True)
images, paths, _ = lbdemo.load_images(image_folder=sel, stride=1)
model = lbdemo.load_model(args, device)
dtype = torch.bfloat16
model.aggregator = model.aggregator.to(dtype=dtype)
images = images.to(device)
torch.cuda.reset_peak_memory_stats()
t0 = time.time()
with torch.no_grad(), torch.amp.autocast("cuda", dtype=dtype):
    pred = model.inference_streaming(images, num_scale_frames=8,
        keyframe_interval=1, output_device=torch.device("cpu"))
torch.cuda.synchronize()
elapsed = time.time() - t0
peak = torch.cuda.max_memory_allocated() / 1e9
print("pred keys", list(pred.keys()), flush=True)
pose_enc = pred["pose_enc"]
print("pose_enc shape", tuple(pose_enc.shape), flush=True)
if pose_enc.dim() == 2: pose_enc = pose_enc.unsqueeze(0)
extri, intri = pose_encoding_to_extri_intri(pose_enc, images.shape[-2:])
extri = extri.detach().cpu().numpy()
print("extri shape", extri.shape, flush=True)
if extri.ndim == 4: extri = extri[0]
# extri here is c2w 3x4 per demo.postprocess comment (it inverts to w2c)
pred_c2w = np.tile(np.eye(4), (len(extri), 1, 1)); pred_c2w[:, :3, :4] = extri
unc = None
unc_status = "missing: model emitted no depth_conf"
depth_conf_shape = None
if "depth_conf" in pred:
    dc = pred["depth_conf"].detach().cpu().numpy()
    depth_conf_shape = list(dc.shape)
    # Raises on an unrecognised shape rather than silently dropping the
    # uncertainty kill criterion, as happened in the 19 Dec smoke.
    unc = per_frame_uncertainty(dc, len(extri))
    unc_status = "ok: -mean(depth_conf) per frame"
print("depth_conf", depth_conf_shape, unc_status, flush=True)
res = evaluate(pred_c2w, gt, unc)
res["uncertainty_status"] = unc_status
res["depth_conf_shape"] = depth_conf_shape
out = {"dataset": "7Scenes chess seq-01", "stride": STRIDE, "cap": CAP,
  "frames": int(len(color)), "checkpoint": "robbyant/lingbot-map lingbot-map.pt",
  "code_commit": "238d9d73725a60b38de36b305494a8464f73dbb6",
  "backend": "sdpa", "intrinsics_assumed": {"fx": 525, "fy": 525, "cx": 320, "cy": 240,
    "note": "7-Scenes standard; model predicts own intrinsics, GT scoring pose-only"},
  "pred_intrinsic_mean": np.asarray(intri.detach().cpu()).reshape(-1,3,3).mean(0).tolist() if intri is not None else None,
  "inference_s": elapsed, "latency_ms_per_frame": elapsed/len(color)*1000,
  "peak_gpu_mem_gb": peak, "gpu": torch.cuda.get_device_name(0), **res}
os.makedirs(f"{ROOT}/results", exist_ok=True)
with open(f"{ROOT}/results/smoke_7scenes_chess_seq01.json", "w") as f:
    json.dump(out, f, indent=2)
np.savez(f"{ROOT}/results/smoke_poses.npz", pred=pred_c2w, gt=gt,
         uncertainty=unc if unc is not None else np.array([]))
print(json.dumps(out, indent=2))
