"""Download named TartanAir V2 subset (HF theairlabcmu/tartanair2),
image_lcam_front + depth_lcam_front Data_easy only, verify LFS sha256,
selectively extract predeclared trajectories/frames, write manifest.
Selection declared before seeing results: first N trajectories sorted
per env, frames stride 5 cap 200. Archives kept; extracted subset small.
"""
import argparse, hashlib, json, os, re, sys, threading, urllib.request, zipfile
from concurrent.futures import ThreadPoolExecutor

ROOT="/projects/u6xn/autoregressive-3d"
DATA=f"{ROOT}/data_tartanair"
ENVS={"ArchVizTinyHouseDay":"train","AmericanDiner":"train","Hospital":"train",
 "Office":"train","OldTownSummer":"train","ModularNeighborhood":"train",
 "CountryHouse":"val","AbandonedSchool":"test","HongKong":"test"}
N_TRAJ={"train":8,"val":6,"test":8}
STRIDE,CAP=1,200  # TartanAir trajectories are 100-500 frames; stride1 cap200 (declared pre-result, probe crashed before any metric)
CAP_BYTES=150_000_000_000

def sha256(p):
    h=hashlib.sha256()
    with open(p,"rb") as f:
        while True:
            d=f.read(1<<22)
            if not d: break
            h.update(d)
    return h.hexdigest()

def api_files():
    req=urllib.request.Request(
      "https://huggingface.co/api/datasets/theairlabcmu/tartanair2?blobs=true",
      headers={"User-Agent":"Mozilla/5.0"})
    d=json.load(urllib.request.urlopen(req,timeout=60))
    return {s["rfilename"]:s for s in d["siblings"]}, d.get("cardData",{})

def download_one(rel, meta):
    dest=os.path.join(DATA,"archives",rel)
    os.makedirs(os.path.dirname(dest),exist_ok=True)
    want=meta["size"]; want_sha=meta.get("lfs",{}).get("sha256")
    if os.path.exists(dest) and os.path.getsize(dest)==want:
        got=sha256(dest)
        if got==want_sha:
            print("skip verified",rel,flush=True); return dest,got
        print("sha mismatch, redownload",rel,flush=True)
    url=f"https://huggingface.co/datasets/theairlabcmu/tartanair2/resolve/main/{rel}"
    # parallel range download, 8 parts
    nparts=8 if want>200_000_000 else 1
    bounds=[(want*i//nparts, want*(i+1)//nparts-1) for i in range(nparts)]
    tmp=dest+".part"
    with open(tmp,"wb") as f: f.truncate(want)
    lock=threading.Lock()
    def part(b):
        lo,hi=b
        for attempt in range(5):
            try:
                req=urllib.request.Request(url,headers={
                    "User-Agent":"Mozilla/5.0","Range":f"bytes={lo}-{hi}"})
                with urllib.request.urlopen(req,timeout=120) as r:
                    data=r.read()
                if len(data)!=hi-lo+1:
                    raise IOError(f"short read {len(data)} != {hi-lo+1}")
                with lock:
                    with open(tmp,"r+b") as f:
                        f.seek(lo); f.write(data)
                return
            except Exception as e:
                print("retry",rel,b,attempt,e,flush=True)
                if attempt==4: raise
    with ThreadPoolExecutor(max_workers=nparts) as ex:
        list(ex.map(part,bounds))
    os.replace(tmp,dest)
    got=sha256(dest)
    assert got==want_sha, f"sha256 mismatch {rel}: {got} != {want_sha}"
    print("downloaded+verified",rel,want,flush=True)
    return dest,got

def extract_env(env, split):
    """Selectively extract first N trajectories, stride/cap frames."""
    info={"env":env,"split":split,"trajectories":{}}
    zips={}
    for mod in ["image_lcam_front","depth_lcam_front"]:
        zp=os.path.join(DATA,"archives",env,"Data_easy",f"{mod}.zip")
        zips[mod]=zipfile.ZipFile(zp)
    names=zips["image_lcam_front"].namelist()
    # discover trajectories: any path component P### 
    trajs=sorted({m.group(1) for n in names for m in [re.search(r"(P\d{3})/",n)] if m})
    info["archive_trajectories"]=trajs
    info["archive_image_files"]=len(names)
    chosen=trajs[:N_TRAJ[split]]
    info["chosen_trajectories"]=chosen
    for traj in chosen:
        img=sorted([n for n in names if f"{traj}/" in n and n.endswith(".png")])
        dep_names=zips["depth_lcam_front"].namelist()
        dep=sorted([n for n in dep_names if f"{traj}/" in n and n.endswith(".png")])
        pose=[n for n in names if f"{traj}/" in n and "pose" in n.lower()]
        dep_pose=[n for n in dep_names if f"{traj}/" in n and "pose" in n.lower()]
        sel_img=img[::STRIDE][:CAP]; sel_dep=dep[::STRIDE][:CAP]
        outdir=os.path.join(DATA,env,"Data_easy",traj)
        os.makedirs(os.path.join(outdir,"image_lcam_front"),exist_ok=True)
        os.makedirs(os.path.join(outdir,"depth_lcam_front"),exist_ok=True)
        for n in sel_img:
            dst=os.path.join(outdir,"image_lcam_front",os.path.basename(n))
            if not os.path.exists(dst):
                open(dst,"wb").write(zips["image_lcam_front"].read(n))
        for n in sel_dep:
            dst=os.path.join(outdir,"depth_lcam_front",os.path.basename(n))
            if not os.path.exists(dst):
                open(dst,"wb").write(zips["depth_lcam_front"].read(n))
        pose_files=[]
        for z,n in [(zips["image_lcam_front"],p) for p in pose]+[(zips["depth_lcam_front"],p) for p in dep_pose]:
            dst=os.path.join(outdir,os.path.basename(n))
            if not os.path.exists(dst): open(dst,"wb").write(z.read(n))
            pose_files.append(os.path.basename(n))
        info["trajectories"][traj]={
            "archive_image_frames":len(img),"archive_depth_frames":len(dep),
            "extracted_frames":len(sel_img),
            "first_frame":os.path.basename(sel_img[0]) if sel_img else None,
            "last_frame":os.path.basename(sel_img[-1]) if sel_img else None,
            "pose_files":pose_files,
            "sample_image_path":img[0] if img else None,
            "sample_depth_path":dep[0] if dep else None}
        print("extracted",env,traj,len(sel_img),"of",len(img),"pose",pose_files,flush=True)
    return info

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--envs",required=True,help="comma list")
    ap.add_argument("--manifest",required=True)
    a=ap.parse_args()
    envs=a.envs.split(",")
    files,card=api_files()
    wanted=[]
    for env in envs:
        for mod in ["image_lcam_front","depth_lcam_front"]:
            rel=f"{env}/Data_easy/{mod}.zip"
            assert rel in files, rel
            wanted.append((rel,files[rel]))
    total=sum(m["size"] for _,m in wanted)
    print(f"subset archives total {total/1e9:.2f} GB cap 150 GB",flush=True)
    assert total<=CAP_BYTES
    archives=[]
    with ThreadPoolExecutor(max_workers=4) as ex:
        futs=[ex.submit(download_one,rel,meta) for rel,meta in wanted]
        for (rel,meta),f in zip(wanted,futs):
            dest,got=f.result()
            archives.append({"path":rel,"bytes":meta["size"],"sha256":got,
                             "lfs_sha256":meta.get("lfs",{}).get("sha256")})
    man={"dataset":"TartanAir V2","source":"huggingface.co/datasets/theairlabcmu/tartanair2",
      "licence_scope_note":"scope recorded CC BY 4.0; HF cardData license field read at download time below; attribution to AirLab/CMU retained either way",
      "hf_card_data":card,"difficulty":"Data_easy","camera":"lcam_front",
      "modalities":["image","depth","pose (inside archives)"],
      "intrinsics":{"fx":320,"fy":320,"cx":320,"cy":320,"width":640,"height":640},
      "pose_convention":"tx ty tz qx qy qz qw camera-to-world NED camera axes (x fwd,y right,z down); converted in tartan.py",
      "depth":"float32 metric z-depth metres, RGBA uint8 PNG little-endian bytes; sky/invalid huge or NaN, valid mask 0.05<d<200",
      "selection":"first N trajectories sorted per env (train 8,val 6,test 8), TartanAir frames stride 1 cap 200, declared before results",
      "archives":archives,"archive_total_bytes":total,"envs":{}}
    for env in envs:
        man["envs"][env]=extract_env(env,ENVS[env])
    os.makedirs(os.path.dirname(a.manifest),exist_ok=True)
    json.dump(man,open(a.manifest,"w"),indent=2)
    print("MANIFEST",a.manifest,flush=True)

if __name__=="__main__":
    main()
