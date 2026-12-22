"""Own downloader for named ARKitScenes raw subset. Assets per scan:
lowres_wide.zip, lowres_depth.zip, lowres_wide_intrinsics.zip,
lowres_wide.traj. Keeps only sparse frames (cap 200/scan, uniform
stride) to save disk; download bytes counted against 100GB cap.
Apple data stays on Isambard, never redistributed."""
import json, os, sys, time, zipfile, hashlib
import requests
BASE="https://docs-assets.developer.apple.com/ml-research/datasets/arkitscenes/v1/raw"
ROOT="/projects/u6xn/autoregressive-3d/data_arkit"
CAP=100e9
sel=json.load(open(f"{ROOT}/selection.json"))
items=[]
for split,rows in sel['splits'].items():
    for r in rows: items.append((split,r))
start=int(sys.argv[1]) if len(sys.argv)>1 else 0
end=int(sys.argv[2]) if len(sys.argv)>2 else len(items)
items=items[start:end]
manifest_path=f"{ROOT}/download_manifest_{start}_{end}.json"
records=[]; total=0
s=requests.Session()
for split,r in items:
    vid,fold=r['video_id'],r['fold']
    outdir=f"{ROOT}/{split}/{vid}"
    if os.path.exists(f"{outdir}/done.json"):
        rec=json.load(open(f"{outdir}/done.json")); records.append(rec); total+=rec['download_bytes']
        print("skip",split,vid,flush=True); continue
    os.makedirs(outdir,exist_ok=True)
    rec={'split':split,'video_id':vid,'visit_id':r['visit_id'],'fold':fold,'assets':{},'download_bytes':0}
    for asset in ['lowres_wide.zip','lowres_depth.zip','lowres_wide_intrinsics.zip','lowres_wide.traj']:
        url=f"{BASE}/{fold}/{vid}/{asset}"
        t0=time.time(); h=hashlib.sha256(); nbytes=0
        with s.get(url,timeout=300,stream=True) as resp:
            resp.raise_for_status()
            with open(f"{outdir}/{asset}",'wb') as fh:
                for chunk in resp.iter_content(1<<20):
                    fh.write(chunk); h.update(chunk); nbytes+=len(chunk)
        rec['assets'][asset]={'bytes':nbytes,'sha256':h.hexdigest(),'seconds':round(time.time()-t0,2)}
        rec['download_bytes']+=nbytes; total+=nbytes
        if total>CAP: raise SystemExit(f"DOWNLOAD CAP EXCEEDED {total}")
    # sparse extraction cap 200 frames, uniform stride over sorted names
    with zipfile.ZipFile(f"{outdir}/lowres_wide.zip") as z:
        names=sorted(n for n in z.namelist() if n.lower().endswith('.png'))
    stride=max(1,(len(names)+199)//200)
    keep=names[::stride][:200]
    rec['frames_total']=len(names); rec['stride']=stride; rec['frames_kept']=len(keep)
    rec['kept_names']=[os.path.basename(n) for n in keep]
    for asset,sub in [('lowres_wide.zip','lowres_wide'),('lowres_depth.zip','lowres_depth'),
                      ('lowres_wide_intrinsics.zip','lowres_wide_intrinsics')]:
        os.makedirs(f"{outdir}/{sub}",exist_ok=True)
        with zipfile.ZipFile(f"{outdir}/{asset}") as z:
            allnames={os.path.basename(n):n for n in z.namelist() if not n.endswith('/')}
            for name in rec['kept_names']:
                stem=name.rsplit('.',1)[0]
                cands=[b for b in allnames if b.rsplit('.',1)[0]==stem]
                for b in cands:
                    open(f"{outdir}/{sub}/{b}",'wb').write(z.read(allnames[b]))
        os.remove(f"{outdir}/{asset}")
    json.dump(rec,open(f"{outdir}/done.json",'w'),indent=2)
    records.append(rec)
    print(split,vid,"MB",round(rec['download_bytes']/1e6,1),"frames",rec['frames_total'],"kept",rec['frames_kept'],"cumGB",round(total/1e9,2),flush=True)
json.dump({'records':records,'total_download_bytes':total},open(manifest_path,'w'),indent=2)
print("DONE total GB",total/1e9)
