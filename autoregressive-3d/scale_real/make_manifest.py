import glob, json, os
ROOT="/projects/u6xn/autoregressive-3d"
sel=json.load(open(f"{ROOT}/data_arkit/selection.json"))
records=[]
for p in sorted(glob.glob(f"{ROOT}/data_arkit/*/*/done.json")):
    r=json.load(open(p)); r.pop('kept_names',None); records.append(r)
total=sum(r['download_bytes'] for r in records)
out={"dataset":"ARKitScenes raw, lowres_wide + lowres_depth + intrinsics + traj only",
 "licence":"Apple ARKitScenes licence, non-commercial research use; data not redistributed, not on GitHub",
 "citation":sel['citation'],"selection_rule":sel['rule'],
 "excluded_spanning_visits":sel['excluded_spanning_visits'],
 "splits":{k:[r['video_id'] for r in v] for k,v in sel['splits'].items()},
 "n_scans_downloaded":len(records),"total_download_bytes":total,
 "total_download_GB":total/1e9,"cap_GB":100,
 "frames":"sparse uniform stride, cap 200/scan, nearest traj pose within 0.06s",
 "pose_convention":"traj timestamp, axis-angle, translation m; c2w centre=translation, R=Rodrigues @ diag(1,-1,-1)",
 "records":records}
json.dump(out,open(f"{ROOT}/results/scale_real/manifest.json",'w'),indent=2)
print(len(records),"scans",round(total/1e9,2),"GB")
from collections import Counter; print(Counter(r['split'] for r in records))
