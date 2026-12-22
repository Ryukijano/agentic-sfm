"""Predeclared ARKitScenes subset selection (written before download).
Rule: sky_direction=Up, is_in_threedod=True, visit_id known, one scan
per visit (smallest video_id), visits sorted numerically.
Train = first 72 Training visits; check = next 18 Training visits;
final test = first 36 Validation visits. Any visit appearing in both
folds is excluded entirely. Whole-room split by visit."""
import csv, json, collections, sys
rows=list(csv.DictReader(open(sys.argv[1])))
folds_by_visit=collections.defaultdict(set)
for r in rows:
    if r['visit_id']!='NA': folds_by_visit[r['visit_id']].add(r['fold'])
spanning={v for v,f in folds_by_visit.items() if len(f)>1}
cand=[r for r in rows if r['sky_direction']=='Up' and r['is_in_threedod']=='True'
      and r['visit_id']!='NA' and r['visit_id'] not in spanning]
by_visit={}
for r in cand:
    v=r['visit_id']
    if v not in by_visit or int(r['video_id'])<int(by_visit[v]['video_id']):
        by_visit[v]=r
train_visits=sorted([v for v,r in by_visit.items() if r['fold']=='Training'],key=int)
val_visits=sorted([v for v,r in by_visit.items() if r['fold']=='Validation'],key=int)
sel={'train':[by_visit[v] for v in train_visits[:72]],
     'check':[by_visit[v] for v in train_visits[72:90]],
     'final_test':[by_visit[v] for v in val_visits[:36]]}
out={'rule':'sky Up, in threedod, one scan/visit smallest video_id, visits sorted numeric; train first72 Training, check next18, final_test first36 Validation; spanning visits excluded',
     'excluded_spanning_visits':sorted(spanning),
     'citation':'ARKitScenes: Baruch et al., "ARKitScenes - A Diverse Real-World Dataset For 3D Indoor Scene Understanding Using Mobile RGB-D Data", NeurIPS 2021 Datasets and Benchmarks. Data used under Apple licence, non-commercial research, not redistributed.',
     'splits':{k:[{'video_id':r['video_id'],'visit_id':r['visit_id'],'fold':r['fold']} for r in v] for k,v in sel.items()}}
json.dump(out,open(sys.argv[2],'w'),indent=2)
print({k:len(v) for k,v in sel.items()})
print('first train',sel['train'][0]); print('first test',sel['final_test'][0])
