"""LOEO gate analysis for new-signal uncertainty probe.
Configs predeclared: each new signal alone, depth_conf+each (rank mean),
all signals+depth_conf ridge alpha in {10,100,1000}, rank-mean all.
Selection by LOEO macro median Spearman over 6 train envs.
Gate: selected LOEO >= 0.178+0.10 AND CountryHouse val >= 0.252.
Test envs are never read here.
"""
import glob, json, os, sys
import numpy as np
sys.path.insert(0, os.path.expanduser('~/workspace/autoregressive-3d'))
from metrics import align_poses, uncertainty_calibration
TRAIN=["ArchVizTinyHouseDay","AmericanDiner","Hospital","Office","OldTownSummer","ModularNeighborhood"]
SIGDIR=sys.argv[1] if len(sys.argv)>1 else os.path.expanduser('~/workspace/autoregressive-3d/results/uncertainty_probe')
seqs=[]
for p in sorted(glob.glob(f'{SIGDIR}/*_signals.npz')):
    tag=os.path.basename(p).replace('_signals.npz','')
    env=tag[:tag.rfind('_')]
    assert env in TRAIN+["CountryHouse"], f"test leakage: {tag}"
    z=np.load(p)
    aligned,_=align_poses(z['pred'],z['gt'])
    err=np.linalg.norm(aligned[:,:3,3]-z['gt'][:,:3,3],axis=1)
    seqs.append(dict(tag=tag,env=env,sig=z['signals'],names=[str(x) for x in z['names']],
                     unc=z['uncertainty'],err=err))
names=seqs[0]['names']; print(len(seqs),'seqs',names)

def ranks(x):
    order=np.argsort(np.argsort(x)); return order/(len(x)-1+1e-9)
def spear(score,err): return uncertainty_calibration(score,err)['spearman']
def target(s):
    le=np.log(s['err']+1e-4); return (le-le.mean())/(le.std()+1e-9)
def ridge_fit(X,y,alpha):
    mu,sd=X.mean(0),X.std(0)+1e-9; Xs=(X-mu)/sd; ym=y.mean()
    w=np.linalg.solve(Xs.T@Xs+alpha*np.eye(X.shape[1]),Xs.T@(y-ym))
    return mu,sd,ym,w
def ridge_pred(m,X): mu,sd,ym,w=m; return ym+((X-mu)/sd)@w
def feats(s):  # log signals + depth_conf, all higher=more uncertain
    return np.nan_to_num(np.column_stack([np.log(np.maximum(s['sig'],1e-9)),s['unc']]),nan=-20.0,posinf=20.0,neginf=-20.0)

configs={}
for j,nm in enumerate(names):
    configs[f'sig:{nm}']=lambda s,j=j: s['sig'][:,j]
    configs[f'conf+{nm}']=lambda s,j=j: ranks(s['unc'])+ranks(s['sig'][:,j])
configs['rankmean_all']=lambda s: ranks(s['unc'])+sum(ranks(s['sig'][:,j]) for j in range(len(names)))
for alpha in (10,100,1000):
    configs[f'ridge_all_a{alpha}']=('ridge',alpha)

def eval_config(cfg,held=None):
    """LOEO per-env medians if held None per fold; else train all TRAIN, eval env=held."""
    kind=configs[cfg]
    if held is None:
        per={}
        for h in TRAIN:
            tr=[s for s in seqs if s['env'] in TRAIN and s['env']!=h]
            te=[s for s in seqs if s['env']==h]
            if isinstance(kind,tuple):
                m=ridge_fit(np.concatenate([feats(s) for s in tr]),
                            np.concatenate([target(s) for s in tr]),kind[1])
                sp=[spear(ridge_pred(m,feats(s)),s['err']) for s in te]
            else:
                sp=[spear(kind(s),s['err']) for s in te]
            per[h]=float(np.median(sp))
        return float(np.median(list(per.values()))),per
    tr=[s for s in seqs if s['env'] in TRAIN]; te=[s for s in seqs if s['env']==held]
    if isinstance(kind,tuple):
        m=ridge_fit(np.concatenate([feats(s) for s in tr]),
                    np.concatenate([target(s) for s in tr]),kind[1])
        sp=[spear(ridge_pred(m,feats(s)),s['err']) for s in te]
    else:
        sp=[spear(kind(s),s['err']) for s in te]
    return float(np.median(sp)),{s['tag']:float(x) for s,x in zip(te,sp)}

base_loeo,_=eval_config('sig:'+names[0])  # placeholder replaced below
# baseline depth_conf directly
base_per={h:float(np.median([spear(s['unc'],s['err']) for s in seqs if s['env']==h])) for h in TRAIN}
base_loeo=float(np.median(list(base_per.values())))
base_val=float(np.median([spear(s['unc'],s['err']) for s in seqs if s['env']=='CountryHouse']))
results={}
for cfg in configs:
    loeo,per=eval_config(cfg)
    val,_=eval_config(cfg,held='CountryHouse')
    results[cfg]=dict(loeo_macro_median=loeo,per_env=per,val_countryhouse=val)
    print(f"{cfg:32s} LOEO {loeo:.3f}  val {val:.3f}")
sel=max(results,key=lambda c:results[c]['loeo_macro_median'])
gate_loeo=results[sel]['loeo_macro_median']>=0.178+0.10
gate_val=results[sel]['val_countryhouse']>=0.252
out=dict(baseline_depth_conf=dict(loeo_macro_median=base_loeo,per_env=base_per,val=base_val,
                                  scope_baselines=dict(loeo=0.178,val=0.252)),
         configs=results,selected=sel,
         gate=dict(loeo_threshold=0.278,loeo_pass=bool(gate_loeo),
                   val_threshold=0.252,val_pass=bool(gate_val),
                   overall_pass=bool(gate_loeo and gate_val)),
         test_touched=False,signal_names=names,n_seqs=len(seqs))
json.dump(out,open(os.path.join(SIGDIR,'gate_result.json'),'w'),indent=2)
print('BASELINE loeo',round(base_loeo,3),'val',round(base_val,3))
print('SELECTED',sel,results[sel])
print('GATE',out['gate'])
