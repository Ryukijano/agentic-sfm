"""Scale-only head, real+fake mix. Declared before results:
- Same MLP trunk (hidden 128) as Rung 1, scale output only.
- Train sequences: ARKitScenes train rooms (72) + TartanAir train
  envs (38), equal weight per sequence. 400 epochs, lr 2e-3,
  AdamW wd 1e-4, cosine, seeds 0/1/2, seed 0 primary.
- Check split reported only, never used for selection (fixed epochs).
- Fake-only comparison: Rung 1 seed0 checkpoint applied unchanged.
Gate: median corrected scale error on ARKit final-test rooms falls
>=30% vs fake-only; TartanAir held-out median not >10% worse than
fake-only. Chess dev reported, never trained on."""
import glob, json, os, sys
import numpy as np
ROOT="/projects/u6xn/autoregressive-3d"
sys.path.insert(0,ROOT)
import torch, torch.nn as nn
from metrics import evaluate

TARTAN_TRAIN=["ArchVizTinyHouseDay","AmericanDiner","Hospital","Office","OldTownSummer","ModularNeighborhood"]
TARTAN_TEST=["AbandonedSchool","HongKong"]

def load(featdir,pattern,split_fn):
    seqs=[]
    for p in sorted(glob.glob(f"{featdir}/{pattern}")):
        tag=os.path.basename(p).replace("_features.npz","")
        split=split_fn(tag)
        if split is None: continue
        z=np.load(p); base=evaluate(z["pred"],z["gt"],z["uncertainty"])
        seqs.append({"tag":tag,"split":split,"features":z["features"].astype(np.float32),
          "pred":z["pred"],"gt":z["gt"],"baseline":base,
          "log_scale_target":float(np.log(base["sim3_scale"]))})
    return seqs

def tartan_split(tag):
    if tag.startswith("chess"): return "chess_dev"
    env=tag[:tag.rfind("_")]
    if env in TARTAN_TRAIN: return "tartan_train"
    if env in TARTAN_TEST: return "tartan_test"
    return None  # CountryHouse val not used here
def arkit_split(tag):
    for s in ["train","check","final_test"]:
        if tag.startswith(f"arkit_{s}_"): return f"arkit_{s}"
    return None

class ScaleHead(nn.Module):
    def __init__(self,d,hidden=128):
        super().__init__()
        self.trunk=nn.Sequential(nn.Linear(d,hidden),nn.GELU(),nn.Linear(hidden,hidden),nn.GELU())
        self.scale=nn.Linear(hidden,1)
        nn.init.zeros_(self.scale.weight); nn.init.zeros_(self.scale.bias)
    def forward(self,x): return self.scale(self.trunk(x)).squeeze(-1)

class Rung1Heads(nn.Module):
    def __init__(self,d,hidden=128):
        super().__init__()
        self.trunk=nn.Sequential(nn.Linear(d,hidden),nn.GELU(),nn.Linear(hidden,hidden),nn.GELU())
        self.scale=nn.Linear(hidden,1); self.unc=nn.Linear(hidden,1)
    def forward(self,x):
        h=self.trunk(x); return self.scale(h).squeeze(-1),self.unc(h).squeeze(-1)

def predict_factor(model,seq,mu,sd,device,fake_only=False):
    x=torch.tensor((seq["features"]-mu)/sd,device=device)
    with torch.no_grad():
        out=model(x); ls=out[0] if fake_only else out
    return float(np.exp(ls.cpu().numpy().mean()))

def row(seq,factor):
    corrected=seq["pred"].copy(); corrected[:,:3,3]*=factor
    corr=evaluate(corrected,seq["gt"])
    return {"tag":seq["tag"],"split":seq["split"],"frames":int(len(seq["features"])),
      "baseline_scale_err":seq["baseline"]["scale_err"],
      "baseline_sim3_scale":seq["baseline"]["sim3_scale"],
      "baseline_ate":seq["baseline"]["ate_rmse"],
      "pred_scale_factor":factor,
      "true_scale_factor":float(np.exp(seq["log_scale_target"])),
      "corrected_scale_err":corr["scale_err"],"corrected_ate":corr["ate_rmse"]}

def med(rows,split,key="corrected_scale_err"):
    v=[r[key] for r in rows if r["split"]==split]
    return float(np.median(v)) if v else None

def main():
    outdir=f"{ROOT}/results/scale_real"; os.makedirs(outdir,exist_ok=True)
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seqs=load(f"{ROOT}/results/scale_real/features","arkit_*_features.npz",arkit_split)
    seqs+=load(f"{ROOT}/results/rung1/features","*_features.npz",tartan_split)
    from collections import Counter
    print("sequences",Counter(s["split"] for s in seqs),flush=True)
    # fake-only Rung1 seed0
    ck=torch.load(f"{ROOT}/results/rung1/seed0/heads_checkpoint.pt",map_location=device,weights_only=False)
    fake=Rung1Heads(ck["feature_dim"]).to(device); fake.load_state_dict(ck["state_dict"]); fake.eval()
    fake_rows=[row(s,predict_factor(fake,s,ck["mu"],ck["sd"],device,fake_only=True)) for s in seqs]
    fake_summary={sp:{"n":sum(r["split"]==sp for r in fake_rows),
      "median_baseline_scale_err":med(fake_rows,sp,"baseline_scale_err"),
      "median_corrected_scale_err":med(fake_rows,sp),
      "median_corrected_ate":med(fake_rows,sp,"corrected_ate")}
      for sp in sorted(set(r["split"] for r in fake_rows))}
    print("FAKE-ONLY",json.dumps(fake_summary,indent=2),flush=True)
    train=[s for s in seqs if s["split"] in ("arkit_train","tartan_train")]
    X=np.concatenate([s["features"] for s in train]); mu,sd=X.mean(0),X.std(0)+1e-6
    all_out={"fake_only_summary":fake_summary,"fake_only_rows":fake_rows,"seeds":{}}
    for seed in [0,1,2]:
        torch.manual_seed(seed); np.random.seed(seed); rng=np.random.default_rng(seed)
        model=ScaleHead(X.shape[1]).to(device)
        opt=torch.optim.AdamW(model.parameters(),lr=2e-3,weight_decay=1e-4)
        sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=400); hist=[]
        for ep in range(400):
            model.train(); tot=0.0
            for oi in rng.permutation(len(train)):
                s=train[oi]; x=torch.tensor((s["features"]-mu)/sd,device=device)
                ls=model(x); tgt=torch.tensor(s["log_scale_target"],device=device)
                loss=(ls.mean()-tgt)**2+0.1*((ls-tgt)**2).mean()
                opt.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),5.0); opt.step()
                tot+=float(loss)
            sched.step()
            if ep%40==0 or ep==399: hist.append({"epoch":ep,"loss":tot/len(train)})
        model.eval()
        rows=[row(s,predict_factor(model,s,mu,sd,device)) for s in seqs]
        summ={sp:{"n":sum(r["split"]==sp for r in rows),
          "median_baseline_scale_err":med(rows,sp,"baseline_scale_err"),
          "median_corrected_scale_err":med(rows,sp),
          "median_corrected_ate":med(rows,sp,"corrected_ate")}
          for sp in sorted(set(r["split"] for r in rows))}
        torch.save({"state_dict":model.state_dict(),"mu":mu,"sd":sd,"seed":seed},
                   f"{outdir}/scale_head_seed{seed}.pt")
        all_out["seeds"][str(seed)]={"history":hist,"summary":summ,"rows":rows}
        print(f"SEED {seed}",json.dumps(summ,indent=2),flush=True)
    s0=all_out["seeds"]["0"]["summary"]
    real_fake=fake_summary["arkit_final_test"]["median_corrected_scale_err"]
    real_new=s0["arkit_final_test"]["median_corrected_scale_err"]
    fake_test_fake=fake_summary["tartan_test"]["median_corrected_scale_err"]
    fake_test_new=s0["tartan_test"]["median_corrected_scale_err"]
    gate={"real_final_test_fake_only_median_scale_err":real_fake,
      "real_final_test_new_median_scale_err":real_new,
      "real_fall_frac":float((real_fake-real_new)/real_fake),
      "real_pass":bool((real_fake-real_new)/real_fake>=0.30),
      "tartan_test_fake_only_median_scale_err":fake_test_fake,
      "tartan_test_new_median_scale_err":fake_test_new,
      "tartan_change_frac":float((fake_test_new-fake_test_fake)/fake_test_fake),
      "tartan_pass":bool(fake_test_new<=1.10*fake_test_fake),
      "chess_dev_fake_only":fake_summary.get("chess_dev"),
      "chess_dev_new":s0.get("chess_dev")}
    gate["pass_all"]=bool(gate["real_pass"] and gate["tartan_pass"])
    all_out["gate_seed0"]=gate
    json.dump(all_out,open(f"{outdir}/train_result.json","w"),indent=2)
    print("GATE",json.dumps(gate,indent=2),flush=True)
if __name__=="__main__": main()
