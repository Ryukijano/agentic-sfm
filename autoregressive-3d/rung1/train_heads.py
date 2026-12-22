"""Rung 1 head-only training: metric scale head + uncertainty head (MLP)
on frozen LingBot-Map v1 output features. Backbone never touched here;
features were extracted with backbone frozen (extract_features.py).

Scale target per sequence: log(sim3_scale) = log correction factor that
maps predicted centres to metric GT. Head predicts per-frame log factor;
sequence prediction = mean over frames. Corrected scale error recomputed
by applying exp(pred) to predicted centres and refitting Sim(3).
Uncertainty target: log per-frame centre error after Sim(3) alignment;
loss = regression + pairwise ranking within sequence.
Gate arithmetic exactly as scope: held-out median scale error fall >=30%
vs frozen baseline, median per-seq Spearman >=0.30 and drop <=0.05 vs
baseline, chess seq-01 dev Sim(3) ATE worsen <=5%.
"""
import argparse, glob, json, os, sys
import numpy as np
ROOT="/projects/u6xn/autoregressive-3d"
sys.path.insert(0,ROOT)
import torch, torch.nn as nn
from metrics import evaluate, align_poses, uncertainty_calibration

SPLITS={"train":["ArchVizTinyHouseDay","AmericanDiner","Hospital","Office",
                 "OldTownSummer","ModularNeighborhood"],
        "val":["CountryHouse"],"test":["AbandonedSchool","HongKong"]}

def load_seqs(featdir):
    seqs=[]
    for p in sorted(glob.glob(f"{featdir}/*_features.npz")):
        tag=os.path.basename(p).replace("_features.npz","")
        env,traj=tag.rsplit("_",1) if "_P" in tag else (tag.split("_")[0],tag.split("_",1)[1])
        # env names have no underscore; traj is P### or seq-01
        if tag.startswith("chess"): env,traj="chess","seq-01"; split="dev7"
        else:
            env=tag[:tag.rfind("_")]; traj=tag[tag.rfind("_")+1:]
            split=[k for k,v in SPLITS.items() if env in v][0]
        z=np.load(p)
        pred,gt,unc=z["pred"],z["gt"],z["uncertainty"]
        base=evaluate(pred,gt,unc)
        aligned,_=align_poses(pred,gt)
        err=np.linalg.norm(aligned[:,:3,3]-gt[:,:3,3],axis=1)
        seqs.append({"tag":tag,"env":env,"traj":traj,"split":split,
          "features":z["features"].astype(np.float32),"pred":pred,"gt":gt,
          "unc":unc,"err":err,"baseline":base,
          "log_scale_target":float(np.log(base["sim3_scale"]))})
    return seqs

class Heads(nn.Module):
    def __init__(self,d,hidden=128):
        super().__init__()
        self.trunk=nn.Sequential(nn.Linear(d,hidden),nn.GELU(),
                                 nn.Linear(hidden,hidden),nn.GELU())
        self.scale=nn.Linear(hidden,1)
        self.unc=nn.Linear(hidden,1)
        nn.init.zeros_(self.scale.weight); nn.init.zeros_(self.scale.bias)
    def forward(self,x):
        h=self.trunk(x)
        return self.scale(h).squeeze(-1), self.unc(h).squeeze(-1)

def seq_metrics(model,seq,mu,sd,device):
    x=torch.tensor((seq["features"]-mu)/sd,device=device)
    with torch.no_grad():
        ls,u=model(x)
    ls=ls.cpu().numpy(); u=u.cpu().numpy()
    factor=float(np.exp(ls.mean()))
    corrected=seq["pred"].copy(); corrected[:,:3,3]*=factor
    corr=evaluate(corrected,seq["gt"],u)
    return {"tag":seq["tag"],"env":seq["env"],"traj":seq["traj"],"split":seq["split"],
      "frames":int(len(seq["features"])),
      "baseline_scale_err":seq["baseline"]["scale_err"],
      "baseline_sim3_scale":seq["baseline"]["sim3_scale"],
      "baseline_ate":seq["baseline"]["ate_rmse"],
      "baseline_spearman":(seq["baseline"].get("uncertainty") or {}).get("spearman"),
      "pred_scale_factor":factor,
      "true_scale_factor":float(np.exp(seq["log_scale_target"])),
      "corrected_scale_err":corr["scale_err"],
      "corrected_ate":corr["ate_rmse"],
      "head_spearman":(corr.get("uncertainty") or {}).get("spearman")}

def summarise(rows):
    def med(k,rs): 
        v=[r[k] for r in rs if r[k] is not None]; return float(np.median(v)) if v else None
    out={}
    for split in ["train","val","test","dev7"]:
        rs=[r for r in rows if r["split"]==split]
        if rs:
            out[split]={"n_sequences":len(rs),
              "median_baseline_scale_err":med("baseline_scale_err",rs),
              "median_corrected_scale_err":med("corrected_scale_err",rs),
              "median_baseline_spearman":med("baseline_spearman",rs),
              "median_head_spearman":med("head_spearman",rs),
              "median_baseline_ate":med("baseline_ate",rs),
              "median_corrected_ate":med("corrected_ate",rs)}
    return out

def train_model(seqs,epochs,lr,seed,device,probe_tag=None):
    torch.manual_seed(seed); np.random.seed(seed)
    train=[s for s in seqs if s["split"]=="train"] if probe_tag is None else \
          [s for s in seqs if s["tag"]==probe_tag]
    assert train, "no training sequences"
    X=np.concatenate([s["features"] for s in train])
    mu,sd=X.mean(0),X.std(0)+1e-6
    model=Heads(X.shape[1]).to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=1e-4)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=epochs)
    rng=np.random.default_rng(seed)
    hist=[]; grad_norms=[]
    for ep in range(epochs):
        model.train(); tot=0.0
        order=rng.permutation(len(train))
        for oi in order:
            s=train[oi]
            x=torch.tensor((s["features"]-mu)/sd,device=device)
            ls,u=model(x)
            # scale: sequence mean log factor vs target + per-frame anchor
            tgt=torch.tensor(s["log_scale_target"],device=device)
            loss_scale=(ls.mean()-tgt)**2+0.1*((ls-tgt)**2).mean()
            # uncertainty: regress log err (standardised within seq) + ranking
            le=np.log(s["err"]+1e-4)
            le_t=torch.tensor((le-le.mean())/(le.std()+1e-6),dtype=torch.float32,device=device)
            loss_unc=((u-le_t)**2).mean()
            n=len(le); idx=rng.integers(0,n,size=(256,2))
            d_err=torch.tensor(le[idx[:,0]]-le[idx[:,1]],dtype=torch.float32,device=device)
            d_u=u[idx[:,0]]-u[idx[:,1]]
            loss_rank=torch.nn.functional.softplus(-torch.sign(d_err)*d_u).mean()
            loss=loss_scale+0.5*loss_unc+0.5*loss_rank
            opt.zero_grad(); loss.backward()
            if ep==0:
                grad_norms.append({n_:float(p.grad.norm()) if p.grad is not None else None
                                   for n_,p in model.named_parameters()})
            torch.nn.utils.clip_grad_norm_(model.parameters(),5.0)
            opt.step(); tot+=float(loss)
        sched.step()
        if ep%max(1,epochs//10)==0 or ep==epochs-1:
            hist.append({"epoch":ep,"loss":tot/len(train)})
            print("epoch",ep,"loss",round(tot/len(train),5),flush=True)
    return model,mu,sd,hist,grad_norms[:3]

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--featdir",required=True)
    ap.add_argument("--outdir",required=True)
    ap.add_argument("--mode",choices=["probe","train"],required=True)
    ap.add_argument("--probe-tag",default=None)
    ap.add_argument("--epochs",type=int,default=300)
    ap.add_argument("--lr",type=float,default=2e-3)
    ap.add_argument("--seed",type=int,default=0)
    a=ap.parse_args()
    os.makedirs(a.outdir,exist_ok=True)
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seqs=load_seqs(a.featdir)
    print("sequences",[(s["tag"],s["split"],len(s["features"])) for s in seqs],flush=True)
    print("device",device,torch.cuda.get_device_name(0) if device.type=="cuda" else "",flush=True)
    if a.mode=="probe":
        model,mu,sd,hist,grads=train_model(seqs,epochs=a.epochs,lr=a.lr,
                                           seed=a.seed,device=device,probe_tag=a.probe_tag)
        rows=[seq_metrics(model,s,mu,sd,device) for s in seqs]
        probe=[r for r in rows if r["tag"]==a.probe_tag][0]
        out={"mode":"probe","probe_tag":a.probe_tag,"history":hist,
             "first_epoch_grad_norms":grads,"rows":rows,"summary":summarise(rows),
             "probe_row":probe,
             "loss_fell":bool(hist[-1]["loss"]<hist[0]["loss"]),
             "scale_moved_toward_gt":bool(abs(np.log(probe["pred_scale_factor"])-
                 np.log(probe["true_scale_factor"]))<abs(np.log(probe["true_scale_factor"])))}
        json.dump(out,open(f"{a.outdir}/probe_result.json","w"),indent=2)
        print(json.dumps({k:out[k] for k in ["loss_fell","scale_moved_toward_gt"]},indent=2))
        print("probe row",json.dumps(probe,indent=2))
        print("summary",json.dumps(out["summary"],indent=2))
        return
    model,mu,sd,hist,grads=train_model(seqs,epochs=a.epochs,lr=a.lr,seed=a.seed,device=device)
    rows=[seq_metrics(model,s,mu,sd,device) for s in seqs]
    summ=summarise(rows)
    test=summ["test"]; dev=summ.get("dev7")
    scale_fall=(test["median_baseline_scale_err"]-test["median_corrected_scale_err"]) \
               /test["median_baseline_scale_err"]
    gate={
      "scale_median_fall_frac":float(scale_fall),
      "scale_pass":bool(scale_fall>=0.30),
      "test_median_head_spearman":test["median_head_spearman"],
      "test_median_baseline_spearman":test["median_baseline_spearman"],
      "spearman_pass":bool(test["median_head_spearman"]>=0.30 and
        test["median_head_spearman"]>=test["median_baseline_spearman"]-0.05),
      "dev7_ate_baseline":dev["median_baseline_ate"] if dev else None,
      "dev7_ate_corrected":dev["median_corrected_ate"] if dev else None,
      "dev7_ate_pass":bool(dev and dev["median_corrected_ate"]<=1.05*dev["median_baseline_ate"])}
    gate["pass_all"]=bool(gate["scale_pass"] and gate["spearman_pass"] and gate["dev7_ate_pass"])
    torch.save({"state_dict":model.state_dict(),"mu":mu,"sd":sd,
                "feature_dim":int(len(mu)),"seed":a.seed,"epochs":a.epochs,"lr":a.lr},
               f"{a.outdir}/heads_checkpoint.pt")
    out={"mode":"train","history":hist,"rows":rows,"summary":summ,"gate":gate,
         "config":{"epochs":a.epochs,"lr":a.lr,"seed":a.seed,
                   "selection":"first N traj/env sorted, TartanAir stride1 cap200, chess stride5 cap200",
                   "splits":SPLITS}}
    json.dump(out,open(f"{a.outdir}/train_result.json","w"),indent=2)
    print("SUMMARY",json.dumps(summ,indent=2))
    print("GATE",json.dumps(gate,indent=2))

if __name__=="__main__":
    main()
