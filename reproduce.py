"""Portable launcher for the frozen ASRL-Bind V1 experiment."""
from pathlib import Path
import argparse, csv, hashlib, json, statistics, sys, os, time
from datetime import datetime
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
DATA = ROOT / "data"
SCREEN = DATA / "screen_v1/frozen"
OUT = ROOT / "outputs"
METRICS = ["AUPR","AUROC","MCC","precision","recall","F1"]

def read(p):
    return json.loads(p.read_text(encoding="utf8"))

def check():
    for file in ("data.sha256","code.sha256"):
        lines=(ROOT/file).read_text(encoding="utf8").splitlines()
        for i,line in enumerate(lines,1):
            h,name=line.split("  ",1)
            if hashlib.sha256((ROOT/name).read_bytes()).hexdigest()!=h:
                raise ValueError("Checksum mismatch: "+name)
            if i%2000==0: print(file,i,"/",len(lines),flush=True)
        print(file,len(lines),"OK")

def save(path, rows):
    with path.open("w",newline="",encoding="utf8") as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)

def lock():
    f=(OUT/"run.lock").open("a+b")
    try:
        if os.name=="nt":
            import msvcrt
            f.seek(0)
            msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
        else:
            import fcntl
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except OSError:
        raise SystemExit("Another V1 run is active in this package.")
    return f

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",nargs="?",default="eval",choices=["check","smoke","eval","train","resume"])
    p.add_argument("--seed",type=int,choices=range(42,50),default=43)
    p.add_argument("--all",action="store_true",help="Sequential seeds 42 through 49")
    p.add_argument("--device",choices=["auto","cpu","cuda:0"],default="auto")
    p.add_argument("--run",type=Path,help="Run directory for resume")
    p.add_argument("--threads",type=int,default=1)
    a=p.parse_args()
    if a.mode=="check": return check()
    if a.all and a.mode not in ("train","eval"):p.error("--all is for train/eval only")
    if (a.mode=="resume") != bool(a.run):p.error("resume requires --run PATH")
    import torch,train,evaluate,chain_data,asrl_model
    torch.set_num_threads(a.threads)
    dev=("cuda:0" if torch.cuda.is_available() else "cpu") if a.device=="auto" else a.device
    if dev=="cuda:0" and not torch.cuda.is_available(): raise SystemExit("CUDA unavailable. Check torch and NVIDIA driver.")
    OUT.mkdir(exist_ok=True)
    held=lock()
    dest=OUT/(a.mode+"_"+datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    dest.mkdir()
    print("Output:",dest,"Torch:",torch.__version__,"Device:",dev,flush=True)
    if a.mode=="resume":
        run=a.run.resolve()
        if not (OUT/"training").resolve() in run.parents: p.error("Only a local outputs/training run can be resumed")
        seeds=[read(run/"run.json")["seed"]]
    else:seeds=range(42,50) if a.all else [a.seed]
    summary=[]
    for seed in seeds:
        ref=ROOT/"reference"/str(seed)
        cfg=read(ref/"run.json")
        if cfg["seed"]!=seed or cfg["fingerprint"]!=evaluate.fingerprint(SCREEN):raise ValueError("Wrong split or seed")
        print("Seed",seed,flush=True)
        if a.mode=="smoke":
            sets=chain_data.loaders(SCREEN,DATA,seed)
            sizes=[len(sets[k].dataset) for k in ("train","val","test")]
            if sizes!=[1996,444,538]:raise ValueError(sizes)
            net=asrl_model.make_model(cfg)
            best=torch.load(ref/"best.pt",map_location="cpu",weights_only=True)
            net.load_state_dict(best["model"])
            if best["run_id"]!=cfg["run_id"]:raise ValueError("Wrong checkpoint")
            net.to(dev).eval()
            ds=sets["test"].dataset
            with torch.no_grad():
                for task in cfg["ligands"]:
                    i=min((i for i,r in enumerate(ds.rows) if r["ligand"]==task),key=lambda i:ds.rows[i]["length"])
                    g=ds[i]
                    logits=net(g)
                    if logits.shape!=(len(g["y"]),2) or not logits.isfinite().all():raise ValueError(task)
            # Exercise the actual optimizer path on a separate, randomly initialized model.
            torch.manual_seed(seed)
            fresh=asrl_model.make_model(cfg).to(dev)
            ds=sets["train"].dataset
            batch=[ds[i] for i in sorted(range(len(ds)),key=lambda i:ds.rows[i]["length"])[:8]]
            opt=torch.optim.AdamW(fresh.parameters(),lr=cfg["lr"],weight_decay=cfg["weight_decay"])
            loss,steps=train.train_epoch(fresh,opt,[batch],cfg)
            if not 0<=loss<float("inf") or steps!=1:raise ValueError("Training smoke test failed")
            print("OK: splits",sizes,"11 heads + 1 temporary training step. No checkpoint changed.")
            return
        if a.mode=="eval":run=ref
        else:
            if a.mode=="train":
                run=train.new_run(SCREEN,seed,cfg["epochs"],dev,mode="multi")
                train_cfg=read(run/"run.json")
                for k in ("model","seed","ligands","batch_size","accumulation","lr","clip","weight_decay","min_epochs","patience","min_delta","sampler"):
                    if train_cfg[k]!=cfg[k]:raise ValueError(k)
            print("Training directory:",run,flush=True)
            train.fit(run,dev)
        target=dest/str(seed)
        info=evaluate.test_best(run,dev,output=target)
        original=read(ref/"metrics.json")
        if [info[k] for k in ("records","residues","positives")]!=[538,189637,8933]:raise ValueError("Unexpected test set")
        delta={k:info[k]-original[k] for k in METRICS}
        summary.append(dict(seed=seed,best_epoch=info["best_epoch"],**{k:info[k] for k in METRICS}))
        save(dest/"summary.csv",summary)
        (target/"delta_vs_reference.json").write_text(json.dumps(delta,indent=2))
        print("Difference vs archived scores:",delta,flush=True)
        if a.mode=="eval" and max(map(abs,delta.values()))>0.0001:print("WARNING: difference > 0.0001; inspect individual scores.")
    if len(summary)>1:
        save(dest/"mean_sd.csv",[dict(metric=k,mean=statistics.mean(r[k] for r in summary),
             sample_sd=statistics.stdev(r[k] for r in summary)) for k in METRICS])
    print("Finished:",dest)

if __name__=="__main__":
    main()
