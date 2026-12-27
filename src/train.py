"""Train one or several screened ligands. Resume at the last completed epoch."""
import argparse
import csv
from dataclasses import asdict
from datetime import datetime
import io
import json
import math
from pathlib import Path
import traceback
import time
from uuid import uuid4

import torch
from asrl_model import make_model, ModelConfig, loss_sum
from build_graphs import atomic
from chain_data import loaders
from evaluate import evaluate, fingerprint, test_best


def save(path, state):
    temp = path.with_suffix(".pt.partial")
    torch.save(state,temp)
    temp.replace(path)


def export(run, state):
    save(run/"best.pt",state["best"])
    stream = io.StringIO(newline="")
    history = state["history"]
    writer = csv.DictWriter(stream,fieldnames=list(history[0]))
    writer.writeheader()
    writer.writerows(history)
    atomic(run/"history.csv",stream.getvalue().encode())


def train_epoch(net, opt, loader, cfg):
    net.train()
    accum = cfg["accumulation"]
    total = residues = steps = 0
    for i, batch in enumerate(loader):
        if i%accum==0:
            opt.zero_grad(set_to_none=True)
            window = min(accum,len(loader)-i)
        size = sum(len(g["y"]) for g in batch)
        for g in batch:
            loss = loss_sum(net(g),g["y"])
            (loss/(size*window)).backward()
            total += loss.detach().double()
        residues += size
        if (i+1)%accum==0 or i+1==len(loader):
            torch.nn.utils.clip_grad_norm_(net.parameters(),cfg["clip"],error_if_nonfinite=True)
            opt.step()
            steps += 1
    return float(total)/residues, steps


def new_run(folder, seed, epochs, device, mode=None, lr=.00015):
    folder = folder.resolve()
    results = folder.parent.parent
    if folder.parent.name!="screen_v1" or not (results/"graphs_v1").is_dir():
        raise ValueError("Expected results/screen_v1/<screen_output>")
    screen_cfg = json.loads((folder/"config.json").read_text())
    ligand = screen_cfg["ligand"]
    tasks = screen_cfg.get("ligands",[ligand])
    actual = "single" if len(tasks)==1 else "multi"
    if mode and mode!=actual:
        raise ValueError(f"Screening directory is {actual}, requested {mode}. Re-screen desired scope.")
    print("Mode",actual,"ligands",tasks,flush=True)
    if not ligand.isalnum() or not 1<=epochs<=100:
        raise ValueError("Check ligand and epochs (1..100)")
    cfg = dict(mode=actual,ligands=tasks,
               sampler="shuffle" if actual=="single" else "inverse count with replacement",
               run_id=uuid4().hex,folder=str(folder),results=str(results),ligand=ligand,
               fingerprint=fingerprint(folder),seed=seed,epochs=epochs,model=asdict(ModelConfig()),
               batch_size=8,accumulation=4,clip=1.,lr=lr,weight_decay=.01,
               min_epochs=5,patience=8,min_delta=.001,optimizer="AdamW",
               loss="0.7 focal gamma=2 + 0.3 weighted BCE positive=10 negative=1",
               device=str(device),torch=str(torch.__version__),cuda=torch.version.cuda)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    run = results.parent/"outputs"/"training"/f"{ligand}_seed{seed}_{stamp}"
    run.mkdir(parents=True)
    atomic(run/"run.json",json.dumps(cfg,indent=2).encode())
    for name in ("asrl_model.py","chain_data.py","train.py","evaluate.py","screen.py","build_graphs.py"):
        atomic(run/name,Path(__file__).with_name(name).read_bytes())
    return run


def fit(run, device):
    cfg = json.loads((run/"run.json").read_text())
    if (run/"finished.json").exists():
        raise ValueError("Training already finished. Use evaluate.py --run for re-evaluation.")
    folder = Path(cfg["folder"])
    if fingerprint(folder)!=cfg["fingerprint"]:
        raise ValueError("Screening data changed")
    torch.manual_seed(cfg["seed"])
    data = loaders(folder,Path(cfg["results"]),cfg["seed"],cfg["batch_size"])
    from chain_data import RecordCache,cache_limit
    cache=RecordCache(cache_limit())
    if cache.limit:
        for split in ("train","val"):
            data[split].dataset.cache=cache
    print("CPU cache limit MiB",cache.limit//2**20,flush=True)
    net = make_model(cfg).to(device)
    opt = torch.optim.AdamW(net.parameters(),lr=cfg["lr"],weight_decay=cfg["weight_decay"])
    cuda = torch.device(device).type=="cuda"
    history, best, anchor, stale = [], None, -1., 0
    last = run/"last.pt"
    if last.exists():
        state = torch.load(last,map_location="cpu",weights_only=True)
        if state["run_id"]!=cfg["run_id"]:
            raise ValueError("Checkpoint belongs to another run")
        net.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        history,best,anchor,stale = (state[k] for k in ("history","best","anchor","stale"))
        data["train"].generator.set_state(state["shuffle"])
        torch.set_rng_state(state["cpu_rng"])
        if cuda and state["cuda_rng"] is not None:
            torch.cuda.set_rng_state(state["cuda_rng"],device)
        if state.get("sampler_rng") is not None:
            data["train"].sampler.generator.set_state(state["sampler_rng"])
        export(run,state)
        print("Resumed after epoch",len(history),flush=True)
    while len(history)<cfg["epochs"]:
        if len(history)>=cfg["min_epochs"] and stale>=cfg["patience"]:
            break
        epoch = len(history)+1
        tick=time.monotonic()
        train_loss, steps = train_epoch(net,opt,data["train"],cfg)
        train_s=time.monotonic()-tick
        val,details = evaluate(net,data["val"])
        if set(details)!=set(cfg.get("ligands",[cfg["ligand"]])):
            raise ValueError("Missing validation task")
        if not all(math.isfinite(v) for v in [train_loss,*val.values()]):
            raise ValueError("Non-finite training or validation value")
        ap = val["AUPR"]
        if best is None or ap>best["val_AP"]:
            best = dict(run_id=cfg["run_id"],epoch=epoch,val_AP=ap,
                        model={k:v.detach().cpu().clone() for k,v in net.state_dict().items()})
        if ap>anchor+cfg["min_delta"]:
            anchor,stale = ap,0
        else:
            stale += 1
        history.append(dict(epoch=epoch,train_loss=train_loss,steps=steps,
                            best_epoch=best["epoch"],stale=stale,
                            **{"val_"+k:v for k,v in val.items()},
                            **{task+"_val_AP":d["AUPR"] for task,d in details.items()}))
        state = dict(run_id=cfg["run_id"],model=net.state_dict(),optimizer=opt.state_dict(),
                     best=best,history=history,anchor=anchor,stale=stale,
                     sampler_rng=(data["train"].sampler.generator.get_state()
                                  if cfg.get("mode")=="multi" else None),
                     shuffle=data["train"].generator.get_state(),cpu_rng=torch.get_rng_state(),
                     cuda_rng=torch.cuda.get_rng_state(device) if cuda else None)
        seconds=time.monotonic()-tick
        print(f"Train {train_s:.2f}s, validation and bookkeeping {seconds-train_s:.2f}s, cache MiB {cache.used//2**20}, cumulative hits {cache.hits}, misses {cache.misses}",flush=True)
        with (run/"timing.log").open("a") as log:
            print(epoch,round(seconds,3),file=log)
        print("Epoch seconds %.1f; projected minutes to epoch limit %.1f (before early stop)" %
              (seconds,seconds*(cfg["epochs"]-epoch)/60),flush=True)
        save(last,state)
        export(run,state)
        print(f"Epoch {epoch} train_loss={train_loss:.6f} val_AP={ap:.6f} "
              f"val_AUROC={val['AUROC']:.6f} val_MCC={val['MCC']:.6f} "
              f"best={best['epoch']} stale={stale}",flush=True)
    summary = dict(epochs=len(history),best_epoch=best["epoch"],val_AP=best["val_AP"],
                   reason="limit" if len(history)>=cfg["epochs"] else "early_stop")
    atomic(run/"finished.json",json.dumps(summary,indent=2).encode())
    print("Finished",summary,flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--data",type=Path,help="screen.py Output directory")
    source.add_argument("--resume",type=Path,help="Existing training run directory")
    parser.add_argument("--device",required=True,help="cpu or cuda:0 etc.")
    parser.add_argument("--mode",choices=["single","multi"],help="Default inferred from screening")
    parser.add_argument("--seed",type=int)
    parser.add_argument("--epochs",type=int)
    parser.add_argument("--train-only",action="store_true",help="Skip final test")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.resume and (args.mode or args.seed is not None or args.epochs is not None):
        parser.error("Resume uses the original mode, seed and epoch limit")
    if args.resume:
        run = args.resume.resolve(strict=True)
    else:
        run = new_run(args.data,42 if args.seed is None else args.seed,
                      30 if args.epochs is None else args.epochs,args.device,args.mode)
    print("Run directory",run,flush=True)
    try:
        fit(run,args.device)
        if not args.train_only:
            test_best(run,args.device)
    except (Exception,KeyboardInterrupt):
        with (run/"failures.log").open("a",encoding="utf-8") as f:
            print(datetime.now().isoformat(),file=f)
            traceback.print_exc(file=f)
        raise


if __name__=="__main__":
    main()

