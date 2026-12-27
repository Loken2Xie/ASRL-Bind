"""Single and joint residue-level evaluation. No plotting dependencies."""
import argparse
import csv
import hashlib
import json
import math
from datetime import datetime
from pathlib import Path

import torch
from asrl_model import make_model, loss_sum
from chain_data import loaders


def fingerprint(folder):
    h = hashlib.sha256()
    for name in ("config.json","selected.jsonl","inventory.csv","representatives.fasta.clstr"):
        h.update((folder/name).read_bytes())
    return h.hexdigest()


def metrics(y, p, pred):
    y, p, pred = y.cpu().long(), p.cpu().double(), pred.cpu().long()
    if (y.ndim!=1 or y.shape!=p.shape or pred.shape!=y.shape or
            not ((p>=0)&(p<=1)).all() or not ((y==0)|(y==1)).all()
            or not ((pred==0)|(pred==1)).all()):
        raise ValueError("Invalid labels, scores or predictions")
    pos = int(y.sum())
    neg = len(y)-pos
    if not pos or not neg:
        raise ValueError("AP/AUROC require both classes for this experiment")
    # Advance one group per distinct score, including exact ties.
    scores, order = p.sort(descending=True)
    end = torch.cat([scores[1:]!=scores[:-1],torch.tensor([True])])
    hits = y[order].cumsum(0)[end].double()
    ranks = torch.arange(1,len(y)+1)[end].double()
    ap = (hits.diff(prepend=torch.zeros(1,dtype=torch.double))*hits/ranks).sum()/pos
    zero = torch.zeros(1,dtype=torch.double)
    auc = torch.trapezoid(torch.cat([zero,hits/pos]),torch.cat([zero,(ranks-hits)/neg]))
    tn,fp,fn,tp = torch.bincount(2*y+pred,minlength=4).tolist()
    den = math.sqrt((tp+fp)*(tp+fn)*(tn+fp)*(tn+fn))
    return dict(residues=len(y), positives=pos, AUPR=float(ap), AUROC=float(auc),
                MCC=(tp*tn-fp*fn)/den if den else 0., precision=tp/max(1,tp+fp),
                recall=tp/pos, F1=2*tp/(2*tp+fp+fn), accuracy=(tp+tn)/len(y),
                specificity=tn/neg, TP=tp, FP=fp, TN=tn, FN=fn)


@torch.inference_mode()
def evaluate(net, loader, writer=None):
    net.eval()
    groups = {}
    if writer:
        writer.writerow(["ligand","split","row","Entry","position","residue","label","probability","prediction"])
    for batch in loader:
        for g in batch:
            logits = net(g).float()
            y = g["y"].cpu()
            p = logits.softmax(-1)[:,1].cpu()
            pred = logits.argmax(-1).cpu()
            group = groups.setdefault(g["ligand"],[[],[],[],0.])
            labels, probs, classes = group[:3]
            group[3] += loss_sum(logits,y).item()
            labels.append(y)
            probs.append(p)
            classes.append(pred)
            if writer:
                prefix = [g[k] for k in ("ligand","split","row","Entry")]
                writer.writerows(prefix+[i,*values] for i,values in enumerate(
                    zip(g["sequence"],y.tolist(),p.tolist(),pred.tolist()),1))
    details = {}
    for task,(labels,probs,classes,total) in sorted(groups.items()):
        stats = metrics(torch.cat(labels),torch.cat(probs),torch.cat(classes))
        details[task] = dict(records=len(labels),loss=total/stats["residues"],**stats)
    totals = {"records","residues","positives","TP","TN","FP","FN"}
    aggregate = {k:sum(r[k] for r in details.values()) if k in totals else
                 sum(r[k] for r in details.values())/len(details)
                 for k in next(iter(details.values()))}
    return aggregate,details


def test_best(run, device, split="test", output=None):
    cfg = json.loads((run/"run.json").read_text())
    base = Path(__file__).resolve().parents[1]
    folder = base / cfg["folder"]
    if fingerprint(folder)!=cfg["fingerprint"]:
        raise ValueError("Screening files changed since training")
    best = torch.load(run/"best.pt",map_location="cpu",weights_only=True)
    if best["run_id"]!=cfg["run_id"] or not (run/"finished.json").is_file():
        raise ValueError("Training incomplete or checkpoint mismatch")
    net = make_model(cfg)
    net.load_state_dict(best["model"])
    net.to(device)
    test = loaders(folder,base / cfg["results"])[split]
    out = (output or run)/(split+"_"+datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    out.mkdir(parents=True)
    tmp = out/"predictions.csv.partial"
    with tmp.open("w",newline="") as f:
        scores,details = evaluate(net,test,csv.writer(f))
    tmp.replace(out/"predictions.csv")
    if set(details)!=set(cfg.get("ligands",[cfg["ligand"]])):
        raise ValueError("Evaluation tasks mismatch")
    info = dict(split=split,ligand="MACRO" if len(details)>1 else cfg["ligand"],seed=cfg["seed"],best_epoch=best["epoch"],
                val_AP=best["val_AP"],**scores)
    with (out/"metrics.csv").open("w",newline="") as f:
        w = csv.DictWriter(f,fieldnames=list(info))
        w.writeheader()
        w.writerow(info)
    with (out/"per_ligand.csv").open("w",newline="") as f:
        w = csv.DictWriter(f,fieldnames=["ligand",*scores])
        w.writeheader()
        for task,row in details.items():
            w.writerow(dict(ligand=task,**row))
    (out/"metrics.json").write_text(json.dumps(info,indent=2,allow_nan=False))
    print(split,out,info,flush=True)
    return info


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=Path,required=True)
    parser.add_argument("--device",default="cpu")
    parser.add_argument("--split",choices=["val","test"],default="test")
    args = parser.parse_args()
    torch.set_num_threads(1)
    test_best(args.run,args.device,args.split)

