"""Inspect graph coverage or screen one or more complete ligands. No model training."""
import argparse
import os
import csv
import json
import re
import shutil
import subprocess
from datetime import datetime
from pathlib import Path

import torch
import build_graphs as graph

SPLITS = ("train", "val", "test")


def table(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def inspect(results, seqs, rows, out):
    records = {}
    for key in sorted({r["Entry"] for r in rows}):
        rec = dict(Entry=key, status="", minimum="", mean="", maximum="",
                   pdb_sha256="", esm2_sha256="", error="")
        records[key] = rec
        path = results/"graphs_v1"/(key+".pt")
        if not (results/"fold"/(key+".pdb")).is_file():
            rec["status"] = "pending_pdb"
        elif not path.is_file():
            rec["status"] = "pending_graph"
        else:
            try:
                meta = graph.metadata(key, seqs[key], *graph.read_sources(results, key))
                g = graph.read_graph(path, meta)
                c = g["plddt_raw"]
                if c.shape != (len(seqs[key]),) or not ((c>=0)&(c<=100)).all():
                    raise ValueError("Invalid C-alpha confidence")
                rec.update(status="ok", minimum=float(c.min()), maximum=float(c.max()),
                           mean=float(c.mean()), pdb_sha256=g["pdb_sha256"],
                           esm2_sha256=g["esm2_sha256"])
            except Exception as exc:
                rec.update(status="invalid", error=str(exc))
    table(out/"inventory.csv", list(records.values()))
    valid = [v for v in records.values() if v["status"]=="ok"]
    if valid:
        print("Raw CA confidence range", min(v["minimum"] for v in valid),
              max(v["maximum"] for v in valid), "first entry", valid[0]["Entry"],
              "mean", valid[0]["mean"])
    ready = []
    coverage = []
    for task in sorted({r["ligand"] for r in rows}):
        item = dict(ligand=task)
        for split in SPLITS:
            ids = [r["Entry"] for r in rows if r["ligand"]==task and r["split"]==split]
            item[split] = sum(records[k]["status"]=="ok" for k in ids)
            item[split+"_total"] = len(ids)
        complete = all(item[s]==item[s+"_total"]>0 for s in SPLITS)
        item["status"] = "COMPLETE" if complete else "PARTIAL"
        if complete:
            ready.append(task)
        print(task, *(f"{item[s]}/{item[s+'_total']}" for s in SPLITS), item["status"])
        coverage.append(item)
    table(out/"coverage.csv", coverage)
    return records, ready


def clusters(path, expected):
    mapping = {}
    cluster = None
    for line in path.read_text().splitlines():
        if line.startswith(">Cluster "):
            cluster = int(line.split()[-1])
            continue
        match = re.search(r">(P[0-9]+)\.\.\.", line)
        if cluster is None or not match or match[1] in mapping:
            raise ValueError("Unexpected CD-HIT output: "+line)
        mapping[match[1]] = cluster
    if set(mapping) != set(expected):
        raise ValueError("Missing or extra CD-HIT entries")
    return mapping


def cluster_entries(out, ids, seqs):
    fasta = out/"passed.fasta"
    fasta.write_text("".join(f">{key}\n{seqs[key]}\n" for key in sorted(ids)))
    cmd = [os.environ.get("ASRL_CDHIT","cd-hit"),"-i",str(fasta),"-o",str(out/"representatives.fasta"),
           "-c","0.7","-n","5","-G","1","-T","8","-M","16000","-d","0"]
    (out/"command.json").write_text(json.dumps(cmd))
    if not shutil.which(cmd[0]):
        raise RuntimeError("cd-hit not found on PATH. No final manifest generated.")
    with (out/"cd-hit.log").open("w") as log:
        subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=True)
    return clusters(out/"representatives.fasta.clstr", ids)


def scores(records, scale):
    if not records or any(v["status"]!="ok" for v in records.values()):
        raise ValueError("Incomplete input")
    if scale == 1 and any(v["maximum"]>1 for v in records.values()):
        raise ValueError("Value above 1. Check PDB scale.")
    if scale == 100 and any(v["maximum"]<=1 for v in records.values()):
        raise ValueError("Whole chain at or below 1. Check for mixed confidence scales.")
    # PDB B factors have two decimal places. Round away summation noise at 70.
    return {k:round(v["mean"]*100/scale,10) for k,v in records.items()}


def select(rows, means, groups):
    winners = {}
    for r in rows:
        k = r["Entry"]
        if means[k] >= 70:
            group = groups[k]
            winners[group] = min(winners.get(group,3), SPLITS.index(r["split"]))
    audit, kept = [], []
    for r in rows:
        k = r["Entry"]
        reason = "low_plddt"
        if means[k] >= 70:
            winner = SPLITS[winners[groups[k]]]
            reason = "keep" if r["split"]==winner else "cluster_in_"+winner
        audit.append(dict(Entry=k, ligand=r["ligand"], split=r["split"], row=r["row"],
                          length=r["length"], mean_plddt=means[k],
                          cluster=groups.get(k,""), decision=reason))
        if reason=="keep":
            kept.append(r)
    return audit, kept


def screen(out, rows, records, scale, seqs):
    means = scores(records, scale)
    ids = {k for k,m in means.items() if m>=70}
    tasks = sorted({r["ligand"] for r in rows})
    config = dict(ligand=tasks[0] if len(tasks)==1 else "MULTI", ligands=tasks, scale=scale, threshold=70,
                  confidence="mean CA B-factor", priority=list(SPLITS),
                  within_split="keep all", identity=0.7, graph_version=graph.VERSION)
    (out/"config.json").write_text(json.dumps(config,indent=2))
    groups = cluster_entries(out, ids, seqs) if ids else {}
    audit, kept = select(rows, means, groups)
    table(out/"decisions.csv",audit)
    summary = []
    for task,s in ((t,s) for t in tasks for s in SPLITS):
        raw = [r for r in rows if r["split"]==s and r["ligand"]==task]
        passed = sum(r["Entry"] in ids for r in raw)
        final = [r for r in kept if r["split"]==s and r["ligand"]==task]
        lengths = [r["length"] for r in final]
        summary.append(dict(ligand=task,split=s, original=len(raw), after_plddt=passed,
                            removed_cluster=passed-len(final), kept=len(final),
                            unique=len({r["Entry"] for r in final}), residues=sum(lengths),
                            positives=sum(r["label"].count("1") for r in final),
                            shortest=min(lengths,default=0), longest=max(lengths,default=0)))
        print(summary[-1])
    table(out/"summary.csv",summary)
    if any(not 0<s["positives"]<s["residues"] for s in summary):
        raise ValueError("Empty or single-class split. See summary.csv. Training blocked.")
    graph.atomic(out/"selected.jsonl", "".join(json.dumps(r)+"\n" for r in kept).encode())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results",type=Path,default=graph.RESULTS)
    scope = parser.add_mutually_exclusive_group()
    scope.add_argument("--ligand",type=str.upper)
    scope.add_argument("--ligands",type=str.upper,nargs="+",help="Two or more IDs, or ALL")
    parser.add_argument("--scale",type=int,choices=(1,100))
    a = parser.parse_args()
    if a.scale and not (a.ligand or a.ligands):
        parser.error("Specify --ligand or --ligands for screening")
    torch.set_num_threads(1)
    seqs, rows = graph.inputs(graph.ROOT)
    available = sorted({r["ligand"] for r in rows})
    tasks = [a.ligand] if a.ligand else (a.ligands or available)
    if a.ligands==["ALL"]:
        tasks = available
    if (set(tasks)-set(available) or len(tasks)!=len(set(tasks))
            or (a.ligands and len(tasks)<2)):
        parser.error("Use --ligand ID or --ligands ID1 ID2 ... or --ligands ALL")
    rows = [r for r in rows if r["ligand"] in tasks]
    results = a.results.resolve()
    if not (results/"graphs_v1").is_dir():
        parser.error("Run build_graphs.py first")
    out = results/"screen_v1"/(datetime.now().strftime("%Y%m%d_%H%M%S_%f")+"_"+("_".join(tasks)))
    out.mkdir(parents=True)
    print("Output",out,flush=True)
    records, ready = inspect(results,seqs,rows,out)
    if a.scale:
        if set(tasks)-set(ready):
            raise SystemExit("Incomplete ligand. No selection made.")
        screen(out,rows,records,a.scale,seqs)
        print("Selected manifest",out/"selected.jsonl")
    else:
        print("Inspection only. cd-hit:",shutil.which("cd-hit"))


if __name__=="__main__":
    main()

