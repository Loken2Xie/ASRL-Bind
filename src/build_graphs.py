"""CPU graph cache for the ASRL_inputs ESMFold + ESM-2 files."""
import argparse
import csv
import hashlib
import io
import json
from collections import Counter
from datetime import datetime
from pathlib import Path
from uuid import uuid4

import torch

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT.parent / "data"
AA = dict(zip("ALA CYS ASP GLU PHE GLY HIS ILE LYS LEU MET ASN PRO GLN ARG SER THR VAL TRP TYR".split(),
              "ACDEFGHIKLMNPQRSTVWY"))
VERSION = 1
CUTOFF = 15.0


def inputs(root):
    lines = (root/"full/seq.fasta").read_text().splitlines()
    seqs = {}
    for i in range(0, len(lines), 2):
        head, seq = lines[i:i+2]
        if not head.startswith(">P") or not head[2:].isdigit() or not seq or set(seq)-set(AA.values()):
            raise ValueError(head)
        seqs[head[1:]] = seq
    rows = [json.loads(s) for s in (root/"manifest.jsonl").read_text().splitlines()]
    if (len(lines) != 6364 or len(seqs) != 3182 or len(set(seqs.values())) != 3182
            or len(rows) != 3267 or set(seqs) != {r["Entry"] for r in rows}):
        raise ValueError("Unexpected ASRL_inputs FASTA or manifest")
    seen = set()
    for r in rows:
        key = r["ligand"], r["split"], r["row"]
        y = r["label"]
        if (key in seen or r["split"] not in ("train", "val", "test")
                or not isinstance(y, str) or set(y)-set("01")
                or len(y) != r["length"] or len(y) != len(seqs[r["Entry"]])):
            raise ValueError(f"Invalid manifest record {key}")
        seen.add(key)
    return seqs, rows


def features(raw, seq):
    obj = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
    x = obj["esm32"]
    if (obj["sequence"] != seq or x.shape != (len(seq), 1280)
            or not x.is_floating_point() or not x.isfinite().all()):
        raise ValueError("Invalid ESM-2 sequence, shape, dtype or value")
    return x.detach()


def geometry(raw, seq):
    atoms = [s for s in raw.decode("ascii").splitlines()
             if s.startswith("ATOM  ") and s[12:16].strip() == "CA"]
    if "".join(AA.get(s[17:20], "?") for s in atoms) != seq:
        raise ValueError("C-alpha sequence mismatch")
    if (len({s[21] for s in atoms}) != 1 or any(s[26] != " " or s[16] != " " for s in atoms)
            or [int(s[22:26]) for s in atoms] != list(range(1, len(seq)+1))):
        raise ValueError("Expected one ESMFold chain with C-alpha indices 1..L")
    pos = torch.tensor([[float(s[i:i+8]) for i in (30, 38, 46)] for s in atoms],
                       dtype=torch.float64)
    conf = torch.tensor([float(s[60:66]) for s in atoms], dtype=torch.float64)
    if not pos.isfinite().all() or not ((conf >= 0) & (conf <= 100)).all():
        raise ValueError("Invalid coordinates or confidence")
    d = torch.cdist(pos, pos, compute_mode="donot_use_mm_for_euclid_dist")
    d.fill_diagonal_(float("inf"))
    if (d == 0).any():
        raise ValueError("Coincident C-alpha coordinates")
    src, dst = torch.where(d <= CUTOFF)
    lengths = d[src, dst].float()
    return dict(pos=pos.float(), plddt_raw=conf, edge_index=torch.stack((src, dst)),
                edge_distance=lengths, edge_weight=lengths.reciprocal())


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def read_sources(results, key):
    return ((results/"fold"/(key+".pdb")).read_bytes(),
            (results/"esm2"/(key+".pt")).read_bytes())


def metadata(key, seq, pdb, pt):
    return dict(version=VERSION, Entry=key, sequence=seq, cutoff=CUTOFF,
                pdb_sha256=digest(pdb), esm2_sha256=digest(pt))


def read_graph(path, meta):
    raw = path.read_bytes()
    if digest(raw) != path.with_suffix(".sha256").read_text().strip():
        raise ValueError("Graph checksum mismatch")
    g = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
    if any(g[k] != v for k, v in meta.items()):
        raise ValueError("Stale graph")
    return g


def atomic(path, data):
    tmp = path.with_name(path.name+"."+uuid4().hex+".partial")
    try:
        tmp.write_bytes(data)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def build(results, folder, key, seq):
    pdb, pt = read_sources(results, key)
    meta = metadata(key, seq, pdb, pt)
    path = folder/(key+".pt")
    try:
        return "cached", read_graph(path, meta)
    except (OSError, ValueError, KeyError, RuntimeError, EOFError):
        pass
    features(pt, seq)
    graph = dict(**meta, **geometry(pdb, seq))
    buf = io.BytesIO()
    torch.save(graph, buf)
    raw = buf.getvalue()
    atomic(path, raw)
    atomic(path.with_suffix(".sha256"), digest(raw).encode())
    return "built", read_graph(path, meta)


def load_record(row, seq, results=RESULTS):
    """Load a selected manifest record. Selection and split filtering are external."""
    key = row["Entry"]
    pdb, pt = read_sources(results, key)
    g = read_graph(results/"graphs_v1"/(key+".pt"), metadata(key, seq, pdb, pt))
    label = row["label"]
    if len(label) != len(seq) or set(label)-set("01") or row["length"] != len(seq):
        raise ValueError("Label mismatch")
    return dict(g, x=features(pt, seq), y=torch.tensor(list(map(int, label))),
                ligand=row["ligand"], split=row["split"], row=row["row"])


def run(root, results, ligand=None):
    seqs, rows = inputs(root)
    if ligand:
        rows = [r for r in rows if r["ligand"] in ([ligand] if isinstance(ligand,str) else ligand)]
        if not rows:
            raise ValueError("Unknown ligand: "+ligand)
    for name in ("fold", "esm2"):
        if not (results/name).is_dir():
            raise FileNotFoundError(results/name)
    folder = results/"graphs_v1"
    report = folder/"reports"/(datetime.now().strftime("%Y%m%d_%H%M%S_%f")+"_"+("_".join(ligand) if isinstance(ligand,list) else (ligand or "all")))
    report.mkdir(parents=True)
    keys = sorted({r["Entry"] for r in rows})
    present = {p.stem for p in (results/"fold").glob("P*.pdb") if p.is_file()}
    statuses = {}
    print("Report", report, "PDBs in scope", len(present.intersection(keys)), flush=True)
    with (report/"entries.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Entry","length","status","directed_edges","ca_min_raw",
                         "ca_mean_raw","ca_max_raw","error"])
        for key in keys:
            seq = seqs[key]
            stats = [""]*4
            error = ""
            if key not in present:
                status = "pending_pdb"
            elif not (results/"esm2"/(key+".pt")).is_file():
                status = "missing_pt"
            else:
                try:
                    status, g = build(results, folder, key, seq)
                    conf = g["plddt_raw"]
                    stats = [g["edge_index"].size(1), float(conf.min()),
                             float(conf.mean()), float(conf.max())]
                except Exception as exc:
                    status = "error"
                    error = f"{type(exc).__name__}: {exc}"
                    print(key, error, flush=True)
            statuses[key] = status
            writer.writerow([key,len(seq),status,*stats,error])
            if len(statuses) % 250 == 0:
                f.flush()
                print(len(statuses), Counter(statuses.values()), flush=True)
    with (report/"coverage.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["ligand","train_graphs","train_total","val_graphs","val_total",
                         "test_graphs","test_total","graphs_complete"])
        for task in sorted({r["ligand"] for r in rows}):
            counts = []
            for split in ("train","val","test"):
                ids = [r["Entry"] for r in rows if r["ligand"] == task and r["split"] == split]
                counts.extend([sum(statuses[k] in ("built","cached") for k in ids), len(ids)])
            complete = all(counts[i] == counts[i+1] > 0 for i in (0,2,4))
            writer.writerow([task,*counts,complete])
            print(task, *(f"{a}/{b}" for a,b in zip(counts[::2],counts[1::2])),
                  "COMPLETE" if complete else "PARTIAL")
    print(dict(Counter(statuses.values())), flush=True)
    return statuses


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=RESULTS)
    parser.add_argument("--ligand", type=str.upper)
    args = parser.parse_args()
    torch.set_num_threads(1)
    state = run(ROOT, args.results, args.ligand)
    if set(state.values()) & {"error", "missing_pt"}:
        raise SystemExit(1)

