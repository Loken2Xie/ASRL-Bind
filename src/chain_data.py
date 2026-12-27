"""Single or joint ligand loader. One logical batch is a list of unpadded chains."""
import csv
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset
import build_graphs as graph
from screen import SPLITS, select, scores


def identity(rows):
    return rows


from collections import OrderedDict
import os


def cache_limit():
    # Cap tensor storage, leaving room for Python, file buffers and other jobs.
    limit = int(os.environ.get("ASRL_CACHE_MB","6144")) * 1024**2
    try:
        available = int(next(line.split()[1] for line in Path("/proc/meminfo").read_text().splitlines()
                             if line.startswith("MemAvailable:"))) * 1024
    except (OSError, StopIteration, ValueError):
        available = 1024**3
    for path, cap, used in [("/sys/fs/cgroup","memory.max","memory.current"),
                            ("/sys/fs/cgroup/memory","memory.limit_in_bytes","memory.usage_in_bytes")]:
        try:
            available = min(available,int((Path(path)/cap).read_text())-int((Path(path)/used).read_text()))
        except (OSError, ValueError):
            pass
    return max(0,min(limit,available//4))


class RecordCache:
    def __init__(self,limit):
        self.limit = limit
        self.items = OrderedDict()
        self.used = self.hits = self.misses = 0

    def read(self,ds,i):
        row = ds.rows[i]
        key = row["Entry"]
        paths = [ds.results/folder/(key+suffix) for folder,suffix in
                 [("fold",".pdb"),("esm2",".pt"),("graphs_v1",".pt"),("graphs_v1",".sha256")]]
        stamp = tuple((s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns) for s in (p.stat() for p in paths))
        # Include task and row identity, since labels can differ for the same chain.
        token = (row["split"],row["ligand"],row["row"],key)
        if token in self.items:
            old,g,_ = self.items[token]
            if stamp != old:
                raise ValueError("Input changed during training: "+key)
            self.items.move_to_end(token)
            self.hits += 1
            return dict(g)
        self.misses += 1
        g = ds.verified(i)
        size = 4096+sum(t.untyped_storage().nbytes() for t in g.values() if torch.is_tensor(t))
        if size <= self.limit:
            while self.used+size > self.limit:
                self.used -= self.items.popitem(last=False)[1][2]
            self.items[token] = stamp,g,size
            self.used += size
        return dict(g)


class Chains(Dataset):
    cache = None
    def __init__(self, rows, seqs, inventory, results):
        self.rows, self.seqs = rows, seqs
        self.inventory, self.results = inventory, results

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        return self.cache.read(self,i) if self.cache is not None else self.verified(i)

    def verified(self,i):
        r = self.rows[i]
        key = r["Entry"]
        g = graph.load_record(r, self.seqs[key], self.results)
        for field in ("esm2_sha256","pdb_sha256"):
            if g[field]!=self.inventory[key][field]:
                raise ValueError("Input changed since screening: "+key)
        return g


def loaders(folder, results=graph.RESULTS, seed=42, batch_size=8):
    folder = Path(folder)
    config = json.loads((folder/"config.json").read_text())
    seqs, raw = graph.inputs(graph.ROOT)
    tasks = config.get("ligands",[config["ligand"]])
    raw = [r for r in raw if r["ligand"] in tasks]
    with (folder/"inventory.csv").open(newline="") as f:
        inv = {r["Entry"]:r for r in csv.DictReader(f)}
    for v in inv.values():
        for name in ("mean","maximum"):
            v[name] = float(v[name])
    from screen import clusters
    means = scores(inv, config["scale"])
    mapping = clusters(folder/"representatives.fasta.clstr",{k for k,m in means.items() if m>=70})
    _, checked = select(raw,means,mapping)
    selected = [json.loads(line) for line in (folder/"selected.jsonl").read_text().splitlines()]
    if selected!=checked:
        raise ValueError("Selection differs from original manifest or screening")
    if set(inv)!={r["Entry"] for r in raw}:
        raise ValueError("Screening scope mismatch")
    batches = {}
    for split in SPLITS:
        rows = [r for r in selected if r["split"]==split]
        if {r["ligand"] for r in rows}!=set(tasks):
            raise ValueError("Empty "+split)
        sampler = None
        if split=="train" and len(tasks)>1:
            from collections import Counter
            counts = Counter(r["ligand"] for r in rows)
            sampler = torch.utils.data.WeightedRandomSampler(
                [1/counts[r["ligand"]] for r in rows],len(rows),replacement=True,
                generator=torch.Generator().manual_seed(seed))
        batches[split] = DataLoader(Chains(rows,seqs,inv,Path(results)),
                                    batch_size=batch_size if split=="train" else 1,
                                    shuffle=split=="train" and len(tasks)==1,
                                    sampler=sampler,collate_fn=identity,
                                    generator=torch.Generator().manual_seed(seed))
    return batches


if __name__=="__main__":
    import argparse
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    p.add_argument("--results",type=Path,default=graph.RESULTS)
    args = p.parse_args()
    torch.set_num_threads(1)
    for split, loader in loaders(args.folder,args.results).items():
        count = residues = longest = 0
        for batch in loader:
            for item in batch:
                length = len(item["y"])
                if item["x"].shape!=(length,1280) or item["pos"].shape!=(length,3):
                    raise ValueError(item["Entry"])
                count += 1
                residues += length
                longest = max(longest,length)
        print(split,"records",count,"residues",residues,"longest",longest)

