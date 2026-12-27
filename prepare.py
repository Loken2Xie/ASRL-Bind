"""Restore ASRL-Bind V1 inputs from the four verified GitHub Release archives."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import NamedTemporaryFile
from zipfile import ZipFile, BadZipFile

ROOT = Path(__file__).resolve().parent
RELEASE = "v1.0.0"
DEFAULT_REPO = "Loken2Xie/ASRL-Bind"


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def download(folder, name, repo):
    if not shutil.which("gh"):
        raise SystemExit("GitHub CLI not found. Download all four ZIPs manually (see README.md).")
    folder.mkdir(parents=True, exist_ok=True)
    subprocess.run(["gh", "release", "download", RELEASE, "--repo", repo,
                    "--pattern", name, "--dir", str(folder)], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-dir", type=Path, default=ROOT,
                        help="Directory containing all four release ZIPs (default: project root)")
    parser.add_argument("--download", action="store_true",
                        help="Use an authenticated GitHub CLI to download missing archives")
    parser.add_argument("--repo", default=DEFAULT_REPO, help="GitHub OWNER/REPO for --download")
    args = parser.parse_args()
    assets = json.loads((ROOT / "assets.json").read_text(encoding="utf-8"))
    expected = {}
    for line in (ROOT / "data.sha256").read_text(encoding="utf-8").splitlines():
        checksum, name = line.split("  ", 1)
        expected[name] = checksum
    archives = []
    seen = set()
    for asset in assets:
        name = asset["file"]
        path = args.from_dir / name
        if not path.exists() and args.download:
            download(args.from_dir, name, args.repo)
        if not path.is_file():
            raise SystemExit(f"Missing {path}. Download the four ZIP files from Releases / {RELEASE}.")
        print(f"Checking {name} ...", flush=True)
        if path.stat().st_size != asset["bytes"] or digest(path) != asset["sha256"]:
            raise SystemExit(f"Checksum mismatch: {path}. Download this file again.")
        with ZipFile(path) as z:
            members = z.namelist()
            if len(members) != asset["entries"]:
                raise ValueError(f"Incorrect file count: {path}")
            for member in members:
                target = ROOT / member
                if (member not in expected or member in seen or not member.startswith("data/")
                        or ROOT not in target.resolve().parents or ".." in target.parts):
                    raise ValueError(f"Unexpected archive entry: {member}")
                seen.add(member)
        archives.append(path)
    if seen != set(expected):
        raise ValueError("Incomplete release: missing data files.")
    count = 0
    for path in archives:
        print("Restoring", path.name, flush=True)
        with ZipFile(path) as z:
            for item in z.infolist():
                target = ROOT / item.filename
                checksum = expected[item.filename]
                if target.exists():
                    if target.stat().st_size == item.file_size and digest(target) == checksum:
                        continue
                    raise SystemExit(f"Existing file differs: {target}. Move it aside before retrying.")
                target.parent.mkdir(parents=True, exist_ok=True)
                with z.open(item) as src, NamedTemporaryFile(dir=target.parent, delete=False) as tmp:
                    temp = Path(tmp.name)
                    shutil.copyfileobj(src, tmp)
                try:
                    if digest(temp) != checksum:
                        raise ValueError(f"Corrupt entry: {item.filename}")
                    os.replace(temp, target)
                finally:
                    temp.unlink(missing_ok=True)
                count += 1
    print(f"Ready: {len(seen)} verified data files ({count} newly installed).")
    print("Next: python reproduce.py check")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, BadZipFile, subprocess.CalledProcessError) as exc:
        sys.exit(str(exc))

