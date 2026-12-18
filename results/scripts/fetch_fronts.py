"""Download the slim weights of the two canonical fronts from the GitHub release and unpack them into runs/.

    python results/scripts/fetch_fronts.py              # both fronts (front66 needs the L1 front's control networks)
    python results/scripts/fetch_fronts.py l1front      # only the L1 front

Fronts (release tag TAG below):
  front66  runs/moo_zoom/dale_all_front66_ratel1_fanin_150k_yang_seeds0to4/   330 networks (66 points x 5 seeds)
  l1front  runs/moo_zoom/dale_all_l1front_fanin_150k_yang_3seed/             210 networks (incl. control/, used by front66)

Slim = weights only, no per-step training history (front_all.py --slim). Everything in results/scripts reads them as
the normal run files (CMC_FRONT=f66 / l1). The full files with training history are on lab storage (see RULES.md).
Each archive holds paths relative to the repo root; its SHA-256 is checked against SHA256 below before unpacking.
"""
import hashlib
import sys
import tarfile
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
TAG = "fronts-v1"
URL = "https://github.com/AtharvSuryawanshi/canonical_mc/releases/download/{tag}/{name}"
ARCHIVES = {"front66": "front66_slim.tar", "l1front": "l1front_slim.tar"}
SHA256 = {  # release fronts-v1, built 2026-12-18
    "front66_slim.tar": "bc7c56d581390b934cbb223f906d39ef475db0c069a2f0ec02d66af3fb70fe39",
    "l1front_slim.tar": "5ad15e051b3f7bae6bb3e3a7e5ac77abbe9e53da25ef69212db63262ff5c076d",
}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def fetch(key):
    name = ARCHIVES[key]
    dst = REPO / "runs" / name
    if not dst.exists():
        url = URL.format(tag=TAG, name=name)
        print(f"downloading {url}")
        urllib.request.urlretrieve(url, dst)
    want = SHA256.get(name)
    if want and sha256(dst) != want:
        raise SystemExit(f"{dst}: checksum mismatch, delete it and run again")
    with tarfile.open(dst) as tar:
        members = tar.getmembers()
        for m in members:                        # only plain files under runs/, nothing outside the repo
            if not (m.isfile() or m.isdir()) or not m.name.startswith("runs/") or ".." in Path(m.name).parts:
                raise SystemExit(f"{name}: unexpected member {m.name}")
        # never overwrite: a machine that already has the full files (with training history) keeps them
        new = [m for m in members if m.isfile() and not (REPO / m.name).exists()]
        tar.extractall(REPO, members=new, filter="data")
    print(f"{key}: {len(new)} files unpacked into {REPO / 'runs'} (existing files left as they are)")


if __name__ == "__main__":
    keys = sys.argv[1:] or list(ARCHIVES)
    for k in keys:
        if k not in ARCHIVES:
            raise SystemExit(f"unknown front {k!r}; choose from {list(ARCHIVES)}")
        fetch(k)
