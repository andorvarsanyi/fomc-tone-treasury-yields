"""Download every input the project needs into data/raw/.

Usage (from the repository root):
    python scripts/download_data.py                 # pinned inputs (reproduces the paper)
    python scripts/download_data.py --extend-yields # also fetch newer Treasury yields

What it downloads
-----------------
1. gtfintechlab/fomc-hawkish-dovish (Shah, Paturi & Chava, 2023), pinned commit:
   labelled sentences, minutes, press conferences, Treasury yield snapshot.
2. jpeterwang7/FED-Statement-Analysis, pinned commit: FOMC statements 2000-2026.
3. GloVe 300-d word vectors (about 390 MB) for the neural networks.

Nothing is edited in place: later steps read from data/raw and write to
data/processed, so the raw folder can always be re-created by this script.
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fomc_tone import config  # noqa: E402


def clone_pinned(name: str, url: str, commit: str) -> None:
    """Fetch exactly one commit of a git repository (shallow, so it is fast)."""
    target = config.DATA_RAW / name
    if (target / ".git").exists():
        head = subprocess.run(["git", "-C", str(target), "rev-parse", "HEAD"],
                              capture_output=True, text=True).stdout.strip()
        if head == commit:
            print(f"[ok] {name} already at {commit[:8]}")
            return
        shutil.rmtree(target)
    target.mkdir(parents=True, exist_ok=True)
    print(f"[..] fetching {url} @ {commit[:8]}")
    for cmd in (["git", "init", "-q"],
                ["git", "remote", "add", "origin", url],
                ["git", "fetch", "-q", "--depth", "1", "origin", commit],
                ["git", "checkout", "-q", "FETCH_HEAD"]):
        subprocess.run(cmd, cwd=target, check=True)
    print(f"[ok] {name}")


def download(url: str, dest: Path) -> None:
    """Plain HTTP download with a progress message; skips files already present."""
    if dest.exists() and dest.stat().st_size > 0:
        print(f"[ok] {dest.name} already downloaded")
        return
    print(f"[..] downloading {url}")
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(url) as r, open(tmp, "wb") as f:
        shutil.copyfileobj(r, f)
    tmp.rename(dest)
    print(f"[ok] {dest.name}")


def extend_yields(first_year: int = 2023) -> None:
    """Optional: fetch newer Treasury par yields directly from treasury.gov.

    The paper uses the pinned snapshot (ends 23 Dec 2022) so results are
    reproducible. Run with --extend-yields to append later years; the
    notebooks pick them up automatically if data/raw/treasury_extra/ exists.
    """
    import datetime as dt
    out = config.DATA_RAW / "treasury_extra"
    out.mkdir(exist_ok=True)
    for year in range(first_year, dt.date.today().year + 1):
        download(config.TREASURY_CSV_URL.format(year=year), out / f"par_yield_{year}.csv")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--extend-yields", action="store_true",
                        help="also download Treasury yields after 2022 from treasury.gov")
    parser.add_argument("--skip-glove", action="store_true",
                        help="skip the 390 MB GloVe download (neural nets will not run)")
    args = parser.parse_args()

    for name, src in config.SOURCES.items():
        clone_pinned(name, src["url"], src["commit"])
    if not args.skip_glove:
        download(config.GLOVE_URL, config.GLOVE_FILE)
    if args.extend_yields:
        extend_yields()
    print("All inputs are in", config.DATA_RAW)


if __name__ == "__main__":
    main()
