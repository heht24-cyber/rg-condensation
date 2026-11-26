"""
Download and MD5-verify the official PDEBench 2D Darcy Flow HDF5 datasets
(Takamoto et al., NeurIPS 2022 Datasets & Benchmarks) from DaRUS (University of Stuttgart).

Usage:
    python scripts/download_pdebench.py              # downloads beta=1.0 and beta=100.0
    python scripts/download_pdebench.py --beta 1.0   # downloads beta=1.0 only
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import subprocess
import sys
from pathlib import Path

DATASETS = {
    "1.0": (
        "2D_DarcyFlow_beta1.0_Train.hdf5",
        "https://darus.uni-stuttgart.de/api/access/datafile/133219",
        "81694ed31306ff2e5f6b76349b0b4389",
    ),
    "100.0": (
        "2D_DarcyFlow_beta100.0_Train.hdf5",
        "https://darus.uni-stuttgart.de/api/access/datafile/133221",
        "7c09f3b1bb097737d3fd52ffb0c6f1c8",
    ),
    "diff_react": (
        "2D_diff-react_NA_NA.h5",
        "https://darus.uni-stuttgart.de/api/access/datafile/133017",
        "b8d0b86064193195ddc30c33be5dc949",
    ),
}


def md5_file(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def download_one(beta: str, out_dir: Path) -> None:
    fname, url, expected_md5 = DATASETS[beta]
    dst = out_dir / fname
    if dst.exists() and md5_file(dst) == expected_md5:
        print(f"[OK] {dst} already exists and MD5 matches ({expected_md5}).")
        return

    curl_bin = shutil.which("curl") or shutil.which("curl.exe")
    if not curl_bin:
        raise RuntimeError("curl is required for resumable download from DaRUS.")

    print(f"Downloading official PDEBench beta={beta} ({fname}) from DaRUS...")
    for attempt in range(1, 6):
        cmd = [curl_bin, "-L", "--fail", "-C", "-", "-o", str(dst), url]
        res = subprocess.run(cmd)
        if res.returncode == 0:
            break
        print(f"  Attempt {attempt}/5 interrupted (code {res.returncode}); resuming...")
    else:
        sys.exit(f"Failed to download {fname} after 5 attempts.")

    got = md5_file(dst)
    if got != expected_md5:
        sys.exit(f"MD5 mismatch for {dst}: got {got}, expected {expected_md5}")
    print(f"[VERIFIED] {dst} ({dst.stat().st_size / 1024**2:.1f} MB) | MD5={got}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--beta", choices=["1.0", "100.0", "diff_react", "all"], default="all")
    parser.add_argument("--out_dir", type=Path, default=Path("data/pdebench"))
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    targets = ["1.0", "100.0", "diff_react"] if args.beta == "all" else [args.beta]
    for b in targets:
        download_one(b, args.out_dir)


if __name__ == "__main__":
    main()
