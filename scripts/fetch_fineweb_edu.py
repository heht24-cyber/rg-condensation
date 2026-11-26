"""
Fetch a clean, strictly document-split slice of HuggingFaceFW/fineweb-edu (sample-10BT, 2024-2025
modern Llama-3-70B curated educational/STEM pretraining corpus) directly via the HuggingFace
datasets-server API (zero huge downloads!).
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path


def fetch_fineweb_edu(out_dir: Path = Path("data/text"), n_pages: int = 28, page_size: int = 100) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    train_path = out_dir / "fineweb_edu_train.jsonl"
    test_path = out_dir / "fineweb_edu_test.jsonl"

    docs = []
    for p in range(n_pages):
        offset = p * page_size
        url = (
            f"https://datasets-server.huggingface.co/rows"
            f"?dataset=HuggingFaceFW/fineweb-edu&config=sample-10BT&split=train"
            f"&offset={offset}&length={page_size}"
        )
        res = subprocess.run(["curl.exe", "-s", "--fail", url], capture_output=True)
        if res.returncode != 0:
            print(f"Warning: page {p} failed ({res.returncode}), stopping early.", file=sys.stderr)
            break
        payload = json.loads(res.stdout.decode("utf-8"))
        for row_obj in payload.get("rows", []):
            row = row_obj.get("row", {})
            txt = row.get("text", "")
            # Clean ASCII/UTF-8 printable slice for raw-byte LM
            cleaned = "".join(ch for ch in txt if ch in ("\n", "\t") or 32 <= ord(ch) < 127)
            if len(cleaned) >= 1200:
                docs.append({
                    "id": row.get("id", ""),
                    "url": row.get("url", ""),
                    "score": row.get("score", None),
                    "text": cleaned,
                })
        if (p + 1) % 7 == 0:
            mb = sum(len(d["text"]) for d in docs) / 1024**2
            print(f"  Fetched {p+1}/{n_pages} pages -> {len(docs)} clean docs ({mb:.2f} MB)", flush=True)

    # Strictly document-level 85% train / 15% unseen test split!
    n_test = max(100, int(len(docs) * 0.15))
    train_docs = docs[:-n_test]
    test_docs = docs[-n_test:]

    with open(train_path, "w", encoding="utf-8") as f:
        for d in train_docs:
            f.write(json.dumps(d) + "\n")
    with open(test_path, "w", encoding="utf-8") as f:
        for d in test_docs:
            f.write(json.dumps(d) + "\n")

    tr_mb = sum(len(d["text"]) for d in train_docs) / 1024**2
    te_mb = sum(len(d["text"]) for d in test_docs) / 1024**2
    print(f"[OK] Saved FineWeb-Edu (2024-2025):")
    print(f"  Train: {len(train_docs)} docs ({tr_mb:.2f} MB) -> {train_path}")
    print(f"  Test : {len(test_docs)} unseen docs ({te_mb:.2f} MB) -> {test_path}")


if __name__ == "__main__":
    fetch_fineweb_edu()
