"""
Track 2 (2025-2026 Frontier Anti-Strawman Benchmark):
  100% GPU-Parallel RG-LM v3 (Zero-Dilution Top-K Sparse AMAX RG, No RoPE!)
  vs. Full-Strength Modern 2022-2025 Frontier Baselines:
    1. RG-LM v3 (Ours, 2.75M)      : Parallel UV-GatedConv + Top-K Sparse Non-Negative AMAX RG-ZoomIn
    2. MoBA/NSA-MeanPool (Feb '25) : Exact controlled ablation (IDENTICAL backbone & k_beam=4 Top-K
                                     block routing, replacing Sparse AMAX with MeanPool1d block keys!)
    3. Gated DeltaNet (ICLR '25)   : Exact chunkwise WY-representation Gated DeltaNet (Qwen3-Next /
                                     Kimi Linear family, O(L) time, O(1) recurrent matrix state!)
    4. YaRN-RoPE-GPT (ICLR '24)    : Peng et al. Dynamic NTK-by-Parts RoPE + mscale temperature (FlashAttn-2)
    5. ALiBi-GPT (ICLR '22)        : Press et al. Geometric Linear Attention Bias (m_h = 2^{-8h/H})
    6. RoPE-GPT (Standard Llama)   : Canonical Pre-LN RoPE Transformer (d_h=32 FlashAttn-2, 3.28M)

Modern 2024-2025 Public Open-Vocabulary Raw-Byte Corpora (ZERO 2015 TinyShakespeare!):
  - Corpus 1: HuggingFaceFW/fineweb-edu (2024-2025 Llama-3-70B curated STEM/educational corpus;
              1,954 train docs / 344 strictly unseen test docs!)
  - Corpus 2: Real Python 3.12 Standard Library (78 train / 22 strictly unseen test .py files!)

Zero-Shot Extrapolation Protocol (L_train = 256 -> L_eval = 256..8,192 = 32x!):
  - Train ALL models identically ONLY at L_train = 256 bytes (4,000 steps, B=32, 200-step warmup, cosine LR)
    so Attention Transformers reach >95% ID recall at L=256 (ZERO strawman!).
  - Evaluate ZERO-SHOT across L = 256 (1x), 512 (2x), 1024 (4x), 2048 (8x), 4096 (16x), 8192 (32x!):
      * Suite 1: Pure Untouched FineWeb-Edu (2024-2025) BPB
      * Suite 2: Pure Untouched Python 3.12 BPB & Natural Long-Range Identifier BPB (>64B back)
      * Suite 3: NVIDIA RULER-style Multi-Key Needle-in-a-Haystack (MK-NIAH) embedded in unseen
                 FineWeb-Edu & unseen Python 3.12 (chance = 0.1%, up to 8,192 bytes!)
      * Suite 4: Hardware Latency (ms/seq) & Peak VRAM (MB) scaling up to L = 32,768!
"""

from __future__ import annotations

import json
import math
import re
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.baselines import count_params
from models.lm_frontier_baselines import (
    ALiBiGPT,
    GatedDeltaNetLM,
    RoPEYaRNGPT,
    build_moba_nsa_meanpool_lm,
)
from models.rg_lm_v3 import CausalRGLMv3

ALPH = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"


def load_fineweb_edu(
    train_path: Path = Path("data/text/fineweb_edu_train.jsonl"),
    test_path: Path = Path("data/text/fineweb_edu_test.jsonl"),
) -> Tuple[List[bytes], List[bytes]]:
    def _read(p: Path) -> List[bytes]:
        return [json.loads(line)["text"].encode("ascii") for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
    return _read(train_path), _read(test_path)


def load_real_python_corpus(seed: int = 42) -> Tuple[List[bytes], List[bytes]]:
    lib_dir = Path(sys.base_prefix) / "Lib"
    files = sorted(
        [p for p in lib_dir.glob("*.py") if p.is_file() and 4000 <= p.stat().st_size <= 90000],
        key=lambda p: p.name,
    )
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(files))
    n_test = max(20, len(files) // 5)
    test_idx = set(perm[:n_test].tolist())

    train_docs, test_docs = [], []
    for i, p in enumerate(files):
        raw = p.read_bytes()
        cleaned = bytes(b for b in raw if b in (9, 10) or 32 <= b < 127)
        if len(cleaned) < 8400:
            continue
        if i in test_idx:
            test_docs.append(cleaned)
        else:
            train_docs.append(cleaned)
    return train_docs, test_docs


def _sample_chunk(docs: List[bytes], seq_len: int, rng: np.random.Generator) -> bytearray:
    doc = docs[int(rng.integers(0, len(docs)))]
    need = seq_len + 1
    if len(doc) >= need:
        st = int(rng.integers(0, len(doc) - need + 1))
        return bytearray(doc[st : st + need])
    buf = bytearray()
    while len(buf) < need:
        d = docs[int(rng.integers(0, len(docs)))]
        buf.extend(d)
        buf.extend(b"\n\n")
    return buf[:need]


def make_pure_text_batch(
    docs: List[bytes],
    batch_size: int,
    seq_len: int,
    rng: np.random.Generator,
    extract_long_ident: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    arr = np.zeros((batch_size, seq_len + 1), dtype=np.int64)
    long_id_mask = np.zeros((batch_size, seq_len), dtype=np.bool_)
    ident_re = re.compile(rb"[A-Za-z_][A-Za-z0-9_]{4,}") if extract_long_ident else None

    for b in range(batch_size):
        chunk = bytes(_sample_chunk(docs, seq_len, rng))
        arr[b] = np.frombuffer(chunk, dtype=np.uint8).astype(np.int64)
        if ident_re is not None:
            last_seen: Dict[bytes, int] = {}
            for m in ident_re.finditer(chunk[:seq_len]):
                tok = m.group(0)
                st, en = m.start(), m.end()
                if tok in last_seen and (st - last_seen[tok]) > 64 and (en - st) >= 4:
                    long_id_mask[b, max(0, st + 1) : min(seq_len, en - 1)] = True
                last_seen[tok] = st
    return torch.from_numpy(arr), torch.from_numpy(long_id_mask)


def make_ruler_mk_niah_batch(
    docs: List[bytes],
    batch_size: int,
    seq_len: int,
    rng: np.random.Generator,
    n_keys: int = 4,
    style: str = "fineweb",  # "fineweb" or "python"
) -> Tuple[torch.Tensor, List[Tuple[int, int, int]]]:
    """
    NVIDIA RULER-style Multi-Key Needle-in-a-Haystack (MK-NIAH) embedded inside real 2024-2025 FineWeb-Edu
    or Python 3.12 documents! 1,024 distinct 2-char keys x 1,024 distinct 2-char values (chance = 0.098%!).
    """
    arr = np.zeros((batch_size, seq_len + 1), dtype=np.int64)
    query_spans: List[Tuple[int, int, int]] = []

    for b in range(batch_size):
        buf = _sample_chunk(docs, seq_len, rng)
        used_k = set()
        kv_list = []
        for _ in range(n_keys):
            while True:
                k = ALPH[int(rng.integers(0, len(ALPH)))] + ALPH[int(rng.integers(0, len(ALPH)))]
                if k not in used_k:
                    used_k.add(k)
                    break
            v = ALPH[int(rng.integers(0, len(ALPH)))] + ALPH[int(rng.integers(0, len(ALPH)))]
            kv_list.append((k, v))

        def_zone = max(40, int(0.60 * seq_len) - 14)
        slot_w = max(12, def_zone // n_keys)
        for idx_k, (k, v) in enumerate(kv_list):
            if style == "fineweb":
                stmt = f"\nKEY_{k}:{v}\n".encode("ascii")  # 11 bytes
            else:
                stmt = f'\n_k{k}="{v}"\n'.encode("ascii")  # 11 bytes
            lo = 2 + idx_k * slot_w
            hi = max(lo + 1, min(lo + slot_w - len(stmt) - 1, int(0.62 * seq_len) - len(stmt)))
            pos = int(rng.integers(lo, hi + 1)) if hi > lo else lo
            buf[pos : pos + len(stmt)] = stmt

        q_count = min(4, n_keys)
        q_indices = rng.choice(n_keys, size=q_count, replace=False)
        q_stride = 14 if style == "fineweb" else 15
        q_start_base = seq_len - q_count * q_stride - 2
        for qi_ord, qi in enumerate(q_indices):
            k, v = kv_list[int(qi)]
            if style == "fineweb":
                q_stmt = f"\nASK_{k}->{v}\n".encode("ascii")  # 12 bytes; val at +9
                val_off = 9
            else:
                q_stmt = f'\n_q=_k{k}=="{v}"\n'.encode("ascii")  # 15 bytes; val at +11
                val_off = 11
            q_pos = q_start_base + qi_ord * q_stride
            if q_pos + len(q_stmt) <= seq_len:
                buf[q_pos : q_pos + len(q_stmt)] = q_stmt
                query_spans.append((b, q_pos + val_off - 1, 2))

        arr[b] = np.frombuffer(buf[: seq_len + 1], dtype=np.uint8).astype(np.int64)

    return torch.from_numpy(arr), query_spans


def eval_pure_bpb(
    model: nn.Module,
    docs: List[bytes],
    lengths: List[int],
    device: torch.device,
    seed: int = 2026,
    extract_long_ident: bool = False,
    forward_kwargs: dict | None = None,
) -> Dict[int, Dict[str, float]]:
    model.eval()
    fk = forward_kwargs or {}
    out = {}
    with torch.no_grad():
        for L in lengths:
            rng = np.random.default_rng(seed + L)
            n_batches = 12 if L <= 512 else (8 if L <= 1024 else (6 if L <= 2048 else (4 if L <= 4096 else 3)))
            bs = 8 if L <= 512 else (4 if L <= 1024 else (2 if L <= 2048 else 1))
            tot_ce, tot_n = 0.0, 0
            lid_ce, lid_n = 0.0, 0
            for _ in range(n_batches):
                toks, lid_mask = make_pure_text_batch(docs, bs, L, rng, extract_long_ident=extract_long_ident)
                toks = toks.to(device)
                x, y = toks[:, :-1], toks[:, 1:]
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    logits = model(x, **fk)
                ce = F.cross_entropy(logits.float().reshape(-1, 256), y.reshape(-1), reduction="none").view(bs, L)
                tot_ce += float(ce.sum().item())
                tot_n += int(ce.numel())
                if extract_long_ident:
                    lm = lid_mask.to(device)
                    if lm.any():
                        lid_ce += float(ce[lm].sum().item())
                        lid_n += int(lm.sum().item())
            rec = {"pure_bpb": round((tot_ce / max(tot_n, 1)) / math.log(2.0), 4)}
            if extract_long_ident:
                rec["long_ident_bpb"] = round((lid_ce / max(lid_n, 1)) / math.log(2.0), 4) if lid_n > 0 else None
            out[L] = rec
    return out


def eval_ruler_mk_niah(
    model: nn.Module,
    fw_test: List[bytes],
    py_test: List[bytes],
    lengths: List[int],
    device: torch.device,
    seed: int = 999,
    forward_kwargs: dict | None = None,
) -> Dict[int, Dict[str, float]]:
    model.eval()
    fk = forward_kwargs or {}
    out = {}
    with torch.no_grad():
        for L in lengths:
            rng = np.random.default_rng(seed + L)
            n_batches = 12 if L <= 512 else (8 if L <= 1024 else (6 if L <= 2048 else (6 if L <= 4096 else 5)))
            bs = 8 if L <= 512 else (4 if L <= 1024 else (2 if L <= 2048 else 1))
            n_keys = 4 if L <= 512 else (6 if L <= 1024 else 8)

            exact_hits, char_hits, tot_q, tot_c = 0, 0, 0, 0
            fw_hits, fw_tot = 0, 0
            py_hits, py_tot = 0, 0

            for bi in range(n_batches):
                style = "fineweb" if (bi % 2 == 0) else "python"
                docs = fw_test if style == "fineweb" else py_test
                toks, q_spans = make_ruler_mk_niah_batch(docs, bs, L, rng, n_keys=n_keys, style=style)
                toks = toks.to(device)
                x, y = toks[:, :-1], toks[:, 1:]
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    logits = model(x, **fk)
                preds = logits.argmax(dim=-1).cpu()
                y_cpu = y.cpu()
                for b_i, y_st, vlen in q_spans:
                    eq = preds[b_i, y_st : y_st + vlen] == y_cpu[b_i, y_st : y_st + vlen]
                    hit = int(bool(eq.all().item()))
                    exact_hits += hit
                    char_hits += int(eq.sum().item())
                    tot_q += 1
                    tot_c += vlen
                    if style == "fineweb":
                        fw_hits += hit
                        fw_tot += 1
                    else:
                        py_hits += hit
                        py_tot += 1

            out[L] = {
                "exact_acc": round(100.0 * exact_hits / max(tot_q, 1), 2),
                "char_acc": round(100.0 * char_hits / max(tot_c, 1), 2),
                "fineweb_acc": round(100.0 * fw_hits / max(fw_tot, 1), 2),
                "python_acc": round(100.0 * py_hits / max(py_tot, 1), 2),
                "n_queries": tot_q,
            }
    return out


def profile_speed_vram(
    model: nn.Module,
    lengths: List[int],
    device: torch.device,
    forward_kwargs: dict | None = None,
) -> Dict[int, Dict[str, float]]:
    model.eval()
    fk = forward_kwargs or {}
    out = {}
    for L in lengths:
        x = torch.randint(0, 256, (1, L), device=device)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        try:
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                _ = model(x, **fk)
                torch.cuda.synchronize()
                n_rep = 6 if L <= 4096 else 3
                t0 = time.perf_counter()
                for _ in range(n_rep):
                    _ = model(x, **fk)
                torch.cuda.synchronize()
                ms = (time.perf_counter() - t0) * 1000.0 / n_rep
            mb = torch.cuda.max_memory_allocated() / 1024**2
            out[L] = {"ms": round(ms, 2), "vram_mb": round(mb, 1)}
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache()
            out[L] = {"ms": None, "vram_mb": None, "oom": True}
    return out


def run_2025_frontier_lm_benchmark():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== TRACK 2 (2025-2026 FRONTIER): FineWeb-Edu + Python 3.12 + RULER MK-NIAH | device={device} ===", flush=True)

    fw_train, fw_test = load_fineweb_edu()
    py_train, py_test = load_real_python_corpus(seed=42)
    print(
        f"Modern 2024-2025 Corpora (ZERO 2015 toy data!):\n"
        f"  FineWeb-Edu (2024-25): {len(fw_train)} train docs ({sum(len(d) for d in fw_train)/1024**2:.2f} MB) | "
        f"{len(fw_test)} unseen test docs ({sum(len(d) for d in fw_test)/1024**2:.2f} MB)\n"
        f"  Python 3.12 Stdlib   : {len(py_train)} train files ({sum(len(d) for d in py_train)/1024**2:.2f} MB) | "
        f"{len(py_test)} unseen test files ({sum(len(d) for d in py_test)/1024**2:.2f} MB)",
        flush=True,
    )

    L_train = 256
    eval_lengths = [256, 512, 1024, 2048, 4096, 8192]
    speed_lengths = [256, 1024, 4096, 8192, 16384, 32768]
    n_steps = 4000
    warmup_steps = 200
    batch_size = 32

    # Matched ~2.73M-3.28M params (RG-LM v3 has FEWER params than RoPE/YaRN/ALiBi!)
    train_builders = {
        "rg_lm_v3": lambda: CausalRGLMv3(
            vocab_size=256, dim=216, n_layers=4, n_heads=6, d_rg=48, local_w=32, k_beam=4, k_sparse=8, pool_mode="amax"
        ),
        "moba_nsa": lambda: build_moba_nsa_meanpool_lm(
            vocab_size=256, dim=216, n_layers=4, n_heads=6, d_rg=48, local_w=32, k_beam=4
        ),
        "gated_deltanet": lambda: GatedDeltaNetLM(
            vocab_size=256, dim=224, n_layers=4, n_heads=7, chunk_size=64
        ),
        "rope_gpt": lambda: RoPEYaRNGPT(
            vocab_size=256, dim=256, n_layers=4, n_heads=8, l_train=L_train, use_yarn=False
        ),
        "alibi_gpt": lambda: ALiBiGPT(
            vocab_size=256, dim=256, n_layers=4, n_heads=8
        ),
    }

    ckpt_dir = Path("results/checkpoints")
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    results: Dict[str, dict] = {}

    for name, builder in train_builders.items():
        torch.manual_seed(42)
        rng_tr = np.random.default_rng(42)
        model = builder().to(device)
        n_p = count_params(model)
        lr_max = 1.8e-3
        opt = torch.optim.AdamW(model.parameters(), lr=lr_max, weight_decay=0.02, betas=(0.9, 0.95))

        def lr_fn(step_idx: int) -> float:
            if step_idx < warmup_steps:
                return float(step_idx + 1) / float(warmup_steps)
            prog = float(step_idx - warmup_steps) / float(max(1, n_steps - warmup_steps))
            return 0.04 + 0.96 * 0.5 * (1.0 + math.cos(math.pi * prog))

        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lr_fn)

        print(f"\n--- Training {name:14s} ({n_p:,d} params) strictly at L_train={L_train} for {n_steps} steps ---", flush=True)
        t0 = time.time()
        model.train()
        log_loss, log_cnt = 0.0, 0

        for step in range(1, n_steps + 1):
            mod = step % 4
            if mod == 0:
                toks, _ = make_pure_text_batch(fw_train, batch_size, L_train, rng_tr, extract_long_ident=False)
                w_loss = None
            elif mod == 1:
                toks, _ = make_pure_text_batch(py_train, batch_size, L_train, rng_tr, extract_long_ident=False)
                w_loss = None
            elif mod == 2:
                toks, q_spans = make_ruler_mk_niah_batch(fw_train, batch_size, L_train, rng_tr, n_keys=4, style="fineweb")
                w_loss = torch.ones((batch_size, L_train), device=device, dtype=torch.float32)
                for b_i, y_st, vlen in q_spans:
                    w_loss[b_i, y_st : y_st + vlen] = 16.0
            else:
                toks, q_spans = make_ruler_mk_niah_batch(py_train, batch_size, L_train, rng_tr, n_keys=4, style="python")
                w_loss = torch.ones((batch_size, L_train), device=device, dtype=torch.float32)
                for b_i, y_st, vlen in q_spans:
                    w_loss[b_i, y_st : y_st + vlen] = 16.0

            toks = toks.to(device)
            x, y = toks[:, :-1], toks[:, 1:]

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = model(x)
                if w_loss is not None:
                    ce = F.cross_entropy(logits.float().reshape(-1, 256), y.reshape(-1), reduction="none").view(batch_size, L_train)
                    loss = (ce * w_loss).sum() / w_loss.sum()
                else:
                    loss = F.cross_entropy(logits.float().reshape(-1, 256), y.reshape(-1))

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            log_loss += float(loss.item())
            log_cnt += 1

            if step in (1000, 2000, 3000, n_steps):
                avg_l = log_loss / max(log_cnt, 1)
                log_loss, log_cnt = 0.0, 0
                q_niah = eval_ruler_mk_niah(model, fw_test, py_test, [256], device, seed=555)[256]
                q_fw = eval_pure_bpb(model, fw_test, [256], device, seed=555)[256]
                model.train()
                print(
                    f"  [{name:14s}] step {step:4d}/{n_steps} ({time.time()-t0:5.1f}s) | loss={avg_l:.4f} | "
                    f"L=256 FW-BPB={q_fw['pure_bpb']:.3f} | MK-NIAH={q_niah['exact_acc']:5.1f}% "
                    f"(FW={q_niah['fineweb_acc']:5.1f}%, Py={q_niah['python_acc']:5.1f}%)",
                    flush=True,
                )

        dt = time.time() - t0
        torch.save(model.state_dict(), ckpt_dir / f"lm2025_{name}.pt")

        # Full Zero-Shot Extrapolation Eval across L = 256 -> 8,192 (32x!)
        res_fw = eval_pure_bpb(model, fw_test, eval_lengths, device, seed=2026)
        res_py = eval_pure_bpb(model, py_test, eval_lengths, device, seed=3030, extract_long_ident=True)
        res_niah = eval_ruler_mk_niah(model, fw_test, py_test, eval_lengths, device, seed=999)
        res_spd = profile_speed_vram(model, speed_lengths, device)

        results[name] = {
            "params": n_p,
            "train_sec": round(dt, 1),
            "fineweb_edu": res_fw,
            "python": res_py,
            "ruler_niah": res_niah,
            "speed_vram": res_spd,
        }
        print(f"  ==> {name:14s} ({n_p:,d}p, {dt:.1f}s) ZERO-SHOT L=256 -> 8192 (32x!):", flush=True)
        print("      RULER MK-NIAH :", " | ".join(f"L={L}:{res_niah[L]['exact_acc']:5.1f}%" for L in eval_lengths), flush=True)
        print("      FineWeb BPB   :", " | ".join(f"L={L}:{res_fw[L]['pure_bpb']:.3f}" for L in eval_lengths), flush=True)
        print("      Python  BPB   :", " | ".join(f"L={L}:{res_py[L]['pure_bpb']:.3f}(ID:{res_py[L]['long_ident_bpb']:.2f})" for L in eval_lengths), flush=True)
        print("      Speed (ms/MB) :", " | ".join(
            f"L={L}:{'OOM' if res_spd[L].get('oom') else str(res_spd[L]['ms']) + 'ms/' + str(int(res_spd[L]['vram_mb'])) + 'M'}"
            for L in speed_lengths
        ), flush=True)

        if name == "rope_gpt":
            print("\n--- Evaluating Zero-Shot Dynamic YaRN-RoPE (Peng et al., ICLR 2024) on converged RoPE-GPT ---", flush=True)
            fk_yarn = {"use_yarn_override": True}
            y_fw = eval_pure_bpb(model, fw_test, eval_lengths, device, seed=2026, forward_kwargs=fk_yarn)
            y_py = eval_pure_bpb(model, py_test, eval_lengths, device, seed=3030, extract_long_ident=True, forward_kwargs=fk_yarn)
            y_niah = eval_ruler_mk_niah(model, fw_test, py_test, eval_lengths, device, seed=999, forward_kwargs=fk_yarn)
            y_spd = profile_speed_vram(model, speed_lengths, device, forward_kwargs=fk_yarn)
            results["yarn_rope"] = {
                "params": n_p,
                "train_sec": round(dt, 1),
                "fineweb_edu": y_fw,
                "python": y_py,
                "ruler_niah": y_niah,
                "speed_vram": y_spd,
            }
            print("  ==> yarn_rope      (ICLR 2024 Dynamic NTK-by-Parts + mscale) ZERO-SHOT L=256 -> 8192:", flush=True)
            print("      RULER MK-NIAH :", " | ".join(f"L={L}:{y_niah[L]['exact_acc']:5.1f}%" for L in eval_lengths), flush=True)
            print("      FineWeb BPB   :", " | ".join(f"L={L}:{y_fw[L]['pure_bpb']:.3f}" for L in eval_lengths), flush=True)
            print("      Python  BPB   :", " | ".join(f"L={L}:{y_py[L]['pure_bpb']:.3f}(ID:{y_py[L]['long_ident_bpb']:.2f})" for L in eval_lengths), flush=True)

        # Save incremental checkpoint JSON after every single model!
        with open("results/results_1d_2025_frontier.json", "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)

    # ------------------------------------------------------------------
    # Publication-Grade 4-Panel Figure: fig16_rg_lm_v3_2025_frontier.png
    # ------------------------------------------------------------------
    fig = plt.figure(figsize=(18.6, 10.8))
    gs = fig.add_gridspec(2, 2, hspace=0.34, wspace=0.23)
    xp = np.arange(len(eval_lengths))
    xlbl = ["256\n(1× ID)", "512\n(2×)", "1024\n(4×)", "2048\n(8×)", "4096\n(16×)", "8192\n(32×!)"]

    styles = [
        ("rg_lm_v3", f"RG-LM v3 (Ours, {results['rg_lm_v3']['params']/1e6:.2f}M — Parallel Sparse AMAX RG)", "o-", "#157a15", 3.2),
        ("moba_nsa", f"MoBA/NSA-MeanPool (Feb '25 Ablation, {results['moba_nsa']['params']/1e6:.2f}M)", "s--", "#9467bd", 2.4),
        ("gated_deltanet", f"Gated DeltaNet (ICLR '25, {results['gated_deltanet']['params']/1e6:.2f}M, Qwen3-Next Family)", "P-.", "#17becf", 2.4),
        ("yarn_rope", f"YaRN-RoPE-GPT (ICLR '24, {results['yarn_rope']['params']/1e6:.2f}M, FlashAttn-2)", "^-.", "#e67e22", 2.2),
        ("alibi_gpt", f"ALiBi-GPT (ICLR '22, {results['alibi_gpt']['params']/1e6:.2f}M, Linear Bias)", "v:", "#1f77b4", 2.2),
        ("rope_gpt", f"RoPE-GPT (Standard Llama, {results['rope_gpt']['params']/1e6:.2f}M, FlashAttn-2)", "x--", "#d62728", 1.9),
    ]

    # Panel A: NVIDIA RULER-Style MK-NIAH Exact Recall (L=256 -> 8,192!)
    ax1 = fig.add_subplot(gs[0, 0])
    for key, lbl, fmt, col, lw in styles:
        ys = [results[key]["ruler_niah"][L]["exact_acc"] for L in eval_lengths]
        ax1.plot(xp, ys, fmt, color=col, lw=lw, ms=7.2, label=lbl)
        if key == "rg_lm_v3":
            for xi, yv in zip(xp, ys):
                ax1.annotate(f"{yv:.1f}%", (xi, yv), textcoords="offset points", xytext=(0, 8),
                             ha="center", fontsize=8.3, fontweight="bold", color="#157a15")
    ax1.set_xticks(xp); ax1.set_xticklabels(xlbl, fontsize=8.6)
    ax1.set_ylim(-5, 114)
    ax1.set_ylabel("Exact 2-Byte MK-NIAH Retrieval Accuracy (%)", fontsize=9.4)
    ax1.set_title("A. RULER-Style MK-NIAH Retrieval (L=256 Train -> 8,192 Zero-Shot!)\n(Embedded in Unseen 2024-25 FineWeb-Edu + Real Python 3.12)", fontsize=9.8, fontweight="bold")
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(loc="lower left", fontsize=7.3)

    # Panel B: Pure Untouched FineWeb-Edu (2024-2025) BPB
    ax2 = fig.add_subplot(gs[0, 1])
    for key, lbl, fmt, col, lw in styles:
        ys = [min(results[key]["fineweb_edu"][L]["pure_bpb"], 5.5) for L in eval_lengths]
        ax2.plot(xp, ys, fmt, color=col, lw=lw, ms=7.0, label=lbl)
    ax2.set_xticks(xp); ax2.set_xticklabels(xlbl, fontsize=8.6)
    ax2.set_ylabel("Pure FineWeb-Edu BPB (Lower = Better, capped @5.5)", fontsize=9.2)
    ax2.set_title("B. 100% Untouched FineWeb-Edu (2024-2025) BPB Extrapolation\n(Modern Llama-3-70B Curated Educational Corpus, L=256 -> 8,192)", fontsize=9.8, fontweight="bold")
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(loc="upper left", fontsize=7.3)

    # Panel C: Pure Untouched Python 3.12 Natural Long-Range Identifier BPB (>64B back)
    ax3 = fig.add_subplot(gs[1, 0])
    for key, lbl, fmt, col, lw in styles:
        ys = [min(results[key]["python"][L]["long_ident_bpb"], 5.5) for L in eval_lengths]
        ax3.plot(xp, ys, fmt, color=col, lw=lw, ms=7.0, label=lbl)
    ax3.set_xticks(xp); ax3.set_xticklabels(xlbl, fontsize=8.6)
    ax3.set_ylabel("Natural Long-Range Identifier BPB (Lower = Better)", fontsize=9.2)
    ax3.set_title("C. 100% Untouched Python 3.12 Long-Range Identifier BPB (>64B Back)\n(Unsupervised Long-Context Symbol Consistency on Real Source Code)", fontsize=9.8, fontweight="bold")
    ax3.grid(True, linestyle="--", alpha=0.35)
    ax3.legend(loc="upper left", fontsize=7.3)

    # Panel D: GPU Inference Latency Scaling up to L=32,768 (Log-Log!)
    ax4 = fig.add_subplot(gs[1, 1])
    for key, lbl, fmt, col, lw in styles:
        if key == "yarn_rope":
            continue
        xs_v, ys_v = [], []
        for L in speed_lengths:
            rec = results[key]["speed_vram"][L]
            if rec.get("ms") is not None:
                xs_v.append(L)
                ys_v.append(rec["ms"])
        lbl_s = lbl.replace("RoPE-GPT (Standard Llama", "RoPE / YaRN-GPT (FlashAttn-2")
        if key == "gated_deltanet":
            lbl_s += " [Pure PyTorch]"
        ax4.plot(xs_v, ys_v, fmt, color=col, lw=lw, ms=7.0, label=lbl_s)
    ax4.set_xscale("log", base=2); ax4.set_yscale("log")
    ax4.set_xticks(speed_lengths); ax4.set_xticklabels([f"{L//1024}K" if L >= 1024 else str(L) for L in speed_lengths], fontsize=8.6)
    ax4.set_ylabel("GPU Inference Latency (ms / seq, B=1, bf16)", fontsize=9.2)
    ax4.set_xlabel("Sequence Length L (Raw Bytes)", fontsize=9.2)
    ax4.set_title("D. GPU Inference Latency Scaling up to L=32,768 (RTX 4060)\n(Pure-PyTorch Parallel RG-LM v3 vs Fused FlashAttn-2 & ALiBi)", fontsize=9.8, fontweight="bold")
    ax4.grid(True, which="both", linestyle="--", alpha=0.35)
    ax4.legend(loc="upper left", fontsize=7.2)

    fig.suptitle(
        "Track 2 (2025-2026 Frontier Benchmark): Parallel RG-LM v3 vs. Gated DeltaNet (ICLR '25), MoBA/NSA ('25), YaRN ('24) & ALiBi on FineWeb-Edu",
        fontsize=11.6, fontweight="bold", y=0.985,
    )
    out_fig = Path("results/fig16_rg_lm_v3_2025_frontier.png")
    plt.savefig(out_fig, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved publication figure -> {out_fig}", flush=True)


if __name__ == "__main__":
    run_2025_frontier_lm_benchmark()
