"""
COL772 — Hindi LLM · Part C  ·  Full training pipeline
=======================================================
Runs end-to-end on a local machine with AMP optimizations.
"""

import argparse
import math
import os
import json
import sys
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from torch.nn.utils.rnn import pad_sequence
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, Dataset

from partb.bpe_tokenizer import BPETokenizer
from parta.model import LanguageModel

# Go 2 levels up to get ROOT_DIR
ROOT_DIR = Path(__file__).resolve().parent.parent


# ══════════════════════════════════════════════════════════════════════════════
# CLI & PATHS
# ══════════════════════════════════════════════════════════════════════════════

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)

    p.add_argument("--output_dir",   type=Path, default=None)
    p.add_argument("--train_file",   type=Path, default=None)
    p.add_argument("--valid_file",   type=Path, default=None)
    p.add_argument("--corpus_file",  type=Path, default=None)

    p.add_argument("--batch_size",    type=int,   default=32)
    p.add_argument("--max_seq_len",   type=int,   default=512)
    p.add_argument("--tune_epochs",   type=int,   default=12)
    p.add_argument("--final_epochs",  type=int,   default=24)
    p.add_argument("--patience",      type=int,   default=4)
    p.add_argument("--grad_clip",     type=float, default=1.0)
    p.add_argument("--log_every",     type=int,   default=200)
    # BPE-level dropout (token regularization during encoding), distinct from model dropout
    p.add_argument("--bpe_dropout",   type=float, default=0.1)

    args = p.parse_args()

    args.train_file   = args.train_file   or (ROOT_DIR / "data" / "train.txt")
    args.valid_file   = args.valid_file   or (ROOT_DIR / "data" / "valid.txt")
    args.corpus_file  = args.corpus_file  or (ROOT_DIR / "data" / "tokenizer_corpus.txt")

    out = args.output_dir.resolve() if args.output_dir else (ROOT_DIR / "outputs")
    args.output_dir = out

    args.tok_dir  = out / "tokenizers"
    args.ckpt_dir = out / "checkpoints"
    args.plot_dir = out / "plots"

    for d in (args.tok_dir, args.ckpt_dir, args.plot_dir):
        d.mkdir(parents=True, exist_ok=True)

    return args


# ══════════════════════════════════════════════════════════════════════════════
# EXPERIMENT CONFIG
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class ExpConfig:
    """All hyperparameters for a single grid-search experiment."""
    lr:           float
    d_model:      int
    n_heads:      int
    n_layers:     int
    weight_tying: bool
    dropout:      float   # model dropout
    weight_decay: float
    label:        str = ""

    def __post_init__(self):
        if self.d_model % self.n_heads != 0:
            raise ValueError(f"d_model={self.d_model} must be divisible by n_heads={self.n_heads}")
        if not self.label:
            wt = "WT" if self.weight_tying else "noWT"
            self.label = (
                f"lr={self.lr:.0e}|d={self.d_model}|H={self.n_heads}|L={self.n_layers}"
                f"|{wt}|do={self.dropout}|wd={self.weight_decay}"
            )


# Explicit experiment list — each row isolates one variable so results are interpretable.
# Grouped for readability; order also determines run order.
#
# 50k-sentence dataset guidance:
#   • 1e-3 used as default LR — empirically stronger than 5e-4/1e-4 on this dataset.
#   • Weight tying cuts parameters and acts as implicit regularisation.
#   • Dropout 0.1 is often too weak on small corpora; 0.2–0.3 worth testing.
#   • Weight decay 0.1 vs 0.01: one comparison is enough.
#   • n_heads: d_head = d_model / n_heads shrinks as heads grow.
#     128 is not divisible by 6, so H=6 runs use d_model=192 (192/6=32, same d_head as d=128/H=4).
#     256 is not divisible by 6, so H=6 runs use d_model=384 (384/6=64, same d_head as d=256/H=4).
#     This keeps d_head constant so the head-count effect is isolated.
GRID_CONFIGS: List[ExpConfig] = [
    # ── Baseline: architecture sweep (n_heads=4, lr=1e-3) ────────────────────
    ExpConfig(lr=1e-3, d_model=128, n_heads=4, n_layers=2, weight_tying=True,  dropout=0.1, weight_decay=0.01, label="arch|d=128|L=2"),
    ExpConfig(lr=1e-3, d_model=128, n_heads=4, n_layers=4, weight_tying=True,  dropout=0.1, weight_decay=0.01, label="arch|d=128|L=4"),
    ExpConfig(lr=1e-3, d_model=128, n_heads=4, n_layers=6, weight_tying=True,  dropout=0.1, weight_decay=0.01, label="arch|d=128|L=6"),
    ExpConfig(lr=1e-3, d_model=256, n_heads=4, n_layers=2, weight_tying=True,  dropout=0.1, weight_decay=0.01, label="arch|d=256|L=2"),
    ExpConfig(lr=1e-3, d_model=256, n_heads=4, n_layers=4, weight_tying=True,  dropout=0.1, weight_decay=0.01, label="arch|d=256|L=4"),
    ExpConfig(lr=1e-3, d_model=256, n_heads=4, n_layers=6, weight_tying=True,  dropout=0.1, weight_decay=0.01, label="arch|d=256|L=6"),

    # ── n_heads sweep (d_head held constant via d_model adjustment) ──────────
    # H=2: d_head doubles vs H=4 baseline (wider per-head attention, fewer heads)
    # H=6: d_model adjusted so d_head stays the same as the H=4 baseline
    ExpConfig(lr=1e-3, d_model=128, n_heads=2, n_layers=4, weight_tying=True,  dropout=0.1, weight_decay=0.01, label="heads|d=128|H=2"),
    ExpConfig(lr=1e-3, d_model=192, n_heads=6, n_layers=4, weight_tying=True,  dropout=0.1, weight_decay=0.01, label="heads|d=192|H=6"),  # d_head=32, same as d=128/H=4
    ExpConfig(lr=1e-3, d_model=256, n_heads=2, n_layers=4, weight_tying=True,  dropout=0.1, weight_decay=0.01, label="heads|d=256|H=2"),
    ExpConfig(lr=1e-3, d_model=384, n_heads=6, n_layers=4, weight_tying=True,  dropout=0.1, weight_decay=0.01, label="heads|d=384|H=6"),  # d_head=64, same as d=256/H=4

    # ── LR comparison (single challenger against the 1e-3 default) ───────────
    ExpConfig(lr=5e-4, d_model=128, n_heads=4, n_layers=4, weight_tying=True,  dropout=0.1, weight_decay=0.01, label="lr|lr=5e-4"),

    # ── Weight tying comparison ────────────────────────────────────────────────
    ExpConfig(lr=1e-3, d_model=128, n_heads=4, n_layers=4, weight_tying=False, dropout=0.1, weight_decay=0.01, label="wt|noWT|d=128"),
    ExpConfig(lr=1e-3, d_model=256, n_heads=4, n_layers=4, weight_tying=False, dropout=0.1, weight_decay=0.01, label="wt|noWT|d=256"),

    # ── Dropout comparison (model-level) ──────────────────────────────────────
    ExpConfig(lr=1e-3, d_model=128, n_heads=4, n_layers=4, weight_tying=True,  dropout=0.2, weight_decay=0.01, label="do|do=0.2"),
    ExpConfig(lr=1e-3, d_model=128, n_heads=4, n_layers=4, weight_tying=True,  dropout=0.3, weight_decay=0.01, label="do|do=0.3"),

    # ── Weight decay comparison ────────────────────────────────────────────────
    ExpConfig(lr=1e-3, d_model=128, n_heads=4, n_layers=4, weight_tying=True,  dropout=0.1, weight_decay=0.1,  label="wd|wd=0.1"),

    # ── Combined: best regularisation guesses for larger model ────────────────
    ExpConfig(lr=1e-3, d_model=256, n_heads=4, n_layers=4, weight_tying=True,  dropout=0.2, weight_decay=0.01, label="combined|d=256|do=0.2"),
    ExpConfig(lr=1e-3, d_model=256, n_heads=4, n_layers=4, weight_tying=True,  dropout=0.3, weight_decay=0.1,  label="combined|d=256|do=0.3|wd=0.1"),
]


# ══════════════════════════════════════════════════════════════════════════════
# TOKENIZERS
# ══════════════════════════════════════════════════════════════════════════════

VOCAB_SIZES = [3000,4500,6000]


def train_tokenizers(args: argparse.Namespace) -> Dict[str, Path]:
    print(f"\n{'='*60}\n  TOKENIZER TRAINING\n{'='*60}")
    paths = {}

    for vs in VOCAB_SIZES:
        out_dir = args.tok_dir / f"tokenizer_{vs}"
        if(out_dir.exists()):
            print(f" \u2713 Tokenizer already exists at {out_dir}, skipping training.")
            paths[str(vs)] = out_dir
            continue

        out_dir.mkdir(parents=True, exist_ok=True)
        print(f"── vocab_size={vs}  →  {out_dir}")
        
        tok = BPETokenizer(vocab_size=vs)        
        with open(args.corpus_file, "r", encoding="utf-8") as f:
            corpus = f.read()
        tok.train(corpus)
        tok.save(str(out_dir))

        paths[str(vs)] = out_dir

    return paths


# ══════════════════════════════════════════════════════════════════════════════
# DATASET & LOADERS
# ══════════════════════════════════════════════════════════════════════════════

class TextDataset(Dataset):
    def __init__(self, file_path: Path, tokenizer: BPETokenizer, max_seq_len: int, bpe_dropout: float = 0.0):
        self.tokenizer    = tokenizer
        self.max_seq_len  = max_seq_len
        self.bpe_dropout  = bpe_dropout
        with open(file_path, encoding="utf-8") as f:
            self.lines = [ln.strip() for ln in f if ln.strip()]

    def __len__(self) -> int:
        return len(self.lines)

    def __getitem__(self, idx: int) -> Dict:
        raw_text  = self.lines[idx]
        token_ids = self.tokenizer.encode(raw_text, sos_and_eos=False, dropout=self.bpe_dropout)

        if len(token_ids) < 2:
            pad_id    = self.tokenizer.pad_id if self.tokenizer.pad_id is not None else 0
            token_ids = [pad_id, pad_id]
            char_len  = 0
        elif len(token_ids) > self.max_seq_len + 1:
            token_ids = token_ids[:self.max_seq_len + 1]
            char_len  = len(self.tokenizer.decode(token_ids[1:]))
        else:
            char_len = len(raw_text) - len(self.tokenizer.decode([token_ids[0]]))

        return {
            "input_ids": torch.tensor(token_ids[:-1], dtype=torch.long),
            "attn_mask": torch.ones(len(token_ids) - 1, dtype=torch.long),
            "targets":   torch.tensor(token_ids[1:],  dtype=torch.long),
            "char_len":  char_len,
        }


def build_loaders(tokenizer: BPETokenizer, args: argparse.Namespace) -> Tuple[DataLoader, DataLoader]:
    pad_id = tokenizer.pad_id if tokenizer.pad_id is not None else 0
    nw     = 0 if sys.platform == "win32" else min(8, (os.cpu_count() or 4) - 1)

    def collate(batch):
        return {
            "input_ids": pad_sequence([b["input_ids"] for b in batch], batch_first=True, padding_value=pad_id),
            "attn_mask": pad_sequence([b["attn_mask"] for b in batch], batch_first=True, padding_value=0),
            "targets":   pad_sequence([b["targets"]   for b in batch], batch_first=True, padding_value=pad_id),
            "char_lens": torch.tensor([b["char_len"]  for b in batch], dtype=torch.float),
        }

    train_ds = TextDataset(args.train_file, tokenizer, args.max_seq_len, bpe_dropout=args.bpe_dropout)
    valid_ds = TextDataset(args.valid_file, tokenizer, args.max_seq_len, bpe_dropout=0.0)

    return (
        DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,  collate_fn=collate, num_workers=nw, pin_memory=True),
        DataLoader(valid_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate, num_workers=nw, pin_memory=True),
    )


# ══════════════════════════════════════════════════════════════════════════════
# MODEL
# ══════════════════════════════════════════════════════════════════════════════

def build_model(vocab_size: int, cfg: ExpConfig, device: torch.device) -> LanguageModel:
    model_cfg = {
        "d_model":      cfg.d_model,
        "n_heads":      cfg.n_heads,
        "n_layers":     cfg.n_layers,
        "d_head":       cfg.d_model // cfg.n_heads,
        "vocab_size":   vocab_size,
        "mode":         "standard",
        "tau":          1.5,
        "weight_tying": cfg.weight_tying,
        "dropout":      cfg.dropout,
    }
    return LanguageModel(model_cfg).to(device)


# ══════════════════════════════════════════════════════════════════════════════
# LOSS & EVALUATION
# ══════════════════════════════════════════════════════════════════════════════

def compute_bpc_loss(
    logits:     torch.Tensor,
    targets:    torch.Tensor,
    vocab_size: int,
    pad_id:     int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    criterion  = nn.CrossEntropyLoss(ignore_index=pad_id, reduction="none")
    per_token  = criterion(logits.view(-1, vocab_size), targets.view(-1)).view(targets.shape)
    valid_mask = targets != pad_id
    loss       = per_token.sum() / valid_mask.sum().clamp_min(1.0)
    return loss, per_token, valid_mask


@torch.no_grad()
def evaluate_bpc(model: LanguageModel, dataloader: DataLoader, vocab_size: int, pad_id: int, device: torch.device) -> float:
    model.eval()
    total_loss, total_chars = 0.0, 0.0

    for batch in dataloader:
        inputs  = batch["input_ids"].to(device)
        mask    = batch["attn_mask"].to(device)
        targets = batch["targets"].to(device)

        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            logits = model(inputs, mask)
            _, per_token, valid_mask = compute_bpc_loss(logits, targets, vocab_size, pad_id)

        total_loss  += (per_token * valid_mask).sum().item()
        total_chars += batch["char_lens"].sum().item()

    return total_loss / (max(total_chars, 1e-9) * math.log(2))


def train_one_epoch(
    model:       LanguageModel,
    optimizer:   torch.optim.Optimizer,
    dataloader:  DataLoader,
    vocab_size:  int,
    pad_id:      int,
    device:      torch.device,
    epoch:       int,
    total_epochs: int,
    grad_clip:   float,
    log_every:   int,
    scaler:      Optional[torch.amp.GradScaler],
) -> float:
    model.train()
    total_loss, total_chars = 0.0, 0.0

    for step, batch in enumerate(dataloader):
        inputs  = batch["input_ids"].to(device)
        mask    = batch["attn_mask"].to(device)
        targets = batch["targets"].to(device)
        optimizer.zero_grad()

        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            logits = model(inputs, mask)
            loss, per_token, valid_mask = compute_bpc_loss(logits, targets, vocab_size, pad_id)

        if scaler:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()

        batch_loss  = (per_token.detach() * valid_mask).sum().item()
        batch_chars = batch["char_lens"].sum().item()
        total_loss  += batch_loss
        total_chars += batch_chars

        if step % log_every == 0 and batch_chars > 0:
            step_bpc = batch_loss / (batch_chars * math.log(2))
            print(f"  Epoch {epoch}/{total_epochs} | step {step:>5}/{len(dataloader)} | batch BPC: {step_bpc:.4f}")

    return total_loss / (max(total_chars, 1e-9) * math.log(2))


# ══════════════════════════════════════════════════════════════════════════════
# TRAINING LOOP
# ══════════════════════════════════════════════════════════════════════════════

def _run_training_loop(
    train_dl:   DataLoader,
    valid_dl:   DataLoader,
    vocab_size: int,
    pad_id:     int,
    exp:        ExpConfig,
    epochs:     int,
    device:     torch.device,
    args:       argparse.Namespace,
    is_final:   bool = False,
    ckpt_info:  Optional[Dict] = None,
) -> Tuple[List[float], List[float], float]:

    model     = build_model(vocab_size, exp, device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=exp.lr, weight_decay=exp.weight_decay)
    eta_min   = exp.lr * (0.05 if is_final else 0.1)
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs, eta_min=eta_min)
    scaler    = torch.amp.GradScaler("cuda") if device.type == "cuda" else None

    train_hist, valid_hist = [], []
    best_val_bpc = float("inf")
    no_improve   = 0

    for epoch in range(1, epochs + 1):
        train_bpc = train_one_epoch(
            model, optimizer, train_dl, vocab_size, pad_id,
            device, epoch, epochs, args.grad_clip, args.log_every, scaler,
        )
        scheduler.step()
        val_bpc = evaluate_bpc(model, valid_dl, vocab_size, pad_id, device)

        train_hist.append(train_bpc)
        valid_hist.append(val_bpc)

        improved = val_bpc < best_val_bpc
        if improved:
            best_val_bpc, no_improve = val_bpc, 0
            if is_final and ckpt_info:
                torch.save({
                "epoch":        epoch,
                "model_state":  model.state_dict(),
                "val_bpc":      val_bpc,
                "config":        model.config,      
                "tokenizer":    ckpt_info.get("tokenizer"),
            }, args.ckpt_dir / "best_model.pt")
        else:
            no_improve += 1

        marker = "✓" if improved else ""
        print(f"  Epoch {epoch:>2}/{epochs} | Train BPC: {train_bpc:.4f} | Val BPC: {val_bpc:.4f}  {marker}")

        if not improved and is_final and no_improve >= args.patience:
            print(f"  Early stopping at epoch {epoch}.")
            break

    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return valid_hist, train_hist, best_val_bpc


# ══════════════════════════════════════════════════════════════════════════════
# EXPERIMENT RUNNERS
# ══════════════════════════════════════════════════════════════════════════════

def run_grid_search(
    train_dl:   DataLoader,
    valid_dl:   DataLoader,
    vocab_size: int,
    pad_id:     int,
    device:     torch.device,
    args:       argparse.Namespace,
) -> ExpConfig:
    print(f"\n{'='*60}\n  HYPERPARAMETER GRID SEARCH  ({len(GRID_CONFIGS)} configs)\n{'='*60}")

    all_results: Dict[str, List[float]] = {}
    summary: List[Dict] = []

    best_bpc = float("inf")
    best_exp = GRID_CONFIGS[0]

    for i, exp in enumerate(GRID_CONFIGS, 1):
        print(f"\n[{i}/{len(GRID_CONFIGS)}] {exp.label}")
        val_hist, _, best_val = _run_training_loop(
            train_dl, valid_dl, vocab_size, pad_id, exp,
            args.tune_epochs, device, args,
        )
        all_results[exp.label] = val_hist
        summary.append({"label": exp.label, "best_val_bpc": best_val, **asdict(exp)})

        if best_val < best_bpc:
            best_bpc = best_val
            best_exp = exp

    # Print ranked summary table
    summary.sort(key=lambda r: r["best_val_bpc"])
    print(f"\n{'='*60}\n  GRID SEARCH RESULTS (ranked)\n{'='*60}")
    print(f"  {'Rank':<5} {'BPC':>8}  Label")
    for rank, row in enumerate(summary, 1):
        marker = " ← best" if rank == 1 else ""
        print(f"  {rank:<5} {row['best_val_bpc']:>8.4f}  {row['label']}{marker}")

    _save_plot_data(all_results, "Validation BPC — Grid Search", args.plot_dir / "grid_search_bpc.png")
    _save_plot_data({r["label"]: [r["best_val_bpc"]] for r in summary}, "Grid Search Summary", args.plot_dir / "grid_search_summary.png")

    # Save full summary JSON for offline analysis
    with open(args.plot_dir / "grid_search_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=4)

    print(f"\n  Best config: {best_exp.label}  (Val BPC = {best_bpc:.4f})")
    return best_exp


def compare_tokenizers(
    tok_paths: Dict[str, Path],
    best_exp:  ExpConfig,
    device:    torch.device,
    args:      argparse.Namespace,
) -> Tuple[Dict[str, List[float]], str]:
    print(f"\n{'='*60}\n  TOKENIZER COMPARISON\n{'='*60}")
    results: Dict[str, List[float]] = {}

    for tok_name, tok_path in tok_paths.items():
        tok = BPETokenizer()
        tok.load(str(tok_path))
        pad_id     = tok.pad_id if tok.pad_id is not None else 0
        vocab_size = len(tok.decoding)
        print(f"\n── Tokenizer: {tok_name} (vocab_size={vocab_size})")

        train_dl, valid_dl = build_loaders(tok, args)
        val_hist, _, _ = _run_training_loop(
            train_dl, valid_dl, vocab_size, pad_id, best_exp,
            args.tune_epochs, device, args,
        )
        results[tok_name] = val_hist

    best_tok = min(results, key=lambda k: min(results[k]))
    _save_plot_data(
        {f"vocab={k}": v for k, v in results.items()},
        "Tokenizer Comparison",
        args.plot_dir / "tokenizer_comparison_bpc.png",
    )
    return results, best_tok


def final_train(
    best_tok_name: str,
    tok_paths:     Dict[str, Path],
    best_exp:      ExpConfig,
    device:        torch.device,
    args:          argparse.Namespace,
) -> None:
    print(f"\n{'='*60}\n  FINAL TRAINING  —  tokenizer={best_tok_name}  config={best_exp.label}\n{'='*60}\n")

    tok = BPETokenizer()
    tok.load(str(tok_paths[best_tok_name]))
    pad_id     = tok.pad_id if tok.pad_id is not None else 0
    vocab_size = len(tok.decoding)

    train_dl, valid_dl = build_loaders(tok, args)
    ckpt_info = {"arch": asdict(best_exp), "tokenizer": best_tok_name}

    val_hist, train_hist, _ = _run_training_loop(
        train_dl, valid_dl, vocab_size, pad_id, best_exp,
        args.final_epochs, device, args,
        is_final=True, ckpt_info=ckpt_info,
    )

    _save_plot_data(
        {"Train BPC": train_hist, "Validation BPC": val_hist},
        "Final Model BPC",
        args.plot_dir / "final_model_bpc.png",
    )


# ══════════════════════════════════════════════════════════════════════════════
# UTILITIES
# ══════════════════════════════════════════════════════════════════════════════

def _save_plot_data(data: Dict, title: str, save_path: Path) -> None:
    json_path = save_path.with_suffix(".json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump({"title": title, "data": data}, f, indent=4)
    print(f"  [INFO] Saved plot data → {json_path}")


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True

    args   = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} | Repo: {ROOT_DIR}")

    # ── Tokenizers ────────────────────────────────────────────────────────────
    tok_paths = train_tokenizers(args)

    # ── Grid search (uses smallest tokenizer as proxy) ───────────────────────
    proxy_label = str(min(VOCAB_SIZES))
    print(f"\n[INFO] Using tokenizer '{proxy_label}' as proxy for grid search.")

    tok_proxy  = BPETokenizer()
    tok_proxy.load(str(tok_paths[proxy_label]))
    pad_proxy    = tok_proxy.pad_id if tok_proxy.pad_id is not None else 0
    vocab_proxy  = len(tok_proxy.decoding)
    train_dl_px, valid_dl_px = build_loaders(tok_proxy, args)

    best_exp = run_grid_search(train_dl_px, valid_dl_px, vocab_proxy, pad_proxy, device, args)

    # ── Tokenizer comparison ─────────────────────────────────────────────────
    _, best_tok_name = compare_tokenizers(tok_paths, best_exp, device, args)

    # ── Final training ────────────────────────────────────────────────────────
    final_train(best_tok_name, tok_paths, best_exp, device, args)