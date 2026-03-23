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
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any

import torch
import torch.nn as nn
from torch.nn.utils.rnn import pad_sequence
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, Dataset

from partb.bpe_tokenizer import BPETokenizer
from parta.model import LanguageModel

# Go 2 levels up to get ROOT_DIR
ROOT_DIR = Path(__file__).resolve().parent.parent

PAD_ID = 0
# ══════════════════════════════════════════════════════════════════════════════
# CLI & PATHS
# ══════════════════════════════════════════════════════════════════════════════

def parse_args():
    p = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)

    p.add_argument("--output_dir",   type=Path,  default=None)
    p.add_argument("--train_file",   type=Path,  default=ROOT_DIR / "data" / "train.txt")
    p.add_argument("--valid_file",   type=Path,  default=ROOT_DIR / "data" / "valid.txt")
    p.add_argument("--corpus_file",  type=Path,  default=ROOT_DIR / "data" / "tokenizer_corpus.txt")
    p.add_argument("--tokenizer_path",type=Path, default=None)
    p.add_argument("--batch_size",   type=int,   default=32)
    p.add_argument("--max_seq_len",  type=int,   default=512)
    p.add_argument("--tune_epochs",  type=int,   default=12)
    p.add_argument("--final_epochs", type=int,   default=24)
    p.add_argument("--patience",     type=int,   default=3)
    p.add_argument("--grad_clip",    type=float, default=1.0)
    p.add_argument("--log_every",    type=int,   default=200)
    
    # Kept as fallback, but now overridden by grid search config
    p.add_argument("--bpe_dropout",  type=float, default=0.1) 
    p.add_argument("--vocab_sizes",  type=int,   default=[3500,4250,5250], nargs="+")

    args = p.parse_args()

    out = args.output_dir.resolve() if args.output_dir else (ROOT_DIR / "outputs")
    args.output_dir = out
    args.tok_dir    = out / "tokenizers"
    args.ckpt_dir   = out / "checkpoints"
    args.plot_dir   = out / "plots"

    for d in (args.tok_dir, args.ckpt_dir, args.plot_dir):
        d.mkdir(parents=True, exist_ok=True)

    return args


# ══════════════════════════════════════════════════════════════════════════════
# EXPERIMENT CONFIG
# ══════════════════════════════════════════════════════════════════════════════

def create_config(lr: float, d_model: int, n_heads: int, n_layers: int, 
                  weight_tying: bool, dropout: float, weight_decay: float, 
                  bpe_dropout: float, label: str = "") -> Dict[str, Any]:
    """Helper to generate config dictionaries for grid search.
    vocab_size is intentionally excluded — it is injected at runtime from the tokenizer.
    """
    if d_model % n_heads != 0:
        raise ValueError(f"d_model={d_model} must be divisible by n_heads={n_heads}")
    
    if not label:
        wt = "WT" if weight_tying else "noWT"
        label = (f"lr={lr:.0e}|d={d_model}|L={n_layers}|{wt}|"
                 f"do={dropout}|wd={weight_decay}|bpe={bpe_dropout}")
        
    return {
        "lr":           lr,
        "d_model":      d_model,
        "n_heads":      n_heads,
        "n_layers":     n_layers,
        "weight_tying": weight_tying,
        "dropout":      dropout,
        "weight_decay": weight_decay,
        "bpe_dropout":  bpe_dropout, # Added to track token regularization
        "label":        label,
        "mode":         "standard",
    }

# NEW EXPERIMENTS
GRID_CONFIGS: List[Dict[str, Any]] = [
    # ── Baseline (Control) ───────────────────────────────────────────────────
    create_config(lr=1e-3, d_model=256, n_heads=4, n_layers=4, weight_tying=True, dropout=0.1, weight_decay=0.01, bpe_dropout=0, label="baseline|d=256"),

    # ── 1. Weight Tying on Larger Models ─────────────────────────────────────
    create_config(lr=1e-3, d_model=384, n_heads=6, n_layers=4, weight_tying=True,  dropout=0.1, weight_decay=0.01, bpe_dropout=0, label="wt|d=384|WT"),
    create_config(lr=1e-3, d_model=384, n_heads=6, n_layers=4, weight_tying=False, dropout=0.1, weight_decay=0.01, bpe_dropout=0, label="wt|d=384|noWT"),
    create_config(lr=1e-3, d_model=512, n_heads=8, n_layers=4, weight_tying=True,  dropout=0.1, weight_decay=0.01, bpe_dropout=0, label="wt|d=512|WT"),
    create_config(lr=1e-3, d_model=512, n_heads=8, n_layers=4, weight_tying=False, dropout=0.1, weight_decay=0.01, bpe_dropout=0, label="wt|d=512|noWT"),

    # ── 2. Isolate: Normal Dropout (keeping wd=0.01, bpe=0.1 constant) ───────
    create_config(lr=1e-3, d_model=256, n_heads=4, n_layers=4, weight_tying=True, dropout=0.0, weight_decay=0.01, bpe_dropout=0, label="drop|do=0.0"),
    create_config(lr=1e-3, d_model=256, n_heads=4, n_layers=4, weight_tying=True, dropout=0.2, weight_decay=0.01, bpe_dropout=0, label="drop|do=0.2"),
    create_config(lr=1e-3, d_model=256, n_heads=4, n_layers=4, weight_tying=True, dropout=0.3, weight_decay=0.01, bpe_dropout=0, label="drop|do=0.3"),

    # ── 3. Isolate: Weight Decay (keeping do=0.1, bpe=0.1 constant) ──────────
    create_config(lr=1e-3, d_model=256, n_heads=4, n_layers=4, weight_tying=True, dropout=0.1, weight_decay=0.0,  bpe_dropout=0, label="wd|wd=0.0"),
    create_config(lr=1e-3, d_model=256, n_heads=4, n_layers=4, weight_tying=True, dropout=0.1, weight_decay=0.05, bpe_dropout=0, label="wd|wd=0.05"),
    create_config(lr=1e-3, d_model=256, n_heads=4, n_layers=4, weight_tying=True, dropout=0.1, weight_decay=0.1,  bpe_dropout=0., label="wd|wd=0.1"),

    # ── 4. Isolate: BPE Dropout (keeping do=0.1, wd=0.01 constant) ───────────
    create_config(lr=1e-3, d_model=384, n_heads=6, n_layers=4, weight_tying=True, dropout=0.1, weight_decay=0.01, bpe_dropout=0.0, label="bpe|bpe=0.0"),
    create_config(lr=1e-3, d_model=384, n_heads=6, n_layers=4, weight_tying=True, dropout=0.1, weight_decay=0.01, bpe_dropout=0.2, label="bpe|bpe=0.2"),
    create_config(lr=1e-3, d_model=384, n_heads=6, n_layers=4, weight_tying=True, dropout=0.1, weight_decay=0.01, bpe_dropout=0.1, label="bpe|bpe=0.2"),


    # ── 5. Aggressive Learning Rate (3e-3) ───────────────────────────────────
    create_config(lr=5e-3, d_model=256, n_heads=4, n_layers=4, weight_tying=True, dropout=0.1, weight_decay=0.01, bpe_dropout=0, label="lr|lr=3e-3|d=256"),
    create_config(lr=5e-3, d_model=384, n_heads=6, n_layers=4, weight_tying=True, dropout=0.1, weight_decay=0.01, bpe_dropout=0, label="lr|lr=3e-3|d=384"),
]


# ══════════════════════════════════════════════════════════════════════════════
# TOKENIZERS
# ══════════════════════════════════════════════════════════════════════════════

def train_tokenizers(output_dir, corpus_path, vocab_sizes):
    tok_paths = {}
    corpus = corpus_path.read_text(encoding="utf-8")
    for vs in vocab_sizes:
        print(f"  • Training tokenizer with vocab size {vs}...")
        save_path = output_dir / f"tokenizer_{vs}"
        if save_path.exists():
            print("    tokenizer already exists, skipping training.")
        else:
            tok = BPETokenizer(vs)
            tok.train(corpus)
            tok.save(save_path)
        tok_paths[str(vs)] = save_path
    return tok_paths


# ══════════════════════════════════════════════════════════════════════════════
# DATASET & LOADERS
# ══════════════════════════════════════════════════════════════════════════════

class TextDataset(Dataset):
    def __init__(self, file_path: Path, tokenizer: BPETokenizer, max_seq_len: int, bpe_dropout: float = 0.0):
        self.tokenizer   = tokenizer
        self.pad_id      = PAD_ID  
        self.bpe_dropout = bpe_dropout
        self.max_seq_len = max_seq_len
        with open(file_path, encoding="utf-8") as f:
            self.lines = [ln.strip() for ln in f if ln.strip()]

    def __len__(self) -> int:
        return len(self.lines)

    def __getitem__(self, idx: int) -> Dict:
        raw_line  = self.lines[idx]
        token_ids = self.tokenizer.encode(raw_line, sos_and_eos=False, dropout=self.bpe_dropout)

        if len(token_ids) < 2:
            token_ids = [self.pad_id, self.pad_id]
            char_len  = 0
        elif len(token_ids) > self.max_seq_len + 1:
            token_ids = token_ids[:self.max_seq_len + 1]
            char_len  = len(self.tokenizer.decode(token_ids[1:]))
        else:
            char_len = len(raw_line) - len(self.tokenizer.decode([token_ids[0]]))

        return {
            "input_ids": torch.tensor(token_ids[:-1], dtype=torch.long),
            "attn_mask": torch.ones(len(token_ids) - 1, dtype=torch.long),
            "targets":   torch.tensor(token_ids[1:],  dtype=torch.long),
            "char_len":  char_len,
        }

    def build_loader(self, batch_size: int, shuffle: bool) -> DataLoader:
        nw = 0 if sys.platform == "win32" else min(8, (os.cpu_count() or 4) - 1)

        def collate(batch):
            return {
                "input_ids": pad_sequence([b["input_ids"] for b in batch], batch_first=True, padding_value=self.pad_id),
                "attn_mask": pad_sequence([b["attn_mask"] for b in batch], batch_first=True, padding_value=0),
                "targets":   pad_sequence([b["targets"]   for b in batch], batch_first=True, padding_value=self.pad_id),
                "char_lens": torch.tensor([b["char_len"]  for b in batch], dtype=torch.float),
            }

        return DataLoader(self, batch_size=batch_size, shuffle=shuffle, collate_fn=collate, num_workers=nw, pin_memory=True)


# ══════════════════════════════════════════════════════════════════════════════
# LOSS & TRAINER
# ══════════════════════════════════════════════════════════════════════════════

def compute_bpc_loss(logits: torch.Tensor, targets: torch.Tensor, vocab_size: int):
    criterion  = nn.CrossEntropyLoss(ignore_index=PAD_ID, reduction="none")
    per_token  = criterion(logits.view(-1, vocab_size), targets.view(-1)).view(targets.shape)
    valid_mask = targets != PAD_ID
    loss       = per_token.sum() / valid_mask.sum().clamp_min(1.0)
    return loss, per_token, valid_mask


class Trainer:
    def __init__(self, config, vocab_size, epochs, device, args):
        self.device    = device
        self.epochs    = epochs
        self.args      = args

        # Inject vocab_size from tokenizer before passing config to the model
        model_cfg = config.copy()
        model_cfg["vocab_size"] = vocab_size

        self.model = LanguageModel(model_cfg).to(device)

        # Read optimization parameters straight from our config dictionary
        lr           = config["lr"]
        weight_decay = config.get("weight_decay", 0.01)

        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=weight_decay)
        self.scaler    = torch.amp.GradScaler("cuda") if device.type == "cuda" else None
        self._lr       = lr  # kept for scheduler eta_min calculation

    def _forward_bpc(self, inputs, mask, targets):
        with torch.autocast(device_type=inputs.device.type, dtype=torch.float16, enabled=inputs.is_cuda):
            logits = self.model(inputs, mask)
            return compute_bpc_loss(logits, targets, self.model.vocab_size)

    def _run_bpc_loop(self, dataloader, step_fn=None) -> float:
        total_loss, total_chars = 0.0, 0.0
        for step, batch in enumerate(dataloader):
            inputs  = batch["input_ids"].to(self.device)
            mask    = batch["attn_mask"].to(self.device)
            targets = batch["targets"].to(self.device)

            loss, per_token, valid_mask = self._forward_bpc(inputs, mask, targets)

            batch_loss  = (per_token.detach() * valid_mask).sum().item()
            batch_chars = batch["char_lens"].sum().item()
            total_loss  += batch_loss
            total_chars += batch_chars

            if step_fn:
                step_fn(loss, step, batch_loss, batch_chars)

        return total_loss / (max(total_chars, 1e-9) * math.log(2))

    def _train_epoch(self, dataloader, epoch) -> float:
        self.model.train()

        def step_fn(loss, step, batch_loss, batch_chars):
            if self.scaler:
                self.scaler.scale(loss).backward()
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.args.grad_clip)
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.args.grad_clip)
                self.optimizer.step()
            self.optimizer.zero_grad()

            if step % self.args.log_every == 0 and batch_chars > 0:
                step_bpc = batch_loss / (batch_chars * math.log(2))
                print(f"  Epoch {epoch}/{self.epochs} | step {step:>5}/{len(dataloader)} | batch BPC: {step_bpc:.4f}")

        return self._run_bpc_loop(dataloader, step_fn=step_fn)

    def _evaluate(self, dataloader) -> float:
        self.model.eval()
        with torch.no_grad():
            return self._run_bpc_loop(dataloader)

    def fit(self, train_dl, valid_dl, is_final=False, ckpt_info=None):
        eta_min   = self._lr * (0.05 if is_final else 0.1)
        scheduler = CosineAnnealingLR(self.optimizer, T_max=self.epochs, eta_min=eta_min)

        train_hist, valid_hist = [], []
        best_val_bpc = float("inf")
        no_improve   = 0

        for epoch in range(1, self.epochs + 1):
            train_bpc = self._train_epoch(train_dl, epoch)
            scheduler.step()
            val_bpc = self._evaluate(valid_dl)

            train_hist.append(train_bpc)
            valid_hist.append(val_bpc)

            improved = val_bpc < best_val_bpc
            if improved:
                best_val_bpc, no_improve = val_bpc, 0
                if is_final and ckpt_info:
                    torch.save({
                        "epoch":       epoch,
                        "model_state": self.model.state_dict(),
                        "val_bpc":     val_bpc,
                        "config":      self.model.config,
                        "tokenizer":   ckpt_info.get("tokenizer"),
                    }, self.args.ckpt_dir / "best_model.pt")
            else:
                no_improve += 1

            marker = "✓" if improved else ""
            print(f"  Epoch {epoch:>2}/{self.epochs} | Train BPC: {train_bpc:.4f} | Val BPC: {val_bpc:.4f}  {marker}")

            if is_final and no_improve >= self.args.patience:
                print(f"  Early stopping at epoch {epoch}.")
                break

        del self.model
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

        return valid_hist, train_hist, best_val_bpc


# ══════════════════════════════════════════════════════════════════════════════
# EXPERIMENT RUNNERS
# ══════════════════════════════════════════════════════════════════════════════

def run_grid_search(tokenizer, device, args) -> Dict[str, Any]:
    print(f"\n{'='*60}\n  HYPERPARAMETER GRID SEARCH  ({len(GRID_CONFIGS)} configs)\n{'='*60}")

    # Validation dataloader is shared (validation should never have BPE dropout)
    valid_dl = TextDataset(args.valid_file, tokenizer, args.max_seq_len, bpe_dropout=0.0).build_loader(args.batch_size, shuffle=False)

    all_results: Dict[str, List[float]] = {}
    summary: List[Dict] = []
    best_bpc    = float("inf")
    best_config = GRID_CONFIGS[0]

    for i, config in enumerate(GRID_CONFIGS, 1):
        label = config["label"]
        print(f"\n[{i}/{len(GRID_CONFIGS)}] {label}")

        # Re-initialize training dataloader inside the loop to inject the config's BPE dropout
        current_bpe_dropout = config.get("bpe_dropout", args.bpe_dropout)
        train_dl = TextDataset(
            args.train_file, tokenizer, args.max_seq_len, bpe_dropout=current_bpe_dropout
        ).build_loader(args.batch_size, shuffle=True)

        val_hist, _, best_val = Trainer(config, tokenizer.get_vocab_size(), args.tune_epochs, device, args).fit(train_dl, valid_dl)
        all_results[label] = val_hist
        summary.append({"label": label, "best_val_bpc": best_val, **config})

        if best_val < best_bpc:
            best_bpc    = best_val
            best_config = config

    # Print ranked summary table
    summary.sort(key=lambda r: r["best_val_bpc"])
    print(f"\n{'='*60}\n  GRID SEARCH RESULTS (ranked)\n{'='*60}")
    print(f"  {'Rank':<5} {'BPC':>8}  Label")
    for rank, row in enumerate(summary, 1):
        marker = " ← best" if rank == 1 else ""
        print(f"  {rank:<5} {row['best_val_bpc']:>8.4f}  {row['label']}{marker}")

    _save_plot_data(all_results, "Validation BPC — Grid Search", args.plot_dir / "grid_search_bpc.png")
    _save_plot_data({r["label"]: [r["best_val_bpc"]] for r in summary}, "Grid Search Summary", args.plot_dir / "grid_search_summary.png")

    with open(args.plot_dir / "grid_search_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=4)

    print(f"\n  Best config: {best_config['label']}  (Val BPC = {best_bpc:.4f})")
    return best_config


def compare_tokenizers(tok_paths, best_config, device, args) -> Tuple[Dict[str, List[float]], str]:
    print(f"\n{'='*60}\n  TOKENIZER COMPARISON\n{'='*60}")
    results: Dict[str, List[float]] = {}
    
    current_bpe_dropout = best_config.get("bpe_dropout", args.bpe_dropout)

    for tok_name, tok_path in tok_paths.items():
        tok = BPETokenizer()
        tok.load(str(tok_path))
        print(f"\n── Tokenizer: {tok_name} (vocab_size={tok.get_vocab_size()})")

        train_dl = TextDataset(args.train_file, tok, args.max_seq_len, bpe_dropout=current_bpe_dropout).build_loader(args.batch_size, shuffle=True)
        valid_dl = TextDataset(args.valid_file, tok, args.max_seq_len, bpe_dropout=0.0).build_loader(args.batch_size, shuffle=False)

        val_hist, _, _ = Trainer(best_config, tok.get_vocab_size(), args.tune_epochs, device, args).fit(train_dl, valid_dl)
        results[tok_name] = val_hist

    best_tok = min(results, key=lambda k: min(results[k]))
    _save_plot_data(
        {f"vocab={k}": v for k, v in results.items()},
        "Tokenizer Comparison",
        args.plot_dir / "tokenizer_comparison_bpc.png",
    )
    return results, best_tok


def final_train(best_tok_name, tok_paths, best_config, device, args) -> None:
    print(f"\n{'='*60}\n  FINAL TRAINING  —  tokenizer={best_tok_name}  config={best_config['label']}\n{'='*60}\n")

    tok = BPETokenizer()
    tok.load(str(tok_paths[best_tok_name]))
    
    current_bpe_dropout = best_config.get("bpe_dropout", args.bpe_dropout)

    train_dl = TextDataset(args.train_file, tok, args.max_seq_len, bpe_dropout=current_bpe_dropout).build_loader(args.batch_size, shuffle=True)
    valid_dl = TextDataset(args.valid_file, tok, args.max_seq_len, bpe_dropout=0.0).build_loader(args.batch_size, shuffle=False)

    val_hist, train_hist, _ = Trainer(
        best_config, tok.get_vocab_size(), args.final_epochs, device, args,
    ).fit(train_dl, valid_dl, is_final=True, ckpt_info={"tokenizer": best_tok_name})

    _save_plot_data(
        {"Train BPC": train_hist, "Validation BPC": val_hist},
        "Final Model BPC",
        args.plot_dir / "final_model_bpc.png",
    )


def _save_plot_data(data: Dict, title: str, save_path: Path) -> None:
    json_path = save_path.with_suffix(".json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump({"title": title, "data": data}, f, indent=4)
    print(f"  [INFO] Saved plot data → {json_path}")


if __name__ == "__main__":
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True

    args   = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} | Repo: {ROOT_DIR}")

    # ── Tokenizers ────────────────────────────────────────────────────────────
    tok_paths = train_tokenizers(args.tok_dir, args.corpus_file, args.vocab_sizes)

    # ── Grid search (uses smallest tokenizer as proxy) ───────────────────────
    proxy_label = str(args.vocab_sizes[0])
    print(f"\n[INFO] Using tokenizer '{proxy_label}' as proxy for grid search.")

    tok_proxy = BPETokenizer()
    tok_proxy.load(str(tok_paths[proxy_label]))

    best_config = run_grid_search(tok_proxy, device, args)

    # ── Tokenizer comparison ─────────────────────────────────────────────────
    _, best_tok_name = compare_tokenizers(tok_paths, best_config, device, args)

    # ── Final training ────────────────────────────────────────────────────────
    final_train(best_tok_name, tok_paths, best_config, device, args)