"""
COL772 — Hindi LLM · Part C  ·  Full training pipeline
=======================================================
Runs end-to-end on a local machine with AMP optimizations.
"""

import argparse
import math
import os
import sys
from pathlib import Path
from typing import Dict, List, Any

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

    p.add_argument("--output_model_path", type=Path,  default=ROOT_DIR / "outputs" / "best_model.pt")
    p.add_argument("--train_path",   type=Path,  default=ROOT_DIR / "data" / "train.txt")
    p.add_argument("--valid_path",   type=Path,  default=ROOT_DIR / "data" / "valid.txt")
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
    p.add_argument("--bpe_dropout",  type=float, default=0) 
    args = p.parse_args()

    # Ensure the parent directory for the model path exists
    args.output_model_path = args.output_model_path.resolve()
    args.output_model_path.parent.mkdir(parents=True, exist_ok=True)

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
        "bpe_dropout":  bpe_dropout, 
        "label":        label,
        "mode":         "standard",
    }

GRID_CONFIGS: List[Dict[str, Any]] = [
    # ── Baseline (Control) ───────────────────────────────────────────────────
    create_config(lr=1e-3, d_model=64 ,n_heads=2, n_layers=2, weight_tying=True, dropout=0, weight_decay=0, bpe_dropout=0, label="baseline|d=256"),
]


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

        model_cfg = config.copy()
        model_cfg["vocab_size"] = vocab_size

        self.model = LanguageModel(model_cfg).to(device)

        lr           = config["lr"]
        weight_decay = config.get("weight_decay", 0.01)

        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=weight_decay)
        self.scaler    = torch.amp.GradScaler("cuda") if device.type == "cuda" else None
        self._lr       = lr  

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

    def fit(self, train_dl, valid_dl, is_final=False):
        eta_min   = self._lr * (0.05 if is_final else 0.1)
        scheduler = CosineAnnealingLR(self.optimizer, T_max=self.epochs, eta_min=eta_min)

        best_val_bpc = float("inf")
        no_improve   = 0

        for epoch in range(1, self.epochs + 1):
            train_bpc = self._train_epoch(train_dl, epoch)
            scheduler.step()
            val_bpc = self._evaluate(valid_dl)

            improved = val_bpc < best_val_bpc
            if improved:
                best_val_bpc, no_improve = val_bpc, 0
                if is_final:
                    torch.save({
                        "epoch":       epoch,
                        "model_state": self.model.state_dict(),
                        "val_bpc":     val_bpc,
                        "config":      self.model.config,
                    }, self.args.output_model_path)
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

        return best_val_bpc


def final_train(tokenizer_path, best_config, device, args) -> None:
    if not tokenizer_path or not Path(tokenizer_path).exists():
        raise FileNotFoundError("Valid --tokenizer_path is required. Please provide a path to your trained tokenizer.")
        
    print(f"\n{'='*60}\n  FINAL TRAINING  —  tokenizer={tokenizer_path}  config={best_config['label']}\n{'='*60}\n")

    tok = BPETokenizer()
    tok.load(str(tokenizer_path))
    
    current_bpe_dropout = best_config.get("bpe_dropout", args.bpe_dropout)

    train_dl = TextDataset(args.train_path, tok, args.max_seq_len, bpe_dropout=current_bpe_dropout).build_loader(args.batch_size, shuffle=True)
    valid_dl = TextDataset(args.valid_path, tok, args.max_seq_len, bpe_dropout=0.0).build_loader(args.batch_size, shuffle=False)

    Trainer(
        best_config, tok.get_vocab_size(), args.final_epochs, device, args,
    ).fit(train_dl, valid_dl, is_final=True)


if __name__ == "__main__":
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True

    args   = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} | Repo: {ROOT_DIR}")

    tokenizer_path = args.tokenizer_path
    CONFIG = GRID_CONFIGS[0]  

    final_train(tokenizer_path, CONFIG, device, args)