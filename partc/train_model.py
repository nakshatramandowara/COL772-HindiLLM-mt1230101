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
    p.add_argument("--tokenizer_path",type=Path, required=True)
    p.add_argument("--batch_size",   type=int,   default=32)
    p.add_argument("--max_seq_len",  type=int,   default=512)
    p.add_argument("--final_epochs", type=int,   default=12)
    p.add_argument("--patience",     type=int,   default=3)
    p.add_argument("--grad_clip",    type=float, default=1.0)
    
    # Kept as fallback, but now overridden by grid search config
    p.add_argument("--bpe_dropout",  type=float, default=0) 
    args = p.parse_args()

    # Ensure the parent directory for the model path exists
    args.output_model_path = args.output_model_path.resolve()
    args.output_model_path.parent.mkdir(parents=True, exist_ok=True)

    return args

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

    def _run_epoch(self, dataloader, is_train=False):
        self.model.train() if is_train else self.model.eval()
        criterion = nn.CrossEntropyLoss(ignore_index=PAD_ID, reduction="none")
        
        total_loss, total_chars = 0.0, 0.0

        with torch.set_grad_enabled(is_train):
            for batch in dataloader:
                inputs  = batch["input_ids"].to(self.device)
                mask    = batch["attn_mask"].to(self.device)
                targets = batch["targets"].to(self.device)

                with torch.autocast(device_type=self.device.type, dtype=torch.float16, enabled=self.device.type == "cuda"):
                    logits = self.model(inputs, mask)
                    per_token  = criterion(logits.view(-1, self.model.vocab_size), targets.view(-1)).view(targets.shape)
                    valid_mask = targets != PAD_ID
                    loss = per_token.sum() / valid_mask.sum().clamp_min(1.0)

                total_loss += (per_token.detach() * valid_mask).sum().item()
                total_chars += batch["char_lens"].sum().item()

                if is_train:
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

        return total_loss / (max(total_chars, 1e-9) * math.log(2))
    
    def fit(self, train_dl, valid_dl):
        eta_min   = self._lr * 0.1
        scheduler = CosineAnnealingLR(self.optimizer, T_max=self.epochs, eta_min=eta_min)

        best_val_bpc = float("inf")
        no_improve   = 0

        for epoch in range(1, self.epochs + 1):
            train_bpc = self._run_epoch(train_dl, is_train=True)
            scheduler.step()
            val_bpc = self._run_epoch(valid_dl, is_train=False)

            improved = val_bpc < best_val_bpc
            if improved:
                best_val_bpc, no_improve = val_bpc, 0
                torch.save({"epoch":epoch,"model_state": self.model.state_dict(),
                    "val_bpc":     val_bpc,
                    "config":      self.model.config,}, self.args.output_model_path)
            else:
                no_improve += 1

            marker = "✓" if improved else ""
            print(f"  Epoch {epoch:>2}/{self.epochs} | Train BPC: {train_bpc:.4f} | Val BPC: {val_bpc:.4f}  {marker}")

            if no_improve >= self.args.patience:
                print(f"  Early stopping at epoch {epoch}.")
                break

        del self.model
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

        return best_val_bpc


if __name__ == "__main__":
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True

    args   = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} | Repo: {ROOT_DIR}")

    tokenizer_path = args.tokenizer_path
    tok = BPETokenizer()
    tok.load(str(tokenizer_path))
    CONFIG = {"lr": 1e-3, "d_model": 384, "n_heads": 6, "n_layers": 6,
    "weight_tying": True, "dropout": 0, "weight_decay": 0.3,
    "bpe_dropout": 0.05, "label": "wt|d=384|wd=0.3", "mode": "standard"} 

    current_bpe_dropout = CONFIG.get("bpe_dropout", args.bpe_dropout)

    train_dl = TextDataset(args.train_path, tok, args.max_seq_len, bpe_dropout=current_bpe_dropout).build_loader(args.batch_size, shuffle=True)
    valid_dl = TextDataset(args.valid_path, tok, args.max_seq_len, bpe_dropout=0.0).build_loader(args.batch_size, shuffle=False)

    Trainer(CONFIG, tok.get_vocab_size(), args.final_epochs, device, args).fit(train_dl, valid_dl)
