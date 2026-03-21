"""
COL772 — Hindi LLM · Part C  ·  Full training pipeline
=======================================================
Runs end-to-end on a local machine with AMP and torch.compile optimizations.
"""

import argparse
import itertools
import math
import os
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple


import torch
import torch.nn as nn
from torch.nn.utils.rnn import pad_sequence
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, Dataset

from partb.bpe_tokenizer import BPETokenizer
from parta.model import LanguageModel

# go 2 levels up to get ROOT_DIR 
ROOT_DIR = Path(__file__).resolve().parent.parent

# ══════════════════════════════════════════════════════════════════════════════
# CLI & PATHS
# ══════════════════════════════════════════════════════════════════════════════

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    
    p.add_argument("--output_dir", type=Path, default=None)
    p.add_argument("--train_file", type=Path, default=None)
    p.add_argument("--valid_file", type=Path, default=None)
    p.add_argument("--corpus_file", type=Path, default=None)
    
    p.add_argument("--batch_size", type=int, default=64) 
    p.add_argument("--max_seq_len", type=int, default=128)
    p.add_argument("--tune_epochs", type=int, default=5)
    p.add_argument("--final_epochs", type=int, default=10)
    p.add_argument("--patience", type=int, default=3)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--log_every", type=int, default=100)
    
    args = p.parse_args()
    
    args.train_file = args.train_file or (ROOT_DIR / "data" / "train.txt")
    args.valid_file = args.valid_file or (ROOT_DIR / "data" / "valid.txt")
    args.corpus_file = args.corpus_file or (ROOT_DIR / "data" / "tokenizer_corpus.txt")

    out = args.output_dir.resolve() if args.output_dir else (ROOT_DIR / "outputs")
    args.output_dir = out
    
    args.tok_dir = out / "tokenizers"
    args.ckpt_dir = out / "checkpoints"
    args.plot_dir = out / "plots"

    for d in (args.tok_dir, args.ckpt_dir, args.plot_dir):
        d.mkdir(parents=True, exist_ok=True)

    return args


# ══════════════════════════════════════════════════════════════════════════════
# TOKENIZERS & DATA
# ══════════════════════════════════════════════════════════════════════════════

VOCAB_SIZES = [1]

def train_tokenizers(args: argparse.Namespace) -> Dict[str, Path]:
    print(f"\n{'='*60}\n  TOKENIZER TRAINING\n{'='*60}")
    paths = {}
    
    for vs in VOCAB_SIZES:
        out_dir = args.tok_dir / f"tokenizer_{vs}"
        out_dir.mkdir(parents=True, exist_ok=True)
        print(f"── vocab_size={vs}  →  {out_dir}")

        tok = BPETokenizer(vocab_size=vs)
        tok.train(str(args.corpus_file)) 
        tok.save(str(out_dir))            

        paths[str(vs)] = out_dir
        
    return paths

class TextDataset(Dataset):
    def __init__(self, file_path: Path, tokenizer: "BPETokenizer", max_seq_len: int):
        self.tokenizer, self.max_seq_len = tokenizer, max_seq_len
        with open(file_path, encoding="utf-8") as f:
            self.lines = [ln.strip() for ln in f if ln.strip()]

    def __len__(self) -> int: return len(self.lines)

    def __getitem__(self, idx: int) -> Dict:
        raw_text = self.lines[idx]
        token_ids = self.tokenizer.encode(raw_text, sos_and_eos=False)[:self.max_seq_len + 1]
        
        input_ids = torch.tensor(token_ids[:-1], dtype=torch.long)
        targets = torch.tensor(token_ids[1:], dtype=torch.long)

        # O(1) character count, avoiding the expensive decoding loop
        char_len = len(raw_text)

        return {"input_ids": input_ids, "attn_mask": torch.ones_like(input_ids), "targets": targets, "char_len": char_len}

def build_loaders(tokenizer: "BPETokenizer", args: argparse.Namespace) -> Tuple[DataLoader, DataLoader]:
    pad_id = tokenizer.pad_id if tokenizer.pad_id is not None else 0
    nw = 0 if sys.platform == "win32" else min(8, (os.cpu_count() or 4) - 1)

    def collate(batch):
        return {
            "input_ids": pad_sequence([b["input_ids"] for b in batch], batch_first=True, padding_value=pad_id),
            "attn_mask": pad_sequence([b["attn_mask"] for b in batch], batch_first=True, padding_value=0),
            "targets":   pad_sequence([b["targets"]   for b in batch], batch_first=True, padding_value=pad_id),
            "char_lens": torch.tensor([b["char_len"]  for b in batch], dtype=torch.float),
        }

    return (
        DataLoader(TextDataset(args.train_file, tokenizer, args.max_seq_len), batch_size=args.batch_size, shuffle=True, collate_fn=collate, num_workers=nw, pin_memory=True),
        DataLoader(TextDataset(args.valid_file, tokenizer, args.max_seq_len), batch_size=args.batch_size, shuffle=False, collate_fn=collate, num_workers=nw, pin_memory=True)
    )

# ══════════════════════════════════════════════════════════════════════════════
# MODEL & TRAINING LOGIC
# ══════════════════════════════════════════════════════════════════════════════

def build_model(vocab_size: int, d_model: int, n_layers: int, device: torch.device) -> "LanguageModel":
    cfg = {"d_model": d_model, "n_heads": 4, "d_head": d_model // 4, "n_layers": n_layers, "vocab_size": vocab_size, "mode": "standard", "tau": 1.5}
    model = LanguageModel(cfg).to(device)
    
    if device.type == "cuda" and int(torch.__version__.split('.')[0]) >= 2:
        try:
            model = torch.compile(model)
        except Exception as e:
            print(f" [Warning] torch.compile failed: {e}")
            
    return model


def compute_bpc_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    vocab_size: int,
    pad_id: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Shared loss computation used by both training and evaluation.

    Returns:
        loss:          scalar cross-entropy over non-pad tokens (for backprop).
        per_token:     per-token loss tensor, same shape as targets.
        valid_mask:    bool mask — True for tokens that count toward BPC.
    """
    criterion = nn.CrossEntropyLoss(ignore_index=pad_id, reduction="none")
    per_token = criterion(logits.view(-1, vocab_size), targets.view(-1)).view(targets.shape)
    
    # Only mask padding. UNK and EOS are valid predictions and must be penalized.
    valid_mask = (targets != pad_id)
    loss = per_token.sum() / valid_mask.sum()
    
    return loss, per_token, valid_mask


@torch.no_grad()
def evaluate_bpc(model, dataloader, vocab_size, pad_id, device) -> float:
    model.eval()
    total_loss, total_chars = 0.0, 0.0

    for batch in dataloader:
        inputs  = batch["input_ids"].to(device)
        mask    = batch["attn_mask"].to(device)
        targets = batch["targets"].to(device)

        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            logits = model(inputs, mask)
            _, per_token_loss, valid_mask = compute_bpc_loss(logits, targets, vocab_size, pad_id)

        total_loss  += (per_token_loss * valid_mask).sum().item()
        total_chars += batch["char_lens"].sum().item()

    return total_loss / (total_chars * math.log(2))


def train_one_epoch(model, optimizer, dataloader, vocab_size, pad_id, device, epoch, total_epochs, grad_clip, log_every, scaler) -> float:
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
            print(f"  Epoch {epoch}/{total_epochs} | step {step:>5}/{len(dataloader)} | batch BPC: {batch_loss / (batch_chars * math.log(2)):.4f}")

    return total_loss / (total_chars * math.log(2))

# ══════════════════════════════════════════════════════════════════════════════
# EXPERIMENT RUNNERS
# ══════════════════════════════════════════════════════════════════════════════



def _run_training_loop(
    train_dl: DataLoader, 
    valid_dl: DataLoader, 
    vocab_size: int, 
    pad_id: int, 
    arch: Dict[str, int], 
    lr: float, 
    epochs: int, 
    device: torch.device, 
    args: argparse.Namespace, 
    is_final: bool = False, 
    ckpt_info: Optional[Dict] = None
) -> Tuple[List[float], List[float], float]:
    """Core training & evaluation loop used by all experiment stages."""
    
    model = build_model(vocab_size, arch["d_model"], arch["n_layers"], device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    
    # Final training uses a tighter eta_min schedule than tuning
    eta_min = lr * (0.05 if is_final else 0.1)
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs, eta_min=eta_min)
    scaler = torch.cuda.amp.GradScaler() if device.type == "cuda" else None

    train_hist, valid_hist = [], []
    best_val_bpc = float("inf")
    no_improve = 0

    for epoch in range(1, epochs + 1):
        train_bpc = train_one_epoch(model, optimizer, train_dl, vocab_size, pad_id, device, epoch, epochs, args.grad_clip, args.log_every, scaler)
        scheduler.step()
        val_bpc = evaluate_bpc(model, valid_dl, vocab_size, pad_id, device)
        
        train_hist.append(train_bpc)
        valid_hist.append(val_bpc)

        # Tracking and Checkpointing logic
        if val_bpc < best_val_bpc:
            best_val_bpc, no_improve = val_bpc, 0
            if is_final and ckpt_info:
                torch.save({"epoch": epoch, "model_state": model.state_dict(), "val_bpc": val_bpc, **ckpt_info}, args.ckpt_dir / "best_model.pt")
                print(f"Epoch {epoch:>2} | Train BPC: {train_bpc:.4f} | Val BPC: {val_bpc:.4f}  ✓ new best")
        else:
            no_improve += 1
            if is_final:
                print(f"Epoch {epoch:>2} | Train BPC: {train_bpc:.4f} | Val BPC: {val_bpc:.4f}")
                if no_improve >= args.patience:
                    print(f"\nEarly stopping at epoch {epoch}.")
                    break
        
        if not is_final:
            print(f"   Epoch {epoch}/{epochs}  Val BPC: {val_bpc:.4f}")

    # Memory Cleanup
    del model
    if device.type == "cuda": torch.cuda.empty_cache()

    return valid_hist, train_hist, best_val_bpc


# ══════════════════════════════════════════════════════════════════════════════
# EXPERIMENT RUNNERS
# ══════════════════════════════════════════════════════════════════════════════

def run_grid_search(train_dl, valid_dl, vocab_size, pad_id, device, args) -> Tuple[Dict, float]:
    print(f"\n{'='*60}\n  HYPERPARAMETER GRID SEARCH  (pruned)\n{'='*60}")
    best_bpc, best_arch, best_lr = float("inf"), None, None
    results = {}

    for lr, d_m, n_l in itertools.product([1e-3, 1e-4], [128, 192], [4, 6, 8]):
        tag = f"LR={lr} | d={d_m} | L={n_l}"
        print(f"\n→ {tag}")
        
        arch = {"d_model": d_m, "n_layers": n_l}
        val_hist, _, best_val = _run_training_loop(train_dl, valid_dl, vocab_size, pad_id, arch, lr, args.tune_epochs, device, args)
        results[tag] = val_hist
        
        if best_val < best_bpc:
            best_bpc, best_arch, best_lr = best_val, arch, lr

    _plot_lines(results, "Validation BPC — Grid Search", args.plot_dir / "grid_search_bpc.png", args.tune_epochs)
    return best_arch, best_lr


def compare_tokenizers(tok_paths, arch, lr, device, args) -> Tuple[Dict[str, List[float]], str]:
    print(f"\n{'='*60}\n  TOKENIZER COMPARISON\n{'='*60}")
    results = {}

    for tok_name, tok_path in tok_paths.items():
        tok = BPETokenizer()
        tok.load(str(tok_path))
        pad_id, vocab_size = tok.pad_id if tok.pad_id is not None else 0, len(tok.decoding)
        print(f"\n── Tokenizer: {tok_name} (vocab_size={vocab_size})")

        train_dl, valid_dl = build_loaders(tok, args)
        val_hist, _, _ = _run_training_loop(train_dl, valid_dl, vocab_size, pad_id, arch, lr, args.tune_epochs, device, args)
        results[tok_name] = val_hist

    best_tok = min(results, key=lambda k: results[k][-1])
    _plot_lines({f"vocab={k}": v for k, v in results.items()}, "Tokenizer Comparison", args.plot_dir / "tokenizer_comparison_bpc.png", args.tune_epochs)
    
    return results, best_tok


def final_train(best_tok_name, tok_paths, arch, lr, device, args) -> None:
    print(f"\n{'='*60}\n  FINAL TRAINING  —  tokenizer={best_tok_name}\n{'='*60}\n")
    tok = BPETokenizer()
    tok.load(str(tok_paths[best_tok_name]))
    pad_id, vocab_size = tok.pad_id if tok.pad_id is not None else 0, len(tok.decoding)

    train_dl, valid_dl = build_loaders(tok, args)
    ckpt_info = {"arch": arch, "tokenizer": best_tok_name}
    
    val_hist, train_hist, _ = _run_training_loop(
        train_dl, valid_dl, vocab_size, pad_id, arch, lr, args.final_epochs, device, args, 
        is_final=True, ckpt_info=ckpt_info
    )

    _plot_lines({"Train BPC": train_hist, "Validation BPC": val_hist}, "Final Model BPC", args.plot_dir / "final_model_bpc.png", len(train_hist))
    return

def _plot_lines(data, title, save_path, n_epochs):
    """
    Overridden for headless environments.
    Intercepts the .png save_path, changes it to .json, and dumps the raw data.
    """
    json_path = save_path.with_suffix(".json")
    payload = {"title": title, "data": data}
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=4)
    print(f" [INFO] Saved plot data to {json_path}")

    return

# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True

    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"Device: {device} | Repo: {ROOT_DIR}")

    tok_paths = train_tokenizers(args)

    proxy_label = str(min(VOCAB_SIZES))#using smallest vocab size only for grid search
    print(f"\n[INFO] Using tokenizer '{proxy_label}' as proxy for grid search.")
    
    tok_proxy = BPETokenizer()
    tok_proxy.load(str(tok_paths[proxy_label]))
    pad_proxy, vocab_proxy = tok_proxy.pad_id , len(tok_proxy.decoding)
    
    train_dl_proxy, valid_dl_proxy = build_loaders(tok_proxy, args)
    best_arch, best_lr = run_grid_search(train_dl_proxy, valid_dl_proxy, vocab_proxy, pad_proxy, device, args)

    tok_comparison, best_tok_name = compare_tokenizers(tok_paths, best_arch, best_lr, device, args)

    final_train(best_tok_name, tok_paths, best_arch, best_lr, device, args)