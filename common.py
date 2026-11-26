import os
import json
import time
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from sklearn.model_selection import train_test_split

ROLL_NO  = "P26CS0004"          # <- put your full roll number here
DATA_DIR = "./data"
OUT_DIR  = "./outputs"
DEVICE   = "cuda" if torch.cuda.is_available() else "cpu"
QUICK    = False               # set by --quick in the scripts (pipeline check only)

CLASSES = ["airplane", "automobile", "bird", "cat", "deer",
           "dog", "frog", "horse", "ship", "truck"]

def roll_seed(roll: str = ROLL_NO) -> int:
    digits = "".join(ch for ch in roll if ch.isdigit())
    # numpy / sklearn need the seed to fit in 32 bits
    return int(digits) % (2 ** 32)

SEED = roll_seed()

def set_seed(s: int = SEED):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)

torch.backends.cudnn.benchmark     = False
torch.backends.cudnn.deterministic = True

def ep(n: int) -> int:
    return 2 if QUICK else n

def out(*parts) -> str:
    base = OUT_DIR + ("_quick" if QUICK else "")   # quick runs never touch real results
    path = os.path.join(base, *parts)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    return path

def save_json(obj, *parts):
    with open(out(*parts), "w") as f:
        json.dump(obj, f, indent=2)

def banner(title: str):
    print("\n" + "═" * 66)
    print("  " + title)
    print("═" * 66)


# ── data ─────────────────────────────────────────────────────────────
def get_split(ytr_all: np.ndarray):
    """Stratified 45k/5k split seeded with the roll number. Saved once, reused by every question."""
    path = out("split", f"split_seed{SEED}.npz")
    if os.path.exists(path):
        s = np.load(path)
        return s["train_idx"], s["val_idx"]
    idx = np.arange(len(ytr_all))
    train_idx, val_idx = train_test_split(idx, test_size=5000, stratify=ytr_all, random_state=SEED)
    train_idx, val_idx = np.sort(train_idx), np.sort(val_idx)
    np.savez(path, train_idx=train_idx, val_idx=val_idx, seed=SEED, roll=ROLL_NO)
    return train_idx, val_idx

def load_data():
    """Returns uint8 image tensors (N,3,32,32) and label tensors on DEVICE."""
    tr = torchvision.datasets.CIFAR10(DATA_DIR, train=True,  download=True)
    te = torchvision.datasets.CIFAR10(DATA_DIR, train=False, download=True)
    x_all = torch.from_numpy(tr.data).permute(0, 3, 1, 2).contiguous()
    y_all = torch.tensor(tr.targets, dtype=torch.long)
    xte   = torch.from_numpy(te.data).permute(0, 3, 1, 2).contiguous()
    yte   = torch.tensor(te.targets, dtype=torch.long)

    train_idx, val_idx = get_split(y_all.numpy())
    d = {
        "xtr": x_all[train_idx], "ytr": y_all[train_idx],
        "xva": x_all[val_idx],   "yva": y_all[val_idx],
        "xte": xte,              "yte": yte,
    }
    if QUICK:
        # small slices only so the whole pipeline can be checked fast
        d["xtr"], d["ytr"] = d["xtr"][:5000], d["ytr"][:5000]
        d["xva"], d["yva"] = d["xva"][:1000], d["yva"][:1000]
        d["xte"], d["yte"] = d["xte"][:2000], d["yte"][:2000]
    return {k: v.to(DEVICE) for k, v in d.items()}

def to_float(x: torch.Tensor) -> torch.Tensor:
    return x.float() / 255.0

def batches(x, y, bs, shuffle=False):
    n   = x.shape[0]
    idx = torch.randperm(n).to(x.device) if shuffle else torch.arange(n, device=x.device)
    for i in range(0, n, bs):
        b = idx[i:i + bs]
        yield x[b], (y[b] if y is not None else None)

def n_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ── classifier training / eval ───────────────────────────────────────
@torch.no_grad()
def predict(model, x, bs=1000):
    """Softmax probabilities for uint8 or float images."""
    model.eval()
    probs = []
    for xb, _ in batches(x, None, bs):
        xb = to_float(xb) if xb.dtype == torch.uint8 else xb
        probs.append(F.softmax(model(xb), dim=1))
    return torch.cat(probs)

@torch.no_grad()
def evaluate(model, x, y, bs=1000):
    model.eval()
    loss, correct = 0.0, 0
    for xb, yb in batches(x, y, bs):
        xb = to_float(xb) if xb.dtype == torch.uint8 else xb
        logits = model(xb)
        loss    += F.cross_entropy(logits, yb, reduction="sum").item()
        correct += (logits.argmax(1) == yb).sum().item()
    return loss / len(y), correct / len(y)

def train_classifier(model, xtr, ytr, xva, yva, epochs, lr, wd=0.0, bs=128, tag=""):
    """AdamW, constant lr. Keeps the weights of the epoch with the best val accuracy."""
    model = model.to(DEVICE)
    opt   = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    hist  = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best_acc, best_state, best_ep = -1, None, -1

    for e in range(epochs):
        model.train()
        t0 = time.time()
        for xb, yb in batches(xtr, ytr, bs, shuffle=True):
            loss = F.cross_entropy(model(to_float(xb)), yb)
            opt.zero_grad()
            loss.backward()
            opt.step()

        # train metrics measured in eval mode over the full train set (no dropout noise)
        tl, ta = evaluate(model, xtr, ytr)
        vl, va = evaluate(model, xva, yva)
        for k, v in zip(hist.keys(), [tl, ta, vl, va]):
            hist[k].append(v)
        if va > best_acc:
            best_acc, best_ep = va, e
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        print(f"  [{tag}] ep {e+1:3d}/{epochs}  train {tl:.3f}/{ta:.4f}  val {vl:.3f}/{va:.4f}  ({time.time()-t0:.1f}s)")

    model.load_state_dict(best_state)
    hist["best_epoch"]   = best_ep + 1
    hist["best_val_acc"] = best_acc
    return model, hist

def fit_with_lr_grid(name, make_model, xtr, ytr, xva, yva, epochs, lrs=(1e-3, 3e-4), wd=0.0):
    """
    Same protocol for every classifier: try each lr, keep the one with best val accuracy.
    Cached on disk so later questions can reuse the exact same model.
    """
    ckpt = out("ckpt", f"{name}.pt")
    if os.path.exists(ckpt):
        blob  = torch.load(ckpt, map_location=DEVICE)
        model = make_model().to(DEVICE)
        model.load_state_dict(blob["state"])
        print(f"  loaded cached model '{name}' (lr={blob['lr']})")
        return model, blob["info"]

    runs = {}
    best = None
    for lr in lrs:
        set_seed(SEED)
        m = make_model()
        m, h = train_classifier(m, xtr, ytr, xva, yva, epochs, lr, wd=wd, tag=f"{name} lr={lr}")
        runs[str(lr)] = h
        if best is None or h["best_val_acc"] > best[2]["best_val_acc"]:
            best = (m, lr, h)

    model, lr, h = best
    info = {"name": name, "params": n_params(model), "lr": lr, "wd": wd, "epochs": epochs,
            "best_epoch": h["best_epoch"], "val_acc": h["best_val_acc"], "history": h, "all_runs": runs}
    torch.save({"state": model.state_dict(), "lr": lr, "info": info}, ckpt)
    return model, info