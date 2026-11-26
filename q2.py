"""
Q2  CNN vs MLP

Fairness criterion (fixed before looking at test numbers):
  - parameter counts within 2% (MLP 629,002 / CNN 616,458)
  - same data, same preprocessing (per-channel normalisation only, no augmentation)
  - same optimiser (AdamW), batch 128, 40 epochs, lr picked from the same grid on val,
    weights taken at the best val epoch, test set used once at the end
The two models are the ones trained in Q1(a) (reused from the Q1 checkpoints).

(b) spatial disturbance : one fixed random permutation of the 1024 pixel positions
    (RGB of a pixel kept together), same permutation for train/val/test.
(c) patch shuffle       : image cut in a 4x4 grid of 8x8 patches, patch order shuffled
    independently for every image (train/val/test all transformed the same way).
    Explanation A: the CNN's edge comes from *local* pixel correlations (edges/texture inside
                   small neighbourhoods) -> survives patch shuffling, CNN stays well above MLP.
    Explanation B: the CNN's edge needs the *global* spatial layout of the object
                   -> patch shuffling should remove most of the advantage.
"""
import argparse
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix

import common as C
from q1 import Q1A_MODELS, EPOCHS_A, LRS

PATCH = 8

EXPECTED_B = ("MLP: no change beyond seed noise, a permutation of the input is just a relabelling "
              "of first-layer weights. CNN: large drop towards (or below) the MLP, because "
              "neighbouring pixels are no longer neighbours.")
EXPECTED_C = ("If A holds: CNN keeps most of its clean accuracy and stays clearly above the MLP. "
              "If B holds: CNN falls close to the MLP. MLP itself drops, since pixel positions "
              "no longer carry a fixed meaning.")


# ── transforms (on uint8 tensors, applied once to the whole split) ─────
def pixel_permute(x, perm):
    n = x.shape[0]
    return x.reshape(n, 3, 1024)[:, :, perm].reshape(n, 3, 32, 32)

def patch_shuffle(x, seed, p=PATCH):
    n, g = x.shape[0], 32 // p
    gen   = torch.Generator().manual_seed(seed)
    perms = torch.argsort(torch.rand(n, g * g, generator=gen), dim=1).to(x.device)
    patches = x.reshape(n, 3, g, p, g, p).permute(0, 2, 4, 1, 3, 5).reshape(n, g * g, 3, p, p)
    patches = patches[torch.arange(n, device=x.device)[:, None], perms]
    return patches.reshape(n, g, g, 3, p, p).permute(0, 3, 1, 4, 2, 5).reshape(n, 3, 32, 32).contiguous()

def make_condition(d, cond):
    if cond == "clean":
        return d
    if cond == "pixperm":
        gen  = torch.Generator().manual_seed(C.SEED + 1)
        perm = torch.randperm(1024, generator=gen).to(C.DEVICE)
        np.save(C.out("q2", "pixel_permutation.npy"), perm.cpu().numpy())
        f = lambda x, s: pixel_permute(x, perm)
    elif cond == "patch8":
        f = lambda x, s: patch_shuffle(x, s)
    else:
        raise ValueError(cond)
    # different seeds per split -> different per-image patch orders (irrelevant for pixperm)
    return {"xtr": f(d["xtr"], C.SEED + 11), "ytr": d["ytr"],
            "xva": f(d["xva"], C.SEED + 12), "yva": d["yva"],
            "xte": f(d["xte"], C.SEED + 13), "yte": d["yte"]}

def model_name(arch, cond):
    return arch if cond == "clean" else f"{arch}_{cond}"


# ── confidence / error analysis ──────────────────────────────────────
def ece_score(conf, correct, n_bins=15):
    bins = np.linspace(0, 1, n_bins + 1)
    ece  = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            ece += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(ece)

def analyse(probs, y):
    probs   = probs.cpu().numpy()
    y       = y.cpu().numpy()
    pred    = probs.argmax(1)
    conf    = probs.max(1)
    correct = (pred == y)
    cm      = confusion_matrix(y, pred, labels=list(range(10)))
    return {
        "test_acc":          float(correct.mean()),
        "mean_conf":         float(conf.mean()),
        "mean_conf_correct": float(conf[correct].mean()) if correct.any() else None,
        "mean_conf_wrong":   float(conf[~correct].mean()) if (~correct).any() else None,
        "ece":               ece_score(conf, correct),
        "per_class_acc":     {C.CLASSES[i]: float(cm[i, i] / max(cm[i].sum(), 1)) for i in range(10)},
        "confusion":         cm.tolist(),
        "_conf":             conf,
        "_correct":          correct,
    }


def run_all():
    d = C.load_data()
    conds  = ["clean", "pixperm", "patch8"]
    rows   = []
    stats  = {}

    for cond in conds:
        C.banner(f"Q2  condition = {cond}")
        dc = make_condition(d, cond)
        for arch in ["mlp", "cnn"]:
            make, wd = Q1A_MODELS[arch]
            name = model_name(arch, cond)
            model, info = C.fit_with_lr_grid(name, make, dc["xtr"], dc["ytr"], dc["xva"], dc["yva"],
                                             C.ep(EPOCHS_A), lrs=LRS, wd=wd)
            st = analyse(C.predict(model, dc["xte"]), dc["yte"])
            stats[name] = st
            rows.append({"model": arch, "condition": cond, "params": info["params"], "lr": info["lr"],
                         "best_epoch": info["best_epoch"], "val_acc": info["val_acc"],
                         "test_acc": st["test_acc"], "mean_conf": st["mean_conf"],
                         "conf_correct": st["mean_conf_correct"], "conf_wrong": st["mean_conf_wrong"],
                         "ece": st["ece"]})
            print(f"  {name:12s} params={info['params']:,}  val={info['val_acc']:.4f}  test={st['test_acc']:.4f}"
                  f"  conf={st['mean_conf']:.3f}  ece={st['ece']:.3f}")

    # summary table
    print("\n  model  condition   params    lr      val     test    conf(c/w)      ECE")
    for r in rows:
        print(f"  {r['model']:5s}  {r['condition']:9s} {r['params']:8,}  {r['lr']:.0e}  {r['val_acc']:.4f}  "
              f"{r['test_acc']:.4f}  {r['conf_correct']:.3f}/{r['conf_wrong']:.3f}  {r['ece']:.3f}")

    acc = {(r["model"], r["condition"]): r["test_acc"] for r in rows}
    derived = {
        "cnn_minus_mlp": {c: acc[("cnn", c)] - acc[("mlp", c)] for c in conds},
        "drop_vs_clean": {f"{m}_{c}": acc[(m, "clean")] - acc[(m, c)] for m in ["mlp", "cnn"] for c in conds[1:]},
    }
    print("\n  CNN - MLP test acc :", {k: round(v, 4) for k, v in derived["cnn_minus_mlp"].items()})
    print("  drop vs clean      :", {k: round(v, 4) for k, v in derived["drop_vs_clean"].items()})

    clean_stats = {k: {kk: vv for kk, vv in v.items() if not kk.startswith("_")} for k, v in stats.items()}
    C.save_json({"fairness": "params within 2%, same data/preproc/optimiser/epochs, lr grid on val",
                 "expected_b": EXPECTED_B, "expected_c": EXPECTED_C,
                 "table": rows, "derived": derived, "analysis": clean_stats}, "q2", "q2_results.json")
    plot_confusions(stats, conds)
    plot_confidence(stats, conds)

def plot_confusions(stats, conds):
    fig, axes = plt.subplots(2, 3, figsize=(15, 9.5))
    for i, arch in enumerate(["mlp", "cnn"]):
        for j, cond in enumerate(conds):
            st = stats[model_name(arch, cond)]
            cm = np.array(st["confusion"], dtype=float)
            cm = cm / cm.sum(1, keepdims=True)
            ax = axes[i, j]
            ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
            for a in range(10):
                for b in range(10):
                    ax.text(b, a, f"{cm[a, b]*100:.0f}", ha="center", va="center", fontsize=6,
                            color="white" if cm[a, b] > 0.5 else "black")
            ax.set_xticks(range(10)); ax.set_yticks(range(10))
            ax.set_xticklabels(C.CLASSES, rotation=60, fontsize=7)
            ax.set_yticklabels(C.CLASSES, fontsize=7)
            ax.set_title(f"{arch.upper()} / {cond}  (test acc {st['test_acc']:.3f})", fontsize=9)
    fig.tight_layout()
    fig.savefig(C.out("q2", "q2_confusion.png"), dpi=150)
    plt.close(fig)

def plot_confidence(stats, conds):
    fig, axes = plt.subplots(2, 3, figsize=(13, 6.5), sharex=True)
    bins = np.linspace(0, 1, 21)
    for i, arch in enumerate(["mlp", "cnn"]):
        for j, cond in enumerate(conds):
            st = stats[model_name(arch, cond)]
            ax = axes[i, j]
            ax.hist(st["_conf"][st["_correct"]],  bins=bins, alpha=0.6, label="correct")
            ax.hist(st["_conf"][~st["_correct"]], bins=bins, alpha=0.6, label="wrong")
            ax.set_title(f"{arch.upper()} / {cond}  ECE={st['ece']:.3f}", fontsize=9)
            ax.set_xlabel("max softmax prob")
    axes[0, 0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(C.out("q2", "q2_confidence.png"), dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="2 epochs on small slices, only to check the code runs")
    args = ap.parse_args()
    C.QUICK = args.quick

    C.banner(f"Q2   roll={C.ROLL_NO}  seed={C.SEED}  device={C.DEVICE}")
    print("  expected (b):", EXPECTED_B)
    print("  expected (c):", EXPECTED_C)
    run_all()
