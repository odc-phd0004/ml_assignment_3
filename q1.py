import argparse
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import common as C
from models import MLP, CNN

EPOCHS_A   = 40
LRS        = (1e-3, 3e-4)

N_MEM      = 10000      # train subset for the memorisation run
NOISE_FRAC = 0.4        # fraction of that subset whose label is replaced by a wrong class
EPOCHS_B   = 100
LR_B       = 0.002    # SGD + momentum, slow enough to see the two phases


# ── (a) ──────────────────────────────────────────────────────────────
Q1A_MODELS = {
    "mlp":     (lambda: MLP(hidden=(192, 192)),              0.0),
    "mlp_reg": (lambda: MLP(hidden=(192, 192), dropout=0.5), 5e-4),
    "cnn":     (lambda: CNN(),                               0.0),
}

def run_q1a(d):
    C.banner("Q1(a)  inductive bias vs underfitting vs generic overfitting")
    results = {}
    for name, (make, wd) in Q1A_MODELS.items():
        model, info = C.fit_with_lr_grid(name, make, d["xtr"], d["ytr"], d["xva"], d["yva"],
                                         C.ep(EPOCHS_A), lrs=LRS, wd=wd)
        h = info["history"]
        _, test_acc = C.evaluate(model, d["xte"], d["yte"])
        be = info["best_epoch"] - 1
        results[name] = {
            "params":        info["params"],
            "lr":            info["lr"],
            "weight_decay":  wd,
            "best_epoch":    info["best_epoch"],
            "train_acc@best": h["train_acc"][be],
            "val_acc@best":   h["val_acc"][be],
            "gap@best":       h["train_acc"][be] - h["val_acc"][be],
            "max_train_acc":  max(h["train_acc"]),
            "test_acc":       test_acc,
        }
        print(f"  {name:8s} params={info['params']:,}  lr={info['lr']}  best ep={info['best_epoch']}"
              f"  train={h['train_acc'][be]:.4f}  val={h['val_acc'][be]:.4f}  test={test_acc:.4f}")

    C.save_json(results, "q1", "q1a_results.json")
    plot_q1a_curves()
    return results

def plot_q1a_curves():
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    colors = {"mlp": "tab:blue", "mlp_reg": "tab:orange", "cnn": "tab:green"}
    for name in Q1A_MODELS:
        info = torch.load(C.out("ckpt", f"{name}.pt"), map_location="cpu")["info"]
        h  = info["history"]
        xs = np.arange(1, len(h["train_acc"]) + 1)
        axes[0].plot(xs, h["train_acc"], "--", color=colors[name], label=f"{name} train")
        axes[0].plot(xs, h["val_acc"],   "-",  color=colors[name], label=f"{name} val")
        axes[1].plot(xs, h["train_loss"], "--", color=colors[name], label=f"{name} train")
        axes[1].plot(xs, h["val_loss"],   "-",  color=colors[name], label=f"{name} val")
    axes[0].set_ylabel("accuracy"); axes[1].set_ylabel("cross-entropy")
    for a in axes:
        a.set_xlabel("epoch"); a.grid(alpha=0.3)
    axes[0].legend(fontsize=7)
    axes[1].set_ylim(0, 3)
    fig.tight_layout()
    fig.savefig(C.out("q1", "q1a_curves.png"), dpi=150)
    plt.close(fig)


# ── (b) ──────────────────────────────────────────────────────────────
def make_noisy_subset(ytr):
    g   = np.random.RandomState(C.SEED)
    idx = g.choice(len(ytr), size=min(N_MEM, len(ytr)), replace=False)
    y_true  = ytr[idx].copy()
    y_noisy = y_true.copy()
    noisy   = g.rand(len(idx)) < NOISE_FRAC
    # shift by 1..9 so a corrupted label is always wrong
    y_noisy[noisy] = (y_true[noisy] + g.randint(1, 10, size=noisy.sum())) % 10
    return idx, y_true, y_noisy, noisy

@torch.no_grad()
def acc_on(model, x, y):
    if len(y) == 0:
        return float("nan")
    return C.evaluate(model, x, y)[1]

def run_q1b(d):
    C.banner("Q1(b)  memorisation with noisy labels")
    ytr = d["ytr"].cpu().numpy()
    idx, y_true, y_noisy, noisy = make_noisy_subset(ytr)
    idx_t = torch.from_numpy(idx).to(C.DEVICE)
    x     = d["xtr"][idx_t]
    yt    = torch.from_numpy(y_true).to(C.DEVICE)
    yn    = torch.from_numpy(y_noisy).to(C.DEVICE)
    nz    = torch.from_numpy(noisy).to(C.DEVICE)
    print(f"  subset={len(idx)}  noisy labels={noisy.sum()} ({noisy.mean():.2%})")

    C.set_seed(C.SEED)
    model = MLP(hidden=(1024, 1024)).to(C.DEVICE)
    print(f"  wide MLP params={C.n_params(model):,}  (more params than labels by ~{C.n_params(model)//len(idx)}x)")
    opt = torch.optim.SGD(model.parameters(), lr=LR_B, momentum=0.9, weight_decay=0.0)

    hist = {k: [] for k in ["clean_fit", "noisy_fit", "noisy_true", "val_acc", "val_loss", "train_loss"]}
    epochs = C.ep(EPOCHS_B)
    for e in range(epochs):
        model.train()
        tot = 0.0
        for xb, yb in C.batches(x, yn, 128, shuffle=True):
            loss = F.cross_entropy(model(C.to_float(xb)), yb)
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item() * len(yb)

        clean_fit  = acc_on(model, x[~nz], yt[~nz])   # clean-labelled train points
        noisy_fit  = acc_on(model, x[nz],  yn[nz])    # agrees with the *wrong* label = memorised
        noisy_true = acc_on(model, x[nz],  yt[nz])    # still predicts the true class
        vl, va     = C.evaluate(model, d["xva"], d["yva"])
        for k, v in zip(hist.keys(), [clean_fit, noisy_fit, noisy_true, va, vl, tot / len(yn)]):
            hist[k].append(v)
        if e < 10 or e % 10 == 0 or e == epochs - 1:
            print(f"  ep {e+1:3d}  clean-fit {clean_fit:.3f}  noisy-fit {noisy_fit:.3f}  "
                  f"noisy-true {noisy_true:.3f}  val {va:.3f}")

    va       = np.array(hist["val_acc"])
    nf       = np.array(hist["noisy_fit"])
    peak     = int(va.argmax())
    def first_epoch(arr, thr):
        hit = np.where(arr >= thr)[0]
        return int(hit[0]) + 1 if len(hit) else None

    summary = {
        "subset_size":         int(len(idx)),
        "noise_frac":          float(noisy.mean()),
        "params":              C.n_params(model),
        "epochs":              epochs,
        "val_peak_epoch":      peak + 1,
        "val_peak_acc":        float(va[peak]),
        "val_final_acc":       float(va[-1]),
        "noisy_fit_at_peak":   float(nf[peak]),
        "clean_fit_at_peak":   float(hist["clean_fit"][peak]),
        "noisy_true_at_peak":  float(hist["noisy_true"][peak]),
        "noisy_fit_final":     float(nf[-1]),
        "clean_fit_final":     float(hist["clean_fit"][-1]),
        "epoch_noisy_fit_50":  first_epoch(nf, 0.5),
        "epoch_noisy_fit_90":  first_epoch(nf, 0.9),
        "chance_noisy_fit":    0.1,
    }
    C.save_json({"summary": summary, "history": hist}, "q1", "q1b_memorisation.json")
    for k, v in summary.items():
        print(f"  {k:20s} {v}")

    xs  = np.arange(1, epochs + 1)
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.plot(xs, hist["clean_fit"],  label="train, clean labels (acc)")
    ax.plot(xs, hist["noisy_fit"],  label="train, corrupted labels: fit to wrong label")
    ax.plot(xs, hist["noisy_true"], label="train, corrupted labels: predicts true class")
    ax.plot(xs, hist["val_acc"],    label="validation acc", color="k")
    ax.axvline(peak + 1, ls=":", color="gray", label=f"val peak (epoch {peak+1})")
    ax.set_xlabel("epoch"); ax.set_ylabel("accuracy"); ax.set_ylim(0, 1.02)
    ax.grid(alpha=0.3); ax.legend(fontsize=8)
    ax.set_title(f"Wide MLP, {len(idx)} train images, {noisy.mean():.0%} labels corrupted")
    fig.tight_layout()
    fig.savefig(C.out("q1", "q1b_memorisation.png"), dpi=150)
    plt.close(fig)
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="2 epochs on small slices, only to check the code runs")
    args = ap.parse_args()
    C.QUICK = args.quick

    C.banner(f"Q1   roll={C.ROLL_NO}  seed={C.SEED}  device={C.DEVICE}")
    d = C.load_data()
    run_q1a(d)
    run_q1b(d)
