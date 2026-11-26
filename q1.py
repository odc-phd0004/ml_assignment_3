import argparse

import numpy as np
import torch
import torch.nn.functional as F

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import common as C
from models import MLP, CNN


epochs_a = 40
lr_values = (1e-3, 3e-4)

mem_size = 10000
noise_frac = 0.4
epochs_b = 100
lr_mem = 0.002


models_q1a = {
    "mlp": (lambda: MLP(hidden=(192, 192)), 0.0),
    "mlp_reg": (lambda: MLP(hidden=(192, 192), dropout=0.5), 5e-4),
    "cnn": (lambda: CNN(), 0.0),
}


def run_q1a(d):
    results = {}

    for name, (make_model, wd) in models_q1a.items():
        model, info = C.fit_with_lr_grid(name, make_model, d["xtr"], d["ytr"], d["xva"], d["yva"], C.ep(epochs_a), lrs=lr_values, wd=wd)

        hist = info["history"]
        _, test_acc = C.evaluate(model, d["xte"], d["yte"])
        best_ep = info["best_epoch"] - 1

        results[name] = {"params": info["params"], "lr": info["lr"], "weight_decay": wd, "best_epoch": info["best_epoch"],
                         "train_acc@best": hist["train_acc"][best_ep], "val_acc@best": hist["val_acc"][best_ep],
                         "gap@best": hist["train_acc"][best_ep] - hist["val_acc"][best_ep], "max_train_acc": max(hist["train_acc"]),
                         "test_acc": test_acc}

        print(f"{name}  params={info['params']:,}  lr={info['lr']}  best ep={info['best_epoch']}  train={hist['train_acc'][best_ep]:.4f}  val={hist['val_acc'][best_ep]:.4f}  test={test_acc:.4f}")

    C.save_json(results, "q1", "q1a_results.json")
    plot_q1a_curves()

    return results


def plot_q1a_curves():
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    colors = {"mlp": "tab:blue", "mlp_reg": "tab:orange", "cnn": "tab:green"}

    for name in models_q1a:
        info = torch.load(C.out("ckpt", f"{name}.pt"), map_location="cpu")["info"]
        hist = info["history"]
        xs = np.arange(1, len(hist["train_acc"]) + 1)

        axes[0].plot(xs, hist["train_acc"], "--", color=colors[name], label=f"{name} train")
        axes[0].plot(xs, hist["val_acc"], "-", color=colors[name], label=f"{name} val")
        axes[1].plot(xs, hist["train_loss"], "--", color=colors[name], label=f"{name} train")
        axes[1].plot(xs, hist["val_loss"], "-", color=colors[name], label=f"{name} val")

    axes[0].set_ylabel("accuracy")
    axes[1].set_ylabel("cross-entropy")

    for ax in axes:
        ax.set_xlabel("epoch")
        ax.grid(alpha=0.3)

    axes[0].legend(fontsize=7)
    axes[1].set_ylim(0, 3)

    fig.tight_layout()
    fig.savefig(C.out("q1", "q1a_curves.png"), dpi=150)
    plt.close(fig)


def make_noisy_data(y_train):
    rng = np.random.RandomState(C.SEED)
    idx = rng.choice(len(y_train), size=min(mem_size, len(y_train)), replace=False)

    y_true = y_train[idx].copy()
    y_noisy = y_true.copy()
    noisy_idx = rng.rand(len(idx)) < noise_frac

    y_noisy[noisy_idx] = (y_true[noisy_idx] + rng.randint(1, 10, size=noisy_idx.sum())) % 10

    return idx, y_true, y_noisy, noisy_idx


@torch.no_grad()
def get_acc(model, x, y):
    if len(y) == 0:
        return float("nan")
    return C.evaluate(model, x, y)[1]


def run_q1b(d):
    y_train = d["ytr"].cpu().numpy()
    idx, y_true, y_noisy, noisy_idx = make_noisy_data(y_train)

    idx_t = torch.from_numpy(idx).to(C.DEVICE)
    x_train = d["xtr"][idx_t]
    y_true_t = torch.from_numpy(y_true).to(C.DEVICE)
    y_noisy_t = torch.from_numpy(y_noisy).to(C.DEVICE)
    noisy_t = torch.from_numpy(noisy_idx).to(C.DEVICE)

    print(f"subset={len(idx)}  noisy labels={noisy_idx.sum()} ({noisy_idx.mean():.2%})")

    C.set_seed(C.SEED)
    model = MLP(hidden=(1024, 1024)).to(C.DEVICE)

    print(f"wide MLP params={C.n_params(model):,}  (more params than labels by ~{C.n_params(model)//len(idx)}x)")

    optimizer = torch.optim.SGD(model.parameters(), lr=lr_mem, momentum=0.9, weight_decay=0.0)

    hist = {"clean_fit": [], "noisy_fit": [], "noisy_true": [], "val_acc": [], "val_loss": [], "train_loss": []}
    epochs = C.ep(epochs_b)

    for ep in range(epochs):
        model.train()
        total_loss = 0.0

        for xb, yb in C.batches(x_train, y_noisy_t, 128, shuffle=True):
            loss = F.cross_entropy(model(C.to_float(xb)), yb)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(yb)

        clean_acc = get_acc(model, x_train[~noisy_t], y_true_t[~noisy_t])
        noisy_acc = get_acc(model, x_train[noisy_t], y_noisy_t[noisy_t])
        noisy_true_acc = get_acc(model, x_train[noisy_t], y_true_t[noisy_t])
        val_loss, val_acc = C.evaluate(model, d["xva"], d["yva"])

        values = [clean_acc, noisy_acc, noisy_true_acc, val_acc, val_loss, total_loss / len(y_noisy_t)]

        for key, value in zip(hist.keys(), values):
            hist[key].append(value)

        if ep < 10 or ep % 10 == 0 or ep == epochs - 1:
            print(f"ep {ep+1:3d}  clean-fit {clean_acc:.3f}  noisy-fit {noisy_acc:.3f}  noisy-true {noisy_true_acc:.3f}  val {val_acc:.3f}")

    val_accs = np.array(hist["val_acc"])
    noisy_accs = np.array(hist["noisy_fit"])
    peak_ep = int(val_accs.argmax())

    def get_first_ep(arr, threshold):
        found = np.where(arr >= threshold)[0]
        return int(found[0]) + 1 if len(found) else None

    summary = {"subset_size": int(len(idx)), "noise_frac": float(noisy_idx.mean()), "params": C.n_params(model), "epochs": epochs,
               "val_peak_epoch": peak_ep + 1, "val_peak_acc": float(val_accs[peak_ep]), "val_final_acc": float(val_accs[-1]),
               "noisy_fit_at_peak": float(noisy_accs[peak_ep]), "clean_fit_at_peak": float(hist["clean_fit"][peak_ep]),
               "noisy_true_at_peak": float(hist["noisy_true"][peak_ep]), "noisy_fit_final": float(noisy_accs[-1]),
               "clean_fit_final": float(hist["clean_fit"][-1]), "epoch_noisy_fit_50": get_first_ep(noisy_accs, 0.5),
               "epoch_noisy_fit_90": get_first_ep(noisy_accs, 0.9), "chance_noisy_fit": 0.1}

    C.save_json({"summary": summary, "history": hist}, "q1", "q1b_memorizzation.json")

    for key, value in summary.items():
        print(f"{key:20s} {value}")

    xs = np.arange(1, epochs + 1)
    fig, ax = plt.subplots(figsize=(7, 4.2))

    ax.plot(xs, hist["clean_fit"], label="train, clean labels (acc)")
    ax.plot(xs, hist["noisy_fit"], label="train, corrupted labels: fit to wrong label")
    ax.plot(xs, hist["noisy_true"], label="train, corrupted labels: predicts true class")
    ax.plot(xs, hist["val_acc"], label="validation acc", color="k")

    ax.axvline(peak_ep + 1, ls=":", color="gray", label=f"val peak (epoch {peak_ep+1})")
    ax.set_xlabel("epoch")
    ax.set_ylabel("accuracy")
    ax.set_ylim(0, 1.02)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)

    ax.set_title(f"Wide MLP, {len(idx)} train images, {noisy_idx.mean():.0%} labels corrupted")

    fig.tight_layout()
    fig.savefig(C.out("q1", "q1b_memorizzation.png"), dpi=150)
    plt.close(fig)

    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="2 epochs on small slices, only to check the code runs")
    args = parser.parse_args()

    C.QUICK = args.quick

    print(f"Q1  roll={C.ROLL_NO}  seed={C.SEED}  device={C.DEVICE}")

    d = C.load_data()
    run_q1a(d)
    run_q1b(d)