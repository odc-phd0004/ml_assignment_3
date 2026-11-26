"""
Q3  Convolutional autoencoders

(a) Three ConvAEs, identical except the bottleneck width: 32 / 128 / 512
    (compression 96x / 24x / 6x of the 3072 input values). Same optimiser, epochs, batch,
    lr, MSE loss on [0,1] pixels. Picked by lowest validation MSE.
(b) Corruption: additive Gaussian noise, sigma = 0.1 on [0,1] pixels, clipped to [0,1].
    Fresh noise every batch during training; fixed noise (seeded) for val/test.
    Denoising AE uses the bottleneck selected in (a). No labels used.
    Classifier: the clean CNN from Q1(a)/Q2(a), frozen.
(c) Linear probe (logistic regression, C picked on val) on frozen bottleneck codes,
    compared with test reconstruction MSE.
"""
import os
import argparse
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

import common as C
from models import ConvAE
from q1 import Q1A_MODELS, EPOCHS_A, LRS

BOTTLENECKS = (32, 128, 512)
EPOCHS_AE   = 40
LR_AE       = 1e-3
BS_AE       = 128
NOISE_STD   = 0.1
PROBE_CS    = (0.01, 0.1, 1.0)


def add_noise(x, gen=None):
    noise = torch.randn(x.shape, generator=gen, device="cpu").to(x.device) if gen is not None else torch.randn_like(x)
    return (x + NOISE_STD * noise).clamp(0, 1)

def fixed_noisy(x_uint8, seed):
    gen = torch.Generator().manual_seed(seed)
    return add_noise(C.to_float(x_uint8), gen)

@torch.no_grad()
def reconstruct(model, x, bs=500):
    model.eval()
    outs = []
    for xb, _ in C.batches(x, None, bs):
        xb = C.to_float(xb) if xb.dtype == torch.uint8 else xb
        outs.append(model(xb))
    return torch.cat(outs)

@torch.no_grad()
def recon_mse(model, inp, target):
    """mean squared error per pixel, against the clean target"""
    rec = reconstruct(model, inp)
    tgt = C.to_float(target) if target.dtype == torch.uint8 else target
    return F.mse_loss(rec, tgt).item()

@torch.no_grad()
def encode(model, x, bs=1000):
    model.eval()
    zs = []
    for xb, _ in C.batches(x, None, bs):
        zs.append(model.encode(C.to_float(xb)))
    return torch.cat(zs).cpu().numpy()

def train_ae(name, bottleneck, d, denoise=False):
    ckpt = C.out("ckpt", f"{name}.pt")
    model = ConvAE(bottleneck).to(C.DEVICE)
    if os.path.exists(ckpt):
        blob = torch.load(ckpt, map_location=C.DEVICE)
        model.load_state_dict(blob["state"])
        print(f"  loaded cached AE '{name}'")
        return model, blob["info"]

    C.set_seed(C.SEED)
    model  = ConvAE(bottleneck).to(C.DEVICE)
    opt    = torch.optim.Adam(model.parameters(), lr=LR_AE)
    val_in = fixed_noisy(d["xva"], C.SEED + 21) if denoise else d["xva"]
    hist   = {"train_mse": [], "val_mse": []}
    best   = (float("inf"), None, -1)
    epochs = C.ep(EPOCHS_AE)

    for e in range(epochs):
        model.train()
        tot = 0.0
        for xb, _ in C.batches(d["xtr"], None, BS_AE, shuffle=True):
            x   = C.to_float(xb)
            inp = add_noise(x) if denoise else x      # target is always the clean image
            loss = F.mse_loss(model(inp), x)
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item() * len(x)
        vm = recon_mse(model, val_in, d["xva"])
        hist["train_mse"].append(tot / len(d["xtr"]))
        hist["val_mse"].append(vm)
        if vm < best[0]:
            best = (vm, {k: v.detach().clone() for k, v in model.state_dict().items()}, e + 1)
        print(f"  [{name}] ep {e+1:3d}/{epochs}  train mse {hist['train_mse'][-1]:.5f}  val mse {vm:.5f}")

    model.load_state_dict(best[1])
    info = {"name": name, "bottleneck": bottleneck, "params": C.n_params(model), "denoise": denoise,
            "best_epoch": best[2], "val_mse": best[0], "history": hist, "epochs": epochs, "lr": LR_AE}
    torch.save({"state": model.state_dict(), "info": info}, ckpt)
    return model, info


# ── (a) ──────────────────────────────────────────────────────────────
def run_q3a(d):
    C.banner("Q3(a)  bottleneck sweep")
    aes, rows = {}, []
    for b in BOTTLENECKS:
        model, info = train_ae(f"ae{b}", b, d)
        aes[b] = model
        rows.append({"bottleneck": b, "params": info["params"], "val_mse": info["val_mse"],
                     "best_epoch": info["best_epoch"]})
        print(f"  ae{b:<4d} params={info['params']:,}  val mse={info['val_mse']:.5f}")

    sel = min(rows, key=lambda r: r["val_mse"])["bottleneck"]
    test_mse = recon_mse(aes[sel], d["xte"], d["xte"])
    print(f"  selected bottleneck = {sel}   test mse = {test_mse:.5f}")
    C.save_json({"rows": rows, "selected": sel, "selected_test_mse": test_mse}, "q3", "q3a_results.json")

    fig, ax = plt.subplots(figsize=(6, 4))
    for b in BOTTLENECKS:
        h = torch.load(C.out("ckpt", f"ae{b}.pt"), map_location="cpu")["info"]["history"]
        ax.plot(range(1, len(h["val_mse"]) + 1), h["val_mse"], label=f"bottleneck {b}")
    ax.set_xlabel("epoch"); ax.set_ylabel("val MSE"); ax.set_yscale("log")
    ax.grid(alpha=0.3); ax.legend()
    fig.tight_layout(); fig.savefig(C.out("q3", "q3a_val_mse.png"), dpi=150); plt.close(fig)
    return aes, sel


# ── (b) ──────────────────────────────────────────────────────────────
def run_q3b(d, aes, sel):
    C.banner(f"Q3(b)  denoising, gaussian sigma={NOISE_STD}, bottleneck={sel}")
    clean_ae = aes[sel]
    dae, dinfo = train_ae(f"dae{sel}", sel, d, denoise=True)

    make, wd = Q1A_MODELS["cnn"]
    cnn, cinfo = C.fit_with_lr_grid("cnn", make, d["xtr"], d["ytr"], d["xva"], d["yva"],
                                    C.ep(EPOCHS_A), lrs=LRS, wd=wd)
    for p in cnn.parameters():
        p.requires_grad_(False)

    x_clean = C.to_float(d["xte"])
    x_noisy = fixed_noisy(d["xte"], C.SEED + 22)
    inputs = {
        "clean test":                   x_clean,
        "noisy test":                   x_noisy,
        "clean-AE recon of noisy":      reconstruct(clean_ae, x_noisy),
        "denoising-AE recon of noisy":  reconstruct(dae, x_noisy),
        "clean-AE recon of clean":      reconstruct(clean_ae, x_clean),   # cost of reconstruction alone
    }
    rows = []
    for k, x in inputs.items():
        _, acc = C.evaluate(cnn, x, d["yte"])
        mse    = F.mse_loss(x, x_clean).item()
        psnr   = 10 * np.log10(1.0 / mse) if mse > 0 else float("inf")
        rows.append({"input": k, "cnn_test_acc": acc, "mse_to_clean": mse, "psnr_db": psnr})
        print(f"  {k:30s} acc={acc:.4f}  mse={mse:.5f}  psnr={psnr:.2f} dB")

    C.save_json({"corruption": f"gaussian sigma={NOISE_STD} on [0,1], clipped",
                 "dae_protocol": {"bottleneck": sel, "epochs": dinfo["epochs"], "lr": dinfo["lr"],
                                  "batch": BS_AE, "best_epoch": dinfo["best_epoch"],
                                  "val_mse_noisy_in": dinfo["val_mse"],
                                  "noise": "fresh N(0,sigma^2) each batch, target = clean image, no labels"},
                 "classifier": {"name": "cnn (Q1a)", "params": cinfo["params"]},
                 "rows": rows}, "q3", "q3b_results.json")

    idx = torch.arange(8)
    show = [inputs[k][idx].cpu() for k in ["clean test", "noisy test", "clean-AE recon of noisy",
                                           "denoising-AE recon of noisy"]]
    names = ["clean", "noisy", "clean AE", "denoising AE"]
    fig, axes = plt.subplots(4, 8, figsize=(12, 6.5))
    for r in range(4):
        for c in range(8):
            axes[r, c].imshow(show[r][c].permute(1, 2, 0).numpy())
            axes[r, c].axis("off")
        axes[r, 0].set_title(names[r], fontsize=8, loc="left")
    fig.tight_layout(); fig.savefig(C.out("q3", "q3b_examples.png"), dpi=150); plt.close(fig)
    return dae


# ── (c) ──────────────────────────────────────────────────────────────
def linear_probe(ztr, ytr, zva, yva, zte, yte):
    sc = StandardScaler().fit(ztr)
    ztr, zva, zte = sc.transform(ztr), sc.transform(zva), sc.transform(zte)
    best = None
    val_accs = {}
    for c in PROBE_CS:
        clf = LogisticRegression(C=c, max_iter=2000).fit(ztr, ytr)
        va  = clf.score(zva, yva)
        val_accs[str(c)] = va
        if best is None or va > best[1]:
            best = (c, va, clf)
    return {"C": best[0], "val_acc": best[1], "test_acc": best[2].score(zte, yte), "val_by_C": val_accs}

def run_q3c(d, aes, dae, sel):
    C.banner("Q3(c)  class information in frozen codes vs reconstruction quality")
    ytr, yva, yte = (d[k].cpu().numpy() for k in ["ytr", "yva", "yte"])
    models = {f"ae{b}": aes[b] for b in BOTTLENECKS}
    models[f"dae{sel}"] = dae
    rows = []
    for name, m in models.items():
        z = {k: encode(m, d[k]) for k in ["xtr", "xva", "xte"]}
        pr = linear_probe(z["xtr"], ytr, z["xva"], yva, z["xte"], yte)
        rows.append({"model": name, "dim": z["xtr"].shape[1],
                     "test_recon_mse": recon_mse(m, d["xte"], d["xte"]),
                     "probe_C": pr["C"], "probe_val_acc": pr["val_acc"], "probe_test_acc": pr["test_acc"]})
        print(f"  {name:7s} dim={rows[-1]['dim']:4d}  test mse={rows[-1]['test_recon_mse']:.5f}  "
              f"probe C={pr['C']}  val={pr['val_acc']:.4f}  test={pr['test_acc']:.4f}")

    mse = [r["test_recon_mse"] for r in rows]
    acc = [r["probe_test_acc"] for r in rows]
    rho = spearmanr([-m for m in mse], acc).correlation
    print(f"  spearman(recon quality, probe acc) over {len(rows)} models = {rho:.3f}")
    C.save_json({"rows": rows, "spearman_quality_vs_probe": rho}, "q3", "q3c_results.json")

    fig, ax = plt.subplots(figsize=(5.5, 4))
    ax.scatter(mse, acc)
    for r in rows:
        ax.annotate(r["model"], (r["test_recon_mse"], r["probe_test_acc"]), fontsize=8,
                    xytext=(4, 4), textcoords="offset points")
    ax.set_xlabel("test reconstruction MSE (lower = better)")
    ax.set_ylabel("linear probe test accuracy")
    ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(C.out("q3", "q3c_probe_vs_mse.png"), dpi=150); plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="2 epochs on small slices, only to check the code runs")
    args = ap.parse_args()
    C.QUICK = args.quick

    C.banner(f"Q3   roll={C.ROLL_NO}  seed={C.SEED}  device={C.DEVICE}")
    d = C.load_data()
    aes, sel = run_q3a(d)
    dae      = run_q3b(d, aes, sel)
    run_q3c(d, aes, dae, sel)
