import numpy as np
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from common import *

print("roll", roll_no, "seed", seed, "device", device)

bottlenecks = [32, 128, 512]
ae_epochs = 40
ae_lr = 1e-3
noise_std = 0.1
probe_cs = [0.01, 0.1, 1.0]


def add_noise(x, gen=None):
    if gen is not None:
        noise = torch.randn(x.shape, generator=gen).to(x.device)
    else:
        noise = torch.randn_like(x)
    return (x + noise_std * noise).clamp(0, 1)


def fixed_noisy(x, s):
    return add_noise(to_float(x), torch.Generator().manual_seed(s))


def reconstruct(model, x):
    model.eval()
    outs = []
    with torch.no_grad():
        for i in range(0, len(x), 500):
            xb = x[i:i + 500]
            if xb.dtype == torch.uint8:
                xb = to_float(xb)
            outs.append(model(xb))
    return torch.cat(outs)


def recon_mse(model, inp, target):
    rec = reconstruct(model, inp)
    if target.dtype == torch.uint8:
        target = to_float(target)
    return F.mse_loss(rec, target).item()


def train_ae(name, bottleneck, denoise):
    set_seed(seed)
    model = AutoEncoder(bottleneck).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=ae_lr)
    val_in = x_val
    if denoise:
        val_in = fixed_noisy(x_val, seed + 21)
    hist = {"train_mse": [], "val_mse": []}
    best_mse = float("inf")
    best_state = None
    best_ep = -1
    for e in range(ae_epochs):
        model.train()
        total = 0.0
        order = torch.randperm(len(x_train)).to(device)
        for i in range(0, len(x_train), 128):
            x = to_float(x_train[order[i:i + 128]])
            inp = x
            if denoise:
                inp = add_noise(x)
            loss = F.mse_loss(model(inp), x)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(x)
        vm = recon_mse(model, val_in, x_val)
        hist["train_mse"].append(total / len(x_train))
        hist["val_mse"].append(vm)
        if vm < best_mse:
            best_mse = vm
            best_ep = e + 1
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        print(name, "epoch", e + 1, "/", ae_epochs, "train mse %.5f val mse %.5f" % (hist["train_mse"][-1], vm))
    model.load_state_dict(best_state)
    info = {"name": name, "bottleneck": bottleneck, "params": count_params(model), "denoise": denoise, "best_epoch": best_ep,
            "val_mse": best_mse, "history": hist, "epochs": ae_epochs, "lr": ae_lr}
    save_ckpt(name, model, info)
    return model, info


aes = {}
rows_a = []
for b in bottlenecks:
    model, info = train_ae("ae" + str(b), b, False)
    aes[b] = (model, info)
    rows_a.append({"bottleneck": b, "params": info["params"], "val_mse": info["val_mse"], "best_epoch": info["best_epoch"]})
    print("ae", b, "params", info["params"], "val mse %.5f" % info["val_mse"])

sel = rows_a[0]["bottleneck"]
lowest = rows_a[0]["val_mse"]
for r in rows_a:
    if r["val_mse"] < lowest:
        lowest = r["val_mse"]
        sel = r["bottleneck"]
test_mse = recon_mse(aes[sel][0], x_test, x_test)
print("selected bottleneck", sel, "test mse %.5f" % test_mse)
save_json({"rows": rows_a, "selected": sel, "selected_test_mse": test_mse}, "q3", "q3a_results.json")

fig, ax = plt.subplots(figsize=(6, 4))
for b in bottlenecks:
    h = aes[b][1]["history"]
    ax.plot(range(1, len(h["val_mse"]) + 1), h["val_mse"], label="bottleneck " + str(b))
ax.set_xlabel("epoch")
ax.set_ylabel("val MSE")
ax.set_yscale("log")
ax.grid(alpha=0.3)
ax.legend()
fig.tight_layout()
fig.savefig(out_path("q3", "q3a_val_mse.png"), dpi=150)
plt.close(fig)

clean_ae = aes[sel][0]
dae, dae_info = train_ae("dae" + str(sel), sel, True)
cnn, cnn_info = load_ckpt("cnn", CNN())
for p in cnn.parameters():
    p.requires_grad_(False)

x_clean = to_float(x_test)
x_noisy = fixed_noisy(x_test, seed + 22)
inputs = {"clean test": x_clean, "noisy test": x_noisy, "clean-AE recon of noisy": reconstruct(clean_ae, x_noisy),
          "denoising-AE recon of noisy": reconstruct(dae, x_noisy), "clean-AE recon of clean": reconstruct(clean_ae, x_clean)}
rows_b = []
for k in inputs:
    acc = get_loss_acc(cnn, inputs[k], y_test)[1]
    mse = F.mse_loss(inputs[k], x_clean).item()
    psnr = 10 * np.log10(1.0 / mse) if mse > 0 else float("inf")
    rows_b.append({"input": k, "cnn_test_acc": acc, "mse_to_clean": mse, "psnr_db": psnr})
    print(k, "acc %.4f mse %.5f psnr %.2f dB" % (acc, mse, psnr))

save_json({"corruption": "gaussian sigma=" + str(noise_std) + " on [0,1], clipped",
           "dae_protocol": {"bottleneck": sel, "epochs": dae_info["epochs"], "lr": dae_info["lr"], "batch": 128, "best_epoch": dae_info["best_epoch"],
                            "val_mse_noisy_in": dae_info["val_mse"], "noise": "fresh N(0,sigma^2) each batch, target = clean image, no labels"},
           "classifier": {"name": "cnn (q1)", "params": cnn_info["params"]}, "rows": rows_b}, "q3", "q3b_results.json")

names = ["clean", "noisy", "clean AE", "denoising AE"]
keys = ["clean test", "noisy test", "clean-AE recon of noisy", "denoising-AE recon of noisy"]
fig, axes = plt.subplots(4, 8, figsize=(12, 6.5))
for r in range(4):
    for c in range(8):
        axes[r, c].imshow(inputs[keys[r]][c].cpu().permute(1, 2, 0).numpy())
        axes[r, c].axis("off")
    axes[r, 0].set_title(names[r], fontsize=8, loc="left")
fig.tight_layout()
fig.savefig(out_path("q3", "q3b_examples.png"), dpi=150)
plt.close(fig)

y_tr_np = y_train.cpu().numpy()
y_va_np = y_val.cpu().numpy()
y_te_np = y_test.cpu().numpy()
enc_models = {}
for b in bottlenecks:
    enc_models["ae" + str(b)] = aes[b][0]
enc_models["dae" + str(sel)] = dae
rows_c = []
for name in enc_models:
    z_tr = encode(enc_models[name], x_train)
    z_va = encode(enc_models[name], x_val)
    z_te = encode(enc_models[name], x_test)
    scaler = StandardScaler().fit(z_tr)
    z_tr, z_va, z_te = scaler.transform(z_tr), scaler.transform(z_va), scaler.transform(z_te)
    best_c = None
    best_va = -1
    best_clf = None
    for c in probe_cs:
        clf = LogisticRegression(C=c, max_iter=2000).fit(z_tr, y_tr_np)
        va = clf.score(z_va, y_va_np)
        if va > best_va:
            best_c, best_va, best_clf = c, va, clf
    rows_c.append({"model": name, "dim": z_tr.shape[1], "test_recon_mse": recon_mse(enc_models[name], x_test, x_test), "probe_C": best_c,
                   "probe_val_acc": best_va, "probe_test_acc": best_clf.score(z_te, y_te_np)})
    print(name, "dim", z_tr.shape[1], "test mse %.5f" % rows_c[-1]["test_recon_mse"], "probe C", best_c, "val %.4f test %.4f" % (best_va, rows_c[-1]["probe_test_acc"]))

mse_list = [r["test_recon_mse"] for r in rows_c]
acc_list = [r["probe_test_acc"] for r in rows_c]
rho = spearmanr([-m for m in mse_list], acc_list).correlation
print("spearman between recon quality and probe acc", rho)
save_json({"rows": rows_c, "spearman_quality_vs_probe": rho}, "q3", "q3c_results.json")

fig, ax = plt.subplots(figsize=(5.5, 4))
ax.scatter(mse_list, acc_list)
for r in rows_c:
    ax.annotate(r["model"], (r["test_recon_mse"], r["probe_test_acc"]), fontsize=8, xytext=(4, 4), textcoords="offset points")
ax.set_xlabel("test reconstruction MSE (lower = better)")
ax.set_ylabel("linear probe test accuracy")
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(out_path("q3", "q3c_probe_vs_mse.png"), dpi=150)
plt.close(fig)
