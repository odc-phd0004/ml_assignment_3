import numpy as np
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import *

print("roll: ", roll_no, "seed: ", seed, "device: ", device)

model_names = ["mlp", "mlp_reg", "cnn"]
results = {}
histories = {}
for name in model_names:
    best_info = None
    best_model = None
    all_runs = {}
    for lr in learning_rates:
        set_seed(seed)
        model, hist = train_model(make_model(name), x_train, y_train, x_val, y_val, lr, weight_decay[name], num_epochs, name + " lr=" + str(lr))
        all_runs[str(lr)] = hist
        if best_info is None or hist["best_val_acc"] > best_info["val_acc"]:
            best_model = model
            best_info = {"name": name, "params": count_params(model), "lr": lr, "wd": weight_decay[name], "epochs": num_epochs,
                         "best_epoch": hist["best_epoch"], "val_acc": hist["best_val_acc"], "history": hist}
    
    best_info["all_runs"] = all_runs
    save_ckpt(name, best_model, best_info)
    
    h = best_info["history"]
    be = best_info["best_epoch"] - 1
    test_loss, test_acc = get_loss_acc(best_model, x_test, y_test)
    results[name] = {"params": best_info["params"], "lr": best_info["lr"], "weight_decay": weight_decay[name], "best_epoch": best_info["best_epoch"],
                     "train_acc@best": h["train_acc"][be], "val_acc@best": h["val_acc"][be], "gap@best": h["train_acc"][be] - h["val_acc"][be],
                     "max_train_acc": max(h["train_acc"]), "test_acc": test_acc}
    histories[name] = h
    print(name, "params", best_info["params"], "lr", best_info["lr"], "best epoch", best_info["best_epoch"],
          "train %.4f val %.4f test %.4f" % (h["train_acc"][be], h["val_acc"][be], test_acc))

save_json(results, "q1", "q1a_results.json")

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
colors = {"mlp": "tab:blue", "mlp_reg": "tab:orange", "cnn": "tab:green"}
for name in model_names:
    h = histories[name]
    xs = np.arange(1, len(h["train_acc"]) + 1)
    axes[0].plot(xs, h["train_acc"], "--", color=colors[name], label=name + " train")
    axes[0].plot(xs, h["val_acc"], "-", color=colors[name], label=name + " val")
    axes[1].plot(xs, h["train_loss"], "--", color=colors[name], label=name + " train")
    axes[1].plot(xs, h["val_loss"], "-", color=colors[name], label=name + " val")
axes[0].set_ylabel("accuracy")
axes[1].set_ylabel("cross-entropy")
for a in axes:
    a.set_xlabel("epoch")
    a.grid(alpha=0.3)
axes[0].legend(fontsize=7)
axes[1].set_ylim(0, 3)
fig.tight_layout()
fig.savefig(out_path("q1", "q1a_curves.png"), dpi=150)
plt.close(fig)

mem_size = 10000
noise_frac = 0.4
mem_epochs = 100
mem_lr = 0.002

g = np.random.RandomState(seed)
idx = g.choice(len(y_train), size=min(mem_size, len(y_train)), replace=False)
y_true_np = y_train.cpu().numpy()[idx]
y_noisy_np = y_true_np.copy()
is_noisy_np = g.rand(len(idx)) < noise_frac
y_noisy_np[is_noisy_np] = (y_true_np[is_noisy_np] + g.randint(1, 10, size=is_noisy_np.sum())) % 10

x_mem = x_train[torch.from_numpy(idx).to(device)]
y_true = torch.from_numpy(y_true_np).to(device)
y_noisy = torch.from_numpy(y_noisy_np).to(device)
is_noisy = torch.from_numpy(is_noisy_np).to(device)
print("subset", len(idx), "noisy labels", is_noisy_np.sum(), "fraction", is_noisy_np.mean())

set_seed(seed)
wide = MLP((1024, 1024), 0.0).to(device)
print("wide mlp params", count_params(wide), "per example", count_params(wide) // len(idx))
opt = torch.optim.SGD(wide.parameters(), lr=mem_lr, momentum=0.9, weight_decay=0.0)

mem_hist = {"clean_fit": [], "noisy_fit": [], "noisy_true": [], "val_acc": [], "val_loss": [], "train_loss": []}
for e in range(mem_epochs):
    wide.train()
    total = 0.0
    order = torch.randperm(len(x_mem)).to(device)
    for i in range(0, len(x_mem), 128):
        b = order[i:i + 128]
        loss = F.cross_entropy(wide(to_float(x_mem[b])), y_noisy[b])
        opt.zero_grad()
        loss.backward()
        opt.step()
        total += loss.item() * len(b)
    clean_fit = get_loss_acc(wide, x_mem[~is_noisy], y_true[~is_noisy])[1]
    noisy_fit = float("nan")
    noisy_true = float("nan")
    if is_noisy.sum() > 0:
        noisy_fit = get_loss_acc(wide, x_mem[is_noisy], y_noisy[is_noisy])[1]
        noisy_true = get_loss_acc(wide, x_mem[is_noisy], y_true[is_noisy])[1]
    vl, va = get_loss_acc(wide, x_val, y_val)
    mem_hist["clean_fit"].append(clean_fit)
    mem_hist["noisy_fit"].append(noisy_fit)
    mem_hist["noisy_true"].append(noisy_true)
    mem_hist["val_acc"].append(va)
    mem_hist["val_loss"].append(vl)
    mem_hist["train_loss"].append(total / len(y_noisy))
    if e < 10 or e % 10 == 0 or e == mem_epochs - 1:
        print("epoch", e + 1, "clean fit %.3f noisy fit %.3f noisy true %.3f val %.3f" % (clean_fit, noisy_fit, noisy_true, va))

va_arr = np.array(mem_hist["val_acc"])
nf_arr = np.array(mem_hist["noisy_fit"])
peak = int(va_arr.argmax())
epoch_50 = None
epoch_90 = None
for i in range(len(nf_arr)):
    if epoch_50 is None and nf_arr[i] >= 0.5:
        epoch_50 = i + 1
    if epoch_90 is None and nf_arr[i] >= 0.9:
        epoch_90 = i + 1

summary = {"subset_size": int(len(idx)), "noise_frac": float(is_noisy_np.mean()), "params": count_params(wide), "epochs": mem_epochs,
           "val_peak_epoch": peak + 1, "val_peak_acc": float(va_arr[peak]), "val_final_acc": float(va_arr[-1]),
           "noisy_fit_at_peak": float(nf_arr[peak]), "clean_fit_at_peak": float(mem_hist["clean_fit"][peak]),
           "noisy_true_at_peak": float(mem_hist["noisy_true"][peak]), "noisy_fit_final": float(nf_arr[-1]),
           "clean_fit_final": float(mem_hist["clean_fit"][-1]), "epoch_noisy_fit_50": epoch_50, "epoch_noisy_fit_90": epoch_90,
           "chance_noisy_fit": 0.1}
save_json({"summary": summary, "history": mem_hist}, "q1", "q1b_memorization.json")
for k in summary:
    print(k, summary[k])

xs = np.arange(1, mem_epochs + 1)
fig, ax = plt.subplots(figsize=(7, 4.2))
ax.plot(xs, mem_hist["clean_fit"], label="train, clean labels (acc)")
ax.plot(xs, mem_hist["noisy_fit"], label="train, corrupted labels: fit to wrong label")
ax.plot(xs, mem_hist["noisy_true"], label="train, corrupted labels: predicts true class")
ax.plot(xs, mem_hist["val_acc"], label="validation acc", color="k")
ax.axvline(peak + 1, ls=":", color="gray", label="val peak (epoch " + str(peak + 1) + ")")
ax.set_xlabel("epoch")
ax.set_ylabel("accuracy")
ax.set_ylim(0, 1.02)
ax.grid(alpha=0.3)
ax.legend(fontsize=8)
ax.set_title("Wide MLP, " + str(len(idx)) + " train images, " + str(int(round(100 * is_noisy_np.mean()))) + "% labels corrupted")
fig.tight_layout()
fig.savefig(out_path("q1", "q1b_memorization.png"), dpi=150)
plt.close(fig)