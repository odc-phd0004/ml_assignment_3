import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix
from common import *

print("roll", roll_no, "seed", seed, "device", device)

patch = 8
grid = 32 // patch

pix_perm = torch.randperm(1024, generator=torch.Generator().manual_seed(seed + 1)).to(device)
np.save(out_path("q2", "pixel_permutation.npy"), pix_perm.cpu().numpy())


def shuffle_patches(x, s):
    n = x.shape[0]
    order = torch.argsort(torch.rand(n, grid * grid, generator=torch.Generator().manual_seed(s)), dim=1).to(device)
    p = x.reshape(n, 3, grid, patch, grid, patch).permute(0, 2, 4, 1, 3, 5).reshape(n, grid * grid, 3, patch, patch)
    p = p[torch.arange(n, device=device)[:, None], order]
    return p.reshape(n, grid, grid, 3, patch, patch).permute(0, 3, 1, 4, 2, 5).reshape(n, 3, 32, 32).contiguous()


conds = ["clean", "pixperm", "patch8"]
archs = ["mlp", "cnn"]
rows = []
stats = {}
conf_store = {}

for cond in conds:
    if cond == "clean":
        xs_train, xs_val, xs_test = x_train, x_val, x_test
    elif cond == "pixperm":
        xs_train = x_train.reshape(len(x_train), 3, 1024)[:, :, pix_perm].reshape(len(x_train), 3, 32, 32)
        xs_val = x_val.reshape(len(x_val), 3, 1024)[:, :, pix_perm].reshape(len(x_val), 3, 32, 32)
        xs_test = x_test.reshape(len(x_test), 3, 1024)[:, :, pix_perm].reshape(len(x_test), 3, 32, 32)
    else:
        xs_train = shuffle_patches(x_train, seed + 11)
        xs_val = shuffle_patches(x_val, seed + 12)
        xs_test = shuffle_patches(x_test, seed + 13)

    for arch in archs:
        name = arch
        if cond != "clean":
            name = arch + "_" + cond
        if cond == "clean":
            model, info = load_ckpt(arch, make_model(arch))
        else:
            info = None
            for lr in learning_rates:
                set_seed(seed)
                m, hist = train_model(make_model(arch), xs_train, y_train, xs_val, y_val, lr, weight_decay[arch], num_epochs, name + " lr=" + str(lr))
                if info is None or hist["best_val_acc"] > info["val_acc"]:
                    model = m
                    info = {"params": count_params(m), "lr": lr, "best_epoch": hist["best_epoch"], "val_acc": hist["best_val_acc"]}

        probs = get_probs(model, xs_test).cpu().numpy()
        y_np = y_test.cpu().numpy()
        pred = probs.argmax(1)
        conf = probs.max(1)
        correct = pred == y_np
        cm = confusion_matrix(y_np, pred, labels=list(range(10)))

        bins = np.linspace(0, 1, 16)
        ece = 0.0
        for j in range(15):
            m = (conf > bins[j]) & (conf <= bins[j + 1])
            if m.any():
                ece += m.mean() * abs(correct[m].mean() - conf[m].mean())

        per_class = {}
        for c in range(10):
            per_class[class_names[c]] = float(cm[c, c] / max(cm[c].sum(), 1))
        stats[name] = {"test_acc": float(correct.mean()), "mean_conf": float(conf.mean()),
                       "mean_conf_correct": float(conf[correct].mean()) if correct.any() else None,
                       "mean_conf_wrong": float(conf[~correct].mean()) if (~correct).any() else None,
                       "ece": float(ece), "per_class_acc": per_class, "confusion": cm.tolist()}
        conf_store[name] = (conf, correct)
        rows.append({"model": arch, "condition": cond, "params": info["params"], "lr": info["lr"], "best_epoch": info["best_epoch"],
                     "val_acc": info["val_acc"], "test_acc": stats[name]["test_acc"], "mean_conf": stats[name]["mean_conf"],
                     "conf_correct": stats[name]["mean_conf_correct"], "conf_wrong": stats[name]["mean_conf_wrong"], "ece": stats[name]["ece"]})
        print(name, "params", info["params"], "val %.4f test %.4f conf %.3f ece %.3f" % (info["val_acc"], stats[name]["test_acc"], stats[name]["mean_conf"], stats[name]["ece"]))

acc = {}
for r in rows:
    acc[(r["model"], r["condition"])] = r["test_acc"]
derived = {"cnn_minus_mlp": {}, "drop_vs_clean": {}}
for c in conds:
    derived["cnn_minus_mlp"][c] = acc[("cnn", c)] - acc[("mlp", c)]
for m in archs:
    for c in conds[1:]:
        derived["drop_vs_clean"][m + "_" + c] = acc[(m, "clean")] - acc[(m, c)]
print("cnn minus mlp", derived["cnn_minus_mlp"])
print("drop vs clean", derived["drop_vs_clean"])

save_json({"fairness": "params within 2%, same data/preproc/optimizer/epochs, lr chosen on val", "table": rows, "derived": derived, "analysis": stats}, "q2", "q2_results.json")

fig, axes = plt.subplots(2, 3, figsize=(15, 9.5))
for i in range(2):
    for j in range(3):
        name = archs[i] if conds[j] == "clean" else archs[i] + "_" + conds[j]
        cm = np.array(stats[name]["confusion"], dtype=float)
        cm = cm / cm.sum(1, keepdims=True)
        ax = axes[i, j]
        ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
        for a in range(10):
            for b in range(10):
                ax.text(b, a, "%.0f" % (cm[a, b] * 100), ha="center", va="center", fontsize=6, color="white" if cm[a, b] > 0.5 else "black")
        ax.set_xticks(range(10))
        ax.set_yticks(range(10))
        ax.set_xticklabels(class_names, rotation=60, fontsize=7)
        ax.set_yticklabels(class_names, fontsize=7)
        ax.set_title(archs[i].upper() + " / " + conds[j] + "  (test acc %.3f)" % stats[name]["test_acc"], fontsize=9)
fig.tight_layout()
fig.savefig(out_path("q2", "q2_confusion.png"), dpi=150)
plt.close(fig)

fig, axes = plt.subplots(2, 3, figsize=(13, 6.5), sharex=True)
bins = np.linspace(0, 1, 21)
for i in range(2):
    for j in range(3):
        name = archs[i] if conds[j] == "clean" else archs[i] + "_" + conds[j]
        conf, correct = conf_store[name]
        axes[i, j].hist(conf[correct], bins=bins, alpha=0.6, label="correct")
        axes[i, j].hist(conf[~correct], bins=bins, alpha=0.6, label="wrong")
        axes[i, j].set_title(archs[i].upper() + " / " + conds[j] + "  ECE=%.3f" % stats[name]["ece"], fontsize=9)
        axes[i, j].set_xlabel("max softmax prob")
axes[0, 0].legend(fontsize=8)
fig.tight_layout()
fig.savefig(out_path("q2", "q2_confidence.png"), dpi=150)
plt.close(fig)
