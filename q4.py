import json
import time
import warnings
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
from sklearn.svm import SVC
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, adjusted_rand_score, normalized_mutual_info_score, silhouette_score
from sklearn.exceptions import ConvergenceWarning
from common import *

print("roll", roll_no, "seed", seed, "device", device)

subset_size = 10000
c_values = [0.01, 0.1, 1.0, 10.0, 100.0]
kernels = {"linear": dict(kernel="linear"), "rbf": dict(kernel="rbf", gamma="scale"), "poly3": dict(kernel="poly", degree=3, gamma="scale", coef0=1.0)}
max_iter = 200000
cluster_ks = [5, 8, 10, 12, 15, 20]
cluster_methods = ["kmeans", "gmm"]
n_pairs = 3
n_show = 8

sel = json.load(open(out_path("q3", "q3a_results.json")))["selected"]
ae, ae_info = load_ckpt("ae" + str(sel), AutoEncoder(sel))

y_all_np = y_train.cpu().numpy()
n_sub = min(subset_size, len(y_all_np) - 10)
sub_idx, _ = train_test_split(np.arange(len(y_all_np)), train_size=n_sub, stratify=y_all_np, random_state=seed)
sub_idx = np.sort(sub_idx)
np.save(out_path("q4", "svm_subset_idx.npy"), sub_idx)

z_all = encode(ae, x_train)
z_val = encode(ae, x_val)
z_test = encode(ae, x_test)
scaler = StandardScaler().fit(z_all[sub_idx])
z_all = scaler.transform(z_all)
z_val = scaler.transform(z_val)
z_test = scaler.transform(z_test)
z_sub = z_all[sub_idx]
y_sub = y_all_np[sub_idx]
y_val_np = y_val.cpu().numpy()
y_test_np = y_test.cpu().numpy()
print("representation: ae", sel, "dim", z_sub.shape[1], "svm train subset", len(sub_idx))


def fit_svm(z, y, kernel, c):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always", ConvergenceWarning)
        clf = SVC(C=c, cache_size=2000, max_iter=max_iter, **kernels[kernel]).fit(z, y)
    hit = False
    for x in w:
        if issubclass(x.category, ConvergenceWarning):
            hit = True
    return clf, hit


rows = []
for k in kernels:
    for c in c_values:
        t0 = time.time()
        clf, hit = fit_svm(z_sub, y_sub, k, c)
        r = {"kernel": k, "C": c, "train_acc": clf.score(z_sub, y_sub), "val_acc": clf.score(z_val, y_val_np),
             "sv_frac": float(clf.n_support_.sum() / len(y_sub)), "fit_s": time.time() - t0, "hit_iter_cap": hit}
        rows.append(r)
        print(k, "C", c, "train %.4f val %.4f sv frac %.3f %.0fs" % (r["train_acc"], r["val_acc"], r["sv_frac"], r["fit_s"]), "(iter cap)" if hit else "")

best = rows[0]
for r in rows:
    if r["val_acc"] > best["val_acc"]:
        best = r
clf, hit = fit_svm(z_sub, y_sub, best["kernel"], best["C"])
test_pred = clf.predict(z_test)
svm_test_acc = float((test_pred == y_test_np).mean())
print("selected kernel", best["kernel"], "C", best["C"], "val %.4f test %.4f" % (best["val_acc"], svm_test_acc))

f = open(out_path("q4", "q4a_sweep.csv"), "w")
f.write("kernel,C,train_acc,val_acc,sv_frac,fit_s,hit_iter_cap\n")
for r in rows:
    f.write("%s,%s,%.4f,%.4f,%.4f,%.1f,%s\n" % (r["kernel"], r["C"], r["train_acc"], r["val_acc"], r["sv_frac"], r["fit_s"], r["hit_iter_cap"]))
f.close()
save_json({"representation": "ae" + str(sel) + " bottleneck, standardized", "subset_size": int(len(y_sub)), "rows": rows,
           "selected": {"kernel": best["kernel"], "C": best["C"], "val_acc": best["val_acc"]}, "test_acc": svm_test_acc}, "q4", "q4a_results.json")

for k in kernels:
    kr = [r for r in rows if r["kernel"] == k]
    fig, ax = plt.subplots(figsize=(5.5, 4))
    ax.plot(c_values, [r["val_acc"] for r in kr], "o-", label="val acc")
    ax.plot(c_values, [r["train_acc"] for r in kr], "s--", alpha=0.6, label="train acc")
    ax.set_xscale("log")
    ax.set_xlabel("C")
    ax.set_ylabel("accuracy")
    ax.grid(alpha=0.3)
    ax2 = ax.twinx()
    ax2.plot(c_values, [r["sv_frac"] for r in kr], "^-", color="tab:red", label="SV fraction")
    ax2.set_ylabel("support vector fraction", color="tab:red")
    ax2.set_ylim(0, 1.05)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=8, loc="center left")
    ax.set_title("kernel = " + k)
    fig.tight_layout()
    fig.savefig(out_path("q4", "q4a_" + k + ".png"), dpi=150)
    plt.close(fig)

cm = confusion_matrix(y_test_np, test_pred, labels=list(range(10)))
sym = cm + cm.T
pairs = []
for a in range(10):
    for b in range(a + 1, 10):
        pairs.append((sym[a, b], a, b))
pairs.sort(reverse=True)

all_sep = {}
for e, a, b in pairs:
    za = z_sub[y_sub == a]
    zb = z_sub[y_sub == b]
    between = ((za.mean(0) - zb.mean(0)) ** 2).sum()
    within = 0.5 * (za.var(0).sum() + zb.var(0).sum())
    all_sep[(a, b)] = float(between / within)
sep_rank = sorted(all_sep, key=all_sep.get)

x_sub_imgs = x_train[torch.from_numpy(sub_idx).to(device)].cpu()
x_test_imgs = x_test.cpu()
pair_rows = []
for errs, a, b in pairs[:n_pairs]:
    m_tr = np.isin(y_sub, [a, b])
    m_te = np.isin(y_test_np, [a, b])
    clf_ab, hit = fit_svm(z_sub[m_tr], y_sub[m_tr], best["kernel"], best["C"])
    tr_idx = np.where(m_tr)[0]
    te_idx = np.where(m_te)[0]
    sv_local = clf_ab.support_
    sv_f = clf_ab.decision_function(z_sub[m_tr][sv_local])
    sv_show = sv_local[np.argsort(np.abs(sv_f))[:n_show]]
    te_f = clf_ab.decision_function(z_test[m_te])
    te_show = np.argsort(np.abs(te_f))[:n_show]
    te_pred = clf_ab.predict(z_test[m_te])
    bin_acc = float((te_pred == y_test_np[m_te]).mean())
    wrong = te_pred != y_test_np[m_te]
    row = {"pair": [class_names[a], class_names[b]], "multiclass_test_confusions": int(errs), "binary_test_acc": bin_acc,
           "binary_sv_frac": float(len(sv_local) / m_tr.sum()),
           "mean_abs_f_test_errors": float(np.abs(te_f[wrong]).mean()) if wrong.any() else None,
           "mean_abs_f_test_correct": float(np.abs(te_f[~wrong]).mean()), "frac_test_inside_margin": float((np.abs(te_f) < 1).mean()),
           "separation": all_sep[(a, b)], "separation_rank_of_45": sep_rank.index((a, b)) + 1,
           "separation_median_all_pairs": float(np.median(list(all_sep.values())))}
    pair_rows.append(row)
    print(class_names[a], "vs", class_names[b], "confusions", errs, "binary acc %.3f sv frac %.3f inside margin %.3f separation %.3f (rank %d/45)" %
          (bin_acc, row["binary_sv_frac"], row["frac_test_inside_margin"], row["separation"], row["separation_rank_of_45"]))

    fig, axes = plt.subplots(2, n_show, figsize=(1.6 * n_show, 4.2))
    for i in range(n_show):
        ax = axes[0, i]
        if i < len(sv_show):
            gi = tr_idx[sv_show[i]]
            ax.imshow(x_sub_imgs[gi].permute(1, 2, 0).numpy())
            fv = clf_ab.decision_function(z_sub[[gi]])[0]
            ax.set_title(class_names[y_sub[gi]][:5] + "\nf=%+.2f" % fv, fontsize=7)
        ax.axis("off")
        ax = axes[1, i]
        gi = te_idx[te_show[i]]
        ax.imshow(x_test_imgs[gi].permute(1, 2, 0).numpy())
        ax.set_title(class_names[y_test_np[gi]][:5] + "\nf=%+.2f" % te_f[te_show[i]], fontsize=7)
        ax.axis("off")
    axes[0, 0].text(-0.1, 0.5, "train SVs", transform=axes[0, 0].transAxes, rotation=90, va="center", ha="right", fontsize=8)
    axes[1, 0].text(-0.1, 0.5, "test, near\nboundary", transform=axes[1, 0].transAxes, rotation=90, va="center", ha="right", fontsize=8)
    fig.suptitle(class_names[a] + " (f<0) vs " + class_names[b] + " (f>0), " + best["kernel"] + " C=" + str(best["C"]), fontsize=9)
    fig.tight_layout()
    fig.savefig(out_path("q4", "q4b_" + class_names[a] + "_" + class_names[b] + ".png"), dpi=150)
    plt.close(fig)

save_json({"test_confusion": cm.tolist(), "pairs": pair_rows}, "q4", "q4b_results.json")

sel_rows = []
for m in cluster_methods:
    for k in cluster_ks:
        if m == "kmeans":
            cl = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(z_all)
        else:
            cl = GaussianMixture(n_components=k, covariance_type="diag", random_state=seed).fit(z_all)
        lab = cl.predict(z_val)
        s = silhouette_score(z_val, lab) if len(set(lab)) > 1 else -1.0
        sel_rows.append({"method": m, "k": k, "val_silhouette": float(s)})
        print(m, "k", k, "val silhouette %.4f" % s)
best_c = sel_rows[0]
for r in sel_rows:
    if r["val_silhouette"] > best_c["val_silhouette"]:
        best_c = r
print("selected", best_c["method"], "k", best_c["k"])

if best_c["method"] == "kmeans":
    cl = KMeans(n_clusters=best_c["k"], n_init=10, random_state=seed).fit(z_all)
else:
    cl = GaussianMixture(n_components=best_c["k"], covariance_type="diag", random_state=seed).fit(z_all)
lab = cl.predict(z_test)
ari = adjusted_rand_score(y_test_np, lab)
nmi = normalized_mutual_info_score(y_test_np, lab)
k = best_c["k"]
cont = np.zeros((k, 10), dtype=int)
for c_, y_ in zip(lab, y_test_np):
    cont[c_, y_] += 1

major = cont.argmax(1)
clu_acc = float(cont.max(1).sum() / cont.sum())
svm_acc = float(np.trace(cm) / cm.sum())
print("test ari %.4f nmi %.4f majority mapped acc %.4f (svm test acc %.4f)" % (ari, nmi, clu_acc, svm_acc))

p_k_given_c = cont / cont.sum(0, keepdims=True)
svm_recall = np.diag(cm) / cm.sum(1)
concentration = p_k_given_c.max(0)
clu_recall = np.array([cont[major == c, c].sum() / cont[:, c].sum() for c in range(10)])

cpair_rows = []
for a in range(10):
    for b in range(a + 1, 10):
        conf = (cm[a, b] + cm[b, a]) / (cm[a].sum() + cm[b].sum())
        ovl = np.minimum(p_k_given_c[:, a], p_k_given_c[:, b]).sum()
        cpair_rows.append({"pair": [class_names[a], class_names[b]], "svm_confusion": float(conf), "cluster_overlap": float(ovl)})
sc = np.array([r["svm_confusion"] for r in cpair_rows])
ov = np.array([r["cluster_overlap"] for r in cpair_rows])
rho = spearmanr(sc, ov).correlation
zdiff = (ov - ov.mean()) / ov.std() - (sc - sc.mean()) / sc.std()
for i in range(len(cpair_rows)):
    cpair_rows[i]["disagreement_z"] = float(zdiff[i])
order = np.argsort(-np.abs(zdiff))

print("spearman between svm pair confusion and cluster overlap over 45 pairs", rho)
for c in range(10):
    print(class_names[c], "svm recall %.3f cluster recall %.3f concentration %.3f" % (svm_recall[c], clu_recall[c], concentration[c]))
for i in order[:5]:
    r = cpair_rows[i]
    print(r["pair"][0], r["pair"][1], "svm conf %.3f cluster overlap %.3f z %+.2f" % (r["svm_confusion"], r["cluster_overlap"], r["disagreement_z"]))

f = open(out_path("q4", "q4c_contingency.csv"), "w")
f.write("cluster," + ",".join(class_names) + ",total\n")
for i in range(k):
    f.write(str(i) + "," + ",".join([str(v) for v in cont[i]]) + "," + str(cont[i].sum()) + "\n")
f.close()
save_json({"selection": sel_rows, "selected": best_c, "test_ari": ari, "test_nmi": nmi, "majority_mapped_acc": clu_acc, "svm_test_acc": svm_acc,
           "contingency": cont.tolist(),
           "per_class": [{"class": class_names[c], "svm_recall": float(svm_recall[c]), "cluster_recall": float(clu_recall[c]),
                          "concentration": float(concentration[c])} for c in range(10)],
           "spearman_pair_conf_vs_overlap": rho, "pairs_by_disagreement": [cpair_rows[i] for i in order]}, "q4", "q4c_results.json")

fig, ax = plt.subplots(figsize=(7, 0.35 * k + 2))
ax.imshow(cont, cmap="Blues", aspect="auto")
for i in range(k):
    for j in range(10):
        ax.text(j, i, cont[i, j], ha="center", va="center", fontsize=6, color="white" if cont[i, j] > cont.max() / 2 else "black")
ax.set_xticks(range(10))
ax.set_xticklabels(class_names, rotation=60, fontsize=8)
ax.set_yticks(range(k))
ax.set_ylabel("cluster")
ax.set_title(best_c["method"] + " k=" + str(k) + "  test ARI=%.3f  NMI=%.3f" % (ari, nmi), fontsize=9)
fig.tight_layout()
fig.savefig(out_path("q4", "q4c_contingency.png"), dpi=150)
plt.close(fig)