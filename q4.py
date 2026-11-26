"""
Q4 (bonus)  SVMs and clustering on one fixed representation

Representation: bottleneck code of the clean ConvAE selected in Q3(a) (encoder frozen),
standardised with a StandardScaler fit on the SVM training subset. Not changed anywhere below.

SVM training subset: 10,000 images, stratified from the 45k train split with the roll-number
seed. Fixed before any model selection, used for every SVM fit. Validation = full 5k split.
"""
import os
import json
import time
import argparse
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
from sklearn.metrics import (confusion_matrix, adjusted_rand_score,
                             normalized_mutual_info_score, silhouette_score)
from sklearn.exceptions import ConvergenceWarning

import common as C
from models import ConvAE
from q3 import encode

SUBSET   = 10000
CS       = (0.01, 0.1, 1.0, 10.0, 100.0)
KERNELS  = {
    "linear": dict(kernel="linear"),
    "rbf":    dict(kernel="rbf", gamma="scale"),
    "poly3":  dict(kernel="poly", degree=3, gamma="scale", coef0=1.0),
}
MAX_ITER = 200000       # safety cap for libsvm, runs that hit it are flagged
CLUSTER_KS      = (5, 8, 10, 12, 15, 20)
CLUSTER_METHODS = ("kmeans", "gmm")
N_PAIRS  = 3
N_SHOW   = 8


# ── representation ───────────────────────────────────────────────────
def get_representation(d):
    res = C.out("q3", "q3a_results.json")
    if not os.path.exists(res):
        raise SystemExit("run q3.py first, Q4 uses the autoencoder selected in Q3(a)")
    sel  = json.load(open(res))["selected"]
    blob = torch.load(C.out("ckpt", f"ae{sel}.pt"), map_location=C.DEVICE)
    ae   = ConvAE(sel).to(C.DEVICE)
    ae.load_state_dict(blob["state"])

    ytr_all = d["ytr"].cpu().numpy()
    n_sub   = min(SUBSET, len(ytr_all) - 10)
    sub_idx, _ = train_test_split(np.arange(len(ytr_all)), train_size=n_sub,
                                  stratify=ytr_all, random_state=C.SEED)
    sub_idx = np.sort(sub_idx)
    np.save(C.out("q4", "svm_subset_idx.npy"), sub_idx)

    z_all = encode(ae, d["xtr"])
    zva   = encode(ae, d["xva"])
    zte   = encode(ae, d["xte"])
    sc    = StandardScaler().fit(z_all[sub_idx])
    rep = {
        "sel": sel, "sub_idx": sub_idx,
        "z_all": sc.transform(z_all), "y_all": ytr_all,
        "ztr": sc.transform(z_all[sub_idx]), "ytr": ytr_all[sub_idx],
        "zva": sc.transform(zva), "yva": d["yva"].cpu().numpy(),
        "zte": sc.transform(zte), "yte": d["yte"].cpu().numpy(),
    }
    print(f"  representation: ae{sel} bottleneck, dim={rep['ztr'].shape[1]}, svm train subset={len(sub_idx)}")
    return rep

def fit_svc(z, y, kernel, c):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always", ConvergenceWarning)
        clf = SVC(C=c, cache_size=2000, max_iter=MAX_ITER, **KERNELS[kernel]).fit(z, y)
    hit_cap = any(issubclass(x.category, ConvergenceWarning) for x in w)
    return clf, hit_cap


# ── (a) ──────────────────────────────────────────────────────────────
def run_q4a(rep):
    C.banner("Q4(a)  C x kernel sweep (selection on val only)")
    rows = []
    for k in KERNELS:
        for c in CS:
            t0 = time.time()
            clf, hit_cap = fit_svc(rep["ztr"], rep["ytr"], k, c)
            r = {"kernel": k, "C": c,
                 "train_acc": clf.score(rep["ztr"], rep["ytr"]),
                 "val_acc":   clf.score(rep["zva"], rep["yva"]),
                 "sv_frac":   float(clf.n_support_.sum() / len(rep["ytr"])),
                 "fit_s":     time.time() - t0,
                 "hit_iter_cap": hit_cap}
            rows.append(r)
            print(f"  {k:6s} C={c:<7g} train={r['train_acc']:.4f}  val={r['val_acc']:.4f}  "
                  f"SV frac={r['sv_frac']:.3f}  {r['fit_s']:.0f}s{'  (iter cap!)' if hit_cap else ''}")

    best = max(rows, key=lambda r: r["val_acc"])
    clf, _ = fit_svc(rep["ztr"], rep["ytr"], best["kernel"], best["C"])
    test_pred = clf.predict(rep["zte"])
    test_acc  = float((test_pred == rep["yte"]).mean())
    print(f"  selected: kernel={best['kernel']} C={best['C']}  val={best['val_acc']:.4f}  TEST={test_acc:.4f}")

    with open(C.out("q4", "q4a_sweep.csv"), "w") as f:
        f.write("kernel,C,train_acc,val_acc,sv_frac,fit_s,hit_iter_cap\n")
        for r in rows:
            f.write(f"{r['kernel']},{r['C']},{r['train_acc']:.4f},{r['val_acc']:.4f},"
                    f"{r['sv_frac']:.4f},{r['fit_s']:.1f},{r['hit_iter_cap']}\n")
    C.save_json({"representation": f"ae{rep['sel']} bottleneck, standardised",
                 "subset_size": int(len(rep["ytr"])), "rows": rows,
                 "selected": {"kernel": best["kernel"], "C": best["C"], "val_acc": best["val_acc"]},
                 "test_acc": test_acc}, "q4", "q4a_results.json")

    for k in KERNELS:
        kr = [r for r in rows if r["kernel"] == k]
        fig, ax = plt.subplots(figsize=(5.5, 4))
        ax.plot(CS, [r["val_acc"] for r in kr], "o-", label="val acc")
        ax.plot(CS, [r["train_acc"] for r in kr], "s--", alpha=0.6, label="train acc")
        ax.set_xscale("log"); ax.set_xlabel("C"); ax.set_ylabel("accuracy"); ax.grid(alpha=0.3)
        ax2 = ax.twinx()
        ax2.plot(CS, [r["sv_frac"] for r in kr], "^-", color="tab:red", label="SV fraction")
        ax2.set_ylabel("support vector fraction", color="tab:red"); ax2.set_ylim(0, 1.05)
        h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
        ax.legend(h1 + h2, l1 + l2, fontsize=8, loc="center left")
        ax.set_title(f"kernel = {k}")
        fig.tight_layout(); fig.savefig(C.out("q4", f"q4a_{k}.png"), dpi=150); plt.close(fig)
    return best, test_pred


# ── (b) ──────────────────────────────────────────────────────────────
def separation(z, y, a, b):
    """squared centroid distance / mean within-class variance (trace), in the fixed representation"""
    za, zb = z[y == a], z[y == b]
    between = ((za.mean(0) - zb.mean(0)) ** 2).sum()
    within  = 0.5 * (za.var(0).sum() + zb.var(0).sum())
    return float(between / within)

def run_q4b(rep, d, best, test_pred):
    C.banner("Q4(b)  hardest class pairs")
    cm   = confusion_matrix(rep["yte"], test_pred, labels=list(range(10)))
    sym  = cm + cm.T
    pairs = sorted([(sym[a, b], a, b) for a in range(10) for b in range(a + 1, 10)], reverse=True)

    all_sep = {(a, b): separation(rep["ztr"], rep["ytr"], a, b) for _, a, b in pairs}
    sep_rank = sorted(all_sep, key=all_sep.get)       # rank 1 = least separated pair
    out_rows = []
    xtr_sub  = d["xtr"][torch.from_numpy(rep["sub_idx"]).to(C.DEVICE)].cpu()
    xte      = d["xte"].cpu()

    for errs, a, b in pairs[:N_PAIRS]:
        # the multiclass SVC is one-vs-one, so this binary SVC with the same kernel/C is the
        # exact pairwise problem it solves internally for (a, b)
        mtr = np.isin(rep["ytr"], [a, b])
        mte = np.isin(rep["yte"], [a, b])
        clf, _ = fit_svc(rep["ztr"][mtr], rep["ytr"][mtr], best["kernel"], best["C"])
        tr_idx = np.where(mtr)[0]
        te_idx = np.where(mte)[0]

        sv_local = clf.support_
        sv_f     = clf.decision_function(rep["ztr"][mtr][sv_local])
        sv_show  = sv_local[np.argsort(np.abs(sv_f))[:N_SHOW]]
        te_f     = clf.decision_function(rep["zte"][mte])
        te_show  = np.argsort(np.abs(te_f))[:N_SHOW]
        te_pred  = clf.predict(rep["zte"][mte])
        bin_acc  = float((te_pred == rep["yte"][mte]).mean())
        wrong    = te_pred != rep["yte"][mte]

        row = {"pair": [C.CLASSES[a], C.CLASSES[b]],
               "multiclass_test_confusions": int(errs),
               "binary_test_acc": bin_acc,
               "binary_sv_frac": float(len(sv_local) / mtr.sum()),
               "mean_abs_f_test_errors":  float(np.abs(te_f[wrong]).mean()) if wrong.any() else None,
               "mean_abs_f_test_correct": float(np.abs(te_f[~wrong]).mean()),
               "frac_test_inside_margin": float((np.abs(te_f) < 1).mean()),
               "separation":  all_sep[(a, b)],
               "separation_rank_of_45": sep_rank.index((a, b)) + 1,
               "separation_median_all_pairs": float(np.median(list(all_sep.values())))}
        out_rows.append(row)
        print(f"  {C.CLASSES[a]:>10s} vs {C.CLASSES[b]:<10s} confusions={errs}  binary acc={bin_acc:.3f}  "
              f"SV frac={row['binary_sv_frac']:.3f}  inside margin={row['frac_test_inside_margin']:.3f}  "
              f"separation={row['separation']:.3f} (rank {row['separation_rank_of_45']}/45)")

        fig, axes = plt.subplots(2, N_SHOW, figsize=(1.6 * N_SHOW, 4.2))
        for i in range(N_SHOW):
            ax = axes[0, i]
            if i < len(sv_show):
                gi = tr_idx[sv_show[i]]
                ax.imshow(xtr_sub[gi].permute(1, 2, 0).numpy())
                fv = clf.decision_function(rep["ztr"][[gi]])[0]
                ax.set_title(f"{C.CLASSES[rep['ytr'][gi]][:5]}\nf={fv:+.2f}", fontsize=7)
            ax.axis("off")
            ax = axes[1, i]
            gi = te_idx[te_show[i]]
            ax.imshow(xte[gi].permute(1, 2, 0).numpy())
            ax.set_title(f"{C.CLASSES[rep['yte'][gi]][:5]}\nf={te_f[te_show[i]]:+.2f}", fontsize=7)
            ax.axis("off")
        axes[0, 0].text(-0.1, 0.5, "train SVs", transform=axes[0, 0].transAxes, rotation=90,
                        va="center", ha="right", fontsize=8)
        axes[1, 0].text(-0.1, 0.5, "test, near\nboundary", transform=axes[1, 0].transAxes, rotation=90,
                        va="center", ha="right", fontsize=8)
        fig.suptitle(f"{C.CLASSES[a]} (f<0) vs {C.CLASSES[b]} (f>0), {best['kernel']} C={best['C']}", fontsize=9)
        fig.tight_layout()
        fig.savefig(C.out("q4", f"q4b_{C.CLASSES[a]}_{C.CLASSES[b]}.png"), dpi=150)
        plt.close(fig)

    C.save_json({"test_confusion": cm.tolist(), "pairs": out_rows}, "q4", "q4b_results.json")
    return cm


# ── (c) ──────────────────────────────────────────────────────────────
def make_clusterer(method, k):
    if method == "kmeans":
        return KMeans(n_clusters=k, n_init=10, random_state=C.SEED)
    return GaussianMixture(n_components=k, covariance_type="diag", random_state=C.SEED)

def run_q4c(rep, cm):
    C.banner("Q4(c)  clustering (labels never used for fitting or selection)")
    sel_rows = []
    for m in CLUSTER_METHODS:
        for k in CLUSTER_KS:
            cl  = make_clusterer(m, k).fit(rep["z_all"])
            lab = cl.predict(rep["zva"])
            s   = silhouette_score(rep["zva"], lab) if len(set(lab)) > 1 else -1.0
            sel_rows.append({"method": m, "k": k, "val_silhouette": float(s)})
            print(f"  {m:6s} k={k:2d}  val silhouette={s:.4f}")
    best = max(sel_rows, key=lambda r: r["val_silhouette"])
    print(f"  selected: {best['method']} k={best['k']}")

    cl   = make_clusterer(best["method"], best["k"]).fit(rep["z_all"])
    lab  = cl.predict(rep["zte"])
    yte  = rep["yte"]
    ari  = adjusted_rand_score(yte, lab)
    nmi  = normalized_mutual_info_score(yte, lab)
    k    = best["k"]
    cont = np.zeros((k, 10), dtype=int)
    for c_, y_ in zip(lab, yte):
        cont[c_, y_] += 1

    # evaluation only: map each cluster to its majority class
    major   = cont.argmax(1)
    clu_acc = float(cont.max(1).sum() / cont.sum())
    svm_acc = float(np.trace(cm) / cm.sum())
    print(f"  test ARI={ari:.4f}  NMI={nmi:.4f}  majority-mapped acc={clu_acc:.4f}  (SVM test acc={svm_acc:.4f})")

    # per class: SVM recall vs how concentrated the class is in one cluster
    p_k_given_c = cont / cont.sum(0, keepdims=True)                 # (k, 10)
    svm_recall  = np.diag(cm) / cm.sum(1)
    concentration = p_k_given_c.max(0)
    clu_recall  = np.array([cont[major == c, c].sum() / cont[:, c].sum() for c in range(10)])

    # per pair: SVM confusion rate vs overlap of the two classes' cluster distributions
    pair_rows = []
    for a in range(10):
        for b in range(a + 1, 10):
            conf = (cm[a, b] + cm[b, a]) / (cm[a].sum() + cm[b].sum())
            ovl  = np.minimum(p_k_given_c[:, a], p_k_given_c[:, b]).sum()
            pair_rows.append({"pair": [C.CLASSES[a], C.CLASSES[b]], "svm_confusion": float(conf),
                              "cluster_overlap": float(ovl)})
    sc  = np.array([r["svm_confusion"] for r in pair_rows])
    ov  = np.array([r["cluster_overlap"] for r in pair_rows])
    rho = spearmanr(sc, ov).correlation
    zdiff = (ov - ov.mean()) / ov.std() - (sc - sc.mean()) / sc.std()
    for r, z in zip(pair_rows, zdiff):
        r["disagreement_z"] = float(z)       # >0: clustering mixes them more than the SVM confuses them
    order = np.argsort(-np.abs(zdiff))

    print(f"  spearman(SVM pair confusion, cluster overlap) over 45 pairs = {rho:.3f}")
    print("  class         SVM recall  cluster recall  concentration")
    for c in range(10):
        print(f"  {C.CLASSES[c]:12s}   {svm_recall[c]:.3f}        {clu_recall[c]:.3f}          {concentration[c]:.3f}")
    print("  largest pair disagreements:")
    for i in order[:5]:
        r = pair_rows[i]
        print(f"    {r['pair'][0]:>10s}-{r['pair'][1]:<10s} SVM conf={r['svm_confusion']:.3f}  "
              f"cluster overlap={r['cluster_overlap']:.3f}  z={r['disagreement_z']:+.2f}")

    with open(C.out("q4", "q4c_contingency.csv"), "w") as f:
        f.write("cluster," + ",".join(C.CLASSES) + ",total\n")
        for i in range(k):
            f.write(f"{i}," + ",".join(str(v) for v in cont[i]) + f",{cont[i].sum()}\n")
    C.save_json({"selection": sel_rows, "selected": best, "test_ari": ari, "test_nmi": nmi,
                 "majority_mapped_acc": clu_acc, "svm_test_acc": svm_acc,
                 "contingency": cont.tolist(),
                 "per_class": [{"class": C.CLASSES[c], "svm_recall": float(svm_recall[c]),
                                "cluster_recall": float(clu_recall[c]),
                                "concentration": float(concentration[c])} for c in range(10)],
                 "spearman_pair_conf_vs_overlap": rho,
                 "pairs_by_disagreement": [pair_rows[i] for i in order]}, "q4", "q4c_results.json")

    fig, ax = plt.subplots(figsize=(7, 0.35 * k + 2))
    ax.imshow(cont, cmap="Blues", aspect="auto")
    for i in range(k):
        for j in range(10):
            ax.text(j, i, cont[i, j], ha="center", va="center", fontsize=6,
                    color="white" if cont[i, j] > cont.max() / 2 else "black")
    ax.set_xticks(range(10)); ax.set_xticklabels(C.CLASSES, rotation=60, fontsize=8)
    ax.set_yticks(range(k)); ax.set_ylabel("cluster")
    ax.set_title(f"{best['method']} k={k}  test ARI={ari:.3f}  NMI={nmi:.3f}", fontsize=9)
    fig.tight_layout(); fig.savefig(C.out("q4", "q4c_contingency.png"), dpi=150); plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="small slices, only to check the code runs")
    args = ap.parse_args()
    C.QUICK = args.quick
    if C.QUICK:
        SUBSET = 2000

    C.banner(f"Q4   roll={C.ROLL_NO}  seed={C.SEED}  device={C.DEVICE}")
    d   = C.load_data()
    rep = get_representation(d)
    best, test_pred = run_q4a(rep)
    cm = run_q4b(rep, d, best, test_pred)
    run_q4c(rep, cm)
