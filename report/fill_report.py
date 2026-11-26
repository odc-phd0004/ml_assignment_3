"""
Reads ../outputs/*/*.json and writes report/gen/ (number macros + table bodies) for main.tex.
Usage (from the repo root):  python report/fill_report.py [--outputs outputs]
"""
import os
import json
import math
import argparse
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from verdicts import make_verdicts

HERE = os.path.dirname(os.path.abspath(__file__))
CLASSES = ["airplane", "automobile", "bird", "cat", "deer",
           "dog", "frog", "horse", "ship", "truck"]


TABLES = {"tab_q1a.tex": 9, "tab_q1b.tex": 3, "tab_q2.tex": 9, "tab_q2_class.tex": 7,
          "tab_q3a.tex": 6, "tab_q3b.tex": 4, "tab_q3c.tex": 6, "tab_q4a.tex": 5, "tab_q4b.tex": 7,
          "tab_q4c_sel.tex": 7, "tab_q4c_class.tex": 4, "tab_q4c_pairs.tex": 4}


def load(outdir, *parts):
    p = os.path.join(outdir, *parts)
    if not os.path.exists(p):
        print(f"  missing {p}")
        return None
    with open(p) as f:
        return json.load(f)

def pct(x, nd=1):
    return "--" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{100 * x:.{nd}f}"

def f3(x):
    return "--" if x is None else f"{x:.3f}"

def f4(x):
    return "--" if x is None else f"{x:.4f}"

def mse(x):
    return "--" if x is None else f"{x:.4f}"

def num(x):
    return f"{x:,}".replace(",", "{,}")

def sci(x):
    m, e = f"{x:.0e}".split("e")
    return f"${m}\\!\\times\\!10^{{{int(e)}}}$"

def gC(x):
    return f"{x:g}"

def tex_escape(s):
    return s.replace("_", "\\_")

def write(gen, name, text):
    if name in TABLES:
        text = text + "\\bottomrule\n"
    with open(os.path.join(gen, name), "w") as f:
        f.write(text)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outputs", default=os.path.join(HERE, "..", "outputs"))
    ap.add_argument("--preview", action="store_true",
                    help="stamp every page with PREVIEW (for layout checks on --quick outputs)")
    args = ap.parse_args()
    od  = args.outputs
    gen = os.path.join(HERE, "gen")
    os.makedirs(gen, exist_ok=True)
    macros = {}

    # placeholders first, so main.tex always compiles; real tables overwrite them below
    if os.path.exists(os.path.join(gen, "fig_q4b.tex")):
        os.remove(os.path.join(gen, "fig_q4b.tex"))
    for name, ncols in TABLES.items():
        write(gen, name, "\\textbf{\\color{red}run fill\\_report.py}" + " &" * (ncols - 1) + " \\\\\n")

    # ── Q1(a) ────────────────────────────────────────────────────────
    q1a = load(od, "q1", "q1a_results.json")
    if q1a:
        names = {"mlp": "MLP", "mlp_reg": "MLP + dropout/wd", "cnn": "CNN"}
        rows = []
        for k, lab in names.items():
            r = q1a[k]
            rows.append(f"{lab} & {num(r['params'])} & {sci(r['lr'])} & {r['best_epoch']} & "
                        f"{pct(r['max_train_acc'])} & {pct(r['train_acc@best'])} & {pct(r['val_acc@best'])} & "
                        f"{pct(r['gap@best'])} & {pct(r['test_acc'])} \\\\")
        write(gen, "tab_q1a.tex", "\n".join(rows) + "\n")
        for k, tag in [("mlp", "Mlp"), ("mlp_reg", "Reg"), ("cnn", "Cnn")]:
            macros[f"QA{tag}Test"]   = pct(q1a[k]["test_acc"])
            macros[f"QA{tag}Val"]    = pct(q1a[k]["val_acc@best"])
            macros[f"QA{tag}MaxTr"]  = pct(q1a[k]["max_train_acc"])
            macros[f"QA{tag}Gap"]    = pct(q1a[k]["gap@best"])
            macros[f"QA{tag}Params"] = num(q1a[k]["params"])

    # ── Q1(b) ────────────────────────────────────────────────────────
    q1b = load(od, "q1", "q1b_memorisation.json")
    if q1b:
        s = q1b["summary"]
        macros.update({
            "MemSubset":     num(s["subset_size"]),
            "MemNoise":      pct(s["noise_frac"]),
            "MemParams":     num(s["params"]),
            "MemEpochs":     str(s["epochs"]),
            "MemPeakEp":     str(s["val_peak_epoch"]),
            "MemPeakVal":    pct(s["val_peak_acc"]),
            "MemFinalVal":   pct(s["val_final_acc"]),
            "MemNoisyPeak":  pct(s["noisy_fit_at_peak"]),
            "MemCleanPeak":  pct(s["clean_fit_at_peak"]),
            "MemTruePeak":   pct(s["noisy_true_at_peak"]),
            "MemNoisyFinal": pct(s["noisy_fit_final"]),
            "MemCleanFinal": pct(s["clean_fit_final"]),
            "MemNoisyFifty": str(s["epoch_noisy_fit_50"] or "--"),
            "MemNoisyNinety": str(s["epoch_noisy_fit_90"] or "--"),
            "MemPerEx":      str(round(s["params"] / s["subset_size"])),
        })
        rows = [
            f"Val.\\ accuracy & {pct(s['val_peak_acc'])} & {pct(s['val_final_acc'])} \\\\",
            f"Train, clean labels & {pct(s['clean_fit_at_peak'])} & {pct(s['clean_fit_final'])} \\\\",
            f"Corrupted: fits wrong label & {pct(s['noisy_fit_at_peak'])} & {pct(s['noisy_fit_final'])} \\\\",
            f"Corrupted: predicts true class & {pct(s['noisy_true_at_peak'])} & "
            f"{pct(q1b['history']['noisy_true'][-1])} \\\\",
        ]
        write(gen, "tab_q1b.tex", "\n".join(rows) + "\n")

    # ── Q2 ───────────────────────────────────────────────────────────
    q2 = load(od, "q2", "q2_results.json")
    if q2:
        cond = {"clean": "clean", "pixperm": "pixel perm.", "patch8": "patch shuffle"}
        rows, last = [], None
        for r in q2["table"]:
            if last is not None and r["condition"] != last:
                rows.append("\\midrule")
            last = r["condition"]
            rows.append(f"{cond[r['condition']]} & {r['model'].upper()} & {num(r['params'])} & {sci(r['lr'])} & "
                        f"{pct(r['val_acc'])} & {pct(r['test_acc'])} & {f3(r['conf_correct'])} & "
                        f"{f3(r['conf_wrong'])} & {f3(r['ece'])} \\\\")
        write(gen, "tab_q2.tex", "\n".join(rows) + "\n")
        g = q2["derived"]["cnn_minus_mlp"]
        dr = q2["derived"]["drop_vs_clean"]
        macros.update({"GapClean": pct(g["clean"]), "GapPix": pct(g["pixperm"]), "GapPatch": pct(g["patch8"]),
                       "DropMlpPix": pct(dr["mlp_pixperm"]), "DropCnnPix": pct(dr["cnn_pixperm"]),
                       "DropMlpPatch": pct(dr["mlp_patch8"]), "DropCnnPatch": pct(dr["cnn_patch8"])})
        # per-class accuracy, CNN across the three conditions
        an = q2["analysis"]
        rows = []
        for c in CLASSES:
            vals = [an[n]["per_class_acc"][c] for n in ["cnn", "cnn_pixperm", "cnn_patch8",
                                                        "mlp", "mlp_pixperm", "mlp_patch8"]]
            rows.append(f"{c} & " + " & ".join(pct(v, 0) for v in vals) + " \\\\")
        write(gen, "tab_q2_class.tex", "\n".join(rows) + "\n")

    # ── Q3 ───────────────────────────────────────────────────────────
    q3a = load(od, "q3", "q3a_results.json")
    if q3a:
        rows = []
        for r in q3a["rows"]:
            mark = "$\\checkmark$" if r["bottleneck"] == q3a["selected"] else ""
            rows.append(f"{r['bottleneck']} & {3072 / r['bottleneck']:.0f}$\\times$ & {num(r['params'])} & "
                        f"{r['best_epoch']} & {mse(r['val_mse'])} & {mark} \\\\")
        write(gen, "tab_q3a.tex", "\n".join(rows) + "\n")
        macros.update({"AEsel": str(q3a["selected"]), "AEselTestMSE": mse(q3a["selected_test_mse"])})

    q3b = load(od, "q3", "q3b_results.json")
    if q3b:
        rows = []
        for r in q3b["rows"]:
            ps = "--" if r["psnr_db"] is None or math.isinf(r["psnr_db"]) else f"{r['psnr_db']:.1f}"
            rows.append(f"{r['input']} & {pct(r['cnn_test_acc'])} & {mse(r['mse_to_clean'])} & {ps} \\\\")
        write(gen, "tab_q3b.tex", "\n".join(rows) + "\n")
        acc = {r["input"]: r["cnn_test_acc"] for r in q3b["rows"]}
        macros.update({
            "DnClean": pct(acc["clean test"]), "DnNoisy": pct(acc["noisy test"]),
            "DnAE":    pct(acc["clean-AE recon of noisy"]), "DnDAE": pct(acc["denoising-AE recon of noisy"]),
            "DnAEclean": pct(acc["clean-AE recon of clean"]),
            "DaeBestEp": str(q3b["dae_protocol"]["best_epoch"]),
            "DaeValMSE": mse(q3b["dae_protocol"]["val_mse_noisy_in"]),
        })

    q3c = load(od, "q3", "q3c_results.json")
    if q3c:
        rows = []
        for r in q3c["rows"]:
            nm = r["model"].replace("dae", "DAE-").replace("ae", "AE-")
            rows.append(f"{nm} & {r['dim']} & {mse(r['test_recon_mse'])} & {gC(r['probe_C'])} & "
                        f"{pct(r['probe_val_acc'])} & {pct(r['probe_test_acc'])} \\\\")
        write(gen, "tab_q3c.tex", "\n".join(rows) + "\n")
        macros["ProbeRho"] = f"{q3c['spearman_quality_vs_probe']:.2f}"

    # ── Q4 ───────────────────────────────────────────────────────────
    q4a = load(od, "q4", "q4a_results.json")
    if q4a:
        rows, last = [], None
        sel = q4a["selected"]
        for r in q4a["rows"]:
            if last is not None and r["kernel"] != last:
                rows.append("\\midrule")
            last = r["kernel"]
            star = "$^\\dagger$" if r["hit_iter_cap"] else ""
            b = r["kernel"] == sel["kernel"] and r["C"] == sel["C"]
            v = f"\\textbf{{{pct(r['val_acc'])}}}" if b else pct(r["val_acc"])
            rows.append(f"{r['kernel']} & {gC(r['C'])} & {pct(r['train_acc'])} & {v} & "
                        f"{pct(r['sv_frac'])}{star} \\\\")
        write(gen, "tab_q4a.tex", "\n".join(rows) + "\n")
        macros.update({"SVMkernel": sel["kernel"], "SVMC": gC(sel["C"]), "SVMval": pct(sel["val_acc"]),
                       "SVMtest": pct(q4a["test_acc"]), "SVMsubset": num(q4a["subset_size"])})

    q4b = load(od, "q4", "q4b_results.json")
    if q4b:
        rows, figs = [], []
        for r in q4b["pairs"]:
            a, b = r["pair"]
            ferr = "--" if r["mean_abs_f_test_errors"] is None else f"{r['mean_abs_f_test_errors']:.2f}"
            rows.append(f"{a}--{b} & {r['multiclass_test_confusions']} & {pct(r['binary_test_acc'])} & "
                        f"{pct(r['binary_sv_frac'])} & {pct(r['frac_test_inside_margin'])} & {ferr} / "
                        f"{r['mean_abs_f_test_correct']:.2f} & {r['separation']:.3f} ({r['separation_rank_of_45']}) \\\\")
            figs.append(f"\\fig{{q4/q4b_{a}_{b}.png}}{{\\linewidth}}\\\\[2pt]")
        write(gen, "tab_q4b.tex", "\n".join(rows) + "\n")
        write(gen, "fig_q4b.tex", "\n".join(figs) + "\n")
        macros["SepMedian"] = f"{q4b['pairs'][0]['separation_median_all_pairs']:.3f}"
        p = [r["pair"] for r in q4b["pairs"]]
        for i, tag in enumerate(["One", "Two", "Three"][:len(p)]):
            macros[f"Pair{tag}"] = f"{p[i][0]}--{p[i][1]}"

    q4c = load(od, "q4", "q4c_results.json")
    if q4c:
        ks = sorted({r["k"] for r in q4c["selection"]})
        meth = []
        for r in q4c["selection"]:
            if r["method"] not in meth:
                meth.append(r["method"])
        head = "method & " + " & ".join(f"$k{{=}}{k}$" for k in ks) + " \\\\"
        rows = [head, "\\midrule"]
        for m in meth:
            vals = {r["k"]: r["val_silhouette"] for r in q4c["selection"] if r["method"] == m}
            cells = []
            for k in ks:
                v = f"{vals[k]:.3f}"
                if m == q4c["selected"]["method"] and k == q4c["selected"]["k"]:
                    v = f"\\textbf{{{v}}}"
                cells.append(v)
            rows.append(f"{'k-means' if m == 'kmeans' else 'GMM (diag)'} & " + " & ".join(cells) + " \\\\")
        write(gen, "tab_q4c_sel.tex", "\n".join(rows) + "\n")

        rows = [f"{r['class']} & {pct(r['svm_recall'])} & {pct(r['cluster_recall'])} & {pct(r['concentration'])} \\\\"
                for r in q4c["per_class"]]
        write(gen, "tab_q4c_class.tex", "\n".join(rows) + "\n")
        rows = [f"{r['pair'][0]}--{r['pair'][1]} & {pct(r['svm_confusion'])} & {pct(r['cluster_overlap'])} & "
                f"{r['disagreement_z']:+.2f} \\\\" for r in q4c["pairs_by_disagreement"][:6]]
        write(gen, "tab_q4c_pairs.tex", "\n".join(rows) + "\n")
        macros.update({
            "CluMethod": "k-means" if q4c["selected"]["method"] == "kmeans" else "GMM (diagonal)",
            "CluK": str(q4c["selected"]["k"]), "CluSil": f"{q4c['selected']['val_silhouette']:.3f}",
            "CluARI": f"{q4c['test_ari']:.3f}", "CluNMI": f"{q4c['test_nmi']:.3f}",
            "CluAcc": pct(q4c["majority_mapped_acc"]), "CluRho": f"{q4c['spearman_pair_conf_vs_overlap']:.2f}",
        })

    sp = [f for f in os.listdir(os.path.join(od, "split")) if f.startswith("split_seed")] \
        if os.path.isdir(os.path.join(od, "split")) else []
    if sp:
        macros["RollSeed"] = sp[0][len("split_seed"):-len(".npz")]

    macros.update(make_verdicts(q1a, q1b, q2, q3a, q3b, q3c, q4a, q4b, q4c))

    with open(os.path.join(gen, "preview.tex"), "w") as f:
        if args.preview:
            f.write("\\usepackage{draftwatermark}\n\\SetWatermarkText{PREVIEW: TEST-RUN NUMBERS}\n"
                    "\\SetWatermarkScale{0.45}\n\\SetWatermarkColor[gray]{0.85}\n")
        else:
            f.write("% no watermark\n")

    lines = [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in macros.items()]
    write(gen, "numbers.tex", "\n".join(lines) + "\n")
    print(f"  wrote {len(macros)} macros and tables to {gen}")


if __name__ == "__main__":
    main()
