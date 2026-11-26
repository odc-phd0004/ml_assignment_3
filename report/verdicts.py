"""
Result-dependent sentences for main.tex.

Each conclusion follows a decision rule that is stated in the report *before* the results
(thresholds below). fill_report.py calls make_verdicts() and writes the sentences as macros,
so the wording always matches the numbers in outputs/.
"""

CLASSES = ["airplane", "automobile", "bird", "cat", "deer",
           "dog", "frog", "horse", "ship", "truck"]

# thresholds used by the decision rules (also quoted in the report text)
FIT_GAP     = 0.10   # Q1a: MLP max-train minus val >= 10 points -> not underfitting
CLOSE_HALF  = 0.50   # Q1a: regularisation must recover >= 50% of the CNN advantage to explain it
CHANCE_BAND = 0.20   # Q1b: wrong-label fit below 20% (chance 10%) counts as "not yet memorising"
SEED_NOISE  = 0.02   # Q2b: changes below 2 points treated as seed noise
KEEP_A      = 0.50   # Q2c: CNN keeps >= 50% of its advantage -> explanation A
KEEP_B      = 0.20   # Q2c: CNN keeps <= 20% of its advantage -> explanation B
RECOVER     = 0.50   # Q3b: denoising must recover >= 50% of the noise-induced drop
AGREE_RHO   = 0.80   # Q3c


def p(x):            # percentage
    return f"{100 * x:.1f}\\%"

def pt(x):           # percentage points
    return f"{100 * x:.1f}"

def sp(x):           # signed points, typeset minus
    return f"${100 * x:+.1f}$"

def cls_list(names):
    names = [f"\\emph{{{n}}}" for n in names]
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]


def make_verdicts(q1a, q1b, q2, q3a, q3b, q3c, q4a, q4b, q4c):
    v = {}

    # ── Q1(a) ────────────────────────────────────────────────────────
    if q1a:
        mlp, reg, cnn = q1a["mlp"], q1a["mlp_reg"], q1a["cnn"]
        fit_gap = mlp["max_train_acc"] - mlp["val_acc@best"]
        h2_out  = fit_gap >= FIT_GAP
        if h2_out:
            v["VQoneAunder"] = (
                f"The MLP is not short of capacity. Its training accuracy climbs to {p(mlp['max_train_acc'])} "
                f"while validation accuracy stays at {p(mlp['val_acc@best'])}, a gap of {pt(fit_gap)} points, "
                f"so underfitting (H2) cannot explain its poor generalisation. This leaves ordinary "
                f"overfitting and the missing prior.")
        else:
            v["VQoneAunder"] = (
                f"The MLP reaches only {p(mlp['max_train_acc'])} training accuracy, within {pt(fit_gap)} points "
                f"of its validation accuracy ({p(mlp['val_acc@best'])}), so with this budget underfitting (H2) "
                f"remains a plausible contributor.")

        adv = cnn["val_acc@best"] - mlp["val_acc@best"]
        if adv <= 0:
            v["VQoneAreg"] = (f"The CNN does not outperform the MLP on validation ({p(cnn['val_acc@best'])} vs "
                              f"{p(mlp['val_acc@best'])}), so there is no gap for H1 or H3 to explain.")
            h3_out = False
        else:
            closed = (reg["val_acc@best"] - mlp["val_acc@best"]) / adv
            h3_out = closed < CLOSE_HALF
            first = (f"Regularisation changes the MLP's train--validation gap from {pt(mlp['gap@best'])} to "
                     f"{pt(reg['gap@best'])} points, but moves validation accuracy by only "
                     f"{sp(reg['val_acc@best'] - mlp['val_acc@best'])} points. ") if h3_out else \
                    (f"Regularisation moves the MLP's validation accuracy by "
                     f"{sp(reg['val_acc@best'] - mlp['val_acc@best'])} points. ")
            v["VQoneAreg"] = first + (
                f"This recovers {max(closed, 0) * 100:.0f}\\% of the CNN's {pt(adv)}-point advantage, "
                + ("so generic overfitting (H3) explains little of the difference."
                   if h3_out else "so a large share of the MLP's deficit is ordinary overfitting (H3)."))

        tadv = cnn["test_acc"] - mlp["test_acc"]
        v["QtwoLead"] = (f"On clean test images the CNN leads by {pt(tadv)} points (\\cref{{tab:q2}})."
                         if tadv > 0 else
                         f"On clean test images the CNN does not lead ({sp(tadv)} points, \\cref{{tab:q2}}).")
        v["TransQone"] = (
            "Q1 thus leaves us with an MLP that has capacity to spare but generalises poorly, and a CNN of the "
            "same size that generalises better. The obvious suspect is the spatial assumption built into the "
            "convolution, and Q2 tests that suspicion directly by taking the assumption away."
            if adv > 0 else
            "Q1 thus leaves the CNN's spatial assumption untested as a source of advantage, since the CNN did not "
            "outperform the MLP here. Q2 examines the assumption directly by taking it away.")
        if adv > 0 and h2_out and h3_out:
            v["VQoneAconc"] = (
                "What remains is the explanation we set out to test (H1). With the same number of parameters, "
                "the model that assumes locality and weight sharing generalises better, while the MLP spends "
                "its capacity fitting the training images.")
            v["SumQoneA"] = (f"an MLP fits CIFAR10 well but generalises {pt(adv)} points worse than an equal-size "
                             "CNN, and regularisation does not close the gap, which points to the missing spatial prior")
        else:
            parts = []
            if not h2_out: parts.append("underfitting")
            if adv > 0 and not h3_out: parts.append("generic overfitting")
            v["VQoneAconc"] = ("The evidence therefore supports H1 only in part: "
                               + (" and ".join(parts) if parts else "the CNN shows no advantage")
                               + " also contributes to the MLP's poor accuracy.")
            v["SumQoneA"] = "the MLP's deficit is only partly explained by the missing spatial prior"

    # ── Q1(b) ────────────────────────────────────────────────────────
    if q1b:
        s   = q1b["summary"]
        P   = s["val_peak_epoch"]
        e50 = s["epoch_noisy_fit_50"]
        clean_first = s["noisy_fit_at_peak"] < CHANCE_BAND and (e50 is None or e50 > P)
        if clean_first:
            v["VQoneB"] = (
                f"Up to epoch {P} the network behaves as if the corrupted labels were not there. Validation "
                f"accuracy rises to its peak of {p(s['val_peak_acc'])}, {p(s['noisy_true_at_peak'])} of the "
                f"corrupted examples are predicted as their \\emph{{true}} class, and only "
                f"{p(s['noisy_fit_at_peak'])} agree with their wrong label, close to the 10\\% chance level. "
                + (f"Memorisation starts only after this point: the wrong-label fit passes 50\\% at epoch {e50} "
                   f"and ends at {p(s['noisy_fit_final'])}, while validation accuracy falls to "
                   f"{p(s['val_final_acc'])}. "
                   if e50 is not None else
                   f"The wrong-label fit never reaches 50\\% within {s['epochs']} epochs (final "
                   f"{p(s['noisy_fit_final'])}), and validation accuracy ends at {p(s['val_final_acc'])}. ")
                + "Useful structure is therefore learned \\emph{before} memorisation begins, and it is the later "
                  "memorisation that erodes generalisation.")
            v["SumQoneB"] = (f"with noisy labels, the shared structure is learned first (validation peaks at epoch "
                             f"{P}) and memorisation follows")
        else:
            v["VQoneB"] = (
                f"Here the two phases overlap. At the validation peak (epoch {P}, {p(s['val_peak_acc'])}) the "
                f"network already agrees with {p(s['noisy_fit_at_peak'])} of the wrong labels, well above the "
                f"10\\% chance level, "
                + (f"and the wrong-label fit passes 50\\% at epoch {e50}. " if e50 else ". ")
                + "Some useful structure is learned early, but memorisation is under way before it is complete.")
            v["SumQoneB"] = "with noisy labels, learning of shared structure and memorisation overlap"

    # ── Q2 ───────────────────────────────────────────────────────────
    if q2:
        acc = {(r["model"], r["condition"]): r for r in q2["table"]}
        gc  = q2["derived"]["cnn_minus_mlp"]["clean"]
        gp  = q2["derived"]["cnn_minus_mlp"]["pixperm"]
        gs  = q2["derived"]["cnn_minus_mlp"]["patch8"]
        dr  = q2["derived"]["drop_vs_clean"]

        mlp_same = abs(dr["mlp_pixperm"]) < SEED_NOISE
        s1 = (f"As predicted, the MLP is essentially unaffected ({sp(-dr['mlp_pixperm'])} points), "
              if mlp_same else
              f"The MLP changes by {sp(-dr['mlp_pixperm'])} points, more than the seed noise we expected, ")
        s2 = f"while the CNN loses {pt(dr['cnn_pixperm'])} points. "
        if gc <= 0:
            s3 = "Since the CNN had no advantage on clean images, this test cannot confirm the explanation from (a)."
            v["SumQtwoB"] = "pixel permutation hurts the CNN"
        elif gp <= SEED_NOISE:
            s3 = (f"The CNN's {pt(gc)}-point advantage is gone (CNN$-$MLP: {sp(gp)} points). This is what the "
                  "explanation from (a) predicts: everything the CNN gains over the MLP comes from pixels that "
                  "are spatial neighbours.")
            v["SumQtwoB"] = "removing pixel neighbourhoods erases the CNN's advantage"
        elif gp < 0.3 * gc:
            s3 = (f"The CNN's advantage shrinks from {pt(gc)} to {pt(gp)} points, so most of it depends on "
                  "pixel neighbourhoods, as the explanation from (a) predicts.")
            v["SumQtwoB"] = "removing pixel neighbourhoods removes most of the CNN's advantage"
        else:
            s3 = (f"The CNN keeps {pt(gp)} of its {pt(gc)}-point advantage, so neighbourhood structure explains "
                  "only part of it.")
            v["SumQtwoB"] = "removing pixel neighbourhoods removes only part of the CNN's advantage"
        v["VQtwoB"] = s1 + s2 + s3

        if gc > 0:
            keep = gs / gc
            base = (f"Patch shuffling costs the CNN {pt(dr['cnn_patch8'])} points and the MLP "
                    f"{pt(dr['mlp_patch8'])}, leaving a CNN$-$MLP gap of {pt(gs)} points, "
                    f"{max(keep, 0) * 100:.0f}\\% of the clean gap. ")
            if keep >= KEEP_A:
                v["VQtwoC"] = base + ("By our rule this supports explanation A: most of what the CNN exploits "
                                      "lies inside $8{\\times}8$ neighbourhoods, and the global arrangement of the "
                                      "object matters much less.")
                v["SumQtwoC"] = "keeping only local $8{\\times}8$ neighbourhoods preserves most of it"
            elif keep <= KEEP_B:
                v["VQtwoC"] = base + ("By our rule this supports explanation B: local neighbourhoods alone are "
                                      "not enough, and the CNN relies on the global layout of the image.")
                v["SumQtwoC"] = "local neighbourhoods alone do not preserve it, so the global layout matters"
            else:
                v["VQtwoC"] = base + ("This lies between our two thresholds: local structure carries part of the "
                                      "CNN's advantage and the global layout carries the rest.")
                v["SumQtwoC"] = "local neighbourhoods preserve part of it and the global layout the rest"
            v["VQtwoC"] += (f" Compared with the pixel permutation, which cost the CNN {pt(dr['cnn_pixperm'])} "
                            f"points, keeping neighbourhoods intact limits its loss to {pt(dr['cnn_patch8'])}.")
        else:
            v["VQtwoC"] = "Without a clean CNN advantage, the patch experiment cannot separate A from B."
            v["SumQtwoC"] = "the patch experiment is inconclusive"

        # confidence / error analysis
        an = q2["analysis"]
        cc = [(acc[("cnn", c)]["conf_correct"], acc[("cnn", c)]["conf_wrong"]) for c in ["clean", "pixperm", "patch8"]]
        always = all(a > b for a, b in cc)
        conf = ("In every condition the CNN is more confident on its correct than on its wrong predictions "
                if always else "The CNN's confidence does not always separate correct from wrong predictions ")
        conf += (f"(mean max-probability {cc[0][0]:.2f}/{cc[0][1]:.2f} clean, {cc[1][0]:.2f}/{cc[1][1]:.2f} "
                 f"permuted, {cc[2][0]:.2f}/{cc[2][1]:.2f} patch-shuffled), so its confidence remains a usable "
                 "signal of error. " if always else
                 f"(clean {cc[0][0]:.2f}/{cc[0][1]:.2f}, permuted {cc[1][0]:.2f}/{cc[1][1]:.2f}, patch "
                 f"{cc[2][0]:.2f}/{cc[2][1]:.2f}). ")
        e = [acc[("cnn", c)]["ece"] for c in ["clean", "pixperm", "patch8"]]
        conf += (f"Its calibration error is {e[0]:.3f} on clean images, {e[1]:.3f} under permutation and "
                 f"{e[2]:.3f} under patch shuffling. ")

        def drops(cond):
            d = {c: an["cnn"]["per_class_acc"][c] - an[f"cnn_{cond}"]["per_class_acc"][c] for c in CLASSES}
            order = sorted(d, key=d.get, reverse=True)
            return d, order
        dpx, opx = drops("pixperm")
        dpt, opt = drops("patch8")
        last = opt[-1]
        least = (f"\\emph{{{last}}} least ({pt(dpt[last])})" if dpt[last] >= 0 else
                 f"\\emph{{{last}}} even gains {pt(-dpt[last])} points")
        conf += (f"Per class (\\cref{{tab:q2class}}), pixel permutation hurts {cls_list(opx[:2])} most "
                 f"({pt(dpx[opx[0]])} and {pt(dpx[opx[1]])} points), while patch shuffling hurts "
                 f"{cls_list(opt[:2])} most ({pt(dpt[opt[0]])} and {pt(dpt[opt[1]])} points) and {least}.")
        v["VQtwoConf"] = conf

    # ── Q3(a) ────────────────────────────────────────────────────────
    if q3a:
        rows = sorted(q3a["rows"], key=lambda r: r["bottleneck"])
        sel  = q3a["selected"]
        widest = rows[-1]["bottleneck"]
        mono = all(rows[i]["val_mse"] > rows[i + 1]["val_mse"] for i in range(len(rows) - 1))
        mses = ", ".join(f"{r['val_mse']:.4f}" for r in rows)
        dims = ", ".join(str(r["bottleneck"]) for r in rows)
        txt = (f"Validation error falls monotonically with code width, from {rows[0]['val_mse']:.4f} at $d={rows[0]['bottleneck']}$ "
               f"to {rows[-1]['val_mse']:.4f} at $d={rows[-1]['bottleneck']}$, "
               if mono else
               f"Validation error does not fall monotonically with code width ({mses} for $d={dims}$); ")
        txt += ((f"so the selected model is $d={sel}$" if mono else f"the lowest value, and so the selection, is at $d={sel}$")
                + (", the widest code, as expected when nothing but pixel error is rewarded."
                   if sel == widest else ", not the widest code."))
        v["VQthreeA"] = txt

    # ── Q3(b) ────────────────────────────────────────────────────────
    if q3b:
        a   = {r["input"]: r for r in q3b["rows"]}
        c   = a["clean test"]["cnn_test_acc"]
        n   = a["noisy test"]["cnn_test_acc"]
        ae  = a["clean-AE recon of noisy"]["cnn_test_acc"]
        dae = a["denoising-AE recon of noisy"]["cnn_test_acc"]
        aec = a["clean-AE recon of clean"]["cnn_test_acc"]
        drop = c - n
        txt = (f"The noise costs the fixed CNN {pt(drop)} points ({p(c)} $\\rightarrow$ {p(n)}). ")
        if aec < c - 0.01:
            txt += (f"Reconstruction has a price of its own: on clean-AE reconstructions of \\emph{{clean}} images "
                    f"the CNN scores {p(aec)}, {pt(c - aec)} points below the originals, because the "
                    f"reconstructions lose fine detail the CNN was trained on. ")
        txt += (f"On denoising-AE reconstructions of the noisy images it scores {p(dae)} "
                f"(clean AE: {p(ae)}). ")
        mse_n = a["noisy test"]["mse_to_clean"]
        mse_d = a["denoising-AE recon of noisy"]["mse_to_clean"]
        if drop < SEED_NOISE:
            txt += "Noise of this strength barely affects the classifier, so there is little for denoising to recover."
            v["SumQthreeB"] = "the chosen noise barely affects the classifier"
        else:
            rec = (dae - n) / drop
            if rec >= RECOVER:
                txt += (f"Denoising recovers {rec * 100:.0f}\\% of the accuracy lost to noise, so by our rule it "
                        "does recover most of the information the classifier needs.")
                v["SumQthreeB"] = f"denoising recovers {rec * 100:.0f}\\% of the accuracy lost to noise"
            elif dae > n + 0.01:
                txt += (f"Denoising recovers {rec * 100:.0f}\\% of the accuracy lost to noise: part of the "
                        "information comes back, but less than half of it.")
                v["SumQthreeB"] = f"denoising recovers only {rec * 100:.0f}\\% of the accuracy lost to noise"
            else:
                txt += ("Denoising does not help the classifier: it does better on the noisy images themselves "
                        "than on their reconstructions, so the information lost in reconstruction outweighs the "
                        "noise removed.")
                v["SumQthreeB"] = "denoising does not recover the accuracy lost to noise"
            if mse_d > mse_n:
                txt += (f" Pixel error and usefulness also disagree here: the denoised images are further from the "
                        f"clean ones in MSE ({mse_d:.4f}) than the noisy inputs ({mse_n:.4f}).")
        v["VQthreeB"] = txt

    # ── Q3(c) ────────────────────────────────────────────────────────
    if q3c:
        rows = q3c["rows"]
        rho  = q3c["spearman_quality_vs_probe"]
        best_mse   = min(rows, key=lambda r: r["test_recon_mse"])
        best_probe = max(rows, key=lambda r: r["probe_test_acc"])
        nm = lambda m: m.replace("dae", "DAE-").replace("ae", "AE-")
        rho = round(rho, 2)
        if rho >= AGREE_RHO:
            txt = (f"The two quantities largely agree (Spearman $\\rho={rho:.2f}$): better reconstruction goes with "
                   f"more linearly decodable class information, and {nm(best_probe['model'])} is best on "
                   f"both counts" if best_mse["model"] == best_probe["model"] else
                   f"The two quantities largely agree (Spearman $\\rho={rho:.2f}$), although the lowest MSE "
                   f"({nm(best_mse['model'])}) and the best probe ({nm(best_probe['model'])}) come from "
                   f"different encoders")
        else:
            txt = (f"The two quantities do not agree well (Spearman $\\rho={rho:.2f}$): the lowest MSE comes from "
                   f"{nm(best_mse['model'])} but the best probe from {nm(best_probe['model'])}"
                   if best_mse["model"] != best_probe["model"] else
                   f"The two quantities agree only partly (Spearman $\\rho={rho:.2f}$): {nm(best_mse['model'])} is "
                   f"best on both, but the other encoders are ranked differently by MSE and by the probe")
        txt += ". With only four encoders, and probe capacity growing with code width, this ranking is suggestive rather than conclusive."
        dae = [r for r in rows if r["model"].startswith("dae")]
        if dae:
            d = dae[0]
            same = [r for r in rows if r["model"] == f"ae{d['dim']}"]
            if same:
                s = same[0]
                txt += (f" The cleanest comparison holds the width fixed: the denoising encoder and the clean "
                        f"encoder with $d={d['dim']}$ differ by {abs(d['test_recon_mse'] - s['test_recon_mse']):.4f} "
                        f"in MSE and by {sp(d['probe_test_acc'] - s['probe_test_acc'])} points in probe accuracy "
                        f"(denoising minus clean).")
        v["VQthreeC"] = txt
        v["SumQthreeC"] = ("reconstruction quality and class information rank the encoders alike"
                           if rho >= AGREE_RHO else
                           "reconstruction quality is a poor guide to class information")

    # ── Q4(a) ────────────────────────────────────────────────────────
    if q4a:
        rows = q4a["rows"]
        parts = []
        for k in ["linear", "rbf", "poly3"]:
            kr = [r for r in rows if r["kernel"] == k]
            if not kr:
                continue
            lo, hi = kr[0], kr[-1]
            best = max(kr, key=lambda r: r["val_acc"])
            overfit = hi["val_acc"] < best["val_acc"] - 0.005
            name = {"linear": "linear", "rbf": "RBF", "poly3": "cubic"}[k]
            head = (f"For the {name} kernel, $C={lo['C']:g}$ gives {p(lo['train_acc'])} train and "
                    f"{p(lo['val_acc'])} validation accuracy with {p(lo['sv_frac'])} of the points as support "
                    f"vectors; ")
            if overfit:
                tail_k = (f"validation accuracy peaks at $C={best['C']:g}$ ({p(best['val_acc'])}) and then falls to "
                          f"{p(hi['val_acc'])} at $C={hi['C']:g}$, while train accuracy reaches {p(hi['train_acc'])}.")
            elif best is hi:
                tail_k = (f"validation accuracy is highest at the largest value, $C={hi['C']:g}$ "
                          f"({p(hi['val_acc'])}), where train accuracy reaches {p(hi['train_acc'])}.")
            else:
                tail_k = (f"validation accuracy peaks at $C={best['C']:g}$ ({p(best['val_acc'])}) and stays close to "
                          f"it up to $C={hi['C']:g}$, where train accuracy reaches {p(hi['train_acc'])}.")
            parts.append(head + tail_k)
        sel = q4a["selected"]
        Cs  = sorted({r["C"] for r in rows})
        lo_rows = [r for r in rows if r["C"] == Cs[0]]
        hi_rows = [r for r in rows if r["C"] == Cs[-1]]
        lo_gap  = max(r["train_acc"] - r["val_acc"] for r in lo_rows)
        hi_gap  = min(r["train_acc"] - r["val_acc"] for r in hi_rows)
        lo_best = all(r["val_acc"] < max(x["val_acc"] for x in rows if x["kernel"] == r["kernel"]) - 0.005
                      for r in lo_rows)
        tail = []
        if lo_gap < 0.05 and lo_best:
            tail.append(f"At $C={Cs[0]:g}$ every kernel underfits: train and validation accuracy are both below "
                        f"their best and within {pt(lo_gap)} points of each other.")
        # change over the last tenfold step of C, per kernel
        steps = []
        for k in ["linear", "rbf", "poly3"]:
            kr = [r for r in rows if r["kernel"] == k]
            if len(kr) >= 2:
                steps.append((k, kr[-1]["train_acc"] - kr[-2]["train_acc"], kr[-1]["val_acc"] - kr[-2]["val_acc"]))
        if hi_gap >= 0.10:
            dtr = ", ".join(f"{sp(a)}/{sp(b)}" for _, a, b in steps)
            tail.append(f"At $C={Cs[-1]:g}$ every kernel is in the overfitting regime: training accuracy exceeds "
                        f"validation accuracy by at least {pt(hi_gap)} points, and the last tenfold increase of $C$ "
                        f"changes train/validation accuracy by {dtr} points for the linear, RBF and cubic kernels, "
                        f"so most of the extra fit does not carry over to new images.")
        elif hi_gap > 0.03:
            tail.append(f"At $C={Cs[-1]:g}$ the train--validation gap opens to at least {pt(hi_gap)} points, "
                        "the beginning of overfitting.")
        v["VQfourA"] = (" ".join(parts) + " " + " ".join(tail) +
                        f" The selected {sel['kernel']} SVM with $C={sel['C']:g}$ scores {p(sel['val_acc'])} on "
                        f"validation and {p(q4a['test_acc'])} on test.")

    # ── Q4(b) ────────────────────────────────────────────────────────
    if q4b:
        pr = q4b["pairs"]
        ranks = [r["separation_rank_of_45"] for r in pr]
        low = sum(1 for x in ranks if x <= 15)
        names = [f"{r['pair'][0]}--{r['pair'][1]}" for r in pr]
        txt = (f"{['None', 'One', 'Two', 'All three'][low]} of the {['zero', 'one', 'two', 'three'][len(pr)]} hard pairs "
               f"{'is' if low == 1 else 'are'} among the 15 least separated of the 45 pairs in the representation "
               f"(ranks {', '.join(str(x) for x in ranks)}), ")
        txt += ("so the SVM's errors largely reflect classes whose codes overlap. "
                if low >= 2 else
                "so low centroid separation alone does not explain which pairs are hard. ")
        inside = [r["frac_test_inside_margin"] for r in pr]
        txt += (f"Between {p(min(inside))} and {p(max(inside))} of their test points fall inside the margin "
                f"($|f|<1$), and the wrongly classified ones sit closer to the boundary than the correct ones "
                f"(mean $|f|$ "
                + ", ".join(f"{r['mean_abs_f_test_errors']:.2f} vs {r['mean_abs_f_test_correct']:.2f}"
                            for r in pr if r["mean_abs_f_test_errors"] is not None)
                + "). ")
        if low >= 2:
            txt += ("This fits how the code was learned: it was trained only to reconstruct pixels, so nothing in "
                    "its objective pulls apart classes whose images are similar at the pixel level, and the SVM "
                    "can only draw a boundary through the overlap.")
        v["VQfourB"] = txt

    # ── Q4(c) ────────────────────────────────────────────────────────
    if q4c:
        pc = q4c["per_class"]
        diff = sorted(pc, key=lambda r: r["svm_recall"] - r["cluster_recall"])
        sv_better, cl_better = diff[-1], diff[0]
        pairs = q4c["pairs_by_disagreement"]
        pos = max(pairs, key=lambda r: r["disagreement_z"])
        neg = min(pairs, key=lambda r: r["disagreement_z"])
        txt = (f"Clustering recovers far less class structure than the SVM ({p(q4c['majority_mapped_acc'])} "
               f"majority-mapped accuracy against {p(q4c['svm_test_acc'])}), "
               if q4c["majority_mapped_acc"] < q4c["svm_test_acc"] - 0.05 else
               f"Clustering recovers a comparable amount of class structure "
               f"({p(q4c['majority_mapped_acc'])} majority-mapped accuracy against {p(q4c['svm_test_acc'])} for the SVM), ")
        txt += (f"yet the two agree on which pairs are hard only "
                + ("weakly" if q4c["spearman_pair_conf_vs_overlap"] < 0.5 else "moderately"
                   if q4c["spearman_pair_conf_vs_overlap"] < 0.8 else "strongly")
                + f" (Spearman {q4c['spearman_pair_conf_vs_overlap']:.2f}). ")
        txt += (f"The clearest disagreement is \\emph{{{pos['pair'][0]}}}--\\emph{{{pos['pair'][1]}}}: the SVM "
                f"confuses it only {p(pos['svm_confusion'])} of the time, yet the two classes share "
                f"{p(pos['cluster_overlap'])} of their cluster distribution. Clustering, which follows the "
                f"directions of largest variance, treats them as one group, while the supervised margin finds "
                f"a direction that separates them. ")
        txt += (f"In the other direction, \\emph{{{neg['pair'][0]}}}--\\emph{{{neg['pair'][1]}}} is the pair the "
                f"SVM confuses most relative to how much clustering mixes it ({p(neg['svm_confusion'])} confusion, "
                f"{p(neg['cluster_overlap'])} overlap). ")
        txt += (f"Per class, \\emph{{{sv_better['class']}}} shows the largest advantage of the SVM "
                f"({p(sv_better['svm_recall'])} vs {p(sv_better['cluster_recall'])} recall)"
                + (f", while \\emph{{{cl_better['class']}}} is recovered better by clustering "
                   f"({p(cl_better['cluster_recall'])} vs {p(cl_better['svm_recall'])})."
                   if cl_better["cluster_recall"] > cl_better["svm_recall"] else "."))
        v["VQfourC"] = txt
        gap = q4c["svm_test_acc"] - q4c["majority_mapped_acc"]
        v["SumQfour"] = (
            f"the same label-free code gives {p(q4c['svm_test_acc'])} test accuracy to a supervised SVM but only "
            f"{p(q4c['majority_mapped_acc'])} to majority-mapped clustering, and the two readers disagree on which "
            "classes belong together, so labels reveal directions in the code that its dominant variance hides"
            if gap > 0.05 else
            f"the same label-free code gives similar accuracy to the SVM ({p(q4c['svm_test_acc'])}) and to "
            f"majority-mapped clustering ({p(q4c['majority_mapped_acc'])}), yet the two still disagree on "
            "individual pairs of classes")

    return v
