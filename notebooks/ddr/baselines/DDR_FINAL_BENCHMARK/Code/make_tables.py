#!/usr/bin/env python3
"""Generate the tables and in-text numbers of the ICCSCI 2027 paper (Procedia Computer Science format).

Every number written to tables/*.tex and tables/numbers.tex is read from the
frozen result and audit files of the project repository. Do not edit the
generated files by hand. Rerun this script whenever the FINAL results change.

Usage
    python scripts/make_tables.py --repo PATH_TO_REPO [--out tables]
        [--ddr-metrics ddr_metrics.csv] [--ddr-robust ddr_robust.csv]
        [--ddr-audit200 ddr_audit200.csv]

Optional DDR inputs (add them when the corresponding work is complete):
    ddr_metrics.csv   one row per method and seed on the official DDR test split,
                      columns: method, seed, QWK, Macro_F1, far_error
    ddr_robust.csv    DDR comparisons coded like robust_conclusions.csv (subset all),
                      columns: method, reference, metric, decision, delta_image
    ddr_audit200.csv  one row per audited test image of the 200-pair random audit,
                      column manual_decision in {SAME, RELATED, DIFFERENT}

Method codes follow the project repository (A0 = cross-entropy, ...).
"""
import argparse
import json
import math
from pathlib import Path

import pandas as pd

APTOS_V2 = "notebooks/aptos/baselines/APTOS_FINAL_BENCHMARK_NEW/APTOS_FINAL_BENCHMARK_V2"
LOCK_GD1 = "notebooks/aptos/baselines/FullTrainAptosGD1/OneSeed/FullTrain/selection_lock.json"
LOCK_GD2 = "notebooks/aptos/baselines/FullTrainAptosGD2/evidence/selection_lock_gd2.json"
LOCK_CORAL = "notebooks/aptos/baselines/CoralV2/Tuning/selection_lock_coral_v2.json"
APTOS_AUDIT = "data/aptos/reports/dataset_audit.json"
APTOS_NEARDUP = "data/aptos/reports/near_duplicate_report.json"
APTOS_BOUNDED = "data/aptos/reports/bounded_review_summary.json"
APTOS_XCHECK = "data/aptos/data_quality/crosscheck_agreement_v1.json"
APTOS_SPLIT = "data/aptos/splits/split_report.json"
APTOS_MASKS = "data/aptos/splits/sensitivity_test_masks_preregistered.csv"
APTOS_META = "data/aptos/reports/shortcut_baseline_results.json"
DDR_GRADES = "notebooks/ddr/audit/grades.csv"
DDR_SUMMARY = "notebooks/ddr/audit/summary.json"
DDR_EXACT = "notebooks/ddr/audit/exact_summary.csv"
DDR_EXACT_PAIRS = "notebooks/ddr/audit/exact_pairs.csv"
DDR_REVIEW = "notebooks/ddr/data_quality/manual_review.csv"
DDR_MASK = "notebooks/ddr/data_quality/sensitivity_exclude_test.csv"

# (repository code, name printed in the paper, family)
METHODS = [
    ("A0", "CE", "nominal"),
    ("CE_OVERSAMPLING", "CE + oversampling", "nominal"),
    ("FOCAL", "Focal", "nominal"),
    ("A3", "CB-Focal", "nominal"),
    ("A4", r"$\sqrt{\mathrm{CB}}$-Focal", "nominal"),
    ("LOGIT_ADJUSTMENT", "Logit adjustment", "nominal"),
    ("SORD", "SORD", "distance"),
    ("NULS", "NULS", "distance"),
    ("SLACE", "SLACE", "distance"),
    ("CDW_CE", "CDW-CE", "distance"),
    ("CE_CS", "CE-CS", "distance"),
    ("MEAN_VARIANCE", "Mean-Variance", "distance"),
    ("A11", "CumBCE", "cumulative"),
    ("CORAL", "CORAL", "cumulative"),
    ("CORN", "CORN", "cumulative"),
    ("A6", "CE + CumBCE", "composite"),
    ("A8", r"$\sqrt{\mathrm{CB}}$-Focal + CumBCE", "composite"),
    ("A12", r"$\sqrt{\mathrm{CB}}$-Focal + adaptive CumBCE", "composite"),
    ("A9", r"$\sqrt{\mathrm{CB}}$-Focal + EMD$^2$", "composite"),
]
FAMILIES = [
    ("nominal", "Nominal and imbalance-oriented losses"),
    ("distance", "Distance-aware targets and penalties"),
    ("cumulative", "Cumulative and threshold models"),
    ("composite", "Composite losses"),
]
NAME = {code: name for code, name, _ in METHODS}
REF_NAME = {"A0": "CE", "SLACE": "SLACE"}
METRIC_NAME = {"QWK": "QWK", "Macro_F1": "Macro-F1", "far_error": "Far-error"}
MARK = {
    ("robust_better", "A0"): r"\vartriangle",
    ("robust_better", "SLACE"): r"\blacktriangle",
    ("robust_worse", "A0"): r"\triangledown",
    ("robust_worse", "SLACE"): r"\blacktriangledown",
}
MARK_ORDER = list(MARK.keys())
HP_KEYS = {
    "A3": ["beta", "gamma"], "A4": ["beta", "gamma"], "A6": ["lambda"], "A8": ["lambda"],
    "A9": ["lambda"], "A12": ["alpha"], "SLACE": ["alpha"], "FOCAL": ["gamma"],
    "LOGIT_ADJUSTMENT": ["tau"], "NULS": ["sigma"], "SORD": ["q", "s"], "CE_CS": ["lambda"],
    "CDW_CE": ["alpha"], "MEAN_VARIANCE": ["lambda1", "lambda2"], "CORAL": ["bias_lr_mult"],
}
HP_TEX = {"beta": r"\beta", "gamma": r"\gamma", "lambda": r"\lambda", "alpha": r"\alpha",
          "tau": r"\tau", "sigma": r"\sigma", "q": "q", "s": "s", "lambda1": r"\lambda_1",
          "lambda2": r"\lambda_2", "bias_lr_mult": "m"}
PENDING = r"\pending{DDR}"


def load_json(repo, rel):
    with open(Path(repo) / rel, encoding="utf-8") as fh:
        return json.load(fh)


def load_csv(repo, rel):
    return pd.read_csv(Path(repo) / rel)


def n_fmt(x):
    return f"{int(round(x)):,}"


def sd_fmt(x, digits):
    s = f"{x:.{digits}f}"
    return s[1:] if s.startswith("0.") else s


def signed(x, digits):
    return f"${x:+.{digits}f}$"


def cp_upper(k, n, alpha=0.05):
    """Upper limit of the two-sided Clopper-Pearson interval for k successes in n trials."""
    if k >= n:
        return 1.0
    target = alpha / 2.0
    lo, hi = k / n, 1.0
    for _ in range(200):
        p = (lo + hi) / 2.0
        cdf = sum(math.comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(k + 1))
        if cdf > target:
            lo = p
        else:
            hi = p
    return (lo + hi) / 2.0


def metric_cell(mean, sd, metric, marks):
    if metric == "far_error":
        text = f"{100 * mean:.2f}$\\pm${sd_fmt(100 * sd, 2)}"
    else:
        text = f"{mean:.3f}$\\pm${sd_fmt(sd, 3)}"
    if marks:
        text += "$^{" + "".join(marks) + "}$"
    return text


def marks_for(robust, method, metric):
    if robust is None:
        return []
    sub = robust[(robust.method == method) & (robust.metric == metric)]
    out = []
    for key in MARK_ORDER:
        decision, ref = key
        if ((sub.reference == ref) & (sub.decision == decision)).any():
            out.append(MARK[key])
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", required=True, help="root of the project repository")
    ap.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / "tables"))
    ap.add_argument("--ddr-metrics")
    ap.add_argument("--ddr-robust")
    ap.add_argument("--ddr-audit200")
    args = ap.parse_args()
    repo, out = args.repo, Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    num = {}

    # ---------------- APTOS benchmark ----------------
    main_table = load_csv(repo, f"{APTOS_V2}/main_table.csv")
    main_table = main_table[(main_table.subset == "all") & (main_table.scale == "raw")].set_index("method")
    assert set(main_table.index) == set(NAME), "method set differs from the paper's list"
    robust_all = load_csv(repo, f"{APTOS_V2}/robust_conclusions.csv")
    stats = load_json(repo, f"{APTOS_V2}/statistics.json")
    robust = robust_all[robust_all.subset == "all"]
    seed_metrics = load_csv(repo, f"{APTOS_V2}/oof_seed_metrics.csv")
    cms = load_json(repo, f"{APTOS_V2}/confusion_matrices.json")

    num["NMethods"] = str(len(stats["methods"]))
    num["NSeeds"] = str(len(stats["seeds"]))
    num["SeedList"] = ", ".join(str(s) for s in stats["seeds"][:-1]) + f" and {stats['seeds'][-1]}"
    num["NBoot"] = n_fmt(stats["reps"])
    num["FamilySize"] = str(stats["family_size"])
    num["NFolds"] = "5"
    num["NOOF"] = str(len(stats["methods"]) * len(stats["seeds"]))
    num["NFoldEvals"] = str(len(stats["methods"]) * len(stats["seeds"]) * 5)
    num["NCompPerUnit"] = str(len(robust))
    for subset, tag in [("all", ""), ("M", "M"), ("exclude_fold0_validation", "Ex")]:
        counts = robust_all[robust_all.subset == subset].decision.value_counts()
        num[f"NRobustBetter{tag}"] = str(int(counts.get("robust_better", 0)))
        num[f"NRobustWorse{tag}"] = str(int(counts.get("robust_worse", 0)))
        num[f"NInsufficient{tag}"] = str(int(counts.get("insufficient_evidence", 0)))
    num["QwkMin"] = f"{main_table.QWK_mean.min():.3f}"
    num["QwkMax"] = f"{main_table.QWK_mean.max():.3f}"
    num["QwkSdMin"] = f"{main_table.QWK_std.min():.3f}"
    num["QwkSdMax"] = f"{main_table.QWK_std.max():.3f}"
    for code, tag in [("A0", "CE"), ("SLACE", "SLACE"), ("SORD", "SORD"), ("NULS", "NULS"), ("CDW_CE", "CDW"),
                      ("CORAL", "CORAL"), ("CORN", "CORN"), ("CE_OVERSAMPLING", "OS"), ("A8", "AEight")]:
        row = main_table.loc[code]
        num[f"Qwk{tag}"] = f"{row.QWK_mean:.3f}"
        num[f"Fone{tag}"] = f"{row.Macro_F1_mean:.3f}"
        num[f"Far{tag}"] = f"{100 * row.far_error_mean:.2f}"
    for code, tag in [("A0", "CE"), ("SORD", "SORD"), ("NULS", "NULS"), ("CDW_CE", "CDW")]:
        row = main_table.loc[code]
        num[f"Adj{tag}"] = f"{100 * (1 - row.Accuracy_mean - row.far_error_mean):.1f}"  # errors of exactly one grade
    scaled = seed_metrics[(seed_metrics.subset == "all") & (seed_metrics.scale == "scaled")].groupby("method").ECE15.mean()
    raw = seed_metrics[(seed_metrics.subset == "all") & (seed_metrics.scale == "raw")].groupby("method").ECE15.mean()
    for code, tag in [("A0", "CE"), ("SORD", "SORD"), ("NULS", "NULS")]:
        num[f"EceRaw{tag}"] = f"{100 * raw[code]:.1f}"
        num[f"EceScaled{tag}"] = f"{100 * scaled[code]:.1f}"

    # per-grade recall and predicted share from the out-of-fold confusion matrices (mean over seeds)
    pg = {}
    for e in cms:
        if e["scale"] != "raw":
            continue
        m = pd.DataFrame(e["confusion_matrix"]).values.astype(float)
        recall = m.diagonal() / m.sum(axis=1)
        share = m.sum(axis=0) / m.sum()
        true_share = m.sum(axis=1) / m.sum()
        pg.setdefault(e["method"], []).append((recall, share, true_share))
    def mean_of(method, idx, grade):
        vals = [t[idx][grade] for t in pg[method]]
        return sum(vals) / len(vals)
    num["CeRecOne"] = f"{mean_of('A0', 0, 1):.3f}"
    num["CeRecThree"] = f"{mean_of('A0', 0, 3):.3f}"
    num["CeRecFour"] = f"{mean_of('A0', 0, 4):.3f}"
    num["SordRecThree"] = f"{mean_of('SORD', 0, 3):.3f}"
    num["SordRecFour"] = f"{mean_of('SORD', 0, 4):.3f}"
    num["SordPredThree"] = f"{100 * mean_of('SORD', 1, 3):.1f}"
    num["TrueThree"] = f"{100 * mean_of('SORD', 2, 3):.1f}"
    num["CoralRecOne"] = f"{mean_of('CORAL', 0, 1):.3f}"
    num["CoralRecThree"] = f"{mean_of('CORAL', 0, 3):.3f}"

    # ---------------- Table: per-grade recall, error distance and calibration ----------------
    pg_methods = ["A0", "SLACE", "SORD", "NULS", "CDW_CE", "CORAL", "CORN"]
    rows = [r"\begin{tabular}{lccccccccc}", r"\toprule",
            r" & \multicolumn{5}{c}{Recall by grade} & \multicolumn{2}{c}{Errors (\%)} & \multicolumn{2}{c}{ECE (\%)} \\",
            r"\cmidrule(lr){2-6}\cmidrule(lr){7-8}\cmidrule(lr){9-10}",
            r"Method & 0 & 1 & 2 & 3 & 4 & One grade & $\geq$2 grades & Raw & Scaled \\", r"\midrule"]
    for code in pg_methods:
        r = main_table.loc[code]
        rec = [f"{mean_of(code, 0, g):.3f}" for g in range(5)]
        adj = 100 * (1 - r.Accuracy_mean - r.far_error_mean)
        rows.append(f"{NAME[code]} & " + " & ".join(rec) + f" & {adj:.1f} & {100 * r.far_error_mean:.2f} & {100 * raw[code]:.1f} & {100 * scaled[code]:.1f} \\\\")
    rows += [r"\bottomrule", r"\end{tabular}"]
    (out / "tab_pergrade_tabular.tex").write_text("% Generated by scripts/make_tables.py. Do not edit by hand.\n" + "\n".join(rows) + "\n", encoding="utf-8")

    # ---------------- duplicate-mask sensitivity (descriptive, no tests) ----------------
    def mean_by(subset, col):
        sel = seed_metrics[(seed_metrics.subset == subset) & (seed_metrics.scale == "raw")]
        return sel.groupby("method")[col].mean()
    q_all = mean_by("all", "QWK")
    for subset, tag in [("unique_pixel_test_keep", "Unique"), ("phash4_filtered_test_keep", "Phash")]:
        q, fe = mean_by(subset, "QWK"), mean_by(subset, "far_error")
        num[f"MaskQwkShift{tag}"] = f"{(q - q_all).abs().max():.3f}"
        num[f"MaskQwkMin{tag}"], num[f"MaskQwkMax{tag}"] = f"{q.min():.3f}", f"{q.max():.3f}"
        for code, t in [("A0", "CE"), ("SLACE", "SLACE"), ("SORD", "SORD"), ("NULS", "NULS"), ("CDW_CE", "CDW")]:
            num[f"Far{t}{tag}"] = f"{100 * fe[code]:.2f}"

    # ---------------- hyperparameter selection ----------------
    gd1, gd2, coral = load_json(repo, LOCK_GD1), load_json(repo, LOCK_GD2), load_json(repo, LOCK_CORAL)
    trials, hps = {}, {}
    for code, entry in gd1["choices"].items():
        trials[code], hps[code] = entry["n_trials"], entry["hp"]
    coral_initial = 0
    for code, entry in gd2["choices"].items():
        if code == "CORAL":
            # configuration evaluated before the CORAL threshold initialization was finalized; it counts towards the budget
            coral_initial = len(entry["candidates"])
            continue
        trials[code], hps[code] = len(entry["candidates"]), entry["job"]["hp"]
    entry = coral["choices"]["CORAL"]
    trials["CORAL"], hps["CORAL"] = coral_initial + len(entry["candidates"]), entry["job"]["hp"]
    assert set(trials) == set(NAME)
    num["TrialsCORAL"] = str(trials["CORAL"])
    num["TrialsMin"] = str(min(trials.values()))
    num["TrialsMax"] = str(max(trials.values()))
    num["TrialsTotal"] = str(sum(trials.values()))
    num["NUntuned"] = str(sum(1 for v in trials.values() if v == 1))
    def hp_panel(families, total=False):
        """One panel of the two-panel hyperparameter table (families side by side to save space)."""
        rows_ = [r"\begin{tabular}[t]{llc}", r"\toprule", r"Method & Selected hyperparameters & Trials \\", r"\midrule"]
        for fam, fam_name in FAMILIES:
            if fam not in families:
                continue
            rows_.append(r"\multicolumn{3}{l}{\textit{" + fam_name + r"}} \\")
            for code, name, f in METHODS:
                if f != fam:
                    continue
                vals = []
                for k in HP_KEYS.get(code, []):
                    v = hps[code].get(k)
                    if v is None:
                        continue
                    v = "1/30" if (k == "lambda1" and abs(v - 1 / 30) < 1e-9) else f"{v:g}"
                    vals.append(f"${HP_TEX[k]}={v}$")
                rows_.append(f"\\quad {name} & {', '.join(vals) if vals else 'none'} & {trials[code]} \\\\")
        if total:
            rows_ += [r"\midrule", f"Total, all {len(trials)} methods & & {sum(trials.values())} \\\\"]
        rows_ += [r"\bottomrule", r"\end{tabular}"]
        return rows_
    lines = hp_panel({"nominal", "distance"}) + [r"\hspace{1.2em}"] + hp_panel({"cumulative", "composite"}, total=True)
    (out / "tab_hparams_tabular.tex").write_text("% Generated by scripts/make_tables.py. Do not edit by hand.\n" + "\n".join(lines) + "\n", encoding="utf-8")

    # ---------------- APTOS audit ----------------
    audit = load_json(repo, APTOS_AUDIT)
    neardup = load_json(repo, APTOS_NEARDUP)
    bounded = load_json(repo, APTOS_BOUNDED)
    xcheck = load_json(repo, APTOS_XCHECK)["overall"]
    split = load_json(repo, APTOS_SPLIT)["S0"]
    masks = load_csv(repo, APTOS_MASKS)
    meta = pd.DataFrame(load_json(repo, APTOS_META))
    meta = meta[(meta.scenario == "S0") & (meta.partition == "test") & (meta.model == "size_majority")]
    num["AptosN"] = n_fmt(audit["source_n"])
    num["AptosExcl"] = n_fmt(audit["excluded_unique_n"])
    num["AptosExclPct"] = f"{100 * audit['excluded_unique_n'] / audit['source_n']:.2f}"
    num["AptosKept"] = n_fmt(audit["eligible_n"])
    num["AptosClusters"] = n_fmt(split["n_clusters"])
    num["AptosUniquePix"] = n_fmt(split["n_unique_pixels"])
    num["AptosExactGroups"] = n_fmt(audit["exact"]["duplicate_groups"])
    num["AptosExactImages"] = n_fmt(audit["exact"]["images_in_duplicate_groups"])
    num["AptosExactConflict"] = n_fmt(audit["exact"]["conflicting_groups"])
    num["AptosPairs"] = n_fmt(neardup["total_possible_pairs"])
    num["AptosCand"] = n_fmt(neardup["n_nonexact_candidates"])
    num["AptosTopN"] = n_fmt(bounded["top_n"])
    num["AptosSampleN"] = n_fmt(bounded["sample_n"])
    num["AptosSampleLo"] = n_fmt(bounded["sample_range"][0])
    num["AptosSampleHi"] = n_fmt(bounded["sample_range"][1])
    num["AptosReviewed"] = n_fmt(bounded["n_completed"])
    num["AptosSameCapture"] = n_fmt(neardup["confirmed_categories"].get("A", 0))
    num["AptosCPUpper"] = f"{100 * cp_upper(0, bounded['sample_n']):.2f}"
    num["AptosXcheckN"] = str(xcheck["n"])
    num["AptosXcheckAgree"] = str(round(xcheck["agreement"] * xcheck["n"]))
    num["AptosKappa"] = f"{xcheck['kappa']:.3f}"
    sizes = {p: [f["partitions"][p]["n_images"] for f in split["folds"]] for p in ("train", "validation", "test")}
    for p, tag in [("train", "Train"), ("validation", "Val"), ("test", "Test")]:
        num[f"Aptos{tag}Min"], num[f"Aptos{tag}Max"] = n_fmt(min(sizes[p])), n_fmt(max(sizes[p]))
    num["AptosMaskUnique"] = n_fmt(int(masks.unique_pixel_test_keep.sum()))
    num["AptosMaskPhash"] = n_fmt(int(masks.phash4_filtered_test_keep.sum()))
    num["AptosMetaQwk"] = f"{meta.qwk.mean():.3f}"
    num["AptosMetaQwkSd"] = f"{meta.qwk.std(ddof=1):.3f}"
    m0 = pd.DataFrame(cms[0]["confusion_matrix"]).values.sum(axis=1)  # true grade counts over all out-of-fold images
    for g, word in enumerate(["Zero", "One", "Two", "Three", "Four"]):
        num[f"AptosG{word}"] = n_fmt(m0[g])

    # ---------------- DDR audit ----------------
    grades = load_csv(repo, DDR_GRADES).set_index("split")
    summary = load_json(repo, DDR_SUMMARY)
    exact = load_csv(repo, DDR_EXACT)
    exact = exact[(exact.scope == "all") & (exact.key == "pixel_sha")].iloc[0]
    pairs = load_csv(repo, DDR_EXACT_PAIRS)
    review = load_csv(repo, DDR_REVIEW).manual_decision.value_counts()
    mask = load_csv(repo, DDR_MASK)
    split_i = pairs.id_i.str.split("/").str[0]
    split_j = pairs.id_j.str.split("/").str[0]
    train_test = int((((split_i == "train") & (split_j == "test")) | ((split_i == "test") & (split_j == "train"))).sum())
    num["DDRN"] = n_fmt(grades.loc["all", "total"])
    num["DDRUngradable"] = n_fmt(grades.loc["all", "g5"])
    num["DDRGradable"] = n_fmt(grades.loc["all", "grade04"])
    num["DDRTrain"] = n_fmt(grades.loc["train", "grade04"])
    num["DDRValid"] = n_fmt(grades.loc["valid", "grade04"])
    num["DDRTest"] = n_fmt(grades.loc["test", "grade04"])
    num["DDRTestGThree"] = n_fmt(grades.loc["test", "g3"])
    num["DDRExactPairs"] = n_fmt(exact["pairs"])
    num["DDRExactGroups"] = n_fmt(exact["groups"])
    num["DDRExactImages"] = n_fmt(exact["images"])
    num["DDRExactConflict"] = n_fmt(exact["conflict_groups"])
    num["DDRCrossGroups"] = n_fmt(exact["cross_groups"])
    num["DDRCrossTrainTest"] = n_fmt(train_test)
    num["DDRCand"] = n_fmt(summary["screen_total"] - summary["exact"])
    num["DDRScored"] = n_fmt(summary["scored"])
    num["DDRReviewed"] = n_fmt(summary["high"])
    num["DDRSame"] = n_fmt(review.get("SAME", 0))
    num["DDRRelated"] = n_fmt(review.get("RELATED", 0))
    num["DDRDifferent"] = n_fmt(review.get("DIFFERENT", 0))
    num["DDRMasked"] = n_fmt(len(mask))
    num["DDRTestKept"] = n_fmt(grades.loc["test", "grade04"] - len(mask))
    if args.ddr_audit200:
        a = pd.read_csv(args.ddr_audit200)
        k = int((a.manual_decision == "SAME").sum())
        num["DDRAuditN"], num["DDRAuditSame"] = n_fmt(len(a)), n_fmt(k)
        num["DDRCPUpper"] = f"{100 * cp_upper(k, len(a)):.2f}\\%"
    else:
        num["DDRAuditN"], num["DDRAuditSame"], num["DDRCPUpper"] = "200", PENDING, PENDING

    # ---------------- DDR results (optional) ----------------
    ddr = None
    if args.ddr_metrics:
        d = pd.read_csv(args.ddr_metrics)
        ddr = d.groupby("method").agg(QWK_mean=("QWK", "mean"), QWK_std=("QWK", "std"),
                                      Macro_F1_mean=("Macro_F1", "mean"), Macro_F1_std=("Macro_F1", "std"),
                                      far_error_mean=("far_error", "mean"), far_error_std=("far_error", "std"))
    ddr_robust = pd.read_csv(args.ddr_robust) if args.ddr_robust else None

    # ---------------- Table: main results ----------------
    rows = [r"\begin{tabular}{lcccccc}", r"\toprule",
            r" & \multicolumn{3}{c}{APTOS 2019 (out-of-fold)} & \multicolumn{3}{c}{DDR (official test split)} \\",
            r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
            r"Method & QWK & Macro-F1 & Far-error (\%) & QWK & Macro-F1 & Far-error (\%) \\", r"\midrule"]
    for fam, fam_name in FAMILIES:
        rows.append(r"\multicolumn{7}{l}{\textit{" + fam_name + r"}} \\")
        for code, name, f in METHODS:
            if f != fam:
                continue
            r = main_table.loc[code]
            cells = [metric_cell(r[f"{m}_mean"], r[f"{m}_std"], m, marks_for(robust, code, m))
                     for m in ("QWK", "Macro_F1", "far_error")]
            if ddr is not None and code in ddr.index:
                q = ddr.loc[code]
                cells += [metric_cell(q[f"{m}_mean"], q[f"{m}_std"], m, marks_for(ddr_robust, code, m))
                          for m in ("QWK", "Macro_F1", "far_error")]
            else:
                cells += ["--"] * 3
            rows.append(f"\\quad {name} & " + " & ".join(cells) + r" \\")
    rows += [r"\bottomrule", r"\end{tabular}"]
    (out / "tab_main_tabular.tex").write_text("% Generated by scripts/make_tables.py. Do not edit by hand.\n" + "\n".join(rows) + "\n", encoding="utf-8")

    # ---------------- Table: robust differences and DDR replication ----------------
    rb = robust[robust.decision.isin(["robust_better", "robust_worse"])].copy()
    order_metric = {"far_error": 0, "Macro_F1": 1, "QWK": 2}
    rb["mo"] = rb.metric.map(order_metric)
    rb["ro"] = rb.reference.map({"A0": 0, "SLACE": 1})
    rows = [r"\begin{tabular}{lllrrl}", r"\toprule",
            r"Method & Metric & Ref. & APTOS $\Delta$ & DDR $\Delta$ & DDR \\", r"\midrule"]
    replicated = same_sign = reversed_ = 0
    for decision, title in [("robust_better", "Robustly better on APTOS"), ("robust_worse", "Robustly worse on APTOS")]:
        part = rb[rb.decision == decision].sort_values(["mo", "ro", "method"])
        rows.append(r"\multicolumn{6}{l}{\textit{" + title + r"}} \\")
        for _, r in part.iterrows():
            scale, digits = (100.0, 2) if r.metric == "far_error" else (1.0, 3)
            d_aptos = signed(scale * r.delta_image, digits)
            d_ddr, status = "--", "--"
            if ddr_robust is not None:
                match = ddr_robust[(ddr_robust.method == r.method) & (ddr_robust.reference == r.reference) & (ddr_robust.metric == r.metric)]
                if len(match):
                    m = match.iloc[0]
                    d_ddr = signed(scale * m.delta_image, digits)
                    same = (m.delta_image * r.delta_image) > 0
                    if m.decision == decision:
                        status, replicated = "replicated", replicated + 1
                    elif same:
                        status, same_sign = "same sign", same_sign + 1
                    elif m.decision in ("robust_better", "robust_worse"):
                        status, reversed_ = "reversed", reversed_ + 1
                    else:
                        status = "opposite sign"
            rows.append(f"\\quad {NAME[r.method]} & {METRIC_NAME[r.metric]} & {REF_NAME[r.reference]} & {d_aptos} & {d_ddr} & {status} \\\\")
    rows += [r"\bottomrule", r"\end{tabular}"]
    (out / "tab_robust_tabular.tex").write_text("% Generated by scripts/make_tables.py. Do not edit by hand.\n" + "\n".join(rows) + "\n", encoding="utf-8")
    num["NRobustLabels"] = str(len(rb))
    if ddr_robust is not None:
        num["DDRReplicated"], num["DDRSameSign"], num["DDRReversed"] = str(replicated), str(same_sign), str(reversed_)
    else:
        num["DDRReplicated"] = num["DDRSameSign"] = num["DDRReversed"] = PENDING

    # ---------------- Table: data and leakage audit ----------------
    ddr_cp_cell = num["DDRCPUpper"]
    rows = [r"\begin{tabular}{lrr}", r"\toprule", r"Item & APTOS 2019 & DDR \\", r"\midrule",
            f"Labelled images & {num['AptosN']} & {num['DDRN']} \\\\",
            f"Excluded images & {num['AptosExcl']} & {num['DDRUngradable']} \\\\",
            f"Analysed images & {num['AptosKept']} & {num['DDRGradable']} \\\\",
            f"Split units & {num['AptosClusters']} clusters & official split \\\\",
            f"Train / val. / test & 5 rotating folds & {num['DDRTrain']} / {num['DDRValid']} / {num['DDRTest']} \\\\",
            f"Exact-duplicate groups (images) & {num['AptosExactGroups']} ({num['AptosExactImages']}) & {num['DDRExactGroups']} ({num['DDRExactImages']}) \\\\",
            f"Near-duplicate candidate pairs & {num['AptosCand']} & {num['DDRCand']} \\\\",
            f"Pairs reviewed visually & {num['AptosReviewed']} & {num['DDRReviewed']} \\\\",
            f"Confirmed linked pairs & {num['AptosSameCapture']} & {num['DDRSame']} \\\\",
            f"Random audit, linked/reviewed & 0/{num['AptosSampleN']} & {num['DDRAuditSame']}/{num['DDRAuditN']} \\\\",
            f"Upper 95\\% bound of missed links & {num['AptosCPUpper']}\\% & {ddr_cp_cell} \\\\",
            f"Test images kept in sensitivity masks & {num['AptosMaskUnique']} / {num['AptosMaskPhash']} & {num['DDRTestKept']} \\\\",
            r"\bottomrule", r"\end{tabular}"]
    (out / "tab_data_tabular.tex").write_text("% Generated by scripts/make_tables.py. Do not edit by hand.\n" + "\n".join(rows) + "\n", encoding="utf-8")

    # ---------------- in-text numbers ----------------
    macro_lines = ["% Generated by scripts/make_tables.py. Do not edit by hand.",
                   "% Each macro holds one number used in the text; rerun the script after any change to the FINAL results."]
    for key in sorted(num):
        macro_lines.append(f"\\newcommand{{\\{key}}}{{{num[key]}}}")
    (out / "numbers.tex").write_text("\n".join(macro_lines) + "\n", encoding="utf-8")
    print(f"wrote {len(num)} macros and 5 tables to {out}")
    for key in sorted(num):
        print(f"  {key} = {num[key]}")


if __name__ == "__main__":
    main()
