#!/usr/bin/env python3
# Figure 3 / Supplementary Tables S3-S4: gene-level trajectory enrichment.
#
# Tests whether broadly and narrowly expressed LoF-intolerant ASD genes are
# enriched among the genes of each Herring developmental trajectory x kinetic
# program, using covariate-adjusted logistic regression (cluster membership
# predicted from ASD-gene status, log10 CDS length, and GC content).
#
# Broad and narrow gene sets are analysed separately, each with its own
# Benjamini-Hochberg FDR correction across the tested combinations. Only
# combinations containing at least MIN_CLUSTER_GENES genes in the covariate
# universe are tested.
#
# Data (in ../data/):
#   consolidated_clusters.csv                     Herring et al. 2022 trajectories
#   gencode_v46_gene_length_gc_annotations.csv    CDS length and GC per gene
#   asd_broad_genes.csv / asd_narrow_genes.csv  ASD gene sets (one gene per line)

import os
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests

SCRIPT_DIR  = Path(__file__).resolve().parent
DATA_DIR    = SCRIPT_DIR.parent / "data"
RESULTS_DIR = SCRIPT_DIR.parent / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

HERRING_CSV    = DATA_DIR / "consolidated_clusters.csv"
GENE_ANNOT_CSV = DATA_DIR / "gencode_v46_gene_length_gc_annotations.csv"

GENE_SETS = [
    {"name": "Narrow", "gene_file": DATA_DIR / "asd_narrow_genes.csv"},
    {"name": "Broad",  "gene_file": DATA_DIR / "asd_broad_genes.csv"},
]

GENE_COL, CLUSTER_COL, TREND_COL = "gene_name", "tissue_trajectory", "gene_trend"
LEN_COL, GC_COL = "merged_cds_length", "gene_gc_cds"

MIN_CLUSTER_GENES = 5

META_TRENDS = {
    "G10": "down_1", "G11": "down_2", "G12": "down_3", "G13": "down_4", "G14": "down_5",
    "G8": "trans_down_1", "G9": "trans_down_2",
    "G7": "trans_up_1", "G6": "trans_up_2", "G5": "trans_up_3",
    "G4": "up_1", "G3": "up_2", "G2": "up_3", "G1": "up_4",
}
GENE_TREND_ORDER = list(META_TRENDS.values())
TREND_GROUP_COLORS = {
    "Down": "#7F95B6", "Trans down": "#BFD0E8", "Trans up": "#E9B4A6", "Up": "#E7C77E",
}


def clean_gene(x):
    if pd.isna(x):
        return ""
    return str(x).strip().upper().replace(" ", "")


def safe_name(x):
    return "".join(c if c.isalnum() or c in "._-" else "_" for c in str(x))


def bh_fdr(pvals):
    pvals = pd.Series(pd.to_numeric(pvals, errors="coerce"))
    out = pd.Series(np.nan, index=pvals.index, dtype=float)
    mask = pvals.notna()
    if mask.sum() > 0:
        out.loc[mask] = multipletests(pvals.loc[mask], method="fdr_bh")[1]
    return out.values


def neglog10(series, min_p=1e-300):
    return -np.log10(pd.to_numeric(series, errors="coerce").clip(lower=min_p))


def safe_exp(x):
    if pd.isna(x):
        return np.nan
    if x > 700:
        return np.inf
    if x < -700:
        return 0.0
    return float(np.exp(x))


def trend_group(label):
    label = str(label)
    if label.startswith("down_"):
        return "Down"
    if label.startswith("trans_down_"):
        return "Trans down"
    if label.startswith("trans_up_"):
        return "Trans up"
    if label.startswith("up_"):
        return "Up"
    return "Other"


def trajectory_display(label):
    return str(label).strip().split(" ", 1)[-1].replace("_", " ")


def bubble_sizes(or_series, min_size=20, max_size=250):
    effect = pd.to_numeric(or_series, errors="coerce")
    sizes = pd.Series(min_size, index=effect.index, dtype=float)
    enriched = effect.notna() & (effect > 1)
    if enriched.any():
        mag = np.log2(effect.loc[enriched]).clip(lower=0.02, upper=1.5)
        sizes.loc[enriched] = min_size + (mag / 1.5) * (max_size - min_size)
    return sizes


def load_gene_list(path):
    # one gene per line, no header; files carry a UTF-8 BOM
    df = pd.read_csv(path, header=None, encoding="utf-8-sig")
    genes = set(df[0].map(clean_gene))
    genes -= {"", "NAN", "NONE"}
    print(f"  loaded {len(genes):,} genes from {os.path.basename(path)}")
    return genes


def load_gene_annotations(path):
    annot = pd.read_csv(path, low_memory=False)
    for col in ["gene_name", LEN_COL, GC_COL]:
        if col not in annot.columns:
            raise ValueError(f"Missing annotation column: {col}")
    annot["gene_name"] = annot["gene_name"].map(clean_gene)
    annot[LEN_COL] = pd.to_numeric(annot[LEN_COL], errors="coerce")
    annot[GC_COL] = pd.to_numeric(annot[GC_COL], errors="coerce")
    annot = annot[(annot["gene_name"] != "")].dropna(subset=[LEN_COL, GC_COL])
    annot = annot.sort_values("gene_name").drop_duplicates("gene_name", keep="first")
    annot["log10_cds_length"] = np.log10(annot[LEN_COL].clip(lower=1))
    return annot[["gene_name", LEN_COL, GC_COL, "log10_cds_length"]]


def load_herring(path):
    h = pd.read_csv(path, low_memory=False)
    for col in [GENE_COL, CLUSTER_COL, TREND_COL]:
        if col not in h.columns:
            raise ValueError(f"Missing Herring column: {col}")
    h = h[[GENE_COL, CLUSTER_COL, TREND_COL]].copy()
    h.columns = ["gene_name", "cluster", "gene_trend"]
    h["gene_name"] = h["gene_name"].map(clean_gene)
    h["cluster"] = h["cluster"].astype(str).str.strip()
    h["gene_trend"] = h["gene_trend"].astype(str).str.strip()
    h = h[(h["gene_name"] != "") & (h["cluster"] != "") & (h["gene_trend"].isin(META_TRENDS))]
    h["gene_trend_label"] = h["gene_trend"].map(META_TRENDS)
    return h


def fit_logit(X, y):
    X = X.copy()
    y = pd.to_numeric(y, errors="coerce")
    keep = y.notna()
    for c in X.columns:
        X[c] = pd.to_numeric(X[c], errors="coerce")
        keep &= X[c].notna()
    X, y = X.loc[keep].astype(float), y.loc[keep].astype(float)
    if X.empty or y.empty or y.nunique() < 2:
        return None
    variable_cols = [c for c in X.columns if X[c].nunique() > 1]
    if not variable_cols:
        return None
    X = sm.add_constant(X[variable_cols], has_constant="add")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return sm.Logit(y, X).fit(disp=False, maxiter=200)
    except Exception:
        return None


def logit_term(model, term):
    empty = {k: np.nan for k in
             ["adjusted_logit_beta", "adjusted_logit_OR", "adjusted_logit_p",
              "adjusted_logit_CI_lower", "adjusted_logit_CI_upper"]}
    if model is None or term not in model.params.index:
        return empty
    beta = float(model.params[term])
    try:
        ci = model.conf_int().loc[term]
        lo, hi = safe_exp(float(ci.iloc[0])), safe_exp(float(ci.iloc[1]))
    except Exception:
        lo = hi = np.nan
    return {
        "adjusted_logit_beta": beta,
        "adjusted_logit_OR": safe_exp(beta),
        "adjusted_logit_p": float(model.pvalues[term]),
        "adjusted_logit_CI_lower": lo,
        "adjusted_logit_CI_upper": hi,
    }


def run_enrichment(name, asd_genes, herring, universe):
    universe_genes = set(universe["gene_name"])
    asd_in_universe = asd_genes & universe_genes
    print(f"  {name}: {len(asd_in_universe)}/{len(asd_genes)} genes in covariate universe "
          f"({len(universe_genes):,} genes)")

    rows = []
    for (cluster, trend), sub in herring.groupby(["cluster", "gene_trend"]):
        cluster_genes = set(sub["gene_name"]) & universe_genes
        K = len(cluster_genes)
        if K < MIN_CLUSTER_GENES:
            continue

        work = universe.copy()
        work["asd_gene"] = work["gene_name"].isin(asd_in_universe).astype(int)
        work["in_cluster"] = work["gene_name"].isin(cluster_genes).astype(int)

        model = fit_logit(work[["in_cluster", "log10_cds_length", GC_COL]], work["asd_gene"])
        rows.append({
            "gene_set": name,
            "cluster": cluster,
            "gene_trend": trend,
            "gene_trend_label": META_TRENDS[trend],
            "M_universe_genes": len(universe_genes),
            "n_asd_genes_in_universe": len(asd_in_universe),
            "K_cluster_genes": K,
            "x_overlap": len(cluster_genes & asd_in_universe),
            **logit_term(model, "in_cluster"),
        })

    res = pd.DataFrame(rows)
    if not res.empty:
        res["adjusted_logit_FDR"] = bh_fdr(res["adjusted_logit_p"])
        res["neglog10_raw_p"] = neglog10(res["adjusted_logit_p"])
        res["neglog10_FDR"] = neglog10(res["adjusted_logit_FDR"])
        res = res.sort_values("adjusted_logit_p").reset_index(drop=True)
    print(f"  {name}: {len(res)} testable combinations (>= {MIN_CLUSTER_GENES} genes)")
    return res


def trend_color_bar(ax, x_labels):
    trans = ax.get_xaxis_transform()
    for i, lab in enumerate(x_labels):
        ax.add_patch(plt.Rectangle(
            (i - 0.5, -0.30), 1.0, 0.035, transform=trans,
            color=TREND_GROUP_COLORS.get(trend_group(lab), "lightgray"),
            lw=0, clip_on=False, zorder=5))


def group_separators(ax, x_labels):
    groups = [trend_group(x) for x in x_labels]
    for i in range(len(groups) - 1):
        if groups[i] != groups[i + 1]:
            ax.axvline(i + 0.5, color="lightgray", linewidth=1.1)


def bubbleplot(res, name, p_metric="fdr"):
    df = res.copy()
    df["effect_size"] = pd.to_numeric(df["adjusted_logit_OR"], errors="coerce")
    if p_metric == "raw":
        df["logP"] = df["neglog10_raw_p"]
        color_label, suffix = "-log10(raw p)", "rawP"
    else:
        df["logP"] = df["neglog10_FDR"]
        color_label, suffix = "-log10(FDR)", "FDR"

    df = df.dropna(subset=["cluster", "gene_trend_label", "logP"])
    if df.empty:
        return

    x_labels = [x for x in GENE_TREND_ORDER if x in set(df["gene_trend_label"])]
    y_labels = sorted(df["cluster"].dropna().unique())
    df["x"] = df["gene_trend_label"].map({l: i for i, l in enumerate(x_labels)})
    df["y"] = df["cluster"].map({l: i for i, l in enumerate(y_labels)})
    df = df.dropna(subset=["x", "y"])
    df["bubble_size"] = bubble_sizes(df["effect_size"])

    fig, ax = plt.subplots(figsize=(max(13, len(x_labels) * 0.9), max(7, len(y_labels) * 0.5)))
    sc = ax.scatter(df["x"], df["y"], s=df["bubble_size"], c=df["logP"],
                    cmap="coolwarm", vmin=0, vmax=3.5,
                    edgecolors="#222222", linewidths=0.45, alpha=0.95)

    ax.set_xlim(-0.6, len(x_labels) - 0.4)
    ax.set_xticks(range(len(x_labels)))
    ax.set_xticklabels(x_labels, rotation=45, ha="right")
    ax.set_yticks(range(len(y_labels)))
    ax.set_yticklabels([trajectory_display(y) for y in y_labels])
    ax.set_xlabel("Gene Trend", labelpad=42)
    ax.set_ylabel("Tissue Trajectory")
    ax.invert_yaxis()
    ax.grid(True, linestyle=":", alpha=0.3)
    ax.set_axisbelow(True)
    group_separators(ax, x_labels)
    trend_color_bar(ax, x_labels)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.subplots_adjust(right=0.76, bottom=0.34)
    cbar_ax = fig.add_axes([0.82, 0.18, 0.025, 0.68])
    fig.colorbar(sc, cax=cbar_ax).set_label(color_label)

    out_png = RESULTS_DIR / f"{safe_name(name)}_trajectory_enrichment_bubbleplot_{suffix}.png"
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved {out_png.name}")


def main():
    print("Loading annotations and Herring trajectories...")
    annot = load_gene_annotations(GENE_ANNOT_CSV)
    herring = load_herring(HERRING_CSV)

    common = set(herring["gene_name"]) & set(annot["gene_name"])
    universe = annot[annot["gene_name"].isin(common)].copy()
    herring = herring[herring["gene_name"].isin(common)].copy()
    print(f"  shared gene universe: {len(universe):,}")

    for cfg in GENE_SETS:
        print(f"\n{cfg['name']}:")
        asd_genes = load_gene_list(cfg["gene_file"])
        res = run_enrichment(cfg["name"], asd_genes, herring, universe)
        if res.empty:
            continue
        out_csv = RESULTS_DIR / f"{safe_name(cfg['name'])}_trajectory_enrichment_results.csv"
        res.to_csv(out_csv, index=False)
        print(f"  saved {out_csv.name}")
        bubbleplot(res, cfg["name"], "fdr")
        bubbleplot(res, cfg["name"], "raw")

    print("\nDone.")


if __name__ == "__main__":
    main()
