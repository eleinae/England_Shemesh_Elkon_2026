#!/usr/bin/env python3
"""
Promoter variant trajectory enrichment.

Tests whether ASD de novo promoter variants (Nakamura et al. 2024) are
enriched in the developmental trajectory gene sets defined by Herring et al.
2022 in human PFC. For each trajectory x kinetic-trend gene set we fit a
logistic regression of case/control status on cluster membership, adjusting
for promoter GC content and distance to TSS:

    case ~ in_cluster + promoter_GC + dist_to_TSS

We correct for multiple testing with Benjamini-Hochberg across the gene sets
that have at least five genes in the Nakamura promoter universe (174 of the
14 x 14 grid).

Reads two files from ../data/: the annotated Nakamura promoter variants
(s2_nakamura_annotated_promoter_context_hg38_strict2kb.csv, produced by
annotate_nakamura_promoters.py) and the Herring trajectory gene sets
(consolidated_clusters.csv). Writes the results table, the per-set 2x2
tables, and the raw-p and FDR bubble plots to ../results/.

Run with: fig4_promoter_dnv_trajectory_enrichment.py
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.api as sm
from scipy.stats import fisher_exact
from statsmodels.stats.multitest import multipletests


# Paths and config

SCRIPT_DIR = Path(__file__).resolve().parent
DATA_DIR   = SCRIPT_DIR.parent / "data"
RESULTS_DIR = SCRIPT_DIR.parent / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

HERRING_CSV    = DATA_DIR / "consolidated_clusters.csv"
NAKAMURA_CSV   = DATA_DIR / "s2_nakamura_annotated_promoter_context_hg38_strict2kb.csv"


# Config

GENE_COL    = "gene_name"
CLUSTER_COL = "tissue_trajectory"
TREND_COL   = "gene_trend"

CASE_COL = "case"
GC_COL   = "promoter_gc"
DIST_COL = "dist_to_tss_upstream"

MIN_GENES_IN_UNIVERSE = 5

RAW_P_VMAX = 5.0
FDR_VMAX   = 3.5

# Column candidates for gene name in the Nakamura file
GENE_COL_CANDIDATES = [
    "gene_symbol", "gene", "nearest_gene", "gene_name",
    "representative_gene_symbol", "matched_gene_symbol",
]


# Herring trend mapping and display order

META_TRENDS = {
    "G10": "down_1",
    "G11": "down_2",
    "G12": "down_3",
    "G13": "down_4",
    "G14": "down_5",
    "G8":  "trans_down_1",
    "G9":  "trans_down_2",
    "G7":  "trans_up_1",
    "G6":  "trans_up_2",
    "G5":  "trans_up_3",
    "G4":  "up_1",
    "G3":  "up_2",
    "G2":  "up_3",
    "G1":  "up_4",
}

TREND_ORDER = list(META_TRENDS.values())

TREND_GROUP_COLORS = {
    "Down":       "#7F95B6",
    "Trans down": "#BFD0E8",
    "Trans up":   "#E9B4A6",
    "Up":         "#E7C77E",
}


# Utility Functions

def safe_numeric(series):
    return pd.to_numeric(series, errors="coerce")


def safe_neglog10_p(series, min_p=1e-300):
    s = safe_numeric(series).clip(lower=min_p)
    return -np.log10(s)


def bh_fdr(pvals):
    pvals = pd.Series(pd.to_numeric(pvals, errors="coerce"))
    out = pd.Series(np.nan, index=pvals.index, dtype=float)
    mask = pvals.notna()
    if mask.sum() > 0:
        out.loc[mask] = multipletests(pvals.loc[mask], method="fdr_bh")[1]
    return out.values


def fisher_or_p(a: int, b: int, c: int, d: int) -> Tuple[float, float]:
    try:
        or_val, p = fisher_exact([[a, b], [c, d]], alternative="two-sided")
    except Exception:
        or_val, p = np.nan, np.nan
    return float(or_val), float(p)


def clean_gene(x) -> str:
    if pd.isna(x):
        return ""
    return str(x).strip().upper()


def safe_name(x: str) -> str:
    return "".join(c if c.isalnum() or c in "._-" else "_" for c in str(x))


def safe_exp(x):
    if pd.isna(x):
        return np.nan
    if x > 700:
        return np.inf
    if x < -700:
        return 0.0
    return float(np.exp(x))


def trend_group(trend_label: str) -> str:
    t = str(trend_label)
    if t.startswith("down_"):       return "Down"
    if t.startswith("trans_down_"): return "Trans down"
    if t.startswith("trans_up_"):   return "Trans up"
    if t.startswith("up_"):         return "Up"
    return "Other"


def clean_trajectory_label(label: str) -> str:
    return str(label).strip().split(" ", 1)[-1].replace("_", " ")


def assign_bubble_sizes(effect_series, min_size=35, max_size=500):
    effect = pd.to_numeric(effect_series, errors="coerce")
    sizes = pd.Series(min_size, index=effect.index, dtype=float)
    enriched = effect.notna() & (effect > 1)
    if enriched.any():
        mag = np.log2(effect.loc[enriched]).clip(lower=0.02, upper=2.0)
        sizes.loc[enriched] = min_size + (mag / 2.0) * (max_size - min_size)
    return sizes


# Logistic Regression

def safe_logit_fit(X: pd.DataFrame, y: pd.Series):
    """Fit logistic regression, returning None if underdetermined or degenerate."""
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
        return sm.Logit(y, X).fit(disp=False, maxiter=200)
    except Exception as e:
        print(f"  Logit failed: {e}")
        return None


def extract_term_stats(model, term: str) -> dict:
    empty = {"beta": np.nan, "OR": np.nan, "p": np.nan,
             "CI_lower": np.nan, "CI_upper": np.nan}
    if model is None or term not in model.params.index:
        return empty
    beta = float(model.params[term])
    p    = float(model.pvalues[term])
    try:
        ci = model.conf_int().loc[term]
        ci_low  = safe_exp(float(ci.iloc[0]))
        ci_high = safe_exp(float(ci.iloc[1]))
    except Exception:
        ci_low, ci_high = np.nan, np.nan
    return {"beta": beta, "OR": safe_exp(beta), "p": p,
            "CI_lower": ci_low, "CI_upper": ci_high}


def run_logreg(df: pd.DataFrame, predictor: str) -> dict:
    """Run univariate and covariate-adjusted logistic regression for a binary predictor."""
    y = df[CASE_COL].astype(float)
    uni = extract_term_stats(safe_logit_fit(df[[predictor]], y), predictor)
    adj = extract_term_stats(safe_logit_fit(df[[predictor, GC_COL, DIST_COL]], y), predictor)
    return {
        "univariate_beta":     uni["beta"],  "univariate_OR":      uni["OR"],
        "univariate_p":        uni["p"],     "univariate_CI_lower": uni["CI_lower"],
        "univariate_CI_upper": uni["CI_upper"],
        "adjusted_beta":       adj["beta"],  "adjusted_OR":        adj["OR"],
        "adjusted_p":          adj["p"],     "adjusted_CI_lower":  adj["CI_lower"],
        "adjusted_CI_upper":   adj["CI_upper"],
    }


def compute_2x2(df: pd.DataFrame, predictor: str) -> dict:
    tmp = df[[CASE_COL, predictor]].copy()
    tmp[CASE_COL]  = pd.to_numeric(tmp[CASE_COL], errors="coerce")
    tmp[predictor] = pd.to_numeric(tmp[predictor], errors="coerce")
    tmp = tmp.dropna().astype(int)
    a = int(((tmp[CASE_COL] == 1) & (tmp[predictor] == 1)).sum())
    b = int(((tmp[CASE_COL] == 0) & (tmp[predictor] == 1)).sum())
    c = int(((tmp[CASE_COL] == 1) & (tmp[predictor] == 0)).sum())
    d = int(((tmp[CASE_COL] == 0) & (tmp[predictor] == 0)).sum())
    return {"case_in_set": a, "control_in_set": b,
            "case_not_in_set": c, "control_not_in_set": d,
            "has_zero_cell": int(any(v == 0 for v in [a, b, c, d]))}


# Result Dataclass

@dataclass
class EnrichmentResult:
    geneset_name:       str
    cluster:            str
    gene_trend:         str
    gene_trend_label:   str
    n_genes_total:      int
    n_genes_in_universe: int
    n_variants_in_set:  int

    OR_gene:            float
    p_gene:             float
    OR_variant_fisher:  float
    p_variant_fisher:   float
    OR_unique_variant:  float
    p_unique_variant:   float

    univariate_beta:    float
    univariate_OR:      float
    univariate_p:       float
    univariate_CI_lower: float
    univariate_CI_upper: float

    adjusted_beta:      float
    adjusted_OR:        float
    adjusted_p:         float
    adjusted_CI_lower:  float
    adjusted_CI_upper:  float

    ASD_gene_in:        int
    SIB_gene_in:        int
    ASD_rows_in:        int
    SIB_rows_in:        int
    ASD_unique_in:      int
    SIB_unique_in:      int

    case_in_set:        int
    control_in_set:     int
    case_not_in_set:    int
    control_not_in_set: int
    has_zero_cell:      int


# Data Loaders

def load_nakamura(path) -> pd.DataFrame:
    """Load annotated Nakamura promoter variant file (output of annotate_nakamura_promoters.py)."""
    df = pd.read_csv(path, low_memory=False)

    gene_col = next((c for c in GENE_COL_CANDIDATES if c in df.columns), None)
    if gene_col is None:
        raise ValueError(f"Could not find gene column. Tried: {GENE_COL_CANDIDATES}\nColumns: {list(df.columns)}")

    missing = [c for c in [CASE_COL, GC_COL, DIST_COL] if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    df = df.copy()
    df[CASE_COL] = pd.to_numeric(df[CASE_COL], errors="coerce")
    df[GC_COL]   = pd.to_numeric(df[GC_COL],   errors="coerce")
    df[DIST_COL] = pd.to_numeric(df[DIST_COL],  errors="coerce")
    df["gene_name"] = df[gene_col].map(clean_gene)

    if all(c in df.columns for c in ["chr", "start", "end"]):
        df["variant_id"] = (df["chr"].astype(str) + ":" + df["start"].astype(str) +
                            "-" + df["end"].astype(str) + ":" + df["gene_name"].astype(str))
    else:
        df["variant_id"] = np.arange(len(df)).astype(str)

    before = len(df)
    df = df.dropna(subset=[CASE_COL, GC_COL, DIST_COL])
    df = df[df["gene_name"] != ""].copy()

    print(f"  Nakamura rows loaded:   {before:,}")
    print(f"  After filtering:        {len(df):,}  (dropped {before - len(df):,})")
    print(f"  ASD cases:              {(df[CASE_COL] == 1).sum():,}")
    print(f"  Unaffected siblings:    {(df[CASE_COL] == 0).sum():,}")
    return df


def load_herring(path) -> pd.DataFrame:
    """Load Herring et al. developmental trajectory gene sets."""
    df = pd.read_csv(path, low_memory=False)
    for col in [GENE_COL, CLUSTER_COL, TREND_COL]:
        if col not in df.columns:
            raise ValueError(f"Column '{col}' not found. Columns: {list(df.columns)}")

    out = df[[GENE_COL, CLUSTER_COL, TREND_COL]].copy()
    out.columns = ["gene_name", "cluster", "gene_trend"]
    out["gene_name"]  = out["gene_name"].map(clean_gene)
    out["cluster"]    = out["cluster"].astype(str).str.strip()
    out["gene_trend"] = out["gene_trend"].astype(str).str.strip()
    out = out[
        (out["gene_name"] != "") &
        (out["cluster"] != "") &
        (out["gene_trend"].isin(META_TRENDS))
    ].copy()
    out["gene_trend_label"] = out["gene_trend"].map(META_TRENDS)
    return out


def build_herring_sets(herring_df: pd.DataFrame) -> Dict[str, List[str]]:
    sets = {}
    for (cluster, trend), sub in herring_df.groupby(["cluster", "gene_trend"], dropna=False):
        sets[f"{cluster}__{trend}"] = sorted(set(sub["gene_name"]))
    return sets


# Enrichment Core

def compute_enrichment(
    prom: pd.DataFrame,
    universe_genes: List[str],
    geneset_genes: List[str],
    geneset_name: str,
    cluster: str,
    gene_trend: str,
) -> EnrichmentResult:
    """
    Compute enrichment of ASD promoter variants in a Herring gene set.
    Reports gene-level, variant-level (Fisher), unique-variant-level (Fisher),
    and variant-level logistic regression (univariate and adjusted).
    """
    universe    = set(universe_genes)
    in_universe = sorted(g for g in set(geneset_genes) if g and g in universe)

    predictor = "__IN_SET__"
    work = prom.copy()
    work[predictor] = work["gene_name"].isin(in_universe).astype(int)

    logreg = run_logreg(work, predictor)
    tab    = compute_2x2(work, predictor)

    # Gene-level Fisher
    prom_gene = work[["gene_name", CASE_COL]].drop_duplicates()
    asd_genes = set(prom_gene.loc[prom_gene[CASE_COL] == 1, "gene_name"])
    sib_genes = set(prom_gene.loc[prom_gene[CASE_COL] == 0, "gene_name"])
    OR_gene, p_gene = fisher_or_p(
        sum(g in asd_genes for g in in_universe),
        sum(g in sib_genes for g in in_universe),
        len(asd_genes - set(in_universe)),
        len(sib_genes - set(in_universe)),
    )

    # Variant-level Fisher (all rows)
    prom_in  = work[work["gene_name"].isin(in_universe)]
    prom_out = work[~work["gene_name"].isin(in_universe)]
    ASD_rows_in,  SIB_rows_in  = int((prom_in[CASE_COL] == 1).sum()),  int((prom_in[CASE_COL] == 0).sum())
    ASD_rows_out, SIB_rows_out = int((prom_out[CASE_COL] == 1).sum()), int((prom_out[CASE_COL] == 0).sum())
    OR_variant_fisher, p_variant_fisher = fisher_or_p(ASD_rows_in, SIB_rows_in, ASD_rows_out, SIB_rows_out)

    # Unique variant-level Fisher
    uv = work[["variant_id", CASE_COL, "gene_name"]].drop_duplicates()
    uv_in  = uv[uv["gene_name"].isin(in_universe)]
    uv_out = uv[~uv["gene_name"].isin(in_universe)]
    ASD_uv_in,  SIB_uv_in  = int((uv_in[CASE_COL] == 1).sum()),  int((uv_in[CASE_COL] == 0).sum())
    ASD_uv_out, SIB_uv_out = int((uv_out[CASE_COL] == 1).sum()), int((uv_out[CASE_COL] == 0).sum())
    OR_unique_variant, p_unique_variant = fisher_or_p(ASD_uv_in, SIB_uv_in, ASD_uv_out, SIB_uv_out)

    return EnrichmentResult(
        geneset_name=geneset_name, cluster=cluster,
        gene_trend=gene_trend, gene_trend_label=META_TRENDS.get(gene_trend, gene_trend),
        n_genes_total=len(set(geneset_genes)), n_genes_in_universe=len(in_universe),
        n_variants_in_set=int(work[predictor].sum()),
        OR_gene=OR_gene, p_gene=p_gene,
        OR_variant_fisher=OR_variant_fisher, p_variant_fisher=p_variant_fisher,
        OR_unique_variant=OR_unique_variant, p_unique_variant=p_unique_variant,
        univariate_beta=logreg["univariate_beta"], univariate_OR=logreg["univariate_OR"],
        univariate_p=logreg["univariate_p"], univariate_CI_lower=logreg["univariate_CI_lower"],
        univariate_CI_upper=logreg["univariate_CI_upper"],
        adjusted_beta=logreg["adjusted_beta"], adjusted_OR=logreg["adjusted_OR"],
        adjusted_p=logreg["adjusted_p"], adjusted_CI_lower=logreg["adjusted_CI_lower"],
        adjusted_CI_upper=logreg["adjusted_CI_upper"],
        ASD_gene_in=sum(g in asd_genes for g in in_universe),
        SIB_gene_in=sum(g in sib_genes for g in in_universe),
        ASD_rows_in=ASD_rows_in, SIB_rows_in=SIB_rows_in,
        ASD_unique_in=ASD_uv_in, SIB_unique_in=SIB_uv_in,
        case_in_set=tab["case_in_set"], control_in_set=tab["control_in_set"],
        case_not_in_set=tab["case_not_in_set"], control_not_in_set=tab["control_not_in_set"],
        has_zero_cell=tab["has_zero_cell"],
    )


# Plotting

def add_trend_color_bar(ax, x_labels):
    trans = ax.get_xaxis_transform()
    for i, lab in enumerate(x_labels):
        color = TREND_GROUP_COLORS.get(trend_group(lab), "lightgray")
        ax.add_patch(plt.Rectangle(
            (i - 0.5, -0.30), 1.0, 0.035,
            transform=trans, color=color, lw=0, clip_on=False, zorder=5,
        ))


def add_group_separators(ax, x_labels):
    groups = [trend_group(x) for x in x_labels]
    for i in range(len(groups) - 1):
        if groups[i] != groups[i + 1]:
            ax.axvline(i + 0.5, color="lightgray", linewidth=1.1)


def make_bubbleplot(out_df: pd.DataFrame, value_col: str, colorbar_label: str,
                    out_png: Path, out_pdf: Path, vmax: float):
    df = out_df.copy()
    df["effect_size"] = safe_numeric(df["adjusted_OR"])
    df["plot_value"]  = safe_numeric(df[value_col])
    df = df.dropna(subset=["cluster", "gene_trend_label", "plot_value"]).copy()
    if df.empty:
        print(f"  Skipping empty plot: {out_png.name}")
        return

    x_labels = [x for x in TREND_ORDER if x in set(df["gene_trend_label"])]
    y_labels  = sorted(df["cluster"].dropna().unique())
    x_map = {lab: i for i, lab in enumerate(x_labels)}
    y_map = {lab: i for i, lab in enumerate(y_labels)}

    df["x"] = df["gene_trend_label"].map(x_map)
    df["y"] = df["cluster"].map(y_map)
    df["bubble_size"] = assign_bubble_sizes(df["effect_size"])

    fig, ax = plt.subplots(figsize=(max(13, len(x_labels) * 0.9), max(7, len(y_labels) * 0.5)))
    sc = ax.scatter(df["x"], df["y"], s=df["bubble_size"], c=df["plot_value"],
                    cmap="coolwarm", vmin=0, vmax=vmax,
                    edgecolors="#222222", linewidths=0.45, alpha=0.95)

    ax.set_xlim(-0.6, len(x_labels) - 0.4)
    ax.set_xticks(range(len(x_labels)))
    ax.set_xticklabels(x_labels, rotation=45, ha="right")
    ax.set_yticks(range(len(y_labels)))
    ax.set_yticklabels([clean_trajectory_label(y) for y in y_labels])
    ax.set_xlabel("Gene Trend", labelpad=42)
    ax.set_ylabel("Cell-type Trajectory")
    ax.invert_yaxis()
    ax.grid(True, linestyle=":", alpha=0.3)
    ax.set_axisbelow(True)

    add_group_separators(ax, x_labels)
    add_trend_color_bar(ax, x_labels)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.subplots_adjust(right=0.78, bottom=0.34)
    cbar_ax = fig.add_axes([0.82, 0.18, 0.025, 0.68])
    cbar = fig.colorbar(sc, cax=cbar_ax)
    cbar.set_label(colorbar_label)

    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out_png.name}")


# Main

def main():
    print("Promoter Variant Trajectory Enrichment")
    print(f"Data dir:    {DATA_DIR}")
    print(f"Results dir: {RESULTS_DIR}\n")

    print("Loading Nakamura annotated promoter variants...")
    prom = load_nakamura(NAKAMURA_CSV)
    universe_genes = sorted(set(prom["gene_name"]))
    print(f"  Universe genes: {len(universe_genes):,}")

    print("\nLoading Herring developmental trajectories...")
    herring_df = load_herring(HERRING_CSV)
    herring_sets = build_herring_sets(herring_df)
    print(f"  Trajectories: {herring_df['cluster'].nunique():,}  |  Gene sets: {len(herring_sets):,}")

    print("\nRunning enrichment tests...")
    results: List[EnrichmentResult] = []

    for geneset_name, genes in herring_sets.items():
        cluster, gene_trend = geneset_name.rsplit("__", 1)
        if len(set(genes) & set(universe_genes)) < MIN_GENES_IN_UNIVERSE:
            continue
        results.append(compute_enrichment(prom, universe_genes, genes, geneset_name, cluster, gene_trend))

    if not results:
        raise ValueError("No results generated. Check overlap or MIN_GENES_IN_UNIVERSE.")

    print(f"  Completed {len(results):,} enrichment tests")

    out_df = pd.DataFrame([r.__dict__ for r in results])
    out_df["FDR_gene"]              = bh_fdr(out_df["p_gene"])
    out_df["FDR_variant_fisher"]    = bh_fdr(out_df["p_variant_fisher"])
    out_df["FDR_unique_variant"]    = bh_fdr(out_df["p_unique_variant"])
    out_df["FDR_univariate_logreg"] = bh_fdr(out_df["univariate_p"])
    out_df["FDR_adjusted_logreg"]   = bh_fdr(out_df["adjusted_p"])
    out_df["neglog10_adjusted_raw_p"] = safe_neglog10_p(out_df["adjusted_p"])
    out_df["neglog10_adjusted_FDR"]   = safe_neglog10_p(out_df["FDR_adjusted_logreg"])
    out_df = out_df.sort_values("adjusted_p").reset_index(drop=True)

    results_csv = RESULTS_DIR / "promoter_enrichment_results.csv"
    out_df.to_csv(results_csv, index=False)
    print(f"\n  Saved results: {results_csv}")

    table_csv = RESULTS_DIR / "promoter_enrichment_2x2.csv"
    out_df[[
        "geneset_name", "cluster", "gene_trend", "gene_trend_label",
        "n_genes_total", "n_genes_in_universe", "n_variants_in_set",
        "case_in_set", "control_in_set", "case_not_in_set", "control_not_in_set", "has_zero_cell",
    ]].to_csv(table_csv, index=False)
    print(f"  Saved 2x2 tables: {table_csv}")

    print("\nGenerating bubble plots...")
    make_bubbleplot(out_df, "neglog10_adjusted_raw_p", "-log10(raw adjusted p)",
                    RESULTS_DIR / "promoter_enrichment_bubbleplot_rawP.png",
                    RESULTS_DIR / "promoter_enrichment_bubbleplot_rawP.pdf", RAW_P_VMAX)
    make_bubbleplot(out_df, "neglog10_adjusted_FDR", "-log10(FDR)",
                    RESULTS_DIR / "promoter_enrichment_bubbleplot_FDR.png",
                    RESULTS_DIR / "promoter_enrichment_bubbleplot_FDR.pdf", FDR_VMAX)

    print("\nTop 10 results by adjusted p-value:")
    print(out_df[[
        "cluster", "gene_trend_label", "n_genes_in_universe", "n_variants_in_set",
        "adjusted_OR", "adjusted_p", "FDR_adjusted_logreg",
    ]].head(10).to_string(index=False))

    print("\nDone.")


if __name__ == "__main__":
    main()
