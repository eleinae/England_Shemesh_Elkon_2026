#!/usr/bin/env python3
"""Figure 1. Compare tissue expression across LOEUF deciles."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import scipy.stats
from matplotlib.collections import PolyCollection


SCRIPT_DIR  = Path(__file__).resolve().parent
DATA_DIR    = SCRIPT_DIR.parent / "data"
RESULTS_DIR = SCRIPT_DIR.parent / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

GTEX_FILE  = DATA_DIR / "GTEx_Analysis_2017-06-05_v8_RNASeQCv1.1.9_gene_median_tpm.gct"
LOEUF_FILE = DATA_DIR / "supplementary_dataset_11_full_constraint_metrics.tsv"

OUTPUT_1A = RESULTS_DIR / "fig1A_loeuf_tissue_count_violin.png"
OUTPUT_1B = RESULTS_DIR / "fig1B_tissue_expression_low_high_loeuf_deciles.png"


TPM_THRESHOLD              = 0.3
NONUBIQUITOUS_EXPRESSION_THRESHOLD = 35
LOW_LOEUF_DECILE           = 0
HIGH_LOEUF_DECILE          = 90

# Exclude sex-specific tissues and tissues with fewer than 100 samples.
GTEX_COLUMNS_TO_DROP = [
    "Bladder", "Brain - Spinal cord (cervical c-1)", "Brain - Substantia nigra",
    "Cells - Cultured fibroblasts", "Cells - EBV-transformed lymphocytes",
    "Cervix - Ectocervix", "Cervix - Endocervix", "Fallopian Tube",
    "Kidney - Cortex", "Minor Salivary Gland", "Ovary", "Prostate",
    "Testis", "Uterus", "Vagina",
]


def load_gtex_expression(path):
    with open(path) as source:
        skip = 2 if source.readline().startswith("#") else 0
    gtex = pd.read_csv(path, sep="\t", skiprows=skip)
    gtex = gtex.drop(columns=GTEX_COLUMNS_TO_DROP, errors="ignore")
    tissue_columns = [c for c in gtex.columns if c not in ["Name", "Description"]]
    gtex[tissue_columns] = gtex[tissue_columns].where(gtex[tissue_columns] >= TPM_THRESHOLD, other=0)
    gtex = gtex.rename(columns={"Description": "gene"})
    gtex = gtex.groupby("gene", as_index=False)[tissue_columns].max()
    print(f"  GTEx: {len(gtex):,} genes, {len(tissue_columns)} tissues")
    return gtex, tissue_columns


def load_loeuf_deciles(path, diagnostic=False):
    from build_asd_inputs import strict_bins
    return strict_bins(path, diagnostic)


def add_tissue_count(df: pd.DataFrame, tissue_columns: list) -> pd.DataFrame:
    df = df.copy()
    df["tissue_count"] = df[tissue_columns].astype(bool).sum(axis=1)
    return df


def calculate_tissue_pvalues(gtex, tissue_columns, loeuf_deciles) -> dict:
    data = gtex.merge(loeuf_deciles, on="gene", how="inner")
    data = add_tissue_count(data, tissue_columns)
    data = data[(data["tissue_count"] > 0) & (data["tissue_count"] < NONUBIQUITOUS_EXPRESSION_THRESHOLD)].copy()

    low  = data[data["decile"] == LOW_LOEUF_DECILE]
    high = data[data["decile"] == HIGH_LOEUF_DECILE]

    pvalues = {}
    for tissue in tissue_columns:
        contingency = np.array([
            [(low[tissue] != 0).sum(),  len(low)  - (low[tissue] != 0).sum()],
            [(high[tissue] != 0).sum(), len(high) - (high[tissue] != 0).sum()],
        ])
        _, pvalue, _, _ = scipy.stats.chi2_contingency(contingency, correction=False)
        pvalues[tissue] = pvalue

    return pvalues


def calculate_expression_pct(data, tissue_columns) -> pd.DataFrame:
    low  = data[data["decile"] == LOW_LOEUF_DECILE]
    high = data[data["decile"] == HIGH_LOEUF_DECILE]
    rows = []
    for tissue in tissue_columns:
        rows.append({
            "tissue": tissue,
            "low_LOEUF_pct":  ((low[tissue] != 0).sum()  / len(low))  * 100 if len(low)  > 0 else 0,
            "high_LOEUF_pct": ((high[tissue] != 0).sum() / len(high)) * 100 if len(high) > 0 else 0,
        })
    return pd.DataFrame(rows)


def patch_violin_edges(ax):
    for artist in ax.get_children():
        if isinstance(artist, PolyCollection):
            artist.set_edgecolor((0.3, 0.3, 0.3))


def plot_figure_1a(gtex, tissue_columns, loeuf_deciles, output_path):
    data = gtex.merge(loeuf_deciles, on="gene", how="inner")
    data = add_tissue_count(data, tissue_columns)
    data = data[data["tissue_count"] > 0].copy()

    means = data.groupby("decile")["tissue_count"].mean().sort_index()

    fig, ax = plt.subplots(figsize=(12, 4))
    sns.violinplot(x="decile", y="tissue_count", data=data, inner=None,
                   cut=0, color="lightpink", linewidth=False, ax=ax)
    patch_violin_edges(ax)
    quartiles = data.groupby("decile")["tissue_count"].quantile([.25,.5,.75]).unstack()
    for i, (_, q) in enumerate(quartiles.iterrows()):
        ax.vlines(i,q[.25],q[.75],color="black",lw=1.5)
        ax.hlines(q[.5],i-.16,i+.16,color="black",lw=2)
    counts = data.groupby("decile").size()
    ax.set_xticks(range(len(counts)),[f"{d}\nn={n:,}" for d,n in counts.items()])
    ax.scatter(range(len(means)), means.values, c="firebrick", s=60, zorder=3)
    ax.set_xlabel("LOEUF decile (%)")
    ax.set_ylabel("Number of tissues")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close()
    print(f"  Saved: {output_path.name}")


def plot_figure_1b(gtex, tissue_columns, loeuf_deciles, pvalues, output_path):
    data = gtex.merge(loeuf_deciles, on="gene", how="inner")
    data = add_tissue_count(data, tissue_columns)
    data = data[(data["tissue_count"] > 0) & (data["tissue_count"] < NONUBIQUITOUS_EXPRESSION_THRESHOLD)].copy()

    plot_df = calculate_expression_pct(data, tissue_columns)
    plot_df["pvalue"] = plot_df["tissue"].map(pvalues).fillna(1.0)
    plot_df = plot_df.sort_values("pvalue").reset_index(drop=True)
    plot_df = plot_df[::-1].reset_index(drop=True)

    fig, ax = plt.subplots(figsize=(17, 8))
    plot_df.plot(x="tissue", y=["high_LOEUF_pct", "low_LOEUF_pct"],
                 kind="barh", color=["orange", "lightskyblue"], ax=ax)

    ax.set_xlabel("Percentage of expressed genes per tissue (%)", fontsize=13)
    ax.set_ylabel("Tissue type", fontsize=13)
    ax.legend(["High LOEUF decile", "Low LOEUF decile"], frameon=False, fontsize=12)
    ax.tick_params(axis="y", labelsize=11)
    ax.tick_params(axis="x", labelsize=11)

    y_positions = ax.get_yticks()
    for idx, tissue in enumerate(plot_df["tissue"]):
        pvalue = plot_df.loc[idx, "pvalue"]
        if pd.notnull(pvalue) and pvalue < 1e-15:
            x_pos = max(plot_df.loc[idx, ["high_LOEUF_pct", "low_LOEUF_pct"]]) + 1.75
            x_min, x_max = ax.get_xlim()
            if x_pos > x_max - 0.1:
                ax.set_xlim(x_min, x_pos + 10)
            ax.text(x_pos, y_positions[idx], f"p = {pvalue:.2e}",
                    va="center", ha="left", fontsize=10, color="black")

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close()
    print(f"  Saved: {output_path.name}")


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gene-bins", type=Path, help="Use derived gene bins for a diagnostic run")
    args = parser.parse_args()
    diagnostic = args.gene_bins is not None
    if diagnostic:
        print("Diagnostic run with derived bins. Use a separate folder for source runs.")
    constraint_file = args.gene_bins or LOEUF_FILE
    print("Figure 1: Expression Breadth and LoF Intolerance")
    print(f"Data dir:    {DATA_DIR}")
    print(f"Results dir: {RESULTS_DIR}\n")

    print("Loading GTEx expression data...")
    gtex, tissue_columns = load_gtex_expression(GTEX_FILE)

    print("Loading LOEUF constraint metrics...")
    loeuf_deciles = load_loeuf_deciles(constraint_file, diagnostic)

    print("\nGenerating Figure 1A...")
    plot_figure_1a(gtex, tissue_columns, loeuf_deciles, OUTPUT_1A)

    print("Calculating tissue p-values...")
    pvalues = calculate_tissue_pvalues(gtex, tissue_columns, loeuf_deciles)

    print("Generating Figure 1B...")
    plot_figure_1b(gtex, tissue_columns, loeuf_deciles, pvalues, OUTPUT_1B)

    print("\nDone.")


if __name__ == "__main__":
    main()
