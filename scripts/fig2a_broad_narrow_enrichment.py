#!/usr/bin/env python3
"""
Figure 2A: ASD DNV Enrichment by Expression Breadth and LOEUF Decile
======================================================================
Compares ASD case/control rate ratios for pLOF de novo variants across
LOEUF deciles, stratified by gene expression breadth (broad vs narrow).

Three groups are plotted:
  - All genes
  - Broadly expressed genes (tissue_count >= 35)
  - Narrowly expressed genes (tissue_count < 35)

Inputs (all in ../data/):
    De_novo_variants_of_cases_and_control_(...).csv
        -- De novo variant data from Satterstrom et al. 2020 (Cell)
    genes_with_LOEUF_decile_and_tissues_count3.csv
        -- GTEx v8 expression per gene merged with LOEUF decile assignments
           (derived from GTEx v8 median TPM and gnomAD v2 constraint metrics)
    supplementary_dataset_11_full_constraint_metrics.tsv
        -- gnomAD v2 constraint metrics
           https://gnomad.broadinstitute.org/downloads

Outputs (written to ../results/):
    fig2A_broad_narrow_rate_ratio.png
    fig2A_broad_narrow_counts.csv

Usage:
    python fig2a_broad_narrow_enrichment.py

References:
    Satterstrom et al. (2020) Cell 180, 568-584.
    GTEx Consortium (2020) Science 369, 1318-1330.
    Karczewski et al. (2020) Nature 581, 434-443.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import norm


# ============================================================
# PATHS
# ============================================================

SCRIPT_DIR  = Path(__file__).resolve().parent
DATA_DIR    = SCRIPT_DIR.parent / "data"
RESULTS_DIR = SCRIPT_DIR.parent / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

DNV_FILE          = DATA_DIR / "De_novo_variants_of_cases_and_control_from_Novel_genes_for_autism_implicate_both_excitatory_and_inhibitory_cell_lineages_in_risk_25_02_25.csv"
TISSUE_COUNT_FILE = DATA_DIR / "genes_with_LOEUF_decile_and_tissues_count3.csv"
LOEUF_FILE        = DATA_DIR / "supplementary_dataset_11_full_constraint_metrics.tsv"

OUTPUT_FIGURE = RESULTS_DIR / "fig2A_broad_narrow_rate_ratio.png"
OUTPUT_CSV    = RESULTS_DIR / "fig2A_broad_narrow_counts.csv"


# ============================================================
# CONFIG
# ============================================================

THRESHOLD       = 35     # tissue count threshold: broad >= THRESHOLD, narrow < THRESHOLD
CASES_NUMBER    = 4521
CONTROLS_NUMBER = 1467
CASE_STATUS     = 2
CONTROL_STATUS  = 1

DECILES = list(range(0, 100, 10))

PLOF_CONSEQUENCES = {
    "frameshift_variant",
    "splice_acceptor_variant",
    "splice_donor_variant",
    "stop_gained",
}


# ============================================================
# DATA LOADERS
# ============================================================

def load_loeuf_deciles(path) -> pd.DataFrame:
    try:
        loeuf = pd.read_csv(path, sep="\t", on_bad_lines="skip", dtype="unicode")
    except TypeError:
        loeuf = pd.read_csv(path, sep="\t", error_bad_lines=False, dtype="unicode")
    loeuf = loeuf[["gene", "oe_lof_upper", "oe_lof_upper_bin"]].copy()
    loeuf = loeuf.sort_values(["gene", "oe_lof_upper_bin"]).drop_duplicates("gene", keep="first")
    loeuf["decile"] = pd.to_numeric(loeuf["oe_lof_upper_bin"], errors="coerce") * 10
    loeuf = loeuf.dropna(subset=["decile"])
    loeuf["decile"] = loeuf["decile"].astype(int)
    return loeuf[["gene", "decile"]]


def load_plof_dnv_data(dnv_path, tissue_count_path, loeuf_path) -> pd.DataFrame:
    """Load DNV data, merge with tissue counts and LOEUF deciles, keep pLOF only."""
    dnv = pd.read_csv(dnv_path)
    tissue_count = pd.read_csv(tissue_count_path)[["gene", "tissue_count"]].copy()

    dnv = dnv[["Affected_Status", "GENE_NAME",
                "VEP_functional_class_canonical_simplified"]].copy()
    dnv = dnv.rename(columns={"GENE_NAME": "gene",
                               "VEP_functional_class_canonical_simplified": "VEP_consequence"})
    dnv = dnv.merge(tissue_count, on="gene", how="inner")
    dnv["consequence"] = dnv["VEP_consequence"].apply(
        lambda v: "pLOF" if v in PLOF_CONSEQUENCES else "other")
    dnv = dnv[dnv["consequence"] == "pLOF"].copy()
    dnv = dnv.merge(load_loeuf_deciles(loeuf_path), on="gene", how="inner")

    print(f"  pLOF variants: {len(dnv):,}")
    print(f"  Broad (>= {THRESHOLD} tissues): {(dnv['tissue_count'] >= THRESHOLD).sum():,}")
    print(f"  Narrow (< {THRESHOLD} tissues): {(dnv['tissue_count'] < THRESHOLD).sum():,}")
    return dnv


# ============================================================
# ANALYSIS
# ============================================================

def rate_ratio_by_decile(group_df) -> pd.DataFrame:
    """Calculate case/control rate ratio and 95% CI per LOEUF decile."""
    case_counts    = (group_df[group_df["Affected_Status"] == CASE_STATUS]
                      .groupby("decile").size().reindex(DECILES, fill_value=0).astype(float))
    control_counts = (group_df[group_df["Affected_Status"] == CONTROL_STATUS]
                      .groupby("decile").size().reindex(DECILES, fill_value=0).astype(float))

    cc = case_counts.replace(0, 0.5)
    oc = control_counts.replace(0, 0.5)

    rr     = (cc / CASES_NUMBER) / (oc / CONTROLS_NUMBER)
    log_rr = np.log(rr)
    se     = np.sqrt(1 / cc + 1 / oc)

    return pd.DataFrame({
        "decile":         DECILES,
        "case_count":     case_counts.values,
        "control_count":  control_counts.values,
        "RR":             rr.values,
        "SE":             se.values,
        "CI_lower":       np.exp(log_rr - 1.96 * se).values,
        "CI_upper":       np.exp(log_rr + 1.96 * se).values,
    })


def broad_vs_narrow_pvalues(broad, narrow) -> list:
    """Two-sided Z-test comparing broad vs narrow log rate ratios per decile."""
    pvalues = []
    for i in range(len(DECILES)):
        z = (np.log(broad["RR"].iloc[i]) - np.log(narrow["RR"].iloc[i])) / \
            np.sqrt(broad["SE"].iloc[i]**2 + narrow["SE"].iloc[i]**2)
        pvalues.append(2 * norm.sf(abs(z)))
    return pvalues


# ============================================================
# PLOTTING
# ============================================================

def plot_rate_ratios(results, pvalues, output_path):
    fig, ax = plt.subplots(figsize=(12, 6))

    settings = {
        "all":    {"offset": 7.5, "label": "all genes",
                   "color": "black"},
        "broad":  {"offset": 4.5, "label": f"broad expression (≥ {THRESHOLD} tissues)",
                   "color": "royalblue"},
        "narrow": {"offset": 1.5, "label": f"narrow expression (< {THRESHOLD} tissues)",
                   "color": "crimson"},
    }

    for group in ["all", "broad", "narrow"]:
        res = results[group]
        x   = res["decile"] + settings[group]["offset"]
        ax.errorbar(x, res["RR"],
                    yerr=[res["RR"] - res["CI_lower"], res["CI_upper"] - res["RR"]],
                    fmt="o", color=settings[group]["color"],
                    ecolor=settings[group]["color"],
                    elinewidth=1, capsize=3, markersize=6,
                    label=settings[group]["label"])

    for i, pvalue in enumerate(pvalues):
        decile   = i * 10
        x_narrow = decile + settings["narrow"]["offset"]
        x_broad  = decile + settings["broad"]["offset"]
        y_pos    = max(results["broad"]["CI_upper"].iloc[i],
                       results["narrow"]["CI_upper"].iloc[i]) * 1.35

        ax.plot([x_narrow, x_narrow, x_broad, x_broad],
                [y_pos / 1.08, y_pos, y_pos, y_pos / 1.08],
                color="black", linewidth=1)
        ax.text((x_narrow + x_broad) / 2, y_pos * 1.05, f"p={pvalue:.2g}",
                ha="center", va="bottom", fontsize=8)

    ax.set_yscale("log")
    ax.axhline(1, linestyle="--", color="silver")
    ax.set_xlabel("LOEUF decile (%)")
    ax.set_ylabel("ASD cases/controls rate ratio")
    ax.set_xticks([5, 15, 25, 35, 45, 55, 65, 75, 85, 95])
    ax.set_xticklabels([str(d) for d in DECILES])
    ax.set_title(f"Rate ratio for de novo pLOF variants in ASD cases vs controls\n"
                 f"Expression threshold = {THRESHOLD} tissues")
    ax.legend(fontsize=10, frameon=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close()
    print(f"  Saved: {output_path.name}")


# ============================================================
# MAIN
# ============================================================

def main():
    print("Figure 2A: Broad vs Narrow Expression DNV Enrichment")
    print(f"Data dir:    {DATA_DIR}")
    print(f"Results dir: {RESULTS_DIR}\n")

    print("Loading data...")
    dnv = load_plof_dnv_data(DNV_FILE, TISSUE_COUNT_FILE, LOEUF_FILE)

    groups  = {"all": dnv, "broad": dnv[dnv["tissue_count"] >= THRESHOLD],
               "narrow": dnv[dnv["tissue_count"] < THRESHOLD]}
    results = {name: rate_ratio_by_decile(df) for name, df in groups.items()}
    pvalues = broad_vs_narrow_pvalues(results["broad"], results["narrow"])

    # Save counts table
    counts_table = pd.DataFrame({
        "decile":              results["broad"]["decile"],
        "broad_cases":         results["broad"]["case_count"],
        "broad_controls":      results["broad"]["control_count"],
        "broad_RR":            results["broad"]["RR"],
        "broad_CI_lower":      results["broad"]["CI_lower"],
        "broad_CI_upper":      results["broad"]["CI_upper"],
        "narrow_cases":        results["narrow"]["case_count"],
        "narrow_controls":     results["narrow"]["control_count"],
        "narrow_RR":           results["narrow"]["RR"],
        "narrow_CI_lower":     results["narrow"]["CI_lower"],
        "narrow_CI_upper":     results["narrow"]["CI_upper"],
        "p_broad_vs_narrow":   pvalues,
    })
    counts_table.to_csv(OUTPUT_CSV, index=False)
    print(f"  Saved: {OUTPUT_CSV.name}")

    plot_rate_ratios(results, pvalues, OUTPUT_FIGURE)
    print("\nDone.")


if __name__ == "__main__":
    main()
