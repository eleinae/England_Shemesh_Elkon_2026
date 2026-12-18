#!/usr/bin/env python3
"""Figure 2A. Compare coding DNV enrichment by expression breadth."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import norm


SCRIPT_DIR  = Path(__file__).resolve().parent
DATA_DIR    = SCRIPT_DIR.parent / "data"
RESULTS_DIR = SCRIPT_DIR.parent / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

DNV_FILE          = DATA_DIR / "De_novo_variants_of_cases_and_control_from_Novel_genes_for_autism_implicate_both_excitatory_and_inhibitory_cell_lineages_in_risk_25_02_25.csv"
TISSUE_COUNT_FILE = DATA_DIR.parent / "prepared" / "expression_constraint_by_gene.csv"
LOEUF_FILE        = DATA_DIR / "supplementary_dataset_11_full_constraint_metrics.tsv"

OUTPUT_FIGURE = RESULTS_DIR / "fig2A_broad_nonubiquitous_rate_ratio.png"
OUTPUT_CSV    = RESULTS_DIR / "fig2A_broad_nonubiquitous_counts.csv"


THRESHOLD       = 35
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


def load_loeuf_deciles(path, diagnostic=False):
    from build_asd_inputs import strict_bins
    return strict_bins(path, diagnostic)


def load_plof_dnv_data(dnv_path, tissue_count_path, loeuf_path, diagnostic=False) -> pd.DataFrame:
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
    dnv = dnv.merge(load_loeuf_deciles(loeuf_path, diagnostic), on="gene", how="inner")

    print(f"  pLOF variants: {len(dnv):,}")
    print(f"  Broad (>= {THRESHOLD} tissues): {(dnv['tissue_count'] >= THRESHOLD).sum():,}")
    print(f"  Non-ubiquitous (< {THRESHOLD} tissues): {(dnv['tissue_count'] < THRESHOLD).sum():,}")
    return dnv


def rate_ratio_by_decile(group_df) -> pd.DataFrame:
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


def broad_vs_nonubiquitous_pvalues(broad, nonubiquitous) -> list:
    pvalues = []
    for i in range(len(DECILES)):
        z = (np.log(broad["RR"].iloc[i]) - np.log(nonubiquitous["RR"].iloc[i])) / \
            np.sqrt(broad["SE"].iloc[i]**2 + nonubiquitous["SE"].iloc[i]**2)
        pvalues.append(2 * norm.sf(abs(z)))
    return pvalues


def plot_rate_ratios(results, pvalues, output_path):
    fig, ax = plt.subplots(figsize=(12, 6))

    settings = {
        "all":    {"offset": 7.5, "label": "all genes",
                   "color": "black"},
        "broad":  {"offset": 4.5, "label": f"broad expression (≥ {THRESHOLD} tissues)",
                   "color": "royalblue"},
        "nonubiquitous": {"offset": 1.5, "label": f"non-ubiquitous expression (< {THRESHOLD} tissues)",
                   "color": "crimson"},
    }

    for group in ["all", "broad", "nonubiquitous"]:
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
        x_nonubiquitous = decile + settings["nonubiquitous"]["offset"]
        x_broad  = decile + settings["broad"]["offset"]
        y_pos    = max(results["broad"]["CI_upper"].iloc[i],
                       results["nonubiquitous"]["CI_upper"].iloc[i]) * 1.35

        ax.plot([x_nonubiquitous, x_nonubiquitous, x_broad, x_broad],
                [y_pos / 1.08, y_pos, y_pos, y_pos / 1.08],
                color="black", linewidth=1)
        ax.text((x_nonubiquitous + x_broad) / 2, y_pos * 1.05, f"p={pvalue:.2g}",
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


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gene-bins", type=Path, help="Use derived gene bins for a diagnostic run")
    args = parser.parse_args()
    diagnostic = args.gene_bins is not None
    if diagnostic:
        print("Diagnostic run with derived bins. Use a separate folder for source runs.")
    constraint_file = args.gene_bins or LOEUF_FILE
    print("Figure 2A: Broad vs Non-ubiquitous Expression DNV Enrichment")
    print(f"Data dir:    {DATA_DIR}")
    print(f"Results dir: {RESULTS_DIR}\n")

    print("Loading data...")
    dnv = load_plof_dnv_data(DNV_FILE, TISSUE_COUNT_FILE, constraint_file, diagnostic)

    groups  = {"all": dnv, "broad": dnv[dnv["tissue_count"] >= THRESHOLD],
               "nonubiquitous": dnv[dnv["tissue_count"] < THRESHOLD]}
    results = {name: rate_ratio_by_decile(df) for name, df in groups.items()}
    pvalues = broad_vs_nonubiquitous_pvalues(results["broad"], results["nonubiquitous"])

    counts_table = pd.DataFrame({
        "decile":              results["broad"]["decile"],
        "broad_cases":         results["broad"]["case_count"],
        "broad_controls":      results["broad"]["control_count"],
        "broad_RR":            results["broad"]["RR"],
        "broad_CI_lower":      results["broad"]["CI_lower"],
        "broad_CI_upper":      results["broad"]["CI_upper"],
        "nonubiquitous_cases":        results["nonubiquitous"]["case_count"],
        "nonubiquitous_controls":     results["nonubiquitous"]["control_count"],
        "nonubiquitous_RR":           results["nonubiquitous"]["RR"],
        "nonubiquitous_CI_lower":     results["nonubiquitous"]["CI_lower"],
        "nonubiquitous_CI_upper":     results["nonubiquitous"]["CI_upper"],
        "p_broad_vs_nonubiquitous":   pvalues,
    })
    counts_table.to_csv(OUTPUT_CSV, index=False)
    print(f"  Saved: {OUTPUT_CSV.name}")

    plot_rate_ratios(results, pvalues, OUTPUT_FIGURE)
    print("\nDone.")


if __name__ == "__main__":
    main()
