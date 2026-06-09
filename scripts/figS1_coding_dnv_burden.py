#!/usr/bin/env python3
"""
Supplementary Figure 1: ASD Coding DNV Enrichment Across LOEUF Deciles
=========================================================================
Generates Supplementary Figure 1 showing ASD case/control burden ratios
for pLOF and synonymous de novo variants across LOEUF deciles across all genes.

Inputs (provide paths or place in working directory):
    De_novo_variants_of_cases_and_control_(...).csv
        -- De novo variant data from Satterstrom et al. 2020 (Cell)
           Coding DNVs in ASD cases and unaffected siblings
    supplementary_dataset_11_full_constraint_metrics.tsv
        -- gnomAD v2 constraint metrics
           https://gnomad.broadinstitute.org/downloads

Outputs (written to ../results/):
    figS1_loeuf_decile_burden.png

Usage:
    python figS1_coding_dnv_burden.py

References:
    Satterstrom et al. (2020) Cell 180, 568-584.
    Karczewski et al. (2020) Nature 581, 434-443.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# PATHS
# ============================================================

SCRIPT_DIR  = Path(__file__).resolve().parent
DATA_DIR    = SCRIPT_DIR.parent / "data"
RESULTS_DIR = SCRIPT_DIR.parent / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

DNV_FILE   = DATA_DIR / "De_novo_variants_of_cases_and_control_from_Novel_genes_for_autism_implicate_both_excitatory_and_inhibitory_cell_lineages_in_risk_25_02_25.csv"
LOEUF_FILE = DATA_DIR / "supplementary_dataset_11_full_constraint_metrics.tsv"

OUTPUT_FIGURE = RESULTS_DIR / "figS1_loeuf_decile_burden.png"


# ============================================================
# CONFIG
# ============================================================

CASES_NUMBER    = 4521
CONTROLS_NUMBER = 1467
CASE_STATUS     = 2
CONTROL_STATUS  = 1

PLOF_CONSEQUENCES = {
    "frameshift_variant",
    "splice_acceptor_variant",
    "splice_donor_variant",
    "stop_gained",
}
SYNONYMOUS_CONSEQUENCE = "synonymous_variant"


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


def classify_consequence(vep):
    if vep in PLOF_CONSEQUENCES:      return "pLOF"
    if vep == SYNONYMOUS_CONSEQUENCE: return "synonymous"
    return "other"


def load_dnv_data(path) -> pd.DataFrame:
    dnv = pd.read_csv(path)
    dnv = dnv[["Affected_Status", "GENE_NAME",
                "VEP_functional_class_canonical_simplified"]].copy()
    dnv = dnv.rename(columns={"GENE_NAME": "gene",
                               "VEP_functional_class_canonical_simplified": "VEP_consequence"})
    dnv["consequence"] = dnv["VEP_consequence"].apply(classify_consequence)
    return dnv[dnv["consequence"].isin(["pLOF", "synonymous"])].copy()


# ============================================================
# ANALYSIS
# ============================================================

DECILES = list(range(0, 100, 10))


def variant_rate_by_decile(dnv, loeuf_deciles, affected_status, consequence, sample_size):
    subset = dnv[(dnv["Affected_Status"] == affected_status) &
                 (dnv["consequence"] == consequence)].copy()
    gene_counts = subset.groupby("gene").size().reset_index(name=consequence)
    decile_counts = (gene_counts.merge(loeuf_deciles, on="gene", how="inner")
                     .groupby("decile")[consequence].sum().sort_index())
    return decile_counts / sample_size


def build_rate_table(dnv, loeuf_deciles, consequence) -> pd.DataFrame:
    case_rates    = variant_rate_by_decile(dnv, loeuf_deciles, CASE_STATUS,    consequence, CASES_NUMBER)
    control_rates = variant_rate_by_decile(dnv, loeuf_deciles, CONTROL_STATUS, consequence, CONTROLS_NUMBER)

    df = pd.concat([case_rates.rename(f"{consequence}_cases"),
                    control_rates.rename(f"{consequence}_controls")], axis=1)

    case_count    = (df[f"{consequence}_cases"]    * CASES_NUMBER).round().replace(0, 0.5)
    control_count = (df[f"{consequence}_controls"] * CONTROLS_NUMBER).round().replace(0, 0.5)

    df["RR"]       = df[f"{consequence}_cases"] / df[f"{consequence}_controls"]
    log_rr         = np.log(df["RR"])
    se             = np.sqrt(1 / case_count + 1 / control_count)
    df["CI_lower"] = np.exp(log_rr - 1.96 * se)
    df["CI_upper"] = np.exp(log_rr + 1.96 * se)
    return df


# ============================================================
# PLOTTING
# ============================================================

def plot_figure_s1(plof_rate, synonymous_rate, output_path):
    fig, ax = plt.subplots(figsize=(8, 5))

    x_vals       = np.array(DECILES)
    x_plof       = x_vals - 1.1
    x_synonymous = x_vals + 1.1

    ax.errorbar(x_plof, plof_rate["RR"],
                yerr=[plof_rate["RR"] - plof_rate["CI_lower"],
                      plof_rate["CI_upper"] - plof_rate["RR"]],
                fmt="o", color="firebrick", ecolor="firebrick",
                capsize=3, markersize=6, label="pLOF")

    ax.errorbar(x_synonymous, synonymous_rate["RR"],
                yerr=[synonymous_rate["RR"] - synonymous_rate["CI_lower"],
                      synonymous_rate["CI_upper"] - synonymous_rate["RR"]],
                fmt="o", color="silver", ecolor="silver",
                capsize=3, markersize=6, label="synonymous")

    ax.axhline(y=1, color="black", linestyle="dashed", linewidth=1)
    ax.set_yscale("log")
    ax.set_ylim(0.1, 10)
    ax.set_yticks([0.1, 0.2, 0.5, 1, 2, 5, 10])
    ax.set_yticklabels(["0.1", "0.2", "0.5", "1", "2", "5", "10"])
    ax.set_xticks(x_vals)
    ax.set_xticklabels([str(x) for x in x_vals])
    ax.set_xlabel("LOEUF decile (%)")
    ax.set_ylabel("ASD cases/controls")
    ax.set_title("All genes")
    ax.legend(frameon=False, fontsize=10)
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
    print("Supplementary Figure 1: ASD Coding DNV Burden by LOEUF Decile")
    print(f"Data dir:    {DATA_DIR}")
    print(f"Results dir: {RESULTS_DIR}\n")

    print("Loading DNV data...")
    dnv = load_dnv_data(DNV_FILE)
    print(f"  {len(dnv):,} pLOF + synonymous variants")

    print("Loading LOEUF deciles...")
    loeuf_deciles = load_loeuf_deciles(LOEUF_FILE)

    plof_rate      = build_rate_table(dnv, loeuf_deciles, "pLOF")
    synonymous_rate = build_rate_table(dnv, loeuf_deciles, "synonymous")

    plot_figure_s1(plof_rate, synonymous_rate, OUTPUT_FIGURE)
    print("\nDone.")


if __name__ == "__main__":
    main()
