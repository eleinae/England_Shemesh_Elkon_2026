#!/usr/bin/env python3
"""Figure S1. Estimate coding DNV rate ratios by LOEUF decile."""

from __future__ import annotations

from pathlib import Path

from scipy.stats import binomtest
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


SCRIPT_DIR  = Path(__file__).resolve().parent
DATA_DIR    = SCRIPT_DIR.parent / "data"
RESULTS_DIR = SCRIPT_DIR.parent / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

DNV_FILE   = DATA_DIR / "De_novo_variants_of_cases_and_control_from_Novel_genes_for_autism_implicate_both_excitatory_and_inhibitory_cell_lineages_in_risk_25_02_25.csv"
LOEUF_FILE = DATA_DIR / "supplementary_dataset_11_full_constraint_metrics.tsv"

OUTPUT_FIGURE = RESULTS_DIR / "figS1_loeuf_decile_burden.png"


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


def load_loeuf_deciles(path, diagnostic=False):
    from build_asd_inputs import strict_bins
    return strict_bins(path, diagnostic)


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


DECILES = list(range(0, 100, 10))


def variant_rate_by_decile(dnv, loeuf_deciles, affected_status, consequence, sample_size):
    subset = dnv[(dnv["Affected_Status"] == affected_status) &
                 (dnv["consequence"] == consequence)].copy()
    gene_counts = subset.groupby("gene").size().reset_index(name=consequence)
    decile_counts = (gene_counts.merge(loeuf_deciles, on="gene", how="inner")
                     .groupby("decile")[consequence].sum().sort_index())
    return decile_counts.reindex(DECILES, fill_value=0) / sample_size


def conditional_poisson_p(cases, siblings):
    total = cases + siblings
    if not total:
        return np.nan
    share = CASES_NUMBER / (CASES_NUMBER + CONTROLS_NUMBER)
    return binomtest(int(cases), int(total), share, alternative="two-sided").pvalue


def build_rate_table(dnv, loeuf_deciles, consequence) -> pd.DataFrame:
    case_rates    = variant_rate_by_decile(dnv, loeuf_deciles, CASE_STATUS,    consequence, CASES_NUMBER)
    control_rates = variant_rate_by_decile(dnv, loeuf_deciles, CONTROL_STATUS, consequence, CONTROLS_NUMBER)

    df = pd.concat([case_rates.rename(f"{consequence}_cases"),
                    control_rates.rename(f"{consequence}_controls")], axis=1)

    df["case_events"] = (df[f"{consequence}_cases"] * CASES_NUMBER).round().astype(int)
    df["sibling_events"] = (df[f"{consequence}_controls"] * CONTROLS_NUMBER).round().astype(int)
    df["p_exact_two_sided"] = [conditional_poisson_p(c, s)
                               for c, s in zip(df.case_events, df.sibling_events)]
    case_count = df.case_events.replace(0, 0.5)
    control_count = (df[f"{consequence}_controls"] * CONTROLS_NUMBER).round().replace(0, 0.5)

    df["RR"]       = df[f"{consequence}_cases"] / df[f"{consequence}_controls"]
    log_rr         = np.log(df["RR"])
    se             = np.sqrt(1 / case_count + 1 / control_count)
    df["CI_lower"] = np.exp(log_rr - 1.96 * se)
    df["CI_upper"] = np.exp(log_rr + 1.96 * se)
    return df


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


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gene-bins", type=Path, help="Use derived gene bins for a diagnostic run")
    parser.add_argument("--all-constraint-genes", action="store_true",
                        help="Run an additional analysis without the GTEx eligibility filter")
    args = parser.parse_args()
    diagnostic = args.gene_bins is not None
    if diagnostic:
        print("Diagnostic run with derived bins. Use a separate folder for source runs.")
    constraint_file = args.gene_bins or LOEUF_FILE
    print("Supplementary Figure 1: ASD Coding DNV Burden by LOEUF Decile")
    print(f"Data dir:    {DATA_DIR}")
    print(f"Results dir: {RESULTS_DIR}\n")

    print("Loading DNV data...")
    dnv = load_dnv_data(DNV_FILE)
    print(f"  {len(dnv):,} pLOF + synonymous variants")

    print("Loading LOEUF deciles...")
    loeuf_deciles = load_loeuf_deciles(constraint_file, diagnostic)

    suffix = "_all_constraint_genes" if args.all_constraint_genes else ""
    if not args.all_constraint_genes:
        prepared = pd.read_csv(DATA_DIR.parent / "prepared/expression_constraint_by_gene.csv")
        selected = prepared[["gene","decile"]].merge(loeuf_deciles, on="gene", how="left", validate="1:1")
        if not selected.decile_x.eq(selected.decile_y).all():
            raise ValueError("Prepared gene bins differ from the selected constraint file")
        loeuf_deciles = prepared[["gene","decile"]]
    plof_rate      = build_rate_table(dnv, loeuf_deciles, "pLOF")
    synonymous_rate = build_rate_table(dnv, loeuf_deciles, "synonymous")

    pd.concat({"pLoF": plof_rate, "synonymous": synonymous_rate},
              names=["class", "decile"]).to_csv(RESULTS_DIR / f"figS1_rates_exact{suffix}.csv")
    plot_figure_s1(plof_rate, synonymous_rate, OUTPUT_FIGURE.with_stem(OUTPUT_FIGURE.stem + suffix))
    print("\nDone.")


if __name__ == "__main__":
    main()
