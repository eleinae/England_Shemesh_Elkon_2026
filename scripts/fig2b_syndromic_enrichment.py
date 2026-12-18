#!/usr/bin/env python3

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import fisher_exact

SCRIPT_DIR  = Path(__file__).resolve().parent
DATA_DIR    = SCRIPT_DIR.parent / "data"
RESULTS_DIR = SCRIPT_DIR.parent / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

SFARI_CSV        = DATA_DIR / "SFARI-Gene_genes_05-01-2026release_05-06-2026export.csv"
TISSUE_COUNT_CSV = DATA_DIR / "genes_with_LOEUF_decile_and_tissues_count3.csv"

OUTPUT_PNG       = RESULTS_DIR / "fig2B_syndromic_barplot.png"
OUTPUT_PDF       = RESULTS_DIR / "fig2B_syndromic_barplot.pdf"
OUTPUT_RESULTS   = RESULTS_DIR / "sfari_broad_nonubiquitous_syndromic_results.csv"
OUTPUT_ANNOTATED = RESULTS_DIR / "sfari_annotated_broad_nonubiquitous_lowest_LOEUF.csv"

LOWEST_LOEUF_DECILE = 0
BROAD_TISSUE_CUTOFF = 35


def clean_gene(x):
    if pd.isna(x):
        return ""
    return str(x).strip().upper()


def load_sfari(path):
    sfari = pd.read_csv(path, low_memory=False)
    sfari.columns = [str(c).strip() for c in sfari.columns]

    sfari["gene_name"] = sfari["gene-symbol"].map(clean_gene)
    sfari["syndromic_numeric"] = pd.to_numeric(sfari["syndromic"], errors="coerce")

    if "gene-score" in sfari.columns:
        sfari["gene_score_numeric"] = pd.to_numeric(sfari["gene-score"], errors="coerce")
    else:
        sfari["gene_score_numeric"] = np.nan

    sfari = sfari[(sfari["gene_name"] != "") &
                  (sfari["syndromic_numeric"].isin([0, 1]))].copy()
    sfari["syndromic_class"] = sfari["syndromic_numeric"].map({1: "syndromic", 0: "not_syndromic"})

    sfari = (sfari.sort_values(["gene_name", "gene_score_numeric"])
                  .drop_duplicates("gene_name", keep="first"))

    print("SFARI genes with syndromic annotation:", len(sfari))
    return sfari


def load_tissue_annotations(path):
    ann = pd.read_csv(path, low_memory=False)
    ann.columns = [str(c).strip() for c in ann.columns]

    ann["gene_name"]    = ann["gene"].map(clean_gene)
    ann["decile"]       = pd.to_numeric(ann["decile"], errors="coerce")
    ann["tissue_count"] = pd.to_numeric(ann["tissue_count"], errors="coerce")

    ann = ann[(ann["gene_name"] != "") &
              ann["decile"].notna() &
              ann["tissue_count"].notna()].copy()
    ann = (ann.sort_values(["gene_name", "decile", "tissue_count"])
              .drop_duplicates("gene_name", keep="first"))
    return ann


def run_analysis(sfari, ann):
    background_prop = (sfari["syndromic_class"] == "syndromic").sum() / len(sfari)

    merged = sfari.merge(ann[["gene_name", "decile", "tissue_count"]],
                         on="gene_name", how="left")
    work = merged[(merged["decile"] == LOWEST_LOEUF_DECILE) &
                  merged["tissue_count"].notna()].copy()

    work["expression_group"] = np.where(work["tissue_count"] >= BROAD_TISSUE_CUTOFF,
                                        "broad", "nonubiquitous")
    work = work.sort_values("gene_name").drop_duplicates("gene_name", keep="first")

    print("Lowest-decile SFARI genes:", len(work),
          "| broad:", (work["expression_group"] == "broad").sum(),
          "| nonubiquitous:", (work["expression_group"] == "nonubiquitous").sum())

    table = pd.crosstab(work["expression_group"], work["syndromic_class"])
    table = table.reindex(index=["nonubiquitous", "broad"],
                          columns=["syndromic", "not_syndromic"], fill_value=0)

    odds_ratio, fisher_p = fisher_exact(table.values, alternative="two-sided")

    broad_total  = int(table.loc["broad"].sum())
    nonubiquitous_total = int(table.loc["nonubiquitous"].sum())
    broad_synd   = int(table.loc["broad",  "syndromic"])
    nonubiquitous_synd  = int(table.loc["nonubiquitous", "syndromic"])

    print("Broad:  %d/%d (%.1f%%)" % (broad_synd, broad_total, 100*broad_synd/broad_total))
    print("Non-ubiquitous: %d/%d (%.1f%%)" % (nonubiquitous_synd, nonubiquitous_total, 100*nonubiquitous_synd/nonubiquitous_total))
    print("Background: %.1f%%  Fisher p = %.4g  OR = %.3f"
          % (100*background_prop, fisher_p, odds_ratio))

    return work, background_prop, broad_synd, broad_total, nonubiquitous_synd, nonubiquitous_total, fisher_p, odds_ratio


def make_barplot(broad_synd, broad_total, nonubiquitous_synd, nonubiquitous_total,
                 background_prop, fisher_p):
    groups = ["Broad expression\n(\u226535 GTEx tissues)", "Non-ubiquitous expression\n(<35 GTEx tissues)"]
    synd   = [broad_synd, nonubiquitous_synd]
    total  = [broad_total, nonubiquitous_total]
    prop   = [s/t for s, t in zip(synd, total)]

    fig, ax = plt.subplots(figsize=(5.8, 4.8))
    x = np.arange(2)
    ax.bar(x, prop, color="#2C7FB8", width=0.62)

    for i in range(2):
        ax.text(x[i], prop[i] + 0.015, "%d/%d\n(%.1f%%)" % (synd[i], total[i], prop[i]*100),
                ha="center", va="bottom", fontsize=10)

    ax.axhline(background_prop, linestyle=":", linewidth=2, color="gray")
    ax.text(1.04, background_prop, "SFARI background\n(%.1f%%)" % (background_prop*100),
            transform=ax.get_yaxis_transform(), va="center", ha="left",
            fontsize=9, color="gray")

    y, h = max(prop) + 0.07, 0.012
    ax.plot([x[0], x[0], x[1], x[1]], [y, y+h, y+h, y], lw=1.4, color="black")
    ax.text(x.mean(), y + h + 0.006, "Fisher's exact p = %.2e" % fisher_p,
            ha="center", va="bottom", fontsize=10)

    ax.set_ylabel("Proportion syndromic", fontsize=11)
    ax.set_xticks(x)
    ax.set_xticklabels(groups, fontsize=10)
    ax.set_ylim(0, 0.50)
    ax.set_yticks(np.arange(0, 0.51, 0.1))
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(axis="y", labelsize=10)

    plt.tight_layout()
    fig.savefig(OUTPUT_PNG, dpi=300, bbox_inches="tight")
    fig.savefig(OUTPUT_PDF, bbox_inches="tight")
    plt.close()


def main():
    sfari = load_sfari(SFARI_CSV)
    ann = load_tissue_annotations(TISSUE_COUNT_CSV)

    (work, background_prop, broad_synd, broad_total,
     nonubiquitous_synd, nonubiquitous_total, fisher_p, odds_ratio) = run_analysis(sfari, ann)

    work.to_csv(OUTPUT_ANNOTATED, index=False)

    for name, genes in [("broad", work.loc[work.expression_group == "broad", "gene_name"]),
                        ("nonubiquitous", work.loc[work.expression_group == "nonubiquitous", "gene_name"]),
                        ("pooled", work["gene_name"])]:
        out = DATA_DIR / f"sfari_lowest_LOEUF_{name}_genes_for_DOMINO.txt"
        out.write_text("\n".join(sorted(set(genes))) + "\n")
        print(f"Saved {out.name} ({genes.nunique()} genes)")

    pd.DataFrame({
        "broad_syndromic":           [broad_synd],
        "broad_total":               [broad_total],
        "broad_prop_syndromic":      [broad_synd / broad_total],
        "nonubiquitous_syndromic":          [nonubiquitous_synd],
        "nonubiquitous_total":              [nonubiquitous_total],
        "nonubiquitous_prop_syndromic":     [nonubiquitous_synd / nonubiquitous_total],
        "sfari_background_prop":     [background_prop],
        "fisher_OR_nonubiquitous_vs_broad": [odds_ratio],
        "fisher_p":                  [fisher_p],
    }).to_csv(OUTPUT_RESULTS, index=False)

    make_barplot(broad_synd, broad_total, nonubiquitous_synd, nonubiquitous_total,
                 background_prop, fisher_p)
    print("Done.")


if __name__ == "__main__":
    main()
