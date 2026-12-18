#!/usr/bin/env python3
"""Build the Figure 5 candidate gene list by symbol."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


SCRIPT_DIR  = Path(__file__).resolve().parent
DATA_DIR    = SCRIPT_DIR.parent / "data"

HERRING_CSV    = DATA_DIR / "consolidated_clusters.csv"
NAKAMURA_XLSX  = DATA_DIR / "s2.xlsx"


HERRING_TISSUE          = "F L5-6_TLE4"
HERRING_TREND_PROMOTER  = "G13"

NAKAMURA_SHEET          = "S2_proDNV"
NAKAMURA_GENE_COL       = "Annotated_downstream_gene_symbol"
NAKAMURA_PHENOTYPE_COL  = "Phenotype"
ASD_PHENOTYPE_VALUE     = "ASD"


def clean_gene(x) -> str:
    if pd.isna(x):
        return ""
    return str(x).strip().upper()


def save_gene_list(genes: set, path: Path):
    genes_sorted = sorted(g for g in genes if g and g not in {"NAN", "NONE", "."})
    with open(path, "w") as f:
        for g in genes_sorted:
            f.write(g + "\n")
    print(f"  Saved {len(genes_sorted):,} genes: {path.name}")
    return genes_sorted


def main():
    print("Generating DOMINO input gene lists")
    print(f"Data dir: {DATA_DIR}\n")
    print("Loading Herring clusters...")
    clusters = pd.read_csv(HERRING_CSV)
    clusters["tissue_trajectory"] = clusters["tissue_trajectory"].astype(str).str.strip()
    clusters["gene_trend"]        = clusters["gene_trend"].astype(str).str.strip()
    clusters["gene_name"]         = clusters["gene_name"].astype(str).str.upper().str.strip()

    herring_promoter = clusters[
        (clusters["tissue_trajectory"] == HERRING_TISSUE) &
        (clusters["gene_trend"]        == HERRING_TREND_PROMOTER)
    ].copy()

    if herring_promoter.empty:
        raise ValueError(f"No Herring rows found for {HERRING_TISSUE} / {HERRING_TREND_PROMOTER}")

    herring_promoter_genes = set(herring_promoter["gene_name"].dropna())
    print(f"  L5-6_TLE4 x G13 (down_4) genes: {len(herring_promoter_genes):,}")
    print("\nLoading Nakamura promoter DNVs...")
    variants = pd.read_excel(NAKAMURA_XLSX, sheet_name=NAKAMURA_SHEET, header=1)
    variants[NAKAMURA_PHENOTYPE_COL] = variants[NAKAMURA_PHENOTYPE_COL].astype(str).str.strip()
    variants["gene_upper"]           = variants[NAKAMURA_GENE_COL].map(clean_gene)

    variants = variants[
        variants["gene_upper"].notna() &
        (variants["gene_upper"] != "") &
        (variants["gene_upper"] != "NAN")
    ].copy()

    asd_genes  = set(variants.loc[variants[NAKAMURA_PHENOTYPE_COL] == ASD_PHENOTYPE_VALUE, "gene_upper"])
    print(f"  Unique ASD promoter DNV genes: {len(asd_genes):,}")
    promoter_driver_genes = herring_promoter_genes & asd_genes
    print(f"\nPromoter driver genes (G13 ∩ Nakamura ASD): {len(promoter_driver_genes):,}")

    save_gene_list(
        promoter_driver_genes,
        DATA_DIR / "G13_promoter_driver_genes_domino_input.txt",
    )
    print("\nDone. Gene list written to data/")
    print("DOMINO input gene list written.")
    print("           using the STRING v11 PPI network.")


if __name__ == "__main__":
    main()
