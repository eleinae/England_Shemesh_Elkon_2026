#!/usr/bin/env python3
"""
Build the gene lists we fed to DOMINO (https://domino.cs.tau.ac.il, run on the
STRING v11 network through the web interface).

It writes three lists. The broad and narrow lists (Supp Fig 2) are just the
asd_broad_genes.csv / asd_narrow_genes.csv files already in data/ — lowest-LOEUF
genes carrying LoF DNVs in ASD probands, split by expression breadth. The third
list (Fig 5) is the promoter driver set: genes in the Herring L5-6_TLE4 x down_4
(G13) program that also carry an ASD promoter DNV in Nakamura et al. 2024, i.e.
the intersection of the G13 gene set with the Nakamura ASD promoter genes.

Reads from ../data/: consolidated_clusters.csv (Herring trajectory gene sets),
s2.xlsx (Nakamura promoter DNVs, sheet S2_proDNV), and the two SFARI csv lists.
Writes the three DOMINO input txt files back to ../data/. The DOMINO run itself
is done on the web and is not scripted here.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd


# Paths

SCRIPT_DIR  = Path(__file__).resolve().parent
DATA_DIR    = SCRIPT_DIR.parent / "data"

HERRING_CSV    = DATA_DIR / "consolidated_clusters.csv"
NAKAMURA_XLSX  = DATA_DIR / "s2.xlsx"
BROAD_GENES    = DATA_DIR / "asd_broad_genes.csv"
NARROW_GENES   = DATA_DIR / "asd_narrow_genes.csv"


# Config

# Herring trajectory and trend for promoter driver genes
HERRING_TISSUE          = "F L5-6_TLE4"
HERRING_TREND_PROMOTER  = "G13"   # down_4 kinetic pattern

NAKAMURA_SHEET          = "S2_proDNV"
NAKAMURA_GENE_COL       = "Annotated_downstream_gene_symbol"
NAKAMURA_PHENOTYPE_COL  = "Phenotype"
ASD_PHENOTYPE_VALUE     = "ASD"


# Helpers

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


# Main

def main():
    print("Generating DOMINO input gene lists")
    print(f"Data dir: {DATA_DIR}\n")
    # Load Herring L5-6_TLE4 x G13 (down_4) gene set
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
    # Load Nakamura ASD promoter DNVs
    print("\nLoading Nakamura promoter DNVs...")
    variants = pd.read_excel(NAKAMURA_XLSX, sheet_name=NAKAMURA_SHEET)
    variants[NAKAMURA_PHENOTYPE_COL] = variants[NAKAMURA_PHENOTYPE_COL].astype(str).str.strip()
    variants["gene_upper"]           = variants[NAKAMURA_GENE_COL].map(clean_gene)

    variants = variants[
        variants["gene_upper"].notna() &
        (variants["gene_upper"] != "") &
        (variants["gene_upper"] != "NAN")
    ].copy()

    asd_genes  = set(variants.loc[variants[NAKAMURA_PHENOTYPE_COL] == ASD_PHENOTYPE_VALUE, "gene_upper"])
    print(f"  Unique ASD promoter DNV genes: {len(asd_genes):,}")
    # Promoter driver genes: Herring G13 ∩ Nakamura ASD
    promoter_driver_genes = herring_promoter_genes & asd_genes
    print(f"\nPromoter driver genes (G13 ∩ Nakamura ASD): {len(promoter_driver_genes):,}")

    save_gene_list(
        promoter_driver_genes,
        DATA_DIR / "G13_promoter_driver_genes_domino_input.txt",
    )
    # Broad and narrow SFARI gene lists for DOMINO (Supp Fig 2)
    print("\nProcessing broad/narrow SFARI gene lists...")

    for src_csv, out_name in [
        (BROAD_GENES,  "sfari_lowest_LOEUF_broad_genes_for_DOMINO.txt"),
        (NARROW_GENES, "sfari_lowest_LOEUF_narrow_genes_for_DOMINO.txt"),
    ]:
        df = pd.read_csv(src_csv, header=None)
        genes = {clean_gene(g) for g in df.iloc[:, 0]}
        genes -= {"", "NAN", "NONE", "GENE"}  # remove any header that got read as data
        save_gene_list(genes, DATA_DIR / out_name)

    print("\nDone. All gene lists written to data/")
    print("Next step: upload gene lists to DOMINO at https://domino.cs.tau.ac.il")
    print("           using the STRING v11 PPI network.")


if __name__ == "__main__":
    main()
