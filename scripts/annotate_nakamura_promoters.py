#!/usr/bin/env python3
"""
Annotate the Nakamura et al. 2024 de novo promoter variants against GENCODE v46.

For each variant we test whether it falls in the strict 2 kb upstream window of
any transcript TSS for its annotated gene, and if so record the distance to TSS
and the promoter GC content (from hg38). When several transcripts match we keep
the closest TSS. The strict-2kb subset this writes is the input to
fig4_promoter_dnv_trajectory_enrichment.py.

The Nakamura supplementary file (s2), the GENCODE v46 GTF, and the hg38 FASTA
are not in the repo; obtain them (Nakamura: doi.org/10.1016/j.xgen.2023.100488)
and pass their paths on the command line:

    python annotate_nakamura_promoters.py \\
        --nakamura s2_nakamura.csv --gtf gencode.v46.annotation.gtf \\
        --fasta hg38.fa --outdir ../data/

Requires pyfaidx (pip install pyfaidx).
"""

from __future__ import annotations

import argparse
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from pyfaidx import Fasta


# Config

UPSTREAM_BP = 2000  # strict promoter window size (bp upstream of TSS)


# Helpers

def strip_ensembl_version(x) -> str:
    if pd.isna(x):
        return np.nan
    return str(x).split(".")[0]


def normalize_chr(chrom: str) -> str:
    chrom = str(chrom).strip()
    if not chrom.startswith("chr"):
        chrom = "chr" + chrom
    return chrom


def parse_gtf_attributes(attr: str) -> Dict[str, str]:
    out = {}
    for match in re.finditer(r'(\S+)\s+"([^"]+)"', attr):
        out[match.group(1)] = match.group(2)
    return out


def gc_fraction(seq: str) -> float:
    seq = seq.upper()
    valid = [b for b in seq if b in {"A", "C", "G", "T"}]
    if not valid:
        return np.nan
    return sum(1 for b in valid if b in {"G", "C"}) / len(valid)


# TSS Data Structures

@dataclass
class TranscriptTSS:
    gene_id: str
    gene_name: str
    transcript_id: str
    chrom: str
    strand: str
    tss: int


def transcript_promoter_window(tss: int, strand: str, upstream_bp: int = UPSTREAM_BP) -> Tuple[int, int]:
    """
    Return the strict upstream promoter window [start, end] (1-based inclusive).
    Plus strand:  [TSS - upstream_bp, TSS - 1]
    Minus strand: [TSS + 1,           TSS + upstream_bp]
    """
    if strand == "+":
        return max(1, tss - upstream_bp), tss - 1
    elif strand == "-":
        return tss + 1, tss + upstream_bp
    else:
        raise ValueError(f"Unexpected strand: {strand}")


def variant_in_strict_promoter(pos: int, tss: int, strand: str, upstream_bp: int = UPSTREAM_BP) -> bool:
    start, end = transcript_promoter_window(tss, strand, upstream_bp)
    return start <= pos <= end


def upstream_distance_to_tss(pos: int, tss: int, strand: str) -> int:
    if strand == "+":
        return tss - pos
    elif strand == "-":
        return pos - tss
    else:
        raise ValueError(f"Unexpected strand: {strand}")


# Data Loaders

def load_nakamura(path: str) -> pd.DataFrame:
    """
    Load the raw Nakamura et al. 2024 supplementary variant file (s2).
    Expected format: 6 columns, no header — chr, start, end, gene_symbol, gene_id, phenotype.
    """
    df = pd.read_csv(path, header=None)
    if df.shape[1] != 6:
        raise ValueError(f"Expected 6 columns in Nakamura file, found {df.shape[1]}")

    df.columns = ["chr", "start", "end", "gene_symbol", "gene_id", "phenotype"]

    df["chr"] = df["chr"].astype(str).map(normalize_chr)
    df["start"] = pd.to_numeric(df["start"], errors="coerce").astype("Int64")
    df["end"] = pd.to_numeric(df["end"], errors="coerce").astype("Int64")
    df["gene_symbol"] = df["gene_symbol"].astype(str).str.strip()
    df["gene_id"] = df["gene_id"].map(strip_ensembl_version)

    df["case"] = np.where(
        df["phenotype"] == "ASD", 1,
        np.where(df["phenotype"] == "UnaffSib", 0, np.nan)
    )
    df["pos"] = df["start"]
    df["variant_id"] = (
        df["chr"].astype(str) + ":" +
        df["start"].astype(str) + ":" +
        df["end"].astype(str) + ":" +
        df["gene_symbol"].astype(str) + ":" +
        df["gene_id"].astype(str)
    )

    return df


def build_transcript_tss_table(gtf_path: str) -> pd.DataFrame:
    """Parse GENCODE GTF to extract per-transcript TSS positions."""
    cols = ["chrom", "source", "feature", "start", "end", "score", "strand", "frame", "attributes"]
    gtf = pd.read_csv(gtf_path, sep="\t", comment="#", header=None, names=cols, low_memory=False)

    tx = gtf[gtf["feature"] == "transcript"].copy()
    if tx.empty:
        raise ValueError("No transcript rows found in GTF.")

    attrs = tx["attributes"].map(parse_gtf_attributes)
    tx = tx.copy()
    tx["gene_id"] = attrs.map(lambda d: d.get("gene_id", np.nan)).map(strip_ensembl_version)
    tx["gene_name"] = attrs.map(lambda d: d.get("gene_name", np.nan))
    tx["transcript_id"] = attrs.map(lambda d: d.get("transcript_id", np.nan))
    tx["chrom"] = tx["chrom"].astype(str).map(normalize_chr)
    tx["start"] = pd.to_numeric(tx["start"], errors="coerce").astype(int)
    tx["end"] = pd.to_numeric(tx["end"], errors="coerce").astype(int)
    tx["tss"] = np.where(tx["strand"] == "+", tx["start"], tx["end"])

    return tx[["gene_id", "gene_name", "transcript_id", "chrom", "strand", "tss"]].dropna().drop_duplicates()


def build_gene_index(tss_df: pd.DataFrame) -> Dict[str, List[TranscriptTSS]]:
    """Index TranscriptTSS records by Ensembl gene ID for fast lookup."""
    index = {}
    for _, row in tss_df.iterrows():
        rec = TranscriptTSS(
            gene_id=str(row["gene_id"]),
            gene_name=str(row["gene_name"]),
            transcript_id=str(row["transcript_id"]),
            chrom=str(row["chrom"]),
            strand=str(row["strand"]),
            tss=int(row["tss"]),
        )
        index.setdefault(rec.gene_id, []).append(rec)
    return index


# Annotation

def annotate_variants(
    variants: pd.DataFrame,
    gene_index: Dict[str, List[TranscriptTSS]],
    fasta: Fasta,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    For each variant, find transcripts whose strict 2 kb promoter window contains
    the variant position. Selects the closest matching TSS when multiple transcripts match.
    Returns (annotated_df, qc_df).
    """
    annotated_rows = []
    qc_rows = []

    for _, row in variants.iterrows():
        chrom = row["chr"]
        pos = int(row["pos"])
        gene_id = row["gene_id"]

        candidates = [tx for tx in gene_index.get(gene_id, []) if tx.chrom == chrom]
        matches = []

        for tx in candidates:
            promoter_start, promoter_end = transcript_promoter_window(tx.tss, tx.strand)
            in_window = variant_in_strict_promoter(pos, tx.tss, tx.strand)

            dist, promoter_gc = np.nan, np.nan
            if in_window:
                dist = upstream_distance_to_tss(pos, tx.tss, tx.strand)
                try:
                    seq = fasta[chrom][promoter_start - 1: promoter_end]
                    promoter_gc = gc_fraction(seq)
                except Exception:
                    pass

                matches.append({
                    "matched_gene_id":       tx.gene_id,
                    "matched_gene_symbol":   tx.gene_name,
                    "matched_transcript_id": tx.transcript_id,
                    "matched_strand":        tx.strand,
                    "matched_tss":           tx.tss,
                    "promoter_start":        promoter_start,
                    "promoter_end":          promoter_end,
                    "dist_to_tss_upstream":  dist,
                    "log10_dist_to_tss_upstream": math.log10(dist + 1),
                    "promoter_gc":           promoter_gc,
                })

            qc_rows.append({
                "variant_id":                    row["variant_id"],
                "chr":                           chrom,
                "pos":                           pos,
                "annotated_gene_symbol":         row["gene_symbol"],
                "annotated_gene_id":             row["gene_id"],
                "candidate_transcript_id":       tx.transcript_id,
                "candidate_gene_symbol":         tx.gene_name,
                "candidate_gene_id":             tx.gene_id,
                "candidate_strand":              tx.strand,
                "candidate_tss":                 tx.tss,
                "candidate_promoter_start":      promoter_start,
                "candidate_promoter_end":        promoter_end,
                "variant_in_strict_2kb_promoter": int(in_window),
                "candidate_dist_to_tss_upstream": dist,
            })

        out = row.to_dict()
        if matches:
            best = sorted(matches, key=lambda x: x["dist_to_tss_upstream"])[0]
            out.update({
                "within_strict_2kb_promoter":       1,
                "n_candidate_transcripts_for_gene": len(candidates),
                "n_matching_tss":                   len(matches),
                "multiple_matching_tss":            int(len(matches) > 1),
                **best,
            })
        else:
            out.update({
                "within_strict_2kb_promoter":       0,
                "n_candidate_transcripts_for_gene": len(candidates),
                "n_matching_tss":                   0,
                "multiple_matching_tss":            0,
                "matched_gene_id":                  np.nan,
                "matched_gene_symbol":              np.nan,
                "matched_transcript_id":            np.nan,
                "matched_strand":                   np.nan,
                "matched_tss":                      np.nan,
                "promoter_start":                   np.nan,
                "promoter_end":                     np.nan,
                "dist_to_tss_upstream":             np.nan,
                "log10_dist_to_tss_upstream":       np.nan,
                "promoter_gc":                      np.nan,
            })

        annotated_rows.append(out)

    return pd.DataFrame(annotated_rows), pd.DataFrame(qc_rows)


# Main

def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--nakamura", required=True,
                        help="Path to raw Nakamura et al. 2024 supplementary file (s2, no header, 6 columns)")
    parser.add_argument("--gtf", required=True,
                        help="Path to GENCODE v46 GTF file (plain or .gz)")
    parser.add_argument("--fasta", required=True,
                        help="Path to hg38 genome FASTA file")
    parser.add_argument("--outdir", default="../data/",
                        help="Output directory (default: ../data/)")
    args = parser.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    annotated_out = outdir / "s2_nakamura_annotated_promoter_context_hg38.csv"
    strict_out    = outdir / "s2_nakamura_annotated_promoter_context_hg38_strict2kb.csv"
    qc_out        = outdir / "s2_nakamura_tss_candidate_matches_qc.csv"

    print("Loading Nakamura variants...")
    variants = load_nakamura(args.nakamura)
    print(f"  Loaded {len(variants):,} rows")
    print(f"  ASD:       {(variants['case'] == 1).sum():,}")
    print(f"  UnaffSib:  {(variants['case'] == 0).sum():,}")

    print("\nBuilding transcript TSS table from GENCODE GTF...")
    tss_df = build_transcript_tss_table(args.gtf)
    print(f"  Loaded {len(tss_df):,} transcript TSS rows")

    print("\nBuilding gene index...")
    gene_index = build_gene_index(tss_df)
    print(f"  Indexed {len(gene_index):,} genes")

    print("\nLoading hg38 FASTA...")
    fasta = Fasta(args.fasta, as_raw=True, sequence_always_upper=True)

    print("\nAnnotating variants (this may take a few minutes)...")
    annotated_df, qc_df = annotate_variants(variants, gene_index, fasta)

    strict_df = annotated_df[annotated_df["within_strict_2kb_promoter"] == 1].copy()

    print("\nWriting outputs...")
    annotated_df.to_csv(annotated_out, index=False)
    strict_df.to_csv(strict_out, index=False)
    qc_df.to_csv(qc_out, index=False)

    print(f"\n  All variants:              {annotated_out}")
    print(f"  Strict 2 kb subset:        {strict_out}")
    print(f"  TSS candidate QC:          {qc_out}")
    print(f"\nSummary:")
    print(f"  Total variants:            {len(annotated_df):,}")
    print(f"  Within strict 2 kb window: {len(strict_df):,}")
    print(f"  No strict match:           {(annotated_df['within_strict_2kb_promoter'] == 0).sum():,}")


if __name__ == "__main__":
    main()
