#!/usr/bin/env python3
"""Compute merged CDS length and GC content from GENCODE and hg38."""

from __future__ import annotations

import argparse
import gzip
import re
from pathlib import Path
from collections import defaultdict

import pandas as pd


def open_textfile(path: str):
    path = str(path)
    if path.endswith(".gz"):
        return gzip.open(path, "rt")
    return open(path, "r")


def parse_gtf_attributes(attr_string: str) -> dict:
    attrs = {}
    for part in attr_string.strip().split(";"):
        part = part.strip()
        if not part:
            continue
        m = re.match(r'(\S+)\s+"(.+)"', part)
        if m:
            attrs[m.group(1)] = m.group(2)
    return attrs


def merge_intervals(intervals):
    if not intervals:
        return []
    intervals = sorted(intervals, key=lambda x: (x[0], x[1]))
    merged = [list(intervals[0])]
    for start, end in intervals[1:]:
        if start <= merged[-1][1] + 1:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return [(s, e) for s, e in merged]


def interval_length(intervals):
    return sum(e - s + 1 for s, e in intervals)


def reverse_complement(seq: str) -> str:
    comp = str.maketrans("ACGTNacgtn", "TGCANtgcan")
    return seq.translate(comp)[::-1]


def gc_fraction(seq: str):
    seq = seq.upper()
    valid = [b for b in seq if b in {"A", "C", "G", "T"}]
    if not valid:
        return None
    return sum(1 for b in valid if b in {"G", "C"}) / len(valid)


def load_fasta(fasta_path: str) -> dict:
    print(f"Loading FASTA: {fasta_path}")
    genome = {}
    chrom = None
    seq_chunks = []

    with open_textfile(fasta_path) as f:
        for line in f:
            if line.startswith(">"):
                if chrom is not None:
                    genome[chrom] = "".join(seq_chunks).upper()
                chrom = line[1:].strip().split()[0]
                seq_chunks = []
            else:
                seq_chunks.append(line.strip())

    if chrom is not None:
        genome[chrom] = "".join(seq_chunks).upper()

    print(f"  Loaded {len(genome)} sequences")
    return genome


def fetch_sequence(genome: dict, chrom: str, intervals, strand: str) -> str:
    if chrom not in genome:
        return ""
    chrom_seq = genome[chrom]
    pieces = [chrom_seq[start - 1:end] for start, end in intervals]
    seq = "".join(pieces)
    if strand == "-":
        seq = reverse_complement(seq)
    return seq


def parse_gencode_gtf(gtf_path: str):
    print(f"Parsing GTF: {gtf_path}")
    genes = {}
    exon_intervals = defaultdict(list)
    cds_intervals = defaultdict(list)

    with open_textfile(gtf_path) as f:
        for line in f:
            if not line or line.startswith("#"):
                continue
            fields = line.rstrip("\n").split("\t")
            if len(fields) != 9:
                continue

            chrom, _, feature, start, end, _, strand, _, attrs = fields
            start, end = int(start), int(end)
            attr = parse_gtf_attributes(attrs)

            gene_id = attr.get("gene_id", "").split(".")[0]
            gene_name = attr.get("gene_name", "")
            gene_type = attr.get("gene_type", attr.get("gene_biotype", ""))

            if feature == "gene" and gene_id:
                genes[gene_id] = {
                    "ensembl_gene_id": gene_id,
                    "gene_name": gene_name,
                    "gene_type": gene_type,
                    "chrom": chrom,
                    "strand": strand,
                    "gene_start": start,
                    "gene_end": end,
                }
            elif feature == "exon" and gene_id:
                exon_intervals[gene_id].append((start, end))
            elif feature == "CDS" and gene_id:
                cds_intervals[gene_id].append((start, end))

    print(f"  Parsed {len(genes):,} genes")
    return genes, exon_intervals, cds_intervals


def build_annotation_table(gtf_path: str, fasta_path: str) -> pd.DataFrame:
    genome = load_fasta(fasta_path)
    genes, exon_intervals, cds_intervals = parse_gencode_gtf(gtf_path)

    rows = []
    for gene_id, g in genes.items():
        chrom, strand = g["chrom"], g["strand"]
        gene_start, gene_end = g["gene_start"], g["gene_end"]

        exon_merged = merge_intervals(exon_intervals.get(gene_id, []))
        cds_merged = merge_intervals(cds_intervals.get(gene_id, []))

        body_seq = fetch_sequence(genome, chrom, [(gene_start, gene_end)], strand)
        exon_seq = fetch_sequence(genome, chrom, exon_merged, strand) if exon_merged else ""
        cds_seq = fetch_sequence(genome, chrom, cds_merged, strand) if cds_merged else ""

        rows.append({
            "ensembl_gene_id":        g["ensembl_gene_id"],
            "gene_name":              g["gene_name"],
            "gene_type":              g["gene_type"],
            "chrom":                  chrom,
            "strand":                 strand,
            "gene_start":             gene_start,
            "gene_end":               gene_end,
            "gene_body_length":       gene_end - gene_start + 1,
            "gene_gc_body":           gc_fraction(body_seq),
            "merged_exon_length":     interval_length(exon_merged),
            "gene_gc_exons":          gc_fraction(exon_seq) if exon_seq else None,
            "merged_cds_length":      interval_length(cds_merged),
            "gene_gc_cds":            gc_fraction(cds_seq) if cds_seq else None,
            "n_exon_intervals_merged": len(exon_merged),
            "n_cds_intervals_merged":  len(cds_merged),
        })

    out = pd.DataFrame(rows)
    out["gene_name"] = out["gene_name"].astype(str).str.upper().str.strip()
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--gtf",   required=True, help="Path to GENCODE v46 GTF file (plain or .gz)")
    parser.add_argument("--fasta", required=True, help="Path to hg38 genome FASTA file (plain or .gz)")
    parser.add_argument("--out",   default="../data/gencode_v46_gene_length_gc_annotations.csv",
                        help="Output CSV path (default: ../data/gencode_v46_gene_length_gc_annotations.csv)")
    args = parser.parse_args()

    out = build_annotation_table(args.gtf, args.fasta)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)

    print(f"\nSaved: {args.out}")
    print(f"Rows: {len(out):,}")
    print("\nNon-null counts:")
    print(out[["gene_body_length", "merged_exon_length", "merged_cds_length",
               "gene_gc_body", "gene_gc_exons", "gene_gc_cds"]].notna().sum())


if __name__ == "__main__":
    main()
