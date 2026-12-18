"""Build expression-stratified ASD gene sets from GTEx, gnomAD and coding DNVs."""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import pandas as pd

DROP = {"Bladder", "Brain - Spinal cord (cervical c-1)", "Brain - Substantia nigra",
        "Cells - Cultured fibroblasts", "Cells - EBV-transformed lymphocytes",
        "Cervix - Ectocervix", "Cervix - Endocervix", "Fallopian Tube", "Kidney - Cortex",
        "Minor Salivary Gland", "Ovary", "Prostate", "Testis", "Uterus", "Vagina"}
PLOF = {"frameshift_variant", "splice_acceptor_variant", "splice_donor_variant", "stop_gained"}
CLASS = "VEP_functional_class_canonical_simplified"


def fingerprint(path):
    checksum = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1048576), b""):
            checksum.update(block)
    return {"file": path.name, "sha256": checksum.hexdigest()}


def strict_bins(path, diagnostic):
    frame = pd.read_csv(path, sep="," if diagnostic else "\t", usecols=["gene","oe_lof_upper_bin"], low_memory=False)
    frame = frame.dropna(subset=["gene","oe_lof_upper_bin"])
    frame["decile"] = 10 * pd.to_numeric(frame.oe_lof_upper_bin, errors="raise")
    if frame.empty or not frame.decile.isin(range(0,100,10)).all():
        raise ValueError("Expected valid bins 0 to 9")
    frame["decile"] = frame.decile.astype(int)
    return frame.groupby("gene", as_index=False).decile.min()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for key in ("gtex", "dnv", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--constraint", type=Path)
    mode.add_argument("--gene-bins", type=Path)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a new output directory to preserve previous runs")
    diagnostic = args.gene_bins is not None
    source = args.gene_bins or args.constraint
    from expression_maps import matched_tables
    maps, audit, discarded = matched_tables(args.gtex, source, diagnostic)
    tissues = list(maps["strict"][1].columns)
    events = pd.read_csv(args.dnv, usecols=["Affected_Status", "GENE_NAME", CLASS])
    if set(events.Affected_Status.unique()) != {1, 2}:
        raise ValueError("Expected sibling status 1 and proband status 2")
    plof = events[events[CLASS].isin(PLOF)]
    affected = set(plof.loc[plof.Affected_Status == 2, "GENE_NAME"].dropna())
    columns, primary, qc = {}, {}, []
    for tpm in (0.3, 0.5, 1.0):
        for strategy, (bins, expression) in maps.items():
            counts = expression.ge(tpm).sum(axis=1).rename("tissue_count")
            genes = bins.to_frame().join(counts, how="inner")
            genes = genes[genes.tissue_count > 0]
            if strategy == "strict" and tpm == 0.3:
                annotation = genes.copy()
                annotation["oe_lof_upper_bin"] = annotation.decile // 10
            low = genes[genes.decile == 0]
            cases = low.loc[low.index.isin(affected)].sort_index()
            if cases.empty:
                raise ValueError("No affected pLoF symbols matched the lowest bin")
            for cutoff in (30, 32, 35):
                key = f"{strategy}_TPM{tpm}_cutoff{cutoff}"
                broad = cases.tissue_count >= cutoff
                for group, mask in (("broad", broad), ("narrow", ~broad)):
                    part = cases[mask].reset_index()
                    for field in ("gene", "tissue_count"):
                        columns[f"{key}_{group}_{field}"] = part[field]
                    if key == "strict_TPM0.3_cutoff35":
                        primary[group] = part.gene
                    hits = plof[plof.GENE_NAME.isin(part.gene)]
                    qc.append(dict(definition=key, group=group, genes=len(part),
                                   case_events=len(hits[hits.Affected_Status == 2])))
    args.out.mkdir(parents=True)
    wide = "diagnostic_strict_only.csv" if diagnostic else "asd_gene_sets_by_expression_definition_ALL_18.csv"
    pd.DataFrame(columns).to_csv(args.out / wide, index=False)
    for group, name in (("broad", "broad"), ("narrow", "nonubiquitous")):
        primary[group].to_csv(args.out / f"asd_{name}_genes.csv", header=False, index=False)
    annotation.to_csv(args.out / "expression_constraint_by_gene.csv")
    pd.DataFrame(qc).to_csv(args.out / "gene_set_counts.csv", index=False)
    manifest = dict(mode="derived bins diagnostic" if diagnostic else "source tables",
                    sources=[fingerprint(p) for p in (args.gtex, args.dnv, source)],
                    python=platform.python_version(), pandas=pd.__version__, tissues=tissues,
                    discarded_constraint_rows=discarded, joins=audit,
                    rules="Strict symbol join, canonical Ensembl gene ID join, exclude repeated joined symbols before detection, at least one detected tissue, minimum valid bin or designated canonical bin, unique affected pLoF genes")
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(manifest["mode"], len(columns)//4, "definitions", len(primary["broad"]), "broad",
          len(primary["narrow"]), "non-ubiquitous")


if __name__ == "__main__":
    main()
