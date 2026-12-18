"""Compare archived tables with the supplement and recalculate Figure 5 statistics."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from scipy.stats import fisher_exact, hypergeom

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RESULTS = ROOT / "results"
COMPARATORS = RESULTS / "figS5_S6_tableS7_comparator_enrichment"
SAMPLING = RESULTS / "tableS7_size_matched_resampling"
NAMES = {"Invitae_Brain_Malformation_Pane": "Brain_malformation_Invitae",
         "Schizophrenia_CurrentRecommende": "Schizophrenia_Butler2016"}


def lines(path):
    return path.read_text(encoding="utf-8-sig").strip().splitlines()


def compare(left, right, keys):
    def index(frame):
        if frame.duplicated(keys).any():
            raise ValueError(f"Duplicate rows for {keys}")
        return frame.set_index(keys).sort_index()
    pd.testing.assert_frame_equal(index(left[right.columns]), index(right), check_dtype=False,
                                  rtol=1e-7, atol=1e-12)


def domino():
    genes = pd.read_csv(RESULTS / "DOMINO_module_genes.csv")
    terms = pd.read_csv(RESULTS / "DOMINO_significant_GO_terms.csv")
    for run in ["broad", "non-ubiquitous", "pooled"]:
        stem = run.replace("-", "")
        summary = pd.read_csv(RESULTS / f"DOMINO_{stem}_modules.csv")
        selected = genes[genes.run == run]
        np.testing.assert_equal(sorted(selected.module.unique()), sorted(summary.module))
        for row in summary.itertuples():
            block = selected[selected.module == row.module]
            counts = [len(block)] + [(block.group == g).sum()
                                    for g in ["broad", "non-ubiquitous", "network-added"]]
            np.testing.assert_equal(counts, [row.nodes, row.broad_input, row.nonubiquitous_input,
                                              row.network_added])
            if row.qval < 0.05:
                top = terms[(terms.run == run) & (terms.module == row.module)
                            & (terms["GO id"] == row.top_GO_ID)]
                np.testing.assert_allclose(top.qval.to_numpy(), [row.qval], rtol=1e-7, atol=0)
    print("Figure S3: DOMINO module counts and annotated top terms matched the exports.")


def draws(folder):
    source = "comparator_resampling_draws.csv"
    if folder.resolve() != SAMPLING.resolve():
        compare(pd.read_csv(folder / source), pd.read_csv(SAMPLING / source), ["gene_pool", "draw"])
        print("S7: resampling draws matched the archive.")


def wnt():
    base = RESULTS / "fig5_wnt"
    audit = pd.read_csv(base / "gene_membership_audit.csv")
    module = set(lines(DATA / "fig5_domino_wnt_module_ensg.txt"))

    np.testing.assert_equal(sorted(module), sorted(audit.loc[audit.in_module, "ensembl_id"]))
    np.testing.assert_equal(sorted(pd.read_csv(base / "L5-6_TLE4_G13_extracted.csv").Genes),
               sorted(audit.loc[audit.in_G13, "ensembl_id"]))
    bg = audit[audit.in_G13 & audit.in_STRING]
    results = pd.read_csv(base / "enrichment_results.csv").set_index("GO_ID")
    for go, field in [("GO:0016055", "Wnt"), ("GO:0035567", "noncanonical_Wnt")]:
        row = results.loc[go]
        hit = bg.in_module & bg[field]
        N, K, n, k = len(bg), bg[field].sum(), bg.in_module.sum(), hit.sum()
        p = hypergeom.sf(k-1, N, K, n)
        np.testing.assert_equal([N, K, n, k], [row.N_background, row.K_Wnt_background,
                                               row.n_module_in_background, row.k_overlap])
        np.testing.assert_allclose([p, min(1, 2*p), k*N/(n*K)],
                                   [row.p_value, row.p_bonferroni_two_terms, row.fold_enrichment],
                                   rtol=1e-9, atol=0)
        np.testing.assert_equal(sorted(bg.loc[hit, "HGNC_symbol"]), sorted(row.overlap_symbols.split(";")))
    print("Figure 5: both Wnt tests reproduced from archived gene memberships.")


def workbook_checks(path, comp, sampling, hybrid, canonical):
    book = pd.ExcelFile(path)

    def sheet(name):
        return pd.read_excel(book, sheet_name=name, header=1).dropna(axis=1, how="all")

    s2 = sheet("S2 Syndromic")
    counts = s2.iloc[1:3, 1:3].to_numpy(dtype=int)
    case, total = counts[:, ::-1]
    np.testing.assert_allclose(fisher_exact(np.column_stack([case, total-case])),
                               s2.iloc[4:6, 1].to_numpy(float))
    np.testing.assert_allclose(case/total, s2.iloc[3, 1:3].to_numpy(float)[::-1])
    print("S2: proportions and Fisher test matched.")

    def read(filename):
        frame = pd.read_csv(comp / filename)
        frame.gene_set = frame.gene_set.replace(NAMES)
        return frame[~frame.gene_set.isin(["ASD_broad", "ASD_nonubiquitous"])].copy()

    models = read("all_results.csv")
    models.cluster = models.cluster.str.replace(r"^[A-Z] ", "", regex=True)
    compare(models, sheet("S7 Comparator results"), ["gene_set", "cluster", "gene_trend"])
    compare(read("gene_counts.csv"), sheet("S7 List sizes"), ["gene_set"])
    summary = pd.read_csv(sampling / "comparator_resampling_summary.csv")
    compare(summary, sheet("S7 Size-matched resampling"), ["analysis", "gene_pool"])
    print("S7: comparator estimates, list sizes and resampling summaries matched.")

    for name, folder in [("S8 Hybrid primary", hybrid), ("S8 Canonical-only", canonical)]:
        model = pd.read_csv(folder / "promoter_enrichment_results.csv")
        tab = sheet(name)
        model.geneset_name = model.geneset_name.str[2:]
        model.cluster = model.cluster.str[2:]
        fields = ("geneset_name cluster gene_trend n_genes_total n_genes_in_universe "
                  "n_variants_in_set ASD_rows_in SIB_rows_in adjusted_beta adjusted_OR "
                  "adjusted_p adjusted_CI_lower adjusted_CI_upper FDR_adjusted_logreg").split()
        compare(model[fields].set_axis(tab.columns, axis=1), tab, ["Program"])
        print(name, len(tab), "programs matched.")

    groups = sheet("S9 ASD gene sets by breadth")
    for label, filename in [("Broad", "broad"), ("Non-ubiquitous", "nonubiquitous")]:
        genes = groups.loc[groups["Expression group"].str.startswith(label), "Gene symbol"]
        np.testing.assert_equal(sorted(genes), sorted(lines(DATA / f"asd_{filename}_genes.csv")))
    audit = read("gene_membership_audit.csv").rename(columns={"in_background": "in_original_universe"})
    compare(audit, sheet("S10 Disease gene lists"), ["gene_set", "gene"])
    print("S9 and S10: gene lists and membership flags matched.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workbook", type=Path)
    parser.add_argument("--comparators", type=Path, default=COMPARATORS)
    parser.add_argument("--sampling", type=Path, default=SAMPLING)
    parser.add_argument("--hybrid", type=Path, default=RESULTS / "fig4_hybrid")
    parser.add_argument("--canonical", type=Path, default=RESULTS / "figS7_canonical_only")
    args = parser.parse_args()
    domino()
    draws(args.sampling)
    wnt()
    if args.workbook:
        workbook_checks(args.workbook, args.comparators, args.sampling, args.hybrid, args.canonical)
