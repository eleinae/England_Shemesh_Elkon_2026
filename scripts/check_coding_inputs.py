"""Check rebuilt expression lists and, optionally, coding rates against Table S1."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
WIDE = "asd_gene_sets_by_expression_definition_ALL_18.csv"


def check_lists():
    actual = pd.read_csv(ROOT / "prepared" / WIDE)
    expected = pd.read_csv(ROOT / "data" / WIDE)
    if set(expected) != set(actual):
        raise ValueError("Unexpected expression definitions")
    for col in expected.filter(regex="_gene$"):
        count = col[:-4] + "tissue_count"
        def pairs(frame):
            return frame[[col, count]].dropna(how="all").set_index(col, verify_integrity=True).sort_index()
        pd.testing.assert_frame_equal(pairs(actual), pairs(expected), check_dtype=False)
    print("Gene identities and tissue counts matched for all expression groups.")


def check_rates(workbook, folder):
    table = pd.read_excel(workbook, sheet_name="S1 Coding DNV rates", header=1)
    keys = ["transcript_selection", "expression_group", "decile"]
    fields = ["case_count", "control_count", "n_genes", "RR", "CI_lower", "CI_upper",
              "p_broad_vs_nonubiquitous"]
    expected = table[table.variant_class == "pLoF"].set_index(keys, verify_integrity=True).sort_index()
    actual = pd.read_csv(folder / "tableS1_pLoF.csv").set_index(keys, verify_integrity=True).sort_index()
    if len(expected) != 60 or not actual.index.equals(expected.index):
        raise ValueError("Unexpected Table S1 groups or deciles")
    np.testing.assert_allclose(actual[fields], expected[fields], rtol=1e-7, atol=1e-12, equal_nan=False)
    rows = table[(table.transcript_selection == "most_constrained") &
                 (table.expression_group == "all")].set_index(["variant_class", "decile"], verify_integrity=True)
    observed = pd.read_csv(ROOT / "results/figS1_rates_exact.csv").set_index(["class", "decile"], verify_integrity=True)
    if len(rows) != 11 or ("synonymous", 0) not in rows.index:
        raise ValueError("Unexpected primary burden rows")
    np.testing.assert_allclose(observed.loc[rows.index, ["case_events","sibling_events","RR"]],
                               rows[["case_count","control_count","RR"]], rtol=1e-7, atol=1e-12, equal_nan=False)
    print("All 60 pLoF rows and the synonymous control matched Table S1.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workbook", type=Path)
    parser.add_argument("--s2", type=Path, default=ROOT / "output/expression_sensitivity")
    args = parser.parse_args()
    check_lists()
    if (args.s2 / "figS2A.csv").exists():
        for panel in "ABC":
            name = f"figS2{panel}.csv"
            observed = pd.read_csv(args.s2 / name)
            reference = pd.read_csv(ROOT / "results" / "figS2" / name)
            pd.testing.assert_frame_equal(observed, reference, check_dtype=False, rtol=1e-7, atol=1e-12)
        print("Figure S2: all three panels matched across six settings.")
    if args.workbook:
        check_rates(args.workbook, args.s2)
