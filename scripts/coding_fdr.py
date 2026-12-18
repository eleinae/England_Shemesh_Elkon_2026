"""Use archived zero-overlap p-values only to reproduce BH ranks."""
import hashlib
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

PRIMARY = "strict_TPM0.3_cutoff35"
KEYS = ["cluster", "gene_trend"]


@lru_cache(maxsize=1)
def _archive():
    path = Path(__file__).resolve().parents[1] / "data/coding_zero_overlap_audit.csv"
    hashes = {
        "asd_broad_genes.csv": "f97cc3bd69fa23fb9085b393504a7f3b1369f4a0e16fb6d603ffd8df9afb9e7d",
        "asd_nonubiquitous_genes.csv": "3c4b35663f766f86d8879e1846f68cb39647bae9732844f554df44549ecf564d",
        "asd_gene_sets_by_expression_definition_ALL_18.csv": "ee23d06e3d45c3cf44c671db48cf5c69490367cb1da98eb52351bc9c90796cc5",
        "gencode_v46_gene_length_gc_annotations.csv": "2db3cea94cae136a593339468b6c568f42420a27fb2f8c24f4efa63aef29ae8d",
        "consolidated_clusters.csv": "68a731e1095b008c902c3994258d4b20ccf3c8eabf54526712343e5ec445077e",
        "coding_zero_overlap_audit.csv": "af1147d0577c24d87a1a92a7da84ef653dd4e57a9c52e5dc4faabd9ef36e687a",
    }
    for name, expected in hashes.items():
        raw = (path.parent / name).read_bytes().replace(b'\r\n', b'\n')
        if hashlib.sha256(raw).hexdigest() != expected:
            raise ValueError(f"{name} differs from the archived study. Do not replay archived p-values.")
    audit = pd.read_csv(path, float_precision="round_trip")
    return audit.set_index(["definition", "expression_group"] + KEYS,
                           verify_integrity=True).sort_index()


def adjust(frame, group, definition=PRIMARY, *, refit_only=False):
    df = frame.copy()
    separated = df.x_overlap.eq(0)
    nominal = df.adjusted_logit_p.astype(float).copy()
    if df.duplicated(KEYS).any():
        raise ValueError("Duplicate program in BH family")
    if "fit_status" in df:
        bad = ~df.fit_status.eq("ok") & ~separated
        if bad.any():
            raise ValueError("Unexpected failed fit outside zero-overlap programs")
    if not nominal[~separated].between(0, 1).all():
        raise ValueError("Unexpected missing or invalid p-value for a nonzero overlap")
    for col in ("adjusted_logit_beta", "adjusted_logit_OR", "adjusted_logit_p",
                "adjusted_logit_CI_lower", "adjusted_logit_CI_upper"):
        if col in df:
            df.loc[separated, col] = np.nan
    df["fit_status"] = np.where(separated, "separated_zero_overlap", "ok")
    fresh = nominal.mask(separated)
    df["FDR_all_attempts"] = multipletests(fresh.fillna(1), method="fdr_bh")[1]
    df.loc[separated, "FDR_all_attempts"] = np.nan
    ranked = fresh.copy()
    if not refit_only:
        historical = _archive().loc[(definition, group), "archived_p_for_bh_only"]
        keys = pd.MultiIndex.from_frame(df.loc[separated, KEYS])
        if len(df) != 185 or set(keys) != set(historical.index):
            raise ValueError("Program set differs from submission. Do not reuse the historical ranks.")
        ranked.loc[separated] = historical.reindex(keys).to_numpy()
    df["bh_input_p"] = ranked
    df["bh_family_size"] = ranked.count()
    df["adjusted_logit_FDR"] = np.nan
    valid = ranked.notna()
    if valid.any():
        q = multipletests(ranked[valid], method="fdr_bh")[1]
        df.loc[valid, "adjusted_logit_FDR"] = q
    df.loc[separated, "adjusted_logit_FDR"] = np.nan
    return df
