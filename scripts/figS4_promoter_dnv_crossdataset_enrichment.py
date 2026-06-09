#!/usr/bin/env python3
"""
Cross-dataset enrichment of ASD promoter de novo variants.

Two independent single-cell datasets are tested for enrichment of ASD promoter
DNVs (Nakamura et al.), producing two single-panel bubble plots:

    Panel A : Polioudakis et al. (human, mid-gestation) cell-type meta-groups
    Panel B : Loo et al. (mouse) temporal gene programs (early / late / transient)

Both panels share an identical plot encoding:
    - dot color : -log10(adjusted p), coolwarm, 0..1.5  (warmer = more significant)
    - dot size  : log2(odds ratio), clipped 0.02..2.0, shown only for OR > 1

In both panels, enrichment is assessed by logistic regression of case/control
promoter-DNV status on gene-set membership, adjusting for promoter GC content
and distance to TSS. Benjamini-Hochberg FDR correction is applied within each
dataset family separately.

Usage
-----
    python promoter_dnv_crossdataset_enrichment.py [--data-dir DATA] [--out-dir OUTPUT]
                                                   [--no-analysis] [--no-plot]

Expected inputs (under --data-dir, override individual paths in the CONFIG
block below if your layout differs):
    nakamura_annotated_promoter_context.csv   (shared by both panels)
    polioudakis_subcluster_enriched_genes.xlsx
    loo_developmental_gene_programs.xlsx
    mgi_mouse_human_mapping.rpt

Outputs are written under --out-dir.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests


# ============================================================
# DEFAULT PATHS (relative; override via CLI or edit here)
# ============================================================

DATA_DIR = "data"
OUT_DIR = "output"

# Input files (resolved against DATA_DIR unless absolute)
NAKAMURA_ANNOTATED_FILE = "nakamura_annotated_promoter_context.csv"
POLIO_FILE = "polioudakis_subcluster_enriched_genes.xlsx"
POLIO_SHEET = "Sub-cluster enriched genes"
LOO_FILE = "loo_developmental_gene_programs.xlsx"
MGI_HOMOLOGY_FILE = "mgi_mouse_human_mapping.rpt"


# ============================================================
# SHARED COLUMN NAMES
# ============================================================

CASE_COL = "case"            # 1 = proband, 0 = unaffected sibling
GC_COL = "promoter_gc"       # covariate: promoter GC content
DIST_COL = "dist_to_tss_upstream"  # covariate: distance to TSS

POLI_GENE_COL_CANDIDATES = [
    "gene_symbol", "gene", "nearest_gene", "gene_name",
    "representative_gene_symbol", "matched_gene_symbol",
]
POLI_ENSG_COL_CANDIDATES = [
    "ENSG", "gene_id", "matched_gene_id", "ensembl_gene_id",
]
LOO_GENE_COL_CANDIDATES = [
    "gene_symbol", "gene", "nearest_gene", "gene_name",
    "representative_gene_symbol",
]


# ============================================================
# PANEL A CONFIG : POLIOUDAKIS
# ============================================================

FDR_MAX = 0.05
THRESHOLD_GRID = [
    (0.5, 5.0),  # (log2FC minimum, specificity minimum) for marker selection
]

# Panel A is restricted to excitatory populations with a defined laminar
# identity (deep-layer ExDp1 vs upper-layer ExM-U), compared against the other
# major cell classes. Transitional excitatory states that lack a defined
# laminar identity -- newborn (ExN) and maturing (ExM) excitatory neurons --
# are excluded by design, since they cannot be assigned to a cortical layer.
META_GROUPS = {
    "DEEP_EXCITATORY": ["ExDp1"],
    "UPPER_EXCITATORY": ["ExM-U"],
    "ALL_INTERNEURON": ["InMGE", "InCGE"],
    "ALL_PROGENITOR": ["vRG", "oRG", "PgG2M", "PgS"],
    "GLIA": ["OPC", "End", "Per"],
}

# Human-readable axis labels (plotting only). Missing keys fall back to raw name.
META_DISPLAY = {
    "DEEP_EXCITATORY": "Deep-layer excitatory (ExDp1)",
    "UPPER_EXCITATORY": "Upper-layer excitatory (ExM-U)",
    "ALL_INTERNEURON": "Interneurons (InMGE, InCGE)",
    "ALL_PROGENITOR": "Progenitors (vRG, oRG, PgG2M, PgS)",
    "GLIA": "Glia (OPC, End, Per)",
}


# ============================================================
# PANEL B CONFIG : LOO
# ============================================================

# Temporal-set selection thresholds (scaled expression in [0, 1]).
MIN_EARLY = 0.7
MIN_LATE = 0.7
FILTERED_MIN_EARLY = 0.7
FILTERED_MAX_LATE = 0.5

# Loo cell-type pairs: early (embryonic) vs late (postnatal) cluster columns.
PAIR_MAP = {
    "LayerI": {"early": "LayerI [17-E]", "late": "LayerI [19-P]"},
    "UpperLayer_proxy_callosal_1": {"early": "SVZ1 (migrating) [4-E]", "late": "LayerII-IV [1-P]"},
    "UpperLayer_proxy_callosal_4": {"early": "SVZ1 (migrating) [4-E]", "late": "LayerII-IV [4-P]"},
    "LayerV_VI_CT_like": {"early": "LayerV-VI [5-E]", "late": "LayerV-VI [18-P]"},
    "SVZ1_migrating": {"early": "SVZ1 (migrating) [4-E]", "late": "SVZ1 (migrating) [2-P]"},
    "SVZ2_migrating": {"early": "SVZ2 (VZ-SVZ) [11-E]", "late": "SVZ2 (migrating) [8-P]"},
    "Int1": {"early": "Int1 [1-E]", "late": "Int1 [5-P]"},
    "Int2": {"early": "Int2 [12-E]", "late": "Int2 [14-P]"},
    "Ganglionic_eminences": {"early": "Ganglionic eminences [6-E]", "late": "Ganglionic eminences [9-P]"},
    "Choroid_plexus": {"early": "Choroid plexus [22-E]", "late": "Choroid plexus [20-P]"},
    "Microglia": {"early": "Microglia [20-E]", "late": "Microglia [22-P]"},
}

COMP_ORDER = ["early_high", "late_high", "early_high_late_low"]
COMP_LABELS = {
    "early_high": "Early-induced",
    "late_high": "Late-induced",
    "early_high_late_low": "Transient",
}


# ============================================================
# PLOT ENCODING (shared by both panels)
# ============================================================

COLOR_VMIN = 0.0
COLOR_VMAX = 1.5
COLOR_TICKS = [0, 0.5, 1.0, 1.5]
COLORMAP = "coolwarm"
COLORBAR_LABEL = "-log10(adjusted p)"
MIN_BUBBLE_SIZE = 35
MAX_BUBBLE_SIZE = 500


# ============================================================
# PATH RESOLUTION
# ============================================================

class Paths:
    """Resolved input/output paths for one run."""

    def __init__(self, data_dir: str, out_dir: str):
        self.data_dir = data_dir
        self.out_dir = out_dir

        # Shared input
        self.nakamura = self._in(NAKAMURA_ANNOTATED_FILE)

        # Panel A
        self.polio = self._in(POLIO_FILE)
        self.poli_outdir = os.path.join(out_dir, "polioudakis_logreg")
        self.poli_summary = os.path.join(self.poli_outdir, "polioudakis_meta_logreg_summary.csv")
        self.poli_2x2 = os.path.join(self.poli_outdir, "polioudakis_meta_logreg_2x2.csv")
        self.poli_png = os.path.join(out_dir, "polioudakis_bubbleplot.png")
        self.poli_pdf = os.path.join(out_dir, "polioudakis_bubbleplot.pdf")

        # Panel B
        self.loo = self._in(LOO_FILE)
        self.mgi = self._in(MGI_HOMOLOGY_FILE)
        self.loo_outdir = os.path.join(out_dir, "loo_logreg")
        self.loo_summary = os.path.join(self.loo_outdir, "loo_all_pairs_logreg_summary.tsv")
        self.loo_master_with_sets = os.path.join(self.loo_outdir, "master_with_loo_sets.csv")
        self.loo_png = os.path.join(out_dir, "loo_bubbleplot.png")
        self.loo_pdf = os.path.join(out_dir, "loo_bubbleplot.pdf")

    def _in(self, name: str) -> str:
        return name if os.path.isabs(name) else os.path.join(self.data_dir, name)


# ============================================================
# SHARED HELPERS
# ============================================================

def norm_ensg(x) -> str:
    if pd.isna(x):
        return ""
    x = str(x).strip()
    return x.split(".")[0] if x else ""


def clean_symbol(x) -> str:
    if pd.isna(x):
        return ""
    return str(x).strip().upper()


def clean_gene_symbol(x):
    if pd.isna(x):
        return np.nan
    s = str(x).strip()
    return s if s else np.nan


def safe_numeric(series):
    return pd.to_numeric(series, errors="coerce")


def safe_neglog10_p(series, min_p=1e-300):
    s = safe_numeric(series).clip(lower=min_p)
    return -np.log10(s)


def safe_logit_fit(X: pd.DataFrame, y: pd.Series):
    X = X.copy()
    y = safe_numeric(y)

    keep = y.notna()
    for c in X.columns:
        X[c] = safe_numeric(X[c])
        keep &= X[c].notna()

    X = X.loc[keep].astype(float)
    y = y.loc[keep].astype(float)

    if X.empty or y.empty:
        return None

    X = sm.add_constant(X, has_constant="add")
    try:
        return sm.Logit(y, X).fit(disp=False)
    except Exception as e:
        print(f"Logit fit failed: {e}")
        return None


def extract_term_stats(model, term: str) -> dict:
    empty = {"beta": np.nan, "OR": np.nan, "p": np.nan,
             "CI_lower": np.nan, "CI_upper": np.nan}

    if model is None or term not in model.params.index:
        return empty

    try:
        beta = float(model.params[term])
        p = float(model.pvalues[term])
        try:
            ci = model.conf_int().loc[term]
            ci_low = float(np.exp(ci.iloc[0]))
            ci_high = float(np.exp(ci.iloc[1]))
        except Exception:
            ci_low = ci_high = np.nan
        return {"beta": beta, "OR": float(np.exp(beta)), "p": p,
                "CI_lower": ci_low, "CI_upper": ci_high}
    except Exception:
        return empty


def assign_bubble_sizes(effect_series, min_size=MIN_BUBBLE_SIZE, max_size=MAX_BUBBLE_SIZE):
    """Bubble size scales with log2(odds ratio), shown only for OR > 1."""
    effect = pd.to_numeric(effect_series, errors="coerce")
    sizes = pd.Series(min_size, index=effect.index, dtype=float)

    enriched = effect.notna() & (effect > 1)
    if enriched.any():
        mag = np.log2(effect.loc[enriched]).clip(lower=0.02, upper=2.0)
        sizes.loc[enriched] = min_size + (mag / 2.0) * (max_size - min_size)

    return sizes


# ============================================================
# PANEL A : POLIOUDAKIS ANALYSIS
# ============================================================

def poli_compute_2x2_table(df: pd.DataFrame, predictor: str) -> dict:
    tmp = df[[CASE_COL, predictor]].copy()
    tmp[CASE_COL] = safe_numeric(tmp[CASE_COL])
    tmp[predictor] = safe_numeric(tmp[predictor])
    tmp = tmp.dropna()
    tmp[CASE_COL] = tmp[CASE_COL].astype(int)
    tmp[predictor] = tmp[predictor].astype(int)

    a = int(((tmp[CASE_COL] == 1) & (tmp[predictor] == 1)).sum())
    b = int(((tmp[CASE_COL] == 0) & (tmp[predictor] == 1)).sum())
    c = int(((tmp[CASE_COL] == 1) & (tmp[predictor] == 0)).sum())
    d = int(((tmp[CASE_COL] == 0) & (tmp[predictor] == 0)).sum())

    return {
        "case_in_set": a, "control_in_set": b,
        "case_not_in_set": c, "control_not_in_set": d,
        "has_zero_cell": int((a == 0) or (b == 0) or (c == 0) or (d == 0)),
    }


def poli_run_logreg_for_predictor(df: pd.DataFrame, predictor: str) -> dict:
    y = df[CASE_COL].astype(float)

    uni = extract_term_stats(safe_logit_fit(df[[predictor]].astype(float), y), predictor)
    adj = extract_term_stats(
        safe_logit_fit(df[[predictor, GC_COL, DIST_COL]].astype(float), y), predictor
    )

    return {
        "univariate_beta": uni["beta"], "univariate_OR": uni["OR"],
        "univariate_p": uni["p"], "univariate_CI_lower": uni["CI_lower"],
        "univariate_CI_upper": uni["CI_upper"],
        "adjusted_beta": adj["beta"], "adjusted_OR": adj["OR"],
        "adjusted_p": adj["p"], "adjusted_CI_lower": adj["CI_lower"],
        "adjusted_CI_upper": adj["CI_upper"],
    }


def poli_run_analysis(paths: Paths) -> pd.DataFrame:
    Path(paths.poli_outdir).mkdir(parents=True, exist_ok=True)

    print("Loading annotated Nakamura promoter table...")
    nak = pd.read_csv(paths.nakamura, low_memory=False)

    gene_col = next((c for c in POLI_GENE_COL_CANDIDATES if c in nak.columns), None)
    ensg_col = next((c for c in POLI_ENSG_COL_CANDIDATES if c in nak.columns), None)

    missing = [c for c in (CASE_COL, GC_COL, DIST_COL) if c not in nak.columns]
    if missing:
        raise ValueError(f"Missing required columns in Nakamura table: {missing}")

    nak[CASE_COL] = safe_numeric(nak[CASE_COL])
    nak[GC_COL] = safe_numeric(nak[GC_COL])
    nak[DIST_COL] = safe_numeric(nak[DIST_COL])

    nak["gene_symbol_for_join"] = nak[gene_col].map(clean_symbol) if gene_col else ""
    nak["ENSG_norm"] = nak[ensg_col].apply(norm_ensg) if ensg_col else ""

    nak = nak.dropna(subset=[CASE_COL, GC_COL, DIST_COL]).copy()

    symbol_universe = set(nak["gene_symbol_for_join"].dropna()) - {""}
    ensg_universe = set(nak["ENSG_norm"].dropna()) - {""}

    print("Annotated Nakamura shape:", nak.shape)
    print("Symbol universe:", len(symbol_universe), "| ENSG universe:", len(ensg_universe))

    print("Loading Polioudakis marker table...")
    poli = pd.read_excel(paths.polio, sheet_name=POLIO_SHEET)

    expected_cols = ["Subcluster", "Ensembl", "Log2_Fold_Change", "Pvalue",
                     "FDR", "Percent_Cluster", "Percent_All"]
    missing = [c for c in expected_cols if c not in poli.columns]
    if missing:
        raise ValueError(f"Missing expected columns in Polioudakis sheet: {missing}")

    poli["ENSG_norm"] = poli["Ensembl"].apply(norm_ensg)
    poli["Specificity"] = poli["Percent_Cluster"] - poli["Percent_All"]
    poli["Family"] = poli["Subcluster"].astype(str).str.split("_").str[0]

    symbol_col_candidates = ["Gene", "gene", "Symbol", "symbol", "GeneSymbol", "gene_symbol"]
    poli_symbol_col = next((c for c in symbol_col_candidates if c in poli.columns), None)
    poli["gene_symbol_for_join"] = (
        poli[poli_symbol_col].map(clean_symbol) if poli_symbol_col else ""
    )

    all_rows, all_2x2_rows = [], []

    for log2fc_min, spec_min in THRESHOLD_GRID:
        print(f"\nThreshold: log2FC >= {log2fc_min}, FDR <= {FDR_MAX}, Specificity >= {spec_min}")

        marker_mask = (
            (poli["Log2_Fold_Change"] >= log2fc_min)
            & (poli["FDR"] <= FDR_MAX)
            & (poli["Specificity"] >= spec_min)
        )
        poli_filt = poli.loc[marker_mask].copy()
        print(f"Filtered Polioudakis markers: {poli_filt.shape[0]} / {poli.shape[0]}")
        if poli_filt.empty:
            continue

        for meta_name, families in META_GROUPS.items():
            mg_df = poli_filt[poli_filt["Family"].isin(families)].copy()

            use_symbol_join = (
                poli_symbol_col is not None
                and len(symbol_universe) > 0
                and (mg_df["gene_symbol_for_join"] != "").any()
            )
            predictor = f"meta_{meta_name}_log2fc{log2fc_min}_spec{spec_min}"

            if use_symbol_join:
                meta_genes_in_universe = (set(mg_df["gene_symbol_for_join"]) - {""}) & symbol_universe
                nak[predictor] = nak["gene_symbol_for_join"].isin(meta_genes_in_universe).astype(int)
                join_type = "symbol"
            else:
                if len(ensg_universe) == 0:
                    raise ValueError(f"No symbol join for {meta_name}, and no ENSG column found.")
                meta_genes_in_universe = (set(mg_df["ENSG_norm"]) - {""}) & ensg_universe
                nak[predictor] = nak["ENSG_norm"].isin(meta_genes_in_universe).astype(int)
                join_type = "ensg"

            n_meta = len(meta_genes_in_universe)
            if n_meta == 0:
                print(f"  {meta_name}: 0 genes in universe -- skipped")
                continue

            logreg_res = poli_run_logreg_for_predictor(nak, predictor)
            table_2x2 = poli_compute_2x2_table(nak, predictor)

            all_rows.append({
                "MetaGroup": meta_name,
                "Families_included": ",".join(sorted(families)),
                "log2FC_min": log2fc_min, "Specificity_min": spec_min, "FDR_max": FDR_MAX,
                "N_meta_markers_filtered": mg_df.shape[0],
                "meta_genes_in_nakamura_universe": n_meta,
                "predictor_name": predictor, "join_type": join_type,
                **logreg_res, **table_2x2,
                "n_variants_in_set": int(nak[predictor].sum()),
                "model_type": "logit",
            })
            all_2x2_rows.append({
                "MetaGroup": meta_name,
                "Families_included": ",".join(sorted(families)),
                "log2FC_min": log2fc_min, "Specificity_min": spec_min, "FDR_max": FDR_MAX,
                "predictor_name": predictor, "join_type": join_type,
                **table_2x2, "n_variants_in_set": int(nak[predictor].sum()),
            })

    if not all_rows:
        raise RuntimeError("No meta-group rows produced.")

    meta_df = pd.DataFrame(all_rows)
    meta_2x2_df = pd.DataFrame(all_2x2_rows)

    # Benjamini-Hochberg FDR within each marker-selection threshold bin.
    meta_df["univariate_FDR"] = 1.0
    meta_df["adjusted_FDR"] = 1.0
    for _, sub in meta_df.groupby(["log2FC_min", "Specificity_min"], group_keys=False):
        _, fdr_uni, _, _ = multipletests(sub["univariate_p"].fillna(1.0).values, method="fdr_bh")
        meta_df.loc[sub.index, "univariate_FDR"] = fdr_uni
        _, fdr_adj, _, _ = multipletests(sub["adjusted_p"].fillna(1.0).values, method="fdr_bh")
        meta_df.loc[sub.index, "adjusted_FDR"] = fdr_adj

    meta_df = meta_df.sort_values(
        by=["adjusted_p", "univariate_p", "MetaGroup"]
    ).reset_index(drop=True)

    meta_df.to_csv(paths.poli_summary, index=False)
    meta_2x2_df.to_csv(paths.poli_2x2, index=False)
    print(f"\nSaved Polioudakis logistic results: {paths.poli_summary}")
    print(f"Saved Polioudakis 2x2 tables: {paths.poli_2x2}")

    show_cols = ["MetaGroup", "meta_genes_in_nakamura_universe", "n_variants_in_set",
                 "adjusted_OR", "adjusted_CI_lower", "adjusted_CI_upper",
                 "adjusted_p", "adjusted_FDR"]
    print("\nPolioudakis results by adjusted_p:")
    print(meta_df[show_cols].to_string(index=False))

    return meta_df


# ============================================================
# PANEL B : LOO ANALYSIS
# ============================================================

def loo_extract_comp_type(set_name: str):
    if pd.isna(set_name):
        return None
    set_name = str(set_name)
    if set_name.endswith("__early_high_late_low"):
        return "early_high_late_low"
    if set_name.endswith("__early_high"):
        return "early_high"
    if set_name.endswith("__late_high"):
        return "late_high"
    return None


def loo_load_loo(paths: Paths):
    print(f"Loading Loo Excel: {paths.loo}")
    xls = pd.ExcelFile(paths.loo)

    chosen_sheet = None
    for sheet in xls.sheet_names:
        tmp = pd.read_excel(xls, sheet_name=sheet, nrows=5)
        cols = [str(c).strip().lower() for c in tmp.columns]
        if "gene" in cols or "genes" in cols or "symbol" in cols:
            chosen_sheet = sheet
            break
    if chosen_sheet is None:
        chosen_sheet = xls.sheet_names[0]

    df = pd.read_excel(xls, sheet_name=chosen_sheet)
    df.columns = [str(c).strip() for c in df.columns]

    gene_candidates = [
        c for c in df.columns
        if str(c).strip().lower() in {"gene", "genes", "symbol", "gene_symbol"}
    ]
    if not gene_candidates:
        raise ValueError(f"Could not find gene column in Loo file. Columns: {list(df.columns)}")

    df = df.rename(columns={gene_candidates[0]: "Gene"})
    df["Gene"] = df["Gene"].map(clean_gene_symbol)
    for c in df.columns:
        if c != "Gene":
            df[c] = safe_numeric(df[c])

    print("Using Loo sheet:", chosen_sheet, "| shape:", df.shape)
    return df


def loo_load_mgi_mapping(paths: Paths):
    print(f"Loading MGI homology: {paths.mgi}")
    mgi = pd.read_csv(paths.mgi, sep="\t", dtype=str)

    class_mouse, class_human = {}, {}
    for _, row in mgi.iterrows():
        cls = row.get("DB Class Key")
        org = row.get("Common Organism Name")
        sym = row.get("Symbol")
        if pd.isna(cls) or pd.isna(org) or pd.isna(sym):
            continue
        cls, org, sym = str(cls).strip(), str(org).strip(), str(sym).strip()
        if not cls or not org or not sym:
            continue
        if "mouse" in org.lower():
            class_mouse.setdefault(cls, set()).add(sym)
        elif "human" in org.lower():
            class_human.setdefault(cls, set()).add(sym.upper())

    mapping = {}
    for cls in set(class_mouse) & set(class_human):
        for mouse_gene in class_mouse[cls]:
            mapping.setdefault(mouse_gene, set()).update(class_human[cls])

    print("Mouse genes in MGI mapping:", len(mapping))
    return mapping


def loo_map_mouse_to_human(mouse_genes, mapping):
    human, unmapped = set(), []
    for gene in mouse_genes:
        gene = clean_gene_symbol(gene)
        if pd.isna(gene):
            continue
        if gene in mapping:
            human.update(mapping[gene])
        else:
            unmapped.append(gene)
    return human, unmapped


def loo_load_master(paths: Paths):
    print(f"Loading Nakamura master table: {paths.nakamura}")
    df = pd.read_csv(paths.nakamura, low_memory=False)

    gene_col = next((c for c in LOO_GENE_COL_CANDIDATES if c in df.columns), None)
    if gene_col is None:
        raise ValueError(f"Could not find gene column in master table. Tried: {LOO_GENE_COL_CANDIDATES}")

    missing = [c for c in (CASE_COL, GC_COL, DIST_COL, gene_col) if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns in master table: {missing}")

    df = df.copy()
    df["gene_symbol_for_join"] = df[gene_col].astype(str).str.strip().str.upper()
    df[CASE_COL] = safe_numeric(df[CASE_COL])
    df[GC_COL] = safe_numeric(df[GC_COL])
    df[DIST_COL] = safe_numeric(df[DIST_COL])
    df = df.dropna(subset=[CASE_COL, GC_COL, DIST_COL]).copy()

    print("Master table after dropping missing covariates:", df.shape)
    return df


def loo_build_sets_for_pair(df, pair_name, early_col, late_col):
    sub = df[["Gene", early_col, late_col]].copy()
    sub = sub.rename(columns={early_col: "early", late_col: "late"})
    sub = sub.dropna(subset=["Gene", "early", "late"]).copy()
    sub["delta_early_minus_late"] = sub["early"] - sub["late"]

    early_high = (
        sub[sub["early"] >= MIN_EARLY].copy()
        .sort_values(["early", "delta_early_minus_late"], ascending=[False, False])
    )
    late_high = (
        sub[sub["late"] >= MIN_LATE].copy()
        .sort_values(["late", "delta_early_minus_late"], ascending=[False, True])
    )
    early_high_late_low = (
        sub[(sub["early"] >= FILTERED_MIN_EARLY)
            & (sub["late"] < FILTERED_MAX_LATE)
            & (sub["early"] > sub["late"])].copy()
        .sort_values("delta_early_minus_late", ascending=False)
    )

    return {
        f"{pair_name}__early_high": early_high,
        f"{pair_name}__late_high": late_high,
        f"{pair_name}__early_high_late_low": early_high_late_low,
    }


def loo_run_logreg_for_predictor(df, predictor):
    y = df[CASE_COL].astype(float)
    uni = extract_term_stats(safe_logit_fit(df[[predictor]].astype(float), y), predictor)
    adj = extract_term_stats(
        safe_logit_fit(df[[predictor, GC_COL, DIST_COL]].astype(float), y), predictor
    )
    return {
        "set_name": predictor,
        "univariate_beta": uni["beta"], "univariate_OR": uni["OR"],
        "univariate_p": uni["p"], "univariate_CI_lower": uni["CI_lower"],
        "univariate_CI_upper": uni["CI_upper"],
        "adjusted_beta": adj["beta"], "adjusted_OR": adj["OR"],
        "adjusted_p": adj["p"], "adjusted_CI_lower": adj["CI_lower"],
        "adjusted_CI_upper": adj["CI_upper"],
    }


def loo_run_analysis(paths: Paths) -> pd.DataFrame:
    Path(paths.loo_outdir).mkdir(parents=True, exist_ok=True)

    loo_df = loo_load_loo(paths)
    mapping = loo_load_mgi_mapping(paths)
    master_df = loo_load_master(paths)

    all_sets, all_results = {}, []

    for pair_name, pair in PAIR_MAP.items():
        early_col, late_col = pair["early"], pair["late"]
        if early_col not in loo_df.columns or late_col not in loo_df.columns:
            print(f"Skipping {pair_name}: missing columns {early_col} / {late_col}")
            continue

        print("\n==============================")
        print(f"Processing pair: {pair_name}\n  early = {early_col}\n  late  = {late_col}")
        print("==============================")

        set_dict = loo_build_sets_for_pair(loo_df, pair_name, early_col, late_col)
        pair_dir = Path(paths.loo_outdir) / pair_name
        pair_dir.mkdir(parents=True, exist_ok=True)

        for set_name, set_df in set_dict.items():
            set_df.to_csv(pair_dir / f"{set_name}.tsv", sep="\t", index=False)
            mouse_genes = set_df["Gene"].astype(str).tolist()
            pd.Series(mouse_genes).to_csv(pair_dir / f"{set_name}_mouse_genes.txt", index=False, header=False)

            human_genes, unmapped = loo_map_mouse_to_human(mouse_genes, mapping)
            pd.Series(sorted(human_genes)).to_csv(pair_dir / f"{set_name}_human_genes.txt", index=False, header=False)
            pd.Series(sorted(unmapped)).to_csv(pair_dir / f"{set_name}_unmapped_mouse_genes.txt", index=False, header=False)

            all_sets[set_name] = sorted(set(human_genes))
            print(f"{set_name}: mouse={len(mouse_genes)}, human={len(human_genes)}, unmapped={len(unmapped)}")

    annot_df = master_df.copy()
    for set_name, human_genes in all_sets.items():
        gene_set = {str(g).strip().upper() for g in human_genes if str(g).strip()}
        annot_df[set_name] = annot_df["gene_symbol_for_join"].isin(gene_set).astype(int)

    annot_df.to_csv(paths.loo_master_with_sets, index=False)
    print(f"Saved annotated master table: {paths.loo_master_with_sets}")

    for set_name, human_genes in all_sets.items():
        res = loo_run_logreg_for_predictor(annot_df, set_name)
        res["pair_name"] = set_name.split("__")[0]
        res["comp_type"] = loo_extract_comp_type(set_name)
        res["human_gene_set_size"] = len(human_genes)
        res["n_variants_in_set"] = int(annot_df[set_name].sum())
        all_results.append(res)

    summary = pd.DataFrame(all_results)
    # Benjamini-Hochberg FDR within the Loo family only (kept separate from Panel A).
    summary["univariate_FDR"] = multipletests(
        summary["univariate_p"].fillna(1.0).values, method="fdr_bh"
    )[1]
    summary["adjusted_FDR"] = multipletests(
        summary["adjusted_p"].fillna(1.0).values, method="fdr_bh"
    )[1]
    summary = summary.sort_values(["adjusted_p", "pair_name", "comp_type"]).reset_index(drop=True)
    summary.to_csv(paths.loo_summary, sep="\t", index=False)
    print(f"Saved Loo summary: {paths.loo_summary}")

    show_cols = ["pair_name", "comp_type", "n_variants_in_set", "human_gene_set_size",
                 "univariate_OR", "univariate_p", "univariate_FDR",
                 "adjusted_OR", "adjusted_p", "adjusted_FDR"]
    print("\nTop Loo results by adjusted_p:")
    print(summary[show_cols].head(30).to_string(index=False))

    return summary


# ============================================================
# FIGURES
# ============================================================

def _prep_poli_plot_df(summary_path):
    df = pd.read_csv(summary_path)
    required = ["MetaGroup", "adjusted_OR", "adjusted_p"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required Polioudakis plotting columns: {missing}")

    df["cell_type"] = (
        df["MetaGroup"].astype(str).str.strip()
        .map(lambda m: META_DISPLAY.get(m, m))
    )
    df["OR"] = safe_numeric(df["adjusted_OR"])
    df["p"] = safe_numeric(df["adjusted_p"])
    df["logP"] = safe_neglog10_p(df["p"])
    df = df.dropna(subset=["cell_type", "OR", "p"]).copy()
    df = df.sort_values("OR", ascending=False).reset_index(drop=True)
    df["x"] = 0
    df["y"] = range(len(df))
    df["size"] = assign_bubble_sizes(df["OR"])
    return df


def _prep_loo_plot_df(summary_path):
    df = pd.read_csv(summary_path, sep="\t")
    required = ["pair_name", "comp_type", "adjusted_OR", "adjusted_p"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required Loo plotting columns: {missing}")

    df["pair"] = df["pair_name"].astype(str)
    df["effect_size"] = safe_numeric(df["adjusted_OR"])
    df["p"] = safe_numeric(df["adjusted_p"])
    df["logP"] = safe_neglog10_p(df["p"])
    df = df.dropna(subset=["pair", "comp_type", "effect_size", "logP"]).copy()
    if df.empty:
        raise ValueError("No valid Loo rows left for plotting.")

    x_labels = [x for x in COMP_ORDER if x in set(df["comp_type"])]
    y_labels = [p for p in PAIR_MAP.keys() if p in set(df["pair"])]
    x_map = {lab: i for i, lab in enumerate(x_labels)}
    y_map = {lab: i for i, lab in enumerate(y_labels)}
    df["x"] = df["comp_type"].map(x_map)
    df["y"] = df["pair"].map(y_map)
    df = df.dropna(subset=["x", "y"]).copy()
    df["size"] = assign_bubble_sizes(df["effect_size"])
    return df, x_labels, y_labels


def make_poli_figure(paths: Paths):
    """Draw the Polioudakis (human, mid-gestation) panel as a standalone figure."""
    Path(paths.out_dir).mkdir(parents=True, exist_ok=True)
    df = _prep_poli_plot_df(paths.poli_summary)

    fig_h = max(6, 0.4 * len(df))
    fig, ax = plt.subplots(figsize=(6, fig_h))

    sc = ax.scatter(
        df["x"], df["y"], s=df["size"], c=df["logP"],
        cmap=COLORMAP, vmin=COLOR_VMIN, vmax=COLOR_VMAX,
        edgecolors="black", linewidths=0.5, alpha=0.95,
    )

    ax.set_yticks(df["y"])
    ax.set_yticklabels(df["cell_type"])
    ax.set_xticks([0])
    ax.set_xticklabels(["Mid-gestation"])
    ax.set_xlim(-0.5, 0.5)
    ax.invert_yaxis()
    ax.grid(True, linestyle=":", alpha=0.3)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    cbar = plt.colorbar(sc, ax=ax)
    cbar.set_label(COLORBAR_LABEL)
    cbar.set_ticks(COLOR_TICKS)

    plt.tight_layout()
    fig.savefig(paths.poli_png, dpi=300)
    fig.savefig(paths.poli_pdf)
    plt.close(fig)

    print("\nSaved Polioudakis figure:")
    print(paths.poli_png)
    print(paths.poli_pdf)


def make_loo_figure(paths: Paths):
    """Draw the Loo (mouse) panel as a standalone figure."""
    Path(paths.out_dir).mkdir(parents=True, exist_ok=True)
    df, x_labels, y_labels = _prep_loo_plot_df(paths.loo_summary)

    fig_w = 8
    fig_h = max(6, len(y_labels) * 0.45)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    fig.subplots_adjust(right=0.85)

    sc = ax.scatter(
        df["x"], df["y"], s=df["size"], c=df["logP"],
        cmap=COLORMAP, vmin=COLOR_VMIN, vmax=COLOR_VMAX,
        edgecolors="black", linewidths=0.6, alpha=0.95,
    )

    ax.set_xticks(range(len(x_labels)))
    ax.set_xticklabels([COMP_LABELS[x] for x in x_labels], rotation=45, ha="right")
    ax.set_yticks(range(len(y_labels)))
    ax.set_yticklabels(y_labels)
    ax.invert_yaxis()
    ax.grid(True, linestyle=":", alpha=0.3)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    cbar = plt.colorbar(sc, ax=ax)
    cbar.set_label(COLORBAR_LABEL)
    cbar.set_ticks(COLOR_TICKS)

    plt.tight_layout()
    fig.savefig(paths.loo_png, dpi=300)
    fig.savefig(paths.loo_pdf)
    plt.close(fig)

    print("\nSaved Loo figure:")
    print(paths.loo_png)
    print(paths.loo_pdf)


# ============================================================
# MAIN
# ============================================================

def parse_args():
    p = argparse.ArgumentParser(
        description="Cross-dataset enrichment of ASD promoter de novo variants "
                    "(Polioudakis + Loo)."
    )
    p.add_argument("--data-dir", default=DATA_DIR,
                   help=f"Directory containing input files (default: {DATA_DIR}/)")
    p.add_argument("--out-dir", default=OUT_DIR,
                   help=f"Directory for results and figures (default: {OUT_DIR}/)")
    p.add_argument("--no-analysis", action="store_true",
                   help="Skip regressions; re-plot from existing summary tables.")
    p.add_argument("--no-plot", action="store_true",
                   help="Run analysis only; skip figures.")
    return p.parse_args()


def main():
    args = parse_args()
    paths = Paths(args.data_dir, args.out_dir)

    if not args.no_analysis:
        print("\n########## PANEL A : POLIOUDAKIS ##########")
        poli_run_analysis(paths)
        print("\n########## PANEL B : LOO ##########")
        loo_run_analysis(paths)

    if not args.no_plot:
        print("\n########## FIGURES ##########")
        make_poli_figure(paths)
        make_loo_figure(paths)


if __name__ == "__main__":
    main()
