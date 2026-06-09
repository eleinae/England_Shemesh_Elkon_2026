#!/usr/bin/env python3
"""
Disease gene trajectory enrichment.

Covariate-adjusted logistic regression testing whether disease-associated gene
sets are enriched in cell-type developmental trajectory gene sets from the human
prefrontal cortex (Herring et al. 2022). Runs six disease gene sets: brain
malformations (Invitae panel), Parkinson's (Gene4PD), Alzheimer's (NIAGADS/ADSP),
schizophrenia (Trubetskoy et al. 2022), congenital heart defects (Richter et al.
2020), and cancer (OncoKB).

Model per trajectory x kinetic-trend gene set:
    disease_gene ~ in_cluster + log10(CDS_length) + CDS_GC_content

Inputs live in ../data/; results and bubble plots are written to ../results/.
Generates Figure S3 and Supplementary Table S6.
"""

import os
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests


SCRIPT_DIR = Path(__file__).resolve().parent
DATA_DIR = SCRIPT_DIR.parent / "data"
RESULTS_DIR = SCRIPT_DIR.parent / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

HERRING_CSV = DATA_DIR / "consolidated_clusters.csv"
GENE_ANNOT_CSV = DATA_DIR / "gencode_v46_gene_length_gc_annotations.csv"

GENE_COL = "gene_name"
CLUSTER_COL = "tissue_trajectory"
TREND_COL = "gene_trend"
LEN_COL = "merged_cds_length"
GC_COL = "gene_gc_cds"

MIN_CLUSTER_GENES = 5


# Brain malformation gene list (Invitae Brain Malformations Panel, accessed May 2026)
BRAIN_MALFORMATION_GENES = [
    "ACTB", "ACTG1", "ADGRG1", "ADNP", "AHDC1", "AKT3", "AMPD2",
    "APC2", "ARFGEF2", "ARID1A", "ARID1B", "ARX", "ASNS", "ASPM",
    "ATP6V0A2", "B3GALNT2", "B4GAT1", "BMP4", "C19ORF12", "CASK",
    "CCM2", "CCND2", "CDK13", "CDK5", "CDON", "CHMP1A", "CIT",
    "CNOT1", "CNOT3", "COASY", "COL18A1", "COL3A1", "COL4A1",
    "COL4A2", "CP", "CRADD", "CRPPA", "CUL4B", "DAG1", "DCHS1",
    "DCX", "DIAPH1", "DISP1", "DLL1", "DMXL2", "DPF2", "DYNC1H1",
    "EIF2AK2", "EMC1", "EML1", "ERMARD", "EXOSC3", "FA2H", "FAT4",
    "FGFR1", "FIG4", "FKRP", "FKTN", "FLNA", "FOXA2", "FTL",
    "GAS1", "GLI2", "GMPPB", "GPSM2", "GRIN2B", "HIVEP2", "IER3IP1",
    "IQSEC2", "KATNB1", "KCNMA1", "KIF11", "KIF2A", "KIF7", "KIFBP",
    "KMT2E", "KRIT1", "L1CAM", "LAMA1", "LAMB1", "LAMC3", "LARGE1",
    "LRP2", "MACF1", "MED12", "MED17", "MFSD2A", "MRE11", "NDE1",
    "NEDD4L", "NPRL3", "OCLN", "OPHN1", "PAFAH1B1", "PANK2",
    "PDCD10", "PHGDH", "PIK3R2", "PLA2G6", "PNKP", "POMGNT1",
    "POMGNT2", "POMK", "POMT1", "POMT2", "PPP1R12A", "PTCH1",
    "RAB11B", "RAB18", "RAB3GAP1", "RAB3GAP2", "RAD21", "RARS2",
    "RBM10", "RELN", "RERE", "RTTN", "RXYLT1", "SEPSECS", "SHH",
    "SIN3A", "SIX3", "SLC25A19", "SMARCA4", "SMARCB1", "SMARCE1",
    "SMC1A", "SNAP29", "SON", "SOX2", "SRD5A3", "STAG2", "STAMBP",
    "STIL", "TBC1D20", "TGIF1", "TMTC3", "TOE1", "TRRAP", "TSEN2",
    "TSEN34", "TSEN54", "TUBA1A", "TUBA8", "TUBB2A", "TUBB2B",
    "TUBB3", "TUBB4A", "TUBG1", "TUBGCP6", "UBE3B", "USP7", "USP9X",
    "VLDLR", "VPS13A", "VRK1", "WDR45", "WDR62", "YWHAE", "ZBTB18",
    "ZBTB20", "ZIC2", "ZMIZ1",
]


DISEASE_CONFIGS = [
    {
        "name": "Brain_Malformations",
        "genes": BRAIN_MALFORMATION_GENES,
    },
    {
        "name": "Parkinsons",
        "gene_file": DATA_DIR / "rare_genes_gene4pd.txt",
        "gene_col": "official gene symbol",
        "sep": "\t",
        "encoding": "latin1",
    },
    {
        "name": "Alzheimers",
        "gene_file": DATA_DIR / "alzheimers_larger_list.xlsx",
        "gene_col": "gene",
    },
    {
        "name": "Schizophrenia",
        "gene_file": DATA_DIR / "schizophrenia_curr_rec_table1.csv",
        "gene_col": "Gene symbol",
    },
    {
        "name": "Congenital_Heart_Defects",
        "gene_file": DATA_DIR / "human_chd_genes.csv",
        "gene_col": "gene-symbol",
    },
    {
        "name": "Cancer_OncoKB",
        "gene_file": DATA_DIR / "ONCO_KB_cancerGeneList.tsv",
        "gene_col": "Hugo Symbol",
        "sep": "\t",
    },
]


META_TRENDS = {
    "G10": "down_1", "G11": "down_2", "G12": "down_3", "G13": "down_4",
    "G14": "down_5", "G8": "trans_down_1", "G9": "trans_down_2",
    "G7": "trans_up_1", "G6": "trans_up_2", "G5": "trans_up_3",
    "G4": "up_1", "G3": "up_2", "G2": "up_3", "G1": "up_4",
}

GENE_TREND_ORDER = list(META_TRENDS.values())

TREND_GROUP_COLORS = {
    "Down": "#7F95B6",
    "Trans down": "#BFD0E8",
    "Trans up": "#E9B4A6",
    "Up": "#E7C77E",
}


def clean_gene(x):
    if pd.isna(x):
        return ""
    return str(x).strip().upper().replace(" ", "")


def safe_name(x):
    return "".join(c if c.isalnum() or c in "._-" else "_" for c in str(x))


def safe_numeric(s):
    return pd.to_numeric(s, errors="coerce")


def bh_fdr(pvals):
    pvals = pd.Series(pd.to_numeric(pvals, errors="coerce"))
    out = pd.Series(np.nan, index=pvals.index, dtype=float)
    mask = pvals.notna()
    if mask.sum() > 0:
        out.loc[mask] = multipletests(pvals.loc[mask], method="fdr_bh")[1]
    return out.values


def safe_neglog10_p(series, min_p=1e-300):
    return -np.log10(safe_numeric(series).clip(lower=min_p))


def safe_exp(x):
    if pd.isna(x):
        return np.nan
    if x > 700:
        return np.inf
    if x < -700:
        return 0.0
    return float(np.exp(x))


def trend_group(trend_label):
    t = str(trend_label)
    if t.startswith("down_"):
        return "Down"
    if t.startswith("trans_down_"):
        return "Trans down"
    if t.startswith("trans_up_"):
        return "Trans up"
    if t.startswith("up_"):
        return "Up"
    return "Other"


def clean_trajectory_label(label):
    return str(label).strip().split(" ", 1)[-1].replace("_", " ")


def assign_bubble_sizes(effect_series, min_size=20, max_size=250):
    effect = pd.to_numeric(effect_series, errors="coerce")
    sizes = pd.Series(min_size, index=effect.index, dtype=float)
    enriched = effect.notna() & (effect > 1)
    if enriched.any():
        mag = np.log2(effect.loc[enriched]).clip(lower=0.02, upper=1.5)
        sizes.loc[enriched] = min_size + (mag / 1.5) * (max_size - min_size)
    return sizes


def read_table_auto(path, sep=None, encoding="utf-8"):
    path = str(path)
    lower = path.lower()
    if lower.endswith(".xlsx") or lower.endswith(".xls"):
        return pd.read_excel(path)
    try:
        if sep is not None:
            return pd.read_csv(path, sep=sep, low_memory=False, encoding=encoding)
        if lower.endswith(".txt") or lower.endswith(".tsv"):
            return pd.read_csv(path, sep="\t", low_memory=False, encoding=encoding)
        return pd.read_csv(path, low_memory=False, encoding=encoding)
    except UnicodeDecodeError:
        if sep is not None:
            return pd.read_csv(path, sep=sep, low_memory=False, encoding="latin1")
        if lower.endswith(".txt") or lower.endswith(".tsv"):
            return pd.read_csv(path, sep="\t", low_memory=False, encoding="latin1")
        return pd.read_csv(path, low_memory=False, encoding="latin1")


def load_gene_list(config):
    if "genes" in config:
        genes = {clean_gene(g) for g in config["genes"]}
        genes -= {"", "NAN", "NONE"}
        print("  %s: %d genes (hardcoded)" % (config["name"], len(genes)))
        return genes

    path = config["gene_file"]
    if not os.path.exists(path):
        raise FileNotFoundError("Gene list file not found: %s" % path)

    df = read_table_auto(path, sep=config.get("sep"), encoding=config.get("encoding", "utf-8"))
    df.columns = [str(c).strip() for c in df.columns]

    gene_col = config.get("gene_col")
    lower_map = {c.lower(): c for c in df.columns}

    if gene_col and gene_col not in df.columns:
        gene_col = lower_map.get(gene_col.lower())

    if not gene_col or gene_col not in df.columns:
        candidates = ["gene", "genes", "gene_name", "gene-symbol", "gene symbol",
                      "official gene symbol", "symbol", "hgnc_symbol", "Hugo Symbol",
                      "Approved Symbol", "name"]
        gene_col = next((c for c in candidates if c in df.columns or c.lower() in lower_map), None)
        if gene_col and gene_col not in df.columns:
            gene_col = lower_map[gene_col.lower()]
        if not gene_col:
            gene_col = df.columns[0]
            print("  Warning: using first column for %s: '%s'" % (config["name"], gene_col))

    genes = {clean_gene(g) for g in df[gene_col]}
    genes -= {"", "NAN", "NONE"}
    print("  %s: %d genes (from '%s')" % (config["name"], len(genes), gene_col))
    return genes


def load_gene_annotations(path):
    annot = pd.read_csv(path, low_memory=False)
    required = ["gene_name", LEN_COL, GC_COL]
    missing = [c for c in required if c not in annot.columns]
    if missing:
        raise ValueError("Missing annotation columns: %s" % missing)
    annot = annot.copy()
    annot["gene_name"] = annot["gene_name"].map(clean_gene)
    annot[LEN_COL] = safe_numeric(annot[LEN_COL])
    annot[GC_COL] = safe_numeric(annot[GC_COL])
    annot = annot.dropna(subset=[LEN_COL, GC_COL])
    annot = annot[annot["gene_name"] != ""]
    annot = annot.sort_values("gene_name").drop_duplicates("gene_name", keep="first")
    annot["log10_cds_length"] = np.log10(annot[LEN_COL].clip(lower=1))
    return annot[["gene_name", LEN_COL, GC_COL, "log10_cds_length"]]


def load_herring(path):
    h = pd.read_csv(path, low_memory=False)
    for col in [GENE_COL, CLUSTER_COL, TREND_COL]:
        if col not in h.columns:
            raise ValueError("Column '%s' not found in Herring file." % col)
    h = h[[GENE_COL, CLUSTER_COL, TREND_COL]].copy()
    h.columns = ["gene_name", "cluster", "gene_trend"]
    h["gene_name"] = h["gene_name"].map(clean_gene)
    h["cluster"] = h["cluster"].astype(str).str.strip()
    h["gene_trend"] = h["gene_trend"].astype(str).str.strip()
    h = h[
        (h["gene_name"] != "") &
        (h["cluster"] != "") &
        (h["gene_trend"].isin(META_TRENDS))
    ].copy()
    h["gene_trend_label"] = h["gene_trend"].map(META_TRENDS)
    return h


def safe_logit_fit(X, y):
    X = X.copy()
    y = pd.to_numeric(y, errors="coerce")
    keep = y.notna()
    for c in X.columns:
        X[c] = pd.to_numeric(X[c], errors="coerce")
        keep &= X[c].notna()
    X, y = X.loc[keep].astype(float), y.loc[keep].astype(float)
    if X.empty or y.empty or y.nunique() < 2:
        return None
    variable_cols = [c for c in X.columns if X[c].nunique() > 1]
    if not variable_cols:
        return None
    X = sm.add_constant(X[variable_cols], has_constant="add")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            return sm.Logit(y, X).fit(disp=False, maxiter=200)
    except Exception as e:
        print("  Logit failed: %s" % e)
        return None


def extract_logit_term(model, term):
    empty = {"beta": np.nan, "OR": np.nan, "p": np.nan,
             "CI_lower": np.nan, "CI_upper": np.nan}
    if model is None or term not in model.params.index:
        return empty
    beta = float(model.params[term])
    p = float(model.pvalues[term])
    try:
        ci = model.conf_int().loc[term]
        ci_low, ci_high = safe_exp(float(ci.iloc[0])), safe_exp(float(ci.iloc[1]))
    except Exception:
        ci_low, ci_high = np.nan, np.nan
    return {"beta": beta, "OR": safe_exp(beta), "p": p,
            "CI_lower": ci_low, "CI_upper": ci_high}


def run_disease_enrichment(disease_name, disease_genes, herring_df, gene_universe_df):
    universe_genes = set(gene_universe_df["gene_name"])
    disease_in_univ = disease_genes & universe_genes

    print("  Universe:          %d" % len(universe_genes))
    print("  Disease genes in universe: %d" % len(disease_in_univ))

    rows = []
    for (cluster, gene_trend), sub in herring_df.groupby(["cluster", "gene_trend"]):
        trend_label = META_TRENDS[gene_trend]
        cluster_genes = set(sub["gene_name"]) & universe_genes
        if len(cluster_genes) < MIN_CLUSTER_GENES:
            continue

        work = gene_universe_df.copy()
        work["disease_gene"] = work["gene_name"].isin(disease_in_univ).astype(int)
        work["in_cluster"] = work["gene_name"].isin(cluster_genes).astype(int)

        model = safe_logit_fit(
            work[["in_cluster", "log10_cds_length", GC_COL]],
            work["disease_gene"],
        )
        stats = extract_logit_term(model, "in_cluster")

        rows.append({
            "disease": disease_name,
            "cluster": cluster,
            "gene_trend": gene_trend,
            "gene_trend_label": trend_label,
            "M_universe_genes": len(universe_genes),
            "n_disease_genes_in_universe": len(disease_in_univ),
            "K_cluster_genes": len(cluster_genes),
            "x_overlap": len(cluster_genes & disease_in_univ),
            "adjusted_logit_beta": stats["beta"],
            "adjusted_logit_OR": stats["OR"],
            "adjusted_logit_p": stats["p"],
            "adjusted_logit_CI_lower": stats["CI_lower"],
            "adjusted_logit_CI_upper": stats["CI_upper"],
        })

    res = pd.DataFrame(rows)
    if not res.empty:
        res["adjusted_logit_FDR"] = bh_fdr(res["adjusted_logit_p"])
        res["neglog10_raw_p"] = safe_neglog10_p(res["adjusted_logit_p"])
        res["neglog10_FDR"] = safe_neglog10_p(res["adjusted_logit_FDR"])
        res = res.sort_values("adjusted_logit_p").reset_index(drop=True)
    return res


def add_trend_color_bar(ax, x_labels):
    trans = ax.get_xaxis_transform()
    for i, lab in enumerate(x_labels):
        color = TREND_GROUP_COLORS.get(trend_group(lab), "lightgray")
        ax.add_patch(plt.Rectangle(
            (i - 0.5, -0.30), 1.0, 0.035,
            transform=trans, color=color, lw=0, clip_on=False, zorder=5,
        ))


def add_group_separators(ax, x_labels):
    groups = [trend_group(x) for x in x_labels]
    for i in range(len(groups) - 1):
        if groups[i] != groups[i + 1]:
            ax.axvline(i + 0.5, color="lightgray", linewidth=1.1)


def make_bubbleplot(results_df, disease_name, p_metric="fdr"):
    df = results_df.copy()
    df["effect_size"] = safe_numeric(df["adjusted_logit_OR"])

    if p_metric.lower() == "fdr":
        df["logP"] = safe_numeric(df["neglog10_FDR"])
        color_label = "-log10(FDR)"
        suffix = "FDR"
    else:
        df["logP"] = safe_numeric(df["neglog10_raw_p"])
        color_label = "-log10(raw p)"
        suffix = "rawP"

    df = df.dropna(subset=["cluster", "gene_trend_label", "logP"]).copy()
    if df.empty:
        print("  Skipping empty plot for %s" % disease_name)
        return

    x_labels = [x for x in GENE_TREND_ORDER if x in set(df["gene_trend_label"])]
    y_labels = sorted(df["cluster"].dropna().unique())
    x_map = {lab: i for i, lab in enumerate(x_labels)}
    y_map = {lab: i for i, lab in enumerate(y_labels)}

    df["x"] = df["gene_trend_label"].map(x_map)
    df["y"] = df["cluster"].map(y_map)
    df["bubble_size"] = assign_bubble_sizes(df["effect_size"])

    fig, ax = plt.subplots(figsize=(max(13, len(x_labels) * 0.9), max(7, len(y_labels) * 0.5)))
    sc = ax.scatter(df["x"], df["y"], s=df["bubble_size"], c=df["logP"],
                    cmap="coolwarm", vmin=0, vmax=3.5,
                    edgecolors="#222222", linewidths=0.45, alpha=0.95)

    ax.set_xlim(-0.6, len(x_labels) - 0.4)
    ax.set_xticks(range(len(x_labels)))
    ax.set_xticklabels(x_labels, rotation=45, ha="right")
    ax.set_yticks(range(len(y_labels)))
    ax.set_yticklabels([clean_trajectory_label(y) for y in y_labels])
    ax.set_xlabel("Gene Trend", labelpad=42)
    ax.set_ylabel("Cell-type Trajectory")
    ax.invert_yaxis()
    ax.grid(True, linestyle=":", alpha=0.3)
    ax.set_axisbelow(True)
    add_group_separators(ax, x_labels)
    add_trend_color_bar(ax, x_labels)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.subplots_adjust(right=0.76, bottom=0.34)
    cbar_ax = fig.add_axes([0.82, 0.18, 0.025, 0.68])
    cbar = fig.colorbar(sc, cax=cbar_ax)
    cbar.set_label(color_label)

    out_png = RESULTS_DIR / ("%s_disease_enrichment_%s.png" % (safe_name(disease_name), suffix))
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("  Saved: %s" % out_png.name)


def run_one_disease(config, herring_df, gene_universe_df):
    disease_name = config["name"]
    print("\n" + "=" * 70 + "\n" + disease_name + "\n" + "=" * 70)

    disease_genes = load_gene_list(config)
    res = run_disease_enrichment(disease_name, disease_genes, herring_df, gene_universe_df)

    if res.empty:
        print("  No results for %s." % disease_name)
        return

    out_csv = RESULTS_DIR / ("%s_disease_enrichment_results.csv" % safe_name(disease_name))
    res.to_csv(out_csv, index=False)
    print("  Saved: %s (%d combinations)" % (out_csv.name, len(res)))

    print("\n  Top 10 results:")
    print(res[["cluster", "gene_trend_label", "K_cluster_genes", "x_overlap",
               "adjusted_logit_OR", "adjusted_logit_p", "adjusted_logit_FDR"]].head(10).to_string(index=False))

    make_bubbleplot(res, disease_name, p_metric="fdr")


def main():
    print("Disease gene trajectory enrichment")
    print("Data dir:    %s" % DATA_DIR)
    print("Results dir: %s\n" % RESULTS_DIR)

    print("Loading gene annotations...")
    annot = load_gene_annotations(GENE_ANNOT_CSV)
    print("  Annotation genes: %d" % len(annot))

    print("\nLoading Herring developmental trajectories...")
    herring = load_herring(HERRING_CSV)
    print("  Herring rows: %d  |  unique genes: %d" % (len(herring), herring["gene_name"].nunique()))

    common_genes = set(herring["gene_name"]) & set(annot["gene_name"])
    gene_universe = annot[annot["gene_name"].isin(common_genes)].copy()
    herring = herring[herring["gene_name"].isin(common_genes)].copy()
    print("  Shared gene universe: %d" % len(gene_universe))

    for config in DISEASE_CONFIGS:
        try:
            run_one_disease(config, herring, gene_universe)
        except Exception as e:
            print("\n  ERROR - %s: %s" % (config["name"], e))

    print("\nDone.")


if __name__ == "__main__":
    main()
