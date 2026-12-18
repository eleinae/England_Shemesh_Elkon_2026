#!/usr/bin/env python3
"""Figure S4. Track the 18 primary associations across expression definitions."""

from __future__ import annotations

import os
from pathlib import Path
import warnings
from typing import Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.api as sm
from coding_fdr import adjust


SCRIPT_DIR = Path(__file__).resolve().parent
DATA_DIR = SCRIPT_DIR.parent / "data"
BASE_DIR = str(SCRIPT_DIR.parent)

HERRING_CSV = str(DATA_DIR / "consolidated_clusters.csv")
GENE_ANNOT_CSV = str(DATA_DIR / "gencode_v46_gene_length_gc_annotations.csv")

OUTDIR = str(SCRIPT_DIR.parent / "results" / "submission" / "figS4_tableS5_expression_definition_sensitivity")
Path(OUTDIR).mkdir(parents=True, exist_ok=True)

GENE_COL = "gene_name"
CLUSTER_COL = "tissue_trajectory"
TREND_COL = "gene_trend"

LEN_COL = "merged_cds_length"
GC_COL = "gene_gc_cds"

MIN_CLUSTER_GENES = 5


GENE_LISTS_CSV = str(DATA_DIR / "asd_gene_sets_by_expression_definition_ALL_18.csv")
PRIMARY_DEFINITION = "strict_TPM0.3_cutoff35"
GROUP_LABEL = {"broad": "broad", "narrow": "nonubiquitous"}


META_TRENDS = {
    "G10": "down_1",
    "G11": "down_2",
    "G12": "down_3",
    "G13": "down_4",
    "G14": "down_5",
    "G8": "trans_down_1",
    "G9": "trans_down_2",
    "G7": "trans_up_1",
    "G6": "trans_up_2",
    "G5": "trans_up_3",
    "G4": "up_1",
    "G3": "up_2",
    "G2": "up_3",
    "G1": "up_4",
}

GENE_TREND_ORDER = list(META_TRENDS.values())

TREND_GROUP_COLORS = {
    "Down": "#7F95B6",
    "Trans down": "#BFD0E8",
    "Trans up": "#E9B4A6",
    "Up": "#E7C77E",
}


def clean_gene(x) -> str:
    if pd.isna(x):
        return ""
    return str(x).strip().upper().replace(" ", "")


def safe_name(x: str) -> str:
    return "".join(c if c.isalnum() or c in "._-" else "_" for c in str(x))


def safe_numeric(s):
    return pd.to_numeric(s, errors="coerce")


def safe_neglog10_p(series, min_p=1e-300):
    s = safe_numeric(series).clip(lower=min_p)
    return -np.log10(s)


def safe_exp(x):
    if pd.isna(x):
        return np.nan
    if x > 700:
        return np.inf
    if x < -700:
        return 0.0
    return float(np.exp(x))


def trend_group(trend_label: str) -> str:
    trend_label = str(trend_label)

    if trend_label.startswith("down_"):
        return "Down"
    if trend_label.startswith("trans_down_"):
        return "Trans down"
    if trend_label.startswith("trans_up_"):
        return "Trans up"
    if trend_label.startswith("up_"):
        return "Up"

    return "Other"

def clean_herring_trajectory_label(label: str) -> str:
    return str(label).strip().split(" ", 1)[-1].replace("_", " ")

def assign_bubble_sizes(effect_series, min_size=20, max_size=250):
    effect = pd.to_numeric(effect_series, errors="coerce")
    sizes = pd.Series(min_size, index=effect.index, dtype=float)

    enriched = effect.notna() & (effect > 1)

    if enriched.any():
        mag = np.log2(effect.loc[enriched]).clip(lower=0.02, upper=1.5)
        norm = mag / 1.5
        sizes.loc[enriched] = min_size + norm * (max_size - min_size)

    return sizes


def read_table_auto(path: str, sep: Optional[str] = None, encoding: str = "utf-8") -> pd.DataFrame:
    lower = path.lower()

    if lower.endswith(".xlsx") or lower.endswith(".xls"):
        return pd.read_excel(path)

    if sep is not None:
        try:
            return pd.read_csv(path, sep=sep, low_memory=False, encoding=encoding)
        except UnicodeDecodeError:
            return pd.read_csv(path, sep=sep, low_memory=False, encoding="latin1")

    if lower.endswith(".txt") or lower.endswith(".tsv"):
        try:
            return pd.read_csv(path, sep="\t", low_memory=False, encoding=encoding)
        except UnicodeDecodeError:
            return pd.read_csv(path, sep="\t", low_memory=False, encoding="latin1")

    try:
        return pd.read_csv(path, low_memory=False, encoding=encoding)
    except UnicodeDecodeError:
        return pd.read_csv(path, low_memory=False, encoding="latin1")


def load_asd_gene_list(config: dict) -> set[str]:
    path = config["gene_file"]

    if not os.path.exists(path):
        raise FileNotFoundError(f"ASD gene list file not found: {path}")

    df = pd.read_csv(path, header=None)
    genes = set(df[0].map(clean_gene))
    genes.discard("")
    genes.discard("NAN")
    genes.discard("NONE")

    print(f"{config['name']}: loaded {len(genes):,} genes")
    print(f"{config['name']}: first 10 genes = {sorted(list(genes))[:10]}")

    return genes


def load_gene_annotations(path: str) -> pd.DataFrame:
    annot = pd.read_csv(path, low_memory=False)

    required = ["gene_name", LEN_COL, GC_COL]
    missing = [c for c in required if c not in annot.columns]

    if missing:
        raise ValueError(f"Missing annotation columns: {missing}")

    annot = annot.copy()
    annot["gene_name"] = annot["gene_name"].map(clean_gene)
    annot[LEN_COL] = safe_numeric(annot[LEN_COL])
    annot[GC_COL] = safe_numeric(annot[GC_COL])

    annot = annot.dropna(subset=[LEN_COL, GC_COL]).copy()
    annot = annot[annot["gene_name"] != ""].copy()
    annot = annot.sort_values("gene_name").drop_duplicates("gene_name", keep="first")

    annot["log10_cds_length"] = np.log10(annot[LEN_COL].clip(lower=1))

    return annot[["gene_name", LEN_COL, GC_COL, "log10_cds_length"]]


def load_herring(path: str) -> pd.DataFrame:
    h = pd.read_csv(path, low_memory=False)

    required = [GENE_COL, CLUSTER_COL, TREND_COL]
    missing = [c for c in required if c not in h.columns]

    if missing:
        raise ValueError(f"Missing Herring columns: {missing}")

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


def safe_logit_fit(X: pd.DataFrame, y: pd.Series):
    X = X.copy()
    y = pd.to_numeric(y, errors="coerce")

    keep = y.notna()

    for c in X.columns:
        X[c] = pd.to_numeric(X[c], errors="coerce")
        keep &= X[c].notna()

    X = X.loc[keep].astype(float)
    y = y.loc[keep].astype(float)

    if X.empty or y.empty:
        return None

    if y.nunique() < 2:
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
        print(f"Logit failed: {e}")
        return None


def extract_logit_term(model, term: str) -> dict:
    empty = {
        "adjusted_logit_beta": np.nan,
        "adjusted_logit_OR": np.nan,
        "adjusted_logit_p": np.nan,
        "adjusted_logit_CI_lower": np.nan,
        "adjusted_logit_CI_upper": np.nan,
    }

    if model is None or term not in model.params.index:
        return empty

    beta = float(model.params[term])
    p = float(model.pvalues[term])

    try:
        ci = model.conf_int().loc[term]
        ci_low = safe_exp(float(ci.iloc[0]))
        ci_high = safe_exp(float(ci.iloc[1]))
    except Exception:
        ci_low = np.nan
        ci_high = np.nan

    return {
        "adjusted_logit_beta": beta,
        "adjusted_logit_OR": safe_exp(beta),
        "adjusted_logit_p": p,
        "adjusted_logit_CI_lower": ci_low,
        "adjusted_logit_CI_upper": ci_high,
    }


def run_asd_gene_level_logreg(
    asd_name: str,
    asd_genes: set[str],
    herring_df: pd.DataFrame,
    gene_universe_df: pd.DataFrame,
) -> pd.DataFrame:

    universe_genes = set(gene_universe_df["gene_name"])
    asd_in_universe = asd_genes & universe_genes

    print("\nUniverse summary:")
    print(f"Herring + covariate universe genes: {len(universe_genes):,}")
    print(f"{asd_name} total genes: {len(asd_genes):,}")
    print(f"{asd_name} genes in universe: {len(asd_in_universe):,}")
    print(f"{asd_name} genes missing from universe: {len(asd_genes - universe_genes):,}")

    rows = []

    for (cluster, gene_trend), sub in herring_df.groupby(["cluster", "gene_trend"]):
        trend_label = META_TRENDS[gene_trend]

        cluster_genes = set(sub["gene_name"]) & universe_genes
        K = len(cluster_genes)
        x = len(cluster_genes & asd_in_universe)

        if K < MIN_CLUSTER_GENES:
            continue

        work = gene_universe_df.copy()
        work["asd_gene"] = work["gene_name"].isin(asd_in_universe).astype(int)
        work["in_cluster"] = work["gene_name"].isin(cluster_genes).astype(int)

        model = None if x == 0 else safe_logit_fit(
            work[["in_cluster", "log10_cds_length", GC_COL]],
            work["asd_gene"],
        )

        stats = extract_logit_term(model, "in_cluster")

        rows.append({
            "gene_set": asd_name,
            "cluster": cluster,
            "gene_trend": gene_trend,
            "gene_trend_label": trend_label,
            "M_universe_genes": len(universe_genes),
            "n_asd_genes_in_universe": len(asd_in_universe),
            "K_cluster_genes": K,
            "x_overlap": x,
            **stats,
        })

    res = pd.DataFrame(rows)

    if not res.empty:
        group, definition = asd_name.split("_", 1)
        res = adjust(res, group, definition)
        res["neglog10_raw_p"] = safe_neglog10_p(res["adjusted_logit_p"])
        res["neglog10_FDR"] = safe_neglog10_p(res["adjusted_logit_FDR"])
        res = res.sort_values("adjusted_logit_p", ascending=True).reset_index(drop=True)

    return res


def add_dynamic_trend_color_bar(ax, x_labels):
    y0 = -0.30
    height = 0.035
    trans = ax.get_xaxis_transform()

    for i, lab in enumerate(x_labels):
        color = TREND_GROUP_COLORS.get(trend_group(lab), "lightgray")

        rect = plt.Rectangle(
            (i - 0.5, y0),
            1.0,
            height,
            transform=trans,
            color=color,
            lw=0,
            clip_on=False,
            zorder=5,
        )
        ax.add_patch(rect)


def add_dynamic_group_separators(ax, x_labels):
    groups = [trend_group(x) for x in x_labels]

    for i in range(len(groups) - 1):
        if groups[i] != groups[i + 1]:
            ax.axvline(i + 0.5, color="lightgray", linewidth=1.1)


def make_bubbleplot(
    results_df: pd.DataFrame,
    asd_name: str,
    p_metric: str = "fdr",
):
    df = results_df.copy()

    df["effect_size"] = safe_numeric(df["adjusted_logit_OR"])

    if p_metric.lower() == "raw":
        df["logP"] = safe_numeric(df["neglog10_raw_p"])
        color_label = "-log10(raw p)"
        suffix = "rawP"
        title_metric = "raw p"
    elif p_metric.lower() == "fdr":
        df["logP"] = safe_numeric(df["neglog10_FDR"])
        color_label = "-log10(FDR)"
        suffix = "FDR"
        title_metric = "FDR"
    else:
        raise ValueError("p_metric must be either 'raw' or 'fdr'.")

    df = df.dropna(subset=["cluster", "gene_trend_label", "logP"]).copy()

    if df.empty:
        print(f"Skipping {p_metric} plot for {asd_name}: no valid results.")
        return

    plotted_trends = set(df["gene_trend_label"].dropna())
    x_labels = [x for x in GENE_TREND_ORDER if x in plotted_trends]
    y_labels = sorted(df["cluster"].dropna().unique())
    y_label_display = {lab: clean_herring_trajectory_label(lab) for lab in y_labels}
    x_map = {lab: i for i, lab in enumerate(x_labels)}
    y_map = {lab: i for i, lab in enumerate(y_labels)}

    df["x"] = df["gene_trend_label"].map(x_map)
    df["y"] = df["cluster"].map(y_map)

    df = df.dropna(subset=["x", "y"]).copy()
    df["bubble_size"] = assign_bubble_sizes(df["effect_size"])

    fig_w = max(13, len(x_labels) * 0.9)
    fig_h = max(7, len(y_labels) * 0.5)

    fig, ax = plt.subplots(figsize=(fig_w, fig_h))

    sc = ax.scatter(
        df["x"],
        df["y"],
        s=df["bubble_size"],
        c=df["logP"],
        cmap="coolwarm",
        vmin=0,
        vmax=3.5,
        edgecolors="#222222",
        linewidths=0.45,
        alpha=0.95,
    )

    ax.set_xlim(-0.6, len(x_labels) - 0.4)
    ax.set_xticks(range(len(x_labels)))
    ax.set_xticklabels(x_labels, rotation=45, ha="right")

    ax.set_yticks(range(len(y_labels)))
    ax.set_yticklabels([y_label_display[y] for y in y_labels])
    ax.set_xlabel("Gene Trend", labelpad=42)
    ax.set_ylabel("Tissue Trajectory")
    ax.invert_yaxis()

    ax.grid(True, linestyle=":", alpha=0.3)
    ax.set_axisbelow(True)

    add_dynamic_group_separators(ax, x_labels)
    add_dynamic_trend_color_bar(ax, x_labels)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.subplots_adjust(right=0.76, bottom=0.34)

    cbar_ax = fig.add_axes([0.82, 0.18, 0.025, 0.68])
    cbar = fig.colorbar(sc, cax=cbar_ax)
    cbar.set_label(color_label)

    out_png = os.path.join(
        OUTDIR,
        f"{safe_name(asd_name)}_Adjusted_gene_level_logistic_bubbleplot_{suffix}.png",
    )

    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved plot: {out_png}")


def load_all_definitions(path: str) -> tuple[pd.DataFrame, list[str]]:
    df = pd.read_csv(path, low_memory=False)
    suffixes = ("_broad_gene", "_narrow_gene")
    definitions = []
    for column in df.columns:
        if column.endswith("_broad_gene"):
            definition = column[:-len("_broad_gene")]
            if f"{definition}_narrow_gene" not in df.columns:
                raise ValueError(f"Missing narrow column for {definition}")
            definitions.append(definition)
    if not definitions:
        raise ValueError("No paired *_broad_gene / *_narrow_gene columns found")
    print(f"Loaded {len(definitions)} paired expression definitions from {path}")
    return df, definitions


def genes_from_column(df: pd.DataFrame, column: str) -> set[str]:
    genes = set(df[column].dropna().map(clean_gene))
    return genes - {"", "NAN", "NONE"}


def run_one_definition_set(name: str, genes: set[str],
                           herring_df: pd.DataFrame,
                           gene_universe_df: pd.DataFrame) -> pd.DataFrame:
    print("\n" + "=" * 80)
    print(f"Running adjusted gene-level logistic regression: {name} ({len(genes):,} input genes)")
    print("=" * 80)

    res = run_asd_gene_level_logreg(
        asd_name=name,
        asd_genes=genes,
        herring_df=herring_df,
        gene_universe_df=gene_universe_df,
    )
    if res.empty:
        print(f"No results generated for {name}.")
        return res

    res.to_csv(os.path.join(OUTDIR, f"{safe_name(name)}_Adjusted_gene_level_logistic_results.csv"), index=False)
    if os.environ.get("SKIP_PLOTS") != "1":
        make_bubbleplot(res, name, p_metric="fdr")
        make_bubbleplot(res, name, p_metric="raw")
    return res


def summarize_tracked(allres: pd.DataFrame) -> None:
    prim = allres[(allres["definition"] == PRIMARY_DEFINITION) & (allres["adjusted_logit_FDR"] < 0.05)]
    keys = prim[["expression_group", "cluster", "gene_trend"]].drop_duplicates()
    allres = allres.copy()
    allres["transcript_assignment"] = allres["definition"].str.split("_").str[0]
    tracked = allres.merge(keys, on=["expression_group", "cluster", "gene_trend"])
    tracked.to_csv(os.path.join(OUTDIR, "tableS5_tracked_associations.csv"), index=False)
    allres[allres["transcript_assignment"] == "canonical"].drop(columns="transcript_assignment").to_csv(
        os.path.join(OUTDIR, "Herring_canonical_transcript_all_program_tests.csv"), index=False)
    rows = []
    for tx, sub in tracked.groupby("transcript_assignment"):
        rows.append({
            "transcript_assignment": tx,
            "tracked_associations": len(keys),
            "comparisons": len(sub),
            "all_attempts_FDR_lt_0.05": int((sub["FDR_all_attempts"] < 0.05).sum()),
            "positive_OR_gt_1": int((sub["adjusted_logit_OR"] > 1).sum()),
            "FDR_lt_0.05": int((sub["adjusted_logit_FDR"] < 0.05).sum()),
            "nominal_p_lt_0.05": int((sub["adjusted_logit_p"] < 0.05).sum()),
        })
    summ = pd.DataFrame(rows)
    summ.to_csv(os.path.join(OUTDIR, "tableS5_transcript_summary.csv"), index=False)
    print("\nTracked associations (Supplementary Table S5):")
    print(summ.to_string(index=False))
    plot_tracked(tracked)


def plot_tracked(tracked):
    from matplotlib.patches import Rectangle
    sub = tracked.loc[tracked.transcript_assignment.eq("strict")].copy()
    settings = [f"strict_TPM{t}_cutoff{n}" for t in (0.3,0.5,1.0) for n in (30,32,35)]
    q = sub.pivot(index=["expression_group","cluster","gene_trend_label"],
                  columns="definition",values="adjusted_logit_FDR")[settings]
    if q.shape != (18, 9) or q.isna().any().any():
        raise ValueError("Incomplete S4 matrix")
    fig, ax = plt.subplots(figsize=(10, 9),layout="constrained")
    image = ax.imshow(-np.log10(q.clip(lower=1e-300)),cmap="YlOrRd",vmin=0,vmax=8,aspect="auto")
    yy, xx = np.where(q.to_numpy()<.05)
    ax.scatter(xx, yy, color="black",s=13)
    ax.add_patch(Rectangle((settings.index(PRIMARY_DEFINITION)-.49,-.49),.98,17.98,
                           linewidth=2,edgecolor="#173958",fill=False))
    labels = [("Broad" if g=="broad" else "Non-ubiquitous")+"   "+c[2:]+"  ×  "+t for g,c,t in q.index]
    ax.set_yticks(range(18),labels,fontsize=9)
    ax.set_xticks(range(9),[s.split("TPM")[1].replace("_cutoff","\n") for s in settings])
    ax.set_xlabel("TPM threshold and tissue cutoff")
    ax.axhline(6.5,color="white",linewidth=3)
    ax.set_title("Expression threshold sensitivity",loc="left",pad=30,fontweight="bold")
    ax.text(0,1.015,"Dots indicate BH-FDR < 0.05. The outline marks the primary definition.",
            transform=ax.transAxes,fontsize=10)
    fig.colorbar(image,ax=ax,label="−log₁₀(BH-FDR), capped at 8",shrink=.6)
    fig.savefig(Path(OUTDIR)/"Figure_S4.pdf")
    plt.close(fig)


def main():
    print(f"Running in: {BASE_DIR}")
    print(f"Saving to: {OUTDIR}")
    if not os.path.exists(GENE_LISTS_CSV):
        raise FileNotFoundError(f"Gene-list file not found: {GENE_LISTS_CSV}")

    print("\nLoading gene annotations...")
    annot = load_gene_annotations(GENE_ANNOT_CSV)
    print(f"Annotation genes with covariates: {len(annot):,}")

    print("\nLoading Herring clusters...")
    herring = load_herring(HERRING_CSV)
    print(f"Herring rows: {len(herring):,}")
    print(f"Herring unique genes: {herring['gene_name'].nunique():,}")

    common_genes = set(herring["gene_name"]) & set(annot["gene_name"])
    gene_universe = annot[annot["gene_name"].isin(common_genes)].copy()
    herring = herring[herring["gene_name"].isin(common_genes)].copy()
    print(f"Common Herring + covariate gene universe: {len(gene_universe):,}")

    df, definitions = load_all_definitions(GENE_LISTS_CSV)
    all_results = []
    manifest = []
    for definition in definitions:
        for group in ("broad", "narrow"):
            column = f"{definition}_{group}_gene"
            name = f"{GROUP_LABEL[group]}_{definition}"
            genes = genes_from_column(df, column)
            result = run_one_definition_set(name, genes, herring, gene_universe)
            manifest.append({
                "definition": definition,
                "expression_group": GROUP_LABEL[group],
                "output_prefix": name,
                "n_input_genes": len(genes),
                "n_genes_in_universe": len(genes & common_genes),
                "n_tested_clusters": len(result),
                "n_significant_FDR_0.05": int((result["adjusted_logit_FDR"] < 0.05).sum()) if not result.empty else 0,
            })
            if not result.empty:
                result = result.copy()
                result.insert(0, "definition", definition)
                result.insert(1, "expression_group", GROUP_LABEL[group])
                all_results.append(result)

    pd.DataFrame(manifest).to_csv(os.path.join(OUTDIR, "sensitivity_analysis_manifest.csv"), index=False)
    if all_results:
        allres = pd.concat(all_results, ignore_index=True)
        allres.to_csv(os.path.join(OUTDIR, "sensitivity_analysis_ALL_results.csv"), index=False)
        summarize_tracked(allres)
    print(f"\nDone: {len(definitions)} definitions, {len(manifest)} broad/narrow runs.")


if __name__ == "__main__":
    main()
