"""Validate published aggregate results and optionally compare Tables S1 and S3–S6."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from scipy.stats import norm
from figS1_coding_dnv_burden import conditional_poisson_p

BASE = Path(__file__).resolve().parents[1] / "results"
ROOT = BASE / "submission"
S5 = ROOT / "figS4_tableS5_expression_definition_sensitivity"
S6 = ROOT / "tableS6_leave_one_gene_out"

def close(actual, expected):
    np.testing.assert_allclose(np.asarray(actual, float), np.asarray(expected, float),
                               rtol=1e-7, atol=1e-12, equal_nan=True)

def require(ok, message):
    if not ok:
        raise ValueError(message)

def compare_rates(workbook):
    rates = pd.read_excel(workbook, sheet_name="S1 Coding DNV rates", header=1)
    close(rates.case_count / rates.N_cases, rates.case_rate)
    close(rates.control_count / rates.N_controls, rates.control_rate)
    close(rates.case_rate / rates.control_rate, rates.RR)
    sub = rates[rates.variant_class=="pLoF"]
    require(len(sub)==60, "Expected 60 pLoF rows")
    for key, family in sub.groupby(["transcript_selection","decile"]):
        f = family.set_index("expression_group",verify_integrity=True)
        groups = f.loc[["broad","non-ubiquitous"]]
        close(groups[["case_count","control_count"]].sum(), f.loc["all",["case_count","control_count"]])
        se = np.sqrt((1/groups.case_count+1/groups.control_count).sum())
        p = 2*norm.sf(abs(np.log(groups.RR.iloc[0]/groups.RR.iloc[1]))/se)
        close(f.p_broad_vs_nonubiquitous, p)
    print("S1: rates and group contrasts checked from workbook counts.")

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workbook",type=Path)
    args=parser.parse_args()
    close(conditional_poisson_p(431,50)*1e15, 6.70674839034)
    if args.workbook:
        compare_rates(args.workbook)
    for label, n, hits, sheet in [("Broad",183,7,"S3 Broad ASD genes"),
                                 ("Nonubiquitous",170,11,"S4 Non-ubiquitous ASD genes")]:
        x=pd.read_csv(ROOT/"fig3_tableS3_S4"/f"{label}_trajectory_enrichment_results.csv")
        require(len(x)==185 and x.bh_input_p.count()==n and x.bh_family_size.eq(n).all(), label)
        require((x.adjusted_logit_FDR<.05).sum()==hits, label)
        require(x.loc[x.x_overlap.eq(0),"adjusted_logit_OR"].isna().all(),"Separated estimate")
        if args.workbook:
            t=pd.read_excel(args.workbook,sheet_name=sheet,header=1)
            x.cluster=x.cluster.str[2:]
            a=x.set_index(["cluster","gene_trend"],verify_integrity=True)
            b=t.set_index(["Cell-type trajectory","Kinetic program (code)"],verify_integrity=True).loc[a.index]
            close(a.x_overlap,b["ASD genes in cluster"])
            valid=a.x_overlap.gt(0)
            close(a.loc[~valid, "bh_input_p"], b.loc[~valid, "P-value"])
            expected_fdr = np.where(a.loc[~valid, "bh_input_p"].notna(), 1.0, np.nan)
            close(expected_fdr, b.loc[~valid, "FDR"])
            print(label, int((~valid).sum()), "zero-overlap rows checked for BH inputs and workbook FDR")
            close(a.loc[valid,["adjusted_logit_OR","adjusted_logit_p","adjusted_logit_FDR"]],
                  b.loc[valid,["Odds ratio","P-value","FDR"]])
        print(label,n,"BH inputs,",hits,"discoveries")
    tracked=pd.read_csv(S5/"tableS5_tracked_associations.csv")
    for tx, count, alt, sheet in [("strict",131,129,"S5 Nine settings"),
                                  ("canonical",117,115,"S5 Canonical tracked")]:
        a=tracked[tracked.transcript_assignment==tx].copy()
        require(len(a)==162 and (a.adjusted_logit_FDR<.05).sum()==count, tx)
        require((a.FDR_all_attempts<.05).sum()==alt, "all-attempts comparison")
        if args.workbook:
            b=pd.read_excel(args.workbook,sheet_name=sheet,header=1)
            b.definition=b.definition.str.replace("MostConstrained","strict").str.replace("Canonical","canonical")
            b.expression_group=b.expression_group.str.replace("-","",regex=False)
            a.cluster=a.cluster.str[2:]
            keys=["definition","expression_group","cluster","gene_trend"]
            cols=["adjusted_logit_OR","adjusted_logit_p","adjusted_logit_FDR"]
            close(a.set_index(keys).sort_index()[cols],b.set_index(keys).sort_index()[cols])
        print(tx,count,"tracked discoveries,",alt,"with all attempts")
    d=pd.read_csv(S6/"leave_one_gene_out_summary.csv")
    require(len(d)==18 and d.n_fits_ok.sum()==5594 and (d.max_p<.05).sum()==17, "S6 refits")
    if args.workbook:
        b=pd.read_excel(args.workbook,sheet_name="S6 Leave-one-out summary",header=3)
        d.cluster=d.cluster.str[2:]
        d.gene_trend=d.gene_trend.map(dict(zip(tracked.gene_trend,tracked.gene_trend_label)))
        d.expression_group=d.expression_group.replace("nonubiquitous","non-ubiquitous")
        a=d.set_index(["expression_group","cluster","gene_trend"]).sort_index()
        b=b.set_index(["Expression group","Trajectory","Program"]).sort_index()
        require(a.index.equals(b.index),"S6 program keys")
        close(a[["baseline_OR","baseline_p","baseline_FDR","min_OR","max_p","n_fits_ok"]],
              b[["Baseline adjusted OR","Baseline nominal p","Baseline BH-FDR","Minimum adjusted OR","Maximum nominal p","Successful fits"]])
    mouse=pd.read_csv(BASE/"Loo_33program_hybrid_promoter_regression.csv")
    require(len(mouse)==33 and mouse.adjusted_p.count()==32,"S8B test family")
    close(mouse.set_index("set_name").loc["LayerV_VI_CT_like__early_high_late_low","adjusted_OR"],3.13125006848)
    print("S6 and S8B checks passed.")

if __name__=="__main__":
    main()
