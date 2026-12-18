"""Figure S2. Expression breadth, tissue comparisons and coding DNV rate ratios."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import chi2_contingency

from figS1_coding_dnv_burden import load_dnv_data, build_rate_table
from fig2a_broad_nonubiquitous_enrichment import (
    rate_ratio_by_decile, broad_vs_nonubiquitous_pvalues)

def run(maps, events, out):
    out.mkdir(exist_ok=True, parents=True)
    panels = {letter:plt.subplots(3,2,figsize=(16,17),layout="constrained")
              for letter in "ABC"}
    tables = []
    breadth, tissues, burdens = [], [], []
    for col,(strategy,(bins,expression)) in enumerate(maps.items()):
        bins=bins.reset_index()
        if strategy=="strict": strategy="most_constrained"
        for row,threshold in enumerate((0.3,0.5,1.0)):
            detected = expression.ge(threshold)
            genes = bins.merge(detected.sum(axis=1).rename("tissue_count"),
                               left_on="gene", right_index=True, validate="1:1")
            genes = genes[genes.tissue_count>0]
            metadata = {"transcript_selection": strategy, "TPM": threshold}
            hist = genes.groupby(["decile", "tissue_count"]).size().rename("n_genes")
            breadth.append(hist.reset_index().assign(**metadata))
            ax = panels["A"][1][row,col]
            groups = [genes.loc[genes.decile==i,"tissue_count"] for i in range(0,100,10)]
            if any(g.empty for g in groups):
                raise ValueError("Missing expression decile")
            ax.violinplot(groups, showextrema=False)
            ax.boxplot(groups, widths=.15, showfliers=False, whis=(25,75))
            ax.scatter(range(1,11),[g.mean() for g in groups],color="firebrick",s=16)
            ax.set_xticks(range(1,11), [f"{i*10}\nn={len(g)}" for i,g in enumerate(groups)])
            ax.set_ylabel("Tissues detected")
            ax.set_xlabel("LOEUF percentile bin")
            sub = genes[genes.tissue_count<35]
            tab = pd.DataFrame(index=expression.columns)
            for d in (0,90):
                block = detected.loc[sub.loc[sub.decile==d,"gene"]]
                if block.empty:
                    raise ValueError("No eligible genes for tissue comparison")
                tab[f"n_{d}"]=len(block)
                tab[f"expressed_{d}"]=block.sum()
                tab[f"pct_{d}"]=block.mean()*100
            def test(r):
                counts=np.array([[r[f"expressed_{d}"],r[f"n_{d}"]-r[f"expressed_{d}"]] for d in (0,90)])
                return chi2_contingency(counts,correction=False)[1] if counts.sum(0).min() else np.nan
            tab["p"]=tab.apply(test,axis=1)
            tissues.append(tab.rename_axis("tissue").reset_index().assign(**metadata))
            ax = panels["B"][1][row,col]
            tab[["pct_0","pct_90"]].plot.barh(ax=ax,width=.8)
            ax.tick_params(axis="y",labelsize=6)
            ax.set_xlabel("Expressed genes (%)")
            ax.legend(["Lowest LOEUF","Highest LOEUF"],fontsize=8)
            ax = panels["C"][1][row,col]
            for cls,off in [("pLOF",-.1),("synonymous",.1)]:
                rates=build_rate_table(events,genes[["gene","decile"]],cls)
                values = rates.rename(columns={cls+"_cases": "case_rate", cls+"_controls": "sibling_rate"})
                burdens.append(values.reset_index().assign(variant_class=cls, **metadata))
                valid=rates.RR.gt(0)&np.isfinite(rates.RR)
                r=rates.loc[valid]
                ax.errorbar(r.index/10+off,r.RR,yerr=[r.RR-r.CI_lower,r.CI_upper-r.RR],fmt="o",label=cls)
            ax.axhline(1,color="grey",ls="--")
            ax.set_yscale("log")
            ax.set_xticks(range(10),range(0,100,10))
            ax.set_xlabel("LOEUF percentile bin")
            ax.set_ylabel("Case/sibling rate ratio")
            ax.legend()
            for _,axes in panels.values():
                axes[row,col].set_title(f"{strategy.replace('_',' ')} · TPM ≥ {threshold}")
            if threshold==0.3:
                grouped={}
                for key,group in [("all",genes),("broad",genes[genes.tissue_count>=35]),("non-ubiquitous",sub)]:
                    selected=events[events.consequence=='pLOF'].merge(group,on="gene",validate="m:1")
                    frame=rate_ratio_by_decile(selected)
                    frame["n_genes"]=frame.decile.map(group.groupby("decile").size())
                    frame["expression_group"]=key
                    frame["transcript_selection"]=strategy
                    grouped[key]=frame
                ps=broad_vs_nonubiquitous_pvalues(grouped["broad"],grouped["non-ubiquitous"])
                for frame in grouped.values():
                    frame["p_broad_vs_nonubiquitous"]=ps
                    tables.append(frame)
    for panel, frames in [("A", breadth), ("B", tissues), ("C", burdens)]:
        pd.concat(frames, ignore_index=True).to_csv(out / f"figS2{panel}.csv", index=False)
    pd.concat(tables).to_csv(out/"tableS1_pLoF.csv",index=False)
    for label,(fig,_) in panels.items():
        fig.savefig(out/f"figS2{label}.pdf")
        plt.close(fig)

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("gtex","constraint","dnv","out"):
        parser.add_argument("--"+key,type=Path,required=True)
    args=parser.parse_args()
    from expression_maps import matched_tables
    maps, _, _ = matched_tables(args.gtex, args.constraint)
    run(maps, load_dnv_data(args.dnv), args.out)
