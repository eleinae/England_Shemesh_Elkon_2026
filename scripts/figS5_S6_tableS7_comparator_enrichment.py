#!/usr/bin/env python3
"""Figures S5–S6. Compare ASD and disease gene sets across cortical programs."""
import argparse, hashlib, json, platform, shutil
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import norm

TRENDS={'G10':'down_1','G11':'down_2','G12':'down_3','G13':'down_4','G14':'down_5','G8':'trans_down_1','G9':'trans_down_2','G7':'trans_up_1','G6':'trans_up_2','G5':'trans_up_3','G4':'up_1','G3':'up_2','G2':'up_3','G1':'up_4'}
VERSION='1.0'
def clean(s):return s.astype(str).str.strip().str.upper().str.replace(' ','',regex=False)
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def slug(s):return ''.join(c if c.isalnum() or c in '-_' else '_' for c in s)
def bh(p):
    p=np.asarray(p,float);order=np.argsort(p);q=np.empty(len(p))
    q[order]=np.minimum(1,np.minimum.accumulate((p[order]*len(p)/np.arange(1,len(p)+1))[::-1])[::-1]);return q

def fit(X,y):
    n=len(y);m=int(y.sum());inside=X[:,1];K=int(inside.sum());k=int(y@inside)
    if m in (0,n):return np.nan,np.nan,np.nan,np.nan,'no_outcome_variation'
    if min(k,K-k,m-k,n-K-m+k)==0:return np.nan,np.nan,np.nan,np.nan,'separation'
    b=np.zeros(X.shape[1]);b[0]=np.log(m/(n-m))
    target=X.T@y
    for _ in range(100):
        mu=expit(X@b);H=X.T@(X*(mu*(1-mu))[:,None]);g=target-X.T@mu
        try:step=np.linalg.solve(H,g)
        except np.linalg.LinAlgError:return np.nan,np.nan,np.nan,np.nan,'singular'
        if not np.isfinite(step).all():return np.nan,np.nan,np.nan,np.nan,'nonfinite'
        old=float(target@b-np.logaddexp(0,X@b).sum());scale=1.
        while scale>1e-8:
            candidate=b+scale*step
            ll=float(target@candidate-np.logaddexp(0,X@candidate).sum())
            if ll>=old-1e-10:break
            scale*=.5
        if scale<=1e-8:return np.nan,np.nan,np.nan,np.nan,'line_search_failed'
        b=candidate
        if np.max(np.abs(scale*step))<1e-8:
            mu=expit(X@b);H=X.T@(X*(mu*(1-mu))[:,None])
            try:se=np.sqrt(np.linalg.inv(H)[1,1])
            except np.linalg.LinAlgError:return np.nan,np.nan,np.nan,np.nan,'singular'
            if not np.isfinite(se) or se<=0:return np.nan,np.nan,np.nan,np.nan,'invalid_se'
            return float(b[1]),float(2*norm.sf(abs(b[1]/se))),float(b[1]-1.96*se),float(b[1]+1.96*se),'ok'
    return np.nan,np.nan,np.nan,np.nan,'nonconverged'

def all_programs(selected,names,cov,programs):
    y=np.zeros(len(names));y[selected]=1;rows=[]
    for cluster,trend,mask in programs:
        X=np.column_stack([np.ones(len(names)),mask,cov]);b,p,lo,hi,status=fit(X,y)
        rows.append(dict(cluster=cluster,gene_trend=trend,program=TRENDS[trend],N=len(names),n_hits=len(selected),K=int(mask.sum()),overlap=int(y@mask),beta=b,p=p,CI_beta_low=lo,CI_beta_high=hi,status=status))
    r=pd.DataFrame(rows);q=bh(r.p.fillna(1))
    r['FDR']=np.where(r.status.eq('ok'),q,np.nan)
    for dest,src in [('OR','beta'),('CI_low','CI_beta_low'),('CI_high','CI_beta_high')]:r[dest]=np.exp(r[src].clip(-700,700))
    r['positive_FDR05']=r.status.eq('ok')&r.beta.gt(0)&r.FDR.lt(.05)
    return r


import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
META_TRENDS=TRENDS
GENE_TREND_ORDER=list(TRENDS.values())
TREND_GROUP_COLORS={'Down':'#7F95B6','Trans down':'#BFD0E8','Trans up':'#E9B4A6','Up':'#E7C77E'}

def safe_name(x: str) -> str:
    return "".join(c if c.isalnum() or c in "._-" else "_" for c in str(x))
def safe_numeric(s):
    return pd.to_numeric(s, errors="coerce")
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
def assign_bubble_sizes(effect_series, min_size=20, max_size=250):
    effect = pd.to_numeric(effect_series, errors="coerce")
    sizes = pd.Series(min_size, index=effect.index, dtype=float)

    enriched = effect.notna() & (effect > 1)

    if enriched.any():
        mag = np.log2(effect.loc[enriched]).clip(lower=0.02, upper=1.5)
        norm = mag / 1.5
        sizes.loc[enriched] = min_size + norm * (max_size - min_size)

    return sizes
def clean_herring_trajectory_label(label: str) -> str:
    return str(label).strip().split(" ", 1)[-1].replace("_", " ")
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
    disease_name: str,
    p_metric: str = "raw",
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
        print(f"Skipping {p_metric} plot for {disease_name}: no valid results.")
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
        f"{safe_name(disease_name)}_Adjusted_gene_level_logistic_bubbleplot_{suffix}.png",
    )

    ax.set_title(disease_name.replace("_", " "), pad=14)
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    fig.savefig(out_png[:-4]+".pdf", bbox_inches="tight")
    REVIEW_PDF.savefig(fig, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved plot: {out_png}")

def main():
    ap=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    root=Path(__file__).resolve().parent.parent; D=root/'data'
    ap.add_argument('--clusters',default=str(D/'consolidated_clusters.csv'))
    ap.add_argument('--annotations',default=str(D/'gencode_v46_gene_length_gc_annotations.csv'))
    ap.add_argument('--loeuf',default=str(D/'genes_with_LOEUF_decile_and_tissues_count3.csv'),help="Gene-level LOEUF CSV, columns gene and decile")
    ap.add_argument('--lowest-label',type=float,default=0,help='Stored lowest-decile label (0 = most constrained 10%%)')
    ap.add_argument('--disease-lists',default=str(D/'comparator_disease_gene_lists.xlsx'),help='XLSX, one gene_symbol column per disease sheet')
    ap.add_argument('--asd-lists',default=str(D/'asd_gene_sets_by_expression_definition_ALL_18.csv'),help='ASD gene sets by expression definition (wide CSV)')
    ap.add_argument('--asd-definition',default='strict_TPM0.3_cutoff35')
    ap.add_argument('--epilepsy',default=str(D/'bahlolab_EpilepsyGenes_v2024-09.tsv'),help='Bahlo lab epilepsy TSV with Gene column')
    ap.add_argument('--id-list',default=str(D/'genes_for_HP_0001249.tsv'),help='HPO HP:0001249 gene TSV with name column')
    ap.add_argument('--exclude-sheets',nargs='*',default=['Alzheimer'],help='Disease sheets to skip (substring match); the Alzheimer disease list is not analysed')
    ap.add_argument('--asd-groups',nargs='+',choices=['broad','nonubiquitous','pooled'],default=['broad','nonubiquitous','pooled'])
    ap.add_argument('--out',default=str(root/'output'/'comparators'));ap.add_argument('--no-plots',action='store_true')
    args=ap.parse_args()
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    sources={k:getattr(args,k) for k in ['clusters','annotations','loeuf','disease_lists','asd_lists','epilepsy','id_list']}
    for p in sources.values():
        if not Path(p).is_file():ap.error('Input file not found: '+p)
    config={'version':VERSION,'excluded_sheets':args.exclude_sheets,'script_sha256':digest(__file__),'source_sha256':{k:digest(p) for k,p in sources.items()},'definition':args.asd_definition,'lowest_label':args.lowest_label,'asd_groups':args.asd_groups,'python':platform.python_version(),'numpy':np.__version__,'pandas':pd.__version__}
    manifest=out/'configuration.json'
    if manifest.exists() and json.loads(manifest.read_text())!=config:raise ValueError('Output directory configuration differs. Use a new --out directory; existing checkpoints were not changed.')
    manifest.write_text(json.dumps(config,indent=2))
    h=pd.read_csv(args.clusters);h['gene_name']=clean(h.gene_name);h=h[h.gene_trend.isin(TRENDS)].copy();h.tissue_trajectory=h.tissue_trajectory.astype(str).str.strip()
    a=pd.read_csv(args.annotations);a['gene_name']=clean(a.gene_name)
    for col in ['merged_cds_length','gene_gc_cds']:a[col]=pd.to_numeric(a[col],errors='coerce')
    a=a.dropna(subset=['merged_cds_length','gene_gc_cds']).sort_values('gene_name').drop_duplicates('gene_name');a=a[a.gene_name.isin(h.gene_name)].copy()
    names=list(a.gene_name);idx={g:i for i,g in enumerate(names)};universe=set(names)
    cov=np.column_stack([np.log10(a.merged_cds_length.clip(lower=1)),a.gene_gc_cds]);sd=cov.std(axis=0);cov=(cov[:,sd>0]-cov[:,sd>0].mean(axis=0))/sd[sd>0]
    programs=[]
    for (c,t),g in h.groupby(['tissue_trajectory','gene_trend']):
        gs=set(g.gene_name)&universe
        if len(gs)>=5:programs.append((c,t,np.array([n in gs for n in names],float)))
    l=pd.read_csv(args.loeuf);l['gene']=clean(l.gene);l['decile']=pd.to_numeric(l.decile,errors='coerce')
    if (l.groupby('gene').decile.nunique()>1).any():raise ValueError('Conflicting gene-level LOEUF assignments')
    low=set(l.loc[l.decile.eq(args.lowest_label),'gene'])
    if not low:raise ValueError('Lowest-decile selection is empty; inspect --lowest-label')
    raw={}
    for label,df in pd.read_excel(args.disease_lists,sheet_name=None).items():
        if any(x.lower() in label.lower() for x in args.exclude_sheets):continue
        if 'gene_symbol' in df:raw[label]=set(clean(df.gene_symbol.dropna()))
    e=pd.read_csv(args.epilepsy,sep='\t');e.columns=e.columns.str.strip();raw['Epilepsy_Bahlo']=set(clean(e.Gene.dropna()))
    d=pd.read_csv(args.id_list,sep='\t');d.columns=d.columns.str.strip();raw['Intellectual_disability_HP0001249']=set(clean(d['name'].dropna()))
    wide=pd.read_csv(args.asd_lists);asd={g:set(clean(wide[args.asd_definition+'_'+c+'_gene'].dropna())) for g,c in [('broad','broad'),('nonubiquitous','narrow')]};asd['pooled']=asd['broad']|asd['nonubiquitous']
    for g in args.asd_groups:raw['ASD_'+g]=asd[g]
    sets={k:sorted(v&low&universe) for k,v in raw.items()};ids={k:np.array([idx[g] for g in v],int) for k,v in sets.items()}
    if any(len(v)==0 for v in sets.values()):raise ValueError('An eligible gene list is empty: '+str({k:len(v) for k,v in sets.items()}))
    pd.DataFrame([{'gene_set':k,'input_genes':len(v),'lowest_decile_genes':len(v&low),'eligible_genes':len(sets[k])} for k,v in raw.items()]).to_csv(out/'gene_counts.csv',index=False)
    pd.DataFrame([{'gene_set':k,'gene':g,'in_LOEUF_lowest':g in low,'in_background':g in universe} for k,v in raw.items() for g in sorted(v)]).to_csv(out/'gene_membership_audit.csv',index=False)
    (out/'universe_genes.txt').write_text('\n'.join(names)+'\n')
    print(f'Background: {len(names)} genes; eligible programs: {len(programs)}',flush=True)
    global OUTDIR, REVIEW_PDF
    OUTDIR=str(out/'figures');Path(OUTDIR).mkdir(exist_ok=True)
    rows=[]
    with PdfPages(out/'All_LOEUF_restricted_figures.pdf') as REVIEW_PDF:
        for label in sorted(sets, key=lambda k:(not k.startswith('ASD_'),k)):
            r=all_programs(ids[label],names,cov,programs)
            r.insert(0,'gene_set',label);rows.append(r)
            r.to_csv(out/(slug(label)+'.csv'),index=False)
            if not args.no_plots:
                d=r.rename(columns={'OR':'adjusted_logit_OR','program':'gene_trend_label'}).copy()
                d['neglog10_FDR']=-np.log10(d.FDR.clip(lower=1e-300))
                d['neglog10_raw_p']=-np.log10(d.p.clip(lower=1e-300))
                make_bubbleplot(d,label,p_metric='fdr')
            print(f'{label}: {len(ids[label])} eligible genes',flush=True)
    pd.concat(rows,ignore_index=True).to_csv(out/'all_results.csv',index=False)
    (out/'METHODS.txt').write_text('Disease gene lists were restricted to the lowest LOEUF decile (stored decile label 0). ASD broad and non-ubiquitous sets use the strict TPM 0.3 / tissue cutoff 35 definition; pooled ASD is their deduplicated union. Background: genes in both the Herring atlas and the CDS annotation. Logistic regression adjusts for log10 merged CDS length and CDS GC. Programs require at least five background genes. Two-sided Wald p-values undergo BH correction across all attempted programs per list; programs whose model cannot be estimated are reported as missing and enter the correction as p = 1. Bubble plots: colour -log10(FDR) on a 0-3.5 scale; size OR on a capped log2 scale (saturating at OR = 2**1.5; OR <= 1 at minimum size).\n')

if __name__=='__main__':main()
