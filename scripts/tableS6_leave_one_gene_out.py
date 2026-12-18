#!/usr/bin/env python3
"""Table S6. Refit primary associations after excluding each gene in turn."""
from __future__ import annotations
import argparse
import sys
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.api as sm
from coding_fdr import adjust
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

DEFINITION = 'strict_TPM0.3_cutoff35'
MIN_CLUSTER_GENES = 5
LEN_COL, GC_COL = 'merged_cds_length', 'gene_gc_cds'
VALID_TRENDS = {'G10','G11','G12','G13','G14','G8','G9','G7','G6','G5','G4','G3','G2','G1'}

def clean_gene(v):
    return '' if pd.isna(v) else str(v).strip().upper().replace(' ','')

def load_data(args):
    lists = pd.read_csv(args.gene_lists, low_memory=False)
    sets = {}
    for group, suffix in [('broad','broad'),('nonubiquitous','narrow')]:
        col = f'{DEFINITION}_{suffix}_gene'
        if col not in lists.columns:
            raise ValueError(f'Missing gene list column {col}')
        sets[group] = set(lists[col].dropna().map(clean_gene)) - {'','NAN','NONE'}

    annot = pd.read_csv(args.annotations, low_memory=False)
    for c in ['gene_name', LEN_COL, GC_COL]:
        if c not in annot: raise ValueError(f'Missing annotation column: {c}')
    annot['gene_name'] = annot['gene_name'].map(clean_gene)
    for c in [LEN_COL, GC_COL]: annot[c] = pd.to_numeric(annot[c], errors='coerce')
    annot = annot.dropna(subset=[LEN_COL, GC_COL])
    annot = annot[annot.gene_name != ''].sort_values('gene_name').drop_duplicates('gene_name')
    annot['log10_cds_length'] = np.log10(annot[LEN_COL].clip(lower=1))

    h = pd.read_csv(args.herring, low_memory=False)
    for c in ['gene_name','tissue_trajectory','gene_trend']:
        if c not in h: raise ValueError(f'Missing Herring column: {c}')
    h = h[['gene_name','tissue_trajectory','gene_trend']].copy()
    h.columns = ['gene_name','cluster','gene_trend']
    h['gene_name'] = h.gene_name.map(clean_gene)
    h['cluster'] = h.cluster.astype(str).str.strip()
    h['gene_trend'] = h.gene_trend.astype(str).str.strip()
    h = h[(h.gene_name != '') & (h.cluster != '') & h.gene_trend.isin(VALID_TRENDS)]

    common = set(h.gene_name) & set(annot.gene_name)
    universe = annot[annot.gene_name.isin(common)].copy().reset_index(drop=True)
    h = h[h.gene_name.isin(common)].copy()
    clusters = {(c,t): set(sub.gene_name) for (c,t),sub in h.groupby(['cluster','gene_trend'])}
    clusters = {k:v for k,v in clusters.items() if len(v)>= MIN_CLUSTER_GENES}
    print('Gene universe:',len(common),'Eligible Herring tests:',len(clusters))
    for group,gs in sets.items(): print(group,'input genes:',len(gs),'in universe:',len(gs & common))
    return sets, universe, clusters

def fit_one(universe, case_genes, cluster_genes, removed=None):
    if removed is None:
        work = universe
    else:
        work = universe[universe.gene_name != removed]
    names = work.gene_name
    cgenes = cluster_genes - ({removed} if removed is not None else set())
    n_cluster = len(cgenes)
    overlap = len(cgenes & case_genes)
    ret = dict(K_cluster_genes=n_cluster, x_overlap=overlap,
               M_universe_genes=len(work),
               n_asd_genes_in_universe=len(case_genes & set(names)),
               adjusted_logit_OR=np.nan, adjusted_logit_p=np.nan,
               adjusted_logit_CI_lower=np.nan, adjusted_logit_CI_upper=np.nan,
               fit_status='')
    if overlap == 0:
        ret['fit_status']='separated_zero_overlap'; return ret
    if n_cluster < MIN_CLUSTER_GENES:
        ret['fit_status']='cluster_below_min_genes'; return ret
    y = names.isin(case_genes).astype(float)
    xcl = names.isin(cgenes).astype(float)
    X = pd.DataFrame({'in_cluster': xcl.to_numpy(),
                      'log10_cds_length': work.log10_cds_length.to_numpy(),
                      GC_COL: work[GC_COL].to_numpy()},index=work.index)
    if y.nunique()<2 or xcl.nunique()<2:
        ret['fit_status']='no_class_variation'; return ret
    X=sm.add_constant(X,has_constant='add')
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            model=sm.Logit(y,X).fit(disp=False,maxiter=200)
        beta=float(model.params['in_cluster'])
        lower,upper=model.conf_int().loc['in_cluster'].tolist()
        ret.update(adjusted_logit_OR=float(np.exp(np.clip(beta,-700,700))),
                   adjusted_logit_p=float(model.pvalues['in_cluster']),
                   adjusted_logit_CI_lower=float(np.exp(np.clip(lower,-700,700))),
                   adjusted_logit_CI_upper=float(np.exp(np.clip(upper,-700,700))),
                   fit_status='ok' if model.mle_retvals.get('converged',False) else 'non_converged')
    except Exception as e:
        ret['fit_status']='failed:'+type(e).__name__
    return ret

def main():
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    root=Path(__file__).resolve().parent.parent
    p.add_argument('--herring',default=str(root/'data'/'consolidated_clusters.csv'))
    p.add_argument('--annotations',default=str(root/'data'/'gencode_v46_gene_length_gc_annotations.csv'))
    p.add_argument('--gene-lists',default=str(root/'data'/'asd_gene_sets_by_expression_definition_ALL_18.csv'))
    p.add_argument('--outdir',default=str(root/'results'/'submission'/'tableS6_leave_one_gene_out'))
    p.add_argument('--include-all',action='store_true',help='LOGO for all eligible Herring clusters, not only baseline FDR-significant enriched ones')
    p.add_argument('--refit-only',action='store_true',help='Use BH over new finite fits only, without the submission audit')
    a=p.parse_args()
    if not a.refit_only and any(x.split('=')[0] in ('--herring','--annotations','--gene-lists') for x in sys.argv[1:]):
        p.error('For custom inputs use --refit-only and a separate --outdir')
    if a.refit_only and a.outdir==p.get_default('outdir'):
        p.error('Choose a different --outdir for --refit-only')
    out=Path(a.outdir); out.mkdir(parents=True,exist_ok=True)
    sets,universe,clusters=load_data(a)
    baseline_rows=[]
    for group, genes in sets.items():
        for (cluster,trend),cluster_genes in clusters.items():
            baseline_rows.append(dict(expression_group=group,cluster=cluster,gene_trend=trend,
                                      **fit_one(universe,genes,cluster_genes)))
    baseline=pd.DataFrame(baseline_rows)
    baseline=pd.concat([adjust(baseline[baseline.expression_group==g],g,refit_only=a.refit_only) for g in sets],ignore_index=True)
    baseline.to_csv(out/'baseline_all_herring_tests.csv',index=False)
    print('Baseline FDR < .05 enriched:',baseline.query('adjusted_logit_FDR < 0.05 and adjusted_logit_OR > 1').groupby('expression_group').size().to_dict())

    selected=baseline if a.include_all else baseline[(baseline.adjusted_logit_FDR<0.05)&(baseline.adjusted_logit_OR>1)]
    import re
    safe = lambda value: re.sub(r'[^A-Za-z0-9_-]', '_', str(value))
    checkpoint_dir = out / 'checkpoints'
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    logo_parts = []
    for _, b in selected.iterrows():
        group, cluster, trend = b.expression_group, b.cluster, b.gene_trend
        checkpoint = checkpoint_dir / f'LOGO_{safe(group)}_{safe(cluster)}_{safe(trend)}.csv'
        rows = []
        for removed in sorted(clusters[(cluster, trend)]):
            stats = fit_one(universe, sets[group], clusters[(cluster, trend)], removed)
            rows.append(dict(expression_group=group, cluster=cluster, gene_trend=trend,
                             removed_gene=removed, removed_gene_is_ASD=removed in sets[group],
                             baseline_OR=b.adjusted_logit_OR, baseline_p=b.adjusted_logit_p,
                             baseline_FDR=b.adjusted_logit_FDR, **stats))
        part = pd.DataFrame(rows)
        part.to_csv(checkpoint, index=False)
        logo_parts.append(part)
        print('Completed:', group, cluster, trend, 'genes tested:', len(rows), flush=True)
    if not logo_parts:
        print('No selected clusters; baseline_all_herring_tests.csv saved.')
        return
    logo = pd.concat(logo_parts, ignore_index=True)
    logo.to_csv(out/'leave_one_gene_out_all_iterations.csv', index=False)

    summary=[]
    for (g,c,t),sub in logo.groupby(['expression_group','cluster','gene_trend']):
        b=baseline[(baseline.expression_group==g)&(baseline.cluster==c)&(baseline.gene_trend==t)].iloc[0]
        ok=sub[sub.fit_status=='ok']
        maxp=ok.loc[ok.adjusted_logit_p.idxmax()] if not ok.empty else None
        minOR=ok.loc[ok.adjusted_logit_OR.idxmin()] if not ok.empty else None
        summary.append(dict(expression_group=g,cluster=c,gene_trend=t,
            baseline_OR=b.adjusted_logit_OR,baseline_p=b.adjusted_logit_p,baseline_FDR=b.adjusted_logit_FDR,
            baseline_K=b.K_cluster_genes,baseline_overlap=b.x_overlap,
            n_gene_deletions=len(sub),n_fits_ok=len(ok),
            min_OR=ok.adjusted_logit_OR.min() if len(ok) else np.nan,
            max_OR=ok.adjusted_logit_OR.max() if len(ok) else np.nan,
            max_p=ok.adjusted_logit_p.max() if len(ok) else np.nan,
            n_raw_p_below_005=int((ok.adjusted_logit_p<.05).sum()),
            all_or_above_1=bool((ok.adjusted_logit_OR>1).all()) if len(ok) else False,
            gene_with_largest_p=maxp.removed_gene if maxp is not None else '',
            gene_with_smallest_OR=minOR.removed_gene if minOR is not None else ''))
        if not ok.empty:
            fig,ax=plt.subplots(figsize=(max(8,min(20,len(ok)*.12)),5))
            draw=ok.sort_values('adjusted_logit_OR').reset_index(drop=True)
            ax.errorbar(np.arange(len(draw)),draw.adjusted_logit_OR,
                        yerr=[np.maximum(0,draw.adjusted_logit_OR-draw.adjusted_logit_CI_lower),
                              np.maximum(0,draw.adjusted_logit_CI_upper-draw.adjusted_logit_OR)],
                        fmt='o',markersize=2.5,elinewidth=.5,alpha=.65)
            ax.axhline(b.adjusted_logit_OR,color='black',linestyle='--',linewidth=1,label='Baseline OR')
            ax.axhline(1,color='gray',linestyle=':',linewidth=1)
            ax.set_xticks([])
            ax.set_xlabel('One Herring cluster gene excluded per iteration (sorted by OR)')
            ax.set_ylabel('Adjusted OR (95% CI)')
            ax.set_title(f'{g}: {c} / {t} | {len(ok)}/{len(sub)} converged')
            ax.legend(loc='best'); fig.tight_layout()
            import re
            safe=lambda s:re.sub(r'[^A-Za-z0-9_-]','_',str(s))
            fig.savefig(out/f'LOGO_{safe(g)}_{safe(c)}_{safe(t)}.png',dpi=200)
            plt.close(fig)
    pd.DataFrame(summary).to_csv(out/'leave_one_gene_out_summary.csv',index=False)
    print('Saved outputs to',out.resolve(),flush=True)

if __name__=='__main__': main()
