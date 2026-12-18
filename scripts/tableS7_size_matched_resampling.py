#!/usr/bin/env python3
"""Table S7. Compare observed enrichment with random sets of 43 genes."""
import argparse, warnings
from pathlib import Path
import numpy as np, pandas as pd, statsmodels.api as sm

warnings.filterwarnings('ignore')
TRENDS = ['G1', 'G2', 'G3', 'G4', 'G5', 'G6', 'G7', 'G8', 'G9', 'G10', 'G11', 'G12', 'G13', 'G14']
TARGET = ('F L5-6_TLE4', 'G7')
LABELS = {'Invitae_Brain_Malformation_Pane': 'Brain malformations', 'Schizophrenia_CurrentRecommende': 'Schizophrenia',
          'CHD': 'Congenital heart defects', 'OncoKB_Cancer': 'Cancer', 'Epilepsy_Bahlo': 'Epilepsy',
          'Intellectual_disability_HP0001249': 'Intellectual disability', 'Parkinsons': "Parkinson's disease"}


def clean(s):
    return s.astype(str).str.strip().str.upper().str.replace(' ', '', regex=False)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    root = Path(__file__).resolve().parent.parent; D = root / 'data'
    ap.add_argument('--clusters', default=str(D / 'consolidated_clusters.csv'))
    ap.add_argument('--annotations', default=str(D / 'gencode_v46_gene_length_gc_annotations.csv'))
    ap.add_argument('--loeuf', default=str(D / 'genes_with_LOEUF_decile_and_tissues_count3.csv'),
                    help='gene, decile (0 = lowest) and tissue_count columns')
    ap.add_argument('--asd-lists', default=str(D / 'asd_gene_sets_by_expression_definition_ALL_18.csv'))
    ap.add_argument('--asd-definition', default='strict_TPM0.3_cutoff35')
    ap.add_argument('--disease-lists', default=str(D / 'comparator_disease_gene_lists.xlsx'))
    ap.add_argument('--epilepsy', default=str(D / 'bahlolab_EpilepsyGenes_v2024-09.tsv'))
    ap.add_argument('--id-list', default=str(D / 'genes_for_HP_0001249.tsv'))
    ap.add_argument('--null-draws', type=int, default=10000); ap.add_argument('--comparator-draws', type=int, default=2000)
    ap.add_argument('--seed', type=int, default=20261129)
    ap.add_argument('--out', default=str(root / 'results' / 'tableS7_size_matched_resampling'))
    a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    h = pd.read_csv(a.clusters); h['gene_name'] = clean(h.gene_name)
    h = h[h.gene_trend.isin(TRENDS)].copy(); h['tissue_trajectory'] = h.tissue_trajectory.str.strip()
    ann = pd.read_csv(a.annotations); ann['gene_name'] = clean(ann.gene_name)
    for c in ['merged_cds_length', 'gene_gc_cds']:
        ann[c] = pd.to_numeric(ann[c], errors='coerce')
    ann = ann.dropna(subset=['merged_cds_length', 'gene_gc_cds']).sort_values('gene_name').drop_duplicates('gene_name')
    ann = ann[ann.gene_name.isin(h.gene_name)]
    names = list(ann.gene_name); idx = {g: i for i, g in enumerate(names)}; U = set(names)
    cov = np.column_stack([np.log10(ann.merged_cds_length.clip(lower=1)), ann.gene_gc_cds])
    cov = (cov - cov.mean(0)) / cov.std(0)
    tg = set(h[(h.tissue_trajectory == TARGET[0]) & (h.gene_trend == TARGET[1])].gene_name) & U
    member = np.array([g in tg for g in names], float)
    X = np.column_stack([np.ones(len(names)), member, cov])

    def fit(genes):
        y = np.zeros(len(names)); y[[idx[g] for g in genes]] = 1; k = int(y @ member)
        if k == 0:
            return 0.0, 1.0, 0
        try:
            r = sm.Logit(y, X).fit(disp=0, maxiter=200)
            return float(np.exp(r.params[1])), float(r.pvalues[1]), k
        except Exception:
            return np.nan, np.nan, k

    L = pd.read_csv(a.loeuf); L['gene'] = clean(L.gene); low = L[L.decile == 0]
    low_all = set(low.gene) & U; low_nu = set(low[low.tissue_count < 35].gene) & U
    wide = pd.read_csv(a.asd_lists)
    asd = {'broad': set(clean(wide[a.asd_definition + '_broad_gene'].dropna())) & low_all,
           'nonubiq': set(clean(wide[a.asd_definition + '_narrow_gene'].dropna())) & low_all}
    raw = {k: set(clean(v.gene_symbol.dropna())) for k, v in pd.read_excel(a.disease_lists, sheet_name=None).items()
           if 'gene_symbol' in v}
    e = pd.read_csv(a.epilepsy, sep='\t'); e.columns = e.columns.str.strip(); raw['Epilepsy_Bahlo'] = set(clean(e.Gene.dropna()))
    d = pd.read_csv(a.id_list, sep='\t'); d.columns = d.columns.str.strip()
    raw['Intellectual_disability_HP0001249'] = set(clean(d['name'].dropna()))
    disease = {k: raw[k] & low_all for k in LABELS if k in raw}

    n = len(asd['nonubiq']); OR0, P0, K0 = fit(asd['nonubiq'])
    print(f'Background {len(names)} genes; target program {len(tg)} genes; '
          f'non-ubiquitous ASD n = {n}, overlap {K0}, OR = {OR0:.2f}, p = {P0:.2e}')

    pools = [('Null', 'All lowest-LOEUF genes', low_all, a.null_draws),
             ('Null', 'Non-ubiquitous lowest-LOEUF genes', low_nu, a.null_draws)]
    for k, lab in LABELS.items():
        if len(disease.get(k, ())) >= n:
            pools.append(('Comparator subsampled', lab, disease[k], a.comparator_draws))

    summary, draws = [], []
    for kind, lab, pool, B in pools:
        pool = sorted(pool)
        rng = np.random.default_rng([a.seed, sum(map(ord, lab))])
        res = np.array([fit(list(rng.choice(pool, n, replace=False))) for _ in range(B)])
        o, p, kk = res[:, 0], res[:, 1], res[:, 2]
        hit = int(np.sum(o >= OR0))
        summary.append({'analysis': kind, 'gene_pool': lab, 'pool_size': len(pool), 'set_size': n, 'draws': B,
                        'median_overlap': float(np.median(kk)), 'draws_overlap_ge_observed': int(np.sum(kk >= K0)),
                        'median_OR': float(np.nanmedian(o)), 'OR_95th_percentile': float(np.nanpercentile(o, 95)),
                        'OR_99th_percentile': float(np.nanpercentile(o, 99)), 'max_OR': float(np.nanmax(o)),
                        'fraction_nominal_p_lt_0.05': float(np.mean(p < .05)),
                        'draws_OR_ge_observed': hit, 'empirical_p': (hit + 1) / (B + 1),
                        'observed_ASD_OR': OR0, 'observed_ASD_overlap': K0, 'observed_ASD_p': P0})
        draws.append(pd.DataFrame({'gene_pool': lab, 'draw': np.arange(1, B + 1), 'overlap': kk, 'adjusted_OR': o, 'nominal_p': p}))
        s = summary[-1]
        print(f"{lab}: median OR {s['median_OR']:.2f}, 99th pct {s['OR_99th_percentile']:.2f}, max {s['max_OR']:.2f}, "
              f"OR >= observed in {hit}/{B} (empirical p = {s['empirical_p']:.1e})", flush=True)
    pd.DataFrame(summary).to_csv(out / 'comparator_resampling_summary.csv', index=False)
    pd.concat(draws).to_csv(out / 'comparator_resampling_draws.csv', index=False)


if __name__ == '__main__':
    main()
