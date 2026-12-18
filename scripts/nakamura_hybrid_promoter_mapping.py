#!/usr/bin/env python3
"""Prioritize canonical TSS matches within the 2 kb promoter window."""
import argparse
import gzip
import re
from pathlib import Path

import numpy as np
import pandas as pd
from pyfaidx import Fasta

SCRIPT_DIR = Path(__file__).resolve().parent
DATA_DIR = SCRIPT_DIR.parent / "data"

def attrs(s):
    return dict(re.findall(r'([A-Za-z_][A-Za-z_0-9]*)\s+"([^"]*)"',s))

def norm_gid(s):
    return str(s).split('.')[0] if pd.notna(s) else ''

def canon_map(gtf,tag='Ensembl_canonical'):
    records={}
    open_fn=gzip.open if str(gtf).endswith('.gz') else open
    with open_fn(gtf,'rt') as f:
        for line in f:
            if line.startswith('#'): continue
            a=line.rstrip('\n').split('\t')
            if len(a)!=9 or a[2]!='transcript' or f'tag "{tag}"' not in a[8]:continue
            att=attrs(a[8]); gid=norm_gid(att.get('gene_id',''))
            if not gid:continue
            records.setdefault(gid,[]).append((a[0],a[6],int(a[3] if a[6]=='+' else a[4]),att.get('transcript_id','')))
    dup=[g for g,v in records.items() if len(v)!=1]
    if dup:raise ValueError(f'Ambiguous canonical transcripts for {len(dup)} genes, e.g. {dup[:5]}')
    return {g:v[0] for g,v in records.items()}


def main():
    ap=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--nearest-input',default=str(DATA_DIR/'s2_nakamura_annotated_promoter_context_hg38_strict2kb.csv'))
    ap.add_argument('--candidates',default=str(DATA_DIR/'s2_nakamura_tss_candidate_matches_qc.csv'))
    ap.add_argument('--gtf',required=True,help='GENCODE v46 hg38 GTF (.gtf or .gtf.gz)')
    ap.add_argument('--fasta',required=True,help='hg38 genome FASTA')
    ap.add_argument('--outdir',default=str(DATA_DIR))
    ap.add_argument('--canonical-tag',default='Ensembl_canonical')
    args=ap.parse_args()
    for f in [args.nearest_input,args.candidates,args.gtf,args.fasta]:
        if not Path(f).is_file():ap.error('File not found: '+str(f))
    out=Path(args.outdir);out.mkdir(parents=True,exist_ok=True)
    df=pd.read_csv(args.nearest_input,low_memory=False)
    candidates=pd.read_csv(args.candidates,low_memory=False)
    must=['variant_id','gene_id','chr','pos','case','gene_symbol']
    if any(c not in df for c in must):raise ValueError('nearest-input missing columns: '+str(set(must)-set(df.columns)))
    cm=canon_map(args.gtf,args.canonical_tag)
    print('Nearest-TSS rows',len(df),'case/sibling',df.case.value_counts(dropna=False).to_dict(),flush=True)
    df['gid_norm']=df.gene_id.map(norm_gid)
    candidates['gid_norm']=candidates.annotated_gene_id.map(norm_gid)
    candidates['distance']=pd.to_numeric(candidates.candidate_dist_to_tss_upstream,errors='coerce')
    candidates=candidates[candidates.variant_in_strict_2kb_promoter.eq(1) & candidates.distance.between(1,2000)].copy()
    candidates['candidate_tss']=pd.to_numeric(candidates.candidate_tss,errors='coerce')
    candidates['canonical_tx']=candidates.gid_norm.map(lambda x:cm[x][3] if x in cm else None)
    candidates['canonical_tss']=candidates.gid_norm.map(lambda x:cm[x][2] if x in cm else np.nan)
    candidates['canonical_chrom']=candidates.gid_norm.map(lambda x:cm[x][0] if x in cm else None)
    candidates['canonical_strand']=candidates.gid_norm.map(lambda x:cm[x][1] if x in cm else None)
    candidates['is_canonical']=(candidates.candidate_tss.eq(candidates.canonical_tss)&
       candidates.candidate_strand.eq(candidates.canonical_strand)&
       candidates.chr.astype(str).str.removeprefix('chr').eq(candidates.canonical_chrom.astype(str).str.removeprefix('chr')))
    candidates['priority']=(~candidates.is_canonical).astype(int)
    candidates=candidates.sort_values(['variant_id','gid_norm','priority','distance','candidate_transcript_id'])
    picked=candidates.drop_duplicates(['variant_id','gid_norm'])
    print('Unique variant-gene eligible candidate pairs',len(picked),flush=True)
    match_cols=['variant_id','gid_norm']
    before=len(df)
    df=df.merge(picked[match_cols+['candidate_transcript_id','candidate_strand','candidate_tss',
        'distance','candidate_promoter_start','candidate_promoter_end','is_canonical']],
        on=match_cols,how='left',validate='many_to_one')
    assert len(df)==before
    if df.candidate_tss.isna().any():
        missing=df[df.candidate_tss.isna()]
        missing.to_csv(out/'unmatched_nearest_rows.csv',index=False)
        raise ValueError(f'{len(missing)} nearest-TSS rows lacked eligible candidate matches; inspect unmatched_nearest_rows.csv.')
    df['assignment_type']=np.where(df.is_canonical,'canonical','alternative_rescue')
    fa=Fasta(args.fasta,as_raw=True,sequence_always_upper=True)
    keys=set(fa.keys())
    cache={}
    def gc_of(row):
        chrom=str(row['chr']);strand=row['candidate_strand'];tss=int(row['candidate_tss'])
        key=(chrom,strand,tss)
        if key in cache:return cache[key]
        chrom2=chrom if chrom in keys else (chrom[3:] if chrom.startswith('chr') else 'chr'+chrom)
        left=tss-2000 if strand=='+' else tss+1
        right=tss-1 if strand=='+' else tss+2000
        if chrom2 not in keys or left<1:cache[key]=np.nan;return np.nan
        seq=str(fa[chrom2][left-1:right]).upper()
        cache[key]=(seq.count('G')+seq.count('C'))/2000 if len(seq)==2000 else np.nan
        return cache[key]
    unique_tss=df[['chr','candidate_strand','candidate_tss']].drop_duplicates().copy()
    unique_tss['hybrid_promoter_gc']=unique_tss.apply(gc_of,axis=1)
    df=df.merge(unique_tss,on=['chr','candidate_strand','candidate_tss'],validate='many_to_one')
    df['hybrid_dist_to_tss_upstream']=df['distance']
    usable=df.hybrid_promoter_gc.notna() & df.case.notna()
    df['hybrid_used_in_model']=usable
    df.to_csv(out/'hybrid_variant_assignments.csv',index=False)
    summary=df.groupby(['case','assignment_type'],dropna=False).size().rename('n').reset_index()
    summary.to_csv(out/'hybrid_retention_summary.csv',index=False)
    print(summary.to_string(index=False),flush=True)
    if usable.sum()!=len(df):raise ValueError('Not all nearest-TSS variants were usable after mapping. Check FASTA and input.')
    model=df.copy()
    model['promoter_gc']=model.hybrid_promoter_gc
    model['dist_to_tss_upstream']=model.hybrid_dist_to_tss_upstream
    model.to_csv(out/'nakamura_hybrid_promoter_model_input.csv',index=False)
    print('Saved files to',out.resolve(),flush=True)


if __name__=='__main__':
    main()
