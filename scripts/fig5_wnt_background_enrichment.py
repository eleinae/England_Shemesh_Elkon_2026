#!/usr/bin/env python3
"""Figure 5. Test two WNT terms in the DOMINO module against the STRING background."""
import argparse, csv, gzip, hashlib, json, math, re, sys, urllib.request, zipfile
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

URLS = {
 'network': 'https://raw.githubusercontent.com/Shamir-Lab/domino_web/11966f58d8000a0fa4f3f29da485a88e705da0fd/examples/networks/string.sif',
 'gaf': 'https://current.geneontology.org/annotations/gaf/HUMAN-uniprot.gaf.gz',
 'obo': 'https://current.geneontology.org/ontology/go-basic.obo',
 'hgnc': 'https://storage.googleapis.com/public-download-files/hgnc/tsv/tsv/hgnc_complete_set.txt',
}
TERMS = {'GO:0016055': 'Wnt signaling pathway',
         'GO:0035567': 'non-canonical Wnt signaling pathway'}
MODULE1 = '''ENSG00000162552 ENSG00000116729 ENSG00000111186 ENSG00000117500
ENSG00000100592 ENSG00000104290 ENSG00000108379 ENSG00000188487
ENSG00000148498 ENSG00000134245 ENSG00000139767 ENSG00000102981'''.split()

def ensg(s):
    return s.strip().split('.')[0]

def text_open(p):
    return gzip.open(p, 'rt', encoding='utf-8') if str(p).endswith('.gz') else open(p, encoding='utf-8')

def obtain(local, key, cache):
    if local:
        p = Path(local)
        if not p.is_file(): raise ValueError('Missing file: '+str(p))
        return p
    p = cache / URLS[key].rsplit('/', 1)[-1]
    if not p.exists():
        print('Downloading '+key+' (first run only)...', flush=True)
        tmp = p.with_name(p.name+'.partial')
        req = urllib.request.Request(URLS[key], headers={'User-Agent':'Wnt-background-analysis/1.0'})
        try:
            with urllib.request.urlopen(req, timeout=120) as src, tmp.open('wb') as dst:
                while True:
                    b=src.read(1024*1024)
                    if not b: break
                    dst.write(b)
            tmp.replace(p)
        except Exception:
            tmp.unlink(missing_ok=True)
            raise
    return p

def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1024*1024), b''): h.update(b)
    return h.hexdigest()

def write_csv(p, rows, fields):
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(rows)

def hypergeom(N,K,n,k):
    if not (0<=K<=N and 0<=n<=N and 0<=k<=min(n,K)): raise ValueError('Invalid counts')
    lo=max(0,n-(N-K)); hi=min(n,K)
    if k<=lo: return 1.0
    def lc(a,b): return math.lgamma(a+1)-math.lgamma(b+1)-math.lgamma(a-b+1)
    logs=[lc(K,x)+lc(N-K,n-x)-lc(N,n) for x in range(k,hi+1)]
    m=max(logs)
    return min(1.0,math.exp(m)*sum(math.exp(x-m) for x in logs))

def descendants(p):
    children=defaultdict(set); alt={}; names={}; head=[]; term=None
    def save(t):
        if not t or t.get('obsolete'): return
        g=t['id']; names[g]=t.get('name','')
        for a in t['alt']: alt[a]=g
        for parent in t['parents']: children[parent].add(g)
    with text_open(p) as f:
        for raw in f:
            l=raw.strip()
            if l.startswith('['):
                save(term); term={'parents':[],'alt':[]} if l=='[Term]' else None
            elif term is None:
                if l.startswith(('data-version:','date:')): head.append(l)
            elif l.startswith('id: '): term['id']=l[4:]
            elif l.startswith('name: '): term['name']=l[6:]
            elif l.startswith('alt_id: '): term['alt'].append(l[8:])
            elif l=='is_obsolete: true': term['obsolete']=True
            elif l.startswith('is_a: '): term['parents'].append(l[6:].split()[0])
            elif l.startswith('relationship: part_of '): term['parents'].append(l.split()[2])
        save(term)
    sets={}
    for root in TERMS:
        if root not in names: raise ValueError('GO term missing or obsolete: '+root)
        seen={root}; stack=[root]
        while stack:
            for child in children[stack.pop()]:
                if child not in seen: seen.add(child); stack.append(child)
        sets[root]=seen
    return sets,alt,head

def main():
    ap=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    root=Path(__file__).resolve().parent.parent
    ap.add_argument('--clusters', '--consolidated-clusters', dest='clusters', default=str(root/'data'/'consolidated_clusters.csv'),
                    help='Herring consolidated_clusters.csv (G13 is extracted automatically); also accepts extracted G13 CSV')
    ap.add_argument('--domino-zip',help='DOMINO results ZIP archive')
    ap.add_argument('--module-number',type=int,default=1)
    ap.add_argument('--module-file',default=str(root/'data'/'fig5_domino_wnt_module_ensg.txt'),help='DOMINO module genes, one ENSG ID per line (default: Figure 5 module)')
    for k in URLS: ap.add_argument('--'+k,help='Local '+k+' file; overrides download')
    ap.add_argument('--out',default=str(root/'results'/'fig5_wnt'))
    args=ap.parse_args()
    if args.domino_zip: args.module_file=None
    out=Path(args.out); out.mkdir(parents=True,exist_ok=True); cache=out/'sources'; cache.mkdir(exist_ok=True)
    for label, value in [('cluster CSV', args.clusters), ('DOMINO ZIP', args.domino_zip),
                         ('module file', args.module_file)]:
        if value and not Path(value).is_file():
            ap.error(f'{label} not found: {value!r}. Current folder: {Path.cwd()}. '
                     'The cluster input is consolidated_clusters.csv.')
    with open(args.clusters,newline='',encoding='utf-8-sig') as f:
        rows=list(csv.DictReader(f))
    required={'Genes','gene_name','gene_trend','tissue_trajectory'}
    if not rows or not required.issubset(rows[0]): raise ValueError('Required CSV columns: '+str(required))
    cluster={ensg(r['Genes']):r['gene_name'] for r in rows
             if r['tissue_trajectory'].strip()=='F L5-6_TLE4' and r['gene_trend'].strip()=='G13'}
    if not cluster: raise ValueError('No F L5-6_TLE4 / G13 genes found')
    selected=[r for r in rows if r['tissue_trajectory'].strip()=='F L5-6_TLE4'
              and r['gene_trend'].strip()=='G13']
    write_csv(out/'L5-6_TLE4_G13_extracted.csv', selected, list(rows[0]))
    print(f'Extracted {len(cluster)} unique G13 genes from {args.clusters}', flush=True)
    paths={k:obtain(getattr(args,k),k,cache) for k in URLS}
    nodes=set()
    with text_open(paths['network']) as f:
        for line in f:
            t=line.split()
            if len(t)>=2 and re.fullmatch(r'ENSG\d+(?:\.\d+)?',t[0]) and re.fullmatch(r'ENSG\d+(?:\.\d+)?',t[-1]):
                nodes.update((ensg(t[0]),ensg(t[-1])))
    if not nodes: raise ValueError('Network must have Ensembl gene IDs in first/last columns')
    background=set(cluster)&nodes
    if args.domino_zip:
        suffix='/go/module_genes_'+str(args.module_number)+'.txt'
        with zipfile.ZipFile(args.domino_zip) as z:
            found=[x for x in z.namelist() if x.endswith(suffix)]
            if len(found)!=1: raise ValueError('Module file missing/ambiguous in ZIP: '+suffix)
            raw=z.read(found[0]).decode().splitlines()
    elif args.module_file: raw=Path(args.module_file).read_text().splitlines()
    else: raw=MODULE1
    module={ensg(x) for x in raw if x.strip()}
    if not module or any(not re.fullmatch(r'ENSG\d+',x) for x in module):
        raise ValueError('Module requires ENSG gene IDs, not symbols')
    sample=module&background
    if not sample: raise ValueError('No module genes within background')
    uni=defaultdict(set); approved=defaultdict(set); aliases=defaultdict(set); hgnc_names={}
    with text_open(paths['hgnc']) as f:
        reader=csv.DictReader(f,delimiter='\t')
        for r in reader:
            g=ensg(r.get('ensembl_gene_id',''))
            if not g or r.get('status')!='Approved': continue
            hgnc_names[g]=r['symbol']; approved[r['symbol']].add(g)
            for x in r.get('uniprot_ids','').split('|'):
                if x: uni[x].add(g)
            for key in ('prev_symbol','alias_symbol'):
                for x in r.get(key,'').split('|'):
                    if x: aliases[x].add(g)
    termsets,alt,obohead=descendants(paths['obo'])
    wnt={t:set() for t in TERMS}; annotated=set(); maptypes=defaultdict(set); gafhead=[]
    ambiguous=set(); unresolved=set()
    with text_open(paths['gaf']) as f:
        for line in f:
            if line.startswith('!'):
                if len(gafhead)<40: gafhead.append(line.strip())
                continue
            r=line.rstrip('\n').split('\t')
            if len(r)<15 or 'taxon:9606' not in r[12].split('|') or 'NOT' in r[3].split('|') or r[6]=='ND': continue
            accession=r[1].split('-')[0]; symbol=r[2]
            cand=uni.get(accession,set()); how='HGNC_UniProt'
            if not cand: cand=approved.get(symbol,set()); how='HGNC_approved_symbol'
            if not cand: cand=aliases.get(symbol,set()); how='HGNC_previous_or_alias_symbol'
            if len(cand)!=1:
                (ambiguous if cand else unresolved).add(symbol); continue
            g=next(iter(cand)); annotated.add(g); maptypes[g].add(how)
            go=alt.get(r[4],r[4])
            for root,terms in termsets.items():
                if go in terms: wnt[root].add(g)
    N=len(background); n=len(sample); results=[]
    for root,label in TERMS.items():
        w=wnt[root]&background; overlap=sample&w; K=len(w); k=len(overlap)
        p=hypergeom(N,K,n,k)
        results.append(dict(GO_ID=root,term=label,N_background=N,K_Wnt_background=K,
                            n_module_in_background=n,k_overlap=k,p_value=p,
                            fold_enrichment=(k/n)/(K/N) if K else '',
                            overlap_symbols=';'.join(sorted(hgnc_names.get(g,cluster[g]) for g in overlap))))
        write_csv(out/(root.replace(':','_')+'_background_genes.csv'),
                  [{'ensembl_id':g,'symbol':hgnc_names.get(g,cluster[g]),'in_module':g in sample} for g in sorted(w)],
                  ['ensembl_id','symbol','in_module'])
    for r in results: r['p_bonferroni_two_terms']=min(1,2*r['p_value'])
    write_csv(out/'enrichment_results.csv',results,list(results[0]))
    membership=[]
    for g in sorted(set(cluster)|module):
        membership.append(dict(ensembl_id=g,input_symbol=cluster.get(g,''),HGNC_symbol=hgnc_names.get(g,''),
          in_G13=g in cluster,in_STRING=g in nodes,in_background=g in background,in_module=g in module,
          included_module_gene=g in sample,has_positive_GO_annotation=g in annotated,
          mapping_route=';'.join(sorted(maptypes[g])),
          Wnt=g in wnt['GO:0016055'],noncanonical_Wnt=g in wnt['GO:0035567']))
    write_csv(out/'gene_membership_audit.csv',membership,list(membership[0]))
    manifest=dict(timestamp_UTC=datetime.now(timezone.utc).isoformat(),python=sys.version,command=sys.argv,
       sources={k:dict(path=str(p.resolve()),download_URL=URLS[k] if not getattr(args,k) else None,
                       SHA256=sha(p)) for k,p in paths.items()},
       clusters_SHA256=sha(args.clusters),script_SHA256=sha(__file__),
       module_input_SHA256=sha(args.domino_zip or args.module_file) if (args.domino_zip or args.module_file) else None,
       GO_ontology_header=obohead,GAF_header=gafhead,
       counts=dict(G13=len(cluster),STRING=len(nodes),background=N,module_total=len(module),
                   module_retained=n,module_excluded=len(module-sample),
                   background_with_mapped_positive_GO=len(background&annotated)),
       ambiguous_GAF_symbols=sorted(ambiguous),unresolved_GAF_symbols=sorted(unresolved),
       excluded_module_ENSG=sorted(module-sample),
       rules=['GO is_a and part_of descendants included; regulates edges excluded',
              'Positive human annotations, all evidence except ND; NOT rows excluded',
              'HGNC unambiguous mapping only',
              'Unannotated background genes retained in N',
              'Conditional descriptive ORA; does not adjust for DOMINO/module/term selection'])
    (out/'run_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps(manifest['counts'],indent=2))
    for r in results: print(r)
    print('Saved results and gene-level audit to '+str(out.resolve()))

if __name__=='__main__':
    main()