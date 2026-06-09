# England, Shemesh & Elkon 2026 — ASD coding and noncoding de novo variant enrichment

Analysis code for the manuscript *"Coding and noncoding de novo variation converge
on developmental trajectories of cortical layer 5–6 neurons in ASD"*
(England EM, Shemesh S, Elkon R; Tel Aviv University).

The repository integrates coding and promoter de novo variants (DNVs) with
cell-type–resolved transcriptional programs of human cortical development to test
whether ASD genetic risk converges on specific neuronal lineages and developmental
time windows. It reproduces all main and supplementary figures and the
supplementary results tables.

## Repository layout

```
.
├── scripts/        analysis scripts (one or more per figure)
├── data/           input files (flat directory; see Data dependencies)
├── results/        figures and summary tables written by the scripts
├── requirements.txt
└── README.md
```

## Figure → script map

| Output | Script |
|--------|--------|
| Figure 1 (expression breadth vs LOEUF) | `scripts/fig1_expression_breadth_loeuf.py` |
| Figure 2A (broad/narrow DNV enrichment) | `scripts/fig2a_broad_narrow_enrichment.py` |
| Figure 2B (syndromic classification) | `scripts/fig2b_syndromic_enrichment.py` |
| Figure 3 + Tables S3, S4 (coding-DNV trajectory enrichment) | `scripts/fig3_tableS3_S4_asd_trajectory_enrichment.py` |
| Figure 4 (promoter-DNV trajectory enrichment) | `scripts/fig4_promoter_dnv_trajectory_enrichment.py` |
| Figure 5 (WNT network) | input genes from `scripts/generate_domino_input_genes.py`; network built and rendered on the DOMINO web server |
| Supp. Figure 1 (coding-DNV LOEUF burden) | `scripts/figS1_coding_dnv_burden.py` |
| Supp. Figure 2 (DOMINO modules, broad/narrow) | input genes from `scripts/generate_domino_input_genes.py`; modules built and rendered on the DOMINO web server |
| Supp. Figure 3 + Table S6 (disease gene-set enrichment) | `scripts/figS3_tableS6_disease_trajectory_enrichment.py` |
| Supp. Figure 4 (Polioudakis & Loo cross-dataset validation) | `scripts/figS4_promoter_dnv_crossdataset_enrichment.py` |

Two helper scripts prepare inputs used above:

| Helper | Purpose |
|--------|---------|
| `scripts/annotate_nakamura_promoters.py` | Annotates Nakamura promoter DNVs against GENCODE v46 TSSs (strict 2 kb window, distance to TSS, promoter GC). Produces the input to `fig4_promoter_dnv_trajectory_enrichment.py`. |
| `scripts/gene_length_gc_annotations.py` | Computes per-gene CDS length and GC content from GENCODE v46 + hg38, used as covariates in the coding-variant enrichment. |

Figure 5 and Supplementary Figure 2 are network analyses run on the
[DOMINO web server](https://domino.cs.tau.ac.il) using the STRING v11
protein–protein interaction network. The scripts here only generate the gene
lists uploaded to DOMINO; the network images are exported from the DOMINO
interface.

## Method summary

Enrichment is tested for each Herring cell-type trajectory × kinetic-program gene
set. The unit of analysis differs by variant class:

- **Coding analyses (Figure 3, Supp. Figure 3):** gene-level. A gene is treated as
  ASD- (or disease-) associated if it harbors a loss-of-function DNV in probands;
  enrichment of these genes within each trajectory gene set is tested by
  covariate-adjusted logistic regression (covariates: log10 CDS length and CDS GC
  content).
- **Promoter analyses (Figure 4, Supp. Figure 4):** variant-level. The outcome is
  the case/control status of each promoter DNV; the predictor is whether the
  variant's gene belongs to the tested gene set (covariates: promoter GC content
  and distance to TSS).

Only trajectory × kinetic-program combinations containing at least five genes in
the relevant gene universe are tested (185 combinations for the coding analyses;
174 for the promoter analysis, which uses the Nakamura promoter gene universe).
Benjamini–Hochberg FDR correction is applied separately within each analysis.

## Setup

```bash
pip install -r requirements.txt
```

`annotate_nakamura_promoters.py` additionally requires `pyfaidx`.

## Data dependencies

All input files live directly in `data/` (flat, no subdirectories). Large
reference files (the GTEx matrix, the GENCODE GTF, the hg38 FASTA, the gnomAD
constraint table) are not redistributed here and must be downloaded from their
original sources.

| File in `data/` | Description | Source |
|-----------------|-------------|--------|
| `De_novo_variants_of_cases_and_control_..._25_02_25.csv` | Satterstrom et al. coding DNVs (cases and siblings) | Satterstrom et al. 2020, Cell |
| `s2.xlsx`, `s2_nakamura_annotated_promoter_context_hg38_strict2kb.csv` | Nakamura et al. promoter DNVs (raw and annotated) | Nakamura et al. 2024, Cell Genomics |
| `supplementary_dataset_11_full_constraint_metrics.tsv` | gnomAD v2 LOEUF constraint metrics | Karczewski et al. 2020, Nature |
| `genes_with_LOEUF_decile_and_tissues_count3.csv` | Per-gene LOEUF decile + GTEx expression-breadth (tissue count) | Derived (gnomAD v2 + GTEx v8) |
| `GTEx_Analysis_2017-06-05_v8_RNASeQCv1.1.9_gene_median_tpm.gct` | GTEx v8 median TPM per tissue | GTEx Consortium |
| `SFARI-Gene_genes_05-01-2026release_05-06-2026export.csv` | SFARI Gene database export | SFARI Gene (release 05-01-2026, exported 05-06-2026) |
| `consolidated_clusters.csv` | Herring trajectory × kinetic-program gene sets | Herring et al. 2022, Cell |
| `NIHMS1534343-supplement-6.xlsx` | Polioudakis mid-gestation marker genes | Polioudakis et al. 2019, Neuron |
| `41467_2018_8079_MOESM3_ESM.xlsx` | Loo mouse developmental gene programs | Loo et al. 2019, Nat Commun |
| `mgi_mouse_human_mapping.rpt` | MGI mouse–human homology | Mouse Genome Informatics |
| `gencode_v46_gene_length_gc_annotations.csv` | Per-gene CDS length / GC (produced by `gene_length_gc_annotations.py`) | Derived (GENCODE v46 + hg38) |
| `schizophrenia_curr_rec_table1.csv` | Schizophrenia gene list | Butler et al. 2016, Am J Med Genet B |
| `human_chd_genes.csv` | Congenital heart defect genes | Richter et al. 2020, Nat Genet |
| `rare_genes_gene4pd.txt` | Parkinson's disease genes | Gene4PD |
| `alzheimers_larger_list.xlsx` | Alzheimer's disease genes | NIAGADS/ADSP |
| `ONCO_KB_cancerGeneList.tsv` | Cancer genes | OncoKB |
| Brain malformation genes | Invitae Brain Malformations Panel (test code 55006) | Invitae |

External reference downloads (not in repo):

- GENCODE v46 GTF — <https://www.gencodegenes.org/human/release_46.html>
- hg38 genome FASTA — <https://hgdownload.soe.ucsc.edu/goldenPath/hg38/bigZips/>

## Running the analyses

Most scripts use paths relative to their own location (`data/` for inputs,
`results/` for outputs) and take no arguments:

```bash
python scripts/fig1_expression_breadth_loeuf.py
python scripts/fig2a_broad_narrow_enrichment.py
python scripts/fig2b_syndromic_enrichment.py
python scripts/fig3_tableS3_S4_asd_trajectory_enrichment.py
python scripts/fig4_promoter_dnv_trajectory_enrichment.py
python scripts/figS1_coding_dnv_burden.py
python scripts/figS3_tableS6_disease_trajectory_enrichment.py
python scripts/generate_domino_input_genes.py
```

Three scripts take command-line arguments. The two annotation helpers require
the large reference files to be supplied explicitly:

```bash
python scripts/gene_length_gc_annotations.py \
    --gtf gencode.v46.annotation.gtf --fasta hg38.fa \
    --out data/gencode_v46_gene_length_gc_annotations.csv

python scripts/annotate_nakamura_promoters.py \
    --nakamura s2_nakamura.csv --gtf gencode.v46.annotation.gtf \
    --fasta hg38.fa --outdir data/

python scripts/figS4_promoter_dnv_crossdataset_enrichment.py --data-dir data --out-dir results
```

Suggested order when starting from raw inputs: run `gene_length_gc_annotations.py`
and `annotate_nakamura_promoters.py` first to produce the annotation files, then
the figure scripts. The promoter trajectory script (Figure 4) consumes the
strict-2 kb annotated file produced by `annotate_nakamura_promoters.py`.

## Citation

If you use this code, please cite the manuscript (England, Shemesh & Elkon, 2026).
