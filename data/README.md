# Input files

## Included

| File | Source or use |
| --- | --- |
| [coding_zero_overlap_audit.csv](coding_zero_overlap_audit.csv) | Zero-overlap p-values used to reproduce BH ranks for Figure 3, Figure S4 and Table S6 |
| [consolidated_clusters.csv](consolidated_clusters.csv) | Herring et al. (2022) cortical developmental programs |
| [gencode_v46_gene_length_gc_annotations.csv](gencode_v46_gene_length_gc_annotations.csv) | GENCODE v46 CDS length and GC content |
| [genes_with_LOEUF_decile_and_tissues_count3.csv](genes_with_LOEUF_decile_and_tissues_count3.csv) | gnomAD v2.1.1 LOEUF deciles and GTEx v8 tissue counts |
| [asd_broad_genes.csv](asd_broad_genes.csv), [asd_nonubiquitous_genes.csv](asd_nonubiquitous_genes.csv) | Satterstrom et al. (2020) ASD gene sets by expression breadth |
| [asd_gene_sets_by_expression_definition_ALL_18.csv](asd_gene_sets_by_expression_definition_ALL_18.csv) | ASD gene sets for all 18 expression definitions |
| [s2_nakamura_annotated_promoter_context_hg38_strict2kb.csv](s2_nakamura_annotated_promoter_context_hg38_strict2kb.csv), [s2_nakamura_tss_candidate_matches_qc.csv](s2_nakamura_tss_candidate_matches_qc.csv) | Nakamura et al. (2024) promoter annotations |
| [nakamura_hybrid_promoter_model_input.csv](nakamura_hybrid_promoter_model_input.csv) | Nakamura et al. (2024) hybrid promoter assignments |
| [comparator_disease_gene_lists.xlsx](comparator_disease_gene_lists.xlsx) | Invitae, Gene4PD, Butler et al., Richter et al. and OncoKB |
| [bahlolab_EpilepsyGenes_v2024-09.tsv](bahlolab_EpilepsyGenes_v2024-09.tsv) | Epilepsy genes |
| [genes_for_HP_0001249.tsv](genes_for_HP_0001249.tsv) | Intellectual disability genes (HPO HP:0001249) |
| [broad](sfari_lowest_LOEUF_broad_genes_for_DOMINO.txt), [nonubiquitous](sfari_lowest_LOEUF_nonubiquitous_genes_for_DOMINO.txt), [pooled](sfari_lowest_LOEUF_pooled_genes_for_DOMINO.txt) | Supp. Fig. S3 DOMINO inputs (489, 118 and 607 genes) |
| [G13_promoter_driver_genes_domino_input.txt](G13_promoter_driver_genes_domino_input.txt) | Candidate driver genes by symbol from `generate_domino_input_genes.py` |
| [fig5_domino_active_ensg.txt](fig5_domino_active_ensg.txt) | Original Figure 5 DOMINO input (Ensembl IDs) |
| [fig5_domino_wnt_module_ensg.txt](fig5_domino_wnt_module_ensg.txt) | The 12 genes of the Figure 5 DOMINO module |

## External

| File | Used by | Source |
|------|---------|--------|
| `De_novo_variants_of_cases_and_control_from_Novel_genes_for_autism_implicate_both_excitatory_and_inhibitory_cell_lineages_in_risk_25_02_25.csv` | Figs. 2A, S1 and S2 | Satterstrom et al. 2020, Cell |
| `supplementary_dataset_11_full_constraint_metrics.tsv` | Figs. 1, 2A, S1 and S2 | Karczewski et al. 2020, Nature ([gnomAD v2.1.1](https://gnomad.broadinstitute.org/downloads)) |
| `GTEx_Analysis_2017-06-05_v8_RNASeQCv1.1.9_gene_median_tpm.gct` | Figs. 1, 2A, S1 and S2 | [GTEx Consortium](https://gtexportal.org/home/downloads/adult-gtex/bulk_tissue_expression) (v8) |
| `SFARI-Gene_genes_05-01-2026release_05-06-2026export.csv` | Fig. 2B | SFARI Gene |
| `s2.xlsx` | `generate_domino_input_genes.py` | Nakamura et al. 2024, Cell Genomics |
| `NIHMS1534343-supplement-6.xlsx` | Supp. Fig. S8A | Polioudakis et al. 2019, Neuron |
| `41467_2018_8079_MOESM3_ESM.xlsx` | Supp. Fig. S8B | Loo et al. 2019, Nat Commun |
| `mgi_mouse_human_mapping.rpt` | Supp. Fig. S8B | Mouse Genome Informatics |
| `s2_nakamura.csv` | Raw promoter annotation. Headerless CSV with chromosome, start, end, gene symbol, gene ID and phenotype in that order. | Nakamura et al. 2024 |
| GENCODE v46 GTF, hg38 FASTA | helpers only | <https://www.gencodegenes.org/human/release_46.html>, <https://hgdownload.soe.ucsc.edu/goldenPath/hg38/bigZips/> |
| STRING, GO ontology, human GO annotations and HGNC | Figure 5 and S3 (STRING only for S3) | [Reference versions](../results/fig5_wnt/run_manifest.json) |
