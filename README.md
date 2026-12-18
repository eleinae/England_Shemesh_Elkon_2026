# Coding and noncoding de novo variants in autism

Analysis code for *Enrichment patterns of coding and noncoding de novo variation in autism indicate convergence on developmental trajectories of deep-layer cortical neurons*.

England EM\*, Shemesh S\*, Elkon R · Tel Aviv University · \*Equal contribution

[Scripts](scripts/) · [Input data](data/) · [Results](results/) · [Python dependencies](requirements.txt)

| Figure | Code | Inputs |
| --- | --- | --- |
| 1 | [Tissue expression](scripts/fig1_expression_breadth_loeuf.py) | GTEx v8 and gnomAD v2.1.1† |
| 2A, S1 | [Prepare inputs](scripts/build_asd_inputs.py) → [Enrichment](scripts/fig2a_broad_nonubiquitous_enrichment.py), [Rate ratios](scripts/figS1_coding_dnv_burden.py) | GTEx, gnomAD and Satterstrom coding variants† |
| 2B | [Syndromic genes](scripts/fig2b_syndromic_enrichment.py) | LOEUF and tissue counts, SFARI Gene† |
| 3 | [Cortical trajectories](scripts/fig3_tableS3_S4_asd_trajectory_enrichment.py) | Herring programs, CDS annotations, BH inputs and ASD gene sets |
| 4, S7 | [Promoter enrichment](scripts/fig4_figS7_tableS8_promoter_dnv_trajectory_enrichment.py) (hybrid and canonical-only) | Herring programs and Nakamura promoter assignments |
| 5 | [DOMINO](https://domino.cs.tau.ac.il/) and [WNT enrichment](scripts/fig5_wnt_background_enrichment.py) | Active gene IDs, WNT module, Herring programs, STRING†, GO† and HGNC† |
| S2 | [Expression thresholds](scripts/figS2_expression_sensitivity.py) | GTEx, gnomAD and Satterstrom coding variants† |
| S3 | [DOMINO](https://domino.cs.tau.ac.il/) | Broad, non-ubiquitous and pooled SFARI gene lists, STRING† |
| S4, Table S6 | [Sensitivity analysis](scripts/figS4_tableS5_expression_definition_sensitivity.py), [Leave-one-out analysis](scripts/tableS6_leave_one_gene_out.py) | Herring programs, CDS annotations, BH inputs and ASD gene sets for 18 definitions |
| S5–S6, Table S7 | [Disease comparisons](scripts/figS5_S6_tableS7_comparator_enrichment.py), [Resampling](scripts/tableS7_size_matched_resampling.py) | Herring programs, CDS annotations, LOEUF, ASD and comparator gene lists |
| S8 | [Cross-dataset enrichment](scripts/figS8_promoter_dnv_crossdataset_enrichment.py) | Nakamura promoter assignments, Polioudakis and Loo datasets, MGI orthologs† |

† External datasets are listed in the [input file index](data/README.md).
