# Full program-level outputs (England, Shemesh & Elkon)

These files hold complete outputs that are summarized, not reproduced, in the Supplementary Tables.

| File | Contents | Summarized in |
|---|---|---|
| DOMINO_broad_modules.csv | Broad-expression SFARI DOMINO run (489 inputs): module summary and top GO term | Fig. S3A |
| DOMINO_nonubiquitous_modules.csv | Non-ubiquitous SFARI DOMINO run (118 inputs): module summary | Fig. S3B |
| DOMINO_pooled_modules.csv | Pooled SFARI DOMINO run (607 inputs): module summary with broad/non-ubiquitous composition | Fig. S3C |
| DOMINO_module_genes.csv | Module memberships for all three runs (input versus network-added genes) | Fig. S3 |
| DOMINO_significant_GO_terms.csv | Exported GO terms with q < 0.05 for all three runs (no additional correction across modules) | Fig. S3 |
| Herring_canonical_transcript_all_program_tests.csv | All 3,330 attempted Herring program tests under canonical transcript assignment (gnomAD v2.1.1 canonical designation) (185 programs x 2 expression groups x 9 settings) | Supplementary Table S5 |
| Herring_leave_one_gene_out_refits.csv | All 5,594 single-gene exclusion refits for the 18 initially significant combinations (nominal p-values) | Supplementary Table S6 |
| Polioudakis_5group_hybrid_promoter_regression.csv | Promoter-DNV regression for the five Polioudakis marker groups (hybrid mapping; covariates promoter GC and distance to TSS; BH-FDR across five tests) | Fig. S7A |

Blank cells denote unavailable estimates, not zero.

- `Loo_33program_hybrid_promoter_regression.csv` — Loo developing mouse cortex temporal programs (Fig. S7B): 11 paired cortical cell types x 3 programs (33 tests), hybrid promoter mapping, univariate and covariate-adjusted logistic regression with BH-FDR across the 33 tests. Int1 early_high_late_low (6 genes, 2 promoter DNVs) could not be estimated; it was assigned p = 1 for BH correction.
