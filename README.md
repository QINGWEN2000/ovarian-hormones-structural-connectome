# Ovarian hormones and structural connectome topology

Analysis code for *Within-person ovarian hormone variation and structural connectome topology: a three-visit diffusion MRI study*. This repository starts with reconstructed connectomes or the study's session-level measurements. It does not contain participant data or the pipeline that converts raw MRI scans into tractograms.

## Inputs

- For the longitudinal models, place **Supplementary Data 1** from the article alongside your working directory. The commands below assume it is named `Supplementary_Data_1.xlsx`. The workbook supplies the tab names and units expected by each script.
- For graph metrics, supply one unthresholded, symmetric 84-by-84 SIFT2 matrix per session, without a header or node labels. Rows and columns must follow the same atlas order. A group-mean matrix cannot replace the session matrices.
- The source imaging dataset is [OpenNeuro ds005360, version 1.0.1](https://doi.org/10.18112/openneuro.ds005360.v1.0.1). It is not the analysis workbook.

## Run

Python dependencies are listed in `requirements.txt`. The R script uses `readxl`, `lme4` and `lmerTest`. Run commands from the repository root.

```sh
python -m pip install -r requirements.txt
Rscript scripts/primary_models.R Supplementary_Data_1.xlsx output
python scripts/qc_summary.py Supplementary_Data_1.xlsx output
python scripts/resample_sessions.py Supplementary_Data_1.xlsx output
python scripts/resampling_summary.py Supplementary_Data_1.xlsx output
python scripts/graph_metrics.py matrices --fixed-density --output output/graphs.tsv
python -m unittest discover -s tests
```

| Script | Calculation |
| --- | --- |
| `primary_models.R` | Rebuilds the within- and between-person hormone terms and fits the four primary random-intercept models. Reports Wald and Satterthwaite inference, then separate scan-time and phase adjustments. Each family has its own four-test BH correction. |
| `qc_summary.py` | Counts the recorded decisions and overlapping caution categories by phase. It does not replace visual inspection of the images. |
| `resample_sessions.py` | Refits models to 2,000 participant-block draws and 5,000 within-person permutations from the Sessions sheet. For a short run, add `--bootstrap 20 --permutations 20`. |
| `resampling_summary.py` | Uses the workbook's saved coefficients, deletion estimates and standard errors to reconstruct the percentile, BCa, bootstrap-t and four-coefficient simultaneous intervals, plus permutation p and BH q values. It does not refit the draws. |
| `graph_metrics.py` | Normalizes undirected weights, computes global efficiency, and selects the highest-Q Louvain partition across seeded starts. Also reports partition stability and, with `--fixed-density`, results at 10%, 15%, 20% and 25% density. |

The model tables start with one observation per visit; participants, not visits, are the independent sampling units. Full acquisition and processing details, additional graph definitions and exploratory analyses are in the Supplementary Information.

## Numerical checks

We compared outputs against the study's stored results. Across four primary and 12 sensitivity fits, the four-test conclusions were unchanged. For the primary models, the largest absolute differences were below 0.0000001 for the coefficient and 0.000007 for BH q. Recomputing 8,000 bootstrap and 20,000 permutation coefficients gave maximum absolute differences below 0.000004 and 0.000002, respectively. Small discrepancies reflect independent numerical implementations.

For the 66 unthresholded graphs and 264 fixed-density graphs, modularity scores matched the stored values and efficiency differences were below 1e-15. The seven phase-specific QC count rows matched exactly. These are numerical checks on the same data, not independent replication.
