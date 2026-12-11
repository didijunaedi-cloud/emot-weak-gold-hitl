#!/usr/bin/env bash
# Reproduces every number/figure that depends on the released data. Run from the repository root.
set -e; cd code
python additional_analyses.py                  # Tables S1-S8 data, Figures S1-S3 (fig_reliability, fig_her_vs_theta, fig_risk_coverage_per_seed) -> ../results
python reviewer_checks.py > ../results/reviewer_checks_output.txt
python poststratification.py                   # Table S11
python permutation_precision.py > ../results/permutation_precision_output.txt   # Table S6 permutation column
python power_analysis.py > ../results/power_analysis_output.txt                 # Table S9
python auroc_drop_bootstrap.py > ../results/auroc_drop_bootstrap_output.txt     # paired bootstrap, 10,000 resamples (a few minutes)
python make_fig2.py || echo "make_fig2 skipped (needs private annotator labels)"; python make_fig3.py; python make_fig4.py                    # Figures 2-4 (PNG + vector PDF)
# slow (hours-scale on a laptop; results shipped in results/): python router_permutation_allseeds.py 42 13 27 55
python review2_analyses.py                     # Tables S12-S15
python review3_analyses.py                     # Tables S17-S21 (kappa part needs PRIVATE_GOLD)
python review4_analyses.py                     # Tables S23-S24
python review5_analyses.py                     # Tables S25-S27, Figure S4
python attenuation_simulation.py               # Table S16 (annotator-noise attenuation simulation)
