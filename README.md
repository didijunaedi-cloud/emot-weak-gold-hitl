# Weak versus Gold Labels: HITL routing diagnosis (Indonesian emotion and aspect classification)

Code and released data for the paper *"Weak versus Gold Labels: Human-in-the-Loop Routing Diagnosis for Emotion and Aspect Classification of Indonesian Text"*.

## Router analyses (Section 4.7) — which files give the paper's numbers

The paper's gold-calibrated logistic router (AUROC 0.564 ± 0.105; seed 42 p = 0.040; p-range over 10 RNG seeds [0.020; 0.064]) comes from `router/` (extracted from the notebook `Inference_probabilitas.ipynb`; raw console output in `results/router_notebook_outputs.txt`):
`01` softmax inference on the 100 gold texts -> `02` export `gold_signals.csv` -> `03` single-signal AUROC/permutation -> `04` logistic router (5 signals + text length in characters, class-balanced, 5-fold CV) -> `05` p-value stability -> `06` coefficients.

`code/reviewer_checks.py` section 9 and `code/router_permutation_*.py` are an *independent re-implementation with a different feature set* (adds `lowconf`, text length in words, no class weighting). They give different per-seed values (0.660/0.408/0.652/0.531) and are **not** the numbers reported in the paper; treat them only as a robustness cross-check.

## Layout
| Folder | Content |
|---|---|
| `data/` | Text-free gold labels and per-seed predictions (see `DATA_STATEMENT.md`) |
| `code/` | Analysis scripts (all numbers and figures in the paper's revision) |
| `results/` | Outputs of the scripts exactly as used in the manuscript |
| `figures/` | Figures 2-4 (vector PDF) and `figures_all.pdf` (Figures 1-5, one per page) |
| `lexicon/`, `llm_baseline/`, `notebook/`, `training/`, `router/` | Lexicon, zero-shot LLM baseline, sanitized notebooks, training and router code |

## Quick start
```bash
pip install -r requirements.txt
./run_all.sh          # about 5-10 minutes; writes into results/
```
Scripts read `data/` by default; set `DATA_DIR` / `OUT_DIR` to change. Run scripts without `python -I` (they import `common.py`). Tested with Python 3.13, numpy 2.5.3, pandas 3.0.5, scikit-learn 1.9.1, scipy 1.18.1.

## Where each paper item comes from
| Paper item | Script | Output |
|---|---|---|
| Table 3, Table 5, escalation (HER), precision/recall, lift, AUROC drop, router, diversity, trivial baselines, lexicon per class, Mann-Whitney | `reviewer_checks.py` | `results/reviewer_checks_output.txt` |
| Paired AUROC drop CI (abstract, Table 3, Section 4.5) | `auroc_drop_bootstrap.py` | `results/auroc_drop_bootstrap_output.txt` |
| Quota table (S1), per-class F1 (S2), ECE (S3), threshold sensitivity (S4), lexicon agreement (S5), Fisher (S6), McNemar (S7), risk-coverage (S8) | `additional_analyses.py` | `results/t*.csv`, `f1*.csv`, `fig_*.png` |
| Permutation test of routing precision (S6) | `permutation_precision.py` | `results/permutation_precision_output.txt` |
| Power and sample size (S9) | `power_analysis.py` | `results/power_analysis_output.txt` |
| Post-stratification (S11) | `poststratification.py` | `results/poststrat*.csv` |
| Router permutation p-values (Section 4.7) | `router_permutation_allseeds.py` | `results/router_permutation_*.txt` (seed 42: 10 RNG x 1,000 permutations; other seeds: 1 RNG x 1,000; this is slow) |
| Figures 1, 5 | `make_fig1.py`, `make_fig5.py` | `results/figure1.png`, `results/figure5.png` |
| Figures 2, 3, 4 | `make_fig2.py` (needs private annotator labels; finished figure provided), `make_fig3.py`, `make_fig4.py` | `results/figure*.png/pdf` |
| Supplementary figures: S1 reliability diagrams (`fig_reliability.png`), S2 HER and lift vs threshold (`fig_her_vs_theta.png`), S3 risk–coverage per seed (`fig_risk_coverage_per_seed.png`), S4 equal-count reliability (`fig_reliability_equalcount.png`) | `additional_analyses.py`, `review5_analyses.py` | `results/fig_*.png` |
| Supplementary Material (docx, Tables S1–S31, Figures S1–S4) | `build_supplement.py` | `results/Supplementary_Material.docx` |

Conventions: HER = share of samples routed to experts; AUROC = confidence against error (binary); plus/minus = sample SD (n-1) across the four seeds unless stated; seeds 42, 13, 27, 55.

## What is not in this release (authors: complete before submission)
- [x] `training/`, `notebook/`: extracted code (config, training loop, voting, ensemble + routing, gold sampling) and the sanitized notebook (outputs cleared, API key removed). Paths still point to Google Drive/Colab; adapt `ROOT`/`OUTPUT_DIR` before running. Training was not re-run for this release.
- [x] `lexicon/lexicon_and_labelling.py`: LEXICON_EV, ASPECT_LEXICON and the priority patch (verbatim). `llm_baseline/gemini_zero_shot.py`: zero-shot Gemini prompt (needs env var `GEMINI_API_KEY`).
- [ ] `llm_baseline/`: the exact prompt and outputs (Table S28 footnote: model alias `models/gemini-flash-latest`, underlying version not recorded; see `llm_baseline/README.md`).
- [ ] Comment text: withheld; state access conditions in `DATA_STATEMENT.md`.
- [x] Licences: code MIT (`LICENSE`), data CC BY 4.0 (`LICENSE-DATA`). Copyright holders set to the four authors (confirm).
- [ ] Contact, Zenodo DOI, `CITATION.cff` DOI.
- [ ] Update the paper's Data/Code Availability URL (currently `[DATA: Repository URL]`).

## Additional analyses for review round 2

| Script | Purpose | Output (`results/`) |
|---|---|---|
| `code/attenuation_simulation.py` | Annotator-noise attenuation simulation: expected AUROC against a noisy single-annotator reference and on the expert-agreed subset, under stated assumptions (Table S16) | `review2_attenuation_simulation.csv` |
| `code/review2_analyses.py` | Post-stratified HER / precision / lift / AUROC (Table S12); AUROC on expert-agreement subsets and with an either-annotator reference (Table S13); CJT proxies, i.e. per-model accuracy and error overlap (Table S14); routing ablation for all four seeds (Table S15) | `review2_*.csv` |
| `code/review3_analyses.py` | Review round 3 (Tables S17–S21): bootstrap CI of the four-seed gold macro-F1; kappa with PABAK and test-prevalence weights (needs `PRIVATE_GOLD=path/to/gold_consensus.csv`, skipped otherwise); permutation tests stratified by gold emotion class; paired AUROC-drop bootstrap stratified by each task; joint-error counts per seed. `QUICK=1` runs a smoke test with far fewer resamples (its p-values are not meaningful) | `review3_analyses_output.txt` (full run, 2,000/10,000 resamples) |
| `code/review4_analyses.py` | Review round 4 (Tables S23–S24): cross-seed bootstrap interval of the post-stratified routing metrics; attenuation simulation with higher annotator noise (public data only) | `results/review4_analyses_output.txt`, `results/review4_*.csv` |
| `code/review5_analyses.py` | Review round 5 (Tables S25–S27, Figure S4): equal-count reliability and Brier decomposition, per-class gold metrics, ensemble–lexicon agreement (public data only) | `results/review5_analyses_output.txt`, `results/review5_*.csv`, `results/fig_reliability_equalcount.*` |
| `code/review6_m4_sensitivity.py` | Review round 6 (Tables S29–S31): sensitivity to the aspect fallback and to the emotion priority order (needs the raw-text files via `PRIVATE_DIR`; not released; the ensemble was not retrained, TF-IDF proxy) | `results/review6_*.csv`, `results/review6_m4_output.txt` |
| `code/audit/error_categories.py` | Re-runs the ordered keyword cascade used for the error categories of Table 7 (needs the private gold texts via `PRIVATE_GOLD=...`) | printed counts |

`review2_analyses.py` runs on the public files (`data/`) except the either-annotator reference, which needs the unreleased annotator-level labels (`PRIVATE_GOLD=path/to/gold_consensus.csv`); that block is skipped otherwise.


## Licences
| Part | Licence | File |
|---|---|---|
| Code (`code/`, `training/`, `router/`, `llm_baseline/`, notebooks) and the lexicon (`lexicon/`) | MIT | `LICENSE` |
| Data and outputs (`data/`, `results/`, `figures/`) | CC BY 4.0 | `LICENSE-DATA` |

The raw comment texts and individual annotator labels are not part of this release and are not covered by either licence.

## Licence
- **Code** (`code/`, `lexicon/`, `llm_baseline/`, `notebook/`, `training/`, `router/`, `run_all.sh`): MIT License, see `LICENSE`.
- **Data, results and figures** (`data/`, `results/`, `figures/`, `DATA_STATEMENT.md`): CC BY 4.0, see `LICENSE-DATA.md`.
- The original comment texts are not distributed and are not covered by either licence (see `DATA_STATEMENT.md`).
- Copyright (c) 2026 Didi Junaedi.
