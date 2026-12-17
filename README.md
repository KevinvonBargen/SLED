# SLED: Sobol–leverage collocation sets for the QN phase of PINN training

Code, studies and pre-trained parameters of the paper *Sobol–leverage collocation sets for the
quasi-Newton phase of physics-informed neural network training* (Kevin von Bargen, Osnabrück
University).

SLED builds the collocation set of the quasi-Newton (QN) phase once, from the pre-trained parameters:
it transports the first n scrambled Sobol points to the mixture q = μ + (1 − μ) g / mean(g) of the
uniform density and a score g (by default K_out, the Christoffel function of the output-layer block of
the residual Jacobian) and weights every point by 1/q. The share μ is either fixed or, in the
recommended configuration SLED(K_out, ρ), set to max{ρ, 0}, where ρ is the Spearman rank correlation of
K_out and the exact kernel diagonal κ over the pool.

## Installation

Python ≥ 3.10. From the repository root, in a fresh environment:

```bash
python -m venv sled-env && source sled-env/bin/activate
python -m pip install "jax[cuda13]"          # or: python -m pip install jax   (CPU)
python -m pip install -r requirements.txt    # dependencies and third_party/soap_jax
python -m pip install -e .
```

Install JAX first. `third_party/soap_jax` is the SOAP optimizer of pre-training, with the changes
listed in `NOTICE`. Appendix D.3 of the paper: JAX 0.12.0.1 with CUDA 13.0, float64 in the QN phase.
The study scripts set `JAX_ENABLE_X64=True`, deterministic XLA GPU kernels, the highest matmul
precision and JAX's original threefry PRNG stream (the one every pool, set and initialization of the
paper was drawn from); W&B runs offline unless `WANDB_MODE` is set.

## Pre-trained parameters

`checkpoints/<benchmark>/seed<k>/pretrained.pkl` holds the pre-trained parameters and loss weights
from which every run of the paper started its QN phase: six benchmarks × the ten seeds 2, 3, 5, 7,
11, 13, 17, 19, 23, 27 (60 files, 10 MB). `pretrained.json` next to it records the pre-training run
(the error of the pre-trained network, the loss weights); `MANIFEST.json` lists the SHA-256 and the
parameter hash of every file. The parameter hash is re-checked whenever a run loads a checkpoint.

```bash
python checkpoints/verify_checkpoints.py            # SHA-256 and parameter hashes
python checkpoints/verify_checkpoints.py --errors   # + the error of every pre-trained network (CPU, minutes)
```

The study scripts start from these files by default. With `--pretrained local`, a study runs
pre-training itself (SOAP, `configs/base.py` of each benchmark) once per seed and starts from those
parameters instead.

## Reference solutions

`benchmarks/<benchmark>/data/` holds the six spectral reference solutions (Table D.1).
`REFERENCE_SOLUTIONS.md` documents how each was computed and checked, and
`python verify_reference_solutions.py --fast` re-derives them on a CPU (about 7 minutes).

## Reproducing the paper

Every study script runs from `benchmarks/`, by default on all six benchmarks with the seeds of the
study, starting from the shipped pre-trained parameters. What a study runs is in its config,
`benchmarks/study_configs/<study>.py`: its rules and their settings, set sizes and seeds, and
`get_config`, the config of one run (the benchmark's `configs/base.py` plus the QN phase). A run writes
`benchmarks/<benchmark>/runs/<rule>/n<n>/seed<k>/` (`config.yaml`; `metrics.jsonl` with the error,
the loss and the loss on 65,536 held-out points every 50 QN iterations; `params_end.pkl`;
`summary.json`). Finished runs are skipped, so a study resumes where it stopped, and a run that
several studies contain is trained once. `collect_results.py` turns the run tree into the tables.

```bash
cd benchmarks
python main_comparison.py                 # Table 2: 11 protocols x 6 benchmarks x 10 seeds
python redraw_study.py                    # Table 4: 5 redraws with the memory kept (10 seeds), SLED rebuilt (6)
python ablation_study.py                  # Table 3: blocks A-C, 6 seeds (rows of the main comparison: 10)
python set_size_study.py                  # Fig. 4: n = 2,048 ... 65,536, 6 seeds
python share_probes_study.py              # Appendix A.2: rho from 8 probes, 10 seeds
python collect_results.py                 # all tables -> benchmarks/results/*.csv
```

Options of every study script: `--benchmarks`, `--seeds`, `--rules`, `--n` (set-size study),
`--pretrained local`, `--list` (print the runs), `--force`, and `--smoke` (one run with a QN phase of
300 iterations and the redraw periods cut to 100, into `runs_smoke/`; read it with
`python collect_results.py --runs_dir runs_smoke`). Each run is one QN phase of at most 40,000
iterations; Section 5.2 of the paper gives the construction times and Table C.2 the time per QN iteration.

| Table or figure of the paper | Command (from `benchmarks/` unless stated) | Output |
|---|---|---|
| Table 1, protocols of the main comparison | the rules in `benchmarks/study_configs/main_comparison.py` (see *Rules* below) | — |
| Table 2, main comparison | `python main_comparison.py`, then `python collect_results.py` | `results/main_comparison.csv` (medians, failed seeds, bold, median share) |
| Table 3, ablation study | `python ablation_study.py` (it includes the rows of the main comparison that Table 3 uses), then `python collect_results.py` | `results/ablation.csv` |
| Table 4, redraw study | `python redraw_study.py` and `python main_comparison.py`, then `python collect_results.py` | `results/redraw_study.csv` |
| Fig. 1, construction (Burgers, seed 2, n = 2,048) | `python ../docs/collocation_sets/build_rule_sets.py --out DIR --benchmarks burgers --n 2048 --rules sobol sled_kout_rho sled_kout_0.75 sled_kout_0.5 sled_kout_0.25 sled_kout_0 --with_score` | `DIR/rule_sets_data.npz` (sets, weights, score and density on the pool) |
| Fig. 2, benchmarks with the score K_out and the SLED(K_out, ρ) sets (seed 2) | `python ../docs/collocation_sets/build_rule_sets.py --out DIR --benchmarks burgers allen_cahn kdv ks ginzburg_landau rayleigh_taylor --rules sled_kout_rho --with_score` | `DIR/rule_sets_data.npz` |
| Fig. 3, error of every seed | `python main_comparison.py`, then `python collect_results.py` | `results/runs.csv` (error and failed of every run) |
| Fig. 4 and Table C.1, set size | `python set_size_study.py` (and `main_comparison.py` for n = 16,384), then `python collect_results.py` | `results/set_size.csv` |
| Table A.1, diagnostics at the pre-trained parameters | `python diagnostics.py` | `results/diagnostics.csv` |
| Table A.1, last block (share from 8 probes) | `python share_probes_study.py`, then `python collect_results.py` | `results/share_probes.csv` |
| Fig. C.1, error against the share | `python ablation_study.py`, then `python collect_results.py` | `results/runs.csv` (rules `sobol`, `sled_kout_*`) |
| Table C.2, time per QN iteration against n | as Fig. 4 | `results/set_size.csv` (`*_ms_per_iteration`, seed 2) |
| Table C.3, protocols paired with SLED(K_out, ρ) | as Table 2 | `results/main_ratios.csv` |
| Table C.4, ablation study and rebuilt sets with intervals | as Tables 3 and 4 | `results/ablation.csv` |
| Table C.5, memory rule | `python redraw_study.py` and `python main_comparison.py`, then `python collect_results.py` | `results/memory_rule.csv` |
| Fig. C.2, collocation sets of the fixed rules | `cd docs/collocation_sets; python build_rule_sets.py --out .; python make_rule_sets.py --out .` | `docs/collocation_sets/` |
| Fig. C.3, pointwise error (Burgers, GL, seed 2) | `python main_comparison.py --benchmarks burgers ginzburg_landau --seeds 2 --rules uniform sobol sled_kout_rho` | `params_end.pkl` of the runs, evaluated with the benchmark's `models.py` |
| Fig. C.4, error during the QN phase | `python main_comparison.py` and `python redraw_study.py` | `metrics.jsonl` of the runs (error every 50 QN iterations) |
| Table D.1, reference solutions | `python verify_reference_solutions.py` (repository root) | printed; `REFERENCE_SOLUTIONS.md` |
| Table D.2, settings and errors of the pre-trained networks | `benchmarks/<benchmark>/configs/base.py`; `python checkpoints/verify_checkpoints.py --errors` (repository root) | `checkpoints/*/seed*/pretrained.json` (Rayleigh–Taylor: `temp_error`) |

On KdV, KS, GL and RT the PD rule never resets the curvature memory (Section 5.4 of the paper), so
there each redraw under the PD rule and the same redraw with the memory kept give the same run.

**Error and failed seeds.** The error of a run is the relative L2 error after the last QN iteration:
of u on Burgers, AC, KdV and KS, of the real part u of A on GL (`final_l2re` in `summary.json`) and
of the temperature T on RT (`final_errors.temp_error`). A seed fails to train if its error is above a
tenth of the error of the pre-trained network. `collect_results.py` reports medians over the seeds,
failed seeds, the bold marks and the paired comparisons with the marks of Table 3, as defined in
Appendix D.5 and the caption of Table 3 of the paper.

## Rules

Each study names its rules and their settings in its config, `benchmarks/study_configs/<study>.py`
(`RULES`; a rule two studies share has the same settings in both). The settings become
`config.qn_set` (`configure_qn_set`), and `get_qn_sampler` in `pipeline/domain_importance_adapt.py`
builds the set from them. Every set has n points; ω is the weight of a point in the loss.

| Rule | Paper | Collocation set |
|---|---|---|
| `uniform` | Uniform | n i.i.d. uniform points, ω = 1 |
| `sobol` | Sobol | the first n scrambled Sobol points of the seed, ω = 1 |
| `rad` | RAD | n of 8n uniform candidate points drawn without replacement with probability ∝ \|r\|/mean\|r\| + 1, ω = 1 |
| `pinnacle_k` | PINNACLE-K | n distinct of 4n uniform candidate points by k-means++ seeding on the tangent-kernel embedding, ω = 1 |
| `pinnacle_s` | PINNACLE-S | n of the 4n candidate points drawn without replacement ∝ the squared norm of the embedding, ω = 1 |
| `uniform_500_pd` | Uniform-500-PD | `uniform`, redrawn every 500 QN iterations, PD rule |
| `rad_500_pd` | RAD-500-PD | `rad`, redrawn every 500, PD rule |
| `vrba_100_pd` | vRBA-100-PD | 8n Latin hypercube candidate points fixed for the QN phase with weights χ ← 0.1 χ + 0.9 (j + 2)^(r/r_max − 1); n drawn without replacement ∝ χ every 100 QN iterations, ω = 1, PD rule |
| `sled_kout_rho` | SLED(K_out, ρ) | Algorithm 1, score K_out, share max{ρ, 0} with the exact κ, ω = 1/q |
| `sled_kout_0.75` | SLED(K_out, 0.75) | score K_out, share 0.75 |
| `sled_kfeat_0.75` | SLED(K_feat, 0.75) | score K_feat (last hidden features), share 0.75 |
| `uniform_500`, `sobol_500`, `rad_500`, `vrba_100` | Uniform-500, Sobol-500, RAD-500, vRBA-100 | redraws with the memory kept (Sobol: a new scramble at every redraw) |
| `pinnacle_k_500` | PINNACLE-K-500 | `pinnacle_k`, reselected every 500 QN iterations at the current parameters, memory kept |
| `sled_lev_<μ>`, μ = 0, 0.25, 0.5, 0.75 | SLED(ℓ̂, μ), block A | score ℓ̂, the Nyström estimate of the ridge leverage (L = 1,024 landmarks, k = 256, ridge 10⁻⁴ × the top eigenvalue) |
| `sled_kfeat_0.5` | SLED(K_feat, 0.5), block A | |
| `sled_kappa_0.5` | SLED(κ, 0.5), block A | score: the exact kernel diagonal κ |
| `sled_res_0.5` | SLED(\|r\|, 0.5), block A | score: the residual magnitude |
| `sled_kout_<μ>`, μ = 0, 0.25, 0.5 | SLED(K_out, μ), blocks A and B | (μ = 1 is the `sobol` rule) |
| `sled_kout_rho_iid`, `sled_kout_0.5_iid` | block C, i.i.d. draws from q | n i.i.d. uniform points in place of the Sobol points |
| `sled_kout_rho_unit`, `sled_kout_0.5_unit` | block C, unit weights | ω = 1 in place of 1/q |
| `sled_kout_rho_scramble1` | block C, independent scramble | the Sobol points of seed s + 7,919,993 |
| `sled_kout_rho_rebuild500` | Table 4 (block D of Table C.4), rebuilt every 500, memory kept | |
| `sled_kout_rho_rebuild500_pd` | Table 4 (block D of Table C.4), rebuilt every 500, PD | |
| `sled_kout_rho_rescramble500_rebuild10000` | Table 4 (block D of Table C.4), every 500/10,000 | a new scramble every 500 QN iterations through the density of the last rebuild |
| `sled_kout_rho_probes` | Appendix A.2 | ρ with the Hutchinson estimate of κ from 8 probes |

The pool of SLED and PINNACLE has M = 4n points (SLED: one uniform point in each cell of a
dyadic grid); RAD and vRBA have 8n candidate points at every n. A run with seed s draws its pool and
set from streams derived from s; the k-th redraw uses the seed s + 100,003 k. **Memory rule:** at a
redraw the curvature memory H of SSBroyden is kept, or, under the PD rule, replaced by
(H + Hᵀ)/2 and kept if its Cholesky factor exists and reset to the identity otherwise
(`train.pd_rebase_state`; `summary.json` counts the resets, `n_pd_reset`).

## Repository layout

```text
pipeline/                    training library: pre-training and QN phase (train.py), collocation-set
                             rules (domain_importance_adapt.py) and their numerical building blocks
                             (collocation_tools.py), SSBroyden (broyden.py), models, losses
benchmarks/<benchmark>/      models.py, utils.py, data/ (reference solution), configs/base.py
benchmarks/*_study.py, main_comparison.py
                             the study scripts
benchmarks/study_configs/    one config per study: its rules, set sizes, seeds and the config of a run
benchmarks/common.py         what the study scripts share: environment, benchmarks, command line
benchmarks/collect_results.py, diagnostics.py
                             the tables
checkpoints/                 pre-trained parameters, MANIFEST.json, verify_checkpoints.py
docs/collocation_sets/       Fig. C.2: sets, figures, builder
third_party/soap_jax/        SOAP (MIT license, with changes; see NOTICE)
```

## License

Apache License 2.0 (`LICENSE`, `NOTICE`). `third_party/soap_jax` is under the MIT license. The
reference data of KdV, KS and GL are distributed under their own terms (`NOTICE`).
