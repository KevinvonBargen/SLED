"""Diagnostics of the score K_out and of the set of SLED(K_out, rho) at the pre-trained parameters
(Table A.1 of the paper, without its last block, which share_probes_study.py gives).

    python diagnostics.py                                   # six benchmarks, ten seeds
    python diagnostics.py --benchmarks burgers --seeds 2 3

For every benchmark and seed, at n = 16,384 (pool M = 4n = 2^16), the set of the rule sled_kout_rho is
built from the shipped pre-trained parameters, and from its pool:
    rank, n_out     the numerical rank N_out of the output-layer block B of the stacked residual
                    Jacobian, and its number of columns P_out (the output-layer parameters)
    coherence       max K_out / N_out (the pool mean of K_out is N_out)
    sp_kout_kappa_out, sp_kappa_out_kappa, rho
                    Spearman rank correlations over the pool of K_out with kappa_out, of kappa_out
                    with kappa, and of K_out with kappa (the rho of the share); kappa_out(x) is the
                    sum of the squared norms of the output-layer rows of the point x, kappa the
                    exact kernel diagonal
    omega_max       the largest point weight of the set
Writes results/diagnostics.csv (one row per benchmark and seed) and prints the medians over the
seeds, with the smallest and largest value of the rank correlations. Run from this directory.
"""
import os

import common       # first: the environment of the study scripts (float64, deterministic kernels)

import argparse
import csv
import statistics

import numpy as np

from study_configs import main_comparison

HERE = os.path.dirname(os.path.abspath(__file__))


def kappa_out(stacked, params, X, chunk=2048):
    """kappa_out(x) = sum_e ||d sqrt(w_e) r_e(x) / d theta_out||^2 on the points X, with theta_out
    the output-layer parameters (the rows of the block B of christoffel_output_block)."""
    import jax
    import jax.numpy as jnp
    from jax.flatten_util import ravel_pytree
    from pipeline.collocation_tools import output_layer_key
    P = params["params"]
    last = output_layer_key(P)
    flat_last, unravel_last = ravel_pytree(P[last])

    def f(v, Xc):
        p = dict(params)
        p["params"] = dict(P)
        p["params"][last] = unravel_last(v)
        return stacked(p, Xc)

    jac = jax.jit(jax.jacfwd(f))
    X = jnp.asarray(X)
    out = []
    for i in range(0, int(X.shape[0]), chunk):
        Xc = X[i:i + chunk]
        nc = int(Xc.shape[0])
        J = np.asarray(jac(flat_last, Xc), dtype=np.float64)        # (E nc, P_out), family-major
        out.append((J ** 2).sum(axis=1).reshape(-1, nc).sum(axis=0))
    return np.concatenate(out), int(flat_last.size)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--benchmarks", nargs="+", default=list(common.BENCHMARKS),
                    choices=list(common.BENCHMARKS))
    ap.add_argument("--seeds", type=int, nargs="+", default=main_comparison.SEEDS)
    ap.add_argument("--out_dir", default=os.path.join(HERE, "results"))
    args = ap.parse_args()
    import pipeline.train as train
    from pipeline.collocation_tools import stacked_residual_fn
    from pipeline.domain_importance_adapt import get_qn_sampler
    from scipy.stats import spearmanr

    rows = []
    for b in args.benchmarks:
        bench = common.load_benchmark(b)
        for seed in args.seeds:
            ck = train.load_pretrained(os.path.join(train.shipped_checkpoint_dir(b), f"seed{seed}",
                                                    train.CKPT_FILE))
            config = main_comparison.get_config(bench.base, "sled_kout_rho", main_comparison.N,
                                                seed)
            model, _, dom = train.build_from_checkpoint(config, ck, bench.get_dataset,
                                                        bench.model_cls, bench.evaluator_cls)
            sampler = get_qn_sampler(config, dom)
            sampler.resample(model, model.state.params, model.state.weights)
            info, g, K = sampler.info, sampler.pool_score, sampler.pool_kappa
            ko, n_out = kappa_out(stacked_residual_fn(model, model.state.weights),
                                  model.state.params, sampler.pool)
            row = {"benchmark": b, "seed": seed, "rank": info["sled"]["rank"], "n_out": n_out,
                   "coherence": info["sled"]["coherence"],
                   "sp_kout_kappa_out": float(spearmanr(g, ko).statistic),
                   "sp_kappa_out_kappa": float(spearmanr(ko, K).statistic),
                   "rho": info["rho"], "share": info["share"],
                   "omega_max": info["sled"]["omega_max"]}
            rows.append(row)
            print(" ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}"
                           for k, v in row.items()), flush=True)
        os.chdir(HERE)
    os.makedirs(args.out_dir, exist_ok=True)
    path = os.path.join(args.out_dir, "diagnostics.csv")
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("\nmedians over the seeds [smallest, largest]")
    for b in args.benchmarks:
        R = [r for r in rows if r["benchmark"] == b]
        med = lambda k: statistics.median(r[k] for r in R)
        rng = lambda k: f"{med(k):.2f} [{min(r[k] for r in R):.2f}, {max(r[k] for r in R):.2f}]"
        print(f"{b:16s} rank {med('rank'):g}/{R[0]['n_out']}  coherence {med('coherence'):.0f}  "
              f"Sp(K_out, kappa_out) {rng('sp_kout_kappa_out')}  Sp(kappa_out, kappa) "
              f"{rng('sp_kappa_out_kappa')}  rho {rng('rho')}  max weight {med('omega_max'):.2f}")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
