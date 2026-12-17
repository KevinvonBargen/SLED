#!/usr/bin/env python
"""Build the collocation set of every fixed rule of Table 1 (Uniform, Sobol, RAD, PINNACLE-K,
PINNACLE-S and SLED(K_out, rho)) at the shipped pre-trained parameters of one seed, n = 16,384, on
Burgers, AC, KdV and KS, and write them to rule_sets_data.npz (the data of Fig. C.2 and of the
figures in this folder; make_rule_sets.py draws them).

    python build_rule_sets.py --out .                          # rebuild rule_sets_data.npz
    python build_rule_sets.py --out /tmp/sets --check rule_sets_data.npz
                                                               # rebuild elsewhere and compare

Any other rule of the paper (the rules of benchmarks/study_configs/; the first set of a redrawn
protocol), benchmark, seed and set size: --rules, --benchmarks, --seeds, --n. With several seeds the
keys carry the seed, <benchmark>__s<seed>__<rule>__x, ... --with_score adds, for the SLED rules, the
pool (__pool), the score on the pool (__score), the cell values Q of the density (__q) and, for the
share rho, the kernel diagonal on the pool (__kappa): the data of Figs. 1 and 2 of the paper.
--time_table prints the points per time interval relative to n/32 (as under the sets of Figs. 1 and
C.2 of the paper): the mean
over the first half of the intervals, over the intervals 16-27 and over the last eighth, and the
largest and smallest interval, medians over the seeds.

Run from this folder (or anywhere, with the repository root on PYTHONPATH). Every set is built
through the code path of a run: the config of the study scripts (benchmarks/study_configs/),
the model rebuilt at checkpoints/<benchmark>/seed<s>/pretrained.pkl
(pipeline.train.build_from_checkpoint), and get_qn_sampler(config, dom).resample(model, params,
loss weights), the call train.train_and_evaluate makes before the QN phase. The weight of a point
is its weight omega in the loss (1 for the unit-weight rules, 1/q(x) for SLED).

--check compares the rebuilt sets with an existing npz: points and weights (largest difference,
relative to the box and to the weight), the share rho, and the points per time interval.
"""
import os
import sys

os.environ.setdefault("WANDB_MODE", "disabled")
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "benchmarks"))
import common       # first: the environment of the study scripts (float64, deterministic kernels)

import argparse

import numpy as np
N_SLABS = 32
BENCHMARKS = ["burgers", "allen_cahn", "kdv", "ks"]
RULES = ["uniform", "sobol", "rad", "pinnacle_k", "pinnacle_s", "sled_kout_rho"]
LABELS = {"uniform": "Uniform", "sobol": "Sobol", "rad": "RAD", "pinnacle_k": "PINNACLE-K",
          "pinnacle_s": "PINNACLE-S", "sled_kout_rho": "SLED (K_out, rho)"}


def slab_counts(t, lo, hi, nb=N_SLABS):
    """Points per time interval (nb equal-length intervals of [lo, hi])."""
    s = np.clip(((np.asarray(t) - lo) / (hi - lo) * nb).astype(np.int64), 0, nb - 1)
    return np.bincount(s, minlength=nb)


def get_config(base, rule, n, seed):
    """The config of the study scripts for the rule `rule` of any study at n points."""
    from study_configs import ALL_RULES, main_comparison
    from pipeline.domain_importance_adapt import configure_qn_set
    if rule not in ALL_RULES:
        raise ValueError(f"unknown rule {rule!r} (expected one of {tuple(ALL_RULES)})")
    config = base.get_config(seed=seed)
    configure_qn_set(config, rule, n, **ALL_RULES[rule])
    config.optim.second_order_steps = main_comparison.QN_ITERATIONS
    config.logging.log_every_steps = main_comparison.LOG_EVERY
    config.wandb.name = f"{rule}_n{n}_{seed}"
    return config


def build(benchmarks, rules, seeds, n, with_score=False):
    import pipeline.domain_importance_adapt as dia
    import pipeline.train as train

    D = {}
    for b in benchmarks:
        bench = common.load_benchmark(b)
        for seed in seeds:
            ck = train.load_pretrained(os.path.join(ROOT, "checkpoints", b, f"seed{seed}",
                                                    train.CKPT_FILE))
            pre = f"{b}__" if len(seeds) == 1 else f"{b}__s{seed}__"
            model = dom = None
            for rule in rules:
                config = get_config(bench.base, rule, n, seed)
                config.optim.first_order_steps = int(ck["first_order_steps"])
                if model is None:
                    model, _, dom = train.build_from_checkpoint(config, ck, bench.get_dataset,
                                                                bench.model_cls, bench.evaluator_cls)
                    dom_np = np.asarray(dom, dtype=np.float64)
                sampler = dia.get_qn_sampler(config, dom)
                pts = sampler.resample(model, model.state.params, model.state.weights)
                x = np.asarray(pts, dtype=np.float64)
                w = np.asarray(sampler.info["omega"], dtype=np.float64)
                D[f"{pre}{rule}__x"] = x
                D[f"{pre}{rule}__w"] = w
                D[f"{pre}{rule}__counts"] = slab_counts(x[:, 0], dom_np[0, 0], dom_np[0, 1])
                if sampler.info.get("rho") is not None:
                    D[f"{pre}{rule}__rho"] = np.float64(sampler.info["rho"])
                    D[f"{pre}{rule}__mu"] = np.float64(sampler.info["share"])
                if with_score and getattr(sampler, "pool_score", None) is not None:
                    D[f"{pre}{rule}__pool"] = np.asarray(sampler.pool)
                    D[f"{pre}{rule}__score"] = np.asarray(sampler.pool_score)
                    D[f"{pre}{rule}__q"] = np.asarray(sampler.pool_q)
                    if sampler.pool_kappa is not None:
                        D[f"{pre}{rule}__kappa"] = np.asarray(sampler.pool_kappa)
                print(f"{b:10s} seed {seed:2d} {rule:16s} distinct {np.unique(x, axis=0).shape[0]}  "
                      f"w {w.min():.4g}..{w.max():.4g}", flush=True)
        D[f"{b}__dom"] = dom_np
        os.chdir(HERE)
    D["n"] = np.int64(n)
    D["seed"] = np.int64(seeds[0]) if len(seeds) == 1 else np.array(seeds)
    D["benchmarks"] = np.array(benchmarks)
    D["rules"] = np.array(rules)
    D["labels"] = np.array([LABELS.get(r, r) for r in rules])
    D["note"] = np.str_("x: (n, 2) points (t, x); w: weight omega of each point in the loss "
                        "(1 for the unit-weight rules, 1/q(x) for SLED); counts: points per "
                        "time interval (32 equal intervals)")
    return D


def time_table(D, benchmarks, rules, seeds, n):
    """Points per time interval relative to n / N_SLABS, medians over the seeds."""
    print("\npoints per time interval / (n/32), median over the seeds: first half, intervals 16-27, "
          "last eighth, largest, smallest")
    for b in benchmarks:
        for rule in rules:
            stats = []
            for seed in seeds:
                pre = f"{b}__" if len(seeds) == 1 else f"{b}__s{seed}__"
                c = D[f"{pre}{rule}__counts"] / (n / N_SLABS)
                stats.append([c[:N_SLABS // 2].mean(), c[16:28].mean(), c[-N_SLABS // 8:].mean(),
                              c.max(), c.min()])
            med = np.median(np.array(stats), axis=0)
            print(f"{b:16s} {rule:16s} " + "  ".join(f"{v:.2f}" for v in med))


def check(D, path):
    """Compare the sets of D with those of the npz `path`; returns the largest difference."""
    E = np.load(path)
    worst = 0.0
    for b in [str(v) for v in D["benchmarks"]]:
        box = np.ptp(D[f"{b}__dom"], axis=1)
        for r in [str(v) for v in D["rules"]]:
            x, y = D[f"{b}__{r}__x"], E[f"{b}__{r}__x"]
            w, v = D[f"{b}__{r}__w"], E[f"{b}__{r}__w"]
            dx = float(np.abs((x - y) / box).max())
            dw = float(np.abs(w / v - 1).max())
            dc = int(np.abs(D[f"{b}__{r}__counts"] - E[f"{b}__{r}__counts"]).max())
            drho = (abs(float(D[f"{b}__{r}__rho"]) - float(E[f"{b}__{r}__rho"]))
                    if f"{b}__{r}__rho" in D else 0.0)
            worst = max(worst, dx, dw, drho)
            print(f"{b:10s} {r:14s} bitwise x {np.array_equal(x, y)!s:5s} w {np.array_equal(w, v)!s:5s} "
                  f"max|dx|/box {dx:.1e}  max|dw|/w {dw:.1e}  |drho| {drho:.1e}  counts diff {dc}")
    print(f"largest difference: {worst:.2e}")
    return worst


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, help="folder of rule_sets_data.npz")
    ap.add_argument("--seeds", type=int, nargs="+", default=[2])
    ap.add_argument("--n", type=int, default=2 ** 14)
    ap.add_argument("--benchmarks", nargs="+", default=BENCHMARKS)
    ap.add_argument("--rules", nargs="+", default=RULES)
    ap.add_argument("--with_score", action="store_true")
    ap.add_argument("--time_table", action="store_true")
    ap.add_argument("--check", default=None, help="an npz to compare the rebuilt sets with")
    args = ap.parse_args()
    out = os.path.abspath(args.out)
    check_path = os.path.abspath(args.check) if args.check else None
    D = build(args.benchmarks, args.rules, args.seeds, args.n, args.with_score)
    os.makedirs(out, exist_ok=True)
    np.savez_compressed(os.path.join(out, "rule_sets_data.npz"), **D)
    print(f"wrote {os.path.join(out, 'rule_sets_data.npz')}")
    if args.time_table:
        time_table(D, args.benchmarks, args.rules, args.seeds, args.n)
    if check_path:
        check(D, check_path)


if __name__ == "__main__":
    main()
