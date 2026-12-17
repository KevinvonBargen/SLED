"""Redraw study (Table 4, Table C.5): the redraws with the memory kept, Uniform-500, Sobol-500, RAD-500,
vRBA-100 and PINNACLE-K-500, at n = 16,384, ten seeds, and the set of SLED(K_out, rho) rebuilt during
the QN phase (every 500 QN iterations with the memory kept or under the PD rule; a new scramble every
500 and a rebuild every 10,000), six seeds. The other rows of Table 4 are protocols of the main
comparison (main_comparison.py).

    python redraw_study.py                          # every benchmark, every run of the study
    python redraw_study.py --benchmarks burgers --seeds 2 3
    python redraw_study.py --smoke                  # one short run, into <benchmark>/runs_smoke/
    python redraw_study.py --list                   # the runs

Options and run layout: common.py. Run from this directory. The runs and their
configs: study_configs/redraw_study.py.
"""
import common                                   # first: float64, deterministic kernels, the PRNG
import pipeline.train as train
from study_configs import redraw_study as study


def main():
    args = common.parse_args(__doc__, study)
    for benchmark in args.benchmarks:
        bench = common.load_benchmark(benchmark)
        runs = []
        for rule, n, seed in args.runs:
            config = study.get_config(bench.base, rule, n, seed)
            config = common.smoke(config, args)          # --smoke: shorter redraw periods
            runs.append(dict(seed=seed, rule=rule, n=n, name=f"{rule}/n{n}", config=config))
        train.run_study("redraw_study", benchmark, runs, bench.base, bench.get_dataset,
                        bench.model_cls, bench.evaluator_cls, **args.run_options)


if __name__ == "__main__":
    main()
