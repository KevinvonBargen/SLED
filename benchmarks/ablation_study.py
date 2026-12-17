"""Ablation study (Table 3, Table C.4, Fig. C.1): the configurations of SLED of blocks A to C at
n = 16,384 on six seeds; the rows that belong to the main comparison, and their references, on all
ten. The rebuilt sets of SLED(K_out, rho) (Table 4, block D of Table C.4) are in redraw_study.py.

    python ablation_study.py                          # every benchmark, every run of the study
    python ablation_study.py --benchmarks burgers --seeds 2 3
    python ablation_study.py --smoke                  # one short run, into <benchmark>/runs_smoke/
    python ablation_study.py --list                   # the runs

Options and run layout: common.py. Run from this directory. The runs and their
configs: study_configs/ablation_study.py.
"""
import common                                   # first: float64, deterministic kernels, the PRNG
import pipeline.train as train
from study_configs import ablation_study as study


def main():
    args = common.parse_args(__doc__, study)
    for benchmark in args.benchmarks:
        bench = common.load_benchmark(benchmark)
        runs = []
        for rule, n, seed in args.runs:
            config = study.get_config(bench.base, rule, n, seed)
            config = common.smoke(config, args)          # --smoke: shorter redraw periods
            runs.append(dict(seed=seed, rule=rule, n=n, name=f"{rule}/n{n}", config=config))
        train.run_study("ablation_study", benchmark, runs, bench.base, bench.get_dataset,
                        bench.model_cls, bench.evaluator_cls, **args.run_options)


if __name__ == "__main__":
    main()
