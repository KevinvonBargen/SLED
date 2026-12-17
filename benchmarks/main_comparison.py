"""Main comparison (Table 2; Fig. 3; Tables C.3, C.4; Figs. C.3, C.4): the eleven protocols of Table 1
at n = 16,384, ten seeds.

    python main_comparison.py                          # every benchmark, every run of the study
    python main_comparison.py --benchmarks burgers --seeds 2 3
    python main_comparison.py --smoke                  # one short run, into <benchmark>/runs_smoke/
    python main_comparison.py --list                   # the runs

Options and run layout: common.py. Run from this directory. The runs and their
configs: study_configs/main_comparison.py.
"""
import common                                   # first: float64, deterministic kernels, the PRNG
import pipeline.train as train
from study_configs import main_comparison as study


def main():
    args = common.parse_args(__doc__, study)
    for benchmark in args.benchmarks:
        bench = common.load_benchmark(benchmark)
        runs = []
        for rule, n, seed in args.runs:
            config = study.get_config(bench.base, rule, n, seed)
            config = common.smoke(config, args)          # --smoke: shorter redraw periods
            runs.append(dict(seed=seed, rule=rule, n=n, name=f"{rule}/n{n}", config=config))
        train.run_study("main_comparison", benchmark, runs, bench.base, bench.get_dataset,
                        bench.model_cls, bench.evaluator_cls, **args.run_options)


if __name__ == "__main__":
    main()
