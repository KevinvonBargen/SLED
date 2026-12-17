"""Set-size study (Fig. 4, Tables C.1 and C.2): Uniform, Sobol, RAD and SLED(K_out, rho) at n = 2,048 ... 65,536,
six seeds.

    python set_size_study.py                          # every benchmark, every run of the study
    python set_size_study.py --benchmarks burgers --seeds 2 3
    python set_size_study.py --smoke                  # one short run, into <benchmark>/runs_smoke/
    python set_size_study.py --list                   # the runs

Options and run layout: common.py. Run from this directory. The runs and their
configs: study_configs/set_size_study.py.
"""
import common                                   # first: float64, deterministic kernels, the PRNG
import pipeline.train as train
from study_configs import set_size_study as study


def main():
    args = common.parse_args(__doc__, study)
    for benchmark in args.benchmarks:
        bench = common.load_benchmark(benchmark)
        runs = []
        for rule, n, seed in args.runs:
            config = study.get_config(bench.base, rule, n, seed)
            config = common.smoke(config, args)          # --smoke: shorter redraw periods
            runs.append(dict(seed=seed, rule=rule, n=n, name=f"{rule}/n{n}", config=config))
        train.run_study("set_size_study", benchmark, runs, bench.base, bench.get_dataset,
                        bench.model_cls, bench.evaluator_cls, **args.run_options)


if __name__ == "__main__":
    main()
