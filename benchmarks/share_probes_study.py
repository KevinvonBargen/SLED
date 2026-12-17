"""Share under an estimated kernel diagonal (Appendix A.2, last block of Table A.1): SLED(K_out, rho)
with rho from the Hutchinson estimate of the kernel diagonal (8 probes), next to SLED(K_out, rho),
n = 16,384, ten seeds.

    python share_probes_study.py                          # every benchmark, every run of the study
    python share_probes_study.py --benchmarks burgers --seeds 2 3
    python share_probes_study.py --smoke                  # one short run, into <benchmark>/runs_smoke/
    python share_probes_study.py --list                   # the runs

Options and run layout: common.py. Run from this directory. The runs and their
configs: study_configs/share_probes_study.py.
"""
import common                                   # first: float64, deterministic kernels, the PRNG
import pipeline.train as train
from study_configs import share_probes_study as study


def main():
    args = common.parse_args(__doc__, study)
    for benchmark in args.benchmarks:
        bench = common.load_benchmark(benchmark)
        runs = []
        for rule, n, seed in args.runs:
            config = study.get_config(bench.base, rule, n, seed)
            config = common.smoke(config, args)          # --smoke: shorter redraw periods
            runs.append(dict(seed=seed, rule=rule, n=n, name=f"{rule}/n{n}", config=config))
        train.run_study("share_probes_study", benchmark, runs, bench.base, bench.get_dataset,
                        bench.model_cls, bench.evaluator_cls, **args.run_options)


if __name__ == "__main__":
    main()
