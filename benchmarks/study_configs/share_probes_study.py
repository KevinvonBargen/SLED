"""Share from probes (Appendix A.2, last block of Table A.1): the config of every run.

SLED(K_out, rho) with rho computed from the Hutchinson estimate of the kernel diagonal (8 probes)
in place of the exact one, next to its reference, n = 16,384, ten seeds.
"""
from pipeline.domain_importance_adapt import configure_qn_set

SEEDS = [2, 3, 5, 7, 11, 13, 17, 19, 23, 27]
N = 2 ** 14                           # n = 16,384 points in the collocation set
QN_ITERATIONS = 40_000                # at most, per QN phase
LOG_EVERY = 50                        # error and loss series cadence (QN iterations)

RULES = {
    "sled_kout_rho_probes": dict(type="sled", score="kout", share="rho", kappa="probes"),
    "sled_kout_rho":        dict(type="sled", score="kout", share="rho"),   # the reference
}

# the runs: (rules, set sizes, seeds)
GRID = [(list(RULES), [N], SEEDS)]


def get_config(base, rule, n, seed):
    """The config of the run (rule, n, seed); `base` is the benchmark's configs.base."""
    config = base.get_config(seed=seed)
    configure_qn_set(config, rule, n, **RULES[rule])
    config.optim.second_order_steps = QN_ITERATIONS
    config.logging.log_every_steps = LOG_EVERY
    config.wandb.name = f"{rule}_n{n}_{seed}"
    return config
