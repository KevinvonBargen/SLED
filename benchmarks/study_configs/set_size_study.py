"""Set-size study (Fig. 4, Tables C.1 and C.2): the config of every run.

Uniform, Sobol, RAD and SLED(K_out, rho) at n = 2,048 ... 65,536 points, six seeds.
"""
from pipeline.domain_importance_adapt import configure_qn_set

SEEDS = [2, 3, 5, 7, 11, 13]
SET_SIZES = [2 ** k for k in range(11, 17)]   # n = 2,048 ... 65,536
QN_ITERATIONS = 40_000                # at most, per QN phase
LOG_EVERY = 50                        # error and loss series cadence (QN iterations)

RULES = {
    "uniform":         dict(type="uniform"),                                # Uniform
    "sobol":           dict(type="sobol"),                                  # Sobol
    "rad":             dict(type="rad"),                                    # RAD
    "sled_kout_rho":   dict(type="sled", score="kout", share="rho"),        # SLED(K_out, rho)
}

# the runs: (rules, set sizes, seeds)
GRID = [(list(RULES), SET_SIZES, SEEDS)]


def get_config(base, rule, n, seed):
    """The config of the run (rule, n, seed); `base` is the benchmark's configs.base."""
    config = base.get_config(seed=seed)
    configure_qn_set(config, rule, n, **RULES[rule])
    config.optim.second_order_steps = QN_ITERATIONS
    config.logging.log_every_steps = LOG_EVERY
    config.wandb.name = f"{rule}_n{n}_{seed}"
    return config
