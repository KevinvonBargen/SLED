"""Redraw study (Table 4, Table C.5): the config of every run.

The redraws with the memory kept (Uniform-500, Sobol-500, RAD-500, vRBA-100, PINNACLE-K-500) on ten
seeds, and the set of SLED(K_out, rho) rebuilt during the QN phase on six. A redraw builds the set
anew at the current parameters every refresh_every QN iterations, with the seed s + 100,003 k at the
k-th redraw. The other rows of Table 4 are protocols of the main comparison.
"""
from pipeline.domain_importance_adapt import configure_qn_set

SEEDS = [2, 3, 5, 7, 11, 13, 17, 19, 23, 27]
SEEDS_SIX = SEEDS[:6]
N = 2 ** 14                           # n = 16,384 points in the collocation set
QN_ITERATIONS = 40_000                # at most, per QN phase
LOG_EVERY = 50                        # error and loss series cadence (QN iterations)

RULES = {
    # redraws with the memory kept (Sobol: a new scramble at every redraw)
    "uniform_500":     dict(type="uniform", refresh_every=500),             # Uniform-500
    "sobol_500":       dict(type="sobol", refresh_every=500),               # Sobol-500
    "rad_500":         dict(type="rad", refresh_every=500),                 # RAD-500
    "vrba_100":        dict(type="vrba", refresh_every=100),                # vRBA-100
    "pinnacle_k_500":  dict(type="pinnacle_k", refresh_every=500),          # PINNACLE-K-500
    # SLED(K_out, rho) rebuilt at the current parameters every 500 QN iterations, with the memory
    # kept or under the PD rule; and a new scramble every 500 through the density of the last
    # rebuild, rebuilt every 10,000 (block D of Table C.4)
    "sled_kout_rho_rebuild500":    dict(type="sled", score="kout", share="rho",
                                        refresh_every=500),
    "sled_kout_rho_rebuild500_pd": dict(type="sled", score="kout", share="rho",
                                        refresh_every=500, memory="pd"),
    "sled_kout_rho_rescramble500_rebuild10000": dict(type="sled", score="kout", share="rho",
                                                     refresh_every=500, rebuild_every=10_000),
}

# the runs: (rules, set sizes, seeds)
GRID = [
    (["uniform_500", "sobol_500", "rad_500", "vrba_100", "pinnacle_k_500"], [N], SEEDS),
    (["sled_kout_rho_rebuild500", "sled_kout_rho_rebuild500_pd",
      "sled_kout_rho_rescramble500_rebuild10000"], [N], SEEDS_SIX),
]


def get_config(base, rule, n, seed):
    """The config of the run (rule, n, seed); `base` is the benchmark's configs.base."""
    config = base.get_config(seed=seed)
    configure_qn_set(config, rule, n, **RULES[rule])
    config.optim.second_order_steps = QN_ITERATIONS
    config.logging.log_every_steps = LOG_EVERY
    config.wandb.name = f"{rule}_n{n}_{seed}"
    return config
