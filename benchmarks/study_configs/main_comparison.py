"""Main comparison (Table 2; Fig. 3; Tables C.3, C.4; Figs. C.3, C.4): the config of every run.

A run is one QN phase from the pre-trained parameters of its benchmark and seed. Its config is the
benchmark's pre-training config (<benchmark>/configs/base.py) with the QN phase below: at most
40,000 SSBroyden iterations on a collocation set of n = 16,384 points built by one of the eleven
protocols of Table 1.
"""
from pipeline.domain_importance_adapt import configure_qn_set

SEEDS = [2, 3, 5, 7, 11, 13, 17, 19, 23, 27]
N = 2 ** 14                           # n = 16,384 points in the collocation set
QN_ITERATIONS = 40_000                # at most, per QN phase
LOG_EVERY = 50                        # error and loss series cadence (QN iterations)

# The protocols of Table 1: name -> the collocation set (config.qn_set). refresh_every = p redraws
# the set every p QN iterations (absent: a fixed set), memory="pd" applies the PD rule at a redraw
# (absent: the memory is kept).
RULES = {
    "sled_kout_rho":   dict(type="sled", score="kout", share="rho"),        # SLED(K_out, rho)
    "sled_kout_0.75":  dict(type="sled", score="kout", share=0.75),         # SLED(K_out, 0.75)
    "sled_kfeat_0.75": dict(type="sled", score="kfeat", share=0.75),        # SLED(K_feat, 0.75)
    "sobol":           dict(type="sobol"),                                  # Sobol
    "uniform":         dict(type="uniform"),                                # Uniform
    "rad":             dict(type="rad"),                                    # RAD
    "pinnacle_k":      dict(type="pinnacle_k"),                             # PINNACLE-K
    "pinnacle_s":      dict(type="pinnacle_s"),                             # PINNACLE-S
    "uniform_500_pd":  dict(type="uniform", refresh_every=500, memory="pd"),  # Uniform-500-PD
    "rad_500_pd":      dict(type="rad", refresh_every=500, memory="pd"),      # RAD-500-PD
    "vrba_100_pd":     dict(type="vrba", refresh_every=100, memory="pd"),     # vRBA-100-PD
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
