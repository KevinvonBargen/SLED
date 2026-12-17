"""Ablation study (Table 3, Table C.4 blocks A-C, Fig. C.1): the config of every run.

The configurations of SLED of blocks A to C on six seeds; the rows of Table 3 that belong to the
main comparison, and their references, on all ten. SLED(g, mu): score g, share mu (Algorithm 1).
The rebuilt sets of SLED(K_out, rho) (block D) are in the redraw study.
"""
from pipeline.domain_importance_adapt import configure_qn_set

SEEDS = [2, 3, 5, 7, 11, 13, 17, 19, 23, 27]
SEEDS_SIX = SEEDS[:6]
N = 2 ** 14                           # n = 16,384 points in the collocation set
QN_ITERATIONS = 40_000                # at most, per QN phase
LOG_EVERY = 50                        # error and loss series cadence (QN iterations)

RULES = {
    # rows of the main comparison and their references (ten seeds)
    "sled_kout_rho":   dict(type="sled", score="kout", share="rho"),        # SLED(K_out, rho)
    "sled_kout_0.75":  dict(type="sled", score="kout", share=0.75),         # SLED(K_out, 0.75)
    "sled_kfeat_0.75": dict(type="sled", score="kfeat", share=0.75),        # SLED(K_feat, 0.75)
    "sobol":           dict(type="sobol"),                                  # SLED(., 1)
    # block A: another score at a fixed share (l_hat: the Nystrom estimate of the ridge leverage)
    "sled_lev_0":      dict(type="sled", score="lev", share=0.0),           # SLED(l_hat, 0)
    "sled_lev_0.25":   dict(type="sled", score="lev", share=0.25),          # SLED(l_hat, 0.25)
    "sled_lev_0.5":    dict(type="sled", score="lev", share=0.5),           # SLED(l_hat, 0.5)
    "sled_lev_0.75":   dict(type="sled", score="lev", share=0.75),          # SLED(l_hat, 0.75)
    "sled_kfeat_0.5":  dict(type="sled", score="kfeat", share=0.5),         # SLED(K_feat, 0.5)
    "sled_kappa_0.5":  dict(type="sled", score="kappa", share=0.5),         # SLED(kappa, 0.5)
    "sled_res_0.5":    dict(type="sled", score="res", share=0.5),           # SLED(|r|, 0.5)
    # block B (and the references of block A): K_out at fixed shares
    "sled_kout_0.5":   dict(type="sled", score="kout", share=0.5),          # SLED(K_out, 0.5)
    "sled_kout_0.25":  dict(type="sled", score="kout", share=0.25),         # SLED(K_out, 0.25)
    "sled_kout_0":     dict(type="sled", score="kout", share=0.0),          # SLED(K_out, 0)
    # block C: i.i.d. draws from q in place of the Sobol points, unit weights in place of 1/q,
    # an independent scramble of the Sobol points
    "sled_kout_rho_iid":       dict(type="sled", score="kout", share="rho", points="iid"),
    "sled_kout_rho_unit":      dict(type="sled", score="kout", share="rho", weighted=False),
    "sled_kout_0.5_iid":       dict(type="sled", score="kout", share=0.5, points="iid"),
    "sled_kout_0.5_unit":      dict(type="sled", score="kout", share=0.5, weighted=False),
    "sled_kout_rho_scramble1": dict(type="sled", score="kout", share="rho", scramble=1),
}

# the runs: (rules, set sizes, seeds)
GRID = [
    (["sled_kout_rho", "sled_kout_0.75", "sled_kfeat_0.75", "sobol"], [N], SEEDS),
    (["sled_lev_0", "sled_lev_0.25", "sled_lev_0.5", "sled_lev_0.75",
      "sled_kfeat_0.5", "sled_kappa_0.5", "sled_res_0.5",
      "sled_kout_0.5", "sled_kout_0.25", "sled_kout_0",
      "sled_kout_rho_iid", "sled_kout_rho_unit", "sled_kout_0.5_iid",
      "sled_kout_0.5_unit", "sled_kout_rho_scramble1"], [N], SEEDS_SIX),
]


def get_config(base, rule, n, seed):
    """The config of the run (rule, n, seed); `base` is the benchmark's configs.base."""
    config = base.get_config(seed=seed)
    configure_qn_set(config, rule, n, **RULES[rule])
    config.optim.second_order_steps = QN_ITERATIONS
    config.logging.log_every_steps = LOG_EVERY
    config.wandb.name = f"{rule}_n{n}_{seed}"
    return config
