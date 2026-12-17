"""The configs of the five studies of the paper, one module per study: its seeds, set sizes and
collocation-set rules (RULES), the runs (GRID: rules x set sizes x seeds) and get_config.

ALL_RULES collects the rules of every study by name (for docs/collocation_sets/build_rule_sets.py).
A rule that two studies share must have the same settings in both, and every study the same QN
budget and logging cadence, so that the studies share its runs (train.run_key)."""
from . import ablation_study, main_comparison, redraw_study, set_size_study, share_probes_study

STUDIES = {m.__name__.rsplit(".", 1)[1]: m for m in (
    main_comparison, redraw_study, ablation_study, set_size_study, share_probes_study)}

ALL_RULES = {}
for _study in STUDIES.values():
    for _rule, _settings in _study.RULES.items():
        if ALL_RULES.setdefault(_rule, _settings) != _settings:
            raise ValueError(f"rule {_rule!r} has different settings in two study configs")
for _study in STUDIES.values():
    if (_study.QN_ITERATIONS, _study.LOG_EVERY) != (main_comparison.QN_ITERATIONS,
                                                    main_comparison.LOG_EVERY):
        raise ValueError(f"{_study.__name__}: QN_ITERATIONS and LOG_EVERY must be those of "
                         "the main comparison")
