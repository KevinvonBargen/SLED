# Collocation sets of the fixed rules

Where each fixed rule of the paper's main comparison puts its collocation set at the pre-trained parameters
(seed 2, n = 16,384): Uniform, Sobol, RAD, PINNACLE-K, PINNACLE-S and SLED(K_out, rho), on Burgers, Allen-Cahn,
Korteweg-de Vries and Kuramoto-Sivashinsky. Colour: the point weight on one log scale (every rule except SLED has unit
weights). Under each set: points per time interval (32 equal-length intervals) with the count of a uniform set.

- `rule_sets.pdf/.png`: Burgers and KS, Fig. C.2 of the paper.
- `rule_sets_<Burgers|AC|KdV|KS>.pdf/.png`: one figure per benchmark.
- `rule_sets_data.npz`: the sets (`<benchmark>__<rule>__x`: columns t, x; `__w`: point weights; `__counts`: points per
  time interval; for SLED also `__rho`, the rank correlation rho, and `__mu`, the share max{rho, 0}).
- `build_rule_sets.py`: builds the sets from the shipped pre-trained parameters through the code path of a run and
  writes `rule_sets_data.npz` (`--check rule_sets_data.npz` compares a rebuild with the shipped file).
- `make_rule_sets.py`: draws the figures from the npz (CPU only; matplotlib with LaTeX, ghostscript).

```
cd docs/collocation_sets
python build_rule_sets.py --out /tmp/rule_sets --check rule_sets_data.npz
python make_rule_sets.py --out .
```
