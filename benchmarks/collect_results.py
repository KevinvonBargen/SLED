"""Collect the runs of the study scripts into the tables of the paper.

    python collect_results.py                                  # benchmarks/*/runs
    python collect_results.py --runs_dir runs_smoke --out_dir results_smoke
    python collect_results.py --benchmarks burgers ks

Reads benchmarks/<benchmark>/<runs_dir>/<rule>/n<n>/seed<k>/summary.json (the tree the study
scripts write) and writes CSV files to --out_dir (default benchmarks/results/), printing each table:

    runs.csv            one row per run: error, error of the pre-trained network, failed, share, ...
    main_comparison.csv Table 2: median error and failed seeds of the protocols of the main
                        comparison (n = 16,384), the bold mark, and the median share of SLED(K_out, rho)
    main_ratios.csv     Table C.3: every protocol paired with SLED(K_out, rho) seed by seed
    redraw_study.csv    Table 4: the fixed and redrawn sets of the uniform, Sobol, RAD, vRBA and
                        PINNACLE-K rules, and the fixed and rebuilt sets of SLED(K_out, rho)
    memory_rule.csv     Table C.5: each redraw under the PD rule paired with the redraw with the
                        memory kept, and the resets of the curvature memory per run
    ablation.csv        Table 3 (blocks A-C) and Table C.4 (blocks A-D; block D: the rebuilt sets of
                        Table 4 paired with the fixed set): each configuration paired with its reference
    set_size.csv        Fig. 4 and Table C.1: median error against the set size; Table C.2: time
                        per QN iteration of seed 2 (wall clock time of the run / QN iterations)
    share_probes.csv    Table A.1, last block: the share with the Hutchinson estimate of the kernel
                        diagonal against the share with the exact one, and the paired errors
    run_times.csv       (Section 5.2) time of the QN phase and construction time of the first set

Definitions (Section 4.2, Appendix D.5 and the caption of Table 3 of the paper):
  - error: the relative L2 error after the last QN iteration (u on Burgers, AC, KdV and KS, the
    real part u of A on GL, the temperature T on RT);
  - a seed fails to train if its error is above a tenth of the error of the pre-trained network
    (of the same field);
  - medians over the seeds; bold: a median without a failed seed within a factor 1.3 of the lowest
    median of its column (set size: of its benchmark and set size);
  - a paired comparison of a configuration with its reference reports the median of the per-seed
    error ratios, the interval from the second smallest to the second largest ratio at ten seeds
    (smallest to largest at six), the number of seeds with a lower error and the mark of Table 3:
    lower (median ratio at most 1/1.3, lower on at least nine of ten / all six seeds, no more failed
    seeds) or higher (median ratio at least 1.3 and higher on at least nine of ten / all six seeds,
    or at least two more failed seeds). "At most" uses the sixth smallest of ten ratios (the fourth
    of six), "at least" the fifth (the third).
Needs only the Python standard library.
"""
import argparse
import csv
import glob
import json
import math
import os
import re
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
BENCHMARKS = ["burgers", "allen_cahn", "kdv", "ks", "ginzburg_landau", "rayleigh_taylor"]
SHORT = {"burgers": "Burgers", "allen_cahn": "AC", "kdv": "KdV", "ks": "KS",
         "ginzburg_landau": "GL", "rayleigh_taylor": "RT"}
N_MAIN = 2 ** 14
FAIL_FRACTION = 0.1            # failed to train: error > FAIL_FRACTION x error of the pre-trained network
BAND = 1.3                     # the factor of the bold marks and of the marks of Table 3
# the error a benchmark reports when its evaluator returns several (a key of final_errors)
REPORTED_ERROR = {"rayleigh_taylor": "temp_error"}

NAMES = {
    "uniform": "Uniform", "sobol": "Sobol", "rad": "RAD", "pinnacle_k": "PINNACLE-K",
    "pinnacle_s": "PINNACLE-S", "uniform_500_pd": "Uniform-500-PD", "rad_500_pd": "RAD-500-PD",
    "vrba_100_pd": "vRBA-100-PD", "uniform_500": "Uniform-500", "sobol_500": "Sobol-500",
    "rad_500": "RAD-500", "vrba_100": "vRBA-100", "pinnacle_k_500": "PINNACLE-K-500",
    "sled_kout_rho": "SLED(K_out, rho)", "sled_kout_0.75": "SLED(K_out, 0.75)",
    "sled_kout_0.5": "SLED(K_out, 0.5)", "sled_kout_0.25": "SLED(K_out, 0.25)",
    "sled_kout_0": "SLED(K_out, 0)", "sled_kfeat_0.75": "SLED(K_feat, 0.75)",
    "sled_kfeat_0.5": "SLED(K_feat, 0.5)", "sled_lev_0": "SLED(l_hat, 0)",
    "sled_lev_0.25": "SLED(l_hat, 0.25)", "sled_lev_0.5": "SLED(l_hat, 0.5)",
    "sled_lev_0.75": "SLED(l_hat, 0.75)", "sled_kappa_0.5": "SLED(kappa, 0.5)",
    "sled_res_0.5": "SLED(|r|, 0.5)",
    "sled_kout_rho_iid": "SLED(K_out, rho), i.i.d. draws from q",
    "sled_kout_rho_unit": "SLED(K_out, rho), unit weights",
    "sled_kout_0.5_iid": "SLED(K_out, 0.5), i.i.d. draws from q",
    "sled_kout_0.5_unit": "SLED(K_out, 0.5), unit weights",
    "sled_kout_rho_scramble1": "SLED(K_out, rho), independent scramble",
    "sled_kout_rho_rebuild500": "rebuilt every 500, memory kept",
    "sled_kout_rho_rebuild500_pd": "rebuilt every 500, PD",
    "sled_kout_rho_rescramble500_rebuild10000": "rescrambled every 500, rebuilt every 10,000",
    "sled_kout_rho_probes": "SLED(K_out, rho), rho from 8 probes",
}
MAIN = ["sled_kout_rho", "sled_kout_0.75", "sled_kfeat_0.75", "sobol", "uniform", "rad",
        "pinnacle_k", "pinnacle_s", "uniform_500_pd", "rad_500_pd", "vrba_100_pd"]
REDRAW = [("Uniform", "fixed", "--", "uniform"), ("", "every 500", "PD", "uniform_500_pd"),
          ("", "every 500", "kept", "uniform_500"),
          ("Sobol", "fixed", "--", "sobol"), ("", "every 500", "kept", "sobol_500"),
          ("RAD", "fixed", "--", "rad"), ("", "every 500", "PD", "rad_500_pd"),
          ("", "every 500", "kept", "rad_500"),
          ("vRBA", "every 100", "PD", "vrba_100_pd"), ("", "every 100", "kept", "vrba_100"),
          ("PINNACLE-K", "fixed", "--", "pinnacle_k"), ("", "every 500", "kept", "pinnacle_k_500"),
          # SLED(K_out, rho): the fixed set (ten seeds) and the rebuilt sets (six seeds); every 500/10,000:
          # a new scramble every 500 QN iterations and a rebuild every 10,000
          ("SLED(K_out, rho)", "fixed", "--", "sled_kout_rho"),
          ("", "every 500", "PD", "sled_kout_rho_rebuild500_pd"),
          ("", "every 500", "kept", "sled_kout_rho_rebuild500"),
          ("", "every 500/10,000", "kept", "sled_kout_rho_rescramble500_rebuild10000")]
MEMORY = [("Uniform, every 500", "uniform_500_pd", "uniform_500"),
          ("RAD, every 500", "rad_500_pd", "rad_500"),
          ("vRBA, every 100", "vrba_100_pd", "vrba_100"),
          ("SLED(K_out, rho), rebuilt every 500", "sled_kout_rho_rebuild500_pd",
           "sled_kout_rho_rebuild500")]
SEEDS_TEN = [2, 3, 5, 7, 11, 13, 17, 19, 23, 27]
SEEDS_SIX = SEEDS_TEN[:6]
# Table 3 (blocks A-C) and Table C.4 (blocks A-D): (block, configuration, reference, seeds)
ABLATION = [
    ("A", "sled_lev_0", "sled_kout_0", SEEDS_SIX),
    ("A", "sled_lev_0.25", "sled_kout_0.25", SEEDS_SIX),
    ("A", "sled_lev_0.5", "sled_kout_0.5", SEEDS_SIX),
    ("A", "sled_lev_0.75", "sled_kout_0.75", SEEDS_SIX),
    ("A", "sled_kfeat_0.5", "sled_kout_0.5", SEEDS_SIX),
    ("A", "sled_kfeat_0.75", "sled_kout_0.75", SEEDS_TEN),
    ("A", "sled_kappa_0.5", "sled_kout_0.5", SEEDS_SIX),
    ("A", "sled_res_0.5", "sled_kout_0.5", SEEDS_SIX),
    ("B", "sobol", "sled_kout_rho", SEEDS_TEN),
    ("B", "sled_kout_0.75", "sled_kout_rho", SEEDS_TEN),
    ("B", "sled_kout_0.5", "sled_kout_rho", SEEDS_SIX),
    ("B", "sled_kout_0.25", "sled_kout_rho", SEEDS_SIX),
    ("B", "sled_kout_0", "sled_kout_rho", SEEDS_SIX),
    ("C", "sled_kout_rho_iid", "sled_kout_rho", SEEDS_SIX),
    ("C", "sled_kout_rho_unit", "sled_kout_rho", SEEDS_SIX),
    ("C", "sled_kout_0.5_iid", "sled_kout_0.5", SEEDS_SIX),
    ("C", "sled_kout_0.5_unit", "sled_kout_0.5", SEEDS_SIX),
    ("C", "sled_kout_rho_scramble1", "sled_kout_rho", SEEDS_SIX),
    ("D", "sled_kout_rho_rebuild500", "sled_kout_rho", SEEDS_SIX),
    ("D", "sled_kout_rho_rebuild500_pd", "sled_kout_rho", SEEDS_SIX),
    ("D", "sled_kout_rho_rescramble500_rebuild10000", "sled_kout_rho", SEEDS_SIX),
]
SET_SIZE = ["uniform", "sobol", "rad", "sled_kout_rho"]

RUN_DIR, SEED_DIR = re.compile(r"^n(\d+)$"), re.compile(r"^seed(\d+)$")
RUN_COLUMNS = ["benchmark", "rule", "n", "seed", "status", "qn_iterations_done", "error",
               "pretrained_error", "failed", "share", "rho", "n_redraws", "n_pd_reset",
               "wall_clock_s", "set_wall_s", "pretrained_hash"]


def finite(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def read_runs(root, runs_dir, benchmarks):
    rows = []
    pattern = os.path.join(root, "*", runs_dir, "*", "n*", "seed*", "summary.json")
    for path in sorted(glob.glob(pattern)):
        seed_dir = os.path.dirname(path)
        n_dir = os.path.dirname(seed_dir)
        rule_dir = os.path.dirname(n_dir)
        bench = os.path.basename(os.path.dirname(os.path.dirname(rule_dir)))
        m_n, m_s = RUN_DIR.match(os.path.basename(n_dir)), SEED_DIR.match(os.path.basename(seed_dir))
        if not (m_n and m_s) or (benchmarks and bench not in benchmarks):
            continue
        try:
            with open(path) as fh:
                s = json.load(fh)
        except Exception as exc:
            print(f"warning: cannot read {path} ({exc})", file=sys.stderr)
            continue
        field = REPORTED_ERROR.get(bench)
        if field is None:
            err, pre = s.get("final_l2re"), s.get("pretrained_l2re")
        else:
            err = (s.get("final_errors") or {}).get(field)
            pre = (s.get("pretrained_errors") or {}).get(field)
        row = {"benchmark": bench, "rule": os.path.basename(rule_dir), "n": int(m_n.group(1)),
               "seed": int(m_s.group(1)), "status": s.get("status"),
               "qn_iterations_done": s.get("qn_iterations_done"),
               "error": err if finite(err) else None,
               "pretrained_error": pre if finite(pre) else None,
               "share": s.get("share"), "rho": s.get("rho"), "n_redraws": s.get("n_redraws"),
               "n_pd_reset": s.get("n_pd_reset"), "wall_clock_s": s.get("wall_clock_s"),
               "set_wall_s": s.get("set_wall_s"), "pretrained_hash": s.get("pretrained_hash")}
        # a run without a finite error (diverged, failed) counts as failed to train
        row["failed"] = int(row["error"] is None or (row["pretrained_error"] is not None and
                                                    row["error"] > FAIL_FRACTION * row["pretrained_error"]))
        rows.append(row)
    return rows


def index(rows):
    """{(benchmark, rule, n): {seed: row}}"""
    out = {}
    for r in rows:
        out.setdefault((r["benchmark"], r["rule"], r["n"]), {})[r["seed"]] = r
    return out


def median_cell(runs, seeds=None):
    rs = [r for s, r in sorted(runs.items()) if seeds is None or s in seeds]
    errs = [r["error"] for r in rs if r["error"] is not None]
    return {"median": statistics.median(errs) if errs else None, "failed": sum(r["failed"] for r in rs),
            "seeds": len(rs)}


def paired(C, R, seeds):
    """Paired comparison of configuration C with reference R ({seed: row}) over `seeds`."""
    ss = [s for s in seeds if s in C and s in R and C[s]["error"] and R[s]["error"]]
    N = len(ss)
    fC, fR = sum(C[s]["failed"] for s in ss), sum(R[s]["failed"] for s in ss)
    X = sorted(C[s]["error"] / R[s]["error"] for s in ss)
    out = {"N": N, "failed": fC, "failed_ref": fR, "lower_seeds": sum(x < 1 for x in X),
           "higher_seeds": sum(x > 1 for x in X),
           "median_ratio": statistics.median(X) if X else None, "lo": None, "hi": None}
    if N not in (6, 10):
        out["mark"] = ""
        if X:
            out["lo"], out["hi"] = X[0], X[-1]
        return out
    med_le, med_ge, lo, hi = (X[5], X[4], X[1], X[8]) if N == 10 else (X[3], X[2], X[0], X[5])
    out["lo"], out["hi"] = lo, hi
    if med_le <= 1 / BAND and hi < 1 and fC - fR < 1:
        out["mark"] = "lower"
    elif (med_ge >= BAND and lo > 1) or fC - fR >= 2:
        out["mark"] = "higher"
    else:
        out["mark"] = ""
    return out


def fmt(v, p=3):
    if v is None:
        return "-"
    if isinstance(v, float):
        return f"{v:.{p}g}" if abs(v) >= 1e-2 or v == 0 else f"{v:.{p - 1}e}"
    return str(v)


def write_csv(path, rows, columns):
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(columns)
        for r in rows:
            w.writerow([("" if r.get(c) is None else
                         repr(r[c]) if isinstance(r.get(c), float) else r[c]) for c in columns])


def print_table(title, header, lines):
    print(f"\n{title}")
    if not lines:
        print("  (no runs)")
        return
    widths = [max(len(str(l[i])) for l in [header] + lines) for i in range(len(header))]
    for l in [header] + lines:
        print("  " + "  ".join(str(v).ljust(w) for v, w in zip(l, widths)))


def err_cell(c, bold=False):
    if c["median"] is None:
        return "-"
    s = f"{c['median']:.2e}" + ("*" if bold else "")
    return s + (f" (F{c['failed']})" if c["failed"] else "") + (f" [{c['seeds']}]" if c["seeds"] not in (6, 10) else "")


def bold_marks(cells):
    """{key: bool}: a median without a failed seed within BAND of the lowest median of the column."""
    meds = [c["median"] for c in cells.values() if c["median"] is not None]
    low = min(meds) if meds else None
    return {k: bool(low and c["median"] is not None and not c["failed"] and c["median"] <= BAND * low)
            for k, c in cells.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=HERE, help="directory holding the benchmark folders")
    ap.add_argument("--runs_dir", default="runs", help="run tree inside each benchmark "
                    "(runs, runs_local or runs_smoke)")
    ap.add_argument("--benchmarks", nargs="+", default=None)
    ap.add_argument("--out_dir", default=os.path.join(HERE, "results"))
    args = ap.parse_args()

    rows = read_runs(args.root, args.runs_dir, args.benchmarks)
    os.makedirs(args.out_dir, exist_ok=True)
    rows.sort(key=lambda r: (BENCHMARKS.index(r["benchmark"]) if r["benchmark"] in BENCHMARKS else 99,
                             r["rule"], r["n"], r["seed"]))
    write_csv(os.path.join(args.out_dir, "runs.csv"), rows, RUN_COLUMNS)
    print(f"{len(rows)} runs under {args.root}/*/{args.runs_dir}/")
    hashes = {}
    for r in rows:
        hashes.setdefault((r["benchmark"], r["seed"]), set()).add(r["pretrained_hash"])
    for (b, s), h in sorted(hashes.items()):
        if len(h) > 1:
            print(f"warning: {b} seed {s}: runs from {len(h)} different pre-trained parameters",
                  file=sys.stderr)
    I = index(rows)
    B = [b for b in BENCHMARKS if any(k[0] == b for k in I)]
    get = lambda b, rule, n=N_MAIN: I.get((b, rule, n), {})

    # ---- Table 2: main comparison
    cells = {(b, rule): median_cell(get(b, rule)) for b in B for rule in MAIN}
    marks = {}
    for b in B:
        marks.update(bold_marks({(b, r): cells[(b, r)] for r in MAIN if get(b, r)}))
    out, lines = [], []
    for rule in MAIN:
        if not any(get(b, rule) for b in B):
            continue
        rec = {"protocol": NAMES[rule], "rule": rule}
        for b in B:
            c = cells[(b, rule)]
            rec.update({f"{b}_median": c["median"], f"{b}_failed": c["failed"],
                        f"{b}_seeds": c["seeds"], f"{b}_bold": int(marks.get((b, rule), False))})
        out.append(rec)
        lines.append([NAMES[rule]] + [err_cell(cells[(b, rule)], marks.get((b, rule))) for b in B])
    shares = {b: [max(r["rho"], 0.0) for r in get(b, "sled_kout_rho").values() if finite(r["rho"])]
              for b in B}
    out.append({"protocol": "median share max{rho, 0} of SLED(K_out, rho)", "rule": "",
                **{f"{b}_median": statistics.median(v) if v else None for b, v in shares.items()}})
    lines.append(["median share max{rho,0}"] + [fmt(statistics.median(shares[b]), 2) if shares[b] else "-"
                                               for b in B])
    write_csv(os.path.join(args.out_dir, "main_comparison.csv"), out,
              ["protocol", "rule"] + [f"{b}_{k}" for b in B for k in ("median", "failed", "seeds", "bold")])
    print_table("Table 2, main comparison: median error (* bold, (Fk) k seeds failed, [m] m seeds)",
                ["protocol"] + [SHORT[b] for b in B], lines)

    # ---- Table C.3: paired with SLED(K_out, rho)
    out, lines = [], []
    for rule in MAIN[1:]:
        if not any(get(b, rule) for b in B):
            continue
        rec, line = {"protocol": NAMES[rule], "rule": rule}, [NAMES[rule]]
        for b in B:
            p = paired(get(b, rule), get(b, "sled_kout_rho"), SEEDS_TEN)
            rec.update({f"{b}_ratio": p["median_ratio"], f"{b}_lo": p["lo"], f"{b}_hi": p["hi"],
                        f"{b}_sled_lower": p["higher_seeds"], f"{b}_seeds": p["N"]})
            line.append(f"{fmt(p['median_ratio'])} [{fmt(p['lo'])},{fmt(p['hi'])}] {p['higher_seeds']}"
                        if p["N"] else "-")
        out.append(rec)
        lines.append(line)
    write_csv(os.path.join(args.out_dir, "main_ratios.csv"), out,
              ["protocol", "rule"] + [f"{b}_{k}" for b in B for k in ("ratio", "lo", "hi", "sled_lower", "seeds")])
    print_table("Table C.3: error of the protocol / error of SLED(K_out, rho), median [interval] "
                "k = seeds on which SLED(K_out, rho) is lower", ["protocol"] + [SHORT[b] for b in B], lines)

    # ---- Table 4: redraw study
    out, lines = [], []
    for name, sched, mem, rule in REDRAW:
        if not any(get(b, rule) for b in B):
            continue
        rec = {"rule_name": name, "schedule": sched, "memory_rule": mem, "rule": rule}
        for b in B:
            c = median_cell(get(b, rule))
            rec.update({f"{b}_median": c["median"], f"{b}_failed": c["failed"], f"{b}_seeds": c["seeds"]})
        out.append(rec)
        lines.append([name, sched, mem] + [err_cell(median_cell(get(b, rule))) for b in B])
    write_csv(os.path.join(args.out_dir, "redraw_study.csv"), out,
              ["rule_name", "schedule", "memory_rule", "rule"] + [f"{b}_{k}" for b in B for k in ("median", "failed", "seeds")])
    print_table("Table 4, redraw study: median error", ["rule", "schedule", "memory"] + [SHORT[b] for b in B], lines)

    # ---- Table C.5: memory rule
    out, lines = [], []
    for name, pd, kept in MEMORY:
        if not any(get(b, pd) and get(b, kept) for b in B):
            continue
        seeds = SEEDS_SIX if pd.startswith("sled") else SEEDS_TEN
        rec, line = {"redraw": name, "rule_pd": pd, "rule_kept": kept}, [name]
        for b in B:
            p = paired(get(b, pd), get(b, kept), seeds)
            resets = [r["n_pd_reset"] for s, r in get(b, pd).items() if s in seeds and r["n_pd_reset"] is not None]
            rec.update({f"{b}_ratio": p["median_ratio"], f"{b}_lo": p["lo"], f"{b}_hi": p["hi"],
                        f"{b}_pd_higher": p["higher_seeds"], f"{b}_seeds": p["N"],
                        f"{b}_resets_min": min(resets) if resets else None,
                        f"{b}_resets_max": max(resets) if resets else None})
            line.append(f"{fmt(p['median_ratio'])} [{fmt(p['lo'])},{fmt(p['hi'])}] {p['higher_seeds']} "
                        f"resets {min(resets) if resets else '-'}-{max(resets) if resets else '-'}"
                        if p["N"] else "-")
        out.append(rec)
        lines.append(line)
    write_csv(os.path.join(args.out_dir, "memory_rule.csv"), out,
              ["redraw", "rule_pd", "rule_kept"] + [f"{b}_{k}" for b in B for k in
                                                  ("ratio", "lo", "hi", "pd_higher", "seeds", "resets_min", "resets_max")])
    print_table("Table C.5, memory rule: error under the PD rule / error with the memory kept, median "
                "[interval] k = seeds higher under PD, resets per run", ["redraw"] + [SHORT[b] for b in B], lines)

    # ---- Table 3 / C.4: ablation study (block D: the rebuilt sets of Table 4 paired with the fixed set)
    out, lines = [], []
    for block, cfg, ref, seeds in ABLATION:
        if not any(get(b, cfg) for b in B):
            continue
        rec, line = {"block": block, "configuration": NAMES[cfg], "rule": cfg, "reference": ref}, [block, NAMES[cfg]]
        for b in B:
            p = paired(get(b, cfg), get(b, ref), seeds)
            rec.update({f"{b}_{k}": p[k] for k in ("median_ratio", "lo", "hi", "lower_seeds", "N",
                                                  "failed", "failed_ref", "mark")})
            if not p["N"]:
                line.append("-")
                continue
            arrow = {"lower": " v", "higher": " ^"}.get(p["mark"], "")
            fl = (f" ({p['failed']} and {p['failed_ref']} failed)" if p["failed_ref"] else
                  f" ({p['failed']} failed)" if p["failed"] else "")
            line.append(f"{fmt(p['median_ratio'])}{arrow} {p['lower_seeds']}/{p['N']}{fl}")
        out.append(rec)
        lines.append(line)
    write_csv(os.path.join(args.out_dir, "ablation.csv"), out,
              ["block", "configuration", "rule", "reference"] + [f"{b}_{k}" for b in B for k in
              ("median_ratio", "lo", "hi", "lower_seeds", "N", "failed", "failed_ref", "mark")])
    print_table("Table 3 (blocks A-C) and Table C.4, block D: median paired ratio to the reference "
                "(v lower, ^ higher), seeds with a lower error, failed seeds (intervals: ablation.csv)",
                ["block", "configuration"] + [SHORT[b] for b in B], lines)

    # ---- Fig. 4 / Table C.1: set size
    sizes = sorted({r["n"] for r in rows if r["rule"] in SET_SIZE})
    out, lines = [], []
    for b in B:
        for n in sizes:
            cells_n = {rule: median_cell(get(b, rule, n), SEEDS_SIX) for rule in SET_SIZE if get(b, rule, n)}
            if not cells_n:
                continue
            mk = bold_marks(cells_n)
            rec = {"benchmark": b, "n": n}
            for rule in SET_SIZE:
                c = cells_n.get(rule, {"median": None, "failed": 0, "seeds": 0})
                # Table C.2: time per QN iteration of seed 2 (the whole run: wall clock time over
                # the QN iterations done, so it includes the construction of the set and the logging)
                r2 = get(b, rule, n).get(2)
                ms = (1e3 * r2["wall_clock_s"] / r2["qn_iterations_done"]
                      if r2 and finite(r2["wall_clock_s"]) and r2["qn_iterations_done"] else None)
                rec.update({f"{rule}_median": c["median"], f"{rule}_failed": c["failed"],
                            f"{rule}_seeds": c["seeds"], f"{rule}_bold": int(mk.get(rule, False)),
                            f"{rule}_ms_per_iteration": ms})
            out.append(rec)
            lines.append([SHORT[b], n] + [err_cell(cells_n[r], mk.get(r)) if r in cells_n else "-"
                                          for r in SET_SIZE])
    write_csv(os.path.join(args.out_dir, "set_size.csv"), out,
              ["benchmark", "n"] + [f"{r}_{k}" for r in SET_SIZE
                                    for k in ("median", "failed", "seeds", "bold", "ms_per_iteration")])
    print_table("Fig. 4 / Table C.1, set-size study: median error over six seeds",
                ["benchmark", "n"] + [NAMES[r] for r in SET_SIZE], lines)

    # ---- Table A.1, last block: the share with 8 probes
    out, lines = [], []
    for b in B:
        P, X = get(b, "sled_kout_rho_probes"), get(b, "sled_kout_rho")
        if not P:
            continue
        ss = [s for s in SEEDS_TEN if s in P and s in X]
        sh_p = [max(P[s]["rho"], 0.0) for s in ss if finite(P[s]["rho"])]
        dsh = [max(P[s]["rho"], 0.0) - max(X[s]["rho"], 0.0) for s in ss
               if finite(P[s]["rho"]) and finite(X[s]["rho"])]
        p = paired(P, X, SEEDS_TEN)
        rec = {"benchmark": b, "seeds": len(ss), "median_share_probes": statistics.median(sh_p) if sh_p else None,
               "share_change_min": min(dsh) if dsh else None, "share_change_max": max(dsh) if dsh else None,
               "error_ratio": p["median_ratio"], "lo": p["lo"], "hi": p["hi"],
               "failed_probes": p["failed"], "failed_exact": p["failed_ref"]}
        out.append(rec)
        lines.append([SHORT[b], fmt(rec["median_share_probes"], 2),
                      f"[{fmt(rec['share_change_min'], 2)}, {fmt(rec['share_change_max'], 2)}]",
                      f"{fmt(p['median_ratio'])} [{fmt(p['lo'])}, {fmt(p['hi'])}]",
                      f"{p['failed']} / {p['failed_ref']}"])
    write_csv(os.path.join(args.out_dir, "share_probes.csv"), out,
              ["benchmark", "seeds", "median_share_probes", "share_change_min", "share_change_max",
               "error_ratio", "lo", "hi", "failed_probes", "failed_exact"])
    print_table("Table A.1, last block: share max{rho, 0} with kappa from 8 probes",
                ["benchmark", "median share", "change (probes - exact)", "error ratio probes/exact",
                 "failed probes/exact"], lines)

    # ---- run times (Section 5.2)
    out, lines = [], []
    for rule in MAIN + [r for _, _, _, r in REDRAW if r not in MAIN]:
        if not any(get(b, rule) for b in B):
            continue
        rec, line = {"protocol": NAMES[rule], "rule": rule}, [NAMES[rule]]
        for b in B:
            rs = list(get(b, rule).values())
            qn = [r["wall_clock_s"] / 60 for r in rs if finite(r["wall_clock_s"])]
            st = [r["set_wall_s"] for r in rs if finite(r["set_wall_s"])]
            rec.update({f"{b}_qn_min": statistics.median(qn) if qn else None,
                        f"{b}_set_s": statistics.median(st) if st else None})
            line.append(f"{fmt(rec[f'{b}_qn_min'])} ({fmt(rec[f'{b}_set_s'])})" if qn else "-")
        out.append(rec)
        lines.append(line)
    write_csv(os.path.join(args.out_dir, "run_times.csv"), out,
              ["protocol", "rule"] + [f"{b}_{k}" for b in B for k in ("qn_min", "set_s")])
    print_table("Run times: time of the QN phase in min (construction of the first set in s), "
                "medians over the seeds", ["protocol"] + [SHORT[b] for b in B], lines)
    print(f"\nwrote the tables to {args.out_dir}")


if __name__ == "__main__":
    main()
