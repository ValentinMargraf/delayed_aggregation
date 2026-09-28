"""
P0-1: Statistical significance analysis of decision-level medoid aggregation.

Pure analysis of existing result logs -- NO new BO runs.

For each (hyperprior, benchmark, acquisition function) cell:
  * per-seed FINAL metric for each method (regret for synthetic, best_value for
    real-world; both "lower is better"), aligned to the common final iteration.
  * paired Wilcoxon signed-rank test: Medoid-X vs each baseline, paired by seed.
  * Holm correction across the baseline comparisons within the cell.
  * per-seed ranks -> average ranks per cell; aggregated ranks across cells.
  * Friedman test across cells (on the aligned final metrics).
  * win / tie / loss summary of Medoid-X vs each baseline.

Outputs:
  results/data/p0_1_percell_stats.csv   (all pairwise stats)
  results/data/p0_1_avg_ranks.csv       (average ranks)
  results/tables/p0_1_win_tie_loss.tex  (compact LaTeX summary)
  results/tables/p0_1_avg_ranks.tex     (average-rank LaTeX table)
  results/text/p0_1_summary.md          (one-paragraph write-up)

Pass ``--acq UCB`` to restrict the whole analysis to UCB cells only (outputs get a
``_ucb`` suffix); without the flag the behaviour and the output filenames are
unchanged.

Pass ``--with-fixed-ei`` (on top of ``--acq UCB``) to additionally include the EI
cells for which the decision-level method was *re-run after the acquisition-function
bug fix* (P0-2 ablation, operator ``xmedian`` == the paper's plotted "SD Median").
In those cells the logged, AF-corrupted ``SD Median`` EI rows are DISCARDED and
replaced by the ablation trajectories; the baselines keep their original EI logs,
which were always valid. EI cells without such a re-run are left out entirely.
"""
import argparse
import ast
import glob
import os
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon, friedmanchisquare

HERE = os.path.dirname(os.path.abspath(__file__))
DF = os.path.join(HERE, "dataframes")
OUT = os.path.join(HERE, "results")
# ablation result CSVs are written to results/data/ablation; the cluster
# sync drops a second copy at the repo-level data/ablation. Scan both.
ABL_DIRS = [os.path.join(OUT, "data", "ablation"),
            os.path.join(os.path.dirname(HERE), "data", "ablation")]

# set from the CLI; None == all acquisition functions (original behaviour)
ACQ_FILTER = None
SUFFIX = ""
WITH_FIXED_EI = False

# --- AF-bug-fixed decision-level EI runs (P0-2 ablation) --------------------
# ablation benchmark -> (group, testfunction, hyperprior) of the matching cell in
# the logged results. Only these EI cells can be analysed apples-to-apples: the
# ablation reproduces the logged setup exactly (same Sobol init per seed, same
# box, same noise, num_gp_samples/M = 16, same iteration budget), the only
# difference being that the acquisition function is now genuinely threaded
# through the decision-level aggregation.
FIXED_EI_OP = "xmedian"   # coordinate-wise median = the paper's plotted operator
FIXED_EI_M = 16
FIXED_EI_CELLS = {
    "levy3":       ("synthetic", "levy3",       "default_botorch_rbf"),
    "rosenbrock4": ("synthetic", "rosenbrock4", "default_botorch_rbf"),
    "ackley6":     ("synthetic", "ackley6",     "default_botorch_rbf"),
    "levy32":      ("high-dim",  "levy32",      "saasbo"),
    # d=50 corrected-EI runs (cluster, 180-iteration budget; the analysis aligns
    # every method to the common final iteration, so the 303-point baselines are
    # truncated to 180 automatically)
    "ackley50":    ("high-dim",  "ackley50",    "saasbo"),
    "griewank50":  ("high-dim",  "griewank50",  "saasbo"),
    # appendix benchmarks, both hyperpriors (operator_ablation.py appendix grid)
    "ackley3":         ("synthetic", "ackley3",     "default_botorch_rbf"),
    "ackley3_saas":    ("synthetic", "ackley3",     "saasbo"),
    "rastrigin4":      ("synthetic", "rastrigin4",  "default_botorch_rbf"),
    "rastrigin4_saas": ("synthetic", "rastrigin4",  "saasbo"),
    "levy6":           ("synthetic", "levy6",       "default_botorch_rbf"),
    "levy6_saas":      ("synthetic", "levy6",       "saasbo"),
    "branin2":         ("synthetic", "branin2",     "default_botorch_rbf"),
    "branin2_saas":    ("synthetic", "branin2",     "saasbo"),
    "hartmann3":       ("synthetic", "hartmann3",   "default_botorch_rbf"),
    "hartmann3_saas":  ("synthetic", "hartmann3",   "saasbo"),
    "hartmann6":       ("synthetic", "hartmann6",   "default_botorch_rbf"),
    "hartmann6_saas":  ("synthetic", "hartmann6",   "saasbo"),
    # real-world (SAASBO only), metric column is best_value not regret
    "lasso_breast_cancer": ("real-world", "lasso_breast_cancer", "saasbo"),
    "robot":               ("real-world", "robot",               "saasbo"),
    "rover":               ("real-world", "rover",               "saasbo"),
}
# EI cells that are deliberately NOT included (no post-fix decision-level run)
FIXED_EI_MISSING = ["rover"]
# every (group, testfunction) seen in the raw logs, incl. ones with no usable cell
ALL_FUNCS = set()

# code method name -> paper label
MAIN = "SD Median"
MAIN_LABEL = r"Medoid $\mathcal{X}$"
BASELINES = {
    "Fully bayesian":         "F.B. mean",
    "Fully bayesian median":  "F.B. median",
    "SAASBO":                 r"mean $\mathcal{Q}$",
    "Aggregation median":     r"median $\mathcal{Q}$",
    "Aggregation UCB":        r"UCB $\mathcal{Q}$",
}
# single-GP baseline is AF-dependent
SINGLE_GP = {"UCB": "Standard UCB", "EI": "Expected Improvement"}
SINGLE_GP_LABEL = "single GP"

ALPHA = 0.05

# which merged files to load and the metric column each uses
SOURCES = [
    ("dataframes/bbob/merged_results.csv",     "regret",     "synthetic"),
    ("dataframes/high_dim/merged_results.csv", "regret",     "high-dim"),
    ("dataframes/hpo/merged_results.csv",      "best_value", "real-world"),
]


def parse_traj(s):
    if not isinstance(s, str) or not s.strip().startswith("["):
        return None
    try:
        v = ast.literal_eval(s)
        return [float(x) for x in v]
    except Exception:
        return None


def load_fixed_ei():
    """Post-AF-fix decision-level EI trajectories from the P0-2 ablation CSVs.

    Returns a list of rows in the same schema as ``load``, labelled as the main
    method so they slot straight into the existing cells.
    """
    found = {}   # (bench, seed) -> trajectory; first directory wins, longest kept
    for d in ABL_DIRS:
        for bench in FIXED_EI_CELLS:
            pat = os.path.join(d, f"{bench}__EI__{FIXED_EI_OP}__M{FIXED_EI_M}__seed*.csv")
            for path in sorted(glob.glob(pat)):
                df = pd.read_csv(path)
                if df.empty:
                    continue
                seed = int(df["seed"].iloc[0])
                # real-world cells are compared on best_value (see SOURCES), the
                # synthetic ones on regret; identical here since fmin = 0, but read
                # the column the comparison actually uses
                col = ("best_value" if FIXED_EI_CELLS[bench][0] == "real-world"
                       else "regret")
                traj = [float(v) for v in df.sort_values("iteration")[col]]
                key = (bench, seed)
                if key not in found or len(traj) > len(found[key]):
                    found[key] = traj
    rows = []
    for (bench, seed), traj in sorted(found.items()):
        group, func, hyper = FIXED_EI_CELLS[bench]
        rows.append({"group": group, "hyperprior": hyper, "testfunction": func,
                     "acq_func": "EI", "method": MAIN, "seed": seed, "traj": traj})
    return rows


def load():
    rows = []
    fixed_ei = load_fixed_ei() if WITH_FIXED_EI else []
    # (group, testfunction, hyperprior) cells that get a re-run main method
    fixed_cells = {(r["group"], r["testfunction"], r["hyperprior"]) for r in fixed_ei}
    for rel, metric, group in SOURCES:
        path = os.path.join(HERE, rel)
        if not os.path.exists(path):
            continue
        df = pd.read_csv(path)
        # keep only alpha_cut == 0 (no model filtering) if column present
        if "alpha_cut" in df.columns:
            df = df[df["alpha_cut"].fillna(0) == 0]
        df = df[df.get("status", "done") == "done"] if "status" in df.columns else df
        if ACQ_FILTER is not None:
            keep = df["acq_func"] == ACQ_FILTER
            if WITH_FIXED_EI:
                # additionally keep the EI *baselines* of the re-run cells; the
                # logged EI rows of the main method itself are AF-corrupted and
                # are dropped in favour of the ablation trajectories.
                in_cell = df.apply(
                    lambda r: (group, r["testfunction"], r["hyperprior"]) in fixed_cells,
                    axis=1) if len(df) else pd.Series(dtype=bool)
                keep = keep | ((df["acq_func"] == "EI") & in_cell
                               & (df["method"] != MAIN))
            df = df[keep]
        ALL_FUNCS.update((group, f) for f in df["testfunction"].dropna().unique())
        for _, r in df.iterrows():
            traj = parse_traj(r[metric])
            if traj is None or len(traj) == 0:
                continue
            rows.append({
                "group": group,
                "hyperprior": r["hyperprior"],
                "testfunction": r["testfunction"],
                "acq_func": r["acq_func"],
                "method": r["method"],
                "seed": int(r["seed"]),
                "traj": traj,
            })
    rows.extend(fixed_ei)
    return pd.DataFrame(rows)


def final_metrics_for_cell(cell):
    """Return dict method -> {seed: final_metric} aligned to common final iter."""
    # dedup (method, seed): keep the longest trajectory
    best = {}
    for _, r in cell.iterrows():
        key = (r["method"], r["seed"])
        if key not in best or len(r["traj"]) > len(best[key]):
            best[key] = r["traj"]
    if not best:
        return {}, 0
    common_len = min(len(t) for t in best.values())
    idx = common_len - 1
    out = {}
    for (m, s), t in best.items():
        out.setdefault(m, {})[s] = t[idx]
    return out, common_len


def analyze():
    data = load()
    percell = []
    rank_records = []
    friedman_records = []

    cells = data.groupby(["group", "hyperprior", "testfunction", "acq_func"])
    for (group, hyper, func, acq), cell in cells:
        fm, clen = final_metrics_for_cell(cell)
        if MAIN not in fm:
            continue
        methods_present = [MAIN] + [b for b in BASELINES if b in fm]
        sg = SINGLE_GP.get(acq)
        if sg and sg in fm:
            methods_present.append(sg)

        # ----- pairwise Medoid vs each baseline -----
        pvals, comps = [], []
        for b in methods_present[1:]:
            main_s = fm[MAIN]
            base_s = fm[b]
            seeds = sorted(set(main_s) & set(base_s))
            if len(seeds) < 6:  # too few pairs for a meaningful signed-rank test
                comps.append((b, len(seeds), np.nan, np.nan, "n/a"))
                pvals.append(np.nan)
                continue
            a = np.array([main_s[s] for s in seeds])
            c = np.array([base_s[s] for s in seeds])
            diff = c - a  # >0 => medoid better (lower regret)
            med_diff = float(np.median(diff))
            if np.allclose(diff, 0):
                p = 1.0
            else:
                p = wilcoxon(a, c, zero_method="wilcox", alternative="two-sided").pvalue
            comps.append((b, len(seeds), med_diff, p, None))
            pvals.append(p)

        # Holm correction across baselines within the cell
        valid = [(i, p) for i, p in enumerate(pvals) if not np.isnan(p)]
        holm = [np.nan] * len(pvals)
        if valid:
            order = sorted(valid, key=lambda t: t[1])
            m = len(order)
            prev = 0.0
            for rank, (i, p) in enumerate(order):
                adj = min(1.0, (m - rank) * p)
                adj = max(adj, prev)  # enforce monotonicity
                holm[i] = adj
                prev = adj

        for k, (b, n, med_diff, p, note) in enumerate(comps):
            if note == "n/a":
                outcome = "n/a"
            else:
                p_h = holm[k]
                if p_h < ALPHA and med_diff > 0:
                    outcome = "win"
                elif p_h < ALPHA and med_diff < 0:
                    outcome = "loss"
                else:
                    outcome = "tie"
            percell.append({
                "group": group, "hyperprior": hyper, "testfunction": func,
                "acq_func": acq, "baseline": BASELINES.get(b, SINGLE_GP_LABEL),
                "n_seeds": n, "median_diff": med_diff, "p_raw": p,
                "p_holm": holm[k], "outcome": outcome, "final_iter": clen,
            })

        # ----- per-seed ranks over the methods present -----
        common_seeds = set.intersection(*[set(fm[m]) for m in methods_present])
        common_seeds = sorted(common_seeds)
        if len(common_seeds) >= 6:
            mat = np.array([[fm[m][s] for m in methods_present] for s in common_seeds])
            # rank 1 = best = lowest metric; average ties
            ranks = np.apply_along_axis(
                lambda row: pd.Series(row).rank(method="average").values, 1, mat)
            avg = ranks.mean(axis=0)
            for m, a in zip(methods_present, avg):
                rank_records.append({
                    "group": group, "hyperprior": hyper, "testfunction": func,
                    "acq_func": acq,
                    "method": MAIN_LABEL if m == MAIN else BASELINES.get(m, SINGLE_GP_LABEL),
                    "avg_rank": a, "n_methods": len(methods_present),
                })
            # Friedman across methods for this cell
            try:
                fr = friedmanchisquare(*[mat[:, j] for j in range(mat.shape[1])])
                friedman_records.append({
                    "group": group, "hyperprior": hyper, "testfunction": func,
                    "acq_func": acq, "friedman_p": fr.pvalue, "n_seeds": len(common_seeds),
                })
            except Exception:
                pass

    return (pd.DataFrame(percell), pd.DataFrame(rank_records),
            pd.DataFrame(friedman_records))


def write_outputs(percell, ranks, friedman):
    os.makedirs(os.path.join(OUT, "data"), exist_ok=True)
    os.makedirs(os.path.join(OUT, "tables"), exist_ok=True)
    os.makedirs(os.path.join(OUT, "text"), exist_ok=True)
    percell.to_csv(os.path.join(OUT, "data", f"p0_1_percell_stats{SUFFIX}.csv"), index=False)
    ranks.to_csv(os.path.join(OUT, "data", f"p0_1_avg_ranks{SUFFIX}.csv"), index=False)
    friedman.to_csv(os.path.join(OUT, "data", f"p0_1_friedman{SUFFIX}.csv"), index=False)

    # ---- win/tie/loss summary: rows=baseline, cols=win/tie/loss (over all cells) ----
    wtl = (percell[percell["outcome"] != "n/a"]
           .groupby(["baseline", "outcome"]).size().unstack(fill_value=0))
    for c in ["win", "tie", "loss"]:
        if c not in wtl.columns:
            wtl[c] = 0
    wtl = wtl[["win", "tie", "loss"]]
    order = ["F.B. mean", "F.B. median", r"mean $\mathcal{Q}$",
             r"median $\mathcal{Q}$", r"UCB $\mathcal{Q}$", "single GP"]
    wtl = wtl.reindex([o for o in order if o in wtl.index])

    n_cells = percell[["group", "hyperprior", "testfunction", "acq_func"]].drop_duplicates().shape[0]
    acq_note = f" (\\textsc{{{ACQ_FILTER}}} only)" if ACQ_FILTER else ""
    lines = [
        r"% P0-1 win/tie/loss of Medoid X vs each baseline, aggregated over all",
        r"% (benchmark x AF x hyperprior) cells. Win: Holm-corrected p<0.05 and",
        r"% median paired difference favors Medoid X. Tie: not significant.",
        r"\begin{table}[t]", r"\centering",
        r"\caption{Statistical comparison of decision-level Medoid~$\mathcal{X}$ "
        r"aggregation against each baseline" + acq_note + r" across all "
        f"{n_cells} benchmark\\,$\\times$\\,prior settings "
        r"(paired Wilcoxon signed-rank per seed, Holm-corrected within each setting; "
        r"win $=$ $p<0.05$ and lower final regret).}",
        r"\label{tab:p0-1-wtl}", r"\begin{tabular}{lccc}", r"\toprule",
        r"Baseline & Medoid wins & ties & Medoid loses \\", r"\midrule",
    ]
    for b, row in wtl.iterrows():
        lines.append(f"{b} & {int(row['win'])} & {int(row['tie'])} & {int(row['loss'])} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    with open(os.path.join(OUT, "tables", f"p0_1_win_tie_loss{SUFFIX}.tex"), "w") as f:
        f.write("\n".join(lines))

    # ---- average ranks table (aggregated across cells, and by group) ----
    def agg_rank(sub):
        return sub.groupby("method")["avg_rank"].mean()
    overall = agg_rank(ranks).sort_values()
    by_group = {g: agg_rank(sub) for g, sub in ranks.groupby("group")}
    methods_sorted = overall.index.tolist()
    groups = ["synthetic", "high-dim", "real-world"]
    tl = [r"\begin{table}[t]", r"\centering",
          r"\caption{Average ranks (lower is better) over all "
          r"benchmark\,$\times$\,AF settings, per benchmark group and overall. "
          r"Ranks computed per seed across the compared methods, averaged over seeds "
          r"and settings.}", r"\label{tab:p0-1-ranks}",
          r"\begin{tabular}{l" + "c" * (len(groups) + 1) + r"}", r"\toprule",
          "Method & " + " & ".join([g for g in groups] + ["overall"]) + r" \\", r"\midrule"]
    for m in methods_sorted:
        cells = []
        for g in groups:
            v = by_group.get(g, pd.Series()).get(m, np.nan)
            cells.append("--" if pd.isna(v) else f"{v:.2f}")
        cells.append(f"{overall[m]:.2f}")
        name = r"\textbf{" + m + r"}" if m == MAIN_LABEL else m
        tl.append(f"{name} & " + " & ".join(cells) + r" \\")
    tl += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    with open(os.path.join(OUT, "tables", f"p0_1_avg_ranks{SUFFIX}.tex"), "w") as f:
        f.write("\n".join(tl))

    # ---- summary paragraph ----
    tot = wtl.sum()
    medoid_overall_rank = overall.get(MAIN_LABEL, np.nan)
    best_method = overall.index[0]
    n_sig_friedman = int((friedman["friedman_p"] < ALPHA).sum()) if len(friedman) else 0
    # Hoisted out of the f-string below: a backslash inside an f-string
    # *expression* is a SyntaxError before Python 3.12, and these labels are raw
    # LaTeX. Keeping them in local names makes the template work on 3.10 too.
    wtl_fb_mean = fmt(wtl, "F.B. mean")
    wtl_fb_med = fmt(wtl, "F.B. median")
    wtl_mean_q = fmt(wtl, r"mean $\mathcal{Q}$")
    wtl_med_q = fmt(wtl, r"median $\mathcal{Q}$")
    wtl_ucb_q = fmt(wtl, r"UCB $\mathcal{Q}$")
    wtl_sgp = fmt(wtl, "single GP")
    para = f"""# P0-1 Statistical significance -- summary

**Setup.** Final-iteration metric per seed (simple regret for synthetic benchmarks,
best observed value for real-world tasks; lower is better), aligned to the common
final iteration within each benchmark×AF×hyperprior setting. Number of seeds:
~10 for synthetic (low- and high-dimensional), ~30 for real-world tasks -- reported
per cell in `p0_1_percell_stats.csv`. Note: this is fewer seeds for the synthetic
benchmarks than the "30" stated in the current figure captions; the captions should
be corrected to the actual seed counts (or the synthetic runs extended to 30 seeds).

**Pairwise tests.** For each setting we run a paired Wilcoxon signed-rank test of
Medoid~X against each baseline, paired by seed, with Holm correction across the
baselines within the setting. Aggregated over all {n_cells} settings, Medoid~X's
win/tie/loss record is: F.B. mean {wtl_fb_mean}, F.B. median
{wtl_fb_med}, mean Q {wtl_mean_q}, median Q
{wtl_med_q}, UCB Q {wtl_ucb_q},
single GP {wtl_sgp} (win/tie/loss). In total Medoid~X records
{int(tot['win'])} wins, {int(tot['tie'])} ties and {int(tot['loss'])} losses
across all baseline comparisons.

**Ranks.** Averaging ranks per seed across the compared methods and then over all
settings, the best average rank is achieved by **{best_method}**
(Medoid~X overall average rank = {medoid_overall_rank:.2f}). A Friedman test across
methods is significant (p<0.05) in {n_sig_friedman}/{len(friedman)} settings.

See `tables/p0_1_win_tie_loss.tex` and `tables/p0_1_avg_ranks.tex` for the
LaTeX tables, and `data/p0_1_percell_stats.csv` for the full per-cell
p-values and effect sizes.
"""
    with open(os.path.join(OUT, "text", f"p0_1_summary{SUFFIX}.md"), "w") as f:
        f.write(para)

    write_markdown(percell, wtl, overall, by_group, groups, friedman, n_cells)
    return wtl, overall, friedman


def _md_table(headers, rows):
    out = ["| " + " | ".join(headers) + " |",
           "|" + "|".join(["---"] * len(headers)) + "|"]
    for r in rows:
        out.append("| " + " | ".join(str(c) for c in r) + " |")
    return "\n".join(out)


def write_markdown(percell, wtl, overall, by_group, groups, friedman, n_cells):
    """Human-readable markdown version of the significance results."""
    title = "# P0-1 Statistical Significance — Medoid $\\mathcal{X}$ vs. baselines"
    if ACQ_FILTER is not None:
        title += (f" ({ACQ_FILTER} + AF-fixed EI cells)" if WITH_FIXED_EI
                  else f" ({ACQ_FILTER} only)")
    md = [title, ""]
    if ACQ_FILTER is not None and WITH_FIXED_EI:
        md += ["**All " + ACQ_FILTER + " cells, plus the EI cells whose decision-level "
               "runs were repeated after the acquisition-function fix.** Every benchmark "
               "of the paper (main text *and* appendix) for which decision-level results "
               "exist enters through its " + ACQ_FILTER + " cells, both hyperpriors. On "
               "top of that, "
               f"**{len(FIXED_EI_CELLS)} EI cells** ("
               + ", ".join(f"`{b}`" for b in FIXED_EI_CELLS)
               + ") are included: there Medoid $\\mathcal{X}$ comes from the P0-2 "
                 "ablation re-runs (operator `xmedian`, i.e. the coordinate-wise median "
                 "the paper plots, now genuinely running EI), while the baselines keep "
                 "their original EI logs — those were never affected by the bug. The "
                 "AF-corrupted `SD Median` EI rows are discarded, not averaged in.", ""]
    elif ACQ_FILTER is not None:
        md += ["**Restricted to the " + ACQ_FILTER + " cells only** — every benchmark of the "
               "paper (main text *and* appendix) for which decision-level results exist, "
               "both hyperpriors.", ""]
    md.append(
        "Final-iteration metric per seed (simple regret for synthetic, best observed "
        "value for real-world; lower is better), aligned to the common final iteration "
        "within each *benchmark × AF × hyperprior* setting. Paired **Wilcoxon "
        "signed-rank** test per baseline, paired by seed, **Holm-corrected** across "
        "baselines within each setting. A **win** = Holm $p<0.05$ **and** lower median "
        "regret for the medoid; **tie** = not significant; **loss** = significantly "
        "worse. Aggregated over all " + str(n_cells) + " settings.")
    md.append("")
    if ACQ_FILTER == "UCB" and WITH_FIXED_EI:
        md.append("> **Caveats.** (1) Seed counts: ~10 for synthetic (low- & high-dim), "
                  "~30 for real-world — not the 30 stated in the synthetic captions. "
                  "(2) Every cell here is free of the decision-level EI/UCB "
                  "acquisition-function bug: the UCB cells were never affected, and in "
                  "the EI cells our method is the post-fix re-run. (3) The EI evidence "
                  "is only as broad as the re-runs: `"
                  + "`, `".join(FIXED_EI_MISSING) + "` have no post-fix decision-level EI "
                  "runs yet, so the high-dimensional EI claim rests on `levy32` alone. "
                  "(4) The ablation re-runs match the logged setup exactly (same Sobol "
                  "initial design per seed, same box/noise, $M=16$, same budget), so the "
                  "pairing by seed is a genuine paired comparison.")
    elif ACQ_FILTER == "UCB":
        md.append("> **Caveats.** (1) Seed counts: ~10 for synthetic (low- & high-dim), "
                  "~30 for real-world — not the 30 stated in the synthetic captions. "
                  "(2) These are the UCB cells only, i.e. the comparison that is *not* "
                  "affected by the decision-level EI/UCB acquisition-function bug: here "
                  "both our method and every baseline genuinely run UCB.")
    else:
        md.append("> **Caveats.** (1) Seed counts: ~10 for synthetic (low- & high-dim), "
                  "~30 for real-world — not the 30 stated in the synthetic captions. "
                  "(2) Decision-level EI cells currently reflect UCB-internal candidate "
                  "generation (known AF bug, to be fixed separately); UCB and real-world "
                  "cells are unaffected.")
    md.append("")

    # 1) win / tie / loss
    md.append("## Win / tie / loss (over all settings)")
    md.append("")
    rows = [[b, int(r["win"]), int(r["tie"]), int(r["loss"])] for b, r in wtl.iterrows()]
    md.append(_md_table(["Baseline", "Medoid wins", "ties", "Medoid loses"], rows))
    md.append("")

    # 1b) same record, split by acquisition function
    if WITH_FIXED_EI:
        md.append("### Split by acquisition function (W/T/L)")
        md.append("")
        sub_ok = percell[percell["outcome"] != "n/a"]
        def wtl_for(acq):
            t = (sub_ok[sub_ok["acq_func"] == acq]
                 .groupby(["baseline", "outcome"]).size().unstack(fill_value=0))
            for c in ["win", "tie", "loss"]:
                if c not in t.columns:
                    t[c] = 0
            return t
        t_ucb, t_ei = wtl_for(ACQ_FILTER), wtl_for("EI")
        n_ucb = sub_ok[sub_ok.acq_func == ACQ_FILTER][
            ["group", "hyperprior", "testfunction"]].drop_duplicates().shape[0]
        n_ei = sub_ok[sub_ok.acq_func == "EI"][
            ["group", "hyperprior", "testfunction"]].drop_duplicates().shape[0]
        srows = []
        for b in wtl.index:
            def cell(t):
                if b not in t.index:
                    return "—"
                r = t.loc[b]
                return f"{int(r['win'])}/{int(r['tie'])}/{int(r['loss'])}"
            srows.append([b, cell(t_ucb), cell(t_ei)])
        md.append(_md_table(["Baseline", f"{ACQ_FILTER} ({n_ucb} cells)",
                             f"EI, post-fix ({n_ei} cells)"], srows))
        md.append("")

    # 2) average ranks
    md.append("## Average ranks (lower is better)")
    md.append("")
    rrows = []
    for m in overall.index:
        cells = []
        for g in groups:
            v = by_group.get(g, pd.Series()).get(m, np.nan)
            cells.append("—" if pd.isna(v) else f"{v:.2f}")
        name = f"**{m}**" if m == MAIN_LABEL else m
        rrows.append([name] + cells + [f"{overall[m]:.2f}"])
    md.append(_md_table(["Method"] + groups + ["overall"], rrows))
    md.append("")
    nsig = int((friedman["friedman_p"] < ALPHA).sum()) if len(friedman) else 0
    md.append(f"Friedman test across methods significant ($p<0.05$) in "
              f"**{nsig}/{len(friedman)}** settings.")
    md.append("")

    if WITH_FIXED_EI:
        md.append("### Average ranks by acquisition function")
        md.append("")
        by_acq = {a: sub.groupby("method")["avg_rank"].mean()
                  for a, sub in ranks.groupby("acq_func")}
        acq_cols = [ACQ_FILTER, "EI"]
        arows = []
        for m in overall.index:
            cells = []
            for a in acq_cols:
                v = by_acq.get(a, pd.Series()).get(m, np.nan)
                cells.append("—" if pd.isna(v) else f"{v:.2f}")
            # EI, high-dim only (levy32) -- the cell the high-dim story rests on
            hd = ranks[(ranks.acq_func == "EI") & (ranks.group == "high-dim")]
            v_hd = hd.groupby("method")["avg_rank"].mean().get(m, np.nan)
            cells.append("—" if pd.isna(v_hd) else f"{v_hd:.2f}")
            name = f"**{m}**" if m == MAIN_LABEL else m
            arows.append([name] + cells + [f"{overall[m]:.2f}"])
        md.append(_md_table(["Method", f"{ACQ_FILTER} cells", "EI cells (post-fix)",
                             "EI · high-dim (levy32)", "overall"], arows))
        md.append("")

    # 3) per-benchmark outcome grid (W / T / L vs each baseline)
    md.append("## Per-setting outcome grid (Medoid $\\mathcal{X}$ vs. each baseline)")
    md.append("")
    md.append("`W` = medoid significantly better, `L` = significantly worse, "
              "`·` = tie (not significant), `–` = too few seeds.")
    if WITH_FIXED_EI:
        md.append("")
        md.append("Rows marked `EI` are the post-fix cells: Medoid $\\mathcal{X}$ from the "
                  "P0-2 ablation re-run, baselines from the original EI logs.")
    md.append("")
    baseline_order = ["F.B. mean", "F.B. median", r"mean $\mathcal{Q}$",
                      r"median $\mathcal{Q}$", r"UCB $\mathcal{Q}$", "single GP"]
    sym = {"win": "W", "loss": "L", "tie": "·", "n/a": "–"}
    grp_order = {"synthetic": 0, "high-dim": 1, "real-world": 2}
    keys = sorted(percell.groupby(["group", "hyperprior", "testfunction", "acq_func"]).groups,
                  key=lambda k: (grp_order.get(k[0], 9), k[1], k[2], k[3]))
    grid_rows = []
    for (grp, hyper, func, acq) in keys:
        sub = percell[(percell.group == grp) & (percell.hyperprior == hyper)
                      & (percell.testfunction == func) & (percell.acq_func == acq)]
        d = {row["baseline"]: sym.get(row["outcome"], "?") for _, row in sub.iterrows()}
        n = int(sub["n_seeds"].max()) if len(sub) else 0
        label = f"{func} · {acq} · {hyper.replace('default_botorch_rbf','rbf')}"
        grid_rows.append([label, n] + [d.get(b, "–") for b in baseline_order])
    md.append(_md_table(["setting (func · AF · prior)", "n"] + baseline_order, grid_rows))
    md.append("")

    # 4) coverage: which benchmarks made it into the analysis and which did not
    md.append("## Benchmark coverage")
    md.append("")
    covered = set(zip(percell["group"], percell["testfunction"]))
    cells = percell.groupby(["testfunction", "hyperprior"])["outcome"]
    usable_cells = {k for k, v in cells if (v != "n/a").any()}
    all_cells = set(cells.groups)
    md.append(f"Benchmarks present in the logs: **{len(ALL_FUNCS)}** (main text *and* "
              f"appendix); with decision-level (Medoid $\\mathcal{{X}}$) runs: "
              f"**{len(covered)}**. Of the {len(all_cells)} benchmark $\\times$ prior "
              f"combinations (pooling the acquisition functions), **{len(usable_cells)}** "
              f"have $\\ge 6$ paired seeds and are actually tested.")
    md.append("")
    missing = sorted(f for _, f in ALL_FUNCS - covered)
    too_few = sorted(all_cells - usable_cells)
    if missing:
        md.append("* No Medoid $\\mathcal{X}$ runs logged (cannot be tested): "
                  + ", ".join(f"`{f}`" for f in missing))
    if too_few:
        md.append("* Fewer than 6 paired seeds, reported as `–` above: "
                  + ", ".join(f"`{f}`·{h.replace('default_botorch_rbf', 'rbf')}"
                              for f, h in too_few))
    if not missing and not too_few:
        md.append("* All logged benchmarks are covered.")
    if WITH_FIXED_EI:
        ei_cells = sorted({(f, h) for g, h, f, a in
                           percell[percell.acq_func == "EI"][
                               ["group", "hyperprior", "testfunction", "acq_func"]]
                           .drop_duplicates().itertuples(index=False, name=None)})
        md.append("* EI cells included (decision-level method re-run after the AF fix): "
                  + ", ".join(f"`{f}`·{h.replace('default_botorch_rbf', 'rbf')}"
                              for f, h in ei_cells))
        md.append("* EI cells **not** included — no post-fix decision-level run exists: "
                  + ", ".join(f"`{f}`" for f in FIXED_EI_MISSING)
                  + ", and every other EI cell of the logs (their `SD Median` "
                    "trajectories are the AF-corrupted, UCB-generated ones).")
    md.append("")

    with open(os.path.join(OUT, "text", f"p0_1_significance{SUFFIX}.md"), "w") as f:
        f.write("\n".join(md))


def fmt(wtl, b):
    if b in wtl.index:
        r = wtl.loc[b]
        return f"{int(r['win'])}/{int(r['tie'])}/{int(r['loss'])}"
    return "n/a"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--acq", default=None, choices=["UCB", "EI"],
                    help="restrict the analysis to a single acquisition function; "
                         "outputs get a _<acq> suffix")
    ap.add_argument("--with-fixed-ei", action="store_true",
                    help="additionally include the EI cells whose decision-level runs "
                         "were repeated after the AF fix (P0-2 ablation, xmedian); "
                         "requires --acq")
    a = ap.parse_args()
    if a.acq:
        ACQ_FILTER = a.acq
        SUFFIX = "_" + a.acq.lower()
        print(f"[filter] acquisition function = {ACQ_FILTER}; outputs suffixed '{SUFFIX}'")
    if a.with_fixed_ei:
        if not a.acq:
            ap.error("--with-fixed-ei requires --acq (e.g. --acq UCB)")
        WITH_FIXED_EI = True
        n_fixed = len(load_fixed_ei())
        print(f"[fixed-EI] injecting {n_fixed} post-fix decision-level EI runs "
              f"(operator '{FIXED_EI_OP}') over {len(FIXED_EI_CELLS)} cells")
    percell, ranks, friedman = analyze()
    wtl, overall, fr = write_outputs(percell, ranks, friedman)
    pd.set_option("display.width", 160)
    print("=== win / tie / loss (Medoid X vs baseline, over all cells) ===")
    print(wtl.to_string())
    print("\n=== overall average ranks (lower is better) ===")
    print(overall.round(3).to_string())
    print(f"\n=== Friedman significant cells: "
          f"{int((fr['friedman_p']<ALPHA).sum())}/{len(fr)} ===")
    print(f"\nTotal cells analyzed: "
          f"{percell[['group','hyperprior','testfunction','acq_func']].drop_duplicates().shape[0]}")
    print("Per-group cell counts:")
    print(percell.groupby('group')[['testfunction']].nunique().to_string())
