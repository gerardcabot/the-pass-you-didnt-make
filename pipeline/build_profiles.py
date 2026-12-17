"""Per-player profiles: table (CSV) + one figure per player (forest plot with CIs). Light: reads caches only.

Spec: docs/profile_spec.md. Constants: src/analytics_cup/params.py (nothing hard-coded here).
Inputs: outputs/cache/profile_pass_scores_v9.parquet (pipeline/profile_inputs_v9.py --stage verify).

Components (owner decision 22-10-2026)
  decision    STEP5_PROFILE_SCORE_COL = Dturn (D with the turn-delay P, v9); population reliability from the v9 battery
  sensitivity O5turn (O5 recomputed on the v9 world): risk-neutral version of the same decision score
  risk        (a) risk taken = E_pi[logit P] - logit P_chosen with the v9 P (positive = riskier than the typical
              choice), player mean + CI; (b) O3 b2 appetite (std) +- z*se from outputs/step5_v74_o3_appetite.csv (v5 P)
  support     support v2 (good2_ev_q{STEP5_SUPPORT_Q_MAIN}) of the v9 option file, off-ball unit: share of their
              option rows whose EV is >= the OOF conditional (1 - q) quantile
  execution   exec_turn (real - EV of the chosen option). Shown, not interpreted: no reliable per-player
              signal (split-half reliability fails)

Agreement: player-level Spearman of the decision and sensitivity means over the profiled passers, Fisher-z interval
with the Bonett-Wright variance (1 + r^2 / 2) / (n - 3) at STEP5_CI_LEVEL -> profiles_<score>_sens_agreement.csv
(the README's "player-level Spearman with D"; main CI form only).

Uncertainty: STEP5_PROFILE_CI_FORM (t_cluster: CR1 ratio SE over match clusters, t_{m-1}); rank interval by
STEP5_PROFILE_RANK_FORM. Eligibility: >= n_min passes in both halves (learned, as the v7 battery) and >=
STEP5_PROFILE_MIN_MATCHES matches.

Usage: python pipeline/build_profiles.py [--players all|<ids>] [--ci-form percentile]
"""
import _paths  # noqa: F401  (sys.path: pipeline/, pipeline/lib/, src/)
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "pipeline"))
from analytics_cup import params as P  # noqa: E402
from analytics_cup.config import OUTPUT_DIR  # noqa: E402

CACHE, OUT = OUTPUT_DIR / "cache", OUTPUT_DIR
PASS_FILE = CACHE / "profile_pass_scores_v9.parquet"
OPT_FILE = CACHE / "step5v9_option_outputs.parquet"
APPETITE_CSV = OUT / "step5_v74_o3_appetite.csv"
KEYS = ["match_id", "event_id"]


def learned(name):
    return P.learned_nmin(name)


def eligible(df, unit, n_min, min_m):
    c = df.groupby([unit, "period"]).size().unstack("period")
    both = c[[1, 2]].dropna()
    ok = both.index[(both >= n_min).all(axis=1)]
    nm = df.groupby(unit)["match_id"].nunique()
    return pd.Index([u for u in ok if nm[u] >= min_m]), int(sum(nm[u] < min_m for u in ok))


def player_ci(df, unit, col, units, form, B, seed, alpha):
    """Player means with CIs (t_cluster or match-bootstrap percentile) and percentile-rank intervals.

    League-table convention (Goldstein & Spiegelhalter 1996, JRSS-A 159(3):385-443; Marshall & Spiegelhalter 1998,
    BMJ 316:1701): pct_rank is the median and rank_lo / rank_hi the 2.5 / 97.5 % quantiles of the same simulated rank
    distribution, so the point lies inside its interval by construction. est_rank is the rank of the raw estimate.
    """
    from scipy.stats import t as tdist
    d = df[df[unit].isin(units) & np.isfinite(df[col])]
    g = d.groupby([unit, "match_id"])[col].agg(["sum", "size"]).reset_index()
    S = g.pivot(index=unit, columns="match_id", values="sum").reindex(units).fillna(0.0)
    N = g.pivot(index=unit, columns="match_id", values="size").reindex(units).fillna(0.0)
    S, N, matches = S.to_numpy(), N.to_numpy(), S.columns
    th = S.sum(1) / N.sum(1)
    m = (N > 0).sum(1)
    rng = np.random.default_rng(seed)
    if form == "t_cluster":
        u = np.where(N > 0, S - th[:, None] * N, 0.0)
        se = np.sqrt(m / (m - 1) * (u ** 2).sum(1)) / N.sum(1)
        q = tdist.ppf(1 - alpha / 2, m - 1)
        lo, hi = th - q * se, th + q * se
        draws = th[None, :] + se[None, :] * tdist.rvs(m - 1, size=(B, len(th)), random_state=rng)
    else:  # match-bootstrap percentile (sensitivity)
        W = rng.multinomial(len(matches), np.full(len(matches), 1 / len(matches)), size=B)
        with np.errstate(invalid="ignore", divide="ignore"):
            draws = (W @ S.T) / (W @ N.T)
        lo, hi = np.nanquantile(draws, alpha / 2, axis=0), np.nanquantile(draws, 1 - alpha / 2, axis=0)
    rk = pd.DataFrame(draws).rank(axis=1, pct=True).to_numpy()
    return pd.DataFrame({"id": units, "mean": th, "ci_lo": lo, "ci_hi": hi,
                         "pct_rank": np.nanmedian(rk, axis=0),
                         "rank_lo": np.nanquantile(rk, alpha / 2, axis=0),
                         "rank_hi": np.nanquantile(rk, 1 - alpha / 2, axis=0),
                         "est_rank": pd.Series(th).rank(pct=True).to_numpy(), "n_matches_unit": m})


def risk_taken(pass_keys):
    """Per pass: E_pi[logit P] - logit P_chosen over the option set (v9 P, pi renormalised on the set)."""
    o = pd.read_parquet(OPT_FILE, columns=KEYS + ["is_option", "is_receiver", "pi", "p"])
    K = o.groupby(KEYS).size().iloc[0]
    n = len(o) // K
    assert (o[KEYS].iloc[::K].astype(str).to_numpy() == pass_keys[KEYS].astype(str).to_numpy()).all()
    R = lambda c: o[c].to_numpy(float).reshape(n, K)  # noqa: E731
    M = R("is_option").astype(bool) | R("is_receiver").astype(bool)
    pi = np.where(M, R("pi"), 0.0)
    pi = pi / pi.sum(1, keepdims=True)
    p = np.where(M, R("p"), 0.5)
    ell = np.log(p / (1 - p))
    ci = R("is_receiver").astype(bool).argmax(1)
    return (pi * ell).sum(1) - ell[np.arange(n), ci]


def support_rows():
    q = P.STEP5_SUPPORT_Q_MAIN.value
    col = f"good2_ev_q{q:g}"
    o = pd.read_parquet(OPT_FILE, columns=KEYS + ["player_id", "period", col])
    return o.rename(columns={col: "support"}), col


def v4_point(df, unit, col, nmin):
    import step5_gate as G
    eng = G.Engine(df["match_id"].to_numpy(), df[unit].to_numpy())
    H1, H2, _ = G.Engine.scores(eng.agg(df.assign(player=df[unit]), [col], "period")[0][col], nmin)
    return float(G.sb(G.rowcorr(H1[:1], H2[:1]))[0])


def reliability_dturn():
    r = pd.read_csv(OUT / "step5_v9_main_v4v5.csv")
    x = r[(r.score == "Dturn") & (r.test == "V4 rel period")].iloc[0]
    return f"{x.value:.2f} [{x.lo:.2f}; {x.hi:.2f}]"


def player_names():
    from analytics_cup.loaders import load_match, match_ids, players_table
    rows = [players_table(load_match(m))[["player_id", "short_name", "team_id", "role"]] for m in match_ids()]
    return pd.concat(rows).drop_duplicates("player_id").rename(columns={"player_id": "passer_id"})


def sens_agreement(tab: pd.DataFrame, level: float) -> pd.DataFrame:
    """Player-level Spearman(dec_mean, sens_mean) with a Fisher-z (Bonett-Wright) interval."""
    from scipy.stats import norm, spearmanr
    d = tab[["dec_mean", "sens_mean"]].dropna()
    n = len(d)
    if n < 4:
        raise ValueError(f"need >= 4 profiled players with both means, got {n}")
    r = float(spearmanr(d["dec_mean"], d["sens_mean"])[0])
    lo = hi = r
    if abs(r) < 1:
        z, se = np.arctanh(r), np.sqrt((1 + r ** 2 / 2) / (n - 3))
        q = norm.ppf(0.5 + level / 2)
        lo, hi = float(np.tanh(z - q * se)), float(np.tanh(z + q * se))
    return pd.DataFrame([{"score": "dec_mean", "sensitivity": "sens_mean", "n_players": n, "spearman": r,
                          "ci_lo": lo, "ci_hi": hi, "ci_level": level, "ci_form": "Fisher z, Bonett-Wright variance"}])


COMPS = [  # key, title, active (ranked)
    ("dec", "Decision quality: decision score D", True),
    ("sens", "Sensitivity check: risk-neutral decision score", False),
    ("risk", "Risk taken: typical minus chosen log-odds of success", False),
    ("sup", f"Off-ball support: share of their options in the top {P.STEP5_SUPPORT_Q_MAIN.value:.0%} for the situation",
     False),
    ("exe", "Execution: realised minus expected value (EV) of the chosen pass", False),
]


def figure(row, pop, notes, cl, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ink, muted, accent, grid = "#1f2328", "#6e7781", "#2f6db5", "#d0d7de"
    fig, axes = plt.subplots(len(COMPS), 1, figsize=(7.2, 1.5 * len(COMPS) + 0.95))
    for ax, (pfx, title, active) in zip(axes, COMPS):
        vals = pop.get(pfx)
        ax.set_yticks([])
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.spines["bottom"].set_color(grid)
        ax.tick_params(colors=muted, labelsize=8.5)
        ax.set_title(title, loc="left", fontsize=10.5, color=ink, pad=25)
        m = row.get(f"{pfx}_mean", np.nan)
        if vals is None or len(vals) == 0 or not np.isfinite(m):
            ax.set_xticks([])
            ax.text(0, 1.03, notes[pfx], color=muted, fontsize=8.5, transform=ax.transAxes, va="bottom")
            ax.text(0, 0.35, "not available for this player (below the minimum sample size)", color=muted,
                    fontsize=8.5, transform=ax.transAxes)
            continue
        jit = np.random.default_rng(0).uniform(-0.25, 0.25, len(vals))
        ax.scatter(vals, jit, s=9, color=grid, zorder=1, linewidths=0)
        col = accent if active else muted
        ax.plot([row[f"{pfx}_ci_lo"], row[f"{pfx}_ci_hi"]], [0, 0], color=col, lw=2, solid_capstyle="round", zorder=2)
        ax.scatter([m], [0], s=48, color=col, edgecolors="white", linewidths=1.5, zorder=3)
        ax.axvline(np.nanmedian(vals), color=muted, lw=0.8, ls=":", zorder=0)
        ax.set_ylim(-0.6, 0.6)
        txt = (f"percentile among eligible players: {row[f'{pfx}_pct_rank']:.0%} [{row[f'{pfx}_rank_lo']:.0%}; "
               f"{row[f'{pfx}_rank_hi']:.0%}]\n{notes[pfx]}")
        ax.text(0, 1.03, txt, color=muted, fontsize=8.5, transform=ax.transAxes, va="bottom")
    name = row.get("short_name") if isinstance(row.get("short_name"), str) else str(row["passer_id"])
    fig.suptitle(f"{name}  ·  {int(row['n_passes'])} passes, {int(row['n_matches'])} matches", x=0.02, ha="left",
                 fontsize=12, color=ink)
    fig.text(0.02, 0.005, f"Dot = player estimate, bar = {cl * 100:.0f} % interval with match-clustered t; grey = all "
                          "eligible players; dotted = population median;\npercentile = median rank over simulated draws, [ ] = its interval (same draws).",
             fontsize=7.5, color=muted)
    fig.tight_layout(rect=(0, 0.045, 1, 0.97), h_pad=2.2)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pass-file", default=str(PASS_FILE))
    ap.add_argument("--score-col", default=P.STEP5_PROFILE_SCORE_COL.value)
    ap.add_argument("--sens-col", default="O5turn")
    ap.add_argument("--exec-col", default="exec_turn")
    ap.add_argument("--ci-form", default=P.STEP5_PROFILE_CI_FORM.value, choices=["t_cluster", "percentile"])
    ap.add_argument("--players", nargs="*", default=["all"], help="'all' or passer ids to draw (table covers all)")
    ap.add_argument("--out-dir", default=str(OUT / "profiles"))
    a = ap.parse_args()
    out = Path(a.out_dir)
    (out / "figures").mkdir(parents=True, exist_ok=True)
    cl = P.STEP5_CI_LEVEL.value
    alpha, B, seed = 1 - cl, P.STEP5_BOOT_B.value, P.STEP5_V7_SEED.value
    qn = P.STEP5_V7_NMIN_Q_MAIN.value
    min_m = P.STEP5_PROFILE_MIN_MATCHES.value

    ps = pd.read_parquet(a.pass_file)
    ps["risk"] = risk_taken(ps)
    n_min = learned(f"STEP5_LEARNED_NMIN_passer_period_q{qn:g}")
    elig, n_drop = eligible(ps, "passer_id", n_min, min_m)
    print(f"n_min = {n_min:g}; eligible passers = {len(elig)} ({n_drop} more pass n_min but have < {min_m} matches)")
    tab = None
    for pfx, col in (("dec", a.score_col), ("sens", a.sens_col), ("risk", "risk"), ("exe", a.exec_col)):
        r = player_ci(ps, "passer_id", col, elig, a.ci_form, B, seed, alpha).add_prefix(f"{pfx}_")
        r = r.rename(columns={f"{pfx}_id": "passer_id"})
        tab = r if tab is None else tab.merge(r, on="passer_id")
    tab = tab.rename(columns={"dec_n_matches_unit": "n_matches"})
    tab = tab.drop(columns=[c for c in tab if c.endswith("_n_matches_unit")])
    tab = tab.merge(ps[ps.passer_id.isin(elig)].groupby("passer_id").size().rename("n_passes").reset_index(),
                    on="passer_id")

    # support (off-ball unit, its own learned n_min)
    so, scol = support_rows()
    nmo = learned(f"STEP5_LEARNED_NMIN_offball_period_q{qn:g}")
    selig, _ = eligible(so.dropna(subset=["support"]), "player_id", nmo, min_m)
    sup = player_ci(so, "player_id", "support", selig, a.ci_form, B, seed, alpha).add_prefix("sup_")
    tab = tab.merge(sup.rename(columns={"sup_id": "passer_id"}).drop(columns="sup_n_matches_unit"), on="passer_id",
                    how="left")
    rel_sup = v4_point(so.dropna(subset=["support"]), "player_id", "support", nmo)
    print(f"support ({scol}, v9 options): {len(selig)} off-ball players eligible (n_min {nmo:g}/half); "
          f"{int(tab.sup_mean.notna().sum())} of the profiled passers; V4 period point {rel_sup:.3f}")

    if APPETITE_CSV.exists():
        z = float(__import__("scipy.stats", fromlist=["norm"]).norm.ppf(1 - alpha / 2))
        o3 = pd.read_csv(APPETITE_CSV)
        o3 = o3.assign(o3_app_mean=o3.b2_appetite_std, o3_app_ci_lo=o3.b2_appetite_std - z * o3.se_b2,
                       o3_app_ci_hi=o3.b2_appetite_std + z * o3.se_b2, o3_lambda=o3.lambda_EV_per_risk,
                       o3_excess_logodds_v5=o3.excess_risk_raw)
        tab = tab.merge(o3[["passer_id"] + [c for c in o3 if c.startswith("o3_")]], on="passer_id", how="left")
    try:
        tab = tab.merge(player_names(), on="passer_id", how="left")
    except Exception as e:  # names are cosmetic; never block the table
        print(f"names not loaded: {e}")
    rel = reliability_dturn()
    tab["score_col"], tab["score_reliability_pop_period"], tab["ci_form"] = a.score_col, rel, a.ci_form
    tab["n_min"], tab["min_matches"] = n_min, min_m
    tab["execution_flag"] = "no reliable per-player signal (split-half reliability fails): shown, not interpreted"
    tab["support_reliability_v9_point"] = rel_sup
    tab = tab.sort_values("dec_mean", ascending=False)
    f_ = out / f"profiles_{a.score_col}{'' if a.ci_form == P.STEP5_PROFILE_CI_FORM.value else '_' + a.ci_form}.csv"
    tab.to_csv(f_, index=False)
    print(f"table: {f_} ({len(tab)} rows); Dturn population reliability (period, BCa) {rel}")
    if "o3_excess_logodds_v5" in tab:
        print(f"check sign: Spearman(risk taken v9, O3 excess_risk_raw v5 = l_c - E[l]) = "
              f"{tab.risk_mean.corr(tab.o3_excess_logodds_v5, method='spearman'):.3f} (expected < 0)")
    show = ["passer_id", "short_name", "n_passes", "n_matches", "dec_mean", "dec_ci_lo", "dec_ci_hi", "dec_rank_lo",
            "dec_rank_hi", "sens_pct_rank"]
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print("top 5:\n" + tab[show].head(5).to_string(index=False))
        print("bottom 5:\n" + tab[show].tail(5).to_string(index=False))
        print(f"players whose decision CI excludes the population mean of player means "
              f"({tab.dec_mean.mean():.5f}): {int(((tab.dec_ci_lo > tab.dec_mean.mean()) | (tab.dec_ci_hi < tab.dec_mean.mean())).sum())}")
    if a.ci_form != P.STEP5_PROFILE_CI_FORM.value:
        return
    agr = sens_agreement(tab, cl)
    agr.to_csv(out / f"profiles_{a.score_col}_sens_agreement.csv", index=False)
    print(f"player-level Spearman({a.score_col}, {a.sens_col}) = {agr.spearman.iloc[0]:.3f} "
          f"[{agr.ci_lo.iloc[0]:.3f}; {agr.ci_hi.iloc[0]:.3f}], {agr.n_players.iloc[0]} players")
    notes = {"dec": f"split-half reliability {rel} (first vs second half of the matches)",
             "sens": "same score with a risk-neutral value of the pass; shown, not ranked",
             "risk": "positive = riskier than the typical choice; shown beside the score, never inside it",
             "sup": f"teammates' options; split-half reliability {rel_sup:.2f}, fails when passes are split odd/even: "
                    "shown, not ranked",
             "exe": "no reliable player signal: shown, not interpreted"}
    pop = {k: tab[f"{k}_mean"].dropna().to_numpy() for k, _, _ in COMPS}
    ids = tab.passer_id.tolist() if a.players == ["all"] else [int(x) for x in a.players]
    for pid in ids:
        r = tab[tab.passer_id == pid]
        if r.empty:
            print(f"{pid}: not eligible; no profile drawn")
            continue
        figure(r.iloc[0], pop, notes, cl, out / "figures" / f"profile_{pid}.png")
    print(f"figures: {len(ids)} in {out / 'figures'}")


if __name__ == "__main__":
    main()
