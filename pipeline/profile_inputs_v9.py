"""Profile inputs for the frozen decision score (owner decision 22-10-2026: D with the turn-delay P, v9 = "Dturn").

  --stage verify   checks of the per-pass Dturn (coverage, correlation with D v5, pi identity, V4 point estimates
                   reproduced with the battery engine) + O5 recomputed on the v9 world (sensitivity, same code as
                   scripts/step5_v7_options.o5_spec) -> outputs/cache/profile_pass_scores_v9.parquet,
                   outputs/profile_inputs_v9_checks.csv
  --stage sim      cheap Monte Carlo of CI coverage for a player mean vs number of matches m (match-bootstrap
                   percentile, BCa, cluster-robust t_{m-1}) -> outputs/profile_ci_coverage_sim.csv; learns STEP5_PROFILE_MIN_MATCHES and
                   STEP5_PROFILE_CI_FORM under the rule in params.py
Light: reads caches only (about 1 min each).
"""
import _paths  # noqa: F401  (sys.path: pipeline/, pipeline/lib/, src/)
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "pipeline"))
from analytics_cup import params as P  # noqa: E402

CACHE, OUT = ROOT / "outputs" / "cache", ROOT / "outputs"
KEYS = ["match_id", "event_id"]
PASS_OUT = CACHE / "profile_pass_scores_v9.parquet"
T0 = time.perf_counter()


def log(m):
    print(f"[{time.perf_counter() - T0:6.1f}s] {m}", flush=True)


def v4_point(ps, col, nmin):
    """V4 split-half SB reliability, point estimate (row 0 of the battery engine), period and odd/even."""
    import step5_gate as G
    eng = G.Engine(ps["match_id"].to_numpy(), ps["passer_id"].to_numpy())
    df = ps.assign(player=ps["passer_id"])
    out = {}
    for sp in ("period", "oddeven"):
        H1, H2, _ = G.Engine.scores(eng.agg(df, [col], sp)[0][col], nmin[sp])
        out[sp] = float(G.sb(G.rowcorr(H1[:1], H2[:1]))[0])
    return out


def stage_verify():
    import step5_v7_battery as B
    import step5_v7_options as O
    chk = []

    def add(name, value, ref=None, src=""):
        chk.append({"check": name, "value": value, "reference": ref, "source": src})
        log(f"{name}: {value}" + ("" if ref is None else f" (reference {ref})"))

    v9 = pd.read_parquet(CACHE / "step5v9_pass_outputs.parquet",
                         columns=KEYS + ["passer_id", "period", "fold", "D_ev", "exec_ev", "real_ev"])
    v5 = pd.read_parquet(CACHE / "step5v5_pass_outputs.parquet", columns=KEYS + ["D_ev", "exec_ev"])
    assert (v9[KEYS].astype(str).to_numpy() == v5[KEYS].astype(str).to_numpy()).all(), "pass order v9 != v5"
    add("passes (v9 pass file)", len(v9))
    add("Dturn finite (v9 D_ev)", int(np.isfinite(v9["D_ev"]).sum()))
    add("D v5 finite", int(np.isfinite(v5["D_ev"]).sum()))
    from scipy.stats import pearsonr, spearmanr
    m = np.isfinite(v9["D_ev"]) & np.isfinite(v5["D_ev"])
    add("pass-level Pearson(Dturn, Dv5)", float(pearsonr(v9["D_ev"][m], v5["D_ev"][m])[0]))
    add("pass-level Spearman(Dturn, Dv5)", float(spearmanr(v9["D_ev"][m], v5["D_ev"][m])[0]))
    add("max |Dturn - Dv5|", float(np.abs(v9["D_ev"] - v5["D_ev"])[m].max()))

    # pi identity: the main-world battery builds Dturn with the v5 pi (step5_v9_turn.d_table)
    o5 = pd.read_parquet(CACHE / "step5v5_option_outputs.parquet", columns=KEYS + ["player_id", "pi"])
    o9 = pd.read_parquet(CACHE / "step5v9_option_outputs.parquet", columns=KEYS + ["player_id", "pi"])
    add("max |pi v9 - pi v5| (option rows)", float(np.nanmax(np.abs(o9["pi"].to_numpy() - o5["pi"].to_numpy()))))

    # V4 point estimates with the battery engine (pass weights = 1, learned n_min)
    cons = pd.read_csv(OUT / "step5_constants.csv").set_index("name")["value"]
    qn = P.STEP5_V7_NMIN_Q_MAIN.value
    nmin = {sp: float(cons[f"STEP5_LEARNED_NMIN_passer_{sp}_q{qn:g}"]) for sp in ("period", "oddeven")}
    ps = v9[KEYS + ["passer_id", "period"]].assign(Dturn=v9["D_ev"], Dv5=v5["D_ev"])
    rep = pd.read_csv(OUT / "step5_v9_main_v4v5.csv")
    for col, sc in (("Dturn", "Dturn"), ("Dv5", "D")):
        r = v4_point(ps, col, nmin)
        for sp in ("period", "oddeven"):
            ref = rep[(rep.score == sc) & (rep.test == f"V4 rel {sp}")]["value"].iloc[0]
            add(f"V4 rel {sp} {col} (recomputed point)", r[sp], float(ref), f"outputs/step5_v9_main_v4v5.csv ({sc})")

    # O5 on the v9 world (truths, P and pi from the v9 files, as step5_v9_turn --world sens)
    remap = {"step5v5_option_outputs": "step5v9_option_outputs", "step5v5_pass_outputs": "step5v9_pass_outputs",
             "step5v6_final_option_values": "step5v9_final_option_values"}
    orig = pd.read_parquet

    def rp(path, *aa, **kk):
        s = str(path)
        for k_, v_ in remap.items():
            s = s.replace(k_, v_)
        return orig(s, *aa, **kk)
    pd.read_parquet = rp
    try:
        d = B.load()
        B.baseline_specs(d)  # asserts the D table at the real choice reproduces the v9 cached D_ev (< 1e-9)
        add("D table (EV_ev v9, pi v9) at real choice reproduces v9 D_ev", "assert < 1e-9 passed")
        O.P_CACHE = CACHE
        learned = []
        ctx = dict(log=log, learned=learned, ScoreSpec=B.ScoreSpec, out=OUT)
        spec = O.o5_spec(d, ctx, False)
        rr = np.arange(d["n"])
        o5t = spec.pass_score(d, d["ci"])
        add("O5 on v9 world: learned spline df", learned[-1]["value"], None, learned[-1]["why"])
    finally:
        pd.read_parquet = orig
    assert (d["ps"][KEYS].astype(str).to_numpy() == v9[KEYS].astype(str).to_numpy()).all()
    ps["O5turn"] = o5t
    add("O5turn finite", int(np.isfinite(o5t).sum()))
    m2 = np.isfinite(o5t) & np.isfinite(ps["Dturn"])
    add("pass-level Spearman(O5turn, Dturn)", float(spearmanr(o5t[m2], ps["Dturn"][m2])[0]))
    r = v4_point(ps, "O5turn", nmin)
    for sp in ("period", "oddeven"):
        add(f"V4 rel {sp} O5turn (point, info)", r[sp])
    ps["exec_turn"] = v9["exec_ev"].to_numpy()
    ps.to_parquet(PASS_OUT)
    pd.DataFrame(chk).to_csv(OUT / "profile_inputs_v9_checks.csv", index=False)
    log(f"wrote {PASS_OUT.name}, outputs/profile_inputs_v9_checks.csv")


# ============================================================================ sim
def boot_cis(S, N, B, rng, alpha):
    """S, N: (R, m) per-match sums / counts. Percentile and BCa CIs of sum S / sum N (match bootstrap)."""
    from scipy.stats import norm
    R, m = S.shape
    th = S.sum(1) / N.sum(1)
    W = rng.multinomial(m, np.full(m, 1 / m), size=(R, B))  # R x B x m
    with np.errstate(invalid="ignore", divide="ignore"):
        bt = (W * S[:, None, :]).sum(2) / (W * N[:, None, :]).sum(2)
    pct = np.nanquantile(bt, [alpha / 2, 1 - alpha / 2], axis=1).T
    # BCa: bias from bootstrap, acceleration from leave-one-match-out jackknife
    nb = np.isfinite(bt).sum(1)
    prop = ((bt < th[:, None]).sum(1) + 0.5 * (bt == th[:, None]).sum(1)) / nb
    prop = np.clip(prop, 1 / (nb + 1), nb / (nb + 1))
    z0 = norm.ppf(prop)
    jk = (S.sum(1, keepdims=True) - S) / (N.sum(1, keepdims=True) - N)
    dj = jk.mean(1, keepdims=True) - jk
    den = 6 * ((dj ** 2).sum(1)) ** 1.5
    acc = np.where(den > 0, (dj ** 3).sum(1) / np.where(den > 0, den, 1), 0.0)
    out = np.full((R, 2), np.nan)
    for j, z in enumerate((norm.ppf(alpha / 2), norm.ppf(1 - alpha / 2))):
        q = norm.cdf(z0 + (z0 + z) / (1 - acc * (z0 + z)))
        for i in range(R):
            b = bt[i][np.isfinite(bt[i])]
            out[i, j] = np.quantile(b, q[i]) if len(b) and np.isfinite(q[i]) else np.nan
    return pct, out, t_cluster(S, N, alpha)


def t_cluster(S, N, alpha):
    """Cluster-robust (CR1) linearised CI of the ratio sum S / sum N with t_{m-1} quantiles; S, N (R, m)."""
    from scipy.stats import t as tdist
    m = S.shape[1]
    th = S.sum(1) / N.sum(1)
    u = S - th[:, None] * N
    se = np.sqrt(m / (m - 1) * (u ** 2).sum(1)) / N.sum(1)
    q = tdist.ppf(1 - alpha / 2, m - 1)
    return np.column_stack([th - q * se, th + q * se])


def stage_sim():
    """Population of match-level records: for every eligible passer, each match he played gives (residual mean
    r_j = match mean - his own mean, n_j). A simulated player with m matches draws m records iid (any player); the
    target is the pooled ratio sum(r n) / sum(n). Coverage of the CI of the ratio estimator, per m and CI form."""
    ps = pd.read_parquet(PASS_OUT)
    col = "Dturn"
    cons = pd.read_csv(OUT / "step5_constants.csv").set_index("name")["value"]
    n_min = float(cons[f"STEP5_LEARNED_NMIN_passer_period_q{P.STEP5_V7_NMIN_Q_MAIN.value:g}"])
    c = ps.groupby(["passer_id", "period"]).size().unstack("period")[[1, 2]].dropna()
    elig = c.index[(c >= n_min).all(1)]
    d = ps[ps.passer_id.isin(elig) & np.isfinite(ps[col])]
    g = d.groupby(["passer_id", "match_id"])[col].agg(["sum", "size"]).reset_index()
    pm = g.groupby("passer_id")["sum"].sum() / g.groupby("passer_id")["size"].sum()
    g["r"] = g["sum"] / g["size"] - g["passer_id"].map(pm)
    r, n = g["r"].to_numpy(), g["size"].to_numpy(float)
    truth = float((r * n).sum() / n.sum())
    nm = d.groupby("passer_id")["match_id"].nunique()
    rng = np.random.default_rng(P.STEP5_V7_SEED.value)
    alpha = 1 - P.STEP5_CI_LEVEL.value
    R, B = P.STEP5_PROFILE_SIM_REPS.value, P.STEP5_PROFILE_SIM_B.value
    rows = []
    for m in range(2, int(nm.max()) + 1):
        idx = rng.integers(0, len(r), size=(R, m))
        S, N = r[idx] * n[idx], n[idx]
        pct, bca, tc = boot_cis(S, N, B, rng, alpha)
        for form, ci in (("percentile", pct), ("bca", bca), ("t_cluster", tc)):
            cov = (ci[:, 0] <= truth) & (truth <= ci[:, 1])
            ok = np.isfinite(ci).all(1)
            p_ = cov[ok].mean()
            rows.append({"m": m, "form": form, "coverage": p_, "mc_se": np.sqrt(p_ * (1 - p_) / ok.sum()),
                         "n_valid": int(ok.sum()), "players_with_m": int((nm == m).sum())})
        log(f"m={m}: " + ", ".join(f"{x['form']} {x['coverage']:.3f}" for x in rows[-3:]))
    T = pd.DataFrame(rows)
    T.to_csv(OUT / "profile_ci_coverage_sim.csv", index=False)
    # rule (STEP5_PROFILE_MIN_COVERAGE, REGLA): min m whose coverage >= the declared floor, for the chosen form;
    # form = the one whose player-weighted |coverage - nominal| over the observed m distribution is smaller
    w = T.pivot(index="m", columns="form", values="players_with_m").iloc[:, 0]
    cv = T.pivot(index="m", columns="form", values="coverage")
    err = {f: float((w * (cv[f] - P.STEP5_CI_LEVEL.value).abs()).sum() / w.sum()) for f in cv.columns}
    form = min(err, key=err.get)
    for floor in (P.STEP5_PROFILE_MIN_COVERAGE.value,) + tuple(P.STEP5_PROFILE_MIN_COVERAGE_SENS.value):
        ok = cv.index[cv[form] >= floor]
        log(f"floor {floor}: form {form} -> min matches {int(ok.min()) if len(ok) else 'none'}")
    log(f"player-weighted mean |coverage - nominal|: {err} -> CI form {form}")
    log(f"eligible passers by n_matches: {nm.value_counts().sort_index().to_dict()}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["verify", "sim"], required=True)
    a = ap.parse_args()
    stage_verify() if a.stage == "verify" else stage_sim()
