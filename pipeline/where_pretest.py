"""WHERE pretest: best kernel-averaged aim option vs best teammate option (GATE: when_where_2026-12-02, section 4 +
amendments 1 and 3). Aims are extra rows of the v1.0 option table, scored by where_options with the API Mode 2 code path.

Per-match stages (process environment = a COPY of the match's Mode 2 scratch, see where_options):
  --stage realised  completed passes with a reception point: travel distance and receiver lateness
                    -> <out>/realised/m<match>.parquet
  --stage accept    every v1.0 option re-scored as an aim at its own destination; max |dEV| vs the run's EV
                    -> <out>/accept/m<match>.parquet
  --stage aims      per pass: aim lattice, kernel bracket, feasibility variants, where-term, D feasibility
                    -> <out>/aims/m<match>_e<event>_fcontact_b0.parquet (one atomic file per pass; resumable)
                    needs the realised files of every match: R_max = run quantile, q_late = leave-one-match-out
  --stage k2a       K2a': every executed pass scored as an aim at its observed destination (best-placed receiver,
                    rho = 1) -> <out>/k2a/m<match>.parquet
Run-level stages:
  --stage layer     old K2 node-layer refit, reported only (process environment = the run folder)
  --stage summary   gate statistics and verdict (K1' placebo state, K2a', K2b, K3, K3b, K5, N1, where-term, K4,
                    acceptance) -> where_summary.parquet, where_verdict.parquet. K1' placebo states are drawn among
                    the scored passes of the aims stage.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

import where_aim as W
from analytics_cup import params as P

KEY = ["match_id", "event_id"]
RHO = dict(P.WHERE_KERNEL_RHO.value)
sig = lambda z: 1 / (1 + np.exp(-z))  # noqa: E731
lgt = lambda p: np.log(p / (1 - p))  # noqa: E731


def log(*a: object) -> None:
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def load(a: argparse.Namespace) -> tuple[object, object]:
    import where_options as WO
    return WO, WO.load_match(a.bundle)


def stage_realised(a: argparse.Namespace) -> None:
    WO, M = load(a)
    d = WO.realised(M)
    (a.out / "realised").mkdir(parents=True, exist_ok=True)
    W.atomic_write_parquet(d, a.out / "realised" / f"m{M.match_id}.parquet")
    log(f"match {M.match_id}: {len(d)} realised receptions")


def stage_accept(a: argparse.Namespace) -> None:
    WO, M = load(a)
    rows = WO.option_rows(M)
    if a.limit:
        rows = WO.option_rows(M, rows[KEY].drop_duplicates().head(a.limit))
    t = time.time()
    f = WO.teammate_aims(M, rows, 1.0, int(M.v6_base.index.max()) + 1)
    out = WO.score_chunked(M, f, a.chunk)
    dt = time.time() - t
    m = out.merge(WO.v10_table(M), on=WO.OKEYS, suffixes=("", "_v1"))
    comp = ["p_success", "p_executable", "v_success", "v_loss", "v_not_executed", "ev"]
    res = m[WO.OKEYS].copy()
    for c in comp:
        res[f"d_{c}"] = (m[c] - m[f"{c}_v1"]).to_numpy(float)
    (a.out / "accept").mkdir(parents=True, exist_ok=True)
    W.atomic_write_parquet(res, a.out / "accept" / f"m{M.match_id}.parquet")
    log(f"match {M.match_id}: {len(out)} options, matched {len(m)}, {1000 * dt / max(len(out), 1):.2f} ms/row, "
        + ", ".join(f"max|d {c}| {np.abs(res[f'd_{c}']).max():.3g}" for c in comp))


def thresholds(out: Path, match_id: int) -> tuple[float, float, dict[float, float]]:
    files = sorted((out / "realised").glob("m*.parquet"))
    if not files:
        raise SystemExit("no realised files: run --stage realised on every match first")
    r = pd.concat([pd.read_parquet(p) for p in files], ignore_index=True)
    ok = np.isfinite(r["late"].to_numpy(float))
    late, mids = r["late"].to_numpy(float)[ok], r["match_id"].to_numpy()[ok]
    rmax = W.learned_quantile(r["travel"].to_numpy(float), P.V8_SURF_REACH_Q.value)

    def lomo(q: float) -> float:
        return W.learned_quantile(late[mids != match_id], q)
    log(f"thresholds from {r['match_id'].nunique()} matches: R_max {rmax:.2f} m, q_late {lomo(P.WHERE_Q_LATE.value):.3f} s")
    return rmax, lomo(P.WHERE_Q_LATE.value), {q: lomo(q) for q in P.WHERE_Q_LATE_SENS.value}


def pass_list(WO: object, M: object, limit: int, seed: int) -> pd.DataFrame:
    e = WO.completed_passes(M).merge(WO.option_rows(M)[KEY].drop_duplicates(), on=KEY)
    e = e.sort_values(KEY).reset_index(drop=True)
    if limit:
        rng = np.random.default_rng(seed)
        e = e.iloc[np.sort(rng.choice(len(e), min(limit, len(e)), replace=False))].reset_index(drop=True)
    return e


def placebo_fields(bx: float, by: float, attack_sign: float) -> dict[str, float]:
    """K1' matching coordinates of a pass state. Ball coordinates are already in the attacking frame (step1c multiplies
    tracking by attack_sign), so they are used as they are; attack_sign is only recorded."""
    return dict(x_att=float(bx), abs_y=abs(float(by)), attack_sign=float(attack_sign))


def run_problems(aims: pd.DataFrame, k2a: pd.DataFrame | None) -> list[str]:
    """Why the per-pass files are not one complete pretest run (empty = complete): exactly the pretest matches, every
    pass of each match's list, no --limit files, R_max constant, q_late constant within a match; same for K2a'."""
    want = sorted(int(m) for m in P.WHERE_PRETEST_MATCHES.value)
    out = []
    need = ["match_id", "event_id", "limit", "n_pass_list", "q_late", "rmax"]
    if any(c not in aims for c in need):
        return [f"aims files lack {[c for c in need if c not in aims]} (written before the run record)"]
    if sorted(aims["match_id"].astype(int).unique()) != want:
        out.append(f"aims matches {sorted(aims['match_id'].astype(int).unique())} != pretest {want}")
    if (aims["limit"].fillna(-1) != 0).any():
        out.append("aims holds --limit smoke files")
    cnt = aims.groupby("match_id").agg(n=("event_id", "nunique"), want=("n_pass_list", "max"), k=("n_pass_list", "nunique"))
    if ((cnt["n"] != cnt["want"]) | (cnt["k"] != 1)).any():
        out.append(f"aims incomplete: {cnt[cnt['n'] != cnt['want']].to_dict('index')}")
    if aims["rmax"].nunique() != 1:
        out.append("R_max differs across files")
    if (aims.groupby("match_id")["q_late"].nunique() != 1).any():
        out.append("q_late differs within a match")
    if k2a is None:
        return out + ["no k2a files"]
    if any(c not in k2a for c in ("match_id", "event_id", "limit", "n_pass_list")):
        return out + ["k2a files lack the run record"]
    if sorted(k2a["match_id"].astype(int).unique()) != want:
        out.append("k2a matches differ from the pretest matches")
    if (k2a["limit"].fillna(-1) != 0).any():
        out.append("k2a holds --limit smoke files")
    c2 = k2a.groupby("match_id").agg(n=("event_id", "nunique"), want=("n_pass_list", "max"))
    if (c2["n"] != c2["want"]).any():
        out.append("k2a incomplete")
    return out


def stage_aims(a: argparse.Namespace) -> None:
    WO, M = load(a)
    rmax, q_late, q_sens = thresholds(a.out, M.match_id)
    folder, nfold = a.out / "aims", a.out / "aim_nodes"
    folder.mkdir(parents=True, exist_ok=True)
    nfold.mkdir(parents=True, exist_ok=True)
    passer = WO.s_eid(pd.read_parquet(WO.CC / "step1c_passes.parquet", columns=KEY + ["player_id", "team_id", "attack_sign"]))
    passer = passer.rename(columns={"player_id": "passer_id"}).drop_duplicates(KEY)
    smp = pass_list(WO, M, a.limit, P.WHERE_SEED.value)
    n_full = len(pass_list(WO, M, 0, P.WHERE_SEED.value))
    done = 0
    for i in range(len(smp)):
        row = smp.iloc[[i]]
        path = W.batch_path(folder, M.match_id, row["event_id"].iloc[0], None, 0)
        if path.exists():
            done += 1
            continue
        t = time.process_time()
        out, nodes = WO.pass_aims(M, row, (float(row["x_rec_event"].iloc[0]), float(row["y_rec_event"].iloc[0])),
                                  rmax, q_late, q_sens)
        out["cpu_s"] = time.process_time() - t
        ps = passer.merge(row[KEY], on=KEY).iloc[0]
        out.update(passer_id=ps["passer_id"], team_id=ps["team_id"], limit=int(a.limit), n_pass_list=n_full,
                   **placebo_fields(float(row["bx"].iloc[0]), float(row["by"].iloc[0]), float(ps["attack_sign"])))
        W.atomic_write_parquet(nodes.assign(match_id=M.match_id, event_id=out["event_id"]),
                               W.batch_path(nfold, M.match_id, out["event_id"], None, 0))
        W.atomic_write_parquet(pd.DataFrame([out]), path)
    log(f"match {M.match_id}: {len(smp)} passes, {done} already done")


def stage_k2a(a: argparse.Namespace) -> None:
    WO, M = load(a)
    t = time.time()
    d = WO.observed_destination_aims(M, a.limit, P.WHERE_SEED.value)
    d["limit"], d["n_pass_list"] = int(a.limit), len(WO.observed_destinations(M))
    (a.out / "k2a").mkdir(parents=True, exist_ok=True)
    W.atomic_write_parquet(d, a.out / "k2a" / f"m{M.match_id}.parquet")
    log(f"match {M.match_id}: {len(d)} executed passes scored at their observed destination in {time.time() - t:.0f} s")


def layer_setup() -> dict:
    import step3v8_surface as s8
    fits = s8.p8.load_slim8()
    o, ex, ctx, folds = s8.p8.setup()
    return dict(s8=s8, fits=fits, ex=ex, ctx=ctx, folds=folds)


def make_ft(frame: pd.DataFrame, dest: dict, r: dict, S: dict) -> object:
    p8, ctx = S["s8"].p8, S["ctx"]
    pi = p8.v3.traj_prior_apply(r["pim"], frame)
    ft = p8.v6.Fitter6(frame, dest, ctx["PA"], ctx["ballp"], ctx["play"], r["spec"], ctx["scal"], pi, tag="where")
    ft.PA_ = ctx["PA"]
    return ft


def stage_layer(a: argparse.Namespace) -> None:
    from scipy.optimize import minimize
    S = layer_setup()
    v4 = S["s8"].p8.v4
    ex = S["ex"]
    parts, off_n = [], 0
    th0 = {}
    for f in S["folds"]:
        r = S["fits"][("C", "cv5", f)]
        th = np.asarray(r["theta"], float)
        e = ex[ex["fold"] == f].copy()
        if a.limit:
            e = e[e.set_index(KEY).index.isin(e.drop_duplicates(KEY).head(a.limit).set_index(KEY).index)]
        e = e.reset_index(drop=True)
        e["succ"] = e["succ"].fillna(0)
        ft = make_ft(e, v4.dest_of_fit(r, S["ctx"])(e), r, S)
        ch = np.asarray(ft.chunks(dict(r["par"])), float)
        ell = lgt(ch) + ft.X @ th[:ft.k]
        Ly = ft.L
        Z = np.column_stack([Ly.Bo, Ly.F])
        opt = ft.R["opt"]
        tobs = (e["traj_obs"] == "lofted").to_numpy().astype(int)
        wobs = np.where(ft.R["traj"] == tobs[opt], ft.R["w"], 0.0)
        wobs = wobs / np.maximum(np.bincount(opt, wobs, minlength=len(e))[opt], 1e-12)
        parts.append(dict(fold=f, opt=opt + off_n, ell=ell, wobs=wobs, Bt=Ly.Bt[opt], Z=Z[opt],
                          y=e["succ"].to_numpy(float), keys=e[KEY + ["player_id"]], n=len(e)))
        th0[f] = th[ft.k:]
        off_n += len(e)
        log(f"layer inputs fold {f}: {len(e)} passes")
    opt = np.concatenate([p["opt"] for p in parts])
    ell = np.concatenate([p["ell"] for p in parts])
    Bt = np.concatenate([p["Bt"] for p in parts])
    Z = np.concatenate([p["Z"] for p in parts])
    y = np.concatenate([p["y"] for p in parts])
    foldp = np.concatenate([np.full(p["n"], p["fold"]) for p in parts])
    keys = pd.concat([p["keys"] for p in parts], ignore_index=True)
    n, kT = len(y), Bt.shape[1]
    wts_obs = np.concatenate([p["wobs"] for p in parts])

    def obj(th: np.ndarray, trm: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
        Tm = np.exp(np.clip(Bt @ th[:kT], -30, 30))
        p = sig(Tm * ell + Z @ th[kT:])
        Pp = np.clip(np.bincount(opt, wts_obs * p, minlength=n), 1e-9, 1 - 1e-9)
        res = (y / Pp - (1 - y) / (1 - Pp)) * trm
        dp = wts_obs * p * (1 - p) * res[opt]
        g = np.r_[((dp * Tm * ell)[:, None] * Bt).sum(0), (dp[:, None] * Z).sum(0)]
        return -(trm * (y * np.log(Pp) + (1 - y) * np.log(1 - Pp))).sum() / trm.sum(), -g / trm.sum(), Pp

    res = keys.copy()
    res["fold"], res["succ"], res["p_node_obs"] = foldp, y, np.nan
    ths = {}
    for f in sorted(set(foldp)):
        trm = (foldp != f).astype(float)
        rr = minimize(lambda t: obj(t, trm)[:2], th0[f], jac=True, method="L-BFGS-B", options={"maxiter": 500})
        res.loc[foldp == f, "p_node_obs"] = obj(rr.x, np.ones(n))[2][foldp == f]
        ths[int(f)] = dict(th_obs=rr.x.tolist())
        log(f"layer refit fold {f}: nll {rr.fun:.5f} converged {rr.success}")
    c7 = pd.read_parquet(Path(S["s8"].CC) / "step3v7_option_psuccess.parquet", columns=KEY + ["player_id", "is_receiver", "p"])
    c7 = c7[c7["is_receiver"].astype(bool)].rename(columns={"p": "p_c7"}).drop(columns=["is_receiver"]).drop_duplicates(KEY + ["player_id"])
    res = res.merge(c7, on=KEY + ["player_id"], how="left")
    a.out.mkdir(parents=True, exist_ok=True)
    W.atomic_write_parquet(res, a.out / "where_layer_passes.parquet")
    k2_summary(res, a.out)
    tmp = a.out / "where_layer.json.tmp"
    tmp.write_text(json.dumps(ths))
    tmp.replace(a.out / "where_layer.json")


def cluster_boot(x: np.ndarray, clusters: np.ndarray, b: int, seed: int) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    u = np.unique(clusters)
    sums = np.array([x[clusters == c].sum() for c in u])
    cnt = np.array([(clusters == c).sum() for c in u], float)
    idx = rng.integers(0, len(u), (b, len(u)))
    est = sums[idx].sum(1) / cnt[idx].sum(1)
    return float(x.mean()), float(np.quantile(est, 0.025)), float(np.quantile(est, 0.975))


def k2_summary(res: pd.DataFrame, out: Path) -> pd.DataFrame:
    d = res.dropna(subset=["p_node_obs", "p_c7"]).reset_index(drop=True)
    y = d["succ"].to_numpy(float)
    cl = d["match_id"].astype(str).to_numpy()
    dll = W.log_loss(y, d["p_node_obs"].to_numpy()) - W.log_loss(y, d["p_c7"].to_numpy())
    b = 2000
    r1 = W.cluster_bootstrap(lambda i: float(dll[i].mean()), cl, b, P.WHERE_SEED.value)
    pn = d["p_node_obs"].to_numpy()
    r2 = W.cluster_bootstrap(lambda i: W.logistic_slope(pn[i], y[i]), cl, b, P.WHERE_SEED.value)
    res_ = pd.DataFrame([("K2a_dLL_node_minus_C7", *r1, bool(r1[1] <= 0), len(d)),
                         ("K2b_slope_observed_trajectory", *r2, bool(r2[1] <= 1.1 and r2[2] >= 0.9), len(d))],
                        columns=["criterion", "estimate", "lo95", "hi95", "pass", "n"])
    W.atomic_write_parquet(res_, out / "where_k2.parquet")
    print(res_.to_string(index=False))
    return res_


def k4_summary(d: pd.DataFrame, kern: str) -> list[tuple]:
    m = d.dropna(subset=["passer_id", f"on_{kern}_where_term"])
    counts = m["passer_id"].value_counts()
    m = m[m["passer_id"].isin(counts[counts >= 6].index)]
    if m["passer_id"].nunique() < 30:
        return [("K4_split_half_reliability_where_term", kern, np.nan, np.nan, np.nan, int(m["passer_id"].nunique()))]
    pid, val = m["passer_id"].to_numpy(), m[f"on_{kern}_where_term"].to_numpy()
    r = W.cluster_bootstrap(lambda i: W.split_half_reliability(pid[i], val[i], P.WHERE_SEED.value, 6, 2), pid, 2000,
                            P.WHERE_SEED.value)
    return [("K4_split_half_reliability_where_term", kern, *r, int(m["passer_id"].nunique()))]


def k5_rows(d: pd.DataFrame, seed: int) -> list[tuple]:
    """K5 over every pass, those without any feasible lattice aim included (they count as they are, usually
    failures)."""
    cl = d["match_id"].astype(str).to_numpy()
    fe = d["D_feas_on"].astype(float).to_numpy()
    r_on = cluster_boot(fe, cl, 2000, seed)
    rows = [("K5_D_feasible_on", "", *r_on, len(d), bool(r_on[0] >= 0.95 and r_on[1] >= 0.90)),
            ("K5_D_feasible_off", "", *cluster_boot(d["D_feas_off"].astype(float).to_numpy(), cl, 2000, seed), len(d), None)]
    rows.append(("K5_D_best_placed", "", *cluster_boot(d["D_best_placed"].astype(float).to_numpy(), cl, 2000, seed), len(d),
                 None))
    rows.append(("K5_n_passes_no_feasible_aim", "", float((d["off_status"] != "ok").sum()), np.nan, np.nan, len(d), None))
    return rows


GATING = ("K1'", "K2a'", "K2b", "K3", "K5", "N1")


def where_verdict(passed: dict[str, bool | None]) -> str:
    """WHERE decision of GATE section 4 as amended (amendment 3): GO iff every gating criterion passes; K3b, K4 and the
    old node-layer K2a are reported only."""
    if any(passed.get(c) is None for c in GATING):
        return "INCOMPLETE"
    return "GO" if all(bool(passed[c]) for c in GATING) else "NO-GO"


def placebo_pairs(d: pd.DataFrame, tol: float, seed: int) -> np.ndarray:
    """K1' placebo state per pass i (GATE amendment 3): a uniformly drawn other pass state j of the same match and team
    in possession, ball x (attacking direction) and |ball y| within tol, different passer and different receiver;
    -1 when none. Rows are drawn in the order given (the caller sorts by match and event)."""
    rng = np.random.default_rng(seed)
    m, t = d["match_id"].to_numpy(), d["team_id"].to_numpy()
    x, y = d["x_att"].to_numpy(float), d["abs_y"].to_numpy(float)
    pa, rc = d["passer_id"].to_numpy(), d["player_id"].to_numpy()
    out = np.full(len(d), -1, dtype=np.int64)
    for i in range(len(d)):
        c = np.flatnonzero((m == m[i]) & (t == t[i]) & (np.abs(x - x[i]) <= tol) & (np.abs(y - y[i]) <= tol)
                           & (pa != pa[i]) & (rc != rc[i]))
        if len(c):
            out[i] = int(rng.choice(c))
    return out


def k1_prime_diff(d: pd.DataFrame, j: np.ndarray, kern: str, placebo_teammate: bool) -> tuple[np.ndarray, np.ndarray]:
    """R_W(i) - R_W(j(i)) per matched pass; with placebo_teammate the reported variant R_W with the teammate reference of
    the placebo state (best aim EV(i) - best teammate EV(j(i)))."""
    i = np.flatnonzero(j >= 0)
    jj = j[i]
    if placebo_teammate:
        x = d[f"on_{kern}_ev_aim"].to_numpy(float)[i] - d[f"ev_best_team_{kern}"].to_numpy(float)[jj]
    else:
        rw = d[f"on_{kern}_where_term"].to_numpy(float)
        x = rw[i] - rw[jj]
    ok = np.isfinite(x)
    return x[ok], d["match_id"].astype(str).to_numpy()[i][ok]


def k1_prime_rows(d: pd.DataFrame, seed: int) -> list[tuple]:
    """K1' (gating, main tolerance, every kernel: the match-cluster 95 % CI of mean(R_W(i) - R_W(j(i))) excludes 0),
    the tolerance sensitivity and the placebo-teammate variant (reported)."""
    rows = []
    tol = P.WHERE_K1_MATCH_TOL_M.value
    for t, suffix in [(tol, "")] + [(s, f"_tol{s:g}") for s in P.WHERE_K1_MATCH_TOL_SENS.value]:
        j = placebo_pairs(d, t, seed)
        rows.append((f"K1'_n_unmatched{suffix}", "", float((j < 0).sum()), np.nan, np.nan, len(d), None))
        for k in RHO:
            for variant, pt in ((f"K1'_real_minus_placebo{suffix}", False), (f"K1'_placebo_teammate{suffix}", True)):
                if pt and suffix:
                    continue
                x, cl = k1_prime_diff(d, j, k, pt)
                if not len(x):
                    rows.append((variant, k, np.nan, np.nan, np.nan, 0, None if (pt or suffix) else False))
                    continue
                r = cluster_boot(x, cl, 2000, seed)
                rows.append((variant, k, *r, len(x), None if pt else bool(r[1] > 0 or r[2] < 0)))
    return rows


def k2a_prime_rows(d: pd.DataFrame, seed: int) -> list[tuple]:
    """K2a' (GATE amendment 3): P of the aim at the observed destination vs succ; pass iff the calibration-slope CI
    overlaps [0.9, 1.1] and the CI of mean(succ - P) contains 0; dLL vs the C7 receiver option reported only."""
    d = d.dropna(subset=["p_aim", "succ"]).reset_index(drop=True)
    y, p = d["succ"].to_numpy(float), d["p_aim"].to_numpy(float)
    cl = d["match_id"].astype(str).to_numpy()
    rs = W.cluster_bootstrap(lambda i: W.logistic_slope(p[i], y[i]), cl, 2000, seed)
    rc = cluster_boot(y - p, cl, 2000, seed)
    s_ok, c_ok = bool(rs[1] <= 1.1 and rs[2] >= 0.9), bool(rc[1] <= 0 <= rc[2])
    rows = [("K2a'_slope", "", *rs, len(d), s_ok), ("K2a'_citl_mean_succ_minus_p", "", *rc, len(d), c_ok),
            ("K2a'", "", np.nan, np.nan, np.nan, len(d), s_ok and c_ok)]
    m = d.dropna(subset=["p_c7"])
    if len(m):
        dll = W.log_loss(m["succ"].to_numpy(float), m["p_aim"].to_numpy(float)) - \
            W.log_loss(m["succ"].to_numpy(float), m["p_c7"].to_numpy(float))
        rows.append(("K2a'_dLL_aim_minus_C7_reported", "", *cluster_boot(dll, m["match_id"].astype(str).to_numpy(), 2000, seed),
                     len(m), None))
    return rows


def gate_flags(rows: list[tuple], k2: pd.DataFrame | None) -> dict[str, bool | None]:
    t = pd.DataFrame(rows, columns=["criterion", "kernel", "estimate", "lo95", "hi95", "n", "pass"])

    def flag(crit: str, kernels: tuple[str, ...] = ("",)) -> bool | None:
        s = t[(t["criterion"] == crit) & t["kernel"].isin(kernels)]
        if len(s) < len(kernels) or s["pass"].isna().any():
            return None
        return bool(s["pass"].astype(bool).all())
    ks = tuple(RHO)
    return {"K1'": flag("K1'_real_minus_placebo", ks), "K2a'": flag("K2a'"), "K2b": flag("K2b"),
            "K3": flag("K3_edge_on", ks), "K5": flag("K5_D_feasible_on"), "N1": flag("N1")}


def k2b_rows(d: pd.DataFrame, seed: int) -> list[tuple]:
    """K2b on the C7 layer that scores the aims: calibration slope of the chosen option's C7 P built from its
    observed-trajectory q integral (fold record, layer and Platt as v1.0); pass iff the match-cluster 95 % CI
    overlaps [0.9, 1.1]."""
    d = d.dropna(subset=["p_c7_obs", "succ"]).reset_index(drop=True)
    y, p = d["succ"].to_numpy(float), d["p_c7_obs"].to_numpy(float)
    r = W.cluster_bootstrap(lambda i: W.logistic_slope(p[i], y[i]), d["match_id"].astype(str).to_numpy(), 2000, seed)
    return [("K2b", "", *r, len(d), bool(r[1] <= 1.1 and r[2] >= 0.9))]


def stage_summary(a: argparse.Namespace) -> None:
    d_all = pd.concat([pd.read_parquet(p) for p in sorted((a.out / "aims").glob("*.parquet"))], ignore_index=True)
    d_all = d_all.sort_values(KEY).reset_index(drop=True)
    seed = P.WHERE_SEED.value
    d = d_all[d_all["off_status"] == "ok"].reset_index(drop=True)
    cl = d["match_id"].astype(str).to_numpy()
    rows = [("accept_max_abs_dEV_teammate_aims_rho1", "up", float(d_all["accept_max_abs_dev"].max()), np.nan, np.nan,
             len(d_all), None)]
    rows += k1_prime_rows(d_all, seed)
    for kn in RHO:
        for var in ("on", "off"):
            ok = d[f"{var}_status"] == "ok"
            x = (d.loc[ok, f"{var}_{kn}_aim_edge"].astype(float) - d.loc[ok, f"{var}_edge_share_feasible"]).to_numpy()
            r = cluster_boot(x, cl[ok.to_numpy()], 2000, seed)
            rows.append((f"K3_edge_{var}", kn, *r, len(x), bool(r[1] <= 0) if var == "on" else None))
        x = ((d[f"off_{kn}_aim_late"] > d["q_late"]).astype(float) - (1 - P.WHERE_Q_LATE.value)).to_numpy()
        r = cluster_boot(x, cl, 2000, seed)
        rows.append(("K3b_late_share_minus_expected", kn, *r, len(x), None))
        ok = (d["on_status"] == "ok").to_numpy()
        for nm, col in (("where_term", "where_term"), ("where_term_vs_v1", "where_term_v1")):
            x = d.loc[ok, f"on_{kn}_{col}"].to_numpy(float)
            rows.append((nm, kn, *cluster_boot(x, cl[ok], 2000, seed), len(x), None))
    rows += k5_rows(d_all, seed)
    kern = P.WHERE_SCORING_KERNEL.value
    ok = ((d["on_status"] == "ok") & (d["half_status"] == "ok")).to_numpy()
    same = (d.loc[ok, f"on_{kern}_aim_idx"] == d.loc[ok, f"half_{kern}_aim_idx"]).astype(float).to_numpy()
    r_same = cluster_boot(same, cl[ok], 2000, seed)
    rows.append(("N1_argmax_same_half_eps", kern, *r_same, int(ok.sum()), None))
    dev = np.abs(d.loc[ok, f"on_{kern}_ev_aim"] - d.loc[ok, f"half_{kern}_ev_aim"])
    rel = float(dev.mean() / d.loc[ok, f"on_{kern}_ev_aim"].std())
    rows.append(("N1_mean_abs_dEV_over_SD", kern, rel, np.nan, np.nan, int(ok.sum()), None))
    rows.append(("N1", "", np.nan, np.nan, np.nan, int(ok.sum()), bool(r_same[0] >= 0.95 and rel < 0.02)))
    k2a_files = sorted((a.out / "k2a").glob("*.parquet"))
    k2a = pd.concat([pd.read_parquet(p) for p in k2a_files], ignore_index=True) if k2a_files else None
    if k2a is not None and {"p_aim", "succ"} <= set(k2a):
        rows += k2a_prime_rows(k2a, seed)
    if k2a is not None and {"p_c7_obs", "succ"} <= set(k2a):
        rows += k2b_rows(k2a, seed)
    k2 = pd.read_parquet(a.out / "where_k2.parquet") if (a.out / "where_k2.parquet").exists() else None
    if k2 is not None:
        for _, r in k2.iterrows():
            rows.append((f"{r['criterion']}_node_layer_reported", "", r["estimate"], r["lo95"], r["hi95"], int(r["n"]),
                         None))
    rows += [(*r, None) for r in k4_summary(d, kern)]
    out = pd.DataFrame(rows, columns=["criterion", "kernel", "estimate", "lo95", "hi95", "n", "pass"])
    flags = gate_flags(rows, k2)
    problems = run_problems(d_all, k2a)
    final = where_verdict(flags) if not problems else "INCOMPLETE"
    verdict = pd.DataFrame([(c, flags[c]) for c in GATING] + [("run_complete", "; ".join(problems) or True),
                                                              ("WHERE", final)], columns=["criterion", "pass"])
    W.atomic_write_parquet(out, a.out / "where_summary.parquet")
    W.atomic_write_parquet(verdict.astype({"pass": str}), a.out / "where_verdict.parquet")
    print(out.to_string(index=False))
    print(verdict.to_string(index=False))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["realised", "accept", "aims", "k2a", "layer", "summary"], required=True)
    ap.add_argument("--out", type=Path, required=True, help="WHERE work folder (never the run folder)")
    ap.add_argument("--bundle", default=None, help="model bundle of the run (per-match stages)")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--chunk", type=int, default=P.WHERE_BATCH_AIMS.value, help="option rows per scoring chunk (accept)")
    a = ap.parse_args()
    if a.stage in ("realised", "accept", "aims", "k2a") and not a.bundle:
        raise SystemExit("--bundle is required for the per-match stages")
    {"realised": stage_realised, "accept": stage_accept, "aims": stage_aims, "k2a": stage_k2a, "layer": stage_layer,
     "summary": stage_summary}[a.stage](a)


if __name__ == "__main__":
    main()
