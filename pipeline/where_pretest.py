"""WHERE pretest: best kernel-averaged aim option vs best teammate option (GATE: when_where_2026-12-02, section 4 +
amendment 1). Aims are extra rows of the v1.0 option table, scored by where_options with the API Mode 2 code path.

Per-match stages (process environment = a COPY of the match's Mode 2 scratch, see where_options):
  --stage realised  completed passes with a reception point: travel distance and receiver lateness
                    -> <out>/realised/m<match>.parquet
  --stage accept    every v1.0 option re-scored as an aim at its own destination; max |dEV| vs the run's EV
                    -> <out>/accept/m<match>.parquet
  --stage aims      per pass: aim lattice, kernel bracket, feasibility variants, where-term, D feasibility
                    -> <out>/aims/m<match>_e<event>_fcontact_b0.parquet (one atomic file per pass; resumable)
                    needs the realised files of every match: R_max = run quantile, q_late = leave-one-match-out
Run-level stages:
  --stage layer     K2 node-layer refit (process environment = the run folder)
  --stage summary   gate statistics from the per-pass files (K3, K3b, K5, N1, where-term, K4, acceptance)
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


def stage_aims(a: argparse.Namespace) -> None:
    WO, M = load(a)
    rmax, q_late, q_sens = thresholds(a.out, M.match_id)
    folder, nfold = a.out / "aims", a.out / "aim_nodes"
    folder.mkdir(parents=True, exist_ok=True)
    nfold.mkdir(parents=True, exist_ok=True)
    passer = WO.s_eid(pd.read_parquet(WO.CC / "step1c_passes.parquet", columns=KEY + ["player_id"]))
    passer = passer.rename(columns={"player_id": "passer_id"}).drop_duplicates(KEY)
    smp = pass_list(WO, M, a.limit, P.WHERE_SEED.value)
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
        out["passer_id"] = passer.merge(row[KEY], on=KEY)["passer_id"].iloc[0]
        W.atomic_write_parquet(nodes.assign(match_id=M.match_id, event_id=out["event_id"]),
                               W.batch_path(nfold, M.match_id, out["event_id"], None, 0))
        W.atomic_write_parquet(pd.DataFrame([out]), path)
    log(f"match {M.match_id}: {len(smp)} passes, {done} already done")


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
    rows = [(f"K5_D_feasible_{v}", "", *cluster_boot(d[f"D_feas_{v}"].astype(float).to_numpy(), cl, 2000, seed), len(d))
            for v in ("on", "off")]
    rows.append(("K5_D_best_placed", "", *cluster_boot(d["D_best_placed"].astype(float).to_numpy(), cl, 2000, seed), len(d)))
    rows.append(("K5_n_passes_no_feasible_aim", "", float((d["off_status"] != "ok").sum()), np.nan, np.nan, len(d)))
    return rows


def stage_summary(a: argparse.Namespace) -> None:
    d_all = pd.concat([pd.read_parquet(p) for p in sorted((a.out / "aims").glob("*.parquet"))], ignore_index=True)
    seed = P.WHERE_SEED.value
    d = d_all[d_all["off_status"] == "ok"].reset_index(drop=True)
    cl = d["match_id"].astype(str).to_numpy()
    rows = [("accept_max_abs_dEV_teammate_aims_rho1", "up", float(d_all["accept_max_abs_dev"].max()), np.nan, np.nan,
             len(d_all))]
    for kn in RHO:
        for var in ("on", "off"):
            ok = d[f"{var}_status"] == "ok"
            x = (d.loc[ok, f"{var}_{kn}_aim_edge"].astype(float) - d.loc[ok, f"{var}_edge_share_feasible"]).to_numpy()
            rows.append((f"K3_edge_{var}", kn, *cluster_boot(x, cl[ok.to_numpy()], 2000, seed), len(x)))
        x = ((d[f"off_{kn}_aim_late"] > d["q_late"]).astype(float) - (1 - P.WHERE_Q_LATE.value)).to_numpy()
        rows.append(("K3b_late_share_minus_expected", kn, *cluster_boot(x, cl, 2000, seed), len(x)))
        ok = (d["on_status"] == "ok").to_numpy()
        for nm, col in (("where_term", "where_term"), ("where_term_vs_v1", "where_term_v1")):
            x = d.loc[ok, f"on_{kn}_{col}"].to_numpy(float)
            rows.append((nm, kn, *cluster_boot(x, cl[ok], 2000, seed), len(x)))
    rows += k5_rows(d_all, seed)
    kern = P.WHERE_SCORING_KERNEL.value
    ok = ((d["on_status"] == "ok") & (d["half_status"] == "ok")).to_numpy()
    same = (d.loc[ok, f"on_{kern}_aim_idx"] == d.loc[ok, f"half_{kern}_aim_idx"]).astype(float).to_numpy()
    rows.append(("N1_argmax_same_half_eps", kern, *cluster_boot(same, cl[ok], 2000, seed), int(ok.sum())))
    dev = np.abs(d.loc[ok, f"on_{kern}_ev_aim"] - d.loc[ok, f"half_{kern}_ev_aim"])
    rows.append(("N1_mean_abs_dEV_over_SD", kern, float(dev.mean() / d.loc[ok, f"on_{kern}_ev_aim"].std()), np.nan, np.nan,
                 int(ok.sum())))
    rows += k4_summary(d, kern)
    out = pd.DataFrame(rows, columns=["criterion", "kernel", "estimate", "lo95", "hi95", "n"])
    W.atomic_write_parquet(out, a.out / "where_summary.parquet")
    print(out.to_string(index=False))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["realised", "accept", "aims", "layer", "summary"], required=True)
    ap.add_argument("--out", type=Path, required=True, help="WHERE work folder (never the run folder)")
    ap.add_argument("--bundle", default=None, help="model bundle of the run (per-match stages)")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--chunk", type=int, default=P.WHERE_BATCH_AIMS.value, help="option rows per scoring chunk (accept)")
    a = ap.parse_args()
    if a.stage in ("realised", "accept", "aims") and not a.bundle:
        raise SystemExit("--bundle is required for the per-match stages")
    {"realised": stage_realised, "accept": stage_accept, "aims": stage_aims, "layer": stage_layer,
     "summary": stage_summary}[a.stage](a)


if __name__ == "__main__":
    main()
