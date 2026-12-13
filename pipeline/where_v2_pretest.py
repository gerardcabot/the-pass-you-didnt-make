"""WHERE v2 pretest (football/when_where_2026-12-02/where_v2/GATE_where_v2.md): P recalibrated at outcome-free intended
destinations, aims restricted to the feature support of those destinations, every gating interval CR2 cluster-robust t
with G - 1 df.

Per-match stages (process environment = a COPY of the match's Mode 2 scratch, see where_options):
  --stage dest     every executed pass scored at its intended destination D_int and at its observed destination
                   -> <out>/dest/m<match>.parquet
  --stage aims     per pass: full lattice screen, scored aim nodes and teammate rows with every EV component and the
                   point features -> <out>/aims/{rec,screen,nodes}/m<match>_e<event>_fcontact_b0.parquet (resumable;
                   the rec file is written last). Needs <out>/maps.json (stage fit) and the WHERE realised files.
Run-level stages:
  --stage fit      recalibration maps from the dest files of the fit pool (WHERE_V2_FIT_POOL): one map per pool match
                   fitted without it (leave-one-match-out) and one frozen map on the whole pool (every other match);
                   support thresholds the same way -> <out>/maps.json
  --stage summary  gate statistics (CR2, G - 1 df) and verdict -> where_v2_summary.parquet, where_v2_verdict.parquet
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

import where_aim as W
import where_v2 as V2
from analytics_cup import params as P

KEY = ["match_id", "event_id"]


def log(*a: object) -> None:
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def load(a: argparse.Namespace) -> tuple[object, object]:
    import where_options as WO
    return WO, WO.load_match(a.bundle)


def stage_dest(a: argparse.Namespace) -> None:
    WO, M = load(a)
    t = time.time()
    d = WO.destination_table(M, a.limit, P.WHERE_SEED.value)
    d["limit"] = int(a.limit)
    per = WO.s_eid(pd.read_parquet(WO.CC / "step1c_passes.parquet", columns=KEY + ["period"])).drop_duplicates(KEY)
    d = d.merge(per, on=KEY, how="left")
    (a.out / "dest").mkdir(parents=True, exist_ok=True)
    W.atomic_write_parquet(d, a.out / "dest" / f"m{M.match_id}.parquet")
    log(f"match {M.match_id}: {int((d['pt'] == 'int').sum())} passes, D_int ok {int(((d['pt'] == 'int') & (d['int_status'] == 'ok')).sum())},"
        f" {time.time() - t:.0f} s")


def dest_features(d: pd.DataFrame) -> dict[str, np.ndarray]:
    return dict(p=d["p_success"].to_numpy(float), praw=d["praw"].to_numpy(float), late=d["late"].to_numpy(float),
                offc=d["offc"].to_numpy(float), margin=d["margin"].to_numpy(float))


def training_rows(out: Path, pool: tuple[int, ...]) -> pd.DataFrame:
    files = {int(p.stem[1:]): p for p in (out / "dest").glob("m*.parquet")}
    missing = sorted(set(pool) - set(files))
    if missing:
        raise SystemExit(f"dest files missing for fit-pool matches {missing}")
    d = pd.concat([pd.read_parquet(files[m]) for m in pool], ignore_index=True)
    if (d["limit"] != 0).any():
        raise SystemExit("dest files hold --limit smoke rows")
    d = d[(d["pt"] == "int") & (d["int_status"] == "ok")].dropna(subset=["p_success", "succ"]).reset_index(drop=True)
    return d


def support_thresholds(d: pd.DataFrame, q: float) -> dict[str, float]:
    """Support of the played intended destinations: lower q-quantile of praw, upper (1 - q)-quantiles of late and offc."""
    return dict(praw_lo=W.learned_quantile(d["praw"].to_numpy(float), q),
                late_hi=W.learned_quantile(d["late"].to_numpy(float), 1 - q),
                offc_hi=W.learned_quantile(d["offc"].to_numpy(float), 1 - q))


def fit_maps(d: pd.DataFrame, spec: tuple[str, ...], q: float) -> dict:
    X = V2.recal_design(dest_features(d), spec)
    y, g = d["succ"].to_numpy(float), d["match_id"].to_numpy(int)
    lomo = V2.lomo_maps(X, y, g)
    return dict(spec=list(spec), support_q=q, pool=sorted(int(m) for m in np.unique(g)),
                frozen=dict(beta=V2.full_map(X, y).tolist(), support=support_thresholds(d, q)),
                lomo={str(m): dict(beta=lomo[m].tolist(), support=support_thresholds(d[g != m], q)) for m in lomo})


def map_for(maps: dict, match_id: int) -> dict:
    return maps["lomo"].get(str(int(match_id)), maps["frozen"])


def stage_fit(a: argparse.Namespace) -> None:
    pool = tuple(int(m) for m in P.WHERE_V2_FIT_POOL.value)
    d = training_rows(a.out, pool)
    maps = fit_maps(d, tuple(P.WHERE_V2_RECAL_SPEC.value), P.WHERE_V2_SUPPORT_Q.value)
    a.out.mkdir(parents=True, exist_ok=True)
    tmp = a.out / "maps.json.tmp"
    tmp.write_text(json.dumps(maps, indent=1))
    tmp.replace(a.out / "maps.json")
    log(f"maps from {len(d)} passes of {pool}: frozen beta {np.round(maps['frozen']['beta'], 4).tolist()}")


def lattice_masks(rmax: float, q_late: float, support: dict[str, float] | None):
    """Feasibility masks of a pass from its screen: gate (pitch, R_max, raw control >= EPS_P and, with a support, the
    support box of the played intended destinations; without one, the amendment-1 lateness cap q_late learned at
    completed receptions), off (no lateness or support condition: K3b), half (gate with EPS_P / 2: N1), score (the
    union, what is scored)."""
    eps = P.WHERE_EPS_P.value

    def build(s: pd.DataFrame, geo: dict) -> dict[str, np.ndarray]:
        X, Y, p, late = (s[c].to_numpy(float) for c in ("X", "Y", "praw", "late"))
        base = {e: W.feasible(X, Y, p, late, geo["bx"], geo["by"], geo["L"], geo["Wd"], rmax, e, None) for e in (eps, eps / 2)}
        inside = in_support(s, support) if support is not None else late <= q_late
        return dict(score=base[eps / 2], gate=base[eps] & inside, off=base[eps], half=base[eps / 2] & inside)
    return build


def late_reference(q_late: float, support: dict[str, float] | None) -> tuple[float, float]:
    """K3b threshold and its expected exceedance share among played destinations."""
    if support is None:
        return q_late, 1 - P.WHERE_Q_LATE.value
    return float(support["late_hi"]), float(P.WHERE_V2_SUPPORT_Q.value)


def in_support(s: pd.DataFrame, support: dict[str, float] | None) -> np.ndarray:
    if support is None:
        return np.ones(len(s), bool)
    return ((s["praw"].to_numpy(float) >= support["praw_lo"]) & (s["late"].to_numpy(float) <= support["late_hi"])
            & (s["offc"].to_numpy(float) <= support["offc_hi"]))


def thresholds(out_v1: Path, match_id: int) -> tuple[float, float]:
    """R_max (V8_SURF_REACH_Q quantile of completed-pass travel) from the realised files of the fit pool only, without
    the match itself; q_late (amendment 1, used only without a support) leave-one-match-out over the same files."""
    pool = set(int(m) for m in P.WHERE_V2_FIT_POOL.value) - {int(match_id)}
    files = [p for p in sorted((out_v1 / "realised").glob("m*.parquet")) if int(p.stem[1:]) in pool]
    if len(files) != len(pool):
        raise SystemExit(f"realised files of the fit pool missing in {out_v1}/realised")
    r = pd.concat([pd.read_parquet(p) for p in files], ignore_index=True)
    late = r["late"].to_numpy(float)
    return (W.learned_quantile(r["travel"].to_numpy(float), P.V8_SURF_REACH_Q.value),
            W.learned_quantile(late[np.isfinite(late)], P.WHERE_Q_LATE.value))


def pass_list(WO: object, M: object) -> pd.DataFrame:
    e = WO.completed_passes(M).merge(WO.option_rows(M)[KEY].drop_duplicates(), on=KEY)
    ps = WO.s_eid(pd.read_parquet(WO.CC / "step1c_passes.parquet", columns=KEY + ["player_id", "team_id", "attack_sign", "period"]))
    ps = ps.rename(columns={"player_id": "passer_id"}).drop_duplicates(KEY)
    e = e.merge(ps, on=KEY, how="left").sort_values(KEY).reset_index(drop=True)
    return e.assign(x_att=e["bx"].astype(float), abs_y=e["by"].astype(float).abs())


def placebo_pairs(d: pd.DataFrame, tol: float, seed: int) -> np.ndarray:
    import where_pretest as WP
    return WP.placebo_pairs(d, tol, seed)


def dev_subset(e: pd.DataFrame, n_pairs: int, seed: int) -> pd.DataFrame:
    """Development subset (burned matches only): n_pairs seeded passes with a K1' placebo partner, plus the partners."""
    j = placebo_pairs(e, P.WHERE_K1_MATCH_TOL_M.value, P.WHERE_SEED.value)
    i = np.flatnonzero(j >= 0)
    pick = np.sort(np.random.default_rng(seed).choice(i, min(n_pairs, len(i)), replace=False))
    return e.iloc[np.union1d(pick, j[pick])].reset_index(drop=True)


def stage_aims(a: argparse.Namespace) -> None:
    WO, M = load(a)
    maps = json.loads((a.out / "maps.json").read_text()) if (a.out / "maps.json").exists() else None
    if maps is None and not a.identity:
        raise SystemExit("no maps.json: run --stage fit first (or --identity for development scoring)")
    if a.dev_pairs and M.match_id not in set(int(m) for m in P.WHERE_PRETEST_MATCHES.value):
        raise SystemExit("--dev-pairs is for the burned matches of the first pretest only")
    mp = None if a.identity else map_for(maps, M.match_id)
    recal = None if mp is None else (np.asarray(mp["beta"]), tuple(maps["spec"]))
    support = None if mp is None else mp["support"]
    rmax, q_late = thresholds(a.v1_out, M.match_id)
    e = pass_list(WO, M)
    n_full = len(e)
    if a.dev_pairs:
        e = dev_subset(e, a.dev_pairs, P.WHERE_SEED.value)
    kernels = tuple(a.kernels.split(",")) if a.kernels else tuple(dict(P.WHERE_KERNEL_RHO.value))
    dirs = {k: a.out / "aims" / k for k in ("rec", "screen", "nodes")}
    for p in dirs.values():
        p.mkdir(parents=True, exist_ok=True)
    masks = lattice_masks(rmax, q_late, support)
    done = 0
    for i in range(len(e)):
        row = e.iloc[[i]]
        eid = row["event_id"].iloc[0]
        if W.batch_path(dirs["rec"], M.match_id, eid, None, 0).exists():
            done += 1
            continue
        t = time.process_time()
        rec, scr, nodes = WO.pass_nodes(M, row, (float(row["x_rec_event"].iloc[0]), float(row["y_rec_event"].iloc[0])),
                                        masks, kernels, a.mode, recal)
        rec.update(cpu_s=time.process_time() - t, rmax=rmax, q_late=q_late, n_pass_list=n_full, dev=bool(a.dev_pairs),
                   identity=bool(a.identity), kernels=",".join(kernels), passer_id=row["passer_id"].iloc[0],
                   team_id=row["team_id"].iloc[0], period=int(row["period"].iloc[0]), x_att=float(row["x_att"].iloc[0]), abs_y=float(row["abs_y"].iloc[0]),
                   support=json.dumps(support))
        W.atomic_write_parquet(scr.assign(match_id=M.match_id, event_id=eid), W.batch_path(dirs["screen"], M.match_id, eid, None, 0))
        W.atomic_write_parquet(nodes.assign(match_id=M.match_id, event_id=eid), W.batch_path(dirs["nodes"], M.match_id, eid, None, 0))
        W.atomic_write_parquet(pd.DataFrame([rec]), W.batch_path(dirs["rec"], M.match_id, eid, None, 0))
        log(f"pass {eid}: {rec['n_scored']} nodes, {rec['cpu_s']:.1f} s")
    log(f"match {M.match_id}: {len(e)} passes, {done} already done")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["dest", "fit", "aims", "summary"], required=True)
    ap.add_argument("--out", type=Path, required=True, help="WHERE v2 work folder (never the run folder)")
    ap.add_argument("--v1-out", type=Path, default=None, help="WHERE v1 work folder holding realised/ (R_max, q_late)")
    ap.add_argument("--bundle", default=None)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--mode", choices=["refine", "all"], default="refine")
    ap.add_argument("--kernels", default="")
    ap.add_argument("--dev-pairs", type=int, default=0)
    ap.add_argument("--identity", action="store_true", help="development: score without a map (p_v2 = P)")
    a = ap.parse_args()
    if a.stage in ("dest", "aims") and not a.bundle:
        raise SystemExit("--bundle is required for the per-match stages")
    if a.stage == "aims" and a.v1_out is None:
        raise SystemExit("--v1-out is required for the aims stage")
    if a.stage == "summary":
        import where_v2_summary as S
        S.stage_summary(a)
        return
    {"dest": stage_dest, "fit": stage_fit, "aims": stage_aims}[a.stage](a)


if __name__ == "__main__":
    main()
