"""WHEN pretest (timing regret): scoring of the hypothetical releases and the pre-registered verdict
(football/when_where_2026-12-02/GATE.md sections 1-3). No model is refitted: every release is scored by API Mode 2
(newmatch.build_components) with the run's model bundle, the physics the run uses ("rest", fixed T).

    python pipeline/when_pretest.py score   --run <run> --out <empty folder> [--matches 1925299,...] [--limit N]
    python pipeline/when_pretest.py verdict --run <run> --out <folder> [--q14 <folder of an NW score>]

score is chunked and resumable: possessions are grouped in batches of at most params.WHEN_CHUNK_RELEASES releases, one
Mode 2 build per batch on a scratch folder that is removed afterwards, one parquet per batch (<out>/<match>/batch_*.parquet);
a batch whose file exists is skipped, so a killed run continues where it stopped. One match at a time, one heavy process
at a time. NW: `score --out <folder> --matches <first match> --limit params.WHEN_NW_SUBSET --q-nodes 14`.

All numbers are conditional on a pass being played (no hold value, no pass hazard).

Verdict v2 (football/when_where_2026-12-02/when_v2/GATE_v2.md): default matches params.WHEN_V2_PRETEST_MATCHES; W1 null
from leave-one-frame-out residuals; W4a one simulation-calibrated likelihood-ratio test; W5 time-block clusters inside
the pose match (--pose-match); the frame-step NW gates on the population quantities (mean R_T^k and the W1 difference
recomputed on every 2nd frame inside the every-frame intervals), its per-possession numbers are reported.
"""
import _paths  # noqa: F401  (sys.path: pipeline/, pipeline/lib/, src/)
import argparse
import gc
import json
import os
import resource
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd

from analytics_cup import newmatch as N
from analytics_cup import params as P
from analytics_cup import when_regret as WR
from analytics_cup import when_releases as WRel
from analytics_cup.config import OPENDATA_DIR, match_dir
from analytics_cup.loaders import load_events
from analytics_cup.tracking import tracking_arrays

FEATURES = ["v_along", "cos_in_x_one_touch", "Kp", "ground_x_Kl", "lofted_x_Kl", "lofted_x_Kp"]
RELEASE_COLUMNS = ["possession", "match_id", "period", "passer_id", "frame", "t0", "t_release", "ev_best", "ev_chosen",
                   "p_chosen", "success"] + FEATURES


def peak_gb() -> float:
    own = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    kids = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    return max(own, kids) / 2 ** 30


def release_features(cache: Path, comps: pd.DataFrame) -> pd.DataFrame:
    """Inputs of f of the chosen option of every release (the columns of step5_feasibility.kern, params.
    API_NEWMATCH_F_INPUTS)."""
    ch = comps.loc[comps["chosen"].astype(bool), N.OKEYS].copy()
    f = pd.read_parquet(cache / P.API_NEWMATCH_F_INPUTS.value)
    ch["event_id"], f["event_id"] = ch["event_id"].astype(str), f["event_id"].astype(str)
    return ch.merge(f[N.OKEYS + FEATURES], on=N.OKEYS, how="left")[["match_id", "event_id"] + FEATURES]


def release_rows(tab: pd.DataFrame, feats: pd.DataFrame, cands: pd.DataFrame) -> pd.DataFrame:
    """One row per scored release: EV_best (max EV over the options), EV_chosen, P of the chosen option, outcome."""
    t = tab.assign(opt_ev=np.where(tab["is_option"], tab["ev"], -np.inf))
    g = t.groupby(["match_id", "event_id"], sort=False)
    r = pd.DataFrame({"ev_best": g["opt_ev"].max(),
                      "ev_chosen": t["ev"].where(t["chosen"]).groupby([t["match_id"], t["event_id"]]).max(),
                      "p_chosen": t["p_success"].where(t["chosen"]).groupby([t["match_id"], t["event_id"]]).max(),
                      "success": (t["pass_outcome"] == "successful").groupby([t["match_id"], t["event_id"]]).first()
                      }).reset_index()
    r = r.merge(feats, on=["match_id", "event_id"], how="left")
    r["possession"] = r["event_id"].str.split(P.WHEN_CLONE_SEP.value).str[0]
    r["frame"] = r["event_id"].str.split(P.WHEN_CLONE_SEP.value).str[1].astype(int)
    meta = cands.rename(columns={"event_id": "possession", "passer_id": "passer_id"})[
        ["possession", "frame", "t0", "t_release", "passer_id", "period"]]
    return r.merge(meta, on=["possession", "frame"], how="inner")[RELEASE_COLUMNS]


def score_match(run: Path, bundle: N.Bundle, mid: int, out: Path, limit: int | None, work: Path) -> None:
    d = out / str(mid)
    d.mkdir(parents=True, exist_ok=True)
    cf = d / "cands.parquet"
    if cf.exists():
        cands = pd.read_parquet(cf)
    else:
        passes = pd.read_parquet(run / "cache" / "step1c_passes.parquet")
        dist_max, z_max = WRel.controlled_limits(passes, mid)
        pm = passes[passes["match_id"] == mid].sort_values("frame_start")
        pm = pm.head(limit) if limit else pm
        ta = tracking_arrays(mid)
        cands = WRel.candidate_frames(ta, pm, dist_max, z_max)
        del ta, passes
        gc.collect()
        cands.to_parquet(cf.with_suffix(".tmp"), index=False)
        os.replace(cf.with_suffix(".tmp"), cf)
        (d / "limits.json").write_text(json.dumps({"dist_max": dist_max, "z_max": z_max}), encoding="utf-8")
    events = load_events(mid)
    batches = WRel.batches(cands, P.WHEN_CHUNK_RELEASES.value)
    print(f"match {mid}: {len(cands)} releases of {cands['event_id'].nunique()} possessions in {len(batches)} batches",
          flush=True)
    for i, b in enumerate(batches):
        f = d / f"batch_{i:04d}.parquet"
        if f.exists():
            continue
        t1 = time.time()
        w = work / f"{mid}_{i:04d}"
        shutil.rmtree(w, ignore_errors=True)
        mdir = WRel.write_release_match(match_dir(mid), w / "match", WRel.release_events(events, b), mid)
        comps = N.build_components(mdir, bundle, w / "scratch", extra_env={"AC_CONTACT_RULE": P.WHEN_CONTACT_RULE.value})
        feats = release_features(w / "scratch" / "outputs" / "cache", comps[N.model_folds(bundle, mid)[0]])
        tab = N.evaluate_components(bundle, mid, comps)
        rows = release_rows(tab, feats, b)
        rows.to_parquet(f.with_suffix(".tmp"), index=False)
        os.replace(f.with_suffix(".tmp"), f)
        print(f"  batch {i + 1}/{len(batches)}: {len(b)} releases, {len(rows)} scored, {time.time() - t1:.0f} s, "
              f"peak RSS so far {peak_gb():.2f} GB", flush=True)
        del comps, tab, feats, rows
        shutil.rmtree(w, ignore_errors=True)
        gc.collect()


def cmd_score(a: argparse.Namespace) -> None:
    run, out = Path(a.run), Path(a.out)
    if a.q_nodes:
        os.environ[P.WHEN_Q_NODES_ENV.value] = str(a.q_nodes)
    bundle = N.load_bundle(run / "cache" / "model_bundle", verify=False)
    mids = [int(x) for x in a.matches.split(",")] if a.matches else list(P.WHEN_V2_PRETEST_MATCHES.value)
    work = out / "_work"
    for mid in mids:
        score_match(run, bundle, mid, out, a.limit, work)
    shutil.rmtree(work, ignore_errors=True)
    print(f"done; peak RSS {peak_gb():.2f} GB", flush=True)


def load_releases(out: Path, mids: list[int]) -> pd.DataFrame:
    parts = [pd.read_parquet(f) for m in mids for f in sorted((out / str(m)).glob("batch_*.parquet"))]
    rel = pd.concat(parts, ignore_index=True)
    rel["possession"] = rel["possession"].astype(str)
    rel["pkey"] = [WR.possession_key(m, e) for m, e in zip(rel["match_id"], rel["possession"])]
    return rel


def orientation_check(run: Path, rel: pd.DataFrame, paths: list[WR.PossessionPath], mid: int) -> dict:
    """W5 (GATE_v2): paired angular error (degrees) of the orientation model (leave-one-match-out predictions) at the
    non-release candidate frames of the pose match minus at its contact frame, one value per possession; interval by
    the cluster bootstrap over (period, params.WHEN_W5_BLOCK_FRAMES block of the release frame); pass iff its lower
    bound <= 0. Reported beside it: the v1 (match, period) clusters and the sensitivity block lengths."""
    f = run / "cache" / "pose_derived" / f"orient_oof_{mid}.parquet"
    r = rel[rel["match_id"] == mid]
    if not f.is_file() or r.empty:
        return {"estimable": False, "pass": True}
    o = pd.read_parquet(f, columns=["frame", "player_id", "torso_n", "pred_lomo"])
    o["err"] = np.abs(np.angle(np.exp(1j * (o["pred_lomo"] - o["torso_n"])))) * 180 / np.pi
    m = r.merge(o, left_on=["frame", "passer_id"], right_on=["frame", "player_id"], how="inner")
    m["at_release"] = m["frame"] == m["t_release"]
    a = m[m["at_release"]].groupby("pkey")["err"].mean()
    b = m[~m["at_release"] & np.isfinite(m["err"])].groupby("pkey")["err"].mean()
    d = (b - a).dropna()
    if len(d) < 2:
        return {"estimable": False, "pass": True}
    meta = m.drop_duplicates("pkey").set_index("pkey").loc[d.index]
    x = d.to_numpy()

    def blocks(n_frames: int) -> WR.Interval:
        cl = WR.time_block_clusters(meta["period"].to_numpy(), meta["t_release"].to_numpy(), n_frames)
        return WR.bootstrap_intervals(x, cl)["cluster"]

    iv = blocks(P.WHEN_W5_BLOCK_FRAMES.value)
    v1 = WR.bootstrap_intervals(x, np.array([k for k in d.index.map({p.key: p.cluster for p in paths})]))["cluster"]
    return {"estimable": True, "n": len(d), "interval": iv, "pass": bool(iv.lo <= 0), "v1_interval": v1,
            "sensitivity": {n: blocks(n) for n in P.WHEN_W5_BLOCK_SENSITIVITY.value}}


def fmt(iv: WR.Interval) -> str:
    return f"{iv.estimate:+.5f} [{iv.lo:+.5f}, {iv.hi:+.5f}]"


def cmd_verdict(a: argparse.Namespace) -> None:
    run, out = Path(a.run), Path(a.out)
    mids = [int(x) for x in a.matches.split(",")] if a.matches else list(P.WHEN_V2_PRETEST_MATCHES.value)
    rel = load_releases(out, mids)
    k = P.WHEN_K_FRAMES.value
    paths = WR.build_paths(rel)
    cl = np.array([p.cluster for p in paths])
    print(f"possessions {len(paths)}, releases {len(rel)}, clusters {len(set(cl))}; conditional on a pass being played; "
          f"k = {k} frames")
    tab = WR.null_table(paths, k)
    rows = []
    r1 = WR.w1(tab, cl)
    multi = (tab["n_frames"] > 1).to_numpy()
    r1_out = WR.w1(tab[multi], cl[multi])
    for sc, v in r1.items():
        rows.append((f"W1 x{sc:g}", fmt(v["intervals"]["cluster"]), v["pass"]))
        rows.append((f"W1 x{sc:g} v1 percentile cluster boot", fmt(v["intervals"]["cluster_bootstrap"]), "reported"))
        rows.append((f"W1 x{sc:g} possession boot", fmt(v["intervals"]["possession"]), "reported"))
        rows.append((f"W1 x{sc:g} one-touch out", fmt(r1_out[sc]["intervals"]["cluster"]), "reported"))
    w1_pass = all(v["pass"] for v in r1.values())
    tab_v1 = WR.null_table(paths, k, scales=(1.0,), leave_out=False)
    rows.append(("W1 x1 with the v1 null (in-sample residuals)", fmt(WR.bootstrap_intervals(
        (tab_v1["r_t"] - tab_v1["null_x1"]).to_numpy(), cl)["cluster"]) + f", mean null {tab_v1['null_x1'].mean():.5f}"
                 f" vs v2 {tab['null_x1'].mean():.5f}", "reported"))
    r2 = WR.w2(paths, k)
    rows.append(("W2 random-release placebo", fmt(r2["intervals"]["cluster"]), r2["pass"]))
    w3 = WR.w3(paths)
    w3.to_csv(out / "w3_curve.csv", index=False)
    tab.to_csv(out / "possession_table.csv", index=False)
    w3k0 = float(w3[(w3["k"] == 0) & (w3["shift"] == 0)]["mean_r_t"].iloc[0])
    rows.append(("W3 R_T(k=0), k-curve in w3_curve.csv", f"{w3k0:+.5f}", "reported"))
    rr = rel[rel["frame"] == rel["t_release"]].drop_duplicates("pkey")
    kc = {p.key: p.cluster for p in paths}
    rr = rr[rr["pkey"].isin(kc)]
    p_rel, y_rel = rr["p_chosen"].to_numpy(float), rr["success"].to_numpy(float)
    hold = (rr["t_release"] - rr["t0"]).to_numpy(float)
    r4a = WR.w4a_joint(p_rel, y_rel, hold)
    r4a["table"].to_csv(out / "w4a_strata.csv", index=False)
    rows.append(("W4a joint LR test of hold-stratum calibration (simulated null)",
                 f"LR {r4a['lr']:.2f}, p = {r4a['p_value']:.3f}; stratum slopes "
                 + " / ".join(f"{s:.2f}" for s in r4a["table"]["slope"]) + f" (pooled {r4a['pooled_slope']:.2f})",
                 r4a["pass"]))
    r4a_v1 = WR.w4a(p_rel, y_rel, hold, np.array([kc[x] for x in rr["pkey"]]))
    rows.append(("W4a v1 form (10 separate intervals)", f"{int(r4a_v1['table']['contains_0'].sum())}/"
                 f"{len(r4a_v1['table'])} strata contain 0", "reported"))
    support_rows, shares = [], []
    real = rel[rel["frame"] == rel["t_release"]]
    keep_all = {}
    for m in mids:
        lo, hi = WR.support_limits(real[["match_id"] + FEATURES], m)
        rm = rel[rel["match_id"] == m]
        oos = WR.out_of_support(rm[FEATURES], lo, hi)
        off = (rm["frame"] != rm["t_release"]).to_numpy()
        shares.append((int((oos & off).sum()), int(off.sum())))
        for key, frame, bad in zip(rm["pkey"], rm["frame"], oos & off):
            keep_all.setdefault(key, {})[frame] = not bad
    n_out, n_off = np.sum(shares, axis=0)
    reduced = [p.subset(np.array([keep_all[p.key][f] if f in keep_all.get(p.key, {}) else True for f in p.frames]))
               for p in paths]
    tab_r = WR.null_table(reduced, k, scales=(1.0,))
    est = float((tab_r["r_t"] - tab_r["null_x1"]).mean())
    iv1 = r1[1.0]["intervals"]["cluster"]
    w4b = bool(iv1.lo <= est <= iv1.hi)
    rows.append(("W4b f inputs out of support (non-release frames)", f"{n_out}/{n_off} = {n_out / max(n_off, 1):.3f}",
                 "reported"))
    rows.append(("W4b S-W3 W1 difference without them", f"{est:+.5f} inside {fmt(iv1)}", w4b))
    r5 = orientation_check(run, rel, paths, a.pose_match)
    rows.append((f"W5 orientation off contact, degrees (pose match {a.pose_match}, "
                 f"{P.WHEN_W5_BLOCK_FRAMES.value}-frame blocks)",
                 fmt(r5["interval"]) + f" n={r5['n']}" if r5["estimable"] else "not estimable",
                 r5["pass"] if r5["estimable"] else "not estimable"))
    if r5["estimable"]:
        rows.append(("W5 v1 clusters (match, period)", fmt(r5["v1_interval"]), "reported"))
        for n, iv in r5["sensitivity"].items():
            rows.append((f"W5 {n}-frame blocks", fmt(iv), "reported"))
    r6 = WR.w6(tab)
    rows.append(("W6 per-passer reliability",
                 f"{r6['reliability']:+.3f} [{r6['lo']:+.3f}, {r6['hi']:+.3f}] over {r6['n_passers']} passers"
                 if r6["estimable"] else f"not estimable ({r6['n_passers']} passers)", r6["pass"] if r6["estimable"] else "n/e"))
    t0 = rel.drop_duplicates("pkey").set_index("pkey")["t0"].astype(int).to_dict()
    coarse = WR.frame_subsample(paths, P.WHEN_NW_FRAME_STEP.value, t0)
    nw_frames = WR.nw_compare(paths, coarse, k, frame_tolerance=P.WHEN_NW_FRAME_TOLERANCE.value)
    rows.append((f"NW every {P.WHEN_NW_FRAME_STEP.value}-th frame vs all, per possession (argmax identical / within 1 "
                 f"frame / |dR_T|/SD)", f"{nw_frames['argmax_identical']:.3f} / {nw_frames['argmax_within_1']:.3f} / "
                 f"{nw_frames['d_rt_share_sd']:.4f}", "reported"))
    nb = WR.nw_population(paths, coarse, k, P.WHEN_NW_FRAME_STEP.value)
    rows.append((f"NW every {P.WHEN_NW_FRAME_STEP.value}-th frame, population (mean R_T^k / W1 x1 difference inside "
                 f"the every-frame CI, {nb['n']} possessions with >= {P.WHEN_MIN_SMOOTH_FRAMES.value} frames on both "
                 f"grids, full-resolution null constants)",
                 f"{nb['rt_coarse']:+.5f} in {fmt(nb['rt_full'])}; {nb['w1_coarse']:+.5f} in {fmt(nb['w1_full'])}; "
                 f"null {nb['null_coarse']:.5f} vs {nb['null_full']:.5f}", nb["pass"]))
    nw_pass = nb["pass"]
    if a.q14:
        rq = load_releases(Path(a.q14), [int(x) for x in a.q14_matches.split(",")])
        pq = WR.build_paths(rq)
        nw_q = WR.nw_compare(paths, pq, k)
        rows.append((f"NW Q={P.WHEN_NW_Q_NODES.value} vs {P.STEP3_V9_Q_NODES.value} (same three numbers, n={nw_q['n']})",
                     f"{nw_q['argmax_identical']:.3f} / {nw_q['argmax_within_1']:.3f} / {nw_q['d_rt_share_sd']:.4f}",
                     nw_q["pass"]))
        nw_pass = nw_pass and nw_q["pass"]
    else:
        rows.append(("NW Q nodes", "not run (--q14 missing)", "not run"))
        nw_pass = False
    go = w1_pass and r2["pass"] and r4a["pass"] and w4b and r5["pass"] and nw_pass
    rows.append(("WHEN decision v2 (W1, W2, W4a joint, W4b, W5, NW population + Q nodes)",
                 "GO: compute the remaining matches (GATE_v2 section 5)" if go else "NO-GO (GATE_v2 section 7)", go))
    res = pd.DataFrame(rows, columns=["criterion", "value", "pass"])
    res.to_csv(out / "verdict.csv", index=False)
    print(res.to_string(index=False))
    print(f"mean R_T^k {tab['r_t'].mean():.5f}, mean R_C "
          f"{np.mean([WR.choice_regret(p) for p in paths]):.5f}, mean R_TOT^k=0 "
          f"{np.mean([WR.total_regret(p) for p in paths]):.5f}; share of possessions with R_T^k above their own null q95 "
          f"(x1) {float((tab['r_t'] > tab['null_q95_x1']).mean()):.3f}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("score")
    s.add_argument("--run", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--matches")
    s.add_argument("--limit", type=int)
    s.add_argument("--q-nodes", type=int, help="NW only: STEP3_V9_Q_NODES of the Mode 2 builds (environment "
                                               "AC_WHEN_Q_NODES of the chain processes)")
    v = sub.add_parser("verdict")
    v.add_argument("--run", required=True)
    v.add_argument("--out", required=True)
    v.add_argument("--matches")
    v.add_argument("--q14")
    v.add_argument("--q14-matches", default=str(P.WHEN_V2_PRETEST_MATCHES.value[0]))
    v.add_argument("--pose-match", type=int, default=P.WHEN_V2_POSE_MATCH.value)
    a = ap.parse_args()
    {"score": cmd_score, "verdict": cmd_verdict}[a.cmd](a)


if __name__ == "__main__":
    main()
