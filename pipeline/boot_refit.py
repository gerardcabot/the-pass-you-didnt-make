"""Match-bootstrap refits of the v1.0 fold models (design_lcb.md section 2, GATE_when_where_v3.md section 2).

    python pipeline/boot_refit.py --bundle <model_bundle> --out <folder> --fold 4 --reps 0,3,6 [--only m1,m2] [--maxiter N]
    python pipeline/boot_refit.py --stage maps --dest <root> --out <folder> --reps 0,3,6

Stage refit (default). Run with OUTPUT_DIR / CACHE_DIR / OPENDATA_DIR / POSE_DERIVED_DIR on a CLONE of the run folder
(cp -cR): the setup writes run-level files. Per replicate b of fold k (lib/boot.py) the training matches of k are drawn
with replacement, and every fold-level model that EV uses is refitted on that one multiset (a match drawn m times
counts m times; matches of fold k never enter):
  P  C7 physics + layer refitted from the v1.0 fold parameters (pass likelihood weighted by the multiplicity, quantile /
     direction / prior / contest / Platt inputs repeated); then the v9 main layer on the new C7 record, same weights;
  f  the three step5 v5 execution models (in-fold standardisation, sdE; passes repeated by multiplicity);
  V  the step4 V2 (fit3) and V3 (v3fit) regressors on the cached real states with sample weights = multiplicity.
Model-selection choices stay at v1.0 (specs, kernel bandwidths, V3 pressure radius and columns, HGB hyper-parameters:
the v1.0 estimator is cloned and refitted). The states are data and are reused: the motion model, the feasibility
offset (step4_v3_feas.json), the V2 zone baselines and the immediate-failure label stay at v1.0. Ball physics,
playability tables and scalers stay the run's (v2.FROZEN from the bundle). Output per replicate: <out>/f<k>/b<b>/ with
step3v8_v7slim.pkl, step3v9_state<k>.json, step4_models3.pkl, step4_models_v3.pkl, step5v5_feas_models.pkl (the
bundle's records with fold k replaced) and rec.json (timing, peak RSS, identity gaps), written last; a replicate whose
rec.json exists is skipped. Replicate 0 is the identity and must reproduce v1.0. --only restricts the data to these
matches (development smoke on burned matches only).

Stage maps. The WHERE P_v2 recalibration map of replicate b, refitted on the pool's D_int scored under replicate b
(<dest>/b<b>/dest/m<match>.parquet, written by where_v2_pretest --stage dest with each pool match's own-fold replicate
bundle, so P at D_int stays out of fold) with the pool matches resampled (WW3_POOL_BOOT_SEED): a frozen map and the
leave-one-match-out maps, as where_v2_pretest --stage fit -> <out>/maps/b<b>/maps.json.
"""
import _paths  # noqa: F401  (sys.path: pipeline/, pipeline/lib/, src/)
import argparse
import gc
import json
import pickle
import resource
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd

import boot as B
from analytics_cup import newmatch as N
from analytics_cup import params as P

V2_FILE, V3_FILE = "step4_models3.pkl", "step4_models_v3.pkl"
F_FILE = P.STEP5_V5_MODELS_FILE.value


def log(*a: object) -> None:
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def peak_gb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 30


def setup(only: np.ndarray | None) -> tuple:
    import step3v9_turn as T9
    qc = T9.lazy_v7()
    if only is None:
        o, ex, ctx, _ = T9.setup()
        return qc, T9, o, ex, ctx
    v6 = qc.v6
    _, o, ex, ctx, _, _ = v6.setup6(only)
    v6.V6F = qc.v7.add_icpt_column(v6.load_or_build_features(o, ctx["PA"], v6.FEAT_PQ))
    ctx["v6F"] = v6.V6F
    return qc, T9, o, ex, ctx


def fit_c7(qc, ex, ctx, contest, r0: dict, fold: int, mult: dict[int, int], maxiter: int) -> tuple[dict, float]:
    v3, v4, v6, v7 = qc.v3, qc.v4, qc.v6, qc.v7
    spec = r0["spec"]
    tr = ex["match_id"].isin([m for m, c in mult.items() if c > 0]).to_numpy()
    ex_tr = ex[tr].reset_index(drop=True)
    w = B.row_weights(ex_tr["match_id"].to_numpy(), mult)
    ex_rep = B.repeat_rows(ex_tr, mult)
    ctx_rep = dict(ctx, dir_res=B.repeat_rows(ctx["dir_res"], mult))
    D, A, cut = contest
    D_rep, A_rep = B.repeat_contest(D, A, mult)
    v7.CONTEST = (D_rep, A_rep, cut)
    v6.V6F = ctx["v6F"]
    t = time.time()
    dest = v4.DestQ(ex_rep, ctx_rep, spec["trajs"], spec.get("out"))
    pim = v3.traj_prior_fit(ex_rep)
    ft = v4.Fitter4(ex_tr, dest(ex_tr), ctx["PA"], ctx["ballp"], ctx["play"], spec, ctx["scal"],
                    v3.traj_prior_apply(pim, ex_tr), wts=w, tag=f"boot fold {fold}")
    start = {k: v for k, v in r0["par"].items() if k in v4.phys_names(spec)}
    par, th, f, _ = ft.fit(start, maxiter)
    cols = ft.cols
    del ft
    gc.collect()
    pred = v4.predict4(ex_tr, dest, par, th, spec, ctx, pim)
    y = ex_tr["succ"].to_numpy(float)
    platt = {c: v3.platt_fit(*B.repeat_xy(pred[c].to_numpy(), y, w)) for c in r0["platt"]}
    rec = dict(model="C", label="cv5", fold=fold, spec=spec, par=par, theta=th, pim=pim, cols=cols, q=dest.q, dn=dest.dn,
               platt=platt, n_train=int(w.sum()), nll=float(f), mu_names=r0.get("mu_names"))
    return rec, time.time() - t


def fit_v9(qc, T9, ex, ctx, rec: dict, th0: np.ndarray, mult: dict[int, int]) -> tuple[dict, float]:
    t = time.time()
    ft, _ = qc.dg.make_fitter(rec, ex, ctx, f"boot v9 fold {rec['fold']}")
    ft.PA_ = ctx["PA"]
    keys, arrs = T9.load_nodes(T9.NPZ)
    T9.set_nodes(ft, T9.map_nodes(ex, keys, arrs, "main")[0])
    ch = ft.chunks(dict(rec["par"]))
    w = B.row_weights(ex["match_id"].to_numpy(), mult)
    ft.wts = w
    th, fv = ft.fit_mu(ch, th0)
    p = T9.layer_p(ft, ch, th)
    tr = w > 0
    pl = qc.v3.platt_fit(*B.repeat_xy(p[tr], ex["succ"].to_numpy(float)[tr], w[tr]))
    del ft
    gc.collect()
    return {"fold": rec["fold"], "theta": {"main": list(map(float, th))}, "train_nll": {"main": float(fv)},
            "platt": {"main": pl}}, time.time() - t


def f_inputs(only: np.ndarray | None) -> dict:
    """Data of the step5 v5 execution models (step5_feasibility.v5_inputs), loaded once per process."""
    import step5_feasibility as F
    D, _, _, yfail, G, Z3 = F.v5_inputs(only)
    return dict(G=G, M=D["M"], c=D["c"], ye=1 - yfail, EV=D["EV"], Z3=Z3, match=D["match"], fold=D["fold"],
                fit_ok=D["fit_ok"])


def f_rows(fin: dict, fold: int, mult: dict[int, int]) -> np.ndarray:
    """Training passes of fold `fold` as indices, each repeated by the multiplicity of its match (the identity
    multiset gives exactly the v1.0 rows in the v1.0 order)."""
    tr = np.flatnonzero(fin["fit_ok"] & (fin["fold"] != fold))
    return np.repeat(tr, B.row_weights(fin["match"][tr], mult).astype(np.int64))


def fit_f(fin: dict, fold: int, mult: dict[int, int]) -> tuple[dict, float]:
    import step5_feasibility as F
    t = time.time()
    rec, _, ok = F.v5_fold_models(fin["G"], fin["M"], fin["c"], fin["ye"], fin["EV"], fin["Z3"], f_rows(fin, fold, mult))
    rec["converged"] = list(map(bool, ok))
    return rec, time.time() - t


def v_inputs(only: np.ndarray | None) -> dict:
    """Real states of step 4 with their target and fold, and the V2 / V3 features, loaded once per process."""
    import step4_value as S4
    meta, F3, S = S4.real_features3()
    F2 = S4.features(S["ball"], S["A"], S["D"], S["carr"], meta["half_len"].to_numpy(float))[list(S4.BASE)]
    del S
    trn = meta["state_ok"].to_numpy(bool) & meta["y"].notna().to_numpy()
    if only is not None:
        trn &= meta["match_id"].isin(only).to_numpy()
    keep = np.flatnonzero(trn)
    return dict(match=meta["match_id"].to_numpy()[keep], fold=meta["fold"].to_numpy()[keep],
                y=meta["y"].to_numpy(float)[keep], F2=F2.iloc[keep].reset_index(drop=True),
                F3=F3.iloc[keep].reset_index(drop=True))


def refit_hgb(model, X: np.ndarray, y: np.ndarray, w: np.ndarray):
    """The v1.0 estimator (hyper-parameters, seed) cloned and refitted with sample weights w; unit weights are passed as
    no weights, so the identity multiset reproduces the v1.0 fit."""
    import step4_value as S4
    from sklearn.base import clone
    sw = None if np.all(w == 1) else w
    return S4.check_stopped(clone(model).fit(X, y, sample_weight=sw))


def fit_v(vin: dict, fold: int, mult: dict[int, int], m2: dict, m3: dict) -> tuple[dict, dict, dict, float]:
    """V2 and V3 of fold `fold` refitted on the multiset; returns the two fold records and the identity gaps (max |d
    prediction| on the training states against the v1.0 fold models)."""
    t = time.time()
    w = B.row_weights(vin["match"], mult) * (vin["fold"] != fold)
    tr = w > 0
    wt, y = w[tr], vin["y"][tr]
    X2 = vin["F2"].loc[tr, m2["cols"]].to_numpy()
    X3 = vin["F3"].loc[tr, m3["cols"]].to_numpy()
    v2, v3 = refit_hgb(m2["model"], X2, y, wt), refit_hgb(m3["model"], X3, y, wt)
    rep = np.repeat(np.arange(len(X2)), wt.astype(np.int64))
    F2r = pd.DataFrame(X2[rep], columns=m2["cols"])
    r2 = dict(m2, model=v2, mu=F2r.mean().to_numpy(), sd=F2r.std().to_numpy())
    r3 = dict(m3, model=v3)
    gaps = dict(v2=float(np.max(np.abs(v2.predict(X2) - m2["model"].predict(X2)))),
                v3=float(np.max(np.abs(v3.predict(X3) - m3["model"].predict(X3)))))
    return r2, r3, gaps, time.time() - t


def f_gap(rec: dict, ref: dict, chosen: str) -> float:
    return float(np.max(np.abs(np.asarray(rec[chosen]) - np.asarray(ref[chosen]))
                        / np.maximum(np.abs(np.asarray(ref[chosen])), 1e-12)))


def write_atomic(path: Path, data: bytes) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(data)
    tmp.replace(path)


def replicate_files(fold: int) -> tuple[str, ...]:
    """Files of a replicate folder that replace the bundle's: every fold-level model that EV reads."""
    return ("step3v8_v7slim.pkl", f"step3v9_state{fold}.json", V2_FILE, V3_FILE, F_FILE)


def replicate_bundle(base: Path, rep: Path, dst: Path, fold: int) -> Path:
    """A model bundle for scoring with replicate `rep`: a clonefile copy of `base` with every fold-level model of `fold`
    (P: slim records and v9 state; f: v5 execution models; V: V2 and V3) replaced by the replicate's."""
    missing = [n for n in replicate_files(fold) if not (rep / n).exists()]
    if missing:
        raise FileNotFoundError(f"replicate {rep} lacks {missing}: refit it with the current boot_refit")
    if dst.exists():
        shutil.rmtree(dst)
    subprocess.run(["cp", "-cR", str(base), str(dst)], check=True)
    for name in replicate_files(fold):
        shutil.copy2(rep / name, dst / "cache" / name)
    return dst


def pool_multiset(b: int) -> dict[int, int]:
    """Multiplicity of every pool match in replicate b of the P_v2 map (replicate 0: the identity)."""
    return B.multiset(P.WW3_POOL.value, P.WW3_POOL_BOOT_SEED.value, 0, b)


def replicate_maps(dest: pd.DataFrame, mult: dict[int, int]) -> dict:
    """P_v2 map (frozen + leave-one-match-out, where_v2_pretest.fit_maps) on the pool's D_int rows repeated by the
    multiplicity of their match."""
    import where_v2_pretest as WV
    d = B.repeat_rows(dest, mult)
    out = WV.fit_maps(d, tuple(P.WHERE_V2_RECAL_SPEC.value), P.WHERE_V2_SUPPORT_Q.value)
    out["mult"] = {str(k): int(v) for k, v in mult.items()}
    return out


def stage_maps(a: argparse.Namespace) -> None:
    import where_v2_pretest as WV
    pool = tuple(int(m) for m in P.WW3_POOL.value)
    for b in [int(x) for x in a.reps.split(",") if x != ""]:
        d = a.out / "maps" / f"b{b}"
        if (d / "maps.json").exists():
            continue
        d.mkdir(parents=True, exist_ok=True)
        maps = replicate_maps(WV.training_rows(a.dest / f"b{b}", pool), pool_multiset(b))
        write_atomic(d / "maps.json", json.dumps(maps, indent=1).encode())
        log(f"maps b {b}: frozen beta {np.round(maps['frozen']['beta'], 4).tolist()}")


def stage_refit(a: argparse.Namespace) -> None:
    if a.bundle is None or a.fold is None:
        raise SystemExit("--stage refit needs --bundle and --fold")
    reps = [int(x) for x in a.reps.split(",") if x != ""]
    only = np.array([int(x) for x in a.only.split(",") if x], np.int64) if a.only else None
    if only is not None and set(only.tolist()) & set(P.WW3_VALIDATION.value):
        raise SystemExit("--only is for development on burned matches: it names validation matches")
    bundle = N.load_bundle(a.bundle, verify=False)
    import step3v4_pass_success as v4
    v4.v2.FROZEN = bundle.pickle(P.API_BUNDLE_CTX_FILE.value)
    slim = bundle.pickle("cache/step3v8_v7slim.pkl")
    state0 = json.loads(bundle.path(f"cache/step3v9_state{a.fold}.json").read_text(encoding="utf-8"))
    m2_all, m3_all = bundle.pickle(f"cache/{V2_FILE}"), bundle.pickle(f"cache/{V3_FILE}")
    m5 = bundle.pickle(f"cache/{F_FILE}")
    r0 = slim[("C", "cv5", a.fold)]
    maxiter = a.maxiter or P.V4_MAXITER_FOLD.value
    t0 = time.time()
    qc, T9, o, ex, ctx = setup(only)
    del o
    gc.collect()
    ex["fold"] = ex["match_id"].map({int(m): int(k) for m, k in bundle.folds.items()})
    if ex["fold"].isna().any():
        raise SystemExit("matches without a v1.0 fold in the bundle")
    contest = qc.v7.load_contest_or_build(only)
    fin, vin = f_inputs(only), v_inputs(only)
    for name, d in (("f", fin), ("V", vin)):
        ref = pd.Series(d["match"]).map({int(m): int(k) for m, k in bundle.folds.items()}).to_numpy()
        if not np.array_equal(ref, d["fold"]):
            raise SystemExit(f"the {name} training data folds differ from the bundle's")
    train = np.sort(ex.loc[ex["fold"] != a.fold, "match_id"].unique())
    log(f"setup {time.time() - t0:.0f} s, passes {len(ex)}, fold {a.fold}: {len(train)} training matches; "
        f"peak RSS {peak_gb():.2f} GB")
    for b in reps:
        d = a.out / f"f{a.fold}" / f"b{b}"
        if (d / "rec.json").exists():
            continue
        d.mkdir(parents=True, exist_ok=True)
        mult = B.multiset(train, P.WW3_SEED.value, a.fold, b)
        rec, s7 = fit_c7(qc, ex, ctx, contest, r0, a.fold, mult, maxiter)
        st, s9 = fit_v9(qc, T9, ex, ctx, rec, np.asarray(state0["theta"]["main"], float), mult)
        rf, sf = fit_f(fin, a.fold, mult)
        r2, r3, vgap, sv = fit_v(vin, a.fold, mult, m2_all[a.fold], m3_all[a.fold])
        write_atomic(d / "step3v8_v7slim.pkl", pickle.dumps({**slim, ("C", "cv5", a.fold): rec}))
        write_atomic(d / f"step3v9_state{a.fold}.json", json.dumps(st).encode())
        write_atomic(d / F_FILE, pickle.dumps(dict(m5, folds={**m5["folds"], a.fold: rf})))
        write_atomic(d / V2_FILE, pickle.dumps({**m2_all, a.fold: r2}))
        write_atomic(d / V3_FILE, pickle.dumps({**m3_all, a.fold: r3}))
        info = dict(fold=a.fold, b=b, mult={str(k): v for k, v in mult.items()}, c7_s=s7, v9_s=s9, f_s=sf, v_s=sv,
                    maxiter=maxiter, peak_gb=peak_gb(), only=None if only is None else only.tolist(),
                    par_gap_v10=B.max_rel_gap(rec["par"], r0["par"]),
                    f_gap_v10=f_gap(rf, m5["folds"][a.fold], m5["chosen"]), f_converged=rf["converged"],
                    v2_pred_gap_v10=vgap["v2"], v3_pred_gap_v10=vgap["v3"], identity_tol=P.WW3_IDENTITY_TOL.value)
        info["identity_ok"] = (bool(info["par_gap_v10"] <= P.WW3_IDENTITY_TOL.value and info["f_gap_v10"] == 0
                                    and vgap["v2"] == 0 and vgap["v3"] == 0) if b == 0 else None)
        write_atomic(d / "rec.json", json.dumps(info, indent=1).encode())
        log(f"fold {a.fold} b {b}: C7 {s7:.0f} s, v9 {s9:.0f} s, f {sf:.0f} s, V {sv:.0f} s, max rel |d par| vs v1.0 "
            f"{info['par_gap_v10']:.4f}, f {info['f_gap_v10']:.4f}, V2 / V3 max |d pred| {vgap['v2']:.4f} / "
            f"{vgap['v3']:.4f}, peak RSS {peak_gb():.2f} GB")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["refit", "maps"], default="refit")
    ap.add_argument("--bundle", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--fold", type=int)
    ap.add_argument("--reps", required=True)
    ap.add_argument("--only", default="")
    ap.add_argument("--maxiter", type=int, default=0)
    ap.add_argument("--dest", type=Path, help="stage maps: root of the per-replicate dest folders (b<b>/dest)")
    a = ap.parse_args()
    if a.stage == "maps" and a.dest is None:
        raise SystemExit("--stage maps needs --dest")
    {"refit": stage_refit, "maps": stage_maps}[a.stage](a)


if __name__ == "__main__":
    main()
