"""Match-bootstrap refits of the v1.0 fold models (design_lcb.md section 3, GATE_when_where_v3.md section 2).

    python pipeline/boot_refit.py --bundle <model_bundle> --out <folder> --fold 4 --reps 0,3,6 [--only m1,m2] [--maxiter N]

Run with OUTPUT_DIR / CACHE_DIR / OPENDATA_DIR / POSE_DERIVED_DIR on a CLONE of the run folder (cp -cR): the setup
writes run-level files. Per replicate b of fold k (lib/boot.py): the training matches of k drawn with replacement; the
C7 physics + layer refitted from the v1.0 fold parameters (pass likelihood weighted by the multiplicity, quantile /
direction / prior / contest / Platt inputs repeated); then the v9 main layer refitted on the new C7 record with the same
weights. Ball physics, playability tables and scalers stay the run's (v2.FROZEN from the bundle). Output per replicate:
<out>/f<k>/b<b>/step3v8_v7slim.pkl (the bundle's slim records with the fold record replaced), step3v9_state<k>.json,
rec.json (timing, peak RSS, identity gap); a replicate whose rec.json exists is skipped. Replicate 0 is the identity.
--only restricts the data to these matches (development smoke on burned matches only).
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

import boot as B
from analytics_cup import newmatch as N
from analytics_cup import params as P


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


def write_atomic(path: Path, data: bytes) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(data)
    tmp.replace(path)


def replicate_bundle(base: Path, rep: Path, dst: Path, fold: int) -> Path:
    """A model bundle for scoring with replicate `rep`: a clonefile copy of `base` with the slim records and the v9
    state of `fold` replaced."""
    if dst.exists():
        shutil.rmtree(dst)
    subprocess.run(["cp", "-cR", str(base), str(dst)], check=True)
    for name in ("step3v8_v7slim.pkl", f"step3v9_state{fold}.json"):
        shutil.copy2(rep / name, dst / "cache" / name)
    return dst


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--reps", required=True)
    ap.add_argument("--only", default="")
    ap.add_argument("--maxiter", type=int, default=0)
    a = ap.parse_args()
    reps = [int(x) for x in a.reps.split(",") if x != ""]
    only = np.array([int(x) for x in a.only.split(",") if x], np.int64) if a.only else None
    if only is not None and set(only.tolist()) & set(P.WW3_VALIDATION.value):
        raise SystemExit("--only is for development on burned matches: it names validation matches")
    bundle = N.load_bundle(a.bundle, verify=False)
    import step3v4_pass_success as v4
    v4.v2.FROZEN = bundle.pickle(P.API_BUNDLE_CTX_FILE.value)
    slim = bundle.pickle("cache/step3v8_v7slim.pkl")
    state0 = json.loads(bundle.path(f"cache/step3v9_state{a.fold}.json").read_text(encoding="utf-8"))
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
        write_atomic(d / "step3v8_v7slim.pkl", pickle.dumps({**slim, ("C", "cv5", a.fold): rec}))
        write_atomic(d / f"step3v9_state{a.fold}.json", json.dumps(st).encode())
        info = dict(fold=a.fold, b=b, mult={str(k): v for k, v in mult.items()}, c7_s=s7, v9_s=s9, maxiter=maxiter,
                    peak_gb=peak_gb(), only=None if only is None else only.tolist(),
                    par_gap_v10=B.max_rel_gap(rec["par"], r0["par"]),
                    identity_tol=P.WW3_IDENTITY_TOL.value)
        info["identity_ok"] = bool(info["par_gap_v10"] <= P.WW3_IDENTITY_TOL.value) if b == 0 else None
        write_atomic(d / "rec.json", json.dumps(info, indent=1).encode())
        log(f"fold {a.fold} b {b}: C7 {s7:.0f} s, v9 {s9:.0f} s, max rel |d par| vs v1.0 {info['par_gap_v10']:.4f}, "
            f"peak RSS {peak_gb():.2f} GB")


if __name__ == "__main__":
    main()
