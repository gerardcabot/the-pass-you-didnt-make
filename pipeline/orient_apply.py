"""Apply the orientation model to the passer at the contact frame of every step 5 pass (20 matches) and run e1-e3
(outputs/orient.md 0.4). Usage: python pipeline/orient_apply.py --stage predict | eval"""
import _paths  # noqa: F401  (sys.path: pipeline/, pipeline/lib/, src/)
import argparse
import pickle
import time

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression

import orient_common as C
from orient_common import P, wrap
from orient_model import MODEL_PKL, MIDS, predict

OUT = C.OUTPUT_DIR
CACHE_PQ = C.CACHE / "orient_passer_contact.parquet"
LOG = []


def log(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); LOG.append(s)


def predict_passers(M: dict, ps: pd.DataFrame) -> pd.DataFrame:
    """Facing (face_n), R, kappa and the spread inputs of the passer at the contact frame of every pass of ps
    (match_id, event_id, passer_id, frame, passer_x, passer_y, attack_sign) with the orientation model M."""
    kmax = int(round(max(P.ORIENT_W_GRID.value) * C.FPS)) + 3
    outs = []
    for mid, g in ps.groupby("match_id"):
        t0 = time.perf_counter()
        need = set(int(f - k) for f in g.frame for k in range(kmax + 1))
        D = C.dense_tracking(int(mid), need)
        ok = g.passer_id.isin(D["pidx"]).to_numpy()
        gg = g[ok].copy()
        fi = gg.frame.to_numpy(int); pj = np.array([D["pidx"][p] for p in gg.passer_id])
        F = C.features(D, fi, pj, P.ORIENT_W_GRID.value)
        G = pd.DataFrame(F)
        gg["face_n"], gg["R"] = predict(M, G)
        gg["kappa"] = C.von_mises_kappa(gg.R.to_numpy())
        gg["spd"] = G.spd.to_numpy(); gg["bdist"] = G.bdist.to_numpy(); gg["s_chk"] = G.s.to_numpy()
        gg["passer_det"] = D["DET"][fi, pj]
        gg["role"] = G.role.to_numpy(); gg["poss"] = G.poss.to_numpy()
        outs.append(gg)
        log(f"{mid}: {len(gg)} passes predicted ({(~ok).sum()} passer not in roster), {time.perf_counter() - t0:.0f} s; "
            f"attack sign agrees with step 1c {np.mean(gg.s_chk == gg.attack_sign):.3f}")
        del D
    return pd.concat(outs, ignore_index=True)


def stage_predict():
    M = pickle.load(open(MODEL_PKL, "rb"))
    ps = pd.read_parquet(C.CACHE / "step5v5_pass_outputs.parquet", columns=["match_id", "event_id", "passer_id", "frame", "fold"])
    pc = pd.read_parquet(C.CACHE / "step1c_passes.parquet", columns=["match_id", "event_id", "passer_x", "passer_y", "attack_sign"])
    ps = ps.merge(pc, on=["match_id", "event_id"], how="left", validate="one_to_one")
    R = predict_passers(M, ps)
    # pose facing where available (passer at contact, pose matches)
    gt = pd.concat([pd.read_parquet(C.DER / f"orient_oof_{m}.parquet", columns=["match_id", "frame", "player_id", "torso_n", "pred_lomo", "R_lomo"]) for m in MIDS])
    R = R.merge(gt.rename(columns={"player_id": "passer_id", "torso_n": "face_pose_n"}), on=["match_id", "frame", "passer_id"], how="left")
    R["face_raw"] = wrap(R.face_n + np.where(R.attack_sign < 0, np.pi, 0.0))
    R.drop(columns=["s_chk"]).to_parquet(CACHE_PQ, index=False)
    m = R.face_pose_n.notna()
    log(f"cache rows {len(R)}; with pose facing {m.sum()}; in-sample (final model) |err| median "
        f"{np.degrees(np.abs(wrap(R.face_n[m] - R.face_pose_n[m]))).median():.1f} vs LOMO {np.degrees(np.abs(wrap(R.pred_lomo[m] - R.face_pose_n[m]))).median():.1f} deg")


def wilson(k, n, z=1.959964):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


def oof_logit(X, y, folds):
    pr = np.full(len(y), np.nan); coefs = []
    for k in np.unique(folds):
        tr, te = folds != k, folds == k
        m = LogisticRegression(C=1e6, max_iter=1000).fit(X[tr], y[tr])
        pr[te] = m.predict_proba(X[te])[:, 1]; coefs.append(np.r_[m.intercept_, m.coef_.ravel()])
    return pr, np.array(coefs)


def ll(y, p):
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def stage_eval():
    import step5_feasibility as SF
    R = pd.read_parquet(CACHE_PQ)
    op = pd.read_parquet(C.CACHE / "step5v5_option_outputs.parquet", columns=["match_id", "event_id", "player_id", "x", "y", "is_receiver", "is_option", "p"])
    fv = pd.read_parquet(C.CACHE / "step5v5_final_option_values.parquet", columns=["match_id", "event_id", "player_id", "P_exec"])
    op = op.merge(fv, on=["match_id", "event_id", "player_id"], how="left", validate="one_to_one")
    op = op.merge(R[["match_id", "event_id", "passer_id", "fold", "passer_x", "passer_y", "face_n", "R", "kappa", "face_pose_n", "spd"]], on=["match_id", "event_id"], how="inner")
    op["dir_n"] = np.arctan2(op.y - op.passer_y, op.x - op.passer_x)
    op["theta"] = wrap(op.dir_n - op.face_n); op["theta_pose"] = wrap(op.dir_n - op.face_pose_n)
    op["xcos"] = 1 - np.cos(op.theta); op["xcosR"] = op.xcos * op.R
    ch = op[op.is_receiver.astype(bool)].copy()
    ps = pd.read_parquet(C.CACHE / "step5v5_pass_outputs.parquet", columns=["match_id", "event_id", "succ", "p_chosen", "fold"])
    ch = ch.merge(ps[["match_id", "event_id", "succ", "p_chosen"]], on=["match_id", "event_id"], how="left")
    lab, imm = SF.imm_label()
    imm["event_id"] = imm["event_id"].astype(ch["event_id"].dtype)
    ch["yfail"] = pd.MultiIndex.from_frame(ch[["match_id", "event_id"]]).isin(pd.MultiIndex.from_frame(imm)).astype(int)
    log(f"label: t* {lab['t_star']:.3f} s, immediate {lab['n_imm']}; chosen options with facing {len(ch)}, failures {ch.yfail.sum()}")
    # sanity: theta on chosen options with pose truth
    m = ch.theta_pose.notna()
    log(f"pose matches: chosen-option |theta| pose median {np.degrees(np.abs(ch.theta_pose[m])).median():.1f}, "
        f"predicted median {np.degrees(np.abs(ch.theta[m])).median():.1f}; |theta_pred - theta_pose| median "
        f"{np.degrees(np.abs(wrap(ch.theta[m] - ch.theta_pose[m]))).median():.1f} deg (n {m.sum()})")
    # ---------------- e1
    rows = []
    rng = np.random.default_rng(P.ORIENT_SEED.value)
    fo = ch.fold.to_numpy(); mt = ch.match_id.to_numpy(); um = np.unique(mt); midx = {u: np.flatnonzero(mt == u) for u in um}
    draws = [np.concatenate([midx[u] for u in rng.choice(um, len(um))]) for _ in range(P.ORIENT_BOOT_B.value)]
    E1 = {}
    for target, ycol, base in (("immediate failure", "yfail", "P_exec"), ("completion", "succ", "p_chosen")):
        d = ch[np.isfinite(ch[base]) & ch[ycol].notna()]
        y = d[ycol].to_numpy(float)
        if target == "immediate failure":
            z = logit(np.clip(1 - d[base].to_numpy(float), 1e-9, 1 - 1e-9))  # logit P(fail)
        else:
            z = logit(np.clip(d[base].to_numpy(float), 1e-9, 1 - 1e-9))
        keep = d.index.to_numpy()
        pos = np.searchsorted(ch.index.to_numpy(), keep)
        f_ = fo[pos]
        p0, c0 = oof_logit(z[:, None], y, f_)
        for nm, X in (("+ (1-cos theta)", np.column_stack([z, d.xcos])), ("+ (1-cos theta) + (1-cos theta)*R", np.column_stack([z, d.xcos, d.xcosR]))):
            p1, c1 = oof_logit(X, y, f_)
            g = ll(y, p0) - ll(y, p1)
            gl = np.full(len(ch), np.nan); gl[pos] = g
            bs = [np.nanmean(gl[ii]) for ii in draws]
            rows.append(dict(target=target, model=nm, n=len(y), events=int(y.sum()) if target != "completion" else int((1 - y).sum()),
                             ll_base=ll(y, p0).mean(), ll_with=ll(y, p1).mean(), gain=g.mean(), lo=np.nanpercentile(bs, 2.5),
                             hi=np.nanpercentile(bs, 97.5), coef_xcos_mean=c1[:, 2].mean(), coef_xcos_min=c1[:, 2].min(), coef_xcos_max=c1[:, 2].max()))
            if nm == "+ (1-cos theta)":
                E1[target] = (d, z, y, f_)
    T1 = pd.DataFrame(rows); T1["beyond_geometry"] = T1.lo > 0
    T1.round(6).to_csv(OUT / "orient_e1.csv", index=False); log("e1:\n" + T1.round(5).to_string(index=False))
    # ---------------- e3
    rows = []
    for src, th in (("predicted", ch.theta), ("pose (2 matches)", ch.theta_pose)):
        a = np.degrees(np.abs(th))
        for lab_, msk in (("|theta| <= 90", a <= 90), ("|theta| > 90", a > 90), ("|theta| > 135", a > 135)):
            mm = msk & a.notna()
            n = int(mm.sum()); ks = int(ch.succ[mm].sum()); kf = int(ch.yfail[mm].sum())
            rows.append(dict(source=src, bin=lab_, n=n, share=n / max(int(a.notna().sum()), 1), succ_rate=ks / n if n else np.nan,
                             succ_lo=wilson(ks, n)[0], succ_hi=wilson(ks, n)[1], imm_fail_rate=kf / n if n else np.nan,
                             imm_lo=wilson(kf, n)[0], imm_hi=wilson(kf, n)[1], n_imm=kf))
    T3 = pd.DataFrame(rows); T3.round(4).to_csv(OUT / "orient_e3.csv", index=False); log("e3:\n" + T3.round(4).to_string(index=False))
    # ---------------- e2
    d, z, y, f_ = E1["immediate failure"]
    cf = {}
    for k in np.unique(f_):
        tr = f_ != k
        cf[k] = LogisticRegression(C=1e6, max_iter=1000).fit(np.column_stack([z, d.xcos])[tr], y[tr])
    v2 = pd.read_csv(OUT / "step5_v2_review_cases.csv"); v3 = pd.read_csv(OUT / "step5_v3_review_cases.csv")
    rc = pd.read_csv(OUT / "step5_v5_case_recheck.csv")
    rows = []
    jersey = {}
    for spec, df_, cases in (("v2", v2, [8, 10, 12, 13, 14]), ("v3", v3, [3, 5, 8, 9, 13])):
        for cs in cases:
            r = df_[df_.case.astype(str) == str(cs)].iloc[0]; mid = int(r.match_id)
            if mid not in jersey:
                mj = C.load_match(mid); jersey[mid] = {(p["team_id"], p["number"]): p["id"] for p in mj["players"]} | {("id", p["id"]): p["number"] for p in mj["players"]} | {("team", p["id"]): p["team_id"] for p in mj["players"]}
            rr = rc[(rc["set"] == spec) & (rc.case == cs)]
            if spec == "v2":
                flagged = jersey[mid].get((jersey[mid][("team", int(r.passer_id))], int(rr["flagged #"].iloc[0]))) if len(rr) and pd.notna(rr["flagged #"].iloc[0]) else None
            else:
                flagged = int(r.best_player_ii2)
            v5b = jersey[mid].get((jersey[mid][("team", int(r.passer_id))], int(rr["v5 best #"].iloc[0]))) if len(rr) else None
            for role, pid in (("flagged", flagged), ("chosen", int(r.chosen_player)), ("v5 best", v5b)):
                o = op[(op.match_id == mid) & (op.event_id == r.event_id) & (op.player_id == pid)]
                if not len(o):
                    rows.append(dict(set=spec, case=cs, match_id=mid, event_id=r.event_id, option=role, player_id=pid, note="option not found")); continue
                o = o.iloc[0]
                zf = logit(np.clip(1 - o.P_exec, 1e-9, 1 - 1e-9))
                m_ = cf[int(o.fold)]
                pf_ = m_.predict_proba(np.array([[zf, o.xcos]]))[0, 1]
                rows.append(dict(set=spec, case=cs, match_id=mid, event_id=r.event_id, option=role, player_id=pid, jersey=jersey[mid].get(("id", pid)),
                                 facing_pred_deg=np.degrees(o.face_n), R=o.R, kappa=o.kappa, facing_pose_deg=np.degrees(o.face_pose_n) if pd.notna(o.face_pose_n) else np.nan,
                                 pass_dir_deg=np.degrees(o.dir_n), theta_pred_deg=np.degrees(o.theta), theta_pose_deg=np.degrees(o.theta_pose) if pd.notna(o.theta_pose) else np.nan,
                                 passer_speed=o.spd, P_exec_v5=o.P_exec, P_exec_with_orient=1 - pf_))
    T2 = pd.DataFrame(rows); T2.round(4).to_csv(OUT / "orient_e2_cases.csv", index=False); log("e2:\n" + T2.round(3).to_string(index=False))
    # distribution of theta over all options vs chosen (descriptive)
    a_all = np.degrees(np.abs(op.theta[op.is_option.astype(bool)])); a_ch = np.degrees(np.abs(ch.theta))
    D = pd.DataFrame([dict(set=s_, n=len(a), share_gt90=(a > 90).mean(), share_gt135=(a > 135).mean(), median=a.median()) for s_, a in (("all options", a_all), ("chosen", a_ch))])
    D.round(4).to_csv(OUT / "orient_theta_dist.csv", index=False); log("theta distribution:\n" + D.round(3).to_string(index=False))


def add_spread(R: pd.DataFrame, S: dict) -> pd.DataFrame:
    """sp_* spread parameters, spread_model and A_pred of every passer row of R (predict_passers columns) with the
    spread model S; rows with a non-finite spread input get NaN."""
    import orient_model as OM
    mod = S["model"]
    X = OM.spread_X(R.R, R.spd, R.bdist, R.role, R.poss)
    fin = np.isfinite(X).all(1); log(f"spread model {mod}; passes with non-finite spread inputs: {(~fin).sum()} (left NaN)")
    pr = OM.spread_params(mod, S["theta"], np.nan_to_num(X), R.R.to_numpy(float))
    for k, v in pr.items():
        R[f"sp_{k}"] = np.where(fin, v, np.nan)
    R["spread_model"] = mod; R["A_pred"] = np.where(fin, OM.a_pred(mod, pr), np.nan)
    return R


def stage_spread():
    """orient.md 2.3: re-predict (adds role, poss; old columns unchanged), apply the chosen heavier-tailed spread."""
    import orient_model as OM
    old = pd.read_parquet(CACHE_PQ) if CACHE_PQ.exists() else None
    stage_predict()
    R = pd.read_parquet(CACHE_PQ)
    if old is not None:
        chk = old.merge(R, on=["match_id", "event_id"], suffixes=("_o", ""))
        log(f"re-predict check: max |face_n diff| {np.abs(wrap(chk.face_n - chk.face_n_o)).max():.2e}, max |R diff| {np.abs(chk.R - chk.R_o).max():.2e}")
    S = pickle.load(open(OM.SPREAD_PKL, "rb")); mod = S["model"]
    R = add_spread(R, S)
    R.to_parquet(CACHE_PQ, index=False)
    log(f"A_pred passers: median {np.nanmedian(R.A_pred):.3f}, p10 {np.nanpercentile(R.A_pred, 10):.3f}; old R-hat median {R.R.median():.3f}")
    op = pd.read_parquet(C.CACHE / "step5v5_option_outputs.parquet", columns=["match_id", "event_id", "player_id", "x", "y", "is_option", "is_receiver"])
    spc = [c for c in R.columns if c.startswith("sp_")]
    op = op.merge(R[["match_id", "event_id", "passer_x", "passer_y", "face_n", "face_pose_n", "A_pred"] + spc], on=["match_id", "event_id"], how="inner")
    th = wrap(np.arctan2(op.y - op.passer_y, op.x - op.passer_x) - op.face_n).to_numpy(float)
    pro = {c[3:]: op[c].to_numpy(float) for c in spc}
    op["theta_hat"] = th; op["Ecos"] = np.cos(th) * op.A_pred; op["absSinA"] = np.abs(np.sin(th)) * op.A_pred
    for t in P.ORIENT_BEHIND_DEG.value:
        op[f"p_behind_{int(t)}"] = OM.p_behind(mod, pro, th, np.radians(t))
    op["theta_pose"] = wrap(np.arctan2(op.y - op.passer_y, op.x - op.passer_x) - op.face_pose_n)
    keep = ["match_id", "event_id", "player_id", "is_option", "is_receiver", "theta_hat", "Ecos", "absSinA", "p_behind_90", "p_behind_135", "theta_pose"]
    op[keep].to_parquet(C.CACHE / "orient_option_behind.parquet", index=False)
    rows = []
    for sn, m in (("all options", op.is_option.astype(bool)), ("chosen", op.is_receiver.astype(bool))):
        for t in P.ORIENT_BEHIND_DEG.value:
            a = np.degrees(np.abs(op.theta_hat[m])); mp = m & op.theta_pose.notna()
            rows.append(dict(set=sn, t=t, n=int(m.sum()), mean_p_behind=op[f"p_behind_{int(t)}"][m].mean(), share_hard_pred=(a > t).mean(),
                             n_pose=int(mp.sum()), mean_p_behind_pose_rows=op[f"p_behind_{int(t)}"][mp].mean(),
                             share_pose=(np.degrees(np.abs(op.theta_pose[mp])) > t).mean()))
    T = pd.DataFrame(rows); T.round(4).to_csv(OUT / "orient_behind_summary.csv", index=False); log("behind summary:\n" + T.round(4).to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--stage", required=True)
    st = ap.parse_args().stage
    t0 = time.perf_counter()
    {"predict": stage_predict, "eval": stage_eval, "spread": stage_spread}[st]()
    log(f"stage {st} runtime {time.perf_counter() - t0:.0f} s")
    (OUT / f"orient_apply_{st}.log").write_text("\n".join(LOG), encoding="utf-8")
