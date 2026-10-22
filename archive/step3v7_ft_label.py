"""Step 3 v7: tracking first-touch label and its consistency with the pass outcome (no model fitting).

Pre-registered criteria and method: outputs/step3v7_ft_label.md section 0.

Stages:
  build : per match, tracking_arrays -> ball-player closest approaches per frame segment after the contact frame
          (candidates within R_STORE) and a per-frame ball table; cached to outputs/cache/step3v7_ft_{cand,frames}.parquet
  label : learn the constants (match-bootstrap CIs), build the label, confusion tables, inconsistency rates with CIs,
          sensitivity, disagreeing cases -> outputs/step3v7_ft_label_*.csv

Usage: python archive/step3v7_ft_label.py --stage build|label|all
"""
import _paths  # noqa: F401  (sys.path: pipeline/, pipeline/lib/, src/)
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.analytics_cup.loaders import load_match  # noqa: E402
from src.analytics_cup.tracking import tracking_arrays  # noqa: E402

CC = ROOT / "outputs" / "cache"
OUT = ROOT / "outputs"
KEY = ["match_id", "event_id"]
# ---- declared constants (categories as in params.py)
R_STORE = 5.0          # NUMERIC: storage radius of candidates (m); asserted >= every R0 used
Q_REACH = 0.95         # REGLA: reach quantile (as V3_REACH_QUANTILE)
Q_PLAY = 0.99          # REGLA: highest measured contact height
Q_H = 0.99             # REGLA: horizon quantile of n1_lag
ALPHA_IMP = 0.05       # REGLA: Rayleigh tail of the impulse norm
Z95 = 1.96             # REGLA
TIE_M = 0.083          # LEARNED in step1c_contact_tol (1.96 * sqrt 2 * sigma_D, sigma_D = 0.030 m)
B_BOOT = 1000          # NUMERIC
REL_ALL = True         # REGLA (v2 deviation, see md section M): release rule applies to every player
SEED = 7
DIST_BANDS = [0, 10, 20, 30, np.inf]  # TABLE_ONLY


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def passes():
    pdg = pd.read_parquet(CC / "step3v6_pass_diag.parquet", columns=KEY + ["succ", "traj_obs", "dist", "fold"])
    p1 = pd.read_parquet(CC / "step1c_passes.parquet",
                         columns=KEY + ["frame", "period", "player_id", "team_id", "receiver_detected", "contact_dmin",
                                        "contact_ok", "passer_detected", "ball_detected"])
    nx = pd.read_parquet(CC / "step3v5_next_possession.parquet",
                         columns=KEY + ["n1_same_team", "n1_lag", "n1_frame", "n1_header", "n1_player", "n1_start"])
    for t in (p1, nx):
        t["event_id"] = t["event_id"].astype(pdg["event_id"].dtype)
    b = pdg.merge(p1, on=KEY, how="left").merge(nx, on=KEY, how="left")
    assert len(b) == len(pdg), "duplicate keys"
    b = b.reset_index(drop=True)
    b["pidx"] = np.arange(len(b))
    return b


# ============================================================================== bootstrap helpers
def boot_weights(mids):
    u = np.unique(mids)
    rng = np.random.default_rng(SEED)
    W = rng.multinomial(len(u), np.full(len(u), 1 / len(u)), size=B_BOOT).astype(float)
    return u, W


def wquant(vals, mids, q, u, W):
    """point quantile and match-bootstrap percentile CI of the q-quantile."""
    ok = np.isfinite(vals)
    vals, mids = vals[ok], mids[ok]
    o = np.argsort(vals)
    v, mi = vals[o], np.searchsorted(u, mids[o])
    est = float(np.quantile(vals, q))
    bs = []
    for w in W:
        cw = np.cumsum(w[mi])
        bs.append(v[min(np.searchsorted(cw, q * cw[-1]), len(v) - 1)])
    return est, float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def rate_ci(num, den, mids, u, W):
    mi = np.searchsorted(u, mids)
    n_m = np.bincount(mi, weights=num.astype(float), minlength=len(u))
    d_m = np.bincount(mi, weights=den.astype(float), minlength=len(u))
    r = W @ n_m / np.maximum(W @ d_m, 1e-12)
    return float(num.sum() / max(den.sum(), 1)), float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))


# ============================================================================== build
def stage_build():
    t0 = time.time()
    b = passes()
    u, W = boot_weights(b["match_id"].to_numpy())
    H, H_lo, H_hi = wquant(b["n1_lag"].to_numpy(float), b["match_id"].to_numpy(), Q_H, u, W)
    H_store = int(np.ceil(H_hi)) + 2
    log("H (frames) =", H, [H_lo, H_hi], "store", H_store)
    cand, frs = [], []
    for m, grp in b.groupby("match_id"):
        ta = tracking_arrays(int(m))
        mt = load_match(int(m))
        hl, hw = mt["pitch_length"] / 2, mt["pitch_width"] / 2
        F = len(ta.frame)
        per = np.nan_to_num(ta.period, nan=-1)
        for r in grp.itertuples():
            c = int(r.frame)
            lo, hi = c - 1, min(c + H_store + 2, F - 1)
            idx = np.arange(lo, hi + 1)
            same = per[idx] == per[c]
            if not same.all():
                idx = idx[:np.argmin(same)]
            n = len(idx)
            if n < 5:
                continue
            bb = ta.ball[idx]
            xy = ta.xy[idx].astype(float)
            det = ta.detected[idx]
            bd = ta.ball_detected[idx]
            rel = xy - bb[:, None, :2]
            dist = np.hypot(rel[..., 0], rel[..., 1])
            d2 = np.full((n, 2), np.nan)
            d2[1:-1] = bb[2:, :2] - 2 * bb[1:-1, :2] + bb[:-2, :2]
            bd3 = np.zeros(n, bool)
            bd3[1:-1] = bd[2:] & bd[1:-1] & bd[:-2]
            imp_n = np.hypot(d2[:, 0], d2[:, 1])
            pcol = np.flatnonzero(ta.player_ids == r.player_id)
            pcol = int(pcol[0]) if len(pcol) else -1
            with np.errstate(all="ignore"):
                mind = np.where(np.isnan(dist).all(1), np.nan, np.nanmin(np.where(np.isnan(dist), np.inf, dist), 1))
            ii = np.arange(1, n)
            frs.append(np.column_stack([
                np.full(len(ii), r.pidx), ii - 1, bd[ii], np.maximum(np.abs(bb[ii, 0]) - hl, np.abs(bb[ii, 1]) - hw),
                bb[ii, 2], np.where(bd3[ii], d2[ii, 0], np.nan), np.where(bd3[ii], d2[ii, 1], np.nan), mind[ii],
                dist[ii, pcol] if pcol >= 0 else np.full(len(ii), np.nan)]).astype(np.float32))
            i = np.arange(2, n - 2)
            if len(i) == 0:
                continue
            d0, d1 = rel[i], rel[i + 1]
            dd = d1 - d0
            den = (dd ** 2).sum(-1)
            with np.errstate(all="ignore"):
                s = np.where(den > 0, np.clip(-(d0 * dd).sum(-1) / den, 0, 1), 0.0)
            dm = np.hypot(d0[..., 0] + s * dd[..., 0], d0[..., 1] + s * dd[..., 1])
            z = bb[i, 2][:, None] + s * (bb[i + 1, 2] - bb[i, 2])[:, None]
            imp = np.fmax(imp_n[i], imp_n[i + 1])
            a, j = np.nonzero(dm <= R_STORE)
            if len(a) == 0:
                continue
            cand.append(pd.DataFrame({
                "pidx": r.pidx, "k": (i[a] - 1).astype(np.int16), "player_id": ta.player_ids[j],
                "team_id": ta.team_ids[j], "is_passer": j == pcol, "dmin": dm[a, j].astype(np.float32),
                "s": s[a, j].astype(np.float32), "z": z[a, j].astype(np.float32), "imp": imp[a].astype(np.float32),
                "ball_det": bd[i[a]] & bd[i[a] + 1], "pl_det": det[i[a], j] & det[i[a] + 1, j]}))
        del ta
        log("match", m, "passes", len(grp), f"{time.time() - t0:.0f}s")
    pd.concat(cand, ignore_index=True).to_parquet(CC / "step3v7_ft_cand.parquet")
    fr = pd.DataFrame(np.concatenate(frs), columns=["pidx", "k", "bdet", "excess", "z", "d2x", "d2y", "mind",
                                                    "passer_d"])
    fr["pidx"] = fr["pidx"].astype(np.int32)
    fr["k"] = fr["k"].astype(np.int16)
    fr.to_parquet(CC / "step3v7_ft_frames.parquet")
    log("build done", f"{time.time() - t0:.0f}s", "frames", len(fr))


# ============================================================================== constants
def learn_constants(b, cand, fr):
    mids = b["match_id"].to_numpy()
    u, W = boot_weights(mids)
    mid_of = b["match_id"].to_numpy()
    rows = []
    # R0: passer-ball distance at the kick
    sel = b["contact_ok"].fillna(False).astype(bool) & b["passer_detected"].fillna(False).astype(bool) & \
        b["ball_detected"].fillna(False).astype(bool)
    R0 = wquant(b.loc[sel, "contact_dmin"].to_numpy(float), mids[sel], Q_REACH, u, W)
    rows.append(("R0", *R0, int(sel.sum()), f"Q{Q_REACH} passer-ball distance at the kick (contact_ok, detected)"))
    # cross-check: events next-possession player, min closest approach over the horizon (detected)
    c2 = cand.merge(b[["pidx", "n1_player"]], on="pidx")
    c2 = c2[(c2["player_id"] == c2["n1_player"]) & c2["pl_det"] & c2["ball_det"] & (c2["k"] >= 1)]
    mrec = c2.groupby("pidx")["dmin"].min()
    R0r = wquant(mrec.to_numpy(float), mid_of[mrec.index.to_numpy()], Q_REACH, u, W)
    rows.append(("R0_rec", *R0r, len(mrec), f"Q{Q_REACH} min closest approach of the events n1 player "
                                            "(detected; <= R_STORE only)"))
    # impulse noise on free-flight frames
    ff = fr[(fr["mind"] > R_STORE) & fr["d2x"].notna() & (fr["k"] >= 1)]
    vals = np.concatenate([ff["d2x"].to_numpy(float), ff["d2y"].to_numpy(float)])
    vm = np.concatenate([mid_of[ff["pidx"].to_numpy()]] * 2)
    med = np.median(vals)
    mad = wquant(np.abs(vals - med), vm, 0.5, u, W)
    s_est = tuple(1.4826 * x for x in mad)
    fac = np.sqrt(-2 * np.log(ALPHA_IMP))
    rows.append(("s_d2", *s_est, len(vals), "robust sd per coordinate of the ball second difference, free flight "
                                           "(m/frame^2)"))
    rows.append(("T_imp_rayleigh", *(x * fac for x in s_est), len(vals), f"s * sqrt(-2 ln {ALPHA_IMP}) (v1 rule)"))
    # v2 rule: Youden threshold between free-flight and reception impulses (same statistic: max over 2 frames)
    f1 = fr[(fr["k"] >= 1)].sort_values(["pidx", "k"])
    nrm = np.hypot(f1["d2x"].to_numpy(float), f1["d2y"].to_numpy(float))
    free = (f1["mind"].to_numpy() > R_STORE) & np.isfinite(nrm)
    same = np.r_[f1["pidx"].to_numpy()[1:] == f1["pidx"].to_numpy()[:-1], False]
    nx_ = np.r_[nrm[1:], np.nan]
    okp = free & same & np.r_[free[1:], False]
    ff_imp, ff_m = np.fmax(nrm, nx_)[okp], mid_of[f1["pidx"].to_numpy()[okp]]
    c3 = cand.merge(b[["pidx", "n1_player", "n1_frame", "frame"]], on="pidx")
    c3 = c3[(c3["player_id"] == c3["n1_player"]) & c3["pl_det"] & c3["ball_det"] & (c3["k"] >= 1)
            & (c3["k"] <= c3["n1_frame"] - c3["frame"]) & c3["imp"].notna()]
    rec = c3.sort_values(["pidx", "dmin"]).groupby("pidx").head(1)
    rc_imp, rc_m = rec["imp"].to_numpy(float), mid_of[rec["pidx"].to_numpy()]
    grid = np.quantile(np.r_[ff_imp, rc_imp], np.linspace(0.001, 0.999, 999))

    def youden(fi, fm, ri, rm, w=None):
        wf = np.ones(len(fi)) if w is None else w[np.searchsorted(u, fm)]
        wr = np.ones(len(ri)) if w is None else w[np.searchsorted(u, rm)]
        of, orr = np.argsort(fi), np.argsort(ri)
        Ff = np.cumsum(wf[of])[np.clip(np.searchsorted(fi[of], grid, side="right") - 1, 0, None)] / wf.sum()
        Fr = np.cumsum(wr[orr])[np.clip(np.searchsorted(ri[orr], grid, side="right") - 1, 0, None)] / wr.sum()
        j = Ff - Fr
        return grid[int(np.argmax(j))], float(j.max())
    ty, jy = youden(ff_imp, ff_m, rc_imp, rc_m)
    tb = [youden(ff_imp, ff_m, rc_imp, rc_m, w)[0] for w in W[:200]]
    rows.append(("T_imp", ty, float(np.percentile(tb, 2.5)), float(np.percentile(tb, 97.5)), len(rc_imp),
                 f"Youden threshold free-flight ({len(ff_imp)}) vs events-reception ({len(rc_imp)}) impulse; "
                 f"J = {jy:.3f}; CI from 200 match-bootstrap replicates"))
    rows.append(("frac_free_above_T", float((ff_imp >= ty).mean()), np.nan, np.nan, len(ff_imp), "diagnostic"))
    rows.append(("frac_rec_above_T", float((rc_imp >= ty).mean()), np.nan, np.nan, len(rc_imp), "diagnostic"))
    rows.append(("out_tol", *(Z95 * x / np.sqrt(6) for x in s_est), len(vals), "1.96 * s / sqrt 6 (m)"))
    # playable height: ball z at the events' header frames
    hb = b[b["n1_header"].fillna(False).astype(bool) & b["n1_frame"].notna()][["pidx", "n1_frame", "frame"]].copy()
    hb["k"] = (hb["n1_frame"] - hb["frame"]).astype(int)
    hz = hb.merge(fr[["pidx", "k", "z", "bdet"]], on=["pidx", "k"])
    hz = hz[hz["bdet"] > 0]
    zp = wquant(hz["z"].to_numpy(float), mid_of[hz["pidx"].to_numpy()], Q_PLAY, u, W)
    rows.append(("z_play", *zp, len(hz), f"Q{Q_PLAY} ball z at events header frames (ball detected)"))
    H = wquant(b["n1_lag"].to_numpy(float), mids, Q_H, u, W)
    rows.append(("H", *H, int(b["n1_lag"].notna().sum()), f"Q{Q_H} n1_lag (frames)"))
    rows.append(("tie", TIE_M, TIE_M, TIE_M, 0, "LEARNED step1c_contact_tol (fixed here)"))
    k = pd.DataFrame(rows, columns=["const", "est", "lo", "hi", "n", "definition"])
    assert k.loc[k.const.isin(["R0", "R0_rec"]), "hi"].max() <= R_STORE, "R_STORE too small"
    return k


# ============================================================================== label
def make_label(b, cand, fr, R0, Timp, zp, H, otol, tie, rel_all=REL_ALL):
    H = int(np.floor(H))
    f = fr[(fr["k"] >= 1) & (fr["k"] <= H)]
    kout = f[f["excess"] > otol].groupby("pidx")["k"].min()
    has_ball = f[f["excess"].notna()].groupby("pidx").size()
    rel_ = f[~(f["passer_d"] <= R0)].groupby("pidx")["k"].min()   # passer released (NaN passer distance = released)
    c = cand[(cand["k"] >= 1) & (cand["k"] <= H) & (cand["dmin"] <= R0)]
    c = c[~(c["z"] > zp) & ~(c["imp"] < Timp)]
    c = c.assign(kout=c["pidx"].map(kout).fillna(10 ** 6).to_numpy(), krel=c["pidx"].map(rel_).fillna(10 ** 6).to_numpy())
    if rel_all:   # v2: no attribution before the ball has left the passer's reach (kick impulse not separable)
        c = c[(c["k"] < c["kout"]) & (c["k"] >= c["krel"])]
    else:
        c = c[(c["k"] < c["kout"]) & (~c["is_passer"] | (c["k"] >= c["krel"]))]
    c = c.sort_values(["pidx", "k", "dmin"])
    kf = c.groupby("pidx")["k"].transform("min")
    first = c[c["k"] == kf]
    best = first.groupby("pidx").head(1).set_index("pidx")
    oth = first.merge(best[["team_id"]].rename(columns={"team_id": "bt"}), left_on="pidx", right_index=True)
    oth = oth[oth["team_id"] != oth["bt"]].groupby("pidx")["dmin"].min()
    later = c[c["k"] > kf].merge(best[["team_id", "k", "player_id"]].rename(
        columns={"team_id": "ft", "k": "fk", "player_id": "fp"}), left_on="pidx", right_index=True)
    later_other = later[later["team_id"] != later["ft"]].groupby("pidx")["k"].min()
    nxt = later[later["player_id"] != later["fp"]].groupby("pidx").head(1).set_index("pidx")
    L = pd.DataFrame(index=b["pidx"])
    L["ft_k"] = best["k"]
    L["ft_player"] = best["player_id"]
    L["ft_team"] = best["team_id"]
    L["ft_d"] = best["dmin"]
    L["ft_imp"] = best["imp"]
    L["ft_z"] = best["z"]
    L["ft_pl_det"] = best["pl_det"]
    L["ft_ball_det"] = best["ball_det"]
    L["gap_other"] = oth - best["dmin"]
    L["k_out"] = kout
    L["k_later_other"] = later_other
    L["next_other_team"] = (nxt["team_id"] != nxt["ft"]).astype(float)
    L = L.reset_index()
    att_team = b["team_id"].to_numpy()
    lab = np.full(len(b), "no_touch", dtype=object)
    hb = b["pidx"].map(has_ball).fillna(0).to_numpy() > 0
    lab[~hb] = "no_ball"
    hasft = L["ft_k"].notna().to_numpy()
    lab[hb & ~hasft & L["k_out"].notna().to_numpy()] = "out"
    is_att = L["ft_team"].to_numpy() == att_team
    lab[hasft] = np.where(is_att[hasft], "att", "def")
    amb = hasft & (L["gap_other"].to_numpy() < tie)
    lab[amb] = "ambiguous"
    L["label"] = lab
    L["defined"] = np.isin(lab, ["att", "def", "out"])
    L["att_first"] = np.where(L["defined"], (lab == "att").astype(float), np.nan)
    succ = b["succ"].astype(bool).to_numpy()
    later_o = L["k_later_other"].notna().to_numpy()
    out_after = L["k_out"].notna().to_numpy() & hasft
    cat = np.full(len(b), "", dtype=object)
    d = L["defined"].to_numpy()
    cat[d & (lab == "att") & succ] = "consistent"
    cat[d & (lab != "att") & ~succ] = "consistent"
    m1 = d & (lab == "att") & ~succ
    cat[m1 & (later_o | out_after)] = "miscontrol"
    cat[m1 & ~(later_o | out_after)] = "unexpl_att_fail"
    m2 = d & (lab == "def") & succ
    cat[m2 & later_o] = "deflect_recover"
    cat[m2 & ~later_o] = "unexpl_def_succ"
    cat[d & (lab == "out") & succ] = "unexpl_out_succ"
    L["cat"] = cat
    L["raw_inc"] = np.isin(cat, ["miscontrol", "unexpl_att_fail", "deflect_recover", "unexpl_def_succ",
                                 "unexpl_out_succ"])
    L["net_inc"] = np.isin(cat, ["unexpl_att_fail", "unexpl_def_succ", "unexpl_out_succ"])
    # strict legitimacy: the next touch by a different player is the other team's
    nt = L["next_other_team"].to_numpy() == 1
    L["net_inc_strict"] = L["net_inc"] | (np.isin(cat, ["miscontrol", "deflect_recover"]) & ~nt & ~out_after)
    return L


def summarize(b, L, u, W, tag):
    d = L["defined"].to_numpy()
    mids = b["match_id"].to_numpy()
    cov = rate_ci(d, np.ones(len(b)), mids, u, W)
    raw = rate_ci(L["raw_inc"].to_numpy() & d, d, mids, u, W)
    net = rate_ci(L["net_inc"].to_numpy() & d, d, mids, u, W)
    nst = rate_ci(L["net_inc_strict"].to_numpy() & d, d, mids, u, W)
    return dict(variant=tag, n=len(b), n_defined=int(d.sum()), coverage=cov[0], cov_lo=cov[1], cov_hi=cov[2],
                raw_inc=raw[0], raw_lo=raw[1], raw_hi=raw[2], net_inc=net[0], net_lo=net[1], net_hi=net[2],
                net_strict=nst[0], nst_lo=nst[1], nst_hi=nst[2])


def stage_label():
    t0 = time.time()
    b = passes()
    cand = pd.read_parquet(CC / "step3v7_ft_cand.parquet")
    fr = pd.read_parquet(CC / "step3v7_ft_frames.parquet")
    K = learn_constants(b, cand, fr)
    K.to_csv(OUT / "step3v7_ft_label_constants.csv", index=False)
    log("constants\n" + K.to_string())
    kv = K.set_index("const")
    base = dict(R0=kv.at["R0", "est"], Timp=kv.at["T_imp", "est"], zp=kv.at["z_play", "est"], H=kv.at["H", "est"],
                otol=kv.at["out_tol", "est"], tie=TIE_M)
    u, W = boot_weights(b["match_id"].to_numpy())
    L = make_label(b, cand, fr, **base)
    succ = b["succ"].astype(bool).to_numpy()
    ev = b["n1_same_team"]
    # ---- per-pass output
    P = pd.concat([b[KEY + ["succ", "traj_obs", "dist", "receiver_detected", "n1_same_team", "n1_lag", "n1_start",
                            "fold"]], L.drop(columns=["pidx"])], axis=1)
    P.to_csv(OUT / "step3v7_ft_label_passes.csv", index=False)
    # ---- confusion tables
    conf = []
    lab_ev = ev.map({True: "ev_att", False: "ev_def"}).fillna("ev_NA")
    for nm, col in [("vs_events", lab_ev), ("vs_succ", pd.Series(np.where(succ, "succ", "fail")))]:
        t = pd.crosstab(L["label"], col.to_numpy())
        t.insert(0, "table", nm)
        conf.append(t.reset_index())
    t = pd.crosstab(L["cat"].replace("", "undefined"), b["traj_obs"].fillna("NA"))
    t.insert(0, "table", "category_by_traj")
    conf.append(t.reset_index().rename(columns={"cat": "label"}))
    pd.concat(conf, ignore_index=True).to_csv(OUT / "step3v7_ft_label_confusion.csv", index=False)
    # ---- rates by split (tracking net / raw, events raw on the same defined subset)
    evd = ev.notna().to_numpy()
    ev_inc = evd & ((ev.fillna(False).to_numpy() & ~succ) | (~ev.fillna(True).to_numpy() & succ))
    band = pd.cut(b["dist"], DIST_BANDS, right=False).astype(str)
    splits = {"all": pd.Series("all", index=b.index), "dist_band": band, "traj": b["traj_obs"].fillna("NA"),
              "receiver_detected": b["receiver_detected"].astype(str),
              "ft_player_detected": L["ft_pl_det"].astype(str), "ft_ball_detected": L["ft_ball_det"].astype(str)}
    rr = []
    mids = b["match_id"].to_numpy()
    d = L["defined"].to_numpy()
    for sn, sv in splits.items():
        for lvl in sorted(sv.unique()):
            m = (sv == lvl).to_numpy()
            dm = d & m
            row = dict(split=sn, level=lvl, n=int(m.sum()), n_defined=int(dm.sum()),
                       coverage=dm.sum() / max(m.sum(), 1))
            for nm, num, den in [("raw", L["raw_inc"].to_numpy() & dm, dm), ("net", L["net_inc"].to_numpy() & dm, dm),
                                 ("net_strict", L["net_inc_strict"].to_numpy() & dm, dm),
                                 ("events_raw_same", ev_inc & dm & evd, dm & evd), ("events_raw_all", ev_inc & m, evd & m)]:
                e, lo, hi = rate_ci(num, den, mids, u, W)
                row.update({nm: e, nm + "_lo": lo, nm + "_hi": hi})
            rr.append(row)
    R = pd.DataFrame(rr)
    R.to_csv(OUT / "step3v7_ft_label_rates.csv", index=False)
    log("rates\n" + R[["split", "level", "n", "coverage", "raw", "net", "net_hi", "net_strict", "events_raw_same"]]
        .to_string())
    # ---- undefined reasons and categories
    log("labels", L["label"].value_counts().to_dict())
    log("categories", L["cat"].value_counts().to_dict())
    log("ft_k by category\n" + L.groupby("cat")[["ft_k", "ft_d", "ft_imp"]].median().to_string())
    L.groupby("cat")[["ft_k", "ft_d", "ft_imp", "k_later_other"]].describe().T.to_csv(OUT / "step3v7_ft_label_catstats.csv")
    # ---- sensitivity
    sens = [summarize(b, L, u, W, "primary")]
    lab0 = L["att_first"].to_numpy()
    var = []
    for cn, pk in [("R0", "R0"), ("T_imp", "Timp"), ("z_play", "zp"), ("H", "H"), ("out_tol", "otol")]:
        for side in ["lo", "hi"]:
            var.append((f"{cn}_{side}", {**base, pk: kv.at[cn, side]}))
    var += [("R0_rec", {**base, "R0": kv.at["R0_rec", "est"]}), ("proximity_only", {**base, "Timp": 0.0}),
            ("tie0", {**base, "tie": 0.0}), ("T_imp_rayleigh", {**base, "Timp": kv.at["T_imp_rayleigh", "est"]}),
            ("v1_passer_release_only", {**base, "rel_all": False}),
            ("v1_rule", {**base, "Timp": kv.at["T_imp_rayleigh", "est"], "rel_all": False})]
    for tag, prm in var:
        Lv = make_label(b, cand, fr, **prm)
        sm = summarize(b, Lv, u, W, tag)
        a1 = Lv["att_first"].to_numpy()
        both = np.isfinite(a1) & np.isfinite(lab0)
        sm["flip_vs_primary"] = float((a1[both] != lab0[both]).mean())
        sm["value"] = prm
        sens.append(sm)
    S = pd.DataFrame(sens)
    S.to_csv(OUT / "step3v7_ft_label_sensitivity.csv", index=False)
    log("sensitivity\n" + S.drop(columns=["value"]).to_string())
    # ---- disagreeing cases (tracking vs events, both defined)
    dis = np.flatnonzero(d & evd & (L["att_first"].to_numpy() != ev.fillna(False).astype(float).to_numpy()))
    rng = np.random.default_rng(SEED)
    pick = rng.choice(dis, size=min(20, len(dis)), replace=False)
    Cs = P.iloc[pick].copy()
    Cs["frame_contact"] = b["frame"].iloc[pick].to_numpy()
    Cs.to_csv(OUT / "step3v7_ft_label_cases.csv", index=False)
    log("disagree tracking vs events (both defined):", len(dis), "of", int((d & evd).sum()))
    log("cases\n" + Cs[["match_id", "event_id", "succ", "traj_obs", "dist", "n1_same_team", "n1_start", "n1_lag",
                        "label", "cat", "ft_k", "ft_d", "ft_imp", "ft_z", "ft_pl_det", "ft_ball_det", "gap_other",
                        "k_out", "k_later_other"]].to_string())
    log("label done", f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all", choices=["build", "label", "all"])
    a = ap.parse_args()
    if a.stage in ("build", "all"):
        stage_build()
    if a.stage in ("label", "all"):
        stage_label()
