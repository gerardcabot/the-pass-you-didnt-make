"""Step 3 v5 residual diagnosis vs SkillCorner xpass_completion (diagnosis only; no v5 refit).

d = logit(p_SC) - logit(p_v5), r = y - p_v5 on executed passes with an SC value. Pre-registered criteria are in
outputs/step3v5_resdiag.md section 0. SkillCorner's own computed features are DIAGNOSTICS only.
Run: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe archive/step3v5_resdiag.py
"""
from __future__ import annotations

import _paths  # noqa: F401  (sys.path: pipeline/, pipeline/lib/, src/)
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
CACHE, OUT = ROOT / "outputs" / "cache", ROOT / "outputs"
OPEN = ROOT.parent / "opendata" / "data" / "matches"
KEY = ["match_id", "event_id"]
CLIP = 1e-4
RADII = (2.0, 5.0)  # diagnostic grid, not model constants
BOX_DEPTH, BOX_HALF_W = 16.5, 20.16  # GEOMETRY (laws of the game), same as params.V4_BOX
B_BOOT, RNG = 1000, np.random.default_rng(0)
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:6.1f}s]", *a, flush=True)


def lg(p):
    p = np.clip(np.asarray(p, float), CLIP, 1 - CLIP)
    return np.log(p / (1 - p))


def sig(z):
    return 1 / (1 + np.exp(-z))


def ece(p, y, bins=10):
    b = np.clip((p * bins).astype(int), 0, bins - 1)
    return sum(abs(y[b == i].mean() - p[b == i].mean()) * (b == i).mean() for i in range(bins) if (b == i).any())


def slope(p, y):
    m = LogisticRegression(C=1e6, max_iter=500).fit(lg(p)[:, None], y)
    return float(m.coef_[0, 0])


def ll_vec(p, y):
    p = np.clip(p, CLIP, 1 - CLIP)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def mets(p, y):
    p, y = np.asarray(p, float), np.asarray(y, float)
    return dict(n=len(y), rate=y.mean(), mean_p=p.mean(), logloss=ll_vec(p, y).mean(),
                auc=roc_auc_score(y, p) if 0 < y.mean() < 1 else np.nan, ece=ece(p, y), slope=slope(p, y))


# ============================================================================ data
def load():
    dg = pd.read_parquet(CACHE / "step3v5_pass_diag.parquet")
    ps = pd.read_parquet(CACHE / "step1c_passes.parquet")
    ps = ps[[c for c in ps.columns if not c.startswith("dpb_")]]
    for d_ in (dg, ps):
        d_["event_id"] = d_["event_id"].astype(str)
        d_["match_id"] = d_["match_id"].astype(int)
    keep = ["duration", "ball_z_pre", "ball_z", "ball_speed_pre_start", "game_state", "minute_start", "period",
            "quick_pass", "contact_offset", "contact_far", "contact_ok", "contact_dmin", "start_type",
            "player_targeted_xpass_completion", "pass_outcome", "team_in_possession_phase_type"]
    ex = dg.merge(ps[KEY + keep], on=KEY, how="left")
    ex["y"] = ex["succ"].astype(float)
    ex["p5"] = ex["C_p_cal"].astype(float)
    ex["psc"] = ex["player_targeted_xpass_completion"].astype(float)
    log("diag", len(dg), "merged", len(ex), "with SC", ex["psc"].notna().sum())
    pl = pd.read_parquet(CACHE / "step1c_players.parquet")
    pl["event_id"] = pl["event_id"].astype(str)
    pl["match_id"] = pl["match_id"].astype(int)
    return ex, pl


def pitch_dims(mids):
    out = {}
    for m in mids:
        try:
            j = json.load(open(OPEN / str(m) / f"{m}_match.json", encoding="utf-8"))
            out[m] = (float(j.get("pitch_length", 105.0)), float(j.get("pitch_width", 68.0)))
        except Exception:  # noqa: BLE001
            out[m] = (105.0, 68.0)
    return out


# ============================================================================ tracking features
def build_features(ex, pl):
    dims = pitch_dims(ex["match_id"].unique())
    ex["pitch_L"] = ex["match_id"].map(lambda m: dims[m][0])
    pas = pl[pl["is_passer"] == 1][KEY + ["x", "y", "vx", "vy"]].rename(
        columns={"x": "pa_x", "y": "pa_y", "vx": "pa_vx", "vy": "pa_vy"}).drop_duplicates(KEY)
    rec = pl[pl["is_receiver"] == 1][KEY + ["x", "y", "vx", "vy", "is_detected", "time_since_detection"]].rename(
        columns={"x": "re_x", "y": "re_y", "vx": "re_vx", "vy": "re_vy", "is_detected": "re_det",
                 "time_since_detection": "re_tsd"}).drop_duplicates(KEY)
    base = ex[KEY + ["C_land_x", "C_land_y", "C_exp_x", "C_exp_y", "C_T_centre_ground", "C_land_T", "pitch_L"]]
    base = base.merge(pas, on=KEY, how="left").merge(rec, on=KEY, how="left")
    base["dst_x"] = base["C_land_x"].fillna(base["C_exp_x"])
    base["dst_y"] = base["C_land_y"].fillna(base["C_exp_y"])
    P = pl.merge(base, on=KEY, how="inner")
    opp = P[P["is_attacker"] == 0].copy()
    att = P[(P["is_attacker"] == 1) & (P["is_passer"] == 0)].copy()

    # lane passer -> receiver
    ax, ay = opp["pa_x"].to_numpy(), opp["pa_y"].to_numpy()
    bx, by = opp["re_x"].to_numpy(), opp["re_y"].to_numpy()
    px, py = opp["x"].to_numpy(), opp["y"].to_numpy()
    vx, vy = opp["vx"].to_numpy(), opp["vy"].to_numpy()
    lx, ly = bx - ax, by - ay
    L2 = np.maximum(lx ** 2 + ly ** 2, 1e-9)
    Ln = np.sqrt(L2)
    t = ((px - ax) * lx + (py - ay) * ly) / L2
    s = ((px - ax) * ly - (py - ay) * lx) / Ln  # signed perpendicular distance
    nx, ny = ly / Ln, -lx / Ln  # unit normal with s = (p-a).n
    tc = np.clip(t, 0, 1)
    seg = np.hypot(px - (ax + tc * lx), py - (ay + tc * ly))
    inside = (t >= 0) & (t <= 1)
    closing = -np.sign(s) * (vx * nx + vy * ny)  # opponent speed toward the lane (m/s)
    Tg = opp["C_T_centre_ground"].to_numpy()
    gap = np.where(inside, np.abs(s) - np.maximum(closing, 0) * t * Tg, np.nan)
    opp["d_pas"] = np.hypot(px - ax, py - ay)
    opp["d_rec"] = np.hypot(px - bx, py - by)
    opp["d_dst"] = np.hypot(px - opp["dst_x"].to_numpy(), py - opp["dst_y"].to_numpy())
    opp["lane"] = np.where(inside, np.abs(s), np.nan)
    opp["seg"] = seg
    opp["closing"] = closing
    opp["gap"] = gap
    u_rx, u_ry = (bx - px), (by - py)
    opp["close_rec"] = (vx * u_rx + vy * u_ry) / np.maximum(np.hypot(u_rx, u_ry), 1e-6)
    Lp = opp["pitch_L"].to_numpy()
    opp["in_box"] = (px >= Lp / 2 - BOX_DEPTH) & (np.abs(py) <= BOX_HALF_W)
    g = opp.groupby(KEY, sort=False)
    F = pd.DataFrame(index=g.size().index)
    F["opp_min_d_passer"] = g["d_pas"].min()
    F["opp_min_d_rec"] = g["d_rec"].min()
    F["opp_min_d_dest"] = g["d_dst"].min()
    F["opp_min_seg_lane"] = g["seg"].min()
    F["opp_min_gap_at_T"] = g["gap"].min()
    for k in RADII:
        opp[f"_p{k}"] = opp["d_pas"] < k
        opp[f"_r{k}"] = opp["d_rec"] < k
        opp[f"_l{k}"] = opp["lane"] < k
        opp[f"_d{k}"] = opp["d_dst"] < k
    g = opp.groupby(KEY, sort=False)
    for k in RADII:
        F[f"opp_n_passer_{k:.0f}m"] = g[f"_p{k}"].sum()
        F[f"opp_n_rec_{k:.0f}m"] = g[f"_r{k}"].sum()
        F[f"opp_n_lane_{k:.0f}m"] = g[f"_l{k}"].sum()
        F[f"opp_n_dest_{k:.0f}m"] = g[f"_d{k}"].sum()
    # attributes of the opponent nearest the lane / receiver
    i_lane = opp.loc[opp["seg"].notna()].groupby(KEY, sort=False)["seg"].idxmin()
    F["lane_opp_closing"] = opp.loc[i_lane.values].set_index(KEY)["closing"]
    F["lane_opp_t"] = pd.Series(t, index=opp.index).loc[i_lane.values].to_numpy()
    i_rec = g["d_rec"].idxmin()
    F["rec_opp_closing"] = opp.loc[i_rec.values].set_index(KEY)["close_rec"]
    # shape: GK = deepest defender (max x in the attacking frame), last line = 2nd deepest
    opp_sorted = opp.sort_values(KEY + ["x"], ascending=[True, True, False])
    gs = opp_sorted.groupby(KEY, sort=False)
    gk = gs.nth(0).set_index(KEY)
    F["gk_x"] = gk["x"]
    F["gk_abs_y"] = gk["y"].abs()
    F["gk_d_dest"] = np.hypot(gk["x"] - gk["dst_x"], gk["y"] - gk["dst_y"])
    F["def_line_x"] = gs.nth(1).set_index(KEY)["x"]
    outf = opp_sorted[gs.cumcount() > 0]
    go = outf.groupby(KEY, sort=False)
    F["def_std_x"] = go["x"].std()
    F["def_std_y"] = go["y"].std()
    outf = outf.assign(_ahead=outf["x"] > outf["re_x"], _ahead_pa=outf["x"] > outf["pa_x"])
    go = outf.groupby(KEY, sort=False)
    F["def_n_goalside_rec"] = go["_ahead"].sum()
    F["def_n_goalside_passer"] = go["_ahead_pa"].sum()
    F["def_n_box"] = opp.groupby(KEY, sort=False)["in_box"].sum()
    # attackers
    att["d_rec"] = np.hypot(att["x"] - att["re_x"], att["y"] - att["re_y"])
    att["d_dst"] = np.hypot(att["x"] - att["dst_x"], att["y"] - att["dst_y"])
    att["in_box"] = (att["x"] >= att["pitch_L"] / 2 - BOX_DEPTH) & (att["y"].abs() <= BOX_HALF_W)
    att = att.assign(_r5=(att["d_rec"] < 5) & (att["is_receiver"] == 0), _d5=att["d_dst"] < 5)
    ga = att.groupby(KEY, sort=False)
    F["att_n_rec_5m"] = ga["_r5"].sum()
    F["att_n_dest_5m"] = ga["_d5"].sum()
    F["att_n_box"] = ga["in_box"].sum()
    F["box_att_minus_def"] = F["att_n_box"] - F["def_n_box"]
    F = F.reset_index()
    # receiver / passer kinematics
    b = base
    ux, uy = b["pa_x"] - b["re_x"], b["pa_y"] - b["re_y"]
    un = np.maximum(np.hypot(ux, uy), 1e-6)
    b["rec_speed"] = np.hypot(b["re_vx"], b["re_vy"])
    b["rec_v_toward_ball"] = (b["re_vx"] * ux + b["re_vy"] * uy) / un
    b["rec_v_perp"] = np.abs(b["re_vx"] * uy - b["re_vy"] * ux) / un
    b["rec_x"] = b["re_x"]
    b["rec_abs_y"] = b["re_y"].abs()
    b["rec_d_goal"] = np.hypot(b["pitch_L"] / 2 - b["re_x"], b["re_y"])
    b["rec_detected"] = b["re_det"].astype(float)
    b["rec_time_since_det"] = b["re_tsd"]
    b["passer_speed"] = np.hypot(b["pa_vx"], b["pa_vy"])
    b["passer_cos_vel_pass"] = -(b["pa_vx"] * ux + b["pa_vy"] * uy) / un / np.maximum(b["passer_speed"], 1e-6)
    b["passer_x"] = b["pa_x"]
    b["passer_abs_y"] = b["pa_y"].abs()
    b["pass_cos_forward"] = -ux / un
    b["dest_x"] = b["dst_x"]
    b["dest_abs_y"] = b["dst_y"].abs()
    b["dest_d_goal"] = np.hypot(b["pitch_L"] / 2 - b["dst_x"], b["dst_y"])
    kin = ["rec_speed", "rec_v_toward_ball", "rec_v_perp", "rec_x", "rec_abs_y", "rec_d_goal", "rec_detected",
           "rec_time_since_det", "passer_speed", "passer_cos_vel_pass", "passer_x", "passer_abs_y",
           "pass_cos_forward", "dest_x", "dest_abs_y", "dest_d_goal"]
    out = ex.merge(b[KEY + kin], on=KEY, how="left").merge(F, on=KEY, how="left")
    gsm = {"losing": -1.0, "drawing": 0.0, "winning": 1.0}
    out["game_state_code"] = out["game_state"].map(gsm)
    out["minute"] = out["minute_start"].astype(float)
    out["log_dist"] = np.log(out["dist"].astype(float))
    out["v5_logit"] = lg(out["p5"])
    for c in ["one_touch", "is_header", "quick_pass", "contact_far", "contact_ok"]:
        out[c] = out[c].astype(float)
    return out


GROUPS = {
    "geometry": ["dist", "log_dist", "pass_cos_forward", "passer_x", "passer_abs_y", "dest_x", "dest_abs_y",
                 "dest_d_goal"],
    "receiver": ["rec_speed", "rec_v_toward_ball", "rec_v_perp", "rec_x", "rec_abs_y", "rec_d_goal", "rec_detected",
                 "rec_time_since_det"],
    "opponents": ["opp_min_d_rec", "opp_min_d_dest", "opp_min_seg_lane", "opp_min_gap_at_T", "opp_n_rec_2m",
                  "opp_n_rec_5m", "opp_n_lane_2m", "opp_n_lane_5m", "opp_n_dest_2m", "opp_n_dest_5m",
                  "lane_opp_closing", "lane_opp_t", "rec_opp_closing"],
    "passer": ["passer_speed", "passer_cos_vel_pass", "opp_min_d_passer", "opp_n_passer_2m", "opp_n_passer_5m",
               "one_touch", "quick_pass", "duration", "D_th_in", "D_th_v", "D_in_speed", "is_header"],
    "shape": ["def_line_x", "def_std_x", "def_std_y", "def_n_goalside_rec", "def_n_goalside_passer",
              "att_n_rec_5m", "att_n_dest_5m"],
    "game": ["game_state_code", "minute", "period"],
    "ball": ["ball_z_pre", "ball_z", "ball_speed_pre_start", "contact_offset", "contact_far", "contact_dmin"],
    "box": ["gk_x", "gk_abs_y", "gk_d_dest", "def_n_box", "att_n_box", "box_att_minus_def"],
    "v5_internal": ["v5_logit", "C_pi_lofted", "C_tau_receiver", "C_tau_best_def", "C_time_margin", "C_q_rms",
                    "C_T_centre_ground", "C_land_T", "C_n_att_reach", "C_n_def_reach"],
}
FEATS = [f for v in GROUPS.values() for f in v]
GROUP_OF = {f: g for g, v in GROUPS.items() for f in v}


# ============================================================================ SkillCorner own features (diagnostic)
SC_POSS = ["overall_pressure_start_id", "passing_option_ease_start_id", "reception_difficulty_start_id",
           "space_constraint_start_id", "time_to_impact_start_id", "n_passing_options",
           "n_opponents_ahead_player_in_possession_pass_moment", "n_player_targeted_opponents_within_5m_start",
           "n_player_targeted_teammates_within_5m_start", "n_player_targeted_opponents_ahead_start",
           "player_targeted_difficult_pass_target", "player_targeted_dangerous", "organised_defense",
           "n_defensive_lines", "last_defensive_line_height_start", "speed_difference",
           "player_targeted_average_speed", "separation_start", "n_opponents_ahead_start"]
SC_PO = ["separation_start", "passing_option_score", "difficult_pass_target", "dangerous"]


def load_sc(ex):
    rows = []
    want = set(["event_id", "event_type", "targeted_passing_option_event_id"] + SC_POSS + SC_PO)
    # passing_option columns that share a name with possession columns are taken from the PO row with a po_ prefix
    for m in ex["match_id"].unique():
        f = OPEN / str(m) / f"{m}_dynamic_events.csv"
        d = pd.read_csv(f, usecols=lambda c: c in want, low_memory=False)
        d["match_id"] = int(m)
        rows.append(d)
    d = pd.concat(rows, ignore_index=True)
    d["event_id"] = d["event_id"].astype(str)

    def num(s):
        if s.dtype == object:
            s = s.map({"True": 1.0, "False": 0.0, True: 1.0, False: 0.0}).where(s.isin(["True", "False", True, False]),
                                                                               pd.to_numeric(s, errors="coerce"))
        return pd.to_numeric(s, errors="coerce").astype(float)

    poss = d[d["event_type"] == "player_possession"]
    A = poss[["match_id", "event_id", "targeted_passing_option_event_id"] + [c for c in SC_POSS if c in d]].copy()
    po = d[d["event_type"] == "passing_option"][["match_id", "event_id"] + [c for c in SC_PO if c in d]].copy()
    po = po.rename(columns={c: "po_" + c for c in SC_PO}).rename(columns={"event_id": "po_id"})
    A["po_id"] = A["targeted_passing_option_event_id"].astype(str)
    po["po_id"] = po["po_id"].astype(str)
    A = A.merge(po, on=["match_id", "po_id"], how="left")
    cols = [c for c in A.columns if c not in ("match_id", "event_id", "po_id", "targeted_passing_option_event_id")]
    for c in cols:
        A[c] = num(A[c])
    A = A.drop(columns=["po_id", "targeted_passing_option_event_id"]).drop_duplicates(KEY)
    A = A.rename(columns={c: "scf_" + c for c in cols})
    m = ex[KEY].merge(A, on=KEY, how="left")
    cols = ["scf_" + c for c in cols if m["scf_" + c].notna().mean() >= 0.5 and m["scf_" + c].nunique() > 1]
    return A[KEY + cols], cols


# ============================================================================ CV helpers
def bins_r2(x, d, fold, nb):
    pred = np.full(len(d), np.nan)
    den = np.zeros(len(d))
    for f in np.unique(fold):
        tr, te = fold != f, fold == f
        xt, dt = x[tr], d[tr]
        ok = ~np.isnan(xt)
        mu = dt.mean()
        den[te] = mu
        if ok.sum() < nb * 5:
            pred[te] = mu
            continue
        edges = np.unique(np.quantile(xt[ok], np.linspace(0, 1, nb + 1)[1:-1]))
        bt = np.where(np.isnan(xt), -1, np.searchsorted(edges, xt))
        means = {b_: dt[bt == b_].mean() for b_ in np.unique(bt)}
        be = np.where(np.isnan(x[te]), -1, np.searchsorted(edges, x[te]))
        pred[te] = [means.get(b_, mu) for b_ in be]
    return 1 - np.sum((d - pred) ** 2) / np.sum((d - den) ** 2)


def prep_fold(Xtr, Xte):
    """winsorise 1/99 % and standardise in-fold; impute the in-fold median; add square terms."""
    lo, hi = np.nanquantile(Xtr, 0.01, axis=0), np.nanquantile(Xtr, 0.99, axis=0)
    med = np.nanmedian(Xtr, axis=0)
    out = []
    for X in (Xtr, Xte):
        X = np.where(np.isnan(X), med, X)
        X = np.clip(X, lo, hi)
        out.append(X)
    mu, sd = out[0].mean(0), out[0].std(0)
    sd[sd == 0] = 1
    out = [(X - mu) / sd for X in out]
    return [np.hstack([X, X ** 2]) for X in out]


def recal_oof(z, X, y, fold):
    """OOF p from in-fold y ~ z (+ X, X^2)."""
    p = np.full(len(y), np.nan)
    for f in np.unique(fold):
        tr, te = fold != f, fold == f
        if X is None:
            A, B = z[tr, None], z[te, None]
        else:
            Xa, Xb = prep_fold(X[tr], X[te])
            A, B = np.hstack([z[tr, None], Xa]), np.hstack([z[te, None], Xb])
        m = LogisticRegression(C=1e6, max_iter=2000).fit(A, y[tr])
        p[te] = m.predict_proba(B)[:, 1]
    return p


def boot_ci(delta, mid):
    um = np.unique(mid)
    idx = {m: np.where(mid == m)[0] for m in um}
    s = {m: delta[i].sum() for m, i in idx.items()}
    c = {m: len(i) for m, i in idx.items()}
    bs = []
    for _ in range(B_BOOT):
        dr = RNG.choice(um, len(um), replace=True)
        bs.append(sum(s[m] for m in dr) / sum(c[m] for m in dr))
    return np.quantile(bs, [0.025, 0.975])


def usable(X):
    return np.array([np.unique(c[~np.isnan(c)]).size >= 2 for c in X.T])


def gbm_d(X, d, fold, leaf, names=None, perm=True):
    pred = np.full(len(d), np.nan)
    den = np.zeros(len(d))
    imps = []
    for f in np.unique(fold):
        tr, te = fold != f, fold == f
        u = usable(X[tr])
        m = HistGradientBoostingRegressor(max_depth=3, learning_rate=0.05, max_iter=200, min_samples_leaf=leaf,
                                          random_state=0).fit(X[tr][:, u], d[tr])
        pred[te] = m.predict(X[te][:, u])
        den[te] = d[tr].mean()
        if perm:
            r = permutation_importance(m, X[te][:, u], d[te], n_repeats=3, random_state=0, scoring="r2")
            full = np.zeros(X.shape[1])
            full[u] = r.importances_mean
            imps.append(full)
    r2 = 1 - np.sum((d - pred) ** 2) / np.sum((d - den) ** 2)
    return r2, (np.array(imps) if perm else None)


def gbm_y(X, y, z, fold, leaf, perm=True):
    """classifier on [logit p_v5, X]; OOF delta log-loss vs in-fold recal y ~ logit p_v5."""
    p = np.full(len(y), np.nan)
    imps = []
    XX = np.hstack([z[:, None], X])
    for f in np.unique(fold):
        tr, te = fold != f, fold == f
        u = usable(XX[tr])
        m = HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=200, min_samples_leaf=leaf,
                                           random_state=0).fit(XX[tr][:, u], y[tr])
        p[te] = m.predict_proba(XX[te][:, u])[:, 1]
        if perm:
            r = permutation_importance(m, XX[te][:, u], y[te], n_repeats=3, random_state=0, scoring="neg_log_loss")
            full = np.zeros(XX.shape[1])
            full[u] = r.importances_mean
            imps.append(full[1:])
    return p, (np.array(imps) if perm else None)


# ============================================================================ main
def main():
    ex, pl = load()
    ex = build_features(ex, pl)
    del pl
    log("features built", ex.shape)
    sc, SCF = load_sc(ex)
    ex = ex.merge(sc, on=KEY, how="left")
    log("SC features", len(SCF), "coverage", ex[SCF].notna().mean().round(2).to_dict())
    A = ex[ex["psc"].notna() & ex["p5"].notna()].reset_index(drop=True)
    A["d"] = lg(A["psc"]) - lg(A["p5"])
    A["r"] = A["y"] - A["p5"]
    slices = {"all": np.ones(len(A), bool), "S1_0-10m": (A["tband"] == "0-10").to_numpy(),
              "S2_20-30m": (A["tband"] == "20-30").to_numpy(), "S3_lofted": (A["traj_obs"] == "lofted").to_numpy(),
              "S3b_cross_box": (A["lofted_type"] == "cross into the box").to_numpy(),
              "S4_header": (A["is_header"] == 1).to_numpy()}
    feats = [f for f in FEATS if f in A]
    miss = [f for f in FEATS if f not in A]
    if miss:
        log("MISSING features", miss)

    rows_sl, rows_uni, rows_gbm, rows_perm, rows_post, rows_scf = [], [], [], [], [], []
    for sname, msk in slices.items():
        S = A[msk].reset_index(drop=True)
        n = len(S)
        small = n < 300
        nb, leaf = (5, 20) if small else (10, 40)
        thr_r2, thr_ll = (0.04, -0.005) if small else (0.02, -0.002)
        y, z, d, fold, mid = (S["y"].to_numpy(), S["v5_logit"].to_numpy(), S["d"].to_numpy(),
                              S["fold"].to_numpy(), S["match_id"].to_numpy())
        for mdl, p in [("v5", S["p5"].to_numpy()), ("SkillCorner", S["psc"].to_numpy())]:
            rows_sl.append(dict(slice=sname, model=mdl, **mets(p, y)))
        p0 = recal_oof(z, None, y, fold)
        rows_post.append(dict(slice=sname, model="v5 raw", **mets(S["p5"].to_numpy(), y)))
        rows_post.append(dict(slice=sname, model="recal logit only", **mets(p0, y)))
        ll0 = ll_vec(p0, y)
        log(sname, "n", n, "d mean", d.mean().round(3), "sd", d.std().round(3))
        if True:
            for f in feats + SCF:
                x = S[f].to_numpy(float)
                if np.isnan(x).mean() > 0.5 or np.nanstd(x) == 0:
                    continue
                r2 = bins_r2(x, d, fold, nb)
                ok = ~np.isnan(x)
                rho_d = spearmanr(x[ok], d[ok])[0]
                rho_r = spearmanr(x[ok], S["r"].to_numpy()[ok])[0]
                if f in SCF:
                    dl, lo, hi = np.nan, np.nan, np.nan
                    p1 = recal_oof(z, x[:, None], y, fold)
                    dv = ll_vec(p1, y) - ll0
                    dl = dv.mean()
                    lo, hi = boot_ci(dv, mid)
                else:
                    p1 = recal_oof(z, x[:, None], y, fold)
                    dv = ll_vec(p1, y) - ll0
                    dl = dv.mean()
                    lo, hi = boot_ci(dv, mid)
                rows_uni.append(dict(slice=sname, feature=f, group=("SC_own" if f in SCF else GROUP_OF[f]), n=n,
                                     missing=np.isnan(x).mean(), r2_d=r2, rho_d=rho_d, rho_r=rho_r, dLL=dl,
                                     dLL_lo=lo, dLL_hi=hi, C1_uni=r2 >= thr_r2, C2=(dl <= thr_ll) and (hi < 0)))
        # GBMs
        X = S[feats].to_numpy(float)
        Xs = S[SCF].to_numpy(float)
        r2o, imp = gbm_d(X, d, fold, leaf, feats)
        r2s, imps_ = gbm_d(Xs, d, fold, leaf, SCF)
        r2b, _ = gbm_d(np.hstack([X, Xs]), d, fold, leaf, feats + SCF, perm=False)
        py_o, impy = gbm_y(X, y, z, fold, leaf)
        py_s, _ = gbm_y(Xs, y, z, fold, leaf, perm=False)
        py_b, _ = gbm_y(np.hstack([X, Xs]), y, z, fold, leaf, perm=False)
        llg = {k: (ll_vec(v, y) - ll0).mean() for k, v in [("OURS", py_o), ("SCF", py_s), ("both", py_b)]}
        rows_gbm.append(dict(slice=sname, n=n, r2_d_OURS=r2o, r2_d_SCF=r2s, r2_d_both=r2b,
                             dLL_y_OURS=llg["OURS"], dLL_y_SCF=llg["SCF"], dLL_y_both=llg["both"],
                             C4_d_ratio=(r2b - r2o) / r2s if r2s > 0 else np.nan,
                             C4_y_ratio=((llg["both"] - llg["OURS"]) / llg["SCF"]) if llg["SCF"] < 0 else np.nan))
        for tgt, I, names in [("d", imp, feats), ("y", impy, feats), ("d_SCF", imps_, SCF)]:
            mean = I.mean(0)
            pos = (I > 0).sum(0)
            order = np.argsort(-mean)
            for rk, j in enumerate(order):
                rows_perm.append(dict(slice=sname, target=tgt, feature=names[j], imp_mean=mean[j], folds_pos=int(pos[j]),
                                      rank=rk + 1, gbm_r2_d=(r2o if tgt == "d" else r2s if tgt == "d_SCF" else np.nan)))
        log(sname, f"GBM d R2 ours {r2o:.3f} scf {r2s:.3f} both {r2b:.3f}; y dLL", {k: round(v, 4) for k, v in llg.items()})

    U = pd.DataFrame(rows_uni)
    Pm = pd.DataFrame(rows_perm)
    G = pd.DataFrame(rows_gbm)
    # C1 via GBM permutation
    pd_ = Pm[Pm["target"] == "d"].copy()
    pd_["C1_gbm"] = (pd_["rank"] <= 8) & (pd_["folds_pos"] >= 4) & (pd_["gbm_r2_d"] >= 0.05)
    U = U.merge(pd_[["slice", "feature", "rank", "imp_mean", "C1_gbm"]].rename(
        columns={"rank": "perm_rank_d", "imp_mean": "perm_imp_d"}), on=["slice", "feature"], how="left")
    py_ = Pm[Pm["target"] == "y"][["slice", "feature", "rank", "imp_mean"]].rename(
        columns={"rank": "perm_rank_y", "imp_mean": "perm_imp_y"})
    U = U.merge(py_, on=["slice", "feature"], how="left")
    U["C1"] = U["C1_uni"] | U["C1_gbm"].fillna(False)
    U["class"] = np.select([U["C1"] & U["C2"], U["C1"] & ~U["C2"], ~U["C1"] & U["C2"]],
                           ["MISSING_INFO", "SC_BIAS", "NEITHER_USES"], "irrelevant")
    U.loc[U["group"] == "SC_own", "class"] = "SC_own(diag)"

    # post-hoc combined: greedy up to 3 of our MISSING_INFO / NEITHER_USES features per slice by dLL
    best_by_slice = {}
    for sname, msk in slices.items():
        S = A[msk].reset_index(drop=True)
        y, z, fold, mid = S["y"].to_numpy(), S["v5_logit"].to_numpy(), S["fold"].to_numpy(), S["match_id"].to_numpy()
        cand = U[(U["slice"] == sname) & U["class"].isin(["MISSING_INFO", "NEITHER_USES"])
                 & (U["group"] != "v5_internal")].sort_values("dLL")
        p0 = recal_oof(z, None, y, fold)
        ll0 = ll_vec(p0, y)
        chosen, cur = [], ll0.mean()
        for f in cand["feature"].head(8):
            trial = chosen + [f]
            p1 = recal_oof(z, S[trial].to_numpy(float), y, fold)
            v = ll_vec(p1, y).mean()
            if v < cur - 0.0005:
                chosen, cur = trial, v
            if len(chosen) == 3:
                break
        best_by_slice[sname] = chosen
        for f in cand["feature"].head(5):
            p1 = recal_oof(z, S[[f]].to_numpy(float), y, fold)
            dv = ll_vec(p1, y) - ll0
            lo, hi = boot_ci(dv, mid)
            rows_post.append(dict(slice=sname, model=f"recal + {f}", **mets(p1, y), dLL=dv.mean(), dLL_lo=lo,
                                  dLL_hi=hi))
        if chosen:
            p1 = recal_oof(z, S[chosen].to_numpy(float), y, fold)
            dv = ll_vec(p1, y) - ll0
            lo, hi = boot_ci(dv, mid)
            rows_post.append(dict(slice=sname, model="recal + " + " + ".join(chosen), **mets(p1, y), dLL=dv.mean(),
                                  dLL_lo=lo, dLL_hi=hi))
    # global v6 proxy: union of chosen features, fitted on all passes, evaluated per slice
    union = sorted({f for k, v in best_by_slice.items() if k != "all" for f in v} | set(best_by_slice.get("all", [])))
    if union:
        y, z, fold = A["y"].to_numpy(), A["v5_logit"].to_numpy(), A["fold"].to_numpy()
        p0 = recal_oof(z, None, y, fold)
        pu = recal_oof(z, A[union].to_numpy(float), y, fold)
        # with slice interactions: features x (0-10, lofted, header) indicators
        ind = np.column_stack([A["tband"].eq("0-10"), A["traj_obs"].eq("lofted"), A["is_header"].eq(1)]).astype(float)
        Xu = A[union].to_numpy(float)
        Xi = np.hstack([Xu, ind, np.hstack([Xu * ind[:, [k]] for k in range(ind.shape[1])]), z[:, None] * ind])
        pi = recal_oof(z, Xi, y, fold)
        for sname, msk in slices.items():
            mid = A["match_id"].to_numpy()[msk]
            for nm, pp in [("global recal logit only", p0), ("global recal + union", pu),
                           ("global recal + union x slice", pi)]:
                dv = ll_vec(pp[msk], y[msk]) - ll_vec(p0[msk], y[msk])
                lo, hi = boot_ci(dv, mid) if nm != "global recal logit only" else (np.nan, np.nan)
                rows_post.append(dict(slice=sname, model=nm, **mets(pp[msk], y[msk]), dLL=dv.mean(), dLL_lo=lo,
                                      dLL_hi=hi))
            rows_post.append(dict(slice=sname, model="v5 raw (ref)", **mets(A["p5"].to_numpy()[msk], y[msk])))
        log("union", union)
    # can our tracking reproduce SC's features? (all passes, GBM R2 of each SC feature from OURS)
    X = A[feats].to_numpy(float)
    fold = A["fold"].to_numpy()
    for c in SCF:
        t_ = A[c].to_numpy(float)
        ok = ~np.isnan(t_)
        if ok.mean() < 0.5 or np.nanstd(t_) == 0:
            continue
        r2, _ = gbm_d(X[ok], t_[ok], fold[ok], 40, feats, perm=False)
        rows_scf.append(dict(sc_feature=c, coverage=ok.mean(), r2_from_our_tracking=r2))

    pd.DataFrame(rows_sl).to_csv(OUT / "step3v5_resdiag_slices.csv", index=False)
    U.to_csv(OUT / "step3v5_resdiag_univariate.csv", index=False)
    G.to_csv(OUT / "step3v5_resdiag_gbm.csv", index=False)
    Pm.to_csv(OUT / "step3v5_resdiag_perm.csv", index=False)
    pd.DataFrame(rows_post).to_csv(OUT / "step3v5_resdiag_posthoc.csv", index=False)
    pd.DataFrame(rows_scf).to_csv(OUT / "step3v5_resdiag_scf_reproduce.csv", index=False)
    pd.set_option("display.width", 250, "display.max_columns", 30, "display.max_rows", 400)
    print(pd.DataFrame(rows_sl).round(4).to_string())
    print(G.round(4).to_string())
    for sname in slices:
        u = U[U["slice"] == sname]
        print(f"\n== {sname}: top by r2_d")
        print(u.sort_values("r2_d", ascending=False).head(12)[["feature", "group", "r2_d", "rho_d", "rho_r", "dLL",
                                                                 "dLL_hi", "perm_rank_d", "perm_rank_y", "class"]]
              .round(4).to_string())
        print(f"== {sname}: top by dLL (outcome)")
        print(u.sort_values("dLL").head(10)[["feature", "group", "r2_d", "rho_d", "rho_r", "dLL", "dLL_lo", "dLL_hi",
                                             "perm_rank_y", "class"]].round(4).to_string())
        print(f"== {sname}: perm d top 8 / y top 8")
        pp = Pm[(Pm["slice"] == sname)]
        print(pp[pp["target"] == "d"].head(8)[["feature", "imp_mean", "folds_pos"]].round(4).to_string())
        print(pp[pp["target"] == "y"].head(8)[["feature", "imp_mean", "folds_pos"]].round(5).to_string())
        print(pp[pp["target"] == "d_SCF"].head(6)[["feature", "imp_mean", "folds_pos"]].round(4).to_string())
    print(pd.DataFrame(rows_post).round(4).to_string())
    print(pd.DataFrame(rows_scf).round(3).to_string())
    log("done")


# ============================================================================ part 2 (run with --part2)
LEAK_RISK = ["ball_z", "contact_offset", "contact_dmin", "contact_far", "contact_ok"]  # use frames >= contact


def part2():
    import sys as _s  # noqa: F401
    ex, pl = load()
    ex = build_features(ex, pl)
    del pl
    sc, SCF = load_sc(ex)
    ex = ex.merge(sc, on=KEY, how="left")
    A = ex[ex["psc"].notna() & ex["p5"].notna()].reset_index(drop=True)
    A["d"] = lg(A["psc"]) - lg(A["p5"])
    U = pd.read_csv(OUT / "step3v5_resdiag_univariate.csv")
    slices = {"all": np.ones(len(A), bool), "S1_0-10m": (A["tband"] == "0-10").to_numpy(),
              "S2_20-30m": (A["tband"] == "20-30").to_numpy(), "S3_lofted": (A["traj_obs"] == "lofted").to_numpy(),
              "S3b_cross_box": (A["lofted_type"] == "cross into the box").to_numpy(),
              "S4_header": (A["is_header"] == 1).to_numpy()}
    # (a) direction agreement: sign of f's coefficient in d ~ z + f (OLS) and in y ~ z + f (logistic), standardised f
    rows = []
    for sname, msk in slices.items():
        S = A[msk].reset_index(drop=True)
        z, d, y = S["v5_logit"].to_numpy(), S["d"].to_numpy(), S["y"].to_numpy()
        u = U[(U["slice"] == sname) & (U["class"].isin(["MISSING_INFO", "NEITHER_USES", "SC_BIAS"]))]
        for f in u["feature"]:
            if f == "v5_logit":
                continue
            x = S[f].to_numpy(float)
            x = np.where(np.isnan(x), np.nanmedian(x), x)
            x = (x - x.mean()) / (x.std() or 1)
            Xd = np.column_stack([np.ones(len(z)), z, x])
            bd = np.linalg.lstsq(Xd, d, rcond=None)[0][2]
            by = LogisticRegression(C=1e6, max_iter=1000).fit(np.column_stack([z, x]), y).coef_[0, 1]
            rows.append(dict(slice=sname, feature=f, coef_d_per_sd=bd, coef_y_per_sd=by, same_sign=np.sign(bd) == np.sign(by),
                             leak_risk=f in LEAK_RISK))
    D = pd.DataFrame(rows)
    U2 = U.merge(D, on=["slice", "feature"], how="left")
    U2["leak_risk"] = U2["feature"].isin(LEAK_RISK)
    U2.to_csv(OUT / "step3v5_resdiag_univariate.csv", index=False)
    # (b) how much of d is v5_logit alone vs the information features (GBM, OOF R2, no permutation)
    feats = [f for f in FEATS if f in A and f not in LEAK_RISK]
    g_rows = []
    for sname, msk in slices.items():
        S = A[msk].reset_index(drop=True)
        leaf = 20 if len(S) < 300 else 40
        d, fold = S["d"].to_numpy(), S["fold"].to_numpy()
        r_z, _ = gbm_d(S[["v5_logit"]].to_numpy(float), d, fold, leaf, ["v5_logit"], perm=False)
        r_noz, _ = gbm_d(S[[f for f in feats if f != "v5_logit"]].to_numpy(float), d, fold, leaf, None, perm=False)
        r_all, _ = gbm_d(S[feats].to_numpy(float), d, fold, leaf, None, perm=False)
        r_scf, _ = gbm_d(S[SCF].to_numpy(float), d, fold, leaf, None, perm=False)
        r_b, _ = gbm_d(S[[f for f in feats if f != "v5_logit"] + SCF].to_numpy(float), d, fold, leaf, None, perm=False)
        g_rows.append(dict(slice=sname, r2_d_v5logit_only=r_z, r2_d_ours_no_v5logit=r_noz, r2_d_ours_noleak=r_all,
                           r2_d_SCF=r_scf, r2_d_ours_no_v5logit_plus_SCF=r_b,
                           C4_ratio_no_v5logit=(r_b - r_noz) / r_scf if r_scf > 0 else np.nan))
    G2 = pd.DataFrame(g_rows)
    G2.to_csv(OUT / "step3v5_resdiag_gbm_split.csv", index=False)
    # (c) is difficult_pass_target a threshold on SC's own xpass?
    t_ = A["scf_player_targeted_difficult_pass_target"]
    ok = t_.notna()
    dp = dict(auc_psc_for_flag=roc_auc_score(t_[ok], -A.loc[ok, "psc"]), max_psc_flag1=A.loc[ok & (t_ == 1), "psc"].max(),
              min_psc_flag0=A.loc[ok & (t_ == 0), "psc"].min(), share_flag1=t_[ok].mean())
    # (d) global v6 proxies (pre-pass inputs only; traj_obs never used as an input)
    y, z, fold, mid = A["y"].to_numpy(), A["v5_logit"].to_numpy(), A["fold"].to_numpy(), A["match_id"].to_numpy()
    ld = A["log_dist"].to_numpy()
    pil = A["C_pi_lofted"].to_numpy(float)
    hd = A["is_header"].to_numpy(float)
    temp = np.column_stack([ld, ld ** 2, z * ld, z * ld ** 2, z * pil, pil, z * hd, hd])  # learned temperature terms
    blocks = {
        "B_lane": ["opp_min_seg_lane", "opp_n_lane_5m"],
        "C_shape": ["def_n_goalside_rec", "def_n_goalside_passer", "def_line_x"],
        "D_exec": ["ball_z_pre", "D_in_speed", "opp_n_passer_2m"],
        "E_lofted_dest": ["opp_min_d_dest", "gk_d_dest", "dest_d_goal"],
        "F_reweight_v5": ["C_time_margin", "C_tau_best_def"],
    }
    models = {"M0 recal logit": None, "M1 + temperature(dist, pi_lofted, header)": temp}
    acc = temp
    for b, fs in blocks.items():
        acc = np.hstack([acc, A[fs].to_numpy(float)])
        models[f"M1 + ... + {b}"] = acc.copy()
    for b, fs in blocks.items():  # leave-one-block-in (each block alone on top of M1)
        models[f"M1 + {b} only"] = np.hstack([temp, A[fs].to_numpy(float)])
    preds = {k: recal_oof(z, X, y, fold) for k, X in models.items()}
    rows = []
    p0 = preds["M0 recal logit"]
    for sname, msk in slices.items():
        rows.append(dict(slice=sname, model="v5 raw", **mets(A["p5"].to_numpy()[msk], y[msk])))
        rows.append(dict(slice=sname, model="SkillCorner", **mets(A["psc"].to_numpy()[msk], y[msk])))
        for k, pp in preds.items():
            dv = ll_vec(pp[msk], y[msk]) - ll_vec(A["p5"].to_numpy()[msk], y[msk])
            lo, hi = boot_ci(dv, mid[msk])
            dv0 = ll_vec(pp[msk], y[msk]) - ll_vec(p0[msk], y[msk])
            rows.append(dict(slice=sname, model=k, **mets(pp[msk], y[msk]), dLL_vs_v5=dv.mean(), lo=lo, hi=hi,
                             dLL_vs_M0=dv0.mean()))
    R = pd.DataFrame(rows)
    R.to_csv(OUT / "step3v5_resdiag_v6proxy.csv", index=False)
    pd.set_option("display.width", 250, "display.max_columns", 30, "display.max_rows", 400)
    print("difficult_pass_target vs psc:", {k: round(float(v), 4) for k, v in dp.items()})
    print(G2.round(4).to_string())
    print(D[D["slice"] != "x"].round(3).to_string())
    print(R.round(4).to_string())
    log("part2 done")


def part3():
    """C4 redone without SC features that are functions of SC's own xpass (difficult_pass_target == psc <= 0.65)."""
    ex, pl = load()
    ex = build_features(ex, pl)
    del pl
    sc, SCF = load_sc(ex)
    ex = ex.merge(sc, on=KEY, how="left")
    A = ex[ex["psc"].notna() & ex["p5"].notna()].reset_index(drop=True)
    A["d"] = lg(A["psc"]) - lg(A["p5"])
    SCF = [c for c in SCF if "difficult_pass_target" not in c]
    feats = [f for f in FEATS if f in A and f not in LEAK_RISK]
    slices = {"all": np.ones(len(A), bool), "S1_0-10m": (A["tband"] == "0-10").to_numpy(),
              "S2_20-30m": (A["tband"] == "20-30").to_numpy(), "S3_lofted": (A["traj_obs"] == "lofted").to_numpy(),
              "S3b_cross_box": (A["lofted_type"] == "cross into the box").to_numpy(),
              "S4_header": (A["is_header"] == 1).to_numpy()}
    rows = []
    for sname, msk in slices.items():
        S = A[msk].reset_index(drop=True)
        leaf = 20 if len(S) < 300 else 40
        d, y, z, fold = S["d"].to_numpy(), S["y"].to_numpy(), S["v5_logit"].to_numpy(), S["fold"].to_numpy()
        X, Xs = S[feats].to_numpy(float), S[SCF].to_numpy(float)
        r_o, _ = gbm_d(X, d, fold, leaf, perm=False)
        r_s, imp = gbm_d(Xs, d, fold, leaf, perm=True)
        r_b, _ = gbm_d(np.hstack([X, Xs]), d, fold, leaf, perm=False)
        p0 = recal_oof(z, None, y, fold)
        l0 = ll_vec(p0, y)
        ll = {}
        for k, XX in [("OURS", X), ("SCF", Xs), ("both", np.hstack([X, Xs]))]:
            pp, _ = gbm_y(XX, y, z, fold, leaf, perm=False)
            ll[k] = (ll_vec(pp, y) - l0).mean()
        top = [SCF[j] for j in np.argsort(-imp.mean(0))[:3]]
        rows.append(dict(slice=sname, n=len(S), r2_d_OURS=r_o, r2_d_SCF=r_s, r2_d_both=r_b,
                         C4_d=(r_b - r_o) / r_s if r_s > 0 else np.nan, dLL_y_OURS=ll["OURS"], dLL_y_SCF=ll["SCF"],
                         dLL_y_both=ll["both"], C4_y=(ll["both"] - ll["OURS"]) / ll["SCF"] if ll["SCF"] < 0 else np.nan,
                         top_SCF_for_d=", ".join(top)))
    R = pd.DataFrame(rows)
    R.to_csv(OUT / "step3v5_resdiag_c4_clean.csv", index=False)
    pd.set_option("display.width", 250, "display.max_columns", 30)
    print(R.round(4).to_string())


if __name__ == "__main__":
    import sys
    if "--part3" in sys.argv:
        part3()
    elif "--part2" in sys.argv:
        part2()
    else:
        main()
