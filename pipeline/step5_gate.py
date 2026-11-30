"""Step 5: EV of every option, minimal decision / execution / support outputs, and the pre-registered FAILURE GATE.

Stages:
  build   per-pass outputs for every variant and every kernel width -> outputs/cache/step5_pass_outputs.parquet
  report  bootstrap gate (G1-G3), correlations with SkillCorner, case list (G4) -> outputs/step5_*.csv, step5_gate.md
  all     both
  pictx   pi' = block D + restricted cubic spline of receiver pressure (PI_CTX_*), 5-fold OOF -> outputs/cache/
          step5_pi_ctx.parquet; with PI_CTX on, --stage final and step5_v9_turn --stage ev take pi from it

The pre-registered criteria are at the top of outputs/step5_gate.md (written before this script was run); this script
only rewrites the part below the RESULTS marker. Constants: STEP5_ block of src/analytics_cup/params.py.
"""
import _paths  # noqa: F401  (sys.path: pipeline/, pipeline/lib/, src/)
import argparse
import pickle
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from analytics_cup import params as P  # noqa: E402
from analytics_cup.config import OUTPUT_DIR  # noqa: E402

CACHE = OUTPUT_DIR / "cache"
OUT = OUTPUT_DIR
KEYS = ["match_id", "event_id"]
VARS = P.STEP5_VARIANTS.value
VNAMES = [v[0] for v in VARS]
MAIN = P.STEP5_MAIN.value
HGRID = P.STEP5_H_GRID.value
QS = P.STEP5_SUPPORT_Q.value
QMAIN = P.STEP5_SUPPORT_Q_MAIN.value
SC = P.STEP5_SC_AGGS.value


def log(m):
    print(time.strftime("%H:%M:%S"), m, flush=True)


def htag(h):
    return "inf" if not np.isfinite(h) else f"{h:g}"


# ============================================================================================ build
def load_options():
    ps = pd.read_parquet(CACHE / "step3v7_option_psuccess.parquet",
                         columns=KEYS + ["player_id", "is_receiver", "offside", "is_detected", "dist", P.STEP5_P_COL.value,
                                         "p_avail_oof", "sc_xpass_completion"]).rename(columns={P.STEP5_P_COL.value: "p"})
    vc = sorted({c for v in VARS for c in v[1:3]})
    ov = pd.read_parquet(CACHE / "step4_option_values.parquet", columns=KEYS + ["player_id"] + vc)
    o = ps.merge(ov, on=KEYS + ["player_id"], how="inner", validate="one_to_one")
    assert len(o) == len(ps) == len(ov), (len(o), len(ps), len(ov))
    nrec = o.groupby(KEYS)["is_receiver"].transform("sum")
    n_drop = o.loc[nrec != 1, KEYS].drop_duplicates().shape[0]
    o = o[nrec == 1].sort_values(KEYS + ["player_id"]).reset_index(drop=True)
    k = o.groupby(KEYS).size()
    assert k.nunique() == 1, "options per pass not constant"
    return o, int(k.iloc[0]), n_drop


def real_values():
    """Real outcome value per pass, from the passer team's perspective, for V (OOF) and the smooth zone baseline."""
    m = pd.read_parquet(CACHE / "step4_fit3_real.parquet", columns=["match_id", "frame", "player_id", "V", "Zsmooth"])
    m = m.drop_duplicates(["match_id", "frame", "player_id"])
    ps = pd.read_parquet(CACHE / "step1c_passes.parquet",
                         columns=KEYS + ["player_id", "team_id", "period", "frame", "frame_start", "minute_start",
                                         "pass_outcome", "pass_epv_total", "player_targeted_xpass_completion",
                                         "possession_epv_for_start", "ball_x", "ball_y", "x_start", "y_start",
                                         "player_targeted_id"]).rename(columns={"player_id": "passer_id"})
    rc = pd.read_parquet(CACHE / "step2c_receptions.parquet", columns=KEYS + ["rec_frame"])
    a = ps.merge(rc, on=KEYS, how="left").merge(
        m.rename(columns={"frame": "rec_frame", "player_id": "player_targeted_id", "V": "V_rec", "Zsmooth": "Z_rec"}),
        on=["match_id", "rec_frame", "player_targeted_id"], how="left")
    nx = pd.read_parquet(CACHE / "step3v5_next_possession.parquet", columns=KEYS + ["n1_player", "n1_frame", "n1_same_team"])
    a = a.merge(nx, on=KEYS, how="left").merge(
        m.rename(columns={"frame": "n1_frame", "player_id": "n1_player", "V": "V_n1", "Zsmooth": "Z_n1"}),
        on=["match_id", "n1_frame", "n1_player"], how="left")
    succ = (a["pass_outcome"] == "successful").to_numpy()
    sgn = np.where(a["n1_same_team"].astype("boolean").fillna(False).to_numpy(bool), 1.0, -1.0)
    sgn = np.where(a["n1_same_team"].isna().to_numpy(), np.nan, sgn)
    a["real_V"] = np.where(succ, a["V_rec"], sgn * a["V_n1"])
    a["real_Z"] = np.where(succ, a["Z_rec"], sgn * a["Z_n1"])
    a["real_src"] = np.where(succ, "reception", np.where(sgn > 0, "next_same_team", "next_opponent"))
    a["succ"] = succ.astype(float)
    a["xpass"] = a["player_targeted_xpass_completion"]
    a["succ_minus_xpass"] = a["succ"] - a["xpass"]
    bx = a["ball_x"].fillna(a["x_start"])
    by = a["ball_y"].fillna(a["y_start"])
    a["ball_x_ctx"], a["ball_absy"] = bx, by.abs()
    return a


def percentile(EV, dist, ci, W_extra, h):
    n, k = EV.shape
    r = np.arange(n)
    if np.isfinite(h):
        W = np.exp(-0.5 * ((dist - dist[r, ci][:, None]) / h) ** 2)
    else:
        W = np.ones_like(EV)
    W = W * W_extra
    W[r, ci] = 0.0
    evc = EV[r, ci][:, None]
    cmp = (EV < evc) + P.STEP5_TIE_CREDIT.value * (EV == evc)
    sw = W.sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(sw > 0, (W * cmp).sum(1) / sw, np.nan)


def oof_quantile(X, y, folds, q):
    from sklearn.ensemble import HistGradientBoostingRegressor
    pred = np.full(len(y), np.nan)
    ok = np.isfinite(X).all(1) & np.isfinite(y)
    for f in np.unique(folds):
        tr, te = ok & (folds != f), np.isfinite(X).all(1) & (folds == f)
        mdl = HistGradientBoostingRegressor(loss="quantile", quantile=q, random_state=P.STEP5_SEED.value,
                                            **P.STEP5_QREG.value)
        mdl.fit(X[tr], y[tr])
        pred[te] = mdl.predict(X[te])
    return pred


def stage_build():
    t0 = time.perf_counter()
    o, K, n_drop = load_options()
    log(f"options {len(o)}, K={K}, passes {len(o) // K}, dropped passes without exactly one receiver {n_drop}")
    a = real_values()
    pk = o[KEYS].iloc[::K].reset_index(drop=True)
    pas = pk.merge(a, on=KEYS, how="left", validate="one_to_one")
    n = len(pk)
    R = lambda c: o[c].to_numpy(float).reshape(n, K)  # noqa: E731
    dist, p, isrec = R("dist"), R("p"), R("is_receiver").astype(bool)
    pav = np.nan_to_num(R("p_avail_oof"), nan=0.0)
    offs = R("offside").astype(bool)
    ci = isrec.argmax(1)
    rr = np.arange(n)
    folds_map = pd.read_csv(OUT / P.STEP4_FOLDS_CSV.value).set_index("match_id")["fold"]
    folds = pas["match_id"].map(folds_map).to_numpy()
    assert np.isfinite(folds).all()
    X = pas[["ball_x_ctx", "ball_absy"]].to_numpy(float)
    out = pas[KEYS + ["passer_id", "team_id", "period", "frame", "frame_start", "minute_start", "pass_outcome", "succ",
                      "pass_epv_total", "xpass", "succ_minus_xpass", "possession_epv_for_start", "ball_x_ctx",
                      "ball_absy", "real_src"]].copy()
    out["fold"] = folds
    out["chosen_player"] = o["player_id"].to_numpy().reshape(n, K)[rr, ci]
    out["dist_chosen"], out["p_chosen"] = dist[rr, ci], p[rr, ci]
    # viable level: OOF conditional median of the p of chosen options (shared by all variants)
    tau = oof_quantile(X, p[rr, ci], folds, P.STEP5_VIABLE_Q.value)
    nviab = (p >= tau[:, None]).sum(1).astype(float)
    nviab_ref = oof_quantile(X, nviab, folds, P.STEP5_AHOGADO_Q.value)
    out["tau_viable"], out["n_viable"], out["n_viable_ref"] = tau, nviab, nviab_ref
    opt_cols = {"match_id": o["match_id"].to_numpy(), "event_id": o["event_id"].to_numpy(),
                "player_id": o["player_id"].to_numpy(), "is_receiver": isrec.ravel(), "dist": dist.ravel(),
                "p": p.ravel(), "viable": (p >= tau[:, None]).ravel()}
    for name, cs, cl, sg in VARS:
        EV = p * R(cs) + (1 - p) * sg * R(cl)
        opt_cols[f"EV_{name}"] = EV.ravel()
        out[f"EV_chosen_{name}"] = EV[rr, ci]
        bj = EV.argmax(1)
        out[f"maxEV_{name}"] = EV[rr, bj]
        out[f"best_player_{name}"] = o["player_id"].to_numpy().reshape(n, K)[rr, bj]
        out[f"best_dist_{name}"] = dist[rr, bj]
        out[f"chosen_is_best_{name}"] = (bj == ci).astype(float)
        for h in HGRID:
            out[f"pct_{name}_h{htag(h)}"] = percentile(EV, dist, ci, 1.0, h)
            out[f"pctav_{name}_h{htag(h)}"] = percentile(EV, dist, ci, pav, h)
            out[f"pctno_{name}_h{htag(h)}"] = percentile(EV, dist, ci, (~offs).astype(float), h)
        real = pas["real_Z" if name == "zone" else "real_V"].to_numpy(float)
        out[f"real_{name}"] = real
        out[f"exec_{name}"] = real - EV[rr, ci]
        for q in QS:
            ref = oof_quantile(X, EV[rr, bj], folds, q)
            out[f"ref_{name}_q{q:g}"] = ref
            v = np.where(np.isfinite(ref), (EV[rr, bj] < ref).astype(float), np.nan)
            out[f"verdict_{name}_q{q:g}"] = v
            out[f"ahogado_{name}_q{q:g}"] = np.where(v == 1, (nviab < nviab_ref).astype(float), np.nan)
            opt_cols[f"good_{name}_q{q:g}"] = np.where(np.isfinite(ref)[:, None], (EV >= ref[:, None]), np.nan).ravel()
        log(f"variant {name} done")
    out.to_parquet(CACHE / "step5_pass_outputs.parquet")
    oc = pd.DataFrame(opt_cols)
    oc = oc.merge(out[KEYS + ["period", "team_id"]], on=KEYS, how="left")
    oc.to_parquet(CACHE / "step5_option_outputs.parquet")
    log(f"build done in {time.perf_counter() - t0:.0f} s; real value coverage "
        f"{np.isfinite(out[f'real_{MAIN}']).mean():.4f}")


# ============================================================================================ bootstrap engine
class Engine:
    def __init__(self, match_ids, players):
        self.mu = np.unique(match_ids)
        self.pu = np.unique(players)
        rng = np.random.default_rng(P.STEP5_SEED.value)
        B, nM = P.STEP5_BOOT_B.value, len(self.mu)
        self.mult = np.ones((B + 1, nM))
        for b in range(B):
            self.mult[b + 1] = np.bincount(rng.choice(nM, nM), minlength=nM)

    def halves(self, df, split):
        """Half index (0/1) per unit row; NaN when the unit cannot be split (odd/even with one match)."""
        if split == "period":
            return np.where(df["period"].to_numpy() == 1, 0.0, np.where(df["period"].to_numpy() == 2, 1.0, np.nan))
        pm = df[["pl", "match_id"]].drop_duplicates().sort_values(["pl", "match_id"])
        pm["r"] = pm.groupby("pl").cumcount()
        pm["nm"] = pm.groupby("pl")["match_id"].transform("size")
        d = df[["pl", "match_id"]].merge(pm, on=["pl", "match_id"], how="left")
        return np.where(d["nm"].to_numpy() >= 2, (d["r"].to_numpy() % 2).astype(float), np.nan)

    def agg(self, df, cols, split):
        """Weighted half sums / counts per player for each column, for every bootstrap replicate."""
        d = df.copy()
        d["pl"] = np.searchsorted(self.pu, d["player"].to_numpy())
        d["half"] = self.halves(d, split)
        d = d[np.isfinite(d["half"])]
        d["mi"] = np.searchsorted(self.mu, d["match_id"].to_numpy())
        d["ph"] = d["pl"] * 2 + d["half"].astype(int)
        nph = len(self.pu) * 2
        res, unit_n = {}, None
        for c in cols:
            x = d[c].to_numpy(float)
            ok = np.isfinite(x)
            g = pd.DataFrame({"mi": d["mi"].to_numpy()[ok], "ph": d["ph"].to_numpy()[ok], "x": x[ok]}).groupby(
                ["mi", "ph"])["x"].agg(["sum", "size"]).reset_index()
            A = sparse.csr_matrix((np.ones(len(g)), (np.arange(len(g)), g["ph"].to_numpy())), shape=(len(g), nph))
            Wc = self.mult[:, g["mi"].to_numpy()]
            S = np.asarray((Wc * g["sum"].to_numpy()) @ A).reshape(-1, len(self.pu), 2)
            N = np.asarray((Wc * g["size"].to_numpy().astype(float)) @ A).reshape(-1, len(self.pu), 2)
            res[c] = (S, N)
        # unweighted original counts of the unit (all rows), for the learned n_min
        cnt = d.groupby(["pl", "half"]).size().unstack()
        unit_n = cnt.dropna().to_numpy().ravel() if cnt.shape[1] == 2 else np.array([])
        return res, unit_n

    @staticmethod
    def scores(SN, nmin, Nref=None):
        S, N = SN
        Nv = N if Nref is None else Nref
        with np.errstate(invalid="ignore", divide="ignore"):
            H = S / N
            valid = (Nv >= nmin).all(2) & (N > 0).all(2)
            F = S.sum(2) / N.sum(2)
        H = np.where(valid[:, :, None], H, np.nan)
        F = np.where(valid, F, np.nan)
        return H[:, :, 0], H[:, :, 1], F


def rowcorr(X, Y):
    m = np.isfinite(X) & np.isfinite(Y)
    n = m.sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        mx = np.where(m, X, 0).sum(1) / n
        my = np.where(m, Y, 0).sum(1) / n
        dx = np.where(m, X - mx[:, None], 0)
        dy = np.where(m, Y - my[:, None], 0)
        r = (dx * dy).sum(1) / np.sqrt((dx ** 2).sum(1) * (dy ** 2).sum(1))
    return np.where(n >= 5, r, np.nan)


def rowspear(X, Y):
    out = np.full(X.shape[0], np.nan)
    for b in range(X.shape[0]):
        m = np.isfinite(X[b]) & np.isfinite(Y[b])
        if m.sum() >= 5:
            out[b] = np.corrcoef(rankdata(X[b, m]), rankdata(Y[b, m]))[0, 1]
    return out


def sb(r):
    return 2 * r / (1 + r)


def ci(rep):
    a = (1 - P.STEP5_CI_LEVEL.value) / 2
    lo, hi = np.nanquantile(rep[1:], [a, 1 - a])
    return float(rep[0]), float(lo), float(hi)


def nvalid(H1, H2):
    return int((np.isfinite(H1[0]) & np.isfinite(H2[0])).sum())


def ols_resid(Y, X):
    Xd = np.column_stack([np.ones(len(Y)), X])
    beta, *_ = np.linalg.lstsq(Xd, Y, rcond=None)
    return Y - Xd @ beta


def r2_oof(y, X, rng):
    n = len(y)
    k = P.STEP5_G1_CV.value
    if n < 3 * k:
        return np.nan
    perm = rng.permutation(n)
    fold = np.empty(n, int)
    fold[perm] = np.arange(n) % k
    pred = np.empty(n)
    Xd = np.column_stack([np.ones(n), X])
    for f in range(k):
        tr = fold != f
        beta, *_ = np.linalg.lstsq(Xd[tr], y[tr], rcond=None)
        pred[~tr] = Xd[~tr] @ beta
    return 1 - np.sum((y - pred) ** 2) / np.sum((y - y.mean()) ** 2)


# ============================================================================================ report
def md(df, d=4):
    def f(x):
        if isinstance(x, (float, np.floating)):
            return "" if not np.isfinite(x) else f"{x:.{d}g}"
        return str(x)
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(f(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join(lines)


def stage_report():
    t0 = time.perf_counter()
    ps = pd.read_parquet(CACHE / "step5_pass_outputs.parquet")
    oc = pd.read_parquet(CACHE / "step5_option_outputs.parquet")
    # all 10 teammates (receiver included) are off-ball options at the pass
    ps["player"] = ps["passer_id"]
    oc["player"] = oc["player_id"]
    eng = Engine(ps["match_id"].to_numpy(), np.concatenate([ps["player"].to_numpy(), oc["player"].to_numpy()]))
    rng = np.random.default_rng(P.STEP5_SEED.value)
    learned, rel_rows, prof_rows, g_rows = [], [], [], []

    # ---------------------------------------------------------------- n_min (learned) per unit and split
    nmins = {}
    for split in ("period", "oddeven"):
        _, un_p = eng.agg(ps.assign(one=1.0), ["one"], split)
        _, un_o = eng.agg(oc.assign(one=1.0), ["one"], split)
        for unit, un in (("passer", un_p), ("offball", un_o)):
            u = un.reshape(-1, 2).min(1) if len(un) else un
            for qq in P.STEP5_NMIN_QS.value:
                v = float(np.ceil(np.quantile(u, qq)))
                nmins[(unit, split, qq)] = v
                learned.append({"name": f"STEP5_LEARNED_NMIN_{unit}_{split}_q{qq:g}", "tag": "LEARNED", "value": v,
                                "why": f"quantile {qq:g} of per-player min(half count), {len(u)} players in both halves"})
    QN = P.STEP5_NMIN_QS.value
    QN_MAIN = 0.5

    def rel_of(SN, nmin):
        H1, H2, _ = Engine.scores(SN, nmin)
        return sb(rowcorr(H1, H2)), nvalid(H1, H2)

    # ---------------------------------------------------------------- SC aggregates (passer unit)
    sc_agg = {"period": eng.agg(ps, list(SC), "period")[0]}

    def one(df, col, sp):
        return eng.agg(df, [col], sp)[0][col]

    hstar = {}
    for name in VNAMES:
        log(f"variant {name}")
        pcols = [f"pct_{name}_h{htag(h)}" for h in HGRID]
        ex = f"exec_{name}"
        nm = nmins[("passer", "period", QN_MAIN)]
        # kernel-width profile (main split, main n_min)
        rels = {}
        for h, c in zip(HGRID, pcols):
            r, nv = rel_of(one(ps, c, "period"), nm)
            rels[h] = r
            e = ci(r)
            prof_rows.append({"variant": name, "h": htag(h), "rel_SB": e[0], "lo": e[1], "hi": e[2], "n_players": nv})
        hs = max(HGRID, key=lambda h: rels[h][0] if np.isfinite(rels[h][0]) else -np.inf)
        hstar[name] = hs
        dflat = ci(rels[hs] - rels[np.inf])
        flat = bool(dflat[1] <= 0 <= dflat[2])
        learned.append({"name": f"STEP5_LEARNED_H_{name}", "tag": "LEARNED", "value": htag(hs),
                        "why": f"argmax reliability; rel(h*)-rel(inf) = {dflat[0]:.4f} [{dflat[1]:.4f}; {dflat[2]:.4f}]; "
                               f"flat={flat}"})
        prof_rows.append({"variant": name, "h": f"h*={htag(hs)} minus inf", "rel_SB": dflat[0], "lo": dflat[1],
                          "hi": dflat[2], "n_players": np.nan})
        # p_avail and no-offside sensitivities at h*
        dav = ci(rel_of(one(ps, f"pctav_{name}_h{htag(hs)}", "period"), nm)[0] - rels[hs])
        dno = ci(rel_of(one(ps, f"pctno_{name}_h{htag(hs)}", "period"), nm)[0] - rels[hs])
        learned.append({"name": f"STEP5_LEARNED_AVAIL_ADOPTED_{name}", "tag": "LEARNED",
                        "value": bool(dav[1] > 0), "why": f"rel(avail-weighted) - rel(main) = {dav[0]:.4f} "
                                                         f"[{dav[1]:.4f}; {dav[2]:.4f}]"})
        g_rows.append({"variant": name, "criterion": "sens: rel(p_avail-weighted) - rel(main), h*", "value": dav[0],
                       "lo": dav[1], "hi": dav[2], "pass": np.nan})
        g_rows.append({"variant": name, "criterion": "sens: rel(no offside options) - rel(main), h*", "value": dno[0],
                       "lo": dno[1], "hi": dno[2], "pass": np.nan})
        # off-ball support scores
        ocol = [f"good_{name}_q{q:g}" for q in QS]
        oc2 = oc.merge(ps[KEYS + [f"verdict_{name}_q{q:g}" for q in QS]], on=KEYS, how="left")
        tcol = [f"verdict_{name}_q{QMAIN:g}"]
        # ---------------------------------------------------------------- G2 reliability table
        outputs = [("decision h*", "passer", ps, f"pct_{name}_h{htag(hs)}"),
                   ("decision h=inf", "passer", ps, f"pct_{name}_hinf"),
                   ("execution", "passer", ps, ex)]
        outputs += [(f"support own q={q:g}", "offball", oc2, f"good_{name}_q{q:g}") for q in QS]
        outputs += [(f"support team-rate q={QMAIN:g}", "offball", oc2, tcol[0])]
        relmain, keep = {}, {}
        for lab, unit, dfu, col in outputs:
            for sp in ("period", "oddeven"):
                snc = one(dfu, col, sp)
                if sp == "period" and lab in ("decision h*", "execution", f"support own q={QMAIN:g}"):
                    keep[lab] = snc
                for qq in QN:
                    r, nv = rel_of(snc, nmins[(unit, sp, qq)])
                    e = ci(r)
                    rel_rows.append({"variant": name, "output": lab, "split": sp, "nmin_q": qq,
                                     "nmin": nmins[(unit, sp, qq)], "n_players": nv, "rel_SB": e[0], "lo": e[1],
                                     "hi": e[2], "pass": e[1] > 0})
                    if sp == "period" and qq == QN_MAIN:
                        relmain[lab] = (e, r)
        for lab in ("decision h*", "execution", f"support own q={QMAIN:g}"):
            e = relmain[lab][0]
            g_rows.append({"variant": name, "criterion": f"G2 rel {lab}", "value": e[0], "lo": e[1], "hi": e[2],
                           "pass": e[1] > 0})
        e = relmain["decision h=inf"][0]
        g_rows.append({"variant": name, "criterion": "G2 rel decision h=inf (no selection, info)", "value": e[0],
                       "lo": e[1], "hi": e[2], "pass": e[1] > 0})
        # ---------------------------------------------------------------- G1 and G3 (main split, main n_min)
        dcol = f"pct_{name}_h{htag(hs)}"
        Nref = keep["decision h*"][1]
        D1, D2, DF = Engine.scores(keep["decision h*"], nm)
        A = {c: Engine.scores(sc_agg["period"][c], nm, Nref=Nref) for c in SC}
        E1x, E2x, EFx = Engine.scores(keep["execution"], nm)
        Bp1 = D1.shape[0]
        r2, g1b = np.full(Bp1, np.nan), np.full(Bp1, np.nan)
        for b in range(Bp1):
            Xf = np.column_stack([A[c][2][b] for c in SC])
            ok = np.isfinite(DF[b]) & np.isfinite(Xf).all(1)
            r2[b] = r2_oof(DF[b][ok], Xf[ok], np.random.default_rng(P.STEP5_SEED.value + b))
            X1 = np.column_stack([A[c][0][b] for c in SC])
            X2 = np.column_stack([A[c][1][b] for c in SC])
            ok2 = np.isfinite(D1[b]) & np.isfinite(D2[b]) & np.isfinite(X1).all(1) & np.isfinite(X2).all(1)
            if ok2.sum() >= 10:
                e1, e2 = ols_resid(D1[b][ok2], X1[ok2]), ols_resid(D2[b][ok2], X2[ok2])
                g1b[b] = sb(np.corrcoef(e1, e2)[0, 1])
        reld = relmain["decision h*"][1]
        g1a = ci(reld - r2)
        e_r2 = ci(r2)
        e_g1b = ci(g1b)
        g_rows += [{"variant": name, "criterion": "G1 R2_oof(decision ~ SC aggregates)", "value": e_r2[0],
                    "lo": e_r2[1], "hi": e_r2[2], "pass": e_r2[2] < 1},
                   {"variant": name, "criterion": "G1a rel(decision) - R2_oof", "value": g1a[0], "lo": g1a[1],
                    "hi": g1a[2], "pass": g1a[1] > 0},
                   {"variant": name, "criterion": "G1b rel(decision residualised on SC)", "value": e_g1b[0],
                    "lo": e_g1b[1], "hi": e_g1b[2], "pass": e_g1b[1] > 0}]
        for scn in ("pass_epv_total", "succ_minus_xpass"):
            S1, S2, _ = A[scn]
            ro, rs = rowspear(D1, D2), rowspear(S1, S2)
            rx = 0.5 * (rowspear(D1, S2) + rowspear(D2, S1))
            d = np.sqrt(np.clip(ro, 0, None) * np.clip(rs, 0, None)) - rx
            ed = ci(d)
            for lab, v in (("rho_ours split-half", ro), (f"rho_SC split-half [{scn}]", rs),
                           (f"rho_cross ours-SC [{scn}]", rx)):
                e = ci(v)
                g_rows.append({"variant": name, "criterion": f"G3 info: {lab}", "value": e[0], "lo": e[1],
                               "hi": e[2], "pass": np.nan})
            g_rows.append({"variant": name, "criterion": f"G3{'' if scn == 'pass_epv_total' else ' (xPass, info)'} "
                                                         f"d = ceiling - rho_cross [{scn}]",
                           "value": ed[0], "lo": ed[1], "hi": ed[2], "pass": ed[1] > 0})
        # ---------------------------------------------------------------- player-level correlations (full scores)
        Oo1, Oo2, OoF = Engine.scores(keep[f"support own q={QMAIN:g}"], nmins[("offball", "period", QN_MAIN)])
        # support score aligned on players (off-ball unit) vs passer SC aggregates
        for lab, F in (("decision", DF), ("execution", EFx), ("support own", OoF)):
            for c in SC:
                e = ci(rowspear(F, A[c][2]) if lab != "support own" else rowspear(F, Engine.scores(
                    sc_agg["period"][c], 1)[2]))
                g_rows.append({"variant": name, "criterion": f"corr player: {lab} vs {c}", "value": e[0], "lo": e[1],
                               "hi": e[2], "pass": np.nan})
        e = ci(rowspear(DF, EFx))
        g_rows.append({"variant": name, "criterion": "corr player: decision vs execution", "value": e[0], "lo": e[1],
                       "hi": e[2], "pass": np.nan})

    rel = pd.DataFrame(rel_rows)
    prof = pd.DataFrame(prof_rows)
    gate = pd.DataFrame(g_rows)
    rel.to_csv(OUT / "step5_reliability.csv", index=False)
    prof.to_csv(OUT / "step5_kernel_profile.csv", index=False)
    gate.to_csv(OUT / "step5_gate_results.csv", index=False)

    # ---------------------------------------------------------------- pass-level correlations
    log("pass-level correlations")
    mi = ps["match_id"].to_numpy()
    mu = np.unique(mi)
    idx = {u: np.flatnonzero(mi == u) for u in mu}
    brng = np.random.default_rng(P.STEP5_SEED.value)
    draws = [np.concatenate([idx[u] for u in brng.choice(mu, len(mu))]) for _ in range(P.STEP5_BOOT_B.value)]

    def spear(a, b):
        m = np.isfinite(a) & np.isfinite(b)
        return np.corrcoef(rankdata(a[m]), rankdata(b[m]))[0, 1]

    pc_rows = []
    for name in VNAMES:
        hs = hstar[name]
        outs = {"decision pct": ps[f"pct_{name}_h{htag(hs)}"], "execution": ps[f"exec_{name}"],
                "EV chosen": ps[f"EV_chosen_{name}"], "max EV": ps[f"maxEV_{name}"],
                "verdict q0.1": ps[f"verdict_{name}_q{QMAIN:g}"]}
        for ol, ov in outs.items():
            for c in ("pass_epv_total", "xpass", "possession_epv_for_start"):
                a_, b_ = ov.to_numpy(float), ps[c].to_numpy(float)
                est = spear(a_, b_)
                if name == MAIN:
                    reps = np.array([spear(a_[d], b_[d]) for d in draws])
                    lo, hi = np.nanquantile(reps, [(1 - P.STEP5_CI_LEVEL.value) / 2, 1 - (1 - P.STEP5_CI_LEVEL.value) / 2])
                else:
                    lo = hi = np.nan
                pc_rows.append({"variant": name, "output": ol, "sc": c, "spearman": est, "lo": lo, "hi": hi,
                                "n": int((np.isfinite(a_) & np.isfinite(b_)).sum())})
    for v in VNAMES:
        if v != MAIN:
            pc_rows.append({"variant": f"{MAIN} vs {v}", "output": "decision pct", "sc": "(same output, other V)",
                            "spearman": spear(ps[f"pct_{MAIN}_h{htag(hstar[MAIN])}"].to_numpy(float),
                                              ps[f"pct_{v}_h{htag(hstar[v])}"].to_numpy(float)),
                            "lo": np.nan, "hi": np.nan, "n": len(ps)})
            pc_rows.append({"variant": f"{MAIN} vs {v}", "output": "execution", "sc": "(same output, other V)",
                            "spearman": spear(ps[f"exec_{MAIN}"].to_numpy(float), ps[f"exec_{v}"].to_numpy(float)),
                            "lo": np.nan, "hi": np.nan, "n": len(ps)})
    pcorr = pd.DataFrame(pc_rows)
    pcorr.to_csv(OUT / "step5_pass_correlations.csv", index=False)

    # ---------------------------------------------------------------- descriptives
    de_rows = []
    for name in VNAMES:
        hs = hstar[name]
        de_rows.append({"variant": name, "h*": htag(hs),
                        "mean pct (h*)": ps[f"pct_{name}_h{htag(hs)}"].mean(),
                        "share chosen = max EV": ps[f"chosen_is_best_{name}"].mean(),
                        "mean EV chosen": ps[f"EV_chosen_{name}"].mean(), "mean max EV": ps[f"maxEV_{name}"].mean(),
                        "mean real": ps[f"real_{name}"].mean(), "mean execution": ps[f"exec_{name}"].mean(),
                        "sd execution": ps[f"exec_{name}"].std(),
                        **{f"verdict rate q{q:g}": ps[f"verdict_{name}_q{q:g}"].mean() for q in QS},
                        **{f"ahogado share of verdicts q{q:g}": ps[f"ahogado_{name}_q{q:g}"].mean() for q in QS}})
    desc = pd.DataFrame(de_rows)
    desc.to_csv(OUT / "step5_descriptives.csv", index=False)
    src = ps["real_src"].value_counts(dropna=False).rename_axis("real_src").reset_index()

    # ---------------------------------------------------------------- G4 case list (main variant)
    hs = hstar[MAIN]
    pc_ = f"pct_{MAIN}_h{htag(hs)}"
    crng = np.random.default_rng(P.STEP5_SEED.value)
    kcase = P.STEP5_CASES_PER_STRATUM.value
    frac = 0.05  # TABLE_ONLY: tails from which cases are sampled
    strata = {"decision top 5%": ps[pc_] >= ps[pc_].quantile(1 - frac),
              "decision bottom 5%": ps[pc_] <= ps[pc_].quantile(frac),
              "execution top 5%": ps[f"exec_{MAIN}"] >= ps[f"exec_{MAIN}"].quantile(1 - frac),
              "execution bottom 5%": ps[f"exec_{MAIN}"] <= ps[f"exec_{MAIN}"].quantile(frac),
              "support verdict ahogado": ps[f"ahogado_{MAIN}_q{QMAIN:g}"] == 1,
              "support verdict yermo": ps[f"ahogado_{MAIN}_q{QMAIN:g}"] == 0}
    cases = []
    for lab, msk in strata.items():
        cand = np.flatnonzero(msk.fillna(False).to_numpy())
        pick = crng.choice(cand, min(kcase, len(cand)), replace=False) if len(cand) else []
        for i in pick:
            r = ps.iloc[i]
            cases.append({"stratum": lab, "match_id": r["match_id"], "event_id": r["event_id"], "period": r["period"],
                          "minute": r["minute_start"], "frame_contact": r["frame"], "frame_start": r["frame_start"],
                          "passer_id": r["passer_id"], "chosen_player": r["chosen_player"],
                          "outcome": r["pass_outcome"], "dist_chosen": r["dist_chosen"], "p_chosen": r["p_chosen"],
                          "EV_chosen": r[f"EV_chosen_{MAIN}"], "decision_pct": r[pc_],
                          "best_player": r[f"best_player_{MAIN}"], "best_dist": r[f"best_dist_{MAIN}"],
                          "max_EV": r[f"maxEV_{MAIN}"], "ref_q0.1": r[f"ref_{MAIN}_q{QMAIN:g}"],
                          "n_viable": r["n_viable"], "n_viable_ref": r["n_viable_ref"], "real_value": r[f"real_{MAIN}"],
                          "execution": r[f"exec_{MAIN}"], "sc_pass_epv_total": r["pass_epv_total"],
                          "sc_xpass": r["xpass"]})
    cases = pd.DataFrame(cases)
    cases.to_csv(OUT / "step5_cases_for_video.csv", index=False)
    # support attribution (descriptive): every off-ball candidate of every main-verdict pass
    vk = ps.loc[ps[f"verdict_{MAIN}_q{QMAIN:g}"] == 1, KEYS + ["passer_id", "period", "minute_start", "frame",
                                                               f"ahogado_{MAIN}_q{QMAIN:g}",
                                                               f"ref_{MAIN}_q{QMAIN:g}"]]
    att = oc.merge(vk, on=KEYS + ["period"], how="inner")[
        KEYS + ["passer_id", "period", "minute_start", "frame", f"ahogado_{MAIN}_q{QMAIN:g}", "player_id",
                "is_receiver", "dist", "p", "viable", f"EV_{MAIN}", f"ref_{MAIN}_q{QMAIN:g}"]]
    att = att.sort_values(KEYS + ["dist"])
    att.to_csv(OUT / "step5_support_attribution.csv", index=False)

    # ---------------------------------------------------------------- constants
    reg = pd.DataFrame([r for r in P.registry() if r["name"].startswith("STEP5_")])
    pd.concat([reg, pd.DataFrame(learned)], ignore_index=True).to_csv(OUT / "step5_constants.csv", index=False)

    # ---------------------------------------------------------------- markdown (results part only)
    def gpick(crit_prefix):
        return gate[gate["criterion"].str.startswith(crit_prefix)]
    summ = gate[gate["criterion"].str.match(r"^G[123]")].copy()
    summ = summ[~summ["criterion"].str.contains("info")]
    verdict_lines = []
    for name in VNAMES:
        g = summ[summ["variant"] == name].set_index("criterion")["pass"]
        g1 = bool(g.get("G1a rel(decision) - R2_oof", False)) and bool(g.get("G1b rel(decision residualised on SC)", False))
        g2 = {k.replace("G2 rel ", ""): bool(v) for k, v in g.items() if k.startswith("G2 rel")}
        g3 = bool(g[[k for k in g.index if k.startswith("G3 d")]].all())
        if g1 and all(g2.values()) and g3:
            vd = "CONTINUE (pending G4 video review)"
        elif any(g2.values()):
            vd = "REORIENT"
        else:
            vd = "STOP"
        if not g2.get("decision h*", False) and not g1 and not g3 and not any(
                v for k, v in g2.items() if k != "decision h*"):
            vd = "STOP"
        verdict_lines.append(f"- **{name}**: G1 {'PASS' if g1 else 'FAIL'}; G2 "
                             + ", ".join(f"{k} {'PASS' if v else 'FAIL'}" for k, v in g2.items())
                             + f"; G3 {'PASS' if g3 else 'FAIL'} -> **{vd}**")
    relm = rel[(rel["split"] == "period") & (rel["nmin_q"] == 0.5)]
    txt = [f"\n_Results generated {time.strftime('%Y-%m-%d %H:%M')} by `pipeline/step5_gate.py --stage report`. "
           "Every number below is [MEASURED] from `outputs/step5_*.csv`._\n",
           "## 1. Definitions as implemented\n",
           "- EV_j = p_j V_success_j + (1 − p_j) V_loss_j per option (10 teammates per pass); p = step3v7 C7 OOF "
           "calibrated `p`; V from `step4_option_values.parquet`: **(ii) = `V_*_ii2`** (the step 4 v2 refit, without "
           "density kernel, of the accepted constant-velocity variant; the current V), (iii) = `V_*_iii`, (i) = "
           "`V_*_i2`, zone = `Zsmooth_*_v2` (smooth zone baseline at the iii destination / loss point; loss column "
           "sign-flipped here).",
           "- Decision = weighted mid-rank percentile of the chosen option's EV among the other 9 options, Gaussian "
           "weights in |dist_j − dist_chosen| with learned width h* (∞ = unweighted).",
           "- Execution = real value − EV_chosen; real value = OOF V (zone: OOF Zsmooth) at the step 2c reception state "
           "for successful passes; otherwise the next player_possession state, +V if the passer's team keeps it, −V if "
           "the opponent has it.",
           "- Support: verdict = max EV < OOF conditional q-quantile of max EV given ball (x, |y|); viable line = p ≥ "
           "OOF conditional median of chosen-option p; ahogado = verdict and n_viable < OOF conditional median of "
           "n_viable; yermo = other verdicts. Player support score = share of passes (as off-ball option) in which his "
           "option's EV clears the reference.",
           "\nReal value source counts:\n", md(src),
           "\n## 2. Descriptives\n", md(desc),
           "\n## 3. Kernel width: reliability profile (decision, main split, main n_min)\n", md(prof),
           "\nLearned constants:\n", md(pd.DataFrame(learned)[["name", "value", "why"]]),
           "\n## 4. Gate results per criterion and variant\n",
           md(summ[["variant", "criterion", "value", "lo", "hi", "pass"]]),
           "\nInformational rows (G3 components, sensitivities):\n",
           md(gate[gate["criterion"].str.contains("info|sens")][["variant", "criterion", "value", "lo", "hi"]]),
           "\n### G2 sensitivity: all splits and n_min levels\n",
           md(rel[["variant", "output", "split", "nmin_q", "nmin", "n_players", "rel_SB", "lo", "hi", "pass"]]),
           "\n## 5. Correlations with SkillCorner\n",
           "Player level (Spearman of full-sample player scores, main split's valid players):\n",
           md(gpick("corr player")[["variant", "criterion", "value", "lo", "hi"]]),
           "\nPass level (Spearman; CI only for the main variant):\n", md(pcorr),
           "\n## 6. G4 case list for video review\n",
           "`outputs/step5_cases_for_video.csv` (stratified; `frame_contact` = decision frame of step 1c). "
           "Support attribution for every main-verdict pass (all off-ball candidates with distance, p, EV, viable): "
           "`outputs/step5_support_attribution.csv`.\n", md(cases[["stratum", "match_id", "event_id", "period", "minute",
                                                                  "frame_contact", "decision_pct", "execution",
                                                                  "n_viable"]]),
           "\n## 7. Verdict per pre-registered rule\n", "\n".join(verdict_lines),
           f"\n\n_Report stage runtime {time.perf_counter() - t0:.0f} s._\n"]
    mdp = OUT / "step5_gate.md"
    head = mdp.read_text(encoding="utf-8")
    marker = "<!-- RESULTS BELOW ARE WRITTEN BY pipeline/step5_gate.py --stage report -->"
    hand = "<!-- HAND-WRITTEN NOTES BELOW (kept by --stage report) -->"
    notes = hand + head.split(hand, 1)[1] if hand in head else ""
    head = head.split(marker)[0] + marker + "\n"
    mdp.write_text(head + "\n".join(txt) + ("\n" + notes if notes else ""), encoding="utf-8")
    log(f"report done in {time.perf_counter() - t0:.0f} s")


def stage_diag():
    """Post-hoc diagnostic (NOT part of the pre-registered gate): how much of the reliable player-level decision and
    support signal is role / pitch zone? Residual split-half reliability after OLS on zone covariates, per half."""
    ps = pd.read_parquet(CACHE / "step5_pass_outputs.parquet")
    oc = pd.read_parquet(CACHE / "step5_option_outputs.parquet")
    ox = pd.read_parquet(CACHE / "step2c_options.parquet", columns=KEYS + ["player_id", "x"])
    oc = oc.merge(ox, on=KEYS + ["player_id"], how="left")
    ps["player"], oc["player"] = ps["passer_id"], oc["player_id"]
    eng = Engine(ps["match_id"].to_numpy(), np.concatenate([ps["player"].to_numpy(), oc["player"].to_numpy()]))
    cons = pd.read_csv(OUT / "step5_constants.csv").set_index("name")["value"]
    rows = []
    for name in VNAMES:
        hs = cons[f"STEP5_LEARNED_H_{name}"]
        jobs = [("decision", ps, f"pct_{name}_h{hs}", "passer", [["ball_x_ctx"], ["ball_x_ctx", "dist_chosen"],
                                                                  ["ball_x_ctx", "dist_chosen", "xpass"]]),
                ("support own", oc, f"good_{name}_q{QMAIN:g}", "offball", [["x"], ["x", "dist"]])]
        for lab, dfu, col, unit, covsets in jobs:
            nm = float(cons[f"STEP5_LEARNED_NMIN_{unit}_period_q0.5"])
            allc = sorted({c for cs in covsets for c in cs})
            ag = eng.agg(dfu, [col] + allc, "period")[0]
            Y1, Y2, _ = Engine.scores(ag[col], nm)
            Cv = {c: Engine.scores(ag[c], nm, Nref=ag[col][1]) for c in allc}
            for cs in covsets:
                out = np.full(Y1.shape[0], np.nan)
                for b in range(Y1.shape[0]):
                    X1 = np.column_stack([Cv[c][0][b] for c in cs])
                    X2 = np.column_stack([Cv[c][1][b] for c in cs])
                    ok = np.isfinite(Y1[b]) & np.isfinite(Y2[b]) & np.isfinite(X1).all(1) & np.isfinite(X2).all(1)
                    if ok.sum() >= 10:
                        out[b] = sb(np.corrcoef(ols_resid(Y1[b][ok], X1[ok]), ols_resid(Y2[b][ok], X2[ok]))[0, 1])
                e = ci(out)
                rows.append({"variant": name, "output": lab, "residualised_on": "+".join(cs), "rel_SB": e[0],
                             "lo": e[1], "hi": e[2]})
    d = pd.DataFrame(rows)
    d.to_csv(OUT / "step5_diag_role.csv", index=False)
    print(d.to_string())


# ============================================================================================ v2 (pre-registered 19-10)
V2_PASS = CACHE / "step5v2_pass_outputs.parquet"
V2_OPT = CACHE / "step5v2_option_outputs.parquet"
VQS = P.STEP5_V2_VIABLE_Q.value
VQMAIN = P.STEP5_V2_VIABLE_Q_MAIN.value
SIT = list(P.STEP5_V2_SITUATION.value)
SLOT = list(P.STEP5_V2_SLOT.value)


V3_FEAS = CACHE / "step5v3_feas.parquet"
ONLY = []
V3_PASS = CACHE / "step5v3_pass_outputs.parquet"
V3_OPT = CACHE / "step5v3_option_outputs.parquet"


def v3_paths(tag):
    return CACHE / f"step5{tag}_pass_outputs.parquet", CACHE / f"step5{tag}_option_outputs.parquet"


# ============================================================================================ pi' (receiver context)
@dataclass(frozen=True)
class CtxFit:
    beta: np.ndarray
    knots: np.ndarray
    mu: np.ndarray
    sd: np.ndarray
    newton_steps: int


def pi_ctx_d1a(nn_def_d: np.ndarray) -> np.ndarray:
    """Receiver pressure D1a = -log(max(nn_def_d, PI_CTX_FLOOR_M))."""
    return -np.log(np.maximum(nn_def_d, P.PI_CTX_FLOOR_M.value))


def ctx_columns(x: np.ndarray, fit: CtxFit) -> np.ndarray:
    import step3v4_pass_success as v4
    return (np.column_stack(v4.ns_basis(x, fit.knots)) - fit.mu) / fit.sd


def clogit_converged(X: np.ndarray, grp: np.ndarray, ch: np.ndarray, x0: np.ndarray) -> tuple[np.ndarray, int]:
    """Conditional logit: L-BFGS-B from x0 (PI_CTX_MAXITER iterations), then damped Newton steps with the exact
    Hessian until max |gradient| <= PI_CTX_GTOL; raises after PI_CTX_NEWTON_MAX steps. Returns (beta, Newton steps)."""
    from scipy.optimize import minimize
    import step3v4_pass_success as v4
    b = minimize(v4.clogit_nll, x0, args=(X, grp, ch, None), jac=True, method="L-BFGS-B",
                 options={"maxiter": P.PI_CTX_MAXITER.value}).x
    f, g = v4.clogit_nll(b, X, grp, ch)
    for n in range(P.PI_CTX_NEWTON_MAX.value + 1):
        if np.max(np.abs(g)) <= P.PI_CTX_GTOL.value:
            return b, n
        if n == P.PI_CTX_NEWTON_MAX.value:
            break
        _, _, pr, gi, xbar = v4.clogit_nll(b, X, grp, ch, per_pass=True)
        Xc = X - xbar[gi]
        H = (Xc * pr[:, None]).T @ Xc / len(xbar)
        step = np.linalg.lstsq(H, g, rcond=None)[0]
        t, slope = 1.0, float(g @ step)
        f_new, g_new = v4.clogit_nll(b - step, X, grp, ch)
        while f_new > f - P.PI_CTX_ARMIJO.value * t * slope:
            t /= 2
            if t < np.finfo(float).eps:
                raise RuntimeError(f"pi' Newton line search found no decrease at max |gradient| "
                                   f"{np.max(np.abs(g)):.2e}")
            f_new, g_new = v4.clogit_nll(b - t * step, X, grp, ch)
        b, f, g = b - t * step, f_new, g_new
    raise RuntimeError(f"pi' fit not converged after {P.PI_CTX_NEWTON_MAX.value} Newton steps: max |gradient| "
                       f"{np.max(np.abs(g)):.2e} > {P.PI_CTX_GTOL.value}")


def fit_pi_ctx(X: np.ndarray, d1a: np.ndarray, grp: np.ndarray, ch: np.ndarray, rows: np.ndarray,
               quantiles: tuple[float, ...], b_block: np.ndarray | None = None) -> CtxFit:
    """Block D + restricted cubic spline of d1a fitted on `rows` (whole passes with finite d1a): knots at these
    quantiles of d1a over the chosen options of `rows`, columns standardised over them; started at the block-D fit
    b_block (fitted here when None) with the spline coefficients at 0."""
    import step3v4_pass_success as v4
    ref = rows & ch
    knots = np.quantile(d1a[ref], quantiles)
    E = np.column_stack(v4.ns_basis(d1a[rows], knots))
    cref = ch[rows]
    mu, sd = E[cref].mean(0), E[cref].std(0)
    Xd = np.hstack([X[rows], (E - mu) / sd])
    if b_block is None:
        b_block, _, _ = v4.clogit_fit(X[rows], grp[rows], ch[rows])
    beta, steps = clogit_converged(Xd, grp[rows], ch[rows], np.r_[b_block, np.zeros(E.shape[1])])
    return CtxFit(beta, knots, mu, sd, steps)


def pi_predict(X: np.ndarray, d1a: np.ndarray, grp: np.ndarray, b_block: np.ndarray,
               fit: CtxFit) -> tuple[np.ndarray, np.ndarray]:
    """Block D and pi' of whole passes (grp = pass index, sorted) from one fold's fits; a pass with a non-finite d1a on
    any option keeps block D. The prediction step of pi_ctx_oof, also used by API Mode 2 (analytics_cup.newmatch)."""
    import step3v4_pass_success as v4
    ok = pd.Series(np.isfinite(d1a)).groupby(grp).transform("all").to_numpy(bool)
    p_pi, _ = v4.softmax_grp(X @ b_block, grp)
    p_ctx = p_pi.copy()
    if ok.any():
        Xe = np.hstack([X[ok], ctx_columns(d1a[ok], fit)])
        p_ctx[ok], _ = v4.softmax_grp(Xe @ fit.beta, grp[ok])
    return p_pi, p_ctx


def pi_ctx_oof(X: np.ndarray, d1a: np.ndarray, grp: np.ndarray, ch: np.ndarray, fold: np.ndarray,
               quantiles: tuple[float, ...]) -> tuple[np.ndarray, np.ndarray, pd.DataFrame, dict[int, dict]]:
    """Out of fold over `fold`: the block-D refit (as step3v4 avail_stage) and pi' (fit_pi_ctx on the training passes
    whose every option has a finite d1a, started at that fold's block-D fit); passes without d1a keep block D.
    Returns (block D, pi', one check row per fold, {fold: {"block_d": beta, "ctx": CtxFit}})."""
    import step3v4_pass_success as v4
    ok = pd.Series(np.isfinite(d1a)).groupby(grp).transform("all").to_numpy(bool)
    p_pi, p_ctx = np.zeros(len(grp)), np.zeros(len(grp))
    rows = []
    models = {}
    for fo in np.unique(fold):
        tr, te = fold != fo, fold == fo
        b_pi, _, conv = v4.clogit_fit(X[tr], grp[tr], ch[tr])
        fit = fit_pi_ctx(X, d1a, grp, ch, tr & ok, quantiles, b_pi)
        p_pi[te], p_ctx[te] = pi_predict(X[te], d1a[te], grp[te], b_pi, fit)
        models[int(fo)] = {"block_d": b_pi, "ctx": fit}
        e2 = te & ok
        row = {"fold": int(fo), "block_d_converged": conv, "ctx_newton_steps": fit.newton_steps,
               "n_test_pass": int(ch[te].sum()), "n_test_pass_ctx": int((ch & e2).sum()),
               **{f"knot{j}": k for j, k in enumerate(fit.knots)},
               **{f"b_ctx{j}": b for j, b in enumerate(fit.beta[X.shape[1]:])}}
        m = ch & te & ok
        row.update(ll_block_d=float(np.mean(np.log(p_pi[m]))), ll_ctx=float(np.mean(np.log(p_ctx[m]))))
        rows.append(row)
        log(f"pictx fold {fo}: block D converged {conv}, pi' Newton steps {row['ctx_newton_steps']}, OOF mean log "
            f"p(chosen) {row['ll_block_d']:.5f} -> {row['ll_ctx']:.5f}")
    return p_pi, p_ctx, pd.DataFrame(rows), models


def pi_ctx_nn() -> pd.DataFrame:
    """nn_def_d of the PI_CTX_STATES hypothetical success state per option (match_id, event_id, player_id)."""
    name = P.PI_CTX_STATE_FILES.value[P.PI_CTX_STATES.value]
    if "*" not in name:
        return pd.read_parquet(CACHE / name, columns=KEYS + ["player_id", "nn_def_d"])
    op = pd.read_parquet(CACHE / "step4_hyp3_options.parquet", columns=KEYS + ["player_id"])
    st = pd.concat([pd.read_parquet(f, columns=["opt_row", "nn_def_d"]) for f in sorted(CACHE.glob(name))])
    if not st["opt_row"].is_unique:
        raise RuntimeError(f"{name}: an option row appears in more than one fold file")
    return op.iloc[st["opt_row"].to_numpy()].reset_index(drop=True).assign(nn_def_d=st["nn_def_d"].to_numpy())


def stage_pictx() -> None:
    """pi' = block D + spline of receiver pressure, 5-fold OOF with the pipeline folds -> cache/<PI_CTX_FILE>.parquet
    (PI_CTX_COL per block-D option) and <PI_CTX_FILE>_checks.csv, whatever PI_CTX (the switch only picks the file
    choice_probs reads). Refuses to write when an option has no nn_def_d in the PI_CTX_STATES file or the block-D refit
    does not reproduce p_avail_oof (PI_CTX_REPRO_ATOL)."""
    import step3v4_pass_success as v4
    t0 = time.perf_counter()
    f = pd.read_parquet(CACHE / P.STEP5_V3_FEAS_AVAIL_PQ.value)
    f["pass_i"] = f.groupby(KEYS, sort=False).ngroup()
    knots, scal = v4.avail_scaling(f)
    X, _ = v4.avail_design(f, knots, scal)
    f = f.merge(pi_ctx_nn(), on=KEYS + ["player_id"], how="left", validate="one_to_one")
    d1a = pi_ctx_d1a(f["nn_def_d"].to_numpy(float))
    miss = int((~np.isfinite(d1a)).sum())
    if miss:
        raise RuntimeError(f"{miss} block-D options have no nn_def_d in {P.PI_CTX_STATE_FILES.value[P.PI_CTX_STATES.value]}")
    ch = f["is_receiver"].to_numpy(bool)
    q = P.PI_CTX_KNOT_Q.value[P.PI_CTX_KNOTS.value]
    log(f"pictx: {len(f)} options, {int(ch.sum())} passes, D1a from {P.PI_CTX_STATES.value}, {P.PI_CTX_KNOTS.value} "
        f"knots; D uses it: {P.PI_CTX.value}")
    p_pi, p_ctx, tab, models = pi_ctx_oof(X, d1a, f["pass_i"].to_numpy(), ch, f["fold"].to_numpy(), q)
    err = float(np.max(np.abs(p_pi - f["p_avail_oof"].to_numpy())))
    if not err <= P.PI_CTX_REPRO_ATOL.value:
        raise RuntimeError(f"block-D refit does not reproduce p_avail_oof: max |diff| {err:.3e}")
    summary = {"max |block-D refit - p_avail_oof|": err,
               f"options with nn_def_d below the floor ({P.PI_CTX_FLOOR_M.value} m)":
                   int((f["nn_def_d"] < P.PI_CTX_FLOOR_M.value).sum()),
               "OOF mean log p(chosen), block D": float(np.mean(np.log(p_pi[ch]))),
               "OOF mean log p(chosen), pi'": float(np.mean(np.log(p_ctx[ch]))),
               "max |sum over the pass - 1|, pi'": float(np.max(np.abs(
                   pd.Series(p_ctx).groupby(f["pass_i"].to_numpy()).sum() - 1.0)))}
    log("pictx folds:\n" + tab.round(5).to_string() + "\n" + "\n".join(f"  {k}: {v}" for k, v in summary.items()))
    out = f[KEYS + ["player_id", "is_receiver", "fold", "p_avail_oof", "nn_def_d"]].assign(
        d1a=d1a, **{P.PI_CTX_COL.value: p_ctx})
    out.to_parquet(CACHE / f"{P.PI_CTX_FILE.value}.parquet", index=False)
    with open(CACHE / P.PI_CTX_MODELS_FILE.value, "wb") as fh:
        pickle.dump({"avail_knots": knots, "avail_scal": scal,
                     "folds": {k: {"block_d": m["block_d"], "ctx_beta": m["ctx"].beta, "ctx_knots": m["ctx"].knots,
                                   "ctx_mu": m["ctx"].mu, "ctx_sd": m["ctx"].sd} for k, m in models.items()}}, fh)
    pd.concat([tab.assign(check="fold"), pd.DataFrame([{"check": k, "value": v} for k, v in summary.items()])],
              ignore_index=True).to_csv(OUT / f"{P.PI_CTX_FILE.value}_checks.csv", index=False)
    log(f"pictx done in {time.perf_counter() - t0:.0f} s")


def choice_probs(pi_ctx: bool) -> pd.DataFrame:
    """Raw typical-player choice probability pi_raw per option (stage_v2build renormalises it over M): pi' of
    --stage pictx when pi_ctx, else STEP5_V2_CHOICE_COL of the step 3 option file."""
    src, col = ((CACHE / f"{P.PI_CTX_FILE.value}.parquet", P.PI_CTX_COL.value) if pi_ctx else
                (CACHE / "step3v7_option_psuccess.parquet", P.STEP5_V2_CHOICE_COL.value))
    return pd.read_parquet(src, columns=KEYS + ["player_id", col]).rename(columns={col: "pi_raw"})


def stage_v2build(pass_path=V2_PASS, opt_path=V2_OPT, fmode=None, drop_offside=False, variants=None, loss_near=False,
                  ev_final=None, supported_only=False, final_pq=None, sup_col=None, p_from_final=False,
                  v1_ref: bool = True, pi_ctx: bool = False):
    """v2 build; with fmode / drop_offside it is the v3 build (fmode: 'norm' = f_oof / max per pass (main, v3.0b),
    'raw' = f_oof (S3), 'alt' = normalised p_exec_oof (S2); drop_offside removes offside non-chosen options).
    ev_final = ((name, EV column of the step 4 final file | None for zone), ...) is the v4 build: option set, f and EV
    from the final file; supported_only restricts the option set to b4b-supported options (chosen kept).
    v1_ref False (final chain) skips the v1 reference columns pct_* / good_* (v1 step 5 outputs; D and exec unchanged).
    pi_ctx True takes pi from pi' (--stage pictx, choice_probs) instead of block D."""
    zone_v4 = ev_final is not None and any(c is None for _, c in ev_final)
    t0 = time.perf_counter()
    o, K, n_drop = load_options()
    ox = pd.read_parquet(CACHE / "step2c_options.parquet", columns=KEYS + ["player_id", "x", "y"])
    o = o.merge(ox, on=KEYS + ["player_id"], how="left", validate="one_to_one")
    o = o.merge(choice_probs(pi_ctx), on=KEYS + ["player_id"], how="left", validate="one_to_one")
    if fmode is not None:
        fe = pd.read_parquet(V3_FEAS, columns=KEYS + ["player_id", "f_oof", "f_alt"])
        o = o.merge(fe, on=KEYS + ["player_id"], how="left", validate="one_to_one")
    if loss_near or zone_v4:
        dd = pd.read_parquet(CACHE / "step3v7_option_psuccess.parquet", columns=KEYS + ["player_id", "dest_x", "dest_y"])
        o = o.merge(dd, on=KEYS + ["player_id"], how="left", validate="one_to_one")
    if ev_final is not None:
        sc_ = sup_col or P.STEP5_V4_SUPPORTED_COL.value
        fin = pd.read_parquet(CACHE / (final_pq or P.STEP5_V4_FINAL_PQ.value),
                              columns=KEYS + ["player_id", "f", "p_step3", "is_option", sc_] + [c for _, c in ev_final if c])
        fin = fin.rename(columns={"f": "f_fin", "is_option": "is_option_fin", sc_: "supported"})
        o = o.merge(fin, on=KEYS + ["player_id"], how="left", validate="one_to_one")
        assert o["f_fin"].notna().all() and o["is_option_fin"].notna().all(), "final file does not cover every option"
    a = real_values()
    pk = o[KEYS].iloc[::K].reset_index(drop=True)
    pas = pk.merge(a, on=KEYS, how="left", validate="one_to_one")
    n = len(pk)
    R = lambda c: o[c].to_numpy(float).reshape(n, K)  # noqa: E731
    dist, p, isrec = R("dist"), R("p"), R("is_receiver").astype(bool)
    ci_ = isrec.argmax(1)
    rr = np.arange(n)
    off = R("offside").astype(bool)
    M = (~off | isrec) if drop_offside else np.ones_like(isrec)
    F = np.ones((n, K))
    if fmode is not None:
        fr = np.where(M, R("f_oof"), np.nan)
        F = {"norm": fr / np.nanmax(fr, 1, keepdims=True), "raw": fr, "alt": np.where(M, R("f_alt"), np.nan)}[fmode]
        F = np.where(M, F, 0.0)
        if fmode == "alt" and not drop_offside:
            raise ValueError("alt f is normalised over non-offside options only")
        log(f"v3: fmode {fmode}, drop_offside {drop_offside}: removed options {int((~M).sum())}, chosen offside "
            f"{int((off & isrec).sum())}, f NaN {int(np.isnan(F).sum())}")
    if ev_final is not None:
        Mf = R("is_option_fin").astype(bool)
        log(f"v4: final is_option vs v3 offside rule, disagreements {int((Mf != (~off | isrec)).sum())}; "
            f"max |p_step3 - step 5 p| {np.nanmax(np.abs(R('p_step3') - p)):.2e}")
        M = Mf | isrec
        if supported_only:
            sup = R("supported").astype(bool)
            log(f"v4 supported-only: options removed {int((M & ~sup & ~isrec).sum())} of {int(M.sum())}; chosen "
                f"unsupported (kept) {int((isrec & ~sup).sum())}")
            M = M & (sup | isrec)
        F = np.where(M, R("f_fin"), 0.0)
        fmx = np.where(M, F, -np.inf).max(1)
        log(f"v4: f per pass max over options: min {fmx.min():.4f}, share = 1 {np.mean(np.abs(fmx - 1) < 1e-9):.4f}; "
            f"f NaN {int(np.isnan(F).sum())}")
    if p_from_final:  # v5: p = p_ge of the v5 file (step 3 p, re-scaled only if the double-counting rule fired)
        p = R("p_step3")
    p_raw = p
    p = p_raw * F
    pir = np.where(M, np.nan_to_num(R("pi_raw"), nan=0.0), 0.0)
    s = pir.sum(1)
    pi = np.where(s[:, None] > 0, pir / np.where(s > 0, s, 1.0)[:, None], np.nan)
    folds_map = pd.read_csv(OUT / P.STEP4_FOLDS_CSV.value).set_index("match_id")["fold"]
    folds = pas["match_id"].map(folds_map).to_numpy()
    by = pas["ball_y"].fillna(pas["y_start"]).to_numpy(float)
    bx = pas["ball_x_ctx"].to_numpy(float)
    dx, dy = R("x") - bx[:, None], R("y") - by[:, None]
    sit = pd.DataFrame({"ball_x_ctx": bx, "ball_absy": pas["ball_absy"].to_numpy(float),
                        "n_ahead": (dx > 0).sum(1).astype(float), "dx_mean": dx.mean(1), "dx_max": dx.max(1),
                        "dy_sd": dy.std(1), "dist_min": dist.min(1), "dist_med": np.median(dist, 1)})
    Xs = sit[SIT].to_numpy(float)
    Xo = np.column_stack([np.repeat(Xs, K, axis=0), dx.ravel(), dy.ravel(), dist.ravel()])
    fo = np.repeat(folds, K)
    out = pas[KEYS + ["passer_id", "team_id", "period", "frame", "frame_start", "minute_start", "pass_outcome", "succ",
                      "pass_epv_total", "xpass", "succ_minus_xpass", "possession_epv_for_start", "real_src"]].copy()
    for c in SIT:
        out[c] = sit[c].to_numpy()
    out["fold"] = folds
    out["chosen_player"] = o["player_id"].to_numpy().reshape(n, K)[rr, ci_]
    out["dist_chosen"], out["p_chosen"], out["pi_chosen"] = dist[rr, ci_], p[rr, ci_], pi[rr, ci_]
    out["pi_valid"] = np.isfinite(pi).all(1)
    out["typical_player"] = np.where(out["pi_valid"], o["player_id"].to_numpy().reshape(n, K)[
        rr, np.nan_to_num(pi, nan=0).argmax(1)], -1)
    # viability (shared by variants): tau = OOF conditional q_v-quantile of chosen-option p given the situation
    nv = {}
    for qv in VQS:
        tau = oof_quantile(Xs, p[rr, ci_], folds, qv)
        nviab = ((p >= tau[:, None]) & M).sum(1).astype(float)
        ref = oof_quantile(Xs, nviab, folds, P.STEP5_V2_AHOGADO_Q.value)
        out[f"tau_v{qv:g}"], out[f"n_viable_v{qv:g}"], out[f"n_viable_ref_v{qv:g}"] = tau, nviab, ref
        nv[qv] = (nviab, ref, tau)
        log(f"viability q_v={qv:g}: mean tau {np.nanmean(tau):.4f}, mean n_viable {nviab.mean():.3f}")
    opt = {"match_id": o["match_id"].to_numpy(), "event_id": o["event_id"].to_numpy(),
           "player_id": o["player_id"].to_numpy(), "is_receiver": isrec.ravel(), "dist": dist.ravel(),
           "x": o["x"].to_numpy(float), "y": o["y"].to_numpy(float), "dx": dx.ravel(), "dy": dy.ravel(),
           "p": p.ravel(), "pi": pi.ravel(), "viable": ((p >= nv[VQMAIN][2][:, None]) & M).ravel(),
           "p_raw": p_raw.ravel(), "f": F.ravel(), "is_option": M.ravel(), "offside": off.ravel()}
    v1p = pd.read_parquet(CACHE / "step5_pass_outputs.parquet", columns=KEYS + [f"pct_{v}_hinf" for v in VNAMES]) \
        if v1_ref else pd.DataFrame(columns=KEYS)
    v1o = pd.read_parquet(CACHE / "step5_option_outputs.parquet",
                          columns=KEYS + ["player_id"] + [f"good_{v}_q{QMAIN:g}" for v in VNAMES]) \
        if v1_ref else pd.DataFrame(columns=KEYS + ["player_id"])
    vlist = [v for v in VARS if variants is None or v[0] in variants] if ev_final is None else [
        (nm, *(next(v for v in VARS if v[0] == "zone")[1:] if c is None else (c, None, None))) for nm, c in ev_final]
    out = out.copy()
    for name, cs, cl, sg in vlist:
        EV = R(cs) if (ev_final is not None and cl is None) else p * R(cs) + (1 - p) * sg * R(cl)
        if loss_near or (ev_final is not None and cl is not None):
            # S4 / v4 zone: success given execution p_raw; failure to execute -> loss at the destination nearest the ball
            dn = np.hypot(R("dest_x") - bx[:, None], R("dest_y") - by[:, None])
            jn = np.nanargmin(np.where(np.isfinite(R(cl)) & (M if ev_final is not None else True), dn, np.inf), 1)
            log(f"S4 loss-state distance from ball: median {np.median(dn[rr, jn]):.1f} m, q90 "
                f"{np.quantile(dn[rr, jn], 0.9):.1f} m")
            EV = F * (p_raw * R(cs) + (1 - p_raw) * sg * R(cl)) + (1 - F) * sg * R(cl)[rr, jn][:, None]
        evc = EV[rr, ci_]
        typ = (pi * np.where(M, EV, 0.0)).sum(1)
        cmp = (EV < evc[:, None]) + P.STEP5_TIE_CREDIT.value * (EV == evc[:, None])
        out[f"EV_chosen_{name}"], out[f"EV_typical_{name}"] = evc, typ
        out[f"D_{name}"] = evc - typ
        out[f"Dpct_{name}"] = (pi * cmp).sum(1)
        bj = np.where(M, EV, -np.inf).argmax(1)
        out[f"maxEV_{name}"] = EV[rr, bj]
        out[f"best_player_{name}"] = o["player_id"].to_numpy().reshape(n, K)[rr, bj]
        out[f"chosen_is_best_{name}"] = (bj == ci_).astype(float)
        real = pas["real_Z" if name == "zone" else "real_V"].to_numpy(float)
        out[f"real_{name}"], out[f"exec_{name}"] = real, real - evc
        opt[f"EV_{name}"] = EV.ravel()
        for q in QS:
            ref = oof_quantile(Xs, EV[rr, bj], folds, q)
            v = np.where(np.isfinite(ref), (EV[rr, bj] < ref).astype(float), np.nan)
            out[f"ref_{name}_q{q:g}"], out[f"verdict_{name}_q{q:g}"] = ref, v
            for qv in VQS:
                nviab, nref, _ = nv[qv]
                out[f"ahogado_{name}_q{q:g}_v{qv:g}"] = np.where(v == 1, (nviab < nref).astype(float), np.nan)
            oref = oof_quantile(Xo, np.where(M, EV, np.nan).ravel(), fo, 1 - q)
            opt[f"oref_{name}_q{q:g}"] = oref
            opt[f"good2_{name}_q{q:g}"] = np.where(np.isfinite(oref) & M.ravel(), (EV.ravel() >= oref).astype(float),
                                                    np.nan)
        log(f"v2 variant {name} done ({time.perf_counter() - t0:.0f} s)")
        out = out.copy()
    if v1_ref:
        out = out.merge(v1p, on=KEYS, how="left", validate="one_to_one")
    out["f_chosen"] = F[rr, ci_]
    if ev_final is not None:
        opt["supported"] = R("supported").astype(bool).ravel()
    out.to_parquet(pass_path)
    oc = pd.DataFrame(opt)
    if v1_ref:
        oc = oc.merge(v1o, on=KEYS + ["player_id"], how="left", validate="one_to_one")
    oc = oc.merge(out[KEYS + ["period", "team_id", "possession_epv_for_start"]], on=KEYS, how="left")
    oc.to_parquet(opt_path)
    log(f"build {pass_path.name} done in {time.perf_counter() - t0:.0f} s; passes {n}, without OOF pi {(~out['pi_valid']).sum()}, "
        f"dropped (receiver) {n_drop}")


class EngineJ(Engine):
    """Engine with B bootstrap rows followed by nM leave-one-match-out jackknife rows (for BCa)."""

    def __init__(self, match_ids, players):
        super().__init__(match_ids, players)
        J = np.ones((len(self.mu), len(self.mu)))
        np.fill_diagonal(J, 0.0)
        self.mult = np.vstack([self.mult, J])


def bca(rep):
    from scipy.stats import norm
    B = P.STEP5_BOOT_B.value
    th, bt, jk = rep[0], rep[1:B + 1], rep[B + 1:]
    bt = bt[np.isfinite(bt)]
    jk = jk[np.isfinite(jk)]
    if not np.isfinite(th) or len(bt) < 10:
        return float(th), np.nan, np.nan
    prop = (np.sum(bt < th) + 0.5 * np.sum(bt == th)) / len(bt)
    prop = np.clip(prop, 1 / (len(bt) + 1), len(bt) / (len(bt) + 1))
    z0 = norm.ppf(prop)
    acc = 0.0
    if len(jk) >= 3:
        dj = jk.mean() - jk
        den = 6 * (np.sum(dj ** 2)) ** 1.5
        acc = np.sum(dj ** 3) / den if den > 0 else 0.0
    al = (1 - P.STEP5_CI_LEVEL.value) / 2
    za = norm.ppf([al, 1 - al])
    adj = norm.cdf(z0 + (z0 + za) / (1 - acc * (z0 + za)))
    lo, hi = np.quantile(bt, adj)
    return float(th), float(lo), float(hi)


def eta2_adj(F, g):
    """Adjusted between-group variance share (correlation ratio) of player scores F[b] on group labels g, per row."""
    out = np.full(F.shape[0], np.nan)
    for b in range(F.shape[0]):
        ok = np.isfinite(F[b]) & (g >= 0)
        y, gg = F[b][ok], g[ok]
        nk = len(np.unique(gg))
        if len(y) < 10 or nk < 2:
            continue
        mu = y.mean()
        ssb = sum(((y[gg == k].mean() - mu) ** 2) * (gg == k).sum() for k in np.unique(gg))
        sst = np.sum((y - mu) ** 2)
        out[b] = 1 - (1 - ssb / sst) * (len(y) - 1) / (len(y) - nk)
    return out


def player_roles(pu):
    from analytics_cup import loaders as L
    rows = []
    for mid in L.match_ids():
        t = L.players_table(L.load_match(mid))
        rows.append(t[["player_id", "position_group"]])
    t = pd.concat(rows)
    t = t[t["position_group"] != "Other"]
    mode = t.groupby("player_id")["position_group"].agg(lambda s: s.value_counts().index[0])
    lab = pd.Series(pu).map(mode)
    codes = {k: i for i, k in enumerate(sorted(lab.dropna().unique()))}
    return lab.map(codes).fillna(-1).to_numpy(int)


def stage_v2report(pass_path=V2_PASS, opt_path=V2_OPT, tag="v2", variants=None, write_md=True, vnames=None):
    """v2 gate report; reused unchanged for v3 (tag, paths) and the v3 sensitivities (variants subset, no md)."""
    t0 = time.perf_counter()
    ps = pd.read_parquet(pass_path)
    oc = pd.read_parquet(opt_path)
    VN = list(vnames) if vnames is not None else [v for v in VNAMES if variants is None or v in variants]
    ps["player"], oc["player"] = ps["passer_id"], oc["player_id"]
    eng = EngineJ(ps["match_id"].to_numpy(), np.concatenate([ps["player"].to_numpy(), oc["player"].to_numpy()]))
    cons = pd.read_csv(OUT / "step5_constants.csv").set_index("name")["value"]
    nmins = {(u, sp, q): float(cons[f"STEP5_LEARNED_NMIN_{u}_{sp}_q{q:g}"])
             for u in ("passer", "offball") for sp in ("period", "oddeven") for q in P.STEP5_NMIN_QS.value}
    QN_MAIN = 0.5
    nmp, nmo = nmins[("passer", "period", QN_MAIN)], nmins[("offball", "period", QN_MAIN)]
    roles = player_roles(eng.pu)
    one = lambda df, col, sp: eng.agg(df, [col], sp)[0][col]  # noqa: E731
    sc_cols = list(dict.fromkeys(list(SC) + ["ball_x_ctx"]))
    sc_agg = eng.agg(ps, sc_cols, "period")[0]
    oc_agg = eng.agg(oc, ["x", "possession_epv_for_start"], "period")[0]
    g_rows, rel_rows, dg_rows = [], [], []

    def add(rows, **k):
        rows.append(k)

    def resid_rel(ycol, dfu, covs, unit):
        nm = nmp if unit == "passer" else nmo
        ag = eng.agg(dfu, [ycol] + sorted({c for cs in covs for c in cs}), "period")[0]
        Y1, Y2, _ = Engine.scores(ag[ycol], nm)
        Cv = {c: Engine.scores(ag[c], nm, Nref=ag[ycol][1]) for c in ag if c != ycol}
        res = {}
        for cs in covs:
            r = np.full(Y1.shape[0], np.nan)
            for b in range(Y1.shape[0]):
                X1 = np.column_stack([Cv[c][0][b] for c in cs])
                X2 = np.column_stack([Cv[c][1][b] for c in cs])
                ok = np.isfinite(Y1[b]) & np.isfinite(Y2[b]) & np.isfinite(X1).all(1) & np.isfinite(X2).all(1)
                if ok.sum() >= 10:
                    r[b] = sb(np.corrcoef(ols_resid(Y1[b][ok], X1[ok]), ols_resid(Y2[b][ok], X2[ok]))[0, 1])
            res["+".join(cs)] = bca(r)
        return res

    for name in VN:
        log(f"v2 variant {name}")
        dec = {"D": f"D_{name}", "Dpct": f"Dpct_{name}", "v1 pct": f"pct_{name}_hinf"}
        sup = {f"support v2 q={q:g}": f"good2_{name}_q{q:g}" for q in QS}
        sup["support v1 q=0.1"] = f"good_{name}_q{QMAIN:g}"
        dec = {k: c for k, c in dec.items() if c in ps}  # v1 columns exist only for the v1 variants
        sup = {k: c for k, c in sup.items() if c in oc}
        keep = {}
        # ---------------- G2 / reliability (all splits, n_min levels)
        for lab, unit, dfu, col in [(k, "passer", ps, c) for k, c in dec.items()] + \
                                   [(k, "offball", oc, c) for k, c in sup.items()]:
            for sp in ("period", "oddeven"):
                snc = one(dfu, col, sp)
                if sp == "period":
                    keep[lab] = snc
                for qq in P.STEP5_NMIN_QS.value:
                    H1, H2, _ = Engine.scores(snc, nmins[(unit, sp, qq)])
                    e = bca(sb(rowcorr(H1, H2)))
                    add(rel_rows, variant=name, output=lab, split=sp, nmin_q=qq, nmin=nmins[(unit, sp, qq)],
                        n_players=nvalid(H1, H2), rel_SB=e[0], lo=e[1], hi=e[2], **{"pass": e[1] > 0})
                    if sp == "period" and qq == QN_MAIN and lab in ("D", "Dpct", f"support v2 q={QMAIN:g}",
                                                                     "v1 pct", "support v1 q=0.1"):
                        itag = "" if lab in ("D", f"support v2 q={QMAIN:g}") else " (info)"
                        add(g_rows, variant=name, criterion=f"G2 rel {lab}{itag}", value=e[0], lo=e[1], hi=e[2],
                            **{"pass": e[1] > 0})
        # ---------------- G1 and G3 on D
        D1, D2, DF = Engine.scores(keep["D"], nmp)
        Nref = keep["D"][1]
        A = {c: Engine.scores(sc_agg[c], nmp, Nref=Nref) for c in sc_cols}
        relD = sb(rowcorr(D1, D2))
        r2, g1b = np.full(D1.shape[0], np.nan), np.full(D1.shape[0], np.nan)
        for b in range(D1.shape[0]):
            Xf = np.column_stack([A[c][2][b] for c in SC])
            ok = np.isfinite(DF[b]) & np.isfinite(Xf).all(1)
            r2[b] = r2_oof(DF[b][ok], Xf[ok], np.random.default_rng(P.STEP5_SEED.value + b))
            X1 = np.column_stack([A[c][0][b] for c in SC])
            X2 = np.column_stack([A[c][1][b] for c in SC])
            ok2 = np.isfinite(D1[b]) & np.isfinite(D2[b]) & np.isfinite(X1).all(1) & np.isfinite(X2).all(1)
            if ok2.sum() >= 10:
                g1b[b] = sb(np.corrcoef(ols_resid(D1[b][ok2], X1[ok2]), ols_resid(D2[b][ok2], X2[ok2]))[0, 1])
        e = bca(r2)
        add(g_rows, variant=name, criterion="G1 R2_oof(D ~ SC aggregates) (info)", value=e[0], lo=e[1], hi=e[2],
            **{"pass": np.nan})
        e = bca(relD - r2)
        add(g_rows, variant=name, criterion="G1a rel(D) - R2_oof", value=e[0], lo=e[1], hi=e[2], **{"pass": e[1] > 0})
        e = bca(g1b)
        add(g_rows, variant=name, criterion="G1b rel(D residualised on SC)", value=e[0], lo=e[1], hi=e[2],
            **{"pass": e[1] > 0})
        ro = rowspear(D1, D2)
        for scn in P.STEP5_V2_G3_REFS.value:
            S1, S2, _ = A[scn]
            rs = rowspear(S1, S2)
            rx = 0.5 * (rowspear(D1, S2) + rowspear(D2, S1))
            ceil = np.sqrt(np.clip(ro, 0, None) * np.clip(rs, 0, None))
            eo, es, ex, ec, ed = bca(ro), bca(rs), bca(rx), bca(ceil), bca(ceil - rx)
            testable = bool(es[1] > 0)
            for lab, ee in (("rho_ours split-half", eo), (f"rho_SC split-half [{scn}]", es),
                            (f"rho_cross [{scn}]", ex), (f"ceiling = max attainable d [{scn}]", ec)):
                add(g_rows, variant=name, criterion=f"G3 info: {lab}", value=ee[0], lo=ee[1], hi=ee[2],
                    **{"pass": np.nan})
            add(g_rows, variant=name, criterion=f"G3 info: min detectable d (est - lo) [{scn}]", value=ed[0] - ed[1],
                lo=np.nan, hi=np.nan, **{"pass": np.nan})
            add(g_rows, variant=name, criterion=f"G3 d [{scn}] testable={testable}", value=ed[0], lo=ed[1], hi=ed[2],
                **{"pass": (ed[1] > 0) if testable else np.nan})
            if tag.startswith("v4"):  # diagnostic only: bootstrap percentile CI of d (BCa clip artefact check)
                bt_ = (ceil - rx)[1:P.STEP5_BOOT_B.value + 1]
                bt_ = bt_[np.isfinite(bt_)]
                al_ = (1 - P.STEP5_CI_LEVEL.value) / 2
                add(g_rows, variant=name, criterion=f"G3 info: d percentile CI (diagnostic) [{scn}]", value=ed[0],
                    lo=float(np.quantile(bt_, al_)), hi=float(np.quantile(bt_, 1 - al_)), **{"pass": np.nan})
        # ---------------- diagnostics: decision vs xPass / ball x / pepv / role, v2 vs v1
        for lab in [x for x in ("D", "Dpct", "v1 pct") if x in keep]:
            H1, H2, F = Engine.scores(keep[lab], nmp)
            for c in ("xpass", "ball_x_ctx", "possession_epv_for_start", "pass_epv_total"):
                e = bca(rowspear(F, Engine.scores(sc_agg[c], nmp, Nref=keep[lab][1])[2]))
                add(dg_rows, variant=name, output=lab, stat=f"spearman vs player mean {c}", value=e[0], lo=e[1],
                    hi=e[2])
            e = bca(eta2_adj(F, roles))
            add(dg_rows, variant=name, output=lab, stat="adjusted R2 on position group (role)", value=e[0], lo=e[1],
                hi=e[2])
        for lab, col in [x for x in (("D", f"D_{name}"), ("Dpct", f"Dpct_{name}"), ("v1 pct", f"pct_{name}_hinf"))
                         if x[1] in ps]:
            for k, e in resid_rel(col, ps, P.STEP5_V2_RESID_DEC.value, "passer").items():
                add(dg_rows, variant=name, output=lab, stat=f"rel residualised on {k}", value=e[0], lo=e[1], hi=e[2])
        for lab in [x for x in (f"support v2 q={QMAIN:g}", "support v1 q=0.1") if x in keep]:
            H1, H2, F = Engine.scores(keep[lab], nmo)
            for c in ("x", "possession_epv_for_start"):
                e = bca(rowspear(F, Engine.scores(oc_agg[c], nmo, Nref=keep[lab][1])[2]))
                add(dg_rows, variant=name, output=lab, stat=f"spearman vs player mean option {c} (off-ball unit)",
                    value=e[0], lo=e[1], hi=e[2])
            e = bca(rowspear(F, Engine.scores(sc_agg["possession_epv_for_start"], 1)[2]))
            add(dg_rows, variant=name, output=lab, stat="spearman vs mean possession_epv_for_start of own passes (v1 def)",
                value=e[0], lo=e[1], hi=e[2])
            col = sup[lab]
            for k, e in resid_rel(col, oc, P.STEP5_V2_RESID_SUP.value, "offball").items():
                add(dg_rows, variant=name, output=lab, stat=f"rel residualised on {k}", value=e[0], lo=e[1], hi=e[2])
        e = bca(rowspear(DF, Engine.scores(keep[f"support v2 q={QMAIN:g}"], nmo)[2]))
        add(dg_rows, variant=name, output="D", stat="spearman vs support v2 (players in both units)", value=e[0],
            lo=e[1], hi=e[2])

    gate, rel, dg = pd.DataFrame(g_rows), pd.DataFrame(rel_rows), pd.DataFrame(dg_rows)
    # ---------------- pass level: execution descriptive and correlations (BCa over matches)
    log("v2 pass level")
    mi = ps["match_id"].to_numpy()
    mu = np.unique(mi)
    idx = {u: np.flatnonzero(mi == u) for u in mu}
    brng = np.random.default_rng(P.STEP5_SEED.value)
    draws = [np.concatenate([idx[u] for u in brng.choice(mu, len(mu))]) for _ in range(P.STEP5_BOOT_B.value)]
    draws += [np.flatnonzero(mi != u) for u in mu]

    def spear(a_, b_):
        m = np.isfinite(a_) & np.isfinite(b_)
        return np.corrcoef(rankdata(a_[m]), rankdata(b_[m]))[0, 1]

    pc_rows = []
    for name in VN:
        pairs = [("execution", f"exec_{name}", "pass_epv_total"), ("execution", f"exec_{name}", "xpass"),
                 ("D", f"D_{name}", "xpass"), ("D", f"D_{name}", "pass_epv_total"),
                 ("Dpct", f"Dpct_{name}", "xpass"), ("v1 pct", f"pct_{name}_hinf", "xpass")]
        for lab, c1, c2 in [x for x in pairs if x[1] in ps]:
            a_, b_ = ps[c1].to_numpy(float), ps[c2].to_numpy(float)
            rep = np.array([spear(a_, b_)] + [spear(a_[d], b_[d]) for d in draws])
            e = bca(rep)
            pc_rows.append({"variant": name, "output": lab, "vs": c2, "spearman": e[0], "lo": e[1], "hi": e[2],
                            "n": int((np.isfinite(a_) & np.isfinite(b_)).sum())})
    pcorr = pd.DataFrame(pc_rows)
    qs_ = (0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99)
    ex_rows = []
    for name in VN:
        x = ps[f"exec_{name}"].dropna()
        ex_rows.append({"variant": name, "n": len(x), "mean": x.mean(), "sd": x.std(),
                        **{f"q{q:g}": x.quantile(q) for q in qs_},
                        "mean | successful": ps.loc[ps["succ"] == 1, f"exec_{name}"].mean(),
                        "mean | failed": ps.loc[ps["succ"] == 0, f"exec_{name}"].mean()})
    exd = pd.DataFrame(ex_rows)
    # ---------------- descriptives and support split shares
    de_rows, sp_rows = [], []
    for name in VN:
        de_rows.append({"variant": name, "n passes with D": int(ps[f"D_{name}"].notna().sum()),
                        "mean D": ps[f"D_{name}"].mean(), "sd D": ps[f"D_{name}"].std(),
                        "share D > 0": (ps[f"D_{name}"] > 0).mean(), "mean Dpct": ps[f"Dpct_{name}"].mean(),
                        "mean EV chosen": ps[f"EV_chosen_{name}"].mean(),
                        "mean EV typical": ps[f"EV_typical_{name}"].mean(), "mean max EV": ps[f"maxEV_{name}"].mean(),
                        "share chosen = max EV": ps[f"chosen_is_best_{name}"].mean(),
                        "share chosen = typical (argmax pi)": (ps["chosen_player"] == ps["typical_player"]).mean(),
                        **{f"verdict rate q{q:g}": ps[f"verdict_{name}_q{q:g}"].mean() for q in QS},
                        **{f"support v2 good share q{q:g}": oc[f"good2_{name}_q{q:g}"].mean() for q in QS}})
        for q in QS:
            for qv in VQS:
                ah = ps[f"ahogado_{name}_q{q:g}_v{qv:g}"]
                sp_rows.append({"variant": name, "q": q, "q_v": qv, "verdicts": int(ah.notna().sum()),
                                "ahogado share": ah.mean(), "yermo share": 1 - ah.mean(),
                                "mean tau": ps[f"tau_v{qv:g}"].mean(), "mean n_viable": ps[f"n_viable_v{qv:g}"].mean()})
    desc, split = pd.DataFrame(de_rows), pd.DataFrame(sp_rows)
    # ---------------- verdict per pre-registered v2 rule
    vlines = []
    for name in VN:
        g = gate[gate["variant"] == name].set_index("criterion")["pass"]
        g1 = bool(g["G1a rel(D) - R2_oof"]) and bool(g["G1b rel(D residualised on SC)"])
        g2d, g2s = bool(g["G2 rel D"]), bool(g[f"G2 rel support v2 q={QMAIN:g}"])
        g3k = [k for k in g.index if k.startswith("G3 d") and "testable=True" in k]
        g3 = len(g3k) > 0 and all(bool(g[k]) for k in g3k)
        if g1 and g2d and g2s and g3:
            vd = "CONTINUE (pending G4 review)"
        elif g2d or g2s:
            vd = "REORIENT"
        else:
            vd = "STOP"
        if (not g1 and not g3 and not g2s):
            vd = "STOP"
        vlines.append(f"- **{name}**: G1 {'PASS' if g1 else 'FAIL'}; G2 decision D {'PASS' if g2d else 'FAIL'}, "
                      f"support v2 {'PASS' if g2s else 'FAIL'}; G3 {'PASS' if g3 else 'FAIL'} "
                      f"(testable references: {', '.join(k.split('[')[1].split(']')[0] for k in g3k) or 'none'}) "
                      f"-> **{vd}**")
    for nm_, df_ in (("gate_results", gate), ("reliability", rel), ("diag", dg), ("pass_correlations", pcorr),
                     ("execution", exd), ("descriptives", desc), ("support_split", split)):
        df_.to_csv(OUT / f"step5_{tag}_{nm_}.csv", index=False)
    pref = ("STEP5_V2_",) if tag == "v2" else ("STEP5_V2_", "STEP5_V3_", "STEP5_V4_") if tag.startswith("v4") else (
        "STEP5_V2_", "STEP5_V3_", "STEP5_V4_", "STEP5_V5_") if tag.startswith("v5") else (
        "STEP5_V2_", "STEP5_V3_")
    reg = pd.DataFrame([r for r in P.registry() if r["name"].startswith(pref)])
    reg.to_csv(OUT / f"step5_{tag}_constants.csv", index=False)
    relm = rel[(rel["split"] == "period") & (rel["nmin_q"] == QN_MAIN)]
    txt = [f"\n_Results generated {time.strftime('%Y-%m-%d %H:%M')} by `pipeline/step5_gate.py --stage {tag}report`. Every "
           f"number below is [MEASURED] from `outputs/step5_{tag}_*.csv`. CIs: BCa (95%, B = 1000 match resamples + "
           "20 jackknife)._\n",
           f"### {tag}.1 Descriptives\n", md(desc),
           "\nSupport split shares (ahogado / yermo among verdicts) for every q × q_v:\n", md(split),
           f"\n### {tag}.2 Gate results\n", md(gate[~gate["criterion"].str.contains("info")]),
           "\nInformational rows (G1 R², G3 components and power, v1 scores):\n",
           md(gate[gate["criterion"].str.contains("info")]),
           f"\n### {tag}.3 Reliability, main split and main n_min (all splits and n_min in `step5_{tag}_reliability.csv`)\n",
           md(relm.drop(columns=["split", "nmin_q"])),
           f"\n### {tag}.4 Diagnostics: style / role / position, {tag} vs v1\n", md(dg),
           f"\n### {tag}.5 Pass level (execution descriptive; D and v1 percentile vs xPass)\n", md(exd), "\n", md(pcorr),
           f"\n### {tag}.6 Verdict per the pre-registered v2 rule\n", "\n".join(vlines),
           f"\n\n_{tag}report runtime {time.perf_counter() - t0:.0f} s._\n"]
    if not write_md:
        log(f"{tag} report done in {time.perf_counter() - t0:.0f} s")
        return gate, dg, txt
    mdp = OUT / "step5_gate.md"
    body = mdp.read_text(encoding="utf-8")
    marker = f"<!-- {tag.upper()} RESULTS BELOW ARE WRITTEN BY pipeline/step5_gate.py --stage {tag}report -->"
    hand = f"<!-- {tag.upper()} HAND-WRITTEN NOTES BELOW (kept by --stage {tag}report) -->"
    notes = hand + body.split(hand, 1)[1] if hand in body else ""
    mdp.write_text(body.split(marker)[0] + marker + "\n" + "\n".join(txt) + ("\n" + notes if notes else ""),
                   encoding="utf-8")
    log(f"{tag} report done in {time.perf_counter() - t0:.0f} s")
    print(gate.to_string())
    print(dg.to_string())
    return gate, dg, txt


def _es(v, d=3):
    return f"{v:.{d}f}".replace(".", ",")


def stage_v2cases():
    """G4: 15 stratified cases from the v2 main outputs -> one PNG each + review_form.md (outputs/step5_review/)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from mplsoccer import Pitch
    from analytics_cup import loaders as L
    rdir = OUT / "step5_review"
    rdir.mkdir(exist_ok=True)
    ps = pd.read_parquet(V2_PASS)
    oc = pd.read_parquet(V2_OPT)
    Dc, ah = f"D_{MAIN}", f"ahogado_{MAIN}_q{QMAIN:g}_v{VQMAIN:g}"
    valid = ps[Dc].notna()
    tail = P.STEP5_V2_CASE_TAIL.value
    masks = {"decision high": valid & (ps[Dc] >= ps[Dc].quantile(1 - tail)),
             "decision low": valid & (ps[Dc] <= ps[Dc].quantile(tail)),
             "ahogado": valid & (ps[ah] == 1), "yermo": valid & (ps[ah] == 0), "random": valid}
    rng = np.random.default_rng(P.STEP5_V2_CASE_SEED.value)
    used, sel = set(), []
    for lab, k in P.STEP5_V2_CASE_STRATA.value:
        cand = [i for i in np.flatnonzero(masks[lab].to_numpy()) if i not in used]
        for i in rng.choice(cand, k, replace=False):
            used.add(int(i))
            sel.append((lab, int(i)))
    cs = ps.iloc[[i for _, i in sel]].copy()
    cs.insert(0, "stratum", [lab for lab, _ in sel])
    cs.insert(0, "case", np.arange(1, len(cs) + 1))
    keys = cs[KEYS]
    dest = pd.read_parquet(CACHE / "step3v7_option_psuccess.parquet", columns=KEYS + ["player_id", "dest_x", "dest_y"])
    dest = dest.merge(keys, on=KEYS)
    pl = pd.read_parquet(CACHE / "step1c_players.parquet").merge(keys, on=KEYS)
    oc = oc.merge(keys, on=KEYS).merge(dest, on=KEYS + ["player_id"], how="left")
    meta = {}
    for mid in cs["match_id"].unique():
        m = L.load_match(int(mid))
        meta[mid] = (m, L.players_table(m).set_index("player_id")["number"].to_dict())
    COL = {"att": "#0072B2", "def": "#D55E00", "chosen": "#009E73", "best": "#E69F00", "typ": "#CC79A7",
           "other": "#999999"}  # Okabe-Ito colour-blind-safe palette (TABLE_ONLY: display)
    form, rows = [], []
    for rd in cs.to_dict("records"):
        mid, eid = rd["match_id"], rd["event_id"]
        m, num = meta[mid]
        N = lambda pid: num.get(int(pid), "?")  # noqa: E731
        o = oc[(oc["match_id"] == mid) & (oc["event_id"] == eid)]
        q = pl[(pl["match_id"] == mid) & (pl["event_id"] == eid)].copy()
        q["vxp"] = q["vx"].where(q["vx"].notna(), q["vx_cen"])
        q["vyp"] = q["vy"].where(q["vy"].notna(), q["vy_cen"])
        pas_ = q[q["is_passer"]].iloc[0]
        pitch = Pitch(pitch_type="skillcorner", pitch_length=m["pitch_length"], pitch_width=m["pitch_width"],
                      pitch_color="white", line_color="#7f7f7f", line_zorder=1)
        fig, ax = pitch.draw(figsize=(15, 10.5))
        evm = f"EV_{MAIN}"
        best_pid, typ_pid, ch_pid = rd[f"best_player_{MAIN}"], rd["typical_player"], rd["chosen_player"]
        for od in o.to_dict("records"):
            if not np.isfinite(od["dest_x"]):
                continue
            pid = od["player_id"]
            if pid == ch_pid:
                c, lw, ls, z = COL["chosen"], 5, "-", 6
            elif pid == best_pid:
                c, lw, ls, z = COL["best"], 4, "-", 5
            elif pid == typ_pid:
                c, lw, ls, z = COL["typ"], 3.5, ":", 4
            else:
                c, lw, ls, z = COL["other"], 1.6, "--", 3
            ax.annotate("", xy=(od["dest_x"], od["dest_y"]), xytext=(pas_["x"], pas_["y"]), zorder=z,
                        arrowprops=dict(arrowstyle="-|>", color=c, lw=lw, ls=ls, mutation_scale=18, alpha=0.9))
            ux, uy = od["dest_x"] - pas_["x"], od["dest_y"] - pas_["y"]
            nn = max(np.hypot(ux, uy), 1e-6)
            if pid == typ_pid:
                ax.scatter([od["dest_x"]], [od["dest_y"]], s=700, facecolors="none", edgecolors=COL["typ"], lw=3,
                           zorder=8)
            ax.text(od["dest_x"] + 4.5 * ux / nn, od["dest_y"] + 4.5 * uy / nn,
                    f"#{N(pid)}  p {od['p']:.2f}\nEV {od[evm]:.3f}  π {od['pi']:.2f}",
                    fontsize=9.5, ha="center", va="center", zorder=11, color="black",
                    bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=c, lw=1.5 if c != COL["other"] else 0.8,
                              alpha=0.88))
        for team, c in ((True, COL["att"]), (False, COL["def"])):
            t = q[q["is_attacker"] == team]
            for tt in t.itertuples(index=False):
                if np.isfinite(tt.vxp) and np.isfinite(tt.vyp):
                    ax.annotate("", xy=(tt.x + tt.vxp, tt.y + tt.vyp), xytext=(tt.x, tt.y), zorder=7,
                                arrowprops=dict(arrowstyle="->", color=c, lw=1.8))
            pitch.scatter(t["x"], t["y"], ax=ax, s=420, color=c, edgecolors="black", linewidth=1.2, zorder=8)
            for tt in t.itertuples(index=False):
                ax.text(tt.x, tt.y, str(N(tt.player_id)), color="white", fontsize=9, ha="center", va="center",
                        fontweight="bold", zorder=10)
        pitch.scatter([pas_["x"]], [pas_["y"]], ax=ax, s=900, facecolors="none", edgecolors="black", linewidth=3.5,
                      zorder=9)
        v = rd[f"verdict_{MAIN}_q{QMAIN:g}"]
        sup = ("sin buena opción: " + ("ahogado" if rd[ah] == 1 else "yermo")) if v == 1 else "había buena opción"
        home, away = m["home_team"]["short_name"], m["away_team"]["short_name"]
        ax.set_title(f"Caso {rd['case']} ({rd['stratum']}) · {home} vs {away} (match {mid}) · min {rd['minute_start']}"
                     f" · decisión D = {rd[Dc]:+.4f} (percentil π {rd[f'Dpct_{MAIN}']:.2f}) · apoyo: {sup}",
                     fontsize=13)
        info = (f"Elegida #{N(ch_pid)}: EV {rd[f'EV_chosen_{MAIN}']:.4f}   |   EV típica Σπ·EV {rd[f'EV_typical_{MAIN}']:.4f}"
                f" (opción más probable #{N(typ_pid)})   |   Mejor EV #{N(best_pid)}: {rd[f'maxEV_{MAIN}']:.4f}   |   "
                f"referencia apoyo q={QMAIN:g}: {rd[f'ref_{MAIN}_q{QMAIN:g}']:.4f}; líneas viables "
                f"{rd[f'n_viable_v{VQMAIN:g}']:.0f} (habitual {rd[f'n_viable_ref_v{VQMAIN:g}']:.1f})   |   "
                f"resultado: {rd['pass_outcome']}")
        ax.text(0.5, -0.085, info, transform=ax.transAxes, ha="center", va="top", fontsize=10.5, wrap=True)
        hs = [Line2D([], [], marker="o", ls="", color=COL["att"], mec="black", ms=13, label="atacantes (pasan)"),
              Line2D([], [], marker="o", ls="", color=COL["def"], mec="black", ms=13, label="defensores"),
              Line2D([], [], marker="o", ls="", mfc="none", mec="black", mew=3, ms=18, label="pasador"),
              Line2D([], [], color=COL["chosen"], lw=5, label="opción elegida"),
              Line2D([], [], color=COL["best"], lw=4, label="opción de mayor EV"),
              Line2D([], [], color=COL["typ"], lw=3.5, ls=":", marker="o", mfc="none", ms=14, label="opción más típica (max π)"),
              Line2D([], [], color=COL["other"], lw=1.6, ls="--", label="otras opciones"),
              Line2D([], [], color="black", lw=1.8, marker=">", label="velocidad (desplazamiento en 1 s)")]
        ax.legend(handles=hs, loc="upper center", bbox_to_anchor=(0.5, -0.005), ncol=4, fontsize=10.5, frameon=False)
        fn = f"case{rd['case']:02d}_{rd['stratum'].replace(' ', '_')}_{mid}_{eid}.png"
        fig.savefig(rdir / fn, dpi=110, bbox_inches="tight")
        plt.close(fig)
        evc, typ, evb = rd[f"EV_chosen_{MAIN}"], rd[f"EV_typical_{MAIN}"], rd[f"maxEV_{MAIN}"]
        nvi, nvr, ref = rd[f"n_viable_v{VQMAIN:g}"], rd[f"n_viable_ref_v{VQMAIN:g}"], rd[f"ref_{MAIN}_q{QMAIN:g}"]
        best_txt = ("y además era la opción de mayor EV" if best_pid == ch_pid
                    else f"la opción de mayor EV era el jugador {N(best_pid)} (EV {_es(evb)})")
        dec_txt = (f"eligió al jugador {N(ch_pid)} (EV {_es(evc)}) frente a {_es(typ)} de la elección típica en esa "
                   f"situación; {best_txt}")
        sup_txt = (f"no había buena opción (mejor EV {_es(evb, 4)}, por debajo de la referencia {_es(ref, 4)} para esa "
                   f"situación) " + (f"y casi no había líneas viables ({nvi:.0f} frente a {_es(nvr, 1)} habituales): "
                                     "pasador ahogado" if rd[ah] == 1 else
                                     f"aunque había {nvi:.0f} líneas viables: ninguna llevaba a ningún sitio (yermo)"))
        if rd["stratum"] == "decision high":
            say = f"buena decisión; {dec_txt}."
        elif rd["stratum"] == "decision low":
            say = f"mala decisión; {dec_txt}."
        elif rd["stratum"] in ("ahogado", "yermo"):
            say = f"{sup_txt}. Decisión: {dec_txt}."
        else:
            say = (f"decisión {'por encima' if rd[Dc] > 0 else 'por debajo'} de lo típico; {dec_txt}. Apoyo: "
                   + (sup_txt if v == 1 else "había al menos una buena opción") + ".")
        form.append(f"| {rd['case']} | [{fn}]({fn}) | {rd['stratum']} | {mid} / {eid} / periodo {rd['period']} / min "
                    f"{rd['minute_start']} / frame {rd['frame']} | El modelo dice: {say} | | |")
        rows.append({k: rd[k] for k in ("case", "stratum", "match_id", "event_id", "period", "minute_start", "frame",
                                        "passer_id", "chosen_player", "typical_player", f"best_player_{MAIN}",
                                        f"EV_chosen_{MAIN}", f"EV_typical_{MAIN}", f"maxEV_{MAIN}", Dc,
                                        f"Dpct_{MAIN}", f"verdict_{MAIN}_q{QMAIN:g}", ah, "pass_outcome")} | {"png": fn})
    pd.DataFrame(rows).to_csv(OUT / "step5_v2_review_cases.csv", index=False)
    head = [
        "# Step 5 v2: revisión de casos (G4)", "",
        f"15 casos de las salidas v2 (variante {MAIN}), estratificados: 4 decisión alta (decil superior de D), 4 "
        "decisión baja (decil inferior), 2 ahogado, 2 yermo (veredicto principal q = 0,10, q_v = 0,10) y 3 al azar. "
        f"Semilla `STEP5_V2_CASE_SEED` = {P.STEP5_V2_CASE_SEED.value}. Lista con claves: "
        "`outputs/step5_v2_review_cases.csv`.", "",
        "Cómo leer la imagen: campo en sentido de ataque (el equipo que pasa ataca hacia la derecha); azul = equipo "
        "que pasa, naranja rojizo = defensores, el número es el dorsal; círculo negro grueso = pasador; cada flecha "
        "va del pasador al destino esperado de la opción, con p (probabilidad de éxito), EV (valor esperado en EPV) "
        "y π (probabilidad de que un jugador típico elija esa opción, modelo del paso 3 sin valor). Verde = elegida, "
        "naranja = mayor EV, rosa punteada = la más típica. Flechas finas = velocidad (desplazamiento en 1 s). "
        "D = EV elegida − EV típica (Σ π·EV).", "",
        "| # | Imagen | Estrato | Partido / evento / periodo / minuto / frame | Lo que dice el modelo | "
        "¿Tiene sentido? (sí/no/dudoso) | ¿Por qué? |", "|---|---|---|---|---|---|---|"]
    (rdir / "review_form.md").write_text("\n".join(head + form) + "\n", encoding="utf-8")
    log(f"v2 cases: {len(rows)} images in {rdir}")


# ============================================================================================ v3 (pre-registered 19-10)
def stage_v3final():
    """final chain: the v3 main build (step5v3_pass / option_outputs, read by step4_value --stage v3report) without the
    v1 reference columns."""
    stage_v2build(V3_PASS, V3_OPT, fmode="norm", drop_offside=True, v1_ref=False)


def stage_v3build():
    if not ONLY:
        stage_v2build(V3_PASS, V3_OPT, fmode="norm", drop_offside=True)
    for tag, fm, dro, ln in P.STEP5_V3_SENS.value:
        if ONLY and tag not in ONLY:
            continue
        pp, po = v3_paths(tag)
        stage_v2build(pp, po, fmode=fm, drop_offside=dro, variants=(MAIN,), loss_near=ln)


def _verdict(g):
    """Same rule as the v2 verdict lines in stage_v2report."""
    g1 = bool(g["G1a rel(D) - R2_oof"]) and bool(g["G1b rel(D residualised on SC)"])
    g2d, g2s = bool(g["G2 rel D"]), bool(g[f"G2 rel support v2 q={QMAIN:g}"])
    g3k = [k for k in g.index if k.startswith("G3 d") and "testable=True" in k]
    g3 = len(g3k) > 0 and all(bool(g[k]) for k in g3k)
    vd = "CONTINUE (pending G4 review)" if (g1 and g2d and g2s and g3) else ("REORIENT" if (g2d or g2s) else "STOP")
    if not g1 and not g3 and not g2s:
        vd = "STOP"
    return vd


def _match_draws(mi):
    mu = np.unique(mi)
    idx = {u: np.flatnonzero(mi == u) for u in mu}
    brng = np.random.default_rng(P.STEP5_SEED.value)
    d = [np.concatenate([idx[u] for u in brng.choice(mu, len(mu))]) for _ in range(P.STEP5_BOOT_B.value)]
    return d + [np.flatnonzero(mi != u) for u in mu]


def _bca_stat(fn, n, draws):
    return bca(np.array([fn(np.arange(n))] + [fn(d) for d in draws]))


def _civ(e, d=3):
    return f"{e[0]:.{d}f} [{e[1]:.{d}f}; {e[2]:.{d}f}]"


def stage_v3report():
    t0 = time.perf_counter()
    gate, dg, txt = stage_v2report(V3_PASS, V3_OPT, tag="v3", write_md=False)
    gates = {"v2": pd.read_csv(OUT / "step5_v2_gate_results.csv"), "v3": gate}
    for tag, *_ in P.STEP5_V3_SENS.value:
        gates[tag] = stage_v2report(*v3_paths(tag), tag=tag, variants=(MAIN,), write_md=False)[0]
    ps2, ps3 = pd.read_parquet(V2_PASS), pd.read_parquet(V3_PASS)
    oc3 = pd.read_parquet(V3_OPT, columns=KEYS + ["player_id", "is_receiver", "offside", "is_option", "f", "p", "p_raw",
                                                  f"EV_{MAIN}", "pi"])
    assert (ps2[KEYS].to_numpy() == ps3[KEYS].to_numpy()).all()
    bp = f"best_player_{MAIN}"
    fl = oc3.set_index(KEYS + ["player_id"])

    def look(df, col, c):
        return fl[c].reindex(pd.MultiIndex.from_frame(df[KEYS].assign(player_id=df[col].to_numpy()))).to_numpy()
    # ---------------- offside counts
    b2off = look(ps2, bp, "offside").astype(bool)
    rem = ~oc3["is_option"]
    offd = pd.DataFrame([
        {"stat": "offside options (all)", "value": int(oc3["offside"].sum())},
        {"stat": "offside options removed (offside and not chosen)", "value": int(rem.sum())},
        {"stat": "passes with >= 1 removed option",
         "value": int(rem.groupby([oc3["match_id"], oc3["event_id"]]).any().sum())},
        {"stat": "passes whose chosen receiver is offside (kept)",
         "value": int((oc3["offside"] & oc3["is_receiver"]).sum())},
        {"stat": f"passes whose v2 best-EV option ({MAIN}) was offside", "value": int(b2off.sum())},
        {"stat": "share of passes whose v2 best-EV option was offside", "value": float(b2off.mean())}])
    # ---------------- (v1) / (v2): the 15 user-reviewed v2 cases
    cases = pd.read_csv(OUT / "step5_v2_review_cases.csv")
    cases["event_id"] = cases["event_id"].astype(str)
    k3, k2 = ps3.set_index(KEYS), ps2.set_index(KEYS)
    vq = f"verdict_{MAIN}_q{QMAIN:g}"
    crow = []
    for c in cases.to_dict("records"):
        key = (c["match_id"], c["event_id"])
        r2, r3 = k2.loc[key], k3.loc[key]

        def g(pid, col):
            return fl[col].get((c["match_id"], c["event_id"], int(pid)), np.nan)
        lab = ("flagged infeasible" if c["case"] in P.STEP5_V3_USER_FLAGGED.value else
               "user OK" if c["case"] in P.STEP5_V3_USER_OK.value else "other")
        crow.append({"case": c["case"], "user": lab, "v2_best": int(r2[bp]),
                     "v2_best_offside": bool(g(r2[bp], "offside")), "v2_best_p_raw": g(r2[bp], "p_raw"),
                     "v2_best_f": g(r2[bp], "f"), "v3_best": int(r3[bp]), "v3_best_p_raw": g(r3[bp], "p_raw"),
                     "v3_best_f": g(r3[bp], "f"), "best_changed": int(r3[bp]) != int(r2[bp]),
                     "chosen": int(r3["chosen_player"]), "chosen_f": r3["f_chosen"], "D_v2": r2[f"D_{MAIN}"],
                     "D_v3": r3[f"D_{MAIN}"], "D_sign_same": bool(np.sign(r2[f"D_{MAIN}"]) == np.sign(r3[f"D_{MAIN}"])),
                     "verdict_v2": r2[vq], "verdict_v3": r3[vq], "verdict_same": bool(r2[vq] == r3[vq])})
    cc = pd.DataFrame(crow)
    flg, okc = cc[cc["user"] == "flagged infeasible"], cc[cc["user"] == "user OK"]
    # ---------------- (v3) population
    draws = _match_draws(ps3["match_id"].to_numpy())
    n = len(ps3)
    fch = ps3["f_chosen"].to_numpy(float)
    fopt = oc3[oc3["is_option"]].groupby(KEYS, sort=False)["f"].mean().reindex(
        pd.MultiIndex.from_frame(ps3[KEYS])).to_numpy()
    thr = float(np.nanquantile(fch, P.STEP5_V3_LOWF_Q.value))
    fb3, fb2 = look(ps3, bp, "f"), look(ps2, bp, "f")
    low3, low2 = (fb3 < thr).astype(float), (fb2 < thr).astype(float)
    nb = ~b2off
    b3, b2 = ps3[bp].to_numpy(), ps2[bp].to_numpy()
    qlab = f"f < q{P.STEP5_V3_LOWF_Q.value:g}(chosen f)"
    pop = []
    for lab, fn in (("mean f, chosen options", lambda d: np.nanmean(fch[d])),
                    ("mean f, all non-offside options (pass mean)", lambda d: np.nanmean(fopt[d])),
                    ("mean f chosen - mean f options", lambda d: np.nanmean(fch[d] - fopt[d])),
                    ("share chosen with f = 1 (most feasible of its pass)", lambda d: np.nanmean(fch[d] >= 1 - 1e-12)),
                    (f"share best-EV with {qlab}: v3", lambda d: low3[d].mean()),
                    (f"share best-EV with {qlab}: v2 best", lambda d: low2[d].mean()),
                    ("difference v3 - v2", lambda d: low3[d].mean() - low2[d].mean()),
                    ("difference v3 - v2, passes whose v2 best was not offside",
                     lambda d: low3[d][nb[d]].mean() - low2[d][nb[d]].mean()),
                    ("mean f of best-EV option: v3", lambda d: np.nanmean(fb3[d])),
                    ("mean f of best-EV option: v2 best", lambda d: np.nanmean(fb2[d])),
                    ("share best-EV option changed v2 -> v3", lambda d: (b3[d] != b2[d]).mean())):
        e = _bca_stat(fn, n, draws)
        pop.append({"stat": lab, "value": e[0], "lo": e[1], "hi": e[2]})
    pop.append({"stat": "LEARNED low-f threshold (quantile of chosen f)", "value": thr, "lo": np.nan, "hi": np.nan})
    popd = pd.DataFrame(pop)
    v3pass = bool(popd.loc[popd["stat"] == "difference v3 - v2", "hi"].iloc[0] < 0)
    # ---------------- (v5) decision diagnostics v3 vs v2
    dg2 = pd.read_csv(OUT / "step5_v2_diag.csv")
    stats = ["spearman vs player mean xpass", "spearman vs player mean ball_x_ctx",
             "spearman vs player mean possession_epv_for_start", "adjusted R2 on position group (role)",
             "rel residualised on ball_x_ctx+dist_chosen+xpass"]
    v5 = []
    for out_ in ("D", "Dpct"):
        for st in stats:
            a_ = dg2[(dg2["variant"] == MAIN) & (dg2["output"] == out_) & (dg2["stat"] == st)]
            b_ = dg[(dg["variant"] == MAIN) & (dg["output"] == out_) & (dg["stat"] == st)]
            v5.append({"output": out_, "stat": st, "v2": _civ(a_[["value", "lo", "hi"]].iloc[0].to_numpy()),
                       "v3": _civ(b_[["value", "lo", "hi"]].iloc[0].to_numpy())})
    v5d = pd.DataFrame(v5)
    # ---------------- (v4) gate summary per version (main variant) and verdict per variant
    crits = ["G1a rel(D) - R2_oof", "G1b rel(D residualised on SC)", "G2 rel D", f"G2 rel support v2 q={QMAIN:g}"]
    lab_ = {"v2": "v2 (offside kept, no f)", "v3": "v3 main (offside removed, f / max f)", "v3s1": "S1 offside kept",
            "v3s2": "S2 f = p_exec / max p_exec", "v3s3": "S3 raw sigmoid f (pre-registered level)",
            "v3s4": "S4 failure-to-execute loss at the destination nearest the ball"}
    svr = []
    for tag in ["v3"] + [t[0] for t in P.STEP5_V3_SENS.value]:
        pss = pd.read_parquet(V3_PASS if tag == "v3" else v3_paths(tag)[0], columns=KEYS + [bp])
        ks = pss.set_index(KEYS)[bp]
        fbs = look(pss, bp, "f")
        row = {"version": tag, "share best-EV with low f (main f, main threshold)": float(np.nanmean(fbs < thr)),
               "mean f of best-EV option": float(np.nanmean(fbs))}
        for c in cases[cases["case"].isin(P.STEP5_V3_USER_FLAGGED.value)].to_dict("records"):
            b_ = int(ks.loc[(c["match_id"], c["event_id"])])
            fv = fl["f"].get((c["match_id"], c["event_id"], b_), np.nan)
            row[f"case {c['case']}: best (f)"] = f"{b_} ({fv:.3f})"
        svr.append(row)
    svd = pd.DataFrame(svr)
    srow = []
    for tg, gg in gates.items():
        g_ = gg[gg["variant"] == MAIN].set_index("criterion")
        row = {"version": lab_[tg]}
        for cr in crits + [k for k in g_.index if k.startswith("G3 d")]:
            e = g_.loc[cr]
            row[cr.split(" testable")[0]] = f"{e['value']:.3f} [{e['lo']:.3f}; {e['hi']:.3f}]" + (
                "" if pd.isna(e["pass"]) else (" P" if bool(e["pass"]) else " F"))
        row["verdict"] = _verdict(g_["pass"])
        srow.append(row)
    sens = pd.DataFrame(srow)
    vdd = pd.DataFrame([{"variant": nm, "verdict v2": _verdict(
        gates["v2"][gates["v2"]["variant"] == nm].set_index("criterion")["pass"]),
        "verdict v3": _verdict(gate[gate["variant"] == nm].set_index("criterion")["pass"])} for nm in VNAMES])
    for nm_, df_ in (("offside", offd), ("case_check", cc), ("population", popd), ("decision_diag_vs_v2", v5d),
                     ("sensitivity_gate", sens), ("verdicts", vdd), ("sensitivity_validation", svd)):
        df_.to_csv(OUT / f"step5_v3_{nm_}.csv", index=False)
    fp = pd.read_csv(OUT / "step5_v3_feas_params.csv")
    fi = pd.read_csv(OUT / "step5_v3_feas_ident.csv")
    ff = pd.read_csv(OUT / "step5_v3_feas_fit.csv")
    fc = pd.read_csv(OUT / "step5_v3_feas_curves.csv")
    fo = pd.read_csv(OUT / "step5_v3_feas_folds.csv")
    unch = flg.loc[~flg["best_changed"], "case"].tolist()
    vt = ["\n### v3.F Feasibility model (`pipeline/step5_feasibility.py`; [MEASURED] from `outputs/step5_v3_feas_*.csv`; "
          "CIs: match-cluster sandwich 95% for parameters and curves, BCa match bootstrap for the OOF fit)\n",
          md(fp, 4), "\nPer-fold fits (in-fold h, OOF use):\n", md(fo, 4),
          "\nIdentification (correlations from the sandwich covariance; Hessian of the full-data NLL):\n", md(fi, 3),
          "\nOOF fit per pass (5 match folds):\n", md(ff, 4),
          "\nf curves (raw sigmoid level; the other g at their median among non-offside options):\n", md(fc, 4),
          "\n### v3.V Validation (pre-registered v3.0 section 3; [MEASURED] from `outputs/step5_v3_*.csv`)\n",
          "**Offside removal** (`step5_v3_offside.csv`):\n", md(offd, 4),
          "\n**(v1)/(v2) user-reviewed v2 cases** (`step5_v3_case_check.csv`; a small expert check, not a statistical "
          "test):\n", md(cc, 3),
          f"\n- (v1) flagged infeasible best options replaced: **{int(flg['best_changed'].sum())}/{len(flg)}**"
          + (f" (unchanged: cases {', '.join(str(x) for x in unch)})" if unch else "") + ".",
          f"\n- (v2) user-OK cases: sign of D unchanged **{int(okc['D_sign_same'].sum())}/{len(okc)}**; support verdict "
          f"unchanged **{int(okc['verdict_same'].sum())}/{len(okc)}**.",
          "\n\n**(v3) population** (BCa match bootstrap; `step5_v3_population.csv`):\n", md(popd, 4),
          f"\n- Pre-registered rule (BCa upper bound of v3 - v2 < 0): **{'PASS' if v3pass else 'FAIL'}**.\n",
          "\n**(v5) decision score vs xPass / ball x / role, v2 vs v3** (main variant):\n", md(v5d),
          "\n**(v4) Gate per version, main variant** (P = pass, F = fail):\n", md(sens),
          "\nVerdict per variant, v3 vs v2:\n", md(vdd),
          "\nSensitivity validation (low-f share among best-EV options and the flagged cases, main variant; f and "
          "threshold of the main version):\n", md(svd, 4),
          f"\n\n_v3report runtime {time.perf_counter() - t0:.0f} s._\n"]
    mdp = OUT / "step5_gate.md"
    body = mdp.read_text(encoding="utf-8")
    marker = "<!-- V3 RESULTS BELOW ARE WRITTEN BY pipeline/step5_gate.py --stage v3report -->"
    hand = "<!-- V3 HAND-WRITTEN NOTES BELOW (kept by --stage v3report) -->"
    notes = hand + body.split(hand, 1)[1] if hand in body else ""
    mdp.write_text(body.split(marker)[0] + marker + "\n" + "\n".join(txt + vt) + ("\n" + notes if notes else ""),
                   encoding="utf-8")
    for d_ in (offd, cc, popd, v5d, sens, vdd, svd):
        print(d_.to_string())
    log(f"v3 report done in {time.perf_counter() - t0:.0f} s")


def stage_v3cases():
    """v3 review: 15 NEW stratified cases (seed STEP5_V3_CASE_SEED, passes not in the v2 set) + the flagged v2 cases
    re-rendered with v3 outputs -> outputs/step5_review_v3/ (PNG per case + review_page.md)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from mplsoccer import Pitch
    from analytics_cup import loaders as L
    rdir = OUT / "step5_review_v3"
    rdir.mkdir(exist_ok=True)
    ps, oc, ps2 = pd.read_parquet(V3_PASS), pd.read_parquet(V3_OPT), pd.read_parquet(V2_PASS)
    v2c = pd.read_csv(OUT / "step5_v2_review_cases.csv")
    v2c["event_id"] = v2c["event_id"].astype(str)
    Dc, ah = f"D_{MAIN}", f"ahogado_{MAIN}_q{QMAIN:g}_v{VQMAIN:g}"
    inv2 = pd.MultiIndex.from_frame(ps[KEYS]).isin(pd.MultiIndex.from_frame(v2c[KEYS]))
    valid = ps[Dc].notna() & ~inv2
    tail = P.STEP5_V2_CASE_TAIL.value
    masks = {"decision high": valid & (ps[Dc] >= ps.loc[ps[Dc].notna(), Dc].quantile(1 - tail)),
             "decision low": valid & (ps[Dc] <= ps.loc[ps[Dc].notna(), Dc].quantile(tail)),
             "ahogado": valid & (ps[ah] == 1), "yermo": valid & (ps[ah] == 0), "random": valid}
    rng = np.random.default_rng(P.STEP5_V3_CASE_SEED.value)
    used, sel = set(), []
    for lab, k in P.STEP5_V2_CASE_STRATA.value:
        cand = [i for i in np.flatnonzero(masks[lab].to_numpy()) if i not in used]
        for i in rng.choice(cand, k, replace=False):
            used.add(int(i))
            sel.append((lab, int(i), None))
    pos = pd.Series(np.arange(len(ps)), index=pd.MultiIndex.from_frame(ps[KEYS]))
    for cn in P.STEP5_V3_RERENDER.value:
        r = v2c[v2c["case"] == cn].iloc[0]
        sel.append((f"v2 caso {cn} (re-render v3)", int(pos[(r["match_id"], r["event_id"])]), cn))
    cs = ps.iloc[[i for _, i, _ in sel]].copy()
    cs.insert(0, "stratum", [lab for lab, _, _ in sel])
    cs.insert(0, "case", [f"{j + 1}" if c2 is None else f"v2-{c2}" for j, (_, _, c2) in enumerate(sel)])
    cs["v2_case"] = pd.Series([c2 for _, _, c2 in sel], index=cs.index, dtype=object)
    cs["v2_best"] = ps2[f"best_player_{MAIN}"].to_numpy()[[i for _, i, _ in sel]]
    keys = cs[KEYS]
    dest = pd.read_parquet(CACHE / "step3v7_option_psuccess.parquet", columns=KEYS + ["player_id", "dest_x", "dest_y",
                                                                                     "traj"])
    dest = dest.merge(keys, on=KEYS)
    pl = pd.read_parquet(CACHE / "step1c_players.parquet").merge(keys, on=KEYS)
    oc = oc.merge(keys, on=KEYS).merge(dest, on=KEYS + ["player_id"], how="left")
    meta = {}
    for mid in cs["match_id"].unique():
        m = L.load_match(int(mid))
        meta[mid] = (m, L.players_table(m).set_index("player_id")["number"].to_dict())
    COL = {"att": "#0072B2", "def": "#D55E00", "chosen": "#009E73", "best": "#E69F00", "typ": "#CC79A7",
           "other": "#999999", "off": "#BBBBBB"}  # Okabe-Ito colour-blind-safe palette (TABLE_ONLY: display)
    evm = f"EV_{MAIN}"
    page, rows = [], []
    for rd in cs.to_dict("records"):
        mid, eid = rd["match_id"], rd["event_id"]
        m, num = meta[mid]
        N = lambda pid: num.get(int(pid), "?")  # noqa: E731
        o = oc[(oc["match_id"] == mid) & (oc["event_id"] == eid)]
        q = pl[(pl["match_id"] == mid) & (pl["event_id"] == eid)].copy()
        q["vxp"] = q["vx"].where(q["vx"].notna(), q["vx_cen"])
        q["vyp"] = q["vy"].where(q["vy"].notna(), q["vy_cen"])
        pas_ = q[q["is_passer"]].iloc[0]
        pitch = Pitch(pitch_type="skillcorner", pitch_length=m["pitch_length"], pitch_width=m["pitch_width"],
                      pitch_color="white", line_color="#7f7f7f", line_zorder=1)
        fig, ax = pitch.draw(figsize=(15, 10.5))
        best_pid, typ_pid, ch_pid = rd[f"best_player_{MAIN}"], rd["typical_player"], rd["chosen_player"]
        for od in o.to_dict("records"):
            if not np.isfinite(od["dest_x"]):
                continue
            pid = od["player_id"]
            isopt = bool(od["is_option"])
            if pid == ch_pid:
                c, lw, ls, z = COL["chosen"], 5, "-", 6
            elif not isopt:
                c, lw, ls, z = COL["off"], 1.4, ":", 2
            elif pid == best_pid:
                c, lw, ls, z = COL["best"], 4, "-", 5
            elif pid == typ_pid:
                c, lw, ls, z = COL["typ"], 3.5, ":", 4
            else:
                c, lw, ls, z = COL["other"], 1.6, "--", 3
            ax.annotate("", xy=(od["dest_x"], od["dest_y"]), xytext=(pas_["x"], pas_["y"]), zorder=z,
                        arrowprops=dict(arrowstyle="-|>", color=c, lw=lw, ls=ls, mutation_scale=18, alpha=0.9))
            ux, uy = od["dest_x"] - pas_["x"], od["dest_y"] - pas_["y"]
            nn = max(np.hypot(ux, uy), 1e-6)
            if pid == typ_pid and isopt:
                ax.scatter([od["dest_x"]], [od["dest_y"]], s=700, facecolors="none", edgecolors=COL["typ"], lw=3,
                           zorder=8)
            tr = "elevado" if od["traj"] == "lofted" else "raso"
            lbl = (f"#{N(pid)}  FUERA DE JUEGO\n(no es opción)" if not isopt else
                   f"#{N(pid)} {tr}  p {od['p']:.2f} (f_rel {od['f']:.2f})\nEV {od[evm]:.3f}  π {od['pi']:.2f}")
            ax.text(od["dest_x"] + 4.5 * ux / nn, od["dest_y"] + 4.5 * uy / nn, lbl,
                    fontsize=9.5, ha="center", va="center", zorder=11, color="black" if isopt else "#666666",
                    bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=c, lw=1.5 if c not in (COL["other"], COL["off"])
                              else 0.8, alpha=0.88))
        for team, c in ((True, COL["att"]), (False, COL["def"])):
            t = q[q["is_attacker"] == team]
            for tt in t.itertuples(index=False):
                if np.isfinite(tt.vxp) and np.isfinite(tt.vyp):
                    ax.annotate("", xy=(tt.x + tt.vxp, tt.y + tt.vyp), xytext=(tt.x, tt.y), zorder=7,
                                arrowprops=dict(arrowstyle="->", color=c, lw=1.8))
            pitch.scatter(t["x"], t["y"], ax=ax, s=420, color=c, edgecolors="black", linewidth=1.2, zorder=8)
            for tt in t.itertuples(index=False):
                ax.text(tt.x, tt.y, str(N(tt.player_id)), color="white", fontsize=9, ha="center", va="center",
                        fontweight="bold", zorder=10)
        pitch.scatter([pas_["x"]], [pas_["y"]], ax=ax, s=900, facecolors="none", edgecolors="black", linewidth=3.5,
                      zorder=9)
        v = rd[f"verdict_{MAIN}_q{QMAIN:g}"]
        sup = ("sin buena opción: " + ("ahogado" if rd[ah] == 1 else "yermo")) if v == 1 else "había buena opción"
        home, away = m["home_team"]["short_name"], m["away_team"]["short_name"]
        ax.set_title(f"Caso {rd['case']} ({rd['stratum']}) · {home} vs {away} (match {mid}) · min {rd['minute_start']}"
                     f" · D = {rd[Dc]:+.4f} (percentil π {rd[f'Dpct_{MAIN}']:.2f}) · apoyo: {sup}"
                     "\nf_rel = factibilidad relativa a la opción más ejecutable de ese pase (1,00 = la más ejecutable, "
                     "no 'seguro')", fontsize=13)
        info = (f"Elegida #{N(ch_pid)}: EV {rd[f'EV_chosen_{MAIN}']:.4f} (f_rel {rd['f_chosen']:.2f})   |   EV típica Σπ·EV "
                f"{rd[f'EV_typical_{MAIN}']:.4f} (más probable #{N(typ_pid)})   |   Mejor EV #{N(best_pid)}: "
                f"{rd[f'maxEV_{MAIN}']:.4f}   |   referencia apoyo q={QMAIN:g}: {rd[f'ref_{MAIN}_q{QMAIN:g}']:.4f}; "
                f"líneas viables {rd[f'n_viable_v{VQMAIN:g}']:.0f} (habitual {rd[f'n_viable_ref_v{VQMAIN:g}']:.1f})   |   "
                f"resultado: {rd['pass_outcome']}")
        ax.text(0.5, -0.085, info, transform=ax.transAxes, ha="center", va="top", fontsize=10.5, wrap=True)
        hs = [Line2D([], [], marker="o", ls="", color=COL["att"], mec="black", ms=13, label="atacantes (pasan)"),
              Line2D([], [], marker="o", ls="", color=COL["def"], mec="black", ms=13, label="defensores"),
              Line2D([], [], marker="o", ls="", mfc="none", mec="black", mew=3, ms=18, label="pasador"),
              Line2D([], [], color=COL["chosen"], lw=5, label="opción elegida"),
              Line2D([], [], color=COL["best"], lw=4, label="opción de mayor EV"),
              Line2D([], [], color=COL["typ"], lw=3.5, ls=":", marker="o", mfc="none", ms=14,
                     label="opción más típica (max π)"),
              Line2D([], [], color=COL["other"], lw=1.6, ls="--", label="otras opciones"),
              Line2D([], [], color=COL["off"], lw=1.4, ls=":", label="fuera de juego (no es opción)"),
              Line2D([], [], color="black", lw=1.8, marker=">", label="velocidad (desplazamiento en 1 s)")]
        ax.legend(handles=hs, loc="upper center", bbox_to_anchor=(0.5, -0.005), ncol=5, fontsize=10.5, frameon=False)
        fn = f"case{rd['case'].replace('-', '')}_{rd['stratum'].split(' (')[0].replace(' ', '_')}_{mid}_{eid}.png"
        fig.savefig(rdir / fn, dpi=110, bbox_inches="tight")
        plt.close(fig)
        evc, typ, evb = rd[f"EV_chosen_{MAIN}"], rd[f"EV_typical_{MAIN}"], rd[f"maxEV_{MAIN}"]
        nvi, nvr, ref = rd[f"n_viable_v{VQMAIN:g}"], rd[f"n_viable_ref_v{VQMAIN:g}"], rd[f"ref_{MAIN}_q{QMAIN:g}"]
        ob = o[o["player_id"] == best_pid].iloc[0]
        best_txt = ("y además era la opción de mayor EV" if best_pid == ch_pid else
                    f"la opción de mayor EV era el jugador {N(best_pid)} (EV {_es(evb)}, p {_es(ob['p'], 2)}, "
                    f"f {_es(ob['f'], 2)})")
        dec_txt = (f"eligió al jugador {N(ch_pid)} (EV {_es(evc)}, f {_es(rd['f_chosen'], 2)}) frente a {_es(typ)} de la "
                   f"elección típica en esa situación; {best_txt}")
        sup_txt = (f"no había buena opción (mejor EV {_es(evb, 4)}, por debajo de la referencia {_es(ref, 4)}) "
                   + (f"y casi no había líneas viables ({nvi:.0f} frente a {_es(nvr, 1)} habituales): pasador ahogado"
                      if rd[ah] == 1 else f"aunque había {nvi:.0f} líneas viables: ninguna llevaba a ningún sitio (yermo)"))
        st = rd["stratum"]
        if st == "decision high":
            say = f"buena decisión; {dec_txt}."
        elif st == "decision low":
            say = f"mala decisión; {dec_txt}."
        elif st in ("ahogado", "yermo"):
            say = f"{sup_txt}. Decisión: {dec_txt}."
        else:
            say = (f"decisión {'por encima' if rd[Dc] > 0 else 'por debajo'} de lo típico; {dec_txt}. Apoyo: "
                   + (sup_txt if v == 1 else "había al menos una buena opción") + ".")
        if rd["v2_case"] is not None:
            o2 = o[o["player_id"] == rd["v2_best"]].iloc[0]
            why = "estaba en fuera de juego (ya no es opción)" if not bool(o2["is_option"]) else (
                f"ahora tiene f {_es(o2['f'], 2)} (p sin factibilidad {_es(o2['p_raw'], 2)} → p {_es(o2['p'], 2)})")
            chg = ("**Cambio respecto a v2:** la mejor opción v2 era el jugador "
                   f"{N(rd['v2_best'])}, que {why}; " + ("la mejor opción v3 sigue siendo la misma." if int(
                       rd["v2_best"]) == int(best_pid) else f"la mejor opción v3 es el jugador {N(best_pid)}."))
        else:
            chg = ""
        page += [f"## Caso {rd['case']} — {st}", "",
                 f"Partido {home} vs {away} (match {mid}) · evento {eid} · periodo {rd['period']} · minuto "
                 f"{rd['minute_start']} · frame {rd['frame']}", "", f"**El modelo dice:** {say}", ""]
        if chg:
            page += [chg, ""]
        page += [f"![Caso {rd['case']}]({fn})", "",
                 "**¿Tiene sentido?** _(deja una nota aquí: sí / no / dudoso, y por qué)_", ""]
        rows.append({k: rd[k] for k in ("case", "stratum", "match_id", "event_id", "period", "minute_start", "frame",
                                        "passer_id", "chosen_player", "typical_player", f"best_player_{MAIN}",
                                        "v2_best", f"EV_chosen_{MAIN}", f"EV_typical_{MAIN}", f"maxEV_{MAIN}", Dc,
                                        f"Dpct_{MAIN}", f"verdict_{MAIN}_q{QMAIN:g}", ah, "f_chosen", "pass_outcome")}
                    | {"best_f": ob["f"], "png": fn})
    pd.DataFrame(rows).to_csv(OUT / "step5_v3_review_cases.csv", index=False)
    head = [
        "# Step 5 v3: revisión de casos", "",
        f"15 casos **nuevos** de las salidas v3 (variante {MAIN}), estratificados como en v2: 4 decisión alta (decil "
        "superior de D), 4 decisión baja (decil inferior), 2 ahogado, 2 yermo y 3 al azar, sacados de pases que **no** "
        f"estaban en la revisión v2 (semilla `STEP5_V3_CASE_SEED` = {P.STEP5_V3_CASE_SEED.value}). Al final, los casos "
        f"v2 que marcaste ({', '.join(str(c) for c in P.STEP5_V3_RERENDER.value)}) dibujados otra vez con v3 para ver "
        "el cambio. Lista con claves: `outputs/step5_v3_review_cases.csv`.", "",
        "**Qué cambia en v3.** (1) Un jugador en fuera de juego ya no es una opción: se dibuja en gris punteado y no "
        "cuenta para la mejor EV, la elección típica ni el apoyo. (2) **p ahora incluye la factibilidad**: p = f × "
        "p_éxito, donde f (0–1) mide lo ejecutable que es el pase con la geometría del momento (hacia dónde se mueve el "
        "pasador, presión sobre él, defensores en la línea del pase, raso o elevado, a un toque); f = 1 es la opción "
        "más ejecutable de esa jugada. f se aprende de qué pases eligen de verdad los jugadores, una vez descontado "
        "su valor. Un pase infactible cuenta como pérdida.", "",
        "**Cómo leer la imagen.** El campo está en sentido de ataque: el equipo que pasa ataca hacia la derecha. Azul = "
        "equipo que pasa; naranja rojizo = defensores; el número es el dorsal. El círculo negro grueso marca al pasador. "
        "Cada flecha va del pasador al destino esperado de la opción, con raso / elevado, p (ya con factibilidad), f, "
        "EV (valor esperado en EPV) y π (probabilidad de que un jugador típico elija esa opción). **Verde** = elegida; "
        "**naranja** = mayor EV; **rosa punteada** = la más típica; **gris discontinua** = otras opciones; **gris "
        "punteada** = fuera de juego. Las flechas finas son la velocidad (desplazamiento en 1 s). D = EV elegida − EV "
        "típica (Σ π·EV).", ""]
    (rdir / "review_page.md").write_text("\n".join(head + page) + "\n", encoding="utf-8")
    log(f"v3 cases: {len(rows)} images in {rdir}")


# ============================================================================================ v4 (pre-registered 20-10)
V4_PASS, V4_OPT = CACHE / "step5v4_pass_outputs.parquet", CACHE / "step5v4_option_outputs.parquet"
V4S_PASS, V4S_OPT = CACHE / "step5v4sup_pass_outputs.parquet", CACHE / "step5v4sup_option_outputs.parquet"
V4_VARS = tuple(tuple(v) for v in P.STEP5_V4_VARIANTS.value)
V4_MAIN = V4_VARS[0][0]
V4_VN = [v[0] for v in V4_VARS]
V4_RDIR = OUT / "step5_review_v4"


def stage_v4build():
    if not ONLY or "main" in ONLY:
        stage_v2build(V4_PASS, V4_OPT, ev_final=V4_VARS)
    if not ONLY or "sup" in ONLY:
        stage_v2build(V4S_PASS, V4S_OPT, ev_final=V4_VARS[:1], supported_only=True)


def _verdict_v4(g):
    """v2.0 rule with G3 amended (v4.0): judged on the xPass-based references only."""
    g1 = bool(g["G1a rel(D) - R2_oof"]) and bool(g["G1b rel(D residualised on SC)"])
    g2d, g2s = bool(g["G2 rel D"]), bool(g[f"G2 rel support v2 q={QMAIN:g}"])
    g3k = [k for k in g.index if k.startswith("G3 d") and "testable=True" in k
           and k.split("[")[1].split("]")[0] in P.STEP5_V4_G3_REFS.value]
    g3 = len(g3k) > 0 and all(bool(g[k]) for k in g3k)
    vd = "CONTINUE (pending G4 review)" if (g1 and g2d and g2s and g3) else ("REORIENT" if (g2d or g2s) else "STOP")
    if not g1 and not g3 and not g2s:
        vd = "STOP"
    return vd, g1, g2d, g2s, g3


def _jerseys(mids):
    from analytics_cup import loaders as L
    return {int(m): L.players_table(L.load_match(int(m))).set_index("player_id")["number"].to_dict() for m in mids}


def stage_v4report():
    t0 = time.perf_counter()
    M4, vq = V4_MAIN, f"verdict_{V4_MAIN}_q{QMAIN:g}"
    gate, dg, txt = stage_v2report(V4_PASS, V4_OPT, tag="v4", vnames=V4_VN, write_md=False)
    gs, dgs, _ = stage_v2report(V4S_PASS, V4S_OPT, tag="v4_sup", vnames=[M4], write_md=False)
    nop = P.STEP5_V4_G3_NOPOWER.value
    # ---------------- gate summary per version, v4 rule (G3 amended) and v2 rule (info)
    crits = ["G1a rel(D) - R2_oof", "G1b rel(D residualised on SC)", "G2 rel D", "G2 rel Dpct (info)",
             f"G2 rel support v2 q={QMAIN:g}"]
    lab_ = {"ev": "main: EV (V_success v3)", "ev_v2": "(b) EV_v2", "ev_v4": "(b) EV_v4", "ev_v4j": "(b) EV_v4j",
            "zone": "(c) zone V"}
    srow, vl = [], []
    for lab, gg, nm in [(lab_.get(v, v), gate, v) for v in V4_VN] + [("(a) supported options only", gs, M4)]:
        g_ = gg[gg["variant"] == nm].set_index("criterion")
        row = {"version": lab}
        for cr in crits + [k for k in g_.index if k.startswith("G3 d")] + \
                [k for k in g_.index if k.startswith("G3 info: d percentile")]:
            e = g_.loc[cr]
            ne = any(f"[{r}]" in cr for r in nop) and cr.startswith("G3 d")
            row[cr.split(" testable")[0]] = f"{e['value']:.3f} [{e['lo']:.3f}; {e['hi']:.3f}]" + (
                " n/e (no power)" if ne else "" if pd.isna(e["pass"]) else (" P" if bool(e["pass"]) else " F"))
        vd, g1, g2d, g2s, g3 = _verdict_v4(g_["pass"])
        row["verdict (v4 rule, G3 amended)"], row["verdict (v2 rule, info)"] = vd, _verdict(g_["pass"])
        srow.append(row)
        vl.append(f"- **{lab}**: G1 {'PASS' if g1 else 'FAIL'}; G2 D {'PASS' if g2d else 'FAIL'}, support "
                  f"{'PASS' if g2s else 'FAIL'}; G3 (xPass refs) {'PASS' if g3 else 'FAIL'}; G3 vs EPV-added: not "
                  f"evaluable (no power) -> **{vd}** (v2 rule: {row['verdict (v2 rule, info)']})")
    sens = pd.DataFrame(srow)
    # ---------------- (a) supported-only: player rankings vs main and pass-level shares
    cons = pd.read_csv(OUT / "step5_constants.csv").set_index("name")["value"]
    nmp = float(cons["STEP5_LEARNED_NMIN_passer_period_q0.5"])
    nmo = float(cons["STEP5_LEARNED_NMIN_offball_period_q0.5"])
    pcols = [f"D_{M4}", f"Dpct_{M4}", f"best_player_{M4}", vq]
    ps = pd.read_parquet(V4_PASS, columns=KEYS + ["passer_id", "period", "chosen_player", "f_chosen"] + pcols)
    pss = pd.read_parquet(V4S_PASS, columns=KEYS + pcols).rename(columns={c: c + "_sup" for c in pcols})
    ps = ps.merge(pss, on=KEYS, how="left", validate="one_to_one")
    g2c = f"good2_{M4}_q{QMAIN:g}"
    oc = pd.read_parquet(V4_OPT, columns=KEYS + ["player_id", "period", "is_option", "is_receiver", "supported", "f", "p",
                                                 "p_raw", f"EV_{M4}", g2c])
    oc = oc.merge(pd.read_parquet(V4S_OPT, columns=KEYS + ["player_id", g2c]).rename(columns={g2c: g2c + "_sup"}),
                  on=KEYS + ["player_id"], how="left", validate="one_to_one")
    ps["player"], oc["player"] = ps["passer_id"], oc["player_id"]
    eng = EngineJ(ps["match_id"].to_numpy(), np.concatenate([ps["player"].to_numpy(), oc["player"].to_numpy()]))
    rk = []
    for unit, df_, c, nm in (("passer", ps, f"D_{M4}", nmp), ("passer", ps, f"Dpct_{M4}", nmp),
                             ("offball", oc, g2c, nmo)):
        ag = eng.agg(df_, [c, c + "_sup"], "period")[0]
        F1 = Engine.scores(ag[c], nm)[2]
        F2 = Engine.scores(ag[c + "_sup"], nm, Nref=ag[c][1])[2]
        e = bca(rowspear(F1, F2))
        rk.append({"player score": c, "unit": unit, "spearman main vs supported-only": e[0], "lo": e[1], "hi": e[2],
                   "n_players": int((np.isfinite(F1[0]) & np.isfinite(F2[0])).sum())})
    rkd = pd.DataFrame(rk)
    fl = oc.set_index(KEYS + ["player_id"])

    def look(df, col, c):
        return fl[c].reindex(pd.MultiIndex.from_frame(df[KEYS].assign(player_id=df[col].to_numpy()))).to_numpy()
    draws = _match_draws(ps["match_id"].to_numpy())
    n = len(ps)
    bsup = look(ps, f"best_player_{M4}", "supported").astype(float)
    csup = look(ps, "chosen_player", "supported").astype(float)
    chg = (ps[f"best_player_{M4}"] != ps[f"best_player_{M4}_sup"]).to_numpy(float)
    d1, d2 = ps[f"D_{M4}"].to_numpy(float), ps[f"D_{M4}_sup"].to_numpy(float)
    v1_, v2_ = ps[vq].to_numpy(float), ps[vq + "_sup"].to_numpy(float)
    ocv = oc[oc["is_option"]]
    osup = ocv.groupby(KEYS, sort=False)["supported"].mean().reindex(pd.MultiIndex.from_frame(ps[KEYS])).to_numpy()

    def spear_(a_, b_):
        m = np.isfinite(a_) & np.isfinite(b_)
        return np.corrcoef(rankdata(a_[m]), rankdata(b_[m]))[0, 1]
    sup_rows = []
    for lab, fn in (("share of options supported (pass mean, non-offside options)", lambda d: np.nanmean(osup[d])),
                    ("share of chosen options supported", lambda d: np.nanmean(csup[d])),
                    ("share of main best-EV options NOT supported", lambda d: 1 - np.nanmean(bsup[d])),
                    ("share of passes whose best-EV option changes (main -> supported-only)", lambda d: chg[d].mean()),
                    ("share of passes with the same sign of D", lambda d: np.nanmean(np.sign(d1[d]) == np.sign(d2[d]))),
                    ("pass-level Spearman D main vs supported-only", lambda d: spear_(d1[d], d2[d])),
                    ("support verdict rate (q=0.10): main", lambda d: np.nanmean(v1_[d])),
                    ("support verdict rate (q=0.10): supported-only", lambda d: np.nanmean(v2_[d])),
                    ("share of passes with the same support verdict",
                     lambda d: np.nanmean((v1_[d] == v2_[d])[np.isfinite(v1_[d]) & np.isfinite(v2_[d])]))):
        e = _bca_stat(fn, n, draws)
        sup_rows.append({"stat": lab, "value": e[0], "lo": e[1], "hi": e[2]})
    supd = pd.DataFrame(sup_rows)
    # ---------------- low-f best-EV share, v4 vs v3 (v3 learned threshold, each version's own f)
    pop3 = pd.read_csv(OUT / "step5_v3_population.csv")
    thr = float(pop3.loc[pop3["stat"].str.startswith("LEARNED low-f"), "value"].iloc[0])
    ps3 = pd.read_parquet(V3_PASS, columns=KEYS + [f"best_player_{MAIN}", "chosen_player", f"D_{MAIN}",
                                                   f"verdict_{MAIN}_q{QMAIN:g}"])
    assert (ps3[KEYS].to_numpy() == ps[KEYS].to_numpy()).all()
    oc3 = pd.read_parquet(V3_OPT, columns=KEYS + ["player_id", "f", "p", "p_raw", f"EV_{MAIN}"])
    fl3 = oc3.set_index(KEYS + ["player_id"])
    fb4 = look(ps, f"best_player_{M4}", "f")
    fb3 = fl3["f"].reindex(pd.MultiIndex.from_frame(ps3[KEYS].assign(player_id=ps3[f"best_player_{MAIN}"].to_numpy()))
                           ).to_numpy()
    l4, l3 = (fb4 < thr).astype(float), (fb3 < thr).astype(float)
    b4, b3 = ps[f"best_player_{M4}"].to_numpy(), ps3[f"best_player_{MAIN}"].to_numpy()
    dD4, dD3 = ps[f"D_{M4}"].to_numpy(float), ps3[f"D_{MAIN}"].to_numpy(float)
    pop = []
    for lab, fn in ((f"share best-EV with f < {thr:.4f} (v3 learned): v4", lambda d: l4[d].mean()),
                    ("same: v3", lambda d: l3[d].mean()), ("difference v4 - v3", lambda d: l4[d].mean() - l3[d].mean()),
                    ("mean f of best-EV option: v4", lambda d: np.nanmean(fb4[d])),
                    ("mean f of best-EV option: v3", lambda d: np.nanmean(fb3[d])),
                    ("share best-EV option changed v3 -> v4", lambda d: (b4[d] != b3[d]).mean()),
                    ("share same sign of D, v3 vs v4", lambda d: np.nanmean(np.sign(dD4[d]) == np.sign(dD3[d]))),
                    ("pass-level Spearman D v3 vs v4", lambda d: spear_(dD3[d], dD4[d]))):
        e = _bca_stat(fn, n, draws)
        pop.append({"stat": lab, "value": e[0], "lo": e[1], "hi": e[2]})
    popd = pd.DataFrame(pop)
    # ---------------- decision diagnostics v4 vs v3 (v3 values from step5_v3_decision_diag_vs_v2.csv)
    d3 = pd.read_csv(OUT / "step5_v3_decision_diag_vs_v2.csv")
    v5 = []
    for r in d3.to_dict("records"):
        b_ = dg[(dg["variant"] == M4) & (dg["output"] == r["output"]) & (dg["stat"] == r["stat"])]
        bs = dgs[(dgs["variant"] == M4) & (dgs["output"] == r["output"]) & (dgs["stat"] == r["stat"])]
        v5.append({"output": r["output"], "stat": r["stat"], "v2": r["v2"], "v3": r["v3"],
                   "v4": _civ(b_[["value", "lo", "hi"]].iloc[0].to_numpy()) if len(b_) else "",
                   "v4 supported-only": _civ(bs[["value", "lo", "hi"]].iloc[0].to_numpy()) if len(bs) else ""})
    v5d = pd.DataFrame(v5)
    # ---------------- re-check of the user-reviewed cases
    c2 = pd.read_csv(OUT / "step5_v2_review_cases.csv", dtype={"event_id": str})
    c2 = c2[c2["case"].isin(P.STEP5_V4_RECHECK_V2.value)].assign(set="v2", case=lambda d: d["case"].astype(str))
    c3 = pd.read_csv(OUT / "step5_v3_review_cases.csv", dtype={"case": str, "event_id": str})
    c3 = c3[c3["case"].isin(P.STEP5_V4_RECHECK_V3.value)].assign(set="v3")
    rc = pd.concat([c2[["set", "case", "match_id", "event_id"]], c3[["set", "case", "match_id", "event_id"]]])
    jer = _jerseys(rc["match_id"].unique())
    fin = pd.read_parquet(CACHE / P.STEP5_V4_FINAL_PQ.value,
                          columns=KEYS + ["player_id", "V_success", "V_loss_dest", "V_feas"]).merge(rc[KEYS], on=KEYS)
    ffl = fin.set_index(KEYS + ["player_id"])
    k4, k3 = ps.set_index(KEYS), ps3.set_index(KEYS)
    crow = []
    for c in rc.to_dict("records"):
        key = (c["match_id"], c["event_id"])
        r4, r3 = k4.loc[key], k3.loc[key]
        b4_, b3_, ch = int(r4[f"best_player_{M4}"]), int(r3[f"best_player_{MAIN}"]), int(r4["chosen_player"])
        J = lambda pid: jer[int(c["match_id"])].get(pid, "?")  # noqa: E731
        g4 = lambda pid, col: fl[col].get(key + (pid,), np.nan)  # noqa: E731
        g3 = lambda pid, col: fl3[col].get(key + (pid,), np.nan)  # noqa: E731
        gf = lambda pid, col: ffl[col].get(key + (pid,), np.nan)  # noqa: E731
        crow.append({"set": c["set"], "case": c["case"], "match_id": c["match_id"], "event_id": c["event_id"],
                     "chosen #": J(ch), "v3 best #": J(b3_), "v3 best f": g3(b3_, "f"), "v3 best p": g3(b3_, "p_raw"),
                     "v3 best EV(v3)": g3(b3_, f"EV_{MAIN}"), "v4 best #": J(b4_), "v4 best f": g4(b4_, "f"),
                     "v4 best p": g4(b4_, "p_raw"), "v4 best EV": g4(b4_, f"EV_{M4}"),
                     "v4 best V_success": gf(b4_, "V_success"), "v4 best V_loss_dest": gf(b4_, "V_loss_dest"),
                     "v4 best V_feas": gf(b4_, "V_feas"), "v4 best supported": bool(g4(b4_, "supported")),
                     "EV(v4) of v3 best": g4(b3_, f"EV_{M4}"), "best changed vs v3": b4_ != b3_,
                     "D v3": r3[f"D_{MAIN}"], "D v4": r4[f"D_{M4}"],
                     "D sign same": bool(np.sign(r3[f"D_{MAIN}"]) == np.sign(r4[f"D_{M4}"])),
                     "support verdict v3": r3[f"verdict_{MAIN}_q{QMAIN:g}"], "support verdict v4": r4[vq]})
    cc = pd.DataFrame(crow)
    for nm_, df_ in (("sensitivity_gate", sens), ("supported_rankings", rkd), ("supported_shares", supd),
                     ("population_vs_v3", popd), ("decision_diag_vs_v3", v5d), ("case_recheck", cc)):
        df_.to_csv(OUT / f"step5_v4_{nm_}.csv", index=False)
    vt = [f"\n### v4.7 Gate per version and verdict (v4 rule: G3 amended, EPV-added not evaluable; P = pass, F = fail, "
          "n/e = not evaluable)\n", md(sens), "\n", "\n".join(vl),
          "\n\n### v4.8 Sensitivity (a): supported options only (`step5_v4_supported_*.csv`; BCa match bootstrap)\n",
          "Player rankings, main vs supported-only:\n", md(rkd, 3), "\nPass level:\n", md(supd, 4),
          "\n### v4.9 Diagnostics vs v3\n", "Decision score vs xPass / ball x / role (main variant; v2, v3 from "
          "`step5_v3_decision_diag_vs_v2.csv`):\n", md(v5d),
          "\nBest-EV options, v4 vs v3 (`step5_v4_population_vs_v3.csv`):\n", md(popd, 4),
          "\n### v4.10 Re-check of the user-reviewed cases (`step5_v4_case_recheck.csv`; expert check, not a test; "
          "# = jersey)\n", md(cc, 3),
          f"\n- Best option changed vs v3 in **{int(cc['best changed vs v3'].sum())}/{len(cc)}** cases; sign of D "
          f"unchanged in **{int(cc['D sign same'].sum())}/{len(cc)}**.",
          f"\n\n_v4report runtime {time.perf_counter() - t0:.0f} s._\n"]
    mdp = OUT / "step5_gate.md"
    body = mdp.read_text(encoding="utf-8")
    marker = "<!-- V4 RESULTS BELOW ARE WRITTEN BY pipeline/step5_gate.py --stage v4report -->"
    hand = "<!-- V4 HAND-WRITTEN NOTES BELOW (kept by --stage v4report) -->"
    notes = hand + body.split(hand, 1)[1] if hand in body else ""
    mdp.write_text(body.split(marker)[0] + marker + "\n" + "\n".join(txt + vt) + ("\n" + notes if notes else ""),
                   encoding="utf-8")
    pd.set_option("display.width", 250)
    for d_ in (sens, rkd, supd, popd, v5d, cc):
        print(d_.to_string())
    log(f"v4 report done in {time.perf_counter() - t0:.0f} s")


def stage_v4cases(ver="v4"):
    """v4 review: 15 NEW stratified cases (seed STEP5_V4_CASE_SEED, passes not in the v2 / v3 sets) -> static PNG per
    case + review_page.md in outputs/step5_review_v4/ (animations: pipeline/step5_animate.py --version v4)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from mplsoccer import Pitch
    from analytics_cup import loaders as L
    v5 = ver == "v5"
    FL = "P_ejec" if v5 else "f_rel"
    rdir = V5_RDIR if v5 else V4_RDIR
    rdir.mkdir(exist_ok=True)
    M4 = V4_MAIN
    ps, oc = (pd.read_parquet(V5_PASS), pd.read_parquet(V5_OPT)) if v5 else (pd.read_parquet(V4_PASS),
                                                                             pd.read_parquet(V4_OPT))
    prev = pd.concat([pd.read_csv(OUT / f, dtype={"event_id": str})[KEYS] for f in
                      ("step5_v2_review_cases.csv", "step5_v3_review_cases.csv")])
    Dc, ah = f"D_{M4}", f"ahogado_{M4}_q{QMAIN:g}_v{VQMAIN:g}"
    inprev = pd.MultiIndex.from_frame(ps[KEYS]).isin(pd.MultiIndex.from_frame(prev))
    valid = ps[Dc].notna() & ~inprev
    tail = P.STEP5_V2_CASE_TAIL.value
    masks = {"decision high": valid & (ps[Dc] >= ps.loc[ps[Dc].notna(), Dc].quantile(1 - tail)),
             "decision low": valid & (ps[Dc] <= ps.loc[ps[Dc].notna(), Dc].quantile(tail)),
             "ahogado": valid & (ps[ah] == 1), "yermo": valid & (ps[ah] == 0), "random": valid}
    rng = np.random.default_rng(P.STEP5_V4_CASE_SEED.value)
    used, sel = set(), []
    for lab, k in P.STEP5_V2_CASE_STRATA.value:
        cand = [i for i in np.flatnonzero(masks[lab].to_numpy()) if i not in used]
        for i in rng.choice(cand, k, replace=False):
            used.add(int(i))
            sel.append((lab, int(i)))
    cs = ps.iloc[[i for _, i in sel]].copy()
    cs.insert(0, "stratum", [lab for lab, _ in sel])
    cs.insert(0, "case", [f"{j + 1}" for j in range(len(sel))])
    if v5:  # the SAME 15 v4 cases (seed STEP5_V4_CASE_SEED), new numbers
        c4 = pd.read_csv(OUT / "step5_v4_review_cases.csv", dtype={"event_id": str, "case": str})
        cs = c4[["case", "stratum"] + KEYS].merge(ps, on=KEYS, how="left", validate="one_to_one")
        c4i = c4.set_index("case")
    keys = cs[KEYS]
    s3 = pd.read_parquet(CACHE / "step3v7_option_psuccess.parquet",
                         columns=KEYS + ["player_id", "dest_x", "dest_y", "traj", "tau_receiver_full",
                                         "tau_best_def_full"]).merge(keys, on=KEYS)
    fin = pd.read_parquet(CACHE / (P.STEP5_V5_FINAL_PQ.value if v5 else P.STEP5_V4_FINAL_PQ.value),
                          columns=KEYS + ["player_id", "V_success", "V_loss_dest", "V_feas"] + (
                              ["f_rel_v4", "g_supported"] if v5 else [])).merge(keys, on=KEYS)
    pl = pd.read_parquet(CACHE / "step1c_players.parquet").merge(keys, on=KEYS)
    oc = oc.merge(keys, on=KEYS).merge(s3, on=KEYS + ["player_id"], how="left").merge(fin, on=KEYS + ["player_id"],
                                                                                    how="left")
    meta = {}
    for mid in cs["match_id"].unique():
        m = L.load_match(int(mid))
        meta[mid] = (m, L.players_table(m).set_index("player_id")["number"].to_dict())
    COL = {"att": "#0072B2", "def": "#D55E00", "chosen": "#009E73", "best": "#E69F00", "typ": "#CC79A7",
           "other": "#999999", "off": "#BBBBBB"}  # Okabe-Ito colour-blind-safe palette (TABLE_ONLY: display)
    evm = f"EV_{M4}"
    page, rows = [], []
    for rd in cs.to_dict("records"):
        mid, eid = rd["match_id"], rd["event_id"]
        m, num = meta[mid]
        N = lambda pid: num.get(int(pid), "?")  # noqa: E731
        o = oc[(oc["match_id"] == mid) & (oc["event_id"] == eid)]
        q = pl[(pl["match_id"] == mid) & (pl["event_id"] == eid)].copy()
        q["vxp"] = q["vx"].where(q["vx"].notna(), q["vx_cen"])
        q["vyp"] = q["vy"].where(q["vy"].notna(), q["vy_cen"])
        pas_ = q[q["is_passer"]].iloc[0]
        pitch = Pitch(pitch_type="skillcorner", pitch_length=m["pitch_length"], pitch_width=m["pitch_width"],
                      pitch_color="white", line_color="#7f7f7f", line_zorder=1)
        fig, ax = pitch.draw(figsize=(15, 10.5))
        best_pid, typ_pid, ch_pid = rd[f"best_player_{M4}"], rd["typical_player"], rd["chosen_player"]
        for od in o.to_dict("records"):
            if not np.isfinite(od["dest_x"]):
                continue
            pid = od["player_id"]
            isopt = bool(od["is_option"])
            if pid == ch_pid:
                c, lw, ls, z = COL["chosen"], 5, "-", 6
            elif not isopt:
                c, lw, ls, z = COL["off"], 1.4, ":", 2
            elif pid == best_pid:
                c, lw, ls, z = COL["best"], 4, "-", 5
            elif pid == typ_pid:
                c, lw, ls, z = COL["typ"], 3.5, ":", 4
            else:
                c, lw, ls, z = COL["other"], 1.6, "--", 3
            ax.annotate("", xy=(od["dest_x"], od["dest_y"]), xytext=(pas_["x"], pas_["y"]), zorder=z,
                        arrowprops=dict(arrowstyle="-|>", color=c, lw=lw, ls=ls, mutation_scale=18, alpha=0.9))
            ux, uy = od["dest_x"] - pas_["x"], od["dest_y"] - pas_["y"]
            nn = max(np.hypot(ux, uy), 1e-6)
            if pid == typ_pid and isopt:
                ax.scatter([od["dest_x"]], [od["dest_y"]], s=700, facecolors="none", edgecolors=COL["typ"], lw=3,
                           zorder=8)
            tr = "elevado" if od["traj"] == "lofted" else "raso"
            sp_ = "" if bool(od["supported"]) else "  [sin soporte]"
            if v5 and not bool(od["g_supported"]):
                sp_ += "  [P_ejec extrapolada]"
            lbl = (f"#{N(pid)}  FUERA DE JUEGO\n(no es opción)" if not isopt else
                   f"#{N(pid)} {tr}  p {od['p_raw']:.2f}  {FL} {od['f']:.2f}{sp_}\nEV {od[evm]:.3f}  π {od['pi']:.2f}")
            ax.text(od["dest_x"] + 4.5 * ux / nn, od["dest_y"] + 4.5 * uy / nn, lbl,
                    fontsize=9.5, ha="center", va="center", zorder=11, color="black" if isopt else "#666666",
                    bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=c, lw=1.5 if c not in (COL["other"], COL["off"])
                              else 0.8, alpha=0.88))
        for team, c in ((True, COL["att"]), (False, COL["def"])):
            t = q[q["is_attacker"] == team]
            for tt in t.itertuples(index=False):
                if np.isfinite(tt.vxp) and np.isfinite(tt.vyp):
                    ax.annotate("", xy=(tt.x + tt.vxp, tt.y + tt.vyp), xytext=(tt.x, tt.y), zorder=7,
                                arrowprops=dict(arrowstyle="->", color=c, lw=1.8))
            pitch.scatter(t["x"], t["y"], ax=ax, s=420, color=c, edgecolors="black", linewidth=1.2, zorder=8)
            for tt in t.itertuples(index=False):
                ax.text(tt.x, tt.y, str(N(tt.player_id)), color="white", fontsize=9, ha="center", va="center",
                        fontweight="bold", zorder=10)
        pitch.scatter([pas_["x"]], [pas_["y"]], ax=ax, s=900, facecolors="none", edgecolors="black", linewidth=3.5,
                      zorder=9)
        v = rd[f"verdict_{M4}_q{QMAIN:g}"]
        sup = ("sin buena opción: " + ("ahogado" if rd[ah] == 1 else "yermo")) if v == 1 else "había buena opción"
        home, away = m["home_team"]["short_name"], m["away_team"]["short_name"]
        ax.set_title(f"Caso {rd['case']} ({rd['stratum']}) · {home} vs {away} (match {mid}) · min {rd['minute_start']}"
                     f" · D = {rd[Dc]:+.4f} (percentil π {rd[f'Dpct_{M4}']:.2f}) · apoyo: {sup}"
                     + ("\np = P(éxito si se ejecuta); P_ejec = probabilidad calibrada de que el pase se ejecute "
                        "(no se pierda en el primer instante)" if v5 else
                        "\np = P(éxito si se intenta); f_rel = factibilidad relativa a la opción más ejecutable del pase "
                        "(1,00 = la más ejecutable, no 'seguro')"), fontsize=13)
        info = (f"Elegida #{N(ch_pid)}: EV {rd[f'EV_chosen_{M4}']:.4f} ({FL} {rd['f_chosen']:.2f})   |   EV típica Σπ·EV "
                f"{rd[f'EV_typical_{M4}']:.4f} (más probable #{N(typ_pid)})   |   Mejor EV #{N(best_pid)}: "
                f"{rd[f'maxEV_{M4}']:.4f}   |   referencia apoyo q={QMAIN:g}: {rd[f'ref_{M4}_q{QMAIN:g}']:.4f}; "
                f"líneas viables {rd[f'n_viable_v{VQMAIN:g}']:.0f} (habitual {rd[f'n_viable_ref_v{VQMAIN:g}']:.1f})   |   "
                f"resultado: {rd['pass_outcome']}")
        ax.text(0.5, -0.085, info, transform=ax.transAxes, ha="center", va="top", fontsize=10.5, wrap=True)
        hs = [Line2D([], [], marker="o", ls="", color=COL["att"], mec="black", ms=13, label="atacantes (pasan)"),
              Line2D([], [], marker="o", ls="", color=COL["def"], mec="black", ms=13, label="defensores"),
              Line2D([], [], marker="o", ls="", mfc="none", mec="black", mew=3, ms=18, label="pasador"),
              Line2D([], [], color=COL["chosen"], lw=5, label="opción elegida"),
              Line2D([], [], color=COL["best"], lw=4, label="opción de mayor EV"),
              Line2D([], [], color=COL["typ"], lw=3.5, ls=":", marker="o", mfc="none", ms=14,
                     label="opción más típica (max π)"),
              Line2D([], [], color=COL["other"], lw=1.6, ls="--", label="otras opciones"),
              Line2D([], [], color=COL["off"], lw=1.4, ls=":", label="fuera de juego (no es opción)"),
              Line2D([], [], color="black", lw=1.8, marker=">", label="velocidad (desplazamiento en 1 s)")]
        ax.legend(handles=hs, loc="upper center", bbox_to_anchor=(0.5, -0.005), ncol=5, fontsize=10.5, frameon=False)
        fn = f"case{rd['case']}_{rd['stratum'].replace(' ', '_')}_{mid}_{eid}.png"
        fig.savefig(rdir / fn, dpi=100, bbox_inches="tight")
        plt.close(fig)
        evc, typ, evb = rd[f"EV_chosen_{M4}"], rd[f"EV_typical_{M4}"], rd[f"maxEV_{M4}"]
        nvi, nvr, ref = rd[f"n_viable_v{VQMAIN:g}"], rd[f"n_viable_ref_v{VQMAIN:g}"], rd[f"ref_{M4}_q{QMAIN:g}"]
        ob = o[o["player_id"] == best_pid].iloc[0]
        best_txt = ("y además era la opción de mayor EV" if best_pid == ch_pid else
                    f"la opción de mayor EV era el jugador {N(best_pid)} (EV {_es(evb)}, p {_es(ob['p_raw'], 2)}, "
                    f"{FL} {_es(ob['f'], 2)})")
        dec_txt = (f"eligió al jugador {N(ch_pid)} (EV {_es(evc)}, {FL} {_es(rd['f_chosen'], 2)}) frente a {_es(typ)} "
                   f"de la elección típica en esa situación; {best_txt}")
        sup_txt = (f"no había buena opción (mejor EV {_es(evb, 4)}, por debajo de la referencia {_es(ref, 4)}) "
                   + (f"y casi no había líneas viables ({nvi:.0f} frente a {_es(nvr, 1)} habituales): pasador ahogado"
                      if rd[ah] == 1 else f"aunque había {nvi:.0f} líneas viables: ninguna llevaba a ningún sitio (yermo)"))
        st = rd["stratum"]
        if v5:  # strata come from v4; the sentence follows the v5 numbers
            say = (f"decisión {'por encima' if rd[Dc] > 0 else 'por debajo'} de lo típico; {dec_txt}. Apoyo: "
                   + (sup_txt if v == 1 else "había al menos una buena opción") + ".")
        elif st == "decision high":
            say = f"buena decisión; {dec_txt}."
        elif st == "decision low":
            say = f"mala decisión; {dec_txt}."
        elif st in ("ahogado", "yermo"):
            say = f"{sup_txt}. Decisión: {dec_txt}."
        else:
            say = (f"decisión {'por encima' if rd[Dc] > 0 else 'por debajo'} de lo típico; {dec_txt}. Apoyo: "
                   + (sup_txt if v == 1 else "había al menos una buena opción") + ".")
        tab = [f"| opción | jugador | τ receptor (s) | τ mejor defensor (s) | p éxito | {FL} | V_éxito | V_pérdida "
               "(destino) | V_no ejecutable (pasador) | soporte | EV |", "|---|---|---|---|---|---|---|---|---|---|---|"]
        for lab, pid in (("elegida", ch_pid), ("mayor EV", best_pid)) if best_pid != ch_pid else (
                ("elegida = mayor EV", ch_pid),):
            r_ = o[o["player_id"] == pid].iloc[0]
            tab.append(f"| {lab} | #{N(pid)} | {_es(r_['tau_receiver_full'], 2)} | {_es(r_['tau_best_def_full'], 2)} | "
                       f"{_es(r_['p_raw'], 2)} | {_es(r_['f'], 2)} | {_es(r_['V_success'], 4)} | "
                       f"{_es(r_['V_loss_dest'], 4)} | {_es(r_['V_feas'], 4)} | {'sí' if r_['supported'] else 'no'} | "
                       f"{_es(r_[evm], 4)} |")
        stem = f"case{rd['case']}_{mid}_{eid}"
        chg_txt = []
        if v5:
            r4 = c4i.loc[str(rd["case"])]
            b4p, b5p = int(r4["best_player_ev"]), int(best_pid)
            fr4 = o.loc[o["player_id"] == ch_pid, "f_rel_v4"].iloc[0]
            chg_txt = [f"**Cambio frente a v4:** D {_es(r4['D_ev'], 4)} (v4) → {_es(rd[Dc], 4)} (v5); EV elegida "
                       f"{_es(r4['EV_chosen_ev'], 4)} → {_es(evc, 4)}; f_rel v4 de la elegida {_es(fr4, 2)} → P_ejec "
                       f"{_es(rd['f_chosen'], 3)}; mejor opción v4 #{N(b4p)} → v5 #{N(b5p)}"
                       + (" (igual)." if b4p == b5p else " (cambia)."), ""]
        page += [f"## Caso {rd['case']} — {st}" + (" (estrato de v4)" if v5 else ""), "",
                 f"Partido {home} vs {away} (match {mid}) · evento {eid} · periodo {rd['period']} · minuto "
                 f"{rd['minute_start']} · frame {rd['frame']}", "", f"**El modelo dice:** {say}", "",
                 *chg_txt,
                 "**Por qué (números):** τ = tiempo de llegada al destino (receptor vs defensor más rápido); EV = "
                 f"{FL}·p·V_éxito + {FL}·(1−p)·V_pérdida + (1−{FL})·V_no ejecutable.", "", *tab, "",
                 f"![Caso {rd['case']}]({fn})", "",
                 f"Animación (tracking, velocidad real): ![animación caso {rd['case']}](anim/{stem}.gif)", "",
                 f"Cámara lenta (½): ![animación lenta caso {rd['case']}](anim/{stem}_slow.gif)", "",
                 "**¿Tiene sentido?** _(deja una nota aquí: sí / no / dudoso, y por qué)_", ""]
        rows.append({k: rd[k] for k in ("case", "stratum", "match_id", "event_id", "period", "minute_start", "frame",
                                        "passer_id", "chosen_player", "typical_player", f"best_player_{M4}",
                                        f"EV_chosen_{M4}", f"EV_typical_{M4}", f"maxEV_{M4}", Dc, f"Dpct_{M4}",
                                        f"verdict_{M4}_q{QMAIN:g}", ah, "f_chosen", "pass_outcome")}
                    | {"best_f": ob["f"], "best_supported": bool(ob["supported"]), "png": fn, "gif": f"anim/{stem}.gif"})
    pd.DataFrame(rows).to_csv(OUT / f"step5_{ver}_review_cases.csv", index=False)
    head = V5_HEAD if v5 else [
        "# Step 5 v4: revisión de casos (con animaciones de tracking)", "",
        f"15 casos **nuevos** de las salidas v4 (EV final del paso 4), estratificados como en v2/v3: 4 decisión alta "
        "(decil superior de D), 4 decisión baja (decil inferior), 2 ahogado, 2 yermo y 3 al azar, de pases que **no** "
        f"estaban en las revisiones v2 ni v3 (semilla `STEP5_V4_CASE_SEED` = {P.STEP5_V4_CASE_SEED.value}). Lista con "
        "claves: `outputs/step5_v4_review_cases.csv`.", "",
        "**Qué cambia en v4.** El EV viene del fichero final del paso 4: EV = f_rel·p·V_éxito + f_rel·(1−p)·V_pérdida "
        "en el destino + (1−f_rel)·V_no ejecutable, y este último se valora **en la posición del pasador** (si el pase "
        "no se puede ejecutar, la pérdida ocurre donde está el balón, no en el destino lejano). V_éxito es la variante "
        "v3 del paso 4 (la validada).", "",
        "**Cómo leer la imagen.** El campo está en sentido de ataque: el equipo que pasa ataca hacia la derecha. Azul = "
        "equipo que pasa; naranja rojizo = defensores; el número es el dorsal; el círculo negro grueso marca al pasador. "
        "Cada flecha va del pasador al destino esperado de la opción. **Verde** = elegida; **naranja** = mayor EV; "
        "**rosa punteada** = la más típica (mayor π); **gris discontinua** = otras opciones; **gris punteada** = fuera "
        "de juego (no es opción). Las flechas finas son la velocidad (desplazamiento en 1 s).", "",
        "**Etiquetas.** p = probabilidad de éxito si se intenta el pase; **f_rel** = factibilidad relativa: lo "
        "ejecutable que es el pase con la geometría del momento, dividido por la opción más ejecutable de ese mismo pase "
        "(1,00 = la más ejecutable de la jugada, no 'seguro'); EV = valor esperado en EPV; π = probabilidad de que un "
        "jugador típico elija esa opción. D = EV elegida − EV típica (Σ π·EV).", "",
        "**Soporte ([sin soporte]).** Marca opciones cuyo estado hipotético (receptor y defensores en el destino) cae "
        "fuera de la zona donde el modelo de valor del paso 4 tiene datos reales parecidos (indicador B4b). Su EV es "
        "menos fiable: en la sensibilidad (a) se quitan.", "",
        "**Animaciones.** Salen del tracking real (10 fps): 3 s antes de la decisión, el vuelo del balón y 3 s después. "
        "Se ve en sentido de ataque; amarillo = balón (más grande = más alto); verde = receptor real; contorno negro = "
        "pasador. Un jugador **hueco** (sin relleno) es una posición **extrapolada** por SkillCorner (fuera de cámara), "
        "no observada. Hay copia a velocidad real y a cámara lenta (½).", ""]
    (rdir / "review_page.md").write_text("\n".join(head + page) + "\n", encoding="utf-8")
    log(f"{ver} cases: {len(rows)} images in {rdir}")


# ====================================================================================== v5 (P_exec calibrated)
V5_PASS, V5_OPT = CACHE / "step5v5_pass_outputs.parquet", CACHE / "step5v5_option_outputs.parquet"
V5S_PASS, V5S_OPT = CACHE / "step5v5sup_pass_outputs.parquet", CACHE / "step5v5sup_option_outputs.parquet"
V5G_PASS, V5G_OPT = CACHE / "step5v5gsup_pass_outputs.parquet", CACHE / "step5v5gsup_option_outputs.parquet"
V5_RDIR = OUT / "step5_review_v5"
V5_HEAD = [
    "# Step 5 v5: revisión de casos (los mismos 15 casos de v4, con números nuevos)", "",
    "**Novedad v5: f es ahora una probabilidad REAL de ejecución (P_ejec).** En v4 se usaba f_rel = f / máx f del "
    "pase (una factibilidad relativa, no una probabilidad) como si fuera la probabilidad de ejecutar el pase. Ahora "
    "P_ejec está calibrada con un dato observable: un pase ejecutado 'no se ejecuta' si se pierde en el primer instante "
    "(tiempo hasta la pérdida ≤ t*, t* aprendido = 0,1 s, la definición A.2 del paso 4). Se ajusta fuera de muestra con "
    "la misma geometría de ejecución del modelo de factibilidad (sin distancia ni valor). La mayoría de las opciones "
    "tienen P_ejec entre 0,90 y 1,00: un pase completado ya no recibe un EV muy negativo por una f_rel baja.", "",
    "Son los **mismos 15 casos** que la revisión v4 (semilla `STEP5_V4_CASE_SEED` = 20261021); lista con claves: "
    "`outputs/step5_v5_review_cases.csv`. En cada caso se indica qué cambia frente a v4.", "",
    "**EV v5** = P_ejec·p·V_éxito + P_ejec·(1−p)·V_pérdida en el destino + (1−P_ejec)·V_no ejecutable (en la posición "
    "del pasador). p = probabilidad de éxito del paso 3 (se comprobó que no absorbe las pérdidas inmediatas: no se "
    "re-escala). π (elección típica) no usa f.", "",
    "**Cómo leer la imagen.** El campo está en sentido de ataque: el equipo que pasa ataca hacia la derecha. Azul = "
    "equipo que pasa; naranja rojizo = defensores; el número es el dorsal; el círculo negro grueso marca al pasador. "
    "Cada flecha va del pasador al destino esperado de la opción. **Verde** = elegida; **naranja** = mayor EV; "
    "**rosa punteada** = la más típica (mayor π); **gris discontinua** = otras opciones; **gris punteada** = fuera "
    "de juego (no es opción). Las flechas finas son la velocidad (desplazamiento en 1 s).", "",
    "**Etiquetas.** p = probabilidad de éxito si se ejecuta; **P_ejec** = probabilidad calibrada de ejecutar el pase; "
    "EV = valor esperado en EPV; π = probabilidad de que un jugador típico elija esa opción. D = EV elegida − EV típica "
    "(Σ π·EV). **[sin soporte]** = el estado hipotético del paso 4 cae fuera de los datos reales (B4b). **[P_ejec "
    "extrapolada]** = la geometría de esa opción está fuera del rango cubierto por pases intentados (1 %–99 %), así que su "
    "P_ejec es una extrapolación.", "",
    "**Animaciones.** Salen del tracking real (10 fps): 3 s antes de la decisión, el vuelo del balón y 3 s después. "
    "Se ve en sentido de ataque; amarillo = balón (más grande = más alto); verde = receptor real; contorno negro = "
    "pasador. Un jugador **hueco** (sin relleno) es una posición **extrapolada** por SkillCorner (fuera de cámara), "
    "no observada. Hay copia a velocidad real y a cámara lenta (½). Se regeneran porque muestran los números v5.", ""]


FINAL_VARS = tuple(tuple(v) for v in P.STEP5_FINAL_VARIANTS.value)


def stage_final():
    """final chain: the v5 main build (step5v5_pass / option_outputs) with STEP5_FINAL_VARIANTS and no v1 reference."""
    stage_v2build(V5_PASS, V5_OPT, ev_final=FINAL_VARS, final_pq=P.STEP5_V5_FINAL_PQ.value, p_from_final=True,
                  v1_ref=False, pi_ctx=P.PI_CTX.value)


def stage_v5build():
    fp = P.STEP5_V5_FINAL_PQ.value
    if not ONLY or "main" in ONLY:
        stage_v2build(V5_PASS, V5_OPT, ev_final=V4_VARS, final_pq=fp, p_from_final=True)
    if not ONLY or "sup" in ONLY:
        stage_v2build(V5S_PASS, V5S_OPT, ev_final=V4_VARS[:1], supported_only=True, final_pq=fp, p_from_final=True)
    if not ONLY or "gsup" in ONLY:
        stage_v2build(V5G_PASS, V5G_OPT, ev_final=V4_VARS[:1], supported_only=True, final_pq=fp, p_from_final=True,
                      sup_col=P.STEP5_V5_SUPPORT_COL.value)


def _gate_rows(items):
    nop = P.STEP5_V4_G3_NOPOWER.value
    crits = ["G1a rel(D) - R2_oof", "G1b rel(D residualised on SC)", "G2 rel D", "G2 rel Dpct (info)",
             f"G2 rel support v2 q={QMAIN:g}"]
    srow, vl = [], []
    for lab, gg, nm in items:
        g_ = gg[gg["variant"] == nm].set_index("criterion")
        row = {"version": lab}
        for cr in crits + [k for k in g_.index if k.startswith("G3 d")] + \
                [k for k in g_.index if k.startswith("G3 info: d percentile")]:
            e = g_.loc[cr]
            ne = any(f"[{r}]" in cr for r in nop) and cr.startswith("G3 d")
            row[cr.split(" testable")[0]] = f"{e['value']:.3f} [{e['lo']:.3f}; {e['hi']:.3f}]" + (
                " n/e (no power)" if ne else "" if pd.isna(e["pass"]) else (" P" if bool(e["pass"]) else " F"))
        vd, g1, g2d, g2s, g3 = _verdict_v4(g_["pass"])
        row["verdict (v4 rule, G3 amended)"], row["verdict (v2 rule, info)"] = vd, _verdict(g_["pass"])
        srow.append(row)
        vl.append(f"- **{lab}**: G1 {'PASS' if g1 else 'FAIL'}; G2 D {'PASS' if g2d else 'FAIL'}, support "
                  f"{'PASS' if g2s else 'FAIL'}; G3 (xPass refs) {'PASS' if g3 else 'FAIL'}; G3 vs EPV-added: not "
                  f"evaluable (no power) -> **{vd}** (v2 rule: {row['verdict (v2 rule, info)']})")
    return pd.DataFrame(srow), vl


def stage_v5report():
    t0 = time.perf_counter()
    M4, vq = V4_MAIN, f"verdict_{V4_MAIN}_q{QMAIN:g}"
    gate, dg, txt = stage_v2report(V5_PASS, V5_OPT, tag="v5", vnames=V4_VN, write_md=False)
    gs, dgs, _ = stage_v2report(V5S_PASS, V5S_OPT, tag="v5_sup", vnames=[M4], write_md=False)
    gg_, dgg, _ = stage_v2report(V5G_PASS, V5G_OPT, tag="v5_gsup", vnames=[M4], write_md=False)
    lab_ = {"ev": "main: EV (P_exec, V_success v3)", "ev_v2": "(b) EV_v2", "ev_v4": "(b) EV_v4", "ev_v4j": "(b) EV_v4j",
            "zone": "(c) zone V"}
    sens, vl = _gate_rows([(lab_.get(v, v), gate, v) for v in V4_VN] + [("(a) b4b-supported options only", gs, M4),
                                                                         ("(d) g-supported options only", gg_, M4)])
    cons = pd.read_csv(OUT / "step5_constants.csv").set_index("name")["value"]
    nmp = float(cons["STEP5_LEARNED_NMIN_passer_period_q0.5"])
    pcols = [f"D_{M4}", f"Dpct_{M4}", f"best_player_{M4}", vq, f"EV_chosen_{M4}"]
    ps = pd.read_parquet(V5_PASS, columns=KEYS + ["passer_id", "period", "chosen_player", "f_chosen", "succ"] + pcols)
    p4 = pd.read_parquet(V4_PASS, columns=KEYS + ["f_chosen"] + pcols).rename(columns=lambda c_: c_ if c_ in KEYS else c_ + "_v4")
    ps = ps.merge(p4, on=KEYS, how="left", validate="one_to_one")
    for tg_, pth in (("sup", V5S_PASS), ("gsup", V5G_PASS)):
        ps = ps.merge(pd.read_parquet(pth, columns=KEYS + [f"D_{M4}", f"Dpct_{M4}", f"best_player_{M4}"]).rename(
            columns=lambda c_: c_ if c_ in KEYS else f"{c_}_{tg_}"), on=KEYS, how="left", validate="one_to_one")
    oc = pd.read_parquet(V5_OPT, columns=KEYS + ["player_id", "is_option", "is_receiver", "supported", "f", "p_raw",
                                                 f"EV_{M4}"])
    fin5 = pd.read_parquet(CACHE / P.STEP5_V5_FINAL_PQ.value, columns=KEYS + ["player_id", "g_supported", "f_rel_v4"])
    oc = oc.merge(fin5, on=KEYS + ["player_id"], how="left", validate="one_to_one")
    fl = oc.set_index(KEYS + ["player_id"])
    o4 = pd.read_parquet(V4_OPT, columns=KEYS + ["player_id", "f", "p_raw", f"EV_{M4}"]).set_index(KEYS + ["player_id"])
    sup5 = pd.read_csv(OUT / "step5_v5_feas_support.csv").set_index("stat")["value"]
    thr = float(sup5[f"LEARNED low-feasibility threshold q{P.STEP5_V5_LOWF_Q.value:g} of chosen P_exec"])
    draws = _match_draws(ps["match_id"].to_numpy())
    n = len(ps)
    D5, D4 = ps[f"D_{M4}"].to_numpy(float), ps[f"D_{M4}_v4"].to_numpy(float)
    F5, F4 = ps["f_chosen"].to_numpy(float), ps["f_chosen_v4"].to_numpy(float)
    succ = ps["succ"].to_numpy(float)
    pid = ps["passer_id"].to_numpy()

    def pear(a_, b_):
        m = np.isfinite(a_) & np.isfinite(b_)
        return np.corrcoef(a_[m], b_[m])[0, 1]

    def spear_(a_, b_):
        m = np.isfinite(a_) & np.isfinite(b_)
        return np.corrcoef(rankdata(a_[m]), rankdata(b_[m]))[0, 1]

    def pl_corr(d, X, Y, fn):
        df_ = pd.DataFrame({"p": pid[d], "x": X[d], "y": Y[d]}).groupby("p").agg(x=("x", "mean"), y=("y", "mean"),
                                                                                 n=("x", "size"))
        df_ = df_[df_["n"] >= nmp]
        return fn(df_["x"].to_numpy(), df_["y"].to_numpy())
    q5, q4 = np.nanquantile(D5, 0.1), np.nanquantile(D4, 0.1)
    bot5, bot4 = D5 <= q5, D4 <= q4
    drow = []
    for lab, fn in (("pass: Pearson D v5 vs chosen P_exec", lambda d: pear(D5[d], F5[d])),
                    ("pass: Spearman D v5 vs chosen P_exec", lambda d: spear_(D5[d], F5[d])),
                    ("pass: Pearson D v4 vs chosen f_rel (v4 reference)", lambda d: pear(D4[d], F4[d])),
                    ("pass: Spearman D v4 vs chosen f_rel", lambda d: spear_(D4[d], F4[d])),
                    ("pass: Pearson D v5 vs chosen f_rel (v4 feasibility)", lambda d: pear(D5[d], F4[d])),
                    (f"player (n >= {nmp:g}): Pearson mean D v5 vs mean chosen P_exec",
                     lambda d: pl_corr(d, D5, F5, pear)),
                    ("player: Spearman mean D v5 vs mean chosen P_exec", lambda d: pl_corr(d, D5, F5, spear_)),
                    ("player: Pearson mean D v4 vs mean chosen f_rel (v4 reference)", lambda d: pl_corr(d, D4, F4, pear)),
                    ("player: Spearman mean D v4 vs mean chosen f_rel", lambda d: pl_corr(d, D4, F4, spear_)),
                    ("bottom-decile D: share completed, v5", lambda d: np.nanmean(succ[d][bot5[d]])),
                    ("bottom-decile D: share completed, v4", lambda d: np.nanmean(succ[d][bot4[d]])),
                    ("all passes: share completed", lambda d: np.nanmean(succ[d])),
                    (f"bottom-decile D v5: share chosen P_exec < {thr:.4f} (learned low threshold)",
                     lambda d: np.nanmean(F5[d][bot5[d]] < thr)),
                    (f"all passes: share chosen P_exec < {thr:.4f}", lambda d: np.nanmean(F5[d] < thr)),
                    ("completed passes: mean chosen P_exec (f2)", lambda d: np.nanmean(F5[d][succ[d] == 1])),
                    ("all passes: mean chosen P_exec", lambda d: np.nanmean(F5[d])),
                    ("pass-level Spearman D v4 vs v5", lambda d: spear_(D4[d], D5[d])),
                    ("share same sign of D, v4 vs v5", lambda d: np.nanmean(np.sign(D4[d]) == np.sign(D5[d]))),
                    ("share best-EV option changed v4 -> v5",
                     lambda d: np.mean(ps[f"best_player_{M4}"].to_numpy()[d] != ps[f"best_player_{M4}_v4"].to_numpy()[d])),
                    ("pass-level Spearman D main vs (a) b4b-supported", lambda d: spear_(D5[d], ps[f"D_{M4}_sup"].to_numpy(float)[d])),
                    ("pass-level Spearman D main vs (d) g-supported", lambda d: spear_(D5[d], ps[f"D_{M4}_gsup"].to_numpy(float)[d])),
                    ("share best-EV option changed main -> (d) g-supported",
                     lambda d: np.mean(ps[f"best_player_{M4}"].to_numpy()[d] != ps[f"best_player_{M4}_gsup"].to_numpy()[d]))):
        e = _bca_stat(fn, n, draws)
        drow.append({"stat": lab, "value": e[0], "lo": e[1], "hi": e[2]})
    fdg = pd.DataFrame(drow)

    def look(col, c):
        return fl[c].reindex(pd.MultiIndex.from_frame(ps[KEYS].assign(player_id=ps[col].to_numpy()))).to_numpy()
    bg = look(f"best_player_{M4}", "g_supported").astype(float)
    bP = look(f"best_player_{M4}", "f").astype(float)
    ocv = oc[oc["is_option"]]
    extra = []
    for lab, fn in (("share of main best-EV options outside g support", lambda d: 1 - np.nanmean(bg[d])),
                    (f"share of main best-EV options with P_exec < {thr:.4f}", lambda d: np.nanmean(bP[d] < thr)),
                    ("mean P_exec of best-EV option", lambda d: np.nanmean(bP[d]))):
        e = _bca_stat(fn, n, draws)
        extra.append({"stat": lab, "value": e[0], "lo": e[1], "hi": e[2]})
    extra.append({"stat": "share of options outside g support (all is_option)", "value": float(1 - ocv["g_supported"].mean())})
    fdg = pd.concat([fdg, pd.DataFrame(extra)], ignore_index=True)
    # player rankings, main vs (a) and (d)
    eng = EngineJ(ps["match_id"].to_numpy(), ps["passer_id"].to_numpy())
    rk = []
    for tg_ in ("sup", "gsup", "v4"):
        for c in (f"D_{M4}", f"Dpct_{M4}"):
            ps["player"] = ps["passer_id"]
            ag = eng.agg(ps, [c, f"{c}_{tg_}"], "period")[0]
            Fa = Engine.scores(ag[c], nmp)[2]
            Fb = Engine.scores(ag[f"{c}_{tg_}"], nmp, Nref=ag[c][1])[2]
            e = bca(rowspear(Fa, Fb))
            rk.append({"player score": c, "main vs": {"sup": "(a) b4b-supported", "gsup": "(d) g-supported",
                                                       "v4": "v4 main"}[tg_],
                       "spearman": e[0], "lo": e[1], "hi": e[2], "n_players": int((np.isfinite(Fa[0]) & np.isfinite(Fb[0])).sum())})
    rkd = pd.DataFrame(rk)
    # decision diagnostics vs v4
    d4 = pd.read_csv(OUT / "step5_v4_decision_diag_vs_v3.csv")
    v5r = []
    for r in d4.to_dict("records"):
        out_ = {"output": r["output"], "stat": r["stat"], "v3": r["v3"], "v4": r["v4"]}
        for nm_, dd_ in (("v5", dg), ("v5 b4b-supported", dgs), ("v5 g-supported", dgg)):
            b_ = dd_[(dd_["variant"] == M4) & (dd_["output"] == r["output"]) & (dd_["stat"] == r["stat"])]
            out_[nm_] = _civ(b_[["value", "lo", "hi"]].iloc[0].to_numpy()) if len(b_) else ""
        v5r.append(out_)
    v5d = pd.DataFrame(v5r)
    # (f2) v4 review case and (f3) re-check of user-flagged cases
    c4 = pd.read_csv(OUT / "step5_v4_review_cases.csv", dtype={"event_id": str, "case": str})
    c2 = pd.read_csv(OUT / "step5_v2_review_cases.csv", dtype={"event_id": str})
    c2 = c2[c2["case"].isin(P.STEP5_V4_RECHECK_V2.value)].assign(set="v2", case=lambda d: d["case"].astype(str))
    c3 = pd.read_csv(OUT / "step5_v3_review_cases.csv", dtype={"case": str, "event_id": str})
    c3 = c3[c3["case"].isin(P.STEP5_V4_RECHECK_V3.value)].assign(set="v3")
    c4c = c4[c4["case"] == P.STEP5_V5_F2_CASE.value].assign(set="v4")
    c2["flag_pid"] = c2[f"best_player_{MAIN}"]
    c3["flag_pid"] = np.nan
    c4c["flag_pid"] = np.nan
    rc = pd.concat([c[["set", "case", "match_id", "event_id", "flag_pid"]] for c in (c2, c3, c4c)])
    jer = _jerseys(rc["match_id"].unique())
    k5 = ps.set_index(KEYS)
    f3sets = {"v2": tuple(str(x) for x in (8, 10, 12, 13, 14)), "v3": ("3", "5", "8", "9", "13")}
    crow = []
    for c in rc.to_dict("records"):
        key = (c["match_id"], c["event_id"])
        r5 = k5.loc[key]
        b5, b4, ch = int(r5[f"best_player_{M4}"]), int(r5[f"best_player_{M4}_v4"]), int(r5["chosen_player"])
        J = lambda q_: jer[int(c["match_id"])].get(q_, "?")  # noqa: E731
        g5 = lambda q_, col: fl[col].get(key + (q_,), np.nan)  # noqa: E731
        g4 = lambda q_, col: o4[col].get(key + (q_,), np.nan)  # noqa: E731
        inf3 = c["case"] in f3sets.get(c["set"], ())
        ok_i = (not np.isfinite(c["flag_pid"])) or b5 != int(c["flag_pid"])
        ok_ii = g5(b5, "f") >= thr
        crow.append({"set": c["set"], "case": c["case"], "match_id": c["match_id"], "event_id": c["event_id"],
                     "chosen #": J(ch), "flagged #": J(int(c["flag_pid"])) if np.isfinite(c["flag_pid"]) else "",
                     "v4 best #": J(b4), "v4 best f_rel": g4(b4, "f"), "v4 best EV": g4(b4, f"EV_{M4}"),
                     "v5 best #": J(b5), "v5 best P_exec": g5(b5, "f"), "v5 best p": g5(b5, "p_raw"),
                     "v5 best EV": g5(b5, f"EV_{M4}"), "v5 best g_supported": bool(g5(b5, "g_supported")),
                     "best changed vs v4": b5 != b4, "chosen P_exec": r5["f_chosen"], "chosen f_rel v4": r5["f_chosen_v4"],
                     "EV chosen v4": r5[f"EV_chosen_{M4}_v4"], "EV chosen v5": r5[f"EV_chosen_{M4}"],
                     "D v4": r5[f"D_{M4}_v4"], "D v5": r5[f"D_{M4}"],
                     "support verdict v4": r5[f"{vq}_v4"], "support verdict v5": r5[vq],
                     "f3 case": inf3, "f3 (i) not flagged option": ok_i if inf3 else "",
                     "f3 (ii) P_exec >= thr": bool(ok_ii) if inf3 else "", "f3 pass": bool(ok_i and ok_ii) if inf3 else ""})
    cc = pd.DataFrame(crow)
    f3 = cc[cc["f3 case"]]
    c8 = cc[cc["set"] == "v4"].iloc[0]
    f2 = pd.DataFrame([
        {"check": "mean chosen P_exec on completed passes >= STEP5_V5_F2_MIN",
         "value": _civ(fdg.loc[fdg["stat"] == "completed passes: mean chosen P_exec (f2)", ["value", "lo", "hi"]].iloc[0].to_numpy(), 4),
         "pass": bool(fdg.loc[fdg["stat"] == "completed passes: mean chosen P_exec (f2)", "value"].iloc[0] >= P.STEP5_V5_F2_MIN.value)},
        {"check": f"v4 review case {P.STEP5_V5_F2_CASE.value}: chosen EV v5 > {P.STEP5_V5_F2_CASE_EV.value}",
         "value": f"EV v4 {c8['EV chosen v4']:.4f} -> v5 {c8['EV chosen v5']:.4f}; f_rel {c8['chosen f_rel v4']:.3f} -> "
                  f"P_exec {c8['chosen P_exec']:.4f}; D v4 {c8['D v4']:.4f} -> v5 {c8['D v5']:.4f}",
         "pass": bool(c8["EV chosen v5"] > P.STEP5_V5_F2_CASE_EV.value)}])
    for nm_, df_ in (("sensitivity_gate", sens), ("pexec_diag", fdg), ("rankings", rkd), ("decision_diag_vs_v4", v5d),
                     ("case_recheck", cc), ("f2", f2)):
        df_.to_csv(OUT / f"step5_v5_{nm_}.csv", index=False)
    # ---------------- feasibility section from step5_feasibility.py --stage v5 outputs
    rd_ = lambda nm_: pd.read_csv(OUT / f"step5_v5_{nm_}.csv")  # noqa: E731
    selc = rd_("feas_select")
    chosen = rd_("feas_chosen")["value"].iloc[0]
    sl = selc.set_index("model").loc[chosen]
    f1pass = bool(sl["slope_lo"] <= 1 <= sl["slope_hi"])
    calc = rd_("feas_calib")
    mp = rd_("feas_models").pivot_table(index=["model", "param"], columns="fold", values="value").reset_index()
    mp.columns = [f"fold {c_}" if not isinstance(c_, str) else c_ for c_ in mp.columns]
    ft = [f"\n### v5.F Execution-probability calibration (`pipeline/step5_feasibility.py --stage v5`; [MEASURED] from "
          "`outputs/step5_v5_feas_*.csv`; CIs BCa match bootstrap)\n",
          "Label (A.2 re-derived):\n", md(rd_("feas_label")), "\nOOF comparison (P(fail) = 1 − P_exec on the chosen "
          "option of executed passes):\n", md(selc, 4), "\nDifference of OOF log-loss to the lowest:\n",
          md(rd_("feas_select_diff"), 4), f"\n**Chosen calibration (pre-registered rule): {chosen}.**\n",
          "Per-fold parameters (standardised g; M2 beta per EPV unit):\n", md(mp, 3),
          f"\n(f1) OOF calibration by decile of predicted P(fail), {chosen} (all models in `step5_v5_feas_calib.csv`):\n",
          md(calc[calc["model"] == chosen], 4),
          f"\n- **(f1) {'PASS' if f1pass else 'FAIL'}**: calibration slope {sl['cal_slope']:.3f} [{sl['slope_lo']:.3f}; "
          f"{sl['slope_hi']:.3f}] (rule: CI contains 1); ECE {sl['ECE']:.5f} vs base rate "
          f"{selc.set_index('model').iloc[-1]['ECE']:.5f}.\n",
          "\ng support (censoring) of the chosen model:\n", md(rd_("feas_support"), 4),
          "\nDouble counting with step 3 p (executed passes; BCa):\n", md(rd_("doublecount"), 4),
          "\nEV rebuild check (v4 EV reproduced from f_rel; then rebuilt with P_exec):\n", md(rd_("ev_check"))]
    vt = ["\n### v5.7 Gate per version and verdict (v4 rule: G3 amended, EPV-added not evaluable; P = pass, F = fail, "
          "n/e = not evaluable)\n", md(sens), "\n", "\n".join(vl),
          "\n\n### v5.8 D vs feasibility, bottom decile, sensitivities (`step5_v5_pexec_diag.csv`, `step5_v5_rankings.csv`)\n",
          md(fdg, 4), "\nPlayer rankings (passer D, Dpct), main vs sensitivity / v4:\n", md(rkd, 3),
          "\n### v5.9 Decision diagnostics vs v4 (`step5_v5_decision_diag_vs_v4.csv`)\n", md(v5d),
          "\n### v5.10 (f2) and (f3); re-check of the user-reviewed cases (`step5_v5_f2.csv`, `step5_v5_case_recheck.csv`; "
          "# = jersey)\n", md(f2), "\n", md(cc, 3),
          f"\n- **(f3)**: {int(f3['f3 pass'].astype(bool).sum())}/{len(f3)} cases pass. Best option changed vs v4 in "
          f"{int(cc['best changed vs v4'].sum())}/{len(cc)} re-checked cases.",
          f"\n\n_v5report runtime {time.perf_counter() - t0:.0f} s._\n"]
    mdp = OUT / "step5_gate.md"
    body = mdp.read_text(encoding="utf-8")
    marker = "<!-- V5 RESULTS BELOW ARE WRITTEN BY pipeline/step5_gate.py --stage v5report -->"
    hand = "<!-- V5 HAND-WRITTEN NOTES BELOW (kept by --stage v5report) -->"
    notes = hand + body.split(hand, 1)[1] if hand in body else ""
    mdp.write_text(body.split(marker)[0] + marker + "\n" + "\n".join(ft + txt + vt) + ("\n" + notes if notes else ""),
                   encoding="utf-8")
    pd.set_option("display.width", 250)
    for d_ in (sens, fdg, rkd, v5d, f2, cc):
        print(d_.to_string())
    log(f"v5 report done in {time.perf_counter() - t0:.0f} s")


V6_PASS, V6_OPT = CACHE / "step5v6_pass_outputs.parquet", CACHE / "step5v6_option_outputs.parquet"
V6_LAB = {"ev": "main v6: EV_alt (V_alt, W_main)", "ev_sc": "v5: EV (SkillCorner-distilled V)",
          "ev_alt_sens": "v6 sens: EV_alt (V_alt, W_sens)"}


def v6_vars():
    cols = pd.read_parquet(CACHE / P.STEP5_V6_FINAL_PQ.value).columns
    v = [tuple(x) for x in P.STEP5_V6_VARIANTS.value]
    return tuple(v + ([("ev_alt_sens", "EV_alt_sens")] if "EV_alt_sens" in cols else []))


def stage_v6build():
    stage_v2build(V6_PASS, V6_OPT, ev_final=v6_vars(), final_pq=P.STEP5_V6_FINAL_PQ.value, p_from_final=True)


def stage_v6report():
    t0 = time.perf_counter()
    vn = [v[0] for v in v6_vars()]
    gate, dg, txt = stage_v2report(V6_PASS, V6_OPT, tag="v6", vnames=vn, write_md=False)
    sens, vl = _gate_rows([(V6_LAB[v], gate, v) for v in vn])
    cons = pd.read_csv(OUT / "step5_constants.csv").set_index("name")["value"]
    nmp = float(cons["STEP5_LEARNED_NMIN_passer_period_q0.5"])
    ps = pd.read_parquet(V6_PASS)
    p5 = pd.read_parquet(V5_PASS, columns=KEYS + ["D_ev", "best_player_ev"]).rename(
        columns={"D_ev": "D_v5file", "best_player_ev": "best_v5file"})
    ps = ps.merge(p5, on=KEYS, how="left", validate="one_to_one")
    chk = pd.DataFrame([{"check": "max |D_ev_sc (v6 run) - D_ev (v5 file)|",
                         "value": float(np.nanmax(np.abs(ps["D_ev_sc"] - ps["D_v5file"])))},
                        {"check": "share best_player_ev_sc == v5 best_player_ev",
                         "value": float(np.mean(ps["best_player_ev_sc"] == ps["best_v5file"]))}])
    oc = pd.read_parquet(V6_OPT, columns=KEYS + ["player_id", "is_option", "f", "p", "p_raw"] + [f"EV_{v}" for v in vn])
    ocm = oc[oc["is_option"]]
    risk = ocm.loc[ocm.groupby(KEYS)["p"].idxmin(), KEYS + ["player_id"]].rename(columns={"player_id": "riskiest"})
    safe = ocm.loc[ocm.groupby(KEYS)["p"].idxmax(), KEYS + ["player_id"]].rename(columns={"player_id": "safest"})
    ps = ps.merge(risk, on=KEYS, how="left").merge(safe, on=KEYS, how="left")
    draws = _match_draws(ps["match_id"].to_numpy())
    n, pid, xp = len(ps), ps["passer_id"].to_numpy(), ps["xpass"].to_numpy(float)

    def pl_sp(d, D):
        df_ = pd.DataFrame({"p": pid[d], "x": D[d], "y": xp[d]}).groupby("p").agg(x=("x", "mean"), y=("y", "mean"),
                                                                                 n=("x", "size"))
        df_ = df_[(df_["n"] >= nmp) & np.isfinite(df_["x"]) & np.isfinite(df_["y"])]
        return np.corrcoef(rankdata(df_["x"]), rankdata(df_["y"]))[0, 1]
    Dm = {v: ps[f"D_{v}"].to_numpy(float) for v in vn}
    isr = {v: (ps[f"best_player_{v}"].to_numpy() == ps["riskiest"].to_numpy()).astype(float) for v in vn}
    iss = {v: (ps[f"best_player_{v}"].to_numpy() == ps["safest"].to_numpy()).astype(float) for v in vn}
    chr_ = (ps["chosen_player"].to_numpy() == ps["riskiest"].to_numpy()).astype(float)
    rows = []
    for v in vn:
        for lab, fn in ((f"player Spearman mean D vs mean xPass (n >= {nmp:g})", lambda d: pl_sp(d, Dm[v])),
                        ("pass Spearman D vs xPass", lambda d: spearman_(Dm[v][d], xp[d])),
                        ("share best-EV option = riskiest option (lowest P_exec p)", lambda d: np.mean(isr[v][d])),
                        ("share best-EV option = safest option (highest P_exec p)", lambda d: np.mean(iss[v][d]))):
            e = _bca_stat(fn, n, draws)
            rows.append({"variant": v, "stat": lab, "value": e[0], "lo": e[1], "hi": e[2]})
    e = _bca_stat(lambda d: np.mean(chr_[d]), n, draws)
    rows.append({"variant": "chosen (reference)", "stat": "share chosen option = riskiest option", "value": e[0],
                 "lo": e[1], "hi": e[2]})
    for v in [x for x in vn if x != "ev_sc"]:
        e = _bca_stat(lambda d: abs(pl_sp(d, Dm[v])) - abs(pl_sp(d, Dm["ev_sc"])), n, draws)
        rows.append({"variant": f"{v} - ev_sc", "stat": "|rho player D vs xPass| difference", "value": e[0], "lo": e[1],
                     "hi": e[2]})
        e = _bca_stat(lambda d: np.mean(isr[v][d]) - np.mean(isr["ev_sc"][d]), n, draws)
        rows.append({"variant": f"{v} - ev_sc", "stat": "share best = riskiest difference", "value": e[0], "lo": e[1],
                     "hi": e[2]})
        e = _bca_stat(lambda d: spearman_(Dm[v][d], Dm["ev_sc"][d]), n, draws)
        rows.append({"variant": f"{v} vs ev_sc", "stat": "pass Spearman D", "value": e[0], "lo": e[1], "hi": e[2]})
    rd = pd.DataFrame(rows)
    stats = ["spearman vs player mean xpass", "spearman vs player mean ball_x_ctx", "adjusted R2 on position group (role)",
             "rel residualised on ball_x_ctx+dist_chosen+xpass"]
    dd = dg[(dg["output"] == "D") & dg["stat"].isin(stats) & dg["variant"].isin(vn)][["variant", "stat", "value", "lo", "hi"]]
    # ---- cases
    fl = oc.set_index(KEYS + ["player_id"])
    sup5 = pd.read_csv(OUT / "step5_v5_feas_support.csv").set_index("stat")["value"]
    thr = float(sup5[f"LEARNED low-feasibility threshold q{P.STEP5_V5_LOWF_Q.value:g} of chosen P_exec"])
    c2 = pd.read_csv(OUT / "step5_v2_review_cases.csv", dtype={"event_id": str})
    c2 = c2[c2["case"].isin(P.STEP5_V6_RECHECK_V2.value)].assign(set="v2", case=lambda d: d["case"].astype(str))
    c2["flag_pid"] = c2[f"best_player_{MAIN}"]
    c3 = pd.read_csv(OUT / "step5_v3_review_cases.csv", dtype={"case": str, "event_id": str})
    c3 = c3[c3["case"].isin(P.STEP5_V6_RECHECK_V3.value)].assign(set="v3", flag_pid=np.nan)
    rc = pd.concat([c[["set", "case", "match_id", "event_id", "flag_pid"]] for c in (c2, c3)])
    jer = _jerseys(rc["match_id"].unique())
    k6 = ps.set_index(KEYS)
    crow = []
    for c in rc.to_dict("records"):
        key = (c["match_id"], c["event_id"])
        r6 = k6.loc[key]
        J = lambda q_: jer[int(c["match_id"])].get(q_, "?")  # noqa: E731
        g6 = lambda q_, col: fl[col].get(key + (q_,), np.nan)  # noqa: E731
        row = {"set": c["set"], "case": c["case"], "match_id": c["match_id"], "event_id": c["event_id"],
               "chosen #": J(int(r6["chosen_player"])),
               "flagged #": J(int(c["flag_pid"])) if np.isfinite(c["flag_pid"]) else ""}
        for v in vn:
            b = int(r6[f"best_player_{v}"])
            ok_i = (not np.isfinite(c["flag_pid"])) or b != int(c["flag_pid"])
            ok_ii = g6(b, "f") >= thr
            row.update({f"{v} best #": J(b), f"{v} best P_exec": g6(b, "f"), f"{v} best p": g6(b, "p_raw"),
                        f"{v} best EV": g6(b, f"EV_{v}"), f"{v} best is riskiest": b == int(r6["riskiest"]),
                        f"{v} D": r6[f"D_{v}"], f"{v} f3 pass": bool(ok_i and ok_ii)})
        crow.append(row)
    cc = pd.DataFrame(crow)
    # ---- pre-registered question
    g1a = gate[(gate["variant"] == "ev") & (gate["criterion"] == "G1a rel(D) - R2_oof")].iloc[0]
    dq = rd[(rd["variant"] == "ev - ev_sc") & (rd["stat"] == "|rho player D vs xPass| difference")].iloc[0]
    ans = bool(dq["hi"] < 0) and bool(g1a["pass"])
    import json
    vj = json.loads((CACHE / "step4_alt_W.json").read_text())
    va = pd.read_csv(OUT / "alt_validation.csv")
    valid = bool(va[(va["W_s"] == vj["W_main"]) & va["criterion"].str.startswith("A")]["pass"].astype(bool).all())
    qt = pd.DataFrame([{"part": "|rho(D_v6, xPass)| - |rho(D_v5, xPass)| (player, BCa)", "value": _civ(dq[["value", "lo", "hi"]].to_numpy(), 3),
                        "pass": bool(dq["hi"] < 0)},
                       {"part": "G1a rel(D) - R2_oof, v6 main", "value": f"{g1a['value']:.3f} [{g1a['lo']:.3f}; {g1a['hi']:.3f}]",
                        "pass": bool(g1a["pass"])},
                       {"part": f"V_alt validated at W_main = {vj['W_main']} s (step 4 ALT.0 section 3)", "value": "",
                        "pass": valid},
                       {"part": "ANSWER", "value": ("YES" if ans else "NO") + ("" if valid else " (provisional: V_alt not validated)"),
                        "pass": ans}])
    for nm_, df_ in (("sensitivity_gate", sens), ("risk_diag", rd), ("decision_diag", dd), ("case_recheck", cc),
                     ("question", qt), ("checks", chk)):
        df_.to_csv(OUT / f"step5_v6_{nm_}.csv", index=False)
    creg = pd.read_csv(OUT / "step5_v6_constants.csv") if (OUT / "step5_v6_constants.csv").exists() else pd.DataFrame()
    add = pd.DataFrame([{"name": nm, "value": str(getattr(P, nm).value), "tag": getattr(P, nm).tag, "why": getattr(P, nm).why}
                        for nm in dir(P) if nm.startswith("STEP5_V6_")])
    pd.concat([creg, add], ignore_index=True).drop_duplicates("name", keep="last").to_csv(OUT / "step5_v6_constants.csv", index=False)
    ft = [f"\n_v6 results generated {time.strftime('%Y-%m-%d %H:%M')}. Every number is [MEASURED] from `outputs/step5_v6_*.csv`._\n",
          "### v6.1 Checks\n", md(chk), "\n### v6.2 Gate per version, side by side (v4 rule: G3 amended; P = pass, F = fail)\n",
          md(sens), "\n", "\n".join(vl),
          "\n\n### v6.3 Risk appetite: D vs xPass, best = riskiest option (BCa match bootstrap; `step5_v6_risk_diag.csv`)\n",
          md(rd, 4), "\n\nDecision score vs xPass / ball x / role (v2report diagnostics; `step5_v6_decision_diag.csv`):\n",
          md(dd, 4), "\n\n### v6.4 Re-check of the user-reviewed cases (`step5_v6_case_recheck.csv`; # = jersey; f3 rule of v5, "
          f"low threshold {thr:.4f})\n", md(cc, 3),
          "\n\n" + "\n".join(f"- {V6_LAB[v]}: f3 {int(cc[f'{v} f3 pass'].sum())}/{len(cc)}; best = riskiest in "
                             f"{int(cc[f'{v} best is riskiest'].sum())}/{len(cc)} cases." for v in vn),
          "\n\n### v6.5 Pre-registered question (`step5_v6_question.csv`)\n", md(qt),
          f"\n\n_v6report runtime {time.perf_counter() - t0:.0f} s._\n"]
    mdp = OUT / "step5_gate.md"
    body = mdp.read_text(encoding="utf-8")
    marker = "<!-- V6 RESULTS BELOW ARE WRITTEN BY pipeline/step5_gate.py --stage v6report -->"
    hand = "<!-- V6 HAND-WRITTEN NOTES BELOW (kept by --stage v6report) -->"
    notes = hand + body.split(hand, 1)[1] if hand in body else ""
    mdp.write_text(body.split(marker)[0] + marker + "\n" + "\n".join(ft) + ("\n" + notes if notes else ""), encoding="utf-8")
    pd.set_option("display.width", 250)
    for d_ in (chk, sens, rd, dd, qt):
        print(d_.to_string())
    print(cc.T.to_string())
    log(f"v6 report done in {time.perf_counter() - t0:.0f} s")


def spearman_(a_, b_):
    m = np.isfinite(a_) & np.isfinite(b_)
    return np.corrcoef(rankdata(a_[m]), rankdata(b_[m]))[0, 1]



if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=("final", "v3final", "pictx", "build", "report", "all", "diag", "v2build", "v2report", "v2cases", "v2all",
                                        "v3build", "v3report", "v3cases", "v3all", "v4build", "v4report", "v4cases", "v4all",
                                        "v5build", "v5report", "v5cases", "v5all", "v6build", "v6report", "v6all"),
                    default="all")
    ap.add_argument("--only", default="", help="v3build: comma-separated sensitivity tags to (re)build only; v4build: main,sup")
    a = ap.parse_args()
    ONLY = [t for t in a.only.split(",") if t]
    if a.stage in ("v6build", "v6all"):
        stage_v6build()
    if a.stage in ("v6report", "v6all"):
        stage_v6report()
    if a.stage == "final":
        stage_final()
    if a.stage == "v3final":
        stage_v3final()
    if a.stage == "pictx":
        stage_pictx()
    if a.stage in ("v5build", "v5all"):
        stage_v5build()
    if a.stage in ("v5report", "v5all"):
        stage_v5report()
    if a.stage in ("v5cases", "v5all"):
        stage_v4cases("v5")
    if a.stage in ("v4build", "v4all"):
        stage_v4build()
    if a.stage in ("v4report", "v4all"):
        stage_v4report()
    if a.stage in ("v4cases", "v4all"):
        stage_v4cases()
    if a.stage in ("v3build", "v3all"):
        stage_v3build()
    if a.stage in ("v3report", "v3all"):
        stage_v3report()
    if a.stage in ("v3cases", "v3all"):
        stage_v3cases()
    if a.stage in ("v2build", "v2all"):
        stage_v2build()
    if a.stage in ("v2report", "v2all"):
        stage_v2report()
    if a.stage in ("v2cases", "v2all"):
        stage_v2cases()
    if a.stage == "diag":
        stage_diag()
    if a.stage in ("build", "all"):
        stage_build()
    if a.stage in ("report", "all"):
        stage_report()
