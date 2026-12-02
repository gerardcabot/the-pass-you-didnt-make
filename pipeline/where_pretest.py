"""WHERE pretest: best kernel-averaged aim vs best teammate (GATE: when_where_2026-12-02, section 4 + amendment 1).

  --stage layer     12-parameter node-layer refit (K2a, out of fold) -> where_layer.json, where_layer_passes.parquet
  --stage lattice   per pass, per frame: aim lattice, kernel bracket, feasibility with / without the lateness condition
                    -> <out>/lattice/m<match>_e<event>_f<frame>_b0.parquet (one atomic file per pass; resumable)
  --stage summary   gate statistics from the partial files (K3, K3b, K5, N1, where-term, K2)

Physics: P comes from step3v4 Walk / BallPath, so the ball law is whatever AC_BALL_AFTER_T selects; nothing is
hard-coded here. Passes and frames are keyed by (match_id, event_id, frame); event ids repeat across matches.
Frame argument: None = the contact frame of the pass (cached state). Other frames need the player state of that frame
from a frame builder (WHEN branch); frame_state() raises until one is supplied.
"""
import argparse
import json
import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

import step3v8_surface as s8
import step4_value as s4
import where_aim as W
from analytics_cup import params as P

p8 = s8.p8
v4, v6, v3 = p8.v4, p8.v6, p8.v3
KEY = ["match_id", "event_id"]
OUT = Path(s8.OUT)
WOUT = OUT / "where"
sig = lambda z: 1 / (1 + np.exp(-z))  # noqa: E731
lgt = lambda p: np.log(p / (1 - p))  # noqa: E731
RHO = dict(P.WHERE_KERNEL_RHO.value)


def log(*a: object) -> None:
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def simulate_points(par: dict, R: dict, ballp: dict, play: dict, chunk: int, dt: float, tail_sigmas: float) -> dict:
    f32 = np.float32
    n, K = R["g_x"].shape
    NB, NBC = s4.NBC + 1, s4.NBC
    pj = np.zeros((n, K))
    acc = {k: np.zeros((n, NB)) for k in ("m", "mx", "my", "mt")}
    for s in range(0, n, chunk):
        sl = slice(s, min(s + chunk, n))
        wk = v4.Walk(par, R, ballp, play, sl, dt, tail_sigmas, keep_hz=True)
        m = wk.m
        pc = np.zeros((m, K))
        a = {k: np.zeros((m, NB)) for k in acc}
        for w in wk.steps():
            ix = w.ix
            coef = (w.S_ix * w.dtf * w.e).astype(float)
            pc[ix] += coef[:, None] * w.hz
            inc = coef * (w.hz * ~w.att_ix).sum(1)
            T = w.T_ix
            b = np.where(w.t < T, np.minimum((w.t / np.maximum(T, v4.EPS) * NBC).astype(int), NBC - 1), NBC)
            a["m"][ix, b] += inc
            a["mx"][ix, b] += inc * w.cx
            a["my"][ix, b] += inc * w.cy
            a["mt"][ix, b] += inc * float(w.t)
        tail = (wk.S / np.maximum(wk.H_end, f32(v4.EPS))).astype(float)
        pc += tail[:, None] * wk.hz_end
        td = tail * wk.def_end
        a["m"][:, NBC] += td
        a["mx"][:, NBC] += td * wk.cx_end
        a["my"][:, NBC] += td * wk.cy_end
        a["mt"][:, NBC] += td * wk.t_hor
        pj[sl] = np.where(R["g_att"][sl], pc, -1.0)
        for k in acc:
            acc[k][sl] = a[k]
    return dict(pj=pj, acc=acc)


class VII:
    def __init__(self) -> None:
        pl = pd.read_parquet(Path(s8.CC) / "step1c_players.parquet")
        self.ev, self.E = s4.event_arrays(pl)
        self.ev_ix = {(int(m), str(e)): i for m, e, i in self.ev[["match_id", "event_id", "e"]].itertuples(index=False)}
        with open(Path(s8.CC) / "step4_models3.pkl", "rb") as fh:
            self.m2 = pickle.load(fh)

    def frame_state(self, match_id: int, event_id: str, frame: int | None) -> int:
        if frame is not None:
            raise NotImplementedError("player state at a non-contact frame needs the WHEN frame builder")
        return self.ev_ix[W.pass_key(match_id, event_id)]

    def values(self, op: pd.DataFrame, frame: int | None, dest: np.ndarray, T: np.ndarray, acc: dict, inpitch: np.ndarray,
               L: float) -> tuple[np.ndarray, np.ndarray]:
        E = self.E
        e_ = self.frame_state(op["match_id"].iloc[0], op["event_id"].iloc[0], frame)
        hit = E["Apid"][e_] == op["player_id"].iloc[0]
        rr0 = int(np.argmax(hit)) if hit.any() else -1
        n = len(dest)
        mod = self.m2[int(op["fold"].iloc[0])]["model"]
        hv = np.full(n, L / 2)
        X0A, X0D = E["A"][e_].astype(float), E["D"][e_].astype(float)

        def adv(X0: np.ndarray, T_: np.ndarray) -> np.ndarray:
            X = np.repeat(X0[None], len(T_), 0)
            X[..., :2] += np.nan_to_num(X0[None, :, 2:]) * T_[:, None, None]
            return X
        Vs = np.full(n, np.nan)
        ip = np.flatnonzero(inpitch)
        if len(ip):
            A = adv(X0A, T[ip])
            if rr0 >= 0:
                A[:, rr0, 0], A[:, rr0, 1] = dest[ip, 0], dest[ip, 1]
            F = s4.features3(dest[ip].astype(np.float32), A.astype(np.float32), adv(X0D, T[ip]).astype(np.float32),
                             np.full(len(ip), rr0, np.int16), hv[ip])
            Vs[ip] = mod.predict(F[list(s4.BASE)].to_numpy())
        g_ = s4.NBC // s4.NBM
        M, MX, MY, MT = acc["m"], acc["mx"], acc["my"], acc["mt"]
        comps = []
        for cc in range(s4.NBM):
            idx = list(range(cc * g_, (cc + 1) * g_))
            Mc = M[:, idx].sum(1)
            dv = np.where(Mc > 0, Mc, 1)
            comps.append((Mc, MX[:, idx].sum(1) / dv, MY[:, idx].sum(1) / dv, MT[:, idx].sum(1) / dv))
        Mr = M[:, s4.NBC]
        dv = np.where(Mr > 0, Mr, 1)
        comps.append((Mr, MX[:, s4.NBC] / dv, MY[:, s4.NBC] / dv, MT[:, s4.NBC] / dv))
        Dpid = np.repeat(E["Dpid"][e_][None], n, 0)
        Ls, Ts, Ws, Is = [], [], [], []
        for Mc, Xc, Yc, Tc in comps:
            v = np.flatnonzero(inpitch & (Mc > 1e-6) & np.isfinite(Xc) & np.isfinite(Yc) & np.isfinite(Tc))
            Ls.append(np.column_stack([Xc[v], Yc[v]]))
            Ts.append(np.maximum(Tc[v], 0.0))
            Ws.append(Mc[v])
            Is.append(v)
        need = np.flatnonzero(~inpitch | (np.bincount(np.concatenate(Is), minlength=n) == 0))
        if len(need):
            W_ = float(op["pitch_W"].iloc[0])
            Ls.append(np.column_stack([np.clip(dest[need, 0], -L / 2, L / 2), np.clip(dest[need, 1], -W_ / 2, W_ / 2)]))
            Ts.append(T[need])
            Ws.append(np.ones(len(need)))
            Is.append(need)
        Lp, Tt, Wt, It = (np.concatenate(x) for x in (Ls, Ts, Ws, Is))
        Fl, _ = s4.loss_feats(Lp, adv(X0A, Tt).astype(np.float32), adv(X0D, Tt).astype(np.float32), Dpid[It], hv[It])
        Vl_st = -mod.predict(Fl[list(s4.BASE)].to_numpy())
        num = np.bincount(It, Wt * Vl_st, minlength=n)
        den = np.bincount(It, Wt, minlength=n)
        return Vs, num / np.maximum(den, 1e-12)


def setup() -> dict:
    fits = p8.load_slim8()
    o, ex, ctx, folds = p8.setup()
    rc = ctx["rc"].drop_duplicates(KEY)
    rmax, _ = s8.rmax_learned(ex, rc)
    e = ex[ex["succ"] == 1].merge(rc[KEY + ["x_rec_event", "y_rec_event"]], on=KEY).dropna(subset=["x_rec_event"])
    lat = np.full(len(e), np.nan)
    for f in folds:
        par = fits[("C", "cv5", f)]["par"]
        for tr in ("ground", "lofted"):
            m = ((e["fold"] == f) & (e["traj_obs"] == tr)).to_numpy()
            t0_, vb = ctx["ballp"]["flight"][tr]
            d = e[m]
            lat[m] = W.receiver_lateness(par["t_react"], par["v_max"], d["x"].to_numpy(), d["y"].to_numpy(),
                                         np.nan_to_num(d["vx"].to_numpy()), np.nan_to_num(d["vy"].to_numpy()),
                                         d["x_rec_event"].to_numpy(), d["y_rec_event"].to_numpy(),
                                         t0_ + np.hypot(d["x_rec_event"] - d["bx"], d["y_rec_event"] - d["by"]).to_numpy() / vb)
    ok = np.isfinite(lat)
    q_main = W.lomo_quantiles(lat[ok], e["match_id"].to_numpy()[ok], P.WHERE_Q_LATE.value)
    q_sens = {q: W.lomo_quantiles(lat[ok], e["match_id"].to_numpy()[ok], q) for q in P.WHERE_Q_LATE_SENS.value}
    opt = pd.read_parquet(Path(s8.CC) / "step5v9_option_outputs.parquet", columns=KEY + ["player_id", "f", "EV_ev", "is_option"])
    fo = pd.read_parquet(Path(s8.CC) / "step5v9_final_option_values.parquet", columns=KEY + ["player_id", "V_feas"])
    opt = opt.merge(fo, on=KEY + ["player_id"], how="left")
    return dict(fits=fits, o=o, ex=ex, ctx=ctx, folds=folds, rc=rc, rmax=rmax, q_main=q_main, q_sens=q_sens, v1=opt,
                lat_quantiles={q: float(np.nanquantile(lat[ok], q)) for q in (0.5, 0.9, 0.95, 0.99, 0.995)})


def make_ft(frame: pd.DataFrame, dest: dict, r: dict, S: dict) -> object:
    ctx = S["ctx"]
    pi = v3.traj_prior_apply(r["pim"], frame)
    ft = v6.Fitter6(frame, dest, ctx["PA"], ctx["ballp"], ctx["play"], r["spec"], ctx["scal"], pi, tag="where")
    ft.PA_ = ctx["PA"]
    return ft


def dest_one(tx: np.ndarray, ty: np.ndarray, bx: float, by: float, ballp: dict, traj: str) -> dict:
    n = len(tx)
    t0, vb = ballp["flight"][traj]
    return dict(opt=np.arange(n), traj=np.full(n, 1 if traj == "lofted" else 0, np.int8), tx=np.asarray(tx, float),
                ty=np.asarray(ty, float), T=t0 + np.hypot(tx - bx, ty - by) / vb, w=np.ones(n), inside=np.ones(n, bool),
                comp=np.zeros(n, np.int8), is_feet=np.zeros(n, bool), is_centre=np.ones(n, bool))


def eval_points(op: pd.DataFrame, px: np.ndarray, py: np.ndarray, r: dict, S: dict, th_layer: np.ndarray | None) -> dict:
    traj = op["traj_obs"].iloc[0]
    fr = op.loc[op.index.repeat(len(px))].reset_index(drop=True)
    fr["succ"] = 0
    dest = dest_one(px, py, float(op["bx"].iloc[0]), float(op["by"].iloc[0]), S["ctx"]["ballp"], traj)
    ft = make_ft(fr, dest, r, S)
    sim = simulate_points(dict(r["par"]), ft.R, S["ctx"]["ballp"], ft.play, P.V2_CHUNK.value, v4.DT,
                          P.V2_TAIL_SIGMAS.value)
    opt = ft.R["opt"]
    inv = np.empty(len(opt), int)
    inv[opt] = np.arange(len(opt))
    pj = sim["pj"][inv]
    n = len(px)
    pr_raw = pj[:, 0]
    th = np.asarray(r["theta"], float)
    ell = lgt(v4.logit_floor(pr_raw)) + (ft.X @ th[:ft.k])[inv]
    off0, Tm0, _ = ft.L.eta(np.zeros(n), th[ft.k:], None)
    if th_layer is not None:
        off, Tm, _ = ft.L.eta(np.zeros(n), th_layer, None)
    else:
        off, Tm = off0, Tm0
    oth = pj[:, 1:]
    return dict(praw=pr_raw, pmax_oth=oth.max(1) if oth.shape[1] else np.zeros(n), p=sig(Tm[inv] * ell + off[inv]),
                acc={k: v[inv] for k, v in sim["acc"].items()}, T=dest["T"])


def quantile_geometry(op: pd.DataFrame, r: dict, S: dict) -> dict:
    traj = op["traj_obs"].iloc[0]
    th = r["q"][traj]["theta"]
    fl = S["ctx"]["ballp"]["flight"][traj]
    F = v4.q_inputs(op)
    cx, cy, T, ux, uy, sa, sp_, k, w = v4.q_geometry(th, F, fl)
    return dict(th=th, cx=float(cx[0]), cy=float(cy[0]), ux=float(ux[0]), uy=float(uy[0]), sa=float(sa[0]), sp=float(sp_[0]),
                spd=np.hypot(F["vx"], F["vy"]), hdr=F["hdr"], fl=fl)


def sigma_fn_of(g: dict) -> W.SigmaFn:
    def fn(T: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        sa, sp_, _, _ = v4.q_scales(g["th"], T, g["spd"][0], g["hdr"][0])
        return sa, sp_
    return fn


def teammate_ev_v1(S: dict, mid: int, eid: str) -> tuple[float, float]:
    v = S["v1"]
    d = v[(v["match_id"] == mid) & (v["event_id"] == eid) & v["is_option"].fillna(True).astype(bool)]
    return float(d["EV_ev"].max()), float(d["EV_ev"].mean())


def option_footing(op_all: pd.DataFrame, S: dict, VS: VII, th_layer: np.ndarray | None, r: dict, frame: int | None) -> pd.DataFrame:
    v1 = S["v1"]
    rows = []
    for j in range(len(op_all)):
        oj = op_all.iloc[[j]].reset_index(drop=True)
        k = v1[(v1["match_id"] == oj["match_id"].iloc[0]) & (v1["event_id"] == oj["event_id"].iloc[0])
               & (v1["player_id"] == oj["player_id"].iloc[0])]
        if not len(k) or not bool(k["is_option"].iloc[0]):
            continue
        g = quantile_geometry(oj, r, S)
        e = eval_points(oj, np.array([g["cx"]]), np.array([g["cy"]]), r, S, th_layer)
        vs, vl = VS.values(oj, frame, np.array([[g["cx"], g["cy"]]]), e["T"], e["acc"], np.ones(1, bool), float(oj["pitch_L"].iloc[0]))
        fj = float(k["f"].iloc[0])
        vne = float(k["V_feas"].iloc[0]) if np.isfinite(k["V_feas"].iloc[0]) else 0.0
        node = fj * float(e["p"][0] * np.nan_to_num(vs[0]) + (1 - e["p"][0]) * vl[0]) + (1 - fj) * vne
        rows.append(dict(player_id=oj["player_id"].iloc[0], ev_node=node, ev_v1=float(k["EV_ev"].iloc[0])))
    return pd.DataFrame(rows)


def lattice_pass(row: pd.Series, S: dict, VS: VII, th_by_fold: dict, frame: int | None, eps_scale: float = 1.0) -> dict:
    mid, eid = int(row["match_id"]), str(row["event_id"])
    op = S["ex"][(S["ex"]["match_id"] == mid) & (S["ex"]["event_id"] == eid)].reset_index(drop=True)
    f = int(op["fold"].iloc[0])
    r = S["fits"][("C", "cv5", f)]
    th_layer = th_by_fold.get(f)
    L, Wd = float(op["pitch_L"].iloc[0]), float(op["pitch_W"].iloc[0])
    bx, by = float(op["bx"].iloc[0]), float(op["by"].iloc[0])
    x0, y0 = float(op["x"].iloc[0]), float(op["y"].iloc[0])
    par = r["par"]
    g = quantile_geometry(op, r, S)
    eps = P.WHERE_EPS_P.value
    batch = P.WHERE_BATCH_AIMS.value
    out = dict(match_id=mid, event_id=eid, frame=-1 if frame is None else int(frame), fold=f, player_id=op["player_id"].iloc[0])
    hc = P.WHERE_COARSE_M.value
    gx, gy = np.arange(-L / 2, L / 2 + 1e-9, hc), np.arange(-Wd / 2, Wd / 2 + 1e-9, hc)
    GX, GY = np.meshgrid(gx, gy, indexing="ij")
    m = np.hypot(GX - bx, GY - by) <= S["rmax"]
    cxs, cys = GX[m], GY[m]
    keep = np.zeros(len(cxs), bool)
    for s in range(0, len(cxs), batch):
        e = eval_points(op, cxs[s:s + batch], cys[s:s + batch], r, S, th_layer)
        keep[s:s + batch] = (e["praw"] >= eps / 2) & (e["praw"] >= e["pmax_oth"])
    if not keep.any():
        return {**out, "status": "empty_coarse"}
    u = (g["ux"], g["uy"])
    lat0 = W.Lattice(np.zeros(1), np.zeros(1), (x0, y0), u)
    cal, ccr = lat0.to_frame(cxs[keep], cys[keep])
    kern = {k: W.Kernel(rho, sigma_fn_of(g), P.WHERE_GH_NODES.value) for k, rho in RHO.items()}
    sa_m, sp_m = kern["up"].sig(np.array([g["fl"][0] + 60.0 / g["fl"][1]]))
    h = float(np.clip(P.WHERE_H_FRAC.value * min(g["sa"], g["sp"]), *P.WHERE_H_BOUNDS.value))
    lat, h, capped = W.make_lattice((x0, y0), u, cal, ccr, h, hc + P.WHERE_BOX_MARGIN_SIGMAS.value * float(max(sa_m[0], sp_m[0])),
                                    P.WHERE_MAX_NODES.value)
    X, Y = lat.xy()
    shp = X.shape
    inp = (np.abs(X) <= L / 2) & (np.abs(Y) <= Wd / 2)
    inr = inp & (np.hypot(X - bx, Y - by) <= S["rmax"])
    t0, vb = g["fl"]
    Ta = t0 + np.hypot(X - bx, Y - by) / vb
    flat = np.flatnonzero(inp.ravel())
    Pr, Po, Pp = np.zeros(shp), np.ones(shp), np.zeros(shp)
    Vs, Vl = np.full(shp, np.nan), np.zeros(shp)
    Pr_f, Po_f, Pp_f, Vs_f, Vl_f = (a.ravel() for a in (Pr, Po, Pp, Vs, Vl))
    for s in range(0, len(flat), batch):
        ix = flat[s:s + batch]
        e = eval_points(op, X.ravel()[ix], Y.ravel()[ix], r, S, th_layer)
        Pr_f[ix], Po_f[ix], Pp_f[ix] = e["praw"], e["pmax_oth"], e["p"]
        vs, vl = VS.values(op, frame, np.column_stack([X.ravel()[ix], Y.ravel()[ix]]), Ta.ravel()[ix], e["acc"],
                           np.ones(len(ix), bool), L)
        Vs_f[ix], Vl_f[ix] = vs, vl
    Vl_f[~inp.ravel()] = np.nan
    outside = ~inp
    Vl_out = float(np.nanmean(Vl_f[inp.ravel()])) if inp.any() else 0.0
    Vl_f[outside.ravel()] = Vl_out
    Pr, Po, Pp, Vs, Vl = (a.reshape(shp) for a in (Pr_f, Po_f, Pp_f, Vs_f, Vl_f))
    rec = S["v1"][(S["v1"]["match_id"] == mid) & (S["v1"]["event_id"] == eid) & (S["v1"]["player_id"] == op["player_id"].iloc[0])]
    f_rec = float(rec["f"].iloc[0]) if len(rec) else 1.0
    v_ne = float(rec["V_feas"].iloc[0]) if len(rec) and np.isfinite(rec["V_feas"].iloc[0]) else 0.0
    oa = S["o"][(S["o"]["match_id"] == mid) & (S["o"]["event_id"] == eid)].copy()
    oa["traj_obs"], oa["fold"], oa["succ"] = op["traj_obs"].iloc[0], f, 0
    foot = option_footing(oa.reset_index(drop=True), S, VS, th_layer, r, frame)
    me = foot[foot["player_id"] == op["player_id"].iloc[0]]
    delta = float(me["ev_v1"].iloc[0] - me["ev_node"].iloc[0]) if len(me) else 0.0
    ev_node = np.where(inp, Pp * np.nan_to_num(Vs) + (1 - Pp) * Vl, Vl)
    ev = f_rec * ev_node + (1 - f_rec) * v_ne + delta
    qx, qy = x0 + float(np.nan_to_num(op["vx"].iloc[0])) * par["t_react"], y0 + float(np.nan_to_num(op["vy"].iloc[0])) * par["t_react"]
    late = par["t_react"] + np.hypot(X - qx, Y - qy) / par["v_max"] - Ta
    q_main = S["q_main"][mid]
    ev_best_v1, ev_mean_v1 = teammate_ev_v1(S, mid, eid)
    out.update(foot_max_abs_dev=float((foot['ev_node'] - foot['ev_v1']).abs().max()) if len(foot) else np.nan,
               foot_mean_abs_dev=float((foot['ev_node'] - foot['ev_v1']).abs().mean()) if len(foot) else np.nan,
               foot_delta=delta, status="ok", h=h, capped=capped, n_nodes=int(X.size), f_rec=f_rec, ev_best_v1=ev_best_v1,
               ev_mean_v1=ev_mean_v1, q_late=q_main, n_in_pitch=int(inp.sum()))
    variants = {"on": (eps, q_main), "off": (eps, None), "half": (eps * 0.5, q_main)}
    for q_s, qm in S["q_sens"].items():
        variants[f"q{q_s:g}"] = (eps, qm[mid])
    for vname, (e_, ql) in variants.items():
        res = W.evaluate_aims(lat, ev, Pp, Pr, Po, inr, Ta, late, kern if vname in ("on", "off", "half") else {"mid": kern["mid"]},
                              e_, ql, batch)
        for k, v in res.items():
            out[f"{vname}_{k}"] = v
        for kn in (kern if vname in ("on", "off", "half") else ("mid",)):
            if f"{kn}_ev_aim" in res:
                out[f"{vname}_{kn}_where_term"] = W.where_term(res[f"{kn}_ev_aim"], ev_best_v1)
    Dx, Dy = float(row["x_rec_event"]), float(row["y_rec_event"])
    e = eval_points(op, np.array([Dx]), np.array([Dy]), r, S, th_layer)
    TD = t0 + np.hypot(Dx - bx, Dy - by) / vb
    lD = float(W.receiver_lateness(par["t_react"], par["v_max"], x0, y0, float(np.nan_to_num(op["vx"].iloc[0])),
                                   float(np.nan_to_num(op["vy"].iloc[0])), np.array([Dx]), np.array([Dy]), np.array([TD]))[0])
    inrD = abs(Dx) <= L / 2 and abs(Dy) <= Wd / 2 and np.hypot(Dx - bx, Dy - by) <= S["rmax"]
    out.update(D_late=lD, D_feas_off=bool(inrD and e["praw"][0] >= eps and e["praw"][0] >= e["pmax_oth"][0]),
               D_feas_on=bool(inrD and e["praw"][0] >= eps and e["praw"][0] >= e["pmax_oth"][0] and lD <= q_main))
    return out


def realised_receptions(S: dict) -> pd.DataFrame:
    ex = S["ex"]
    e = ex[ex["succ"] == 1].merge(S["rc"][KEY + ["x_rec_event", "y_rec_event"]], on=KEY)
    return e[e["x_rec_event"].notna()].reset_index(drop=True)


def pass_list(S: dict, matches: list[int], limit: int | None, seed: int) -> pd.DataFrame:
    e = realised_receptions(S)
    e = e[e["match_id"].isin(matches)].sort_values(KEY).reset_index(drop=True)
    if limit:
        rng = np.random.default_rng(seed)
        e = e.iloc[np.sort(rng.choice(len(e), min(limit, len(e)), replace=False))].reset_index(drop=True)
    return e


def layer_theta(path: Path) -> dict:
    if not path.exists():
        return {}
    return {int(k): np.asarray(v["th_obs"], float) for k, v in json.loads(path.read_text()).items()}


def stage_lattice(a: argparse.Namespace) -> None:
    S = setup()
    log("realised lateness quantiles", S["lat_quantiles"])
    th = layer_theta(WOUT / "where_layer.json") if not a.c7_layer else {}
    if not th and not a.c7_layer:
        raise SystemExit("where_layer.json missing: run --stage layer first, or pass --c7-layer (labelled smoke only)")
    VS = VII()
    folder = WOUT / ("lattice_c7layer" if a.c7_layer else "lattice")
    folder.mkdir(parents=True, exist_ok=True)
    matches = [int(m) for m in a.matches] if a.matches else list(P.WHERE_PRETEST_MATCHES.value)
    for mid in matches:
        smp = pass_list(S, [mid], a.limit, P.WHERE_SEED.value)
        done = 0
        for _, row in smp.iterrows():
            path = W.batch_path(folder, row["match_id"], row["event_id"], a.frame, 0)
            if path.exists():
                done += 1
                continue
            t = time.process_time()
            out = lattice_pass(row, S, VS, th, a.frame)
            out["cpu_s"] = time.process_time() - t
            W.atomic_write_parquet(pd.DataFrame([out]), path)
        log(f"match {mid}: {len(smp)} passes, {done} already done")


def stage_layer(a: argparse.Namespace) -> None:
    S = setup()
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
        parts.append(dict(fold=f, opt=opt + off_n, ell=ell, c=ft.agg.c, wobs=wobs, Bt=Ly.Bt[opt], Z=Z[opt],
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
    c7 = pd.read_parquet(Path(s8.CC) / "step3v7_option_psuccess.parquet", columns=KEY + ["player_id", "is_receiver", "p"])
    c7 = c7[c7["is_receiver"].astype(bool)].rename(columns={"p": "p_c7"}).drop(columns=["is_receiver"]).drop_duplicates(KEY + ["player_id"])
    res = res.merge(c7, on=KEY + ["player_id"], how="left")
    WOUT.mkdir(parents=True, exist_ok=True)
    W.atomic_write_parquet(res, WOUT / "where_layer_passes.parquet")
    k2_summary(res)
    tmp = WOUT / "where_layer.json.tmp"
    tmp.write_text(json.dumps(ths))
    tmp.replace(WOUT / "where_layer.json")


def cluster_boot(x: np.ndarray, clusters: np.ndarray, b: int, seed: int) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    u = np.unique(clusters)
    sums = np.array([x[clusters == c].sum() for c in u])
    cnt = np.array([(clusters == c).sum() for c in u], float)
    idx = rng.integers(0, len(u), (b, len(u)))
    est = sums[idx].sum(1) / cnt[idx].sum(1)
    return float(x.mean()), float(np.quantile(est, 0.025)), float(np.quantile(est, 0.975))


def k2_summary(res: pd.DataFrame) -> pd.DataFrame:
    d = res.dropna(subset=["p_node_obs", "p_c7"]).reset_index(drop=True)
    y = d["succ"].to_numpy(float)
    cl = d["match_id"].astype(str).to_numpy()
    dll = W.log_loss(y, d["p_node_obs"].to_numpy()) - W.log_loss(y, d["p_c7"].to_numpy())
    b = 2000
    r1 = W.cluster_bootstrap(lambda i: float(dll[i].mean()), cl, b, P.WHERE_SEED.value)
    pn = d["p_node_obs"].to_numpy()
    r2 = W.cluster_bootstrap(lambda i: W.logistic_slope(pn[i], y[i]), cl, b, P.WHERE_SEED.value)
    out = pd.DataFrame([("K2a_dLL_node_minus_C7", *r1, bool(r1[1] <= 0), len(d)),
                        ("K2b_slope_observed_trajectory", *r2, bool(r2[1] <= 1.1 and r2[2] >= 0.9), len(d))],
                       columns=["criterion", "estimate", "lo95", "hi95", "pass", "n"])
    WOUT.mkdir(parents=True, exist_ok=True)
    W.atomic_write_parquet(out, WOUT / "where_k2.parquet")
    print(out.to_string(index=False))
    return out


def k4_summary(d: pd.DataFrame, passer: pd.DataFrame) -> list[tuple]:
    m = d.merge(passer, on=KEY, how="left").dropna(subset=["passer_id", "on_mid_where_term"])
    counts = m["passer_id"].value_counts()
    keep = counts[counts >= 6].index
    m = m[m["passer_id"].isin(keep)]
    if m["passer_id"].nunique() < 30:
        return [("K4_split_half_reliability_where_term", "", np.nan, np.nan, np.nan, int(m["passer_id"].nunique()))]
    pid, val = m["passer_id"].to_numpy(), m["on_mid_where_term"].to_numpy()
    r = W.cluster_bootstrap(lambda i: W.split_half_reliability(pid[i], val[i], P.WHERE_SEED.value, 6, 2), pid, 2000, P.WHERE_SEED.value)
    return [("K4_split_half_reliability_where_term", "", *r, int(m["passer_id"].nunique()))]


def stage_summary(a: argparse.Namespace) -> None:
    folder = WOUT / ("lattice_c7layer" if a.c7_layer else "lattice")
    d = pd.concat([pd.read_parquet(p) for p in sorted(folder.glob("*.parquet"))], ignore_index=True)
    d = d[d["status"] == "ok"]
    d["cluster"] = d["match_id"].astype(str)
    rows = []
    ql = d["q_late"]
    for kn in RHO:
        for var in ("on", "off"):
            for nm, col in ((f"K3_edge_{var}", f"{var}_{kn}_aim_edge"),):
                x = (d[col].astype(float) - d[f"{var}_edge_share_feasible"]).to_numpy()
                rows.append((nm, kn, *cluster_boot(x, d["cluster"].to_numpy(), 2000, P.WHERE_SEED.value), len(x)))
        x = ((d[f"off_{kn}_aim_late"] > ql).astype(float) - (1 - P.WHERE_Q_LATE.value)).to_numpy()
        rows.append(("K3b_late_share_minus_expected", kn, *cluster_boot(x, d["cluster"].to_numpy(), 2000, P.WHERE_SEED.value), len(x)))
        for nm, col in (("where_term", "where_term"),):
            x = d[f"on_{kn}_{col}"].to_numpy()
            rows.append((nm, kn, *cluster_boot(x, d["cluster"].to_numpy(), 2000, P.WHERE_SEED.value), len(x)))
    rows.append(("K5_D_feasible_on", "", *cluster_boot(d["D_feas_on"].astype(float).to_numpy(), d["cluster"].to_numpy(), 2000, P.WHERE_SEED.value), len(d)))
    rows.append(("K5_D_feasible_off", "", *cluster_boot(d["D_feas_off"].astype(float).to_numpy(), d["cluster"].to_numpy(), 2000, P.WHERE_SEED.value), len(d)))
    same = (d["on_mid_aim_idx"] == d["half_mid_aim_idx"]).astype(float).to_numpy()
    rows.append(("N1_argmax_same_half_eps", "mid", *cluster_boot(same, d["cluster"].to_numpy(), 2000, P.WHERE_SEED.value), len(d)))
    rows.append(("N1_mean_abs_dEV_over_SD", "mid", float(np.mean(np.abs(d["on_mid_ev_aim"] - d["half_mid_ev_aim"])) / d["on_mid_ev_aim"].std()), np.nan, np.nan, len(d)))
    po = pd.read_parquet(Path(s8.CC) / "step5v9_pass_outputs.parquet", columns=KEY + ["passer_id"])
    rows += k4_summary(d, po)
    out = pd.DataFrame(rows, columns=["criterion", "kernel", "estimate", "lo95", "hi95", "n"])
    W.atomic_write_parquet(out, WOUT / "where_summary.parquet")
    print(out.to_string(index=False))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["layer", "lattice", "summary"], required=True)
    ap.add_argument("--matches", nargs="*")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--frame", type=int, default=None)
    ap.add_argument("--c7-layer", action="store_true")
    a = ap.parse_args()
    {"layer": stage_layer, "lattice": stage_lattice, "summary": stage_summary}[a.stage](a)


if __name__ == "__main__":
    main()
