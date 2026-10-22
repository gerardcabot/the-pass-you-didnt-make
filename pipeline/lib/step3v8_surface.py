"""Step 3 v8 surface pre-test: every pitch point is a destination (criteria: outputs/step3v8_surface.md, written first).

Physics / node factors / layer FROZEN at the v7 C7 fold records (step3v8_v7slim.pkl, via step3v8_pretest). Nothing is
fitted. Each pass is evaluated with the fold record that held its match out (OOF).
  --stage main     sample (+ review cases) at h = V8_SURF_GRID_M: per-teammate surface option vs C7 q option, maps,
                   timing; premise (q-dest error of all completed executed passes, case 8)
  --stage grid     grid-stability subset: h = 1, 2, 4 m and coarse-to-fine vs 1 m
  --stage summary  s1-s5, grid, cost -> step3v8_surface_*.csv + md results section; constants export
"""
import argparse
import gc
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "pipeline"))
sys.path.insert(0, str(ROOT / "src"))
import step3v8_pretest as p8  # noqa: E402  (v7 plumbing + slim cache loaders)
from analytics_cup import params as P  # noqa: E402

v4, v6, v3, qc = p8.v4, p8.v6, p8.v3, p8.qc
v4.simulate4 = p8.SIM4_ORIG          # plain v4.simulate4 (C7); the v8 path wrapper is not used here
OUT, CC, KEY = p8.OUT, p8.CC, p8.KEY
LOGS = OUT / "step3v8_surface_run.log"
for _m in (p8.v7.v2, v3, v4):
    _m.LOG = LOGS
PFX = str(OUT / "step3v8_surface_")
MAPS = OUT / "step3v8_surface_maps"
H = P.V8_SURF_GRID_M.value
sig = lambda z: 1 / (1 + np.exp(-z))  # noqa: E731


def log(*a):
    v4.log(*a)


# ============================================================================================ zone value (step 4)
def zone_predict(z, bx, bay):  # = step4_value.zone_predict (smooth kind), copied to avoid importing step 4
    b = P.STEP4_ZONE_BIN_M.value
    L = P.STEP4_HALF_LEN_MAX.value
    ix = np.clip(((bx + L) / b).astype(int), 0, z["nx"] - 1)
    iy = np.clip((np.abs(bay) / b).astype(int), 0, z["ny"] - 1)
    out = z["M"][ix, iy]
    return out[:, 0] if out.ndim == 2 else out


class Zone:
    """V_s(D) = Zsmooth(x, |y|), V_l(D) = -Zsmooth(loss map) from the step 4 fold model that holds the match out;
    the model file and loss mapping are those that reproduce Zsmooth_*_v2 of step4_option_values (checked)."""

    def __init__(self):
        fm = pd.read_csv(OUT / P.STEP4_FOLDS_CSV.value).set_index("match_id")["fold"]
        self.fold = fm.to_dict()
        ov = pd.read_parquet(CC / "step4_option_values.parquet",
                             columns=["match_id", "dest_x_v2", "dest_y_v2", "Zsmooth_succ_v2", "Zsmooth_loss_v2"]).dropna()
        ov = ov.sample(min(20000, len(ov)), random_state=0)
        best = None
        for fn in ("step4_models.pkl", "step4_models3.pkl"):
            pth = CC / fn
            if not pth.exists():
                continue
            with open(pth, "rb") as fh:
                mods = pickle.load(fh)
            if not all(isinstance(m, dict) and "zsmooth" in m for m in mods.values()):
                continue
            k = ov["match_id"].map(self.fold).to_numpy()
            es, el = {}, {}
            for f in np.unique(k):
                m = k == f
                if f not in mods:
                    continue
                z = mods[f]["zsmooth"]
                x, y = ov["dest_x_v2"].to_numpy()[m], ov["dest_y_v2"].to_numpy()[m]
                es[f] = np.abs(zone_predict(z, x, y) - ov["Zsmooth_succ_v2"].to_numpy()[m])
                for mp, (xx, yy) in {"mirror": (-x, y), "same": (x, y)}.items():
                    el.setdefault(mp, []).append(np.abs(zone_predict(z, xx, yy) - ov["Zsmooth_loss_v2"].to_numpy()[m]))
            if not es:
                continue
            e_s = float(np.concatenate(list(es.values())).max())
            for mp, l_ in el.items():
                e_l = float(np.concatenate(l_).max())
                cand = (e_s + e_l, fn, mp, e_s, e_l, mods)
                if best is None or cand[0] < best[0]:
                    best = cand
        _, self.file, self.map, self.err_s, self.err_l, self.mods = best
        log(f"zone: {self.file}, loss map {self.map}; max |err| succ {self.err_s:.2e} loss {self.err_l:.2e}")

    def vals(self, mid, x, y):
        z = self.mods[self.fold[mid]]["zsmooth"]
        vs = zone_predict(z, x, y)
        vl = -zone_predict(z, -x if self.map == "mirror" else x, y)
        return vs, vl


# ============================================================================================ surface core
def grid_pts(L, W, bx, by, h, rmax, centre=None, half=None):
    if centre is None:
        xs = np.arange(-L / 2 + h / 2, L / 2, h)
        ys = np.arange(-W / 2 + h / 2, W / 2, h)
    else:
        xs = np.arange(centre[0] - half, centre[0] + half + 1e-9, h)
        ys = np.arange(centre[1] - half, centre[1] + half + 1e-9, h)
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    X, Y = X.ravel(), Y.ravel()
    k = (np.abs(X) <= L / 2) & (np.abs(Y) <= W / 2) & (np.hypot(X - bx, Y - by) <= rmax)
    return np.column_stack([X[k], Y[k]])


def dest_table(n_opt, tx, ty, bx, by, ballp):
    out = []
    for code, tr in ((0, "ground"), (1, "lofted")):
        t0, vb = ballp["flight"][tr]
        out.append(dict(opt=np.arange(n_opt), traj=np.full(n_opt, code, np.int8), tx=tx, ty=ty,
                        T=t0 + np.hypot(tx - bx, ty - by) / vb, w=np.ones(n_opt), inside=np.ones(n_opt, bool),
                        comp=np.zeros(n_opt, np.int8), is_feet=np.zeros(n_opt, bool), is_centre=np.ones(n_opt, bool)))
    d = {k: np.concatenate([r[k] for r in out]) for k in out[0]}
    o = np.lexsort((d["traj"], d["opt"]))
    return {k: v[o] for k, v in d.items()}


def eval_points(op, pts, r, ctx):
    """p (calibrated) and P_raw (pi-mixed physics, no factor) of every option row of `op` at every point: (n_j, n_p)."""
    n_j, n_p = len(op), len(pts)
    fr = op.loc[op.index.repeat(n_p)].reset_index(drop=True)
    fr["succ"] = 0
    tx, ty = np.tile(pts[:, 0], n_j), np.tile(pts[:, 1], n_j)
    dest = dest_table(len(fr), tx, ty, float(op["bx"].iloc[0]), float(op["by"].iloc[0]), ctx["ballp"])
    pi = v3.traj_prior_apply(r["pim"], fr)
    ft = v6.Fitter6(fr, dest, ctx["PA"], ctx["ballp"], ctx["play"], r["spec"], ctx["scal"], pi, tag="surf")
    ft.PA_ = ctx["PA"]
    ch = ft.chunks(dict(r["par"]))
    th = np.asarray(r["theta"], float)
    p = p8.layer_p(ft, ch, th).reshape(n_j, n_p)
    praw = sig(p8.raw_ell(ft, ch)).reshape(n_j, n_p)
    del ft, ch, fr
    return p, praw


def options_from(p, praw, pts, f, vs, vl):
    """zone assignment + best-EV point per teammate."""
    lab = praw.argmax(0)
    EV = f[:, None] * p * vs[None, :] + (1 - f[:, None] * p) * vl[None, :]
    res = []
    for j in range(p.shape[0]):
        z = lab == j
        if not z.any():
            res.append(dict(zone_n=0, sx=np.nan, sy=np.nan, p_surf=np.nan, EV_surf=np.nan, pmx_x=np.nan, pmx_y=np.nan,
                            p_pmax=np.nan, EV_free=np.nanmax(EV[j])))
            continue
        ii = np.flatnonzero(z)
        b = ii[np.argmax(EV[j, ii])]
        c = ii[np.argmax(p[j, ii])]
        res.append(dict(zone_n=int(z.sum()), sx=pts[b, 0], sy=pts[b, 1], p_surf=p[j, b], EV_surf=EV[j, b],
                        pmx_x=pts[c, 0], pmx_y=pts[c, 1], p_pmax=p[j, c], EV_free=np.nanmax(EV[j])))
    return pd.DataFrame(res), lab, EV


# ============================================================================================ data
def load_all():
    fits = p8.load_slim8()
    o, ex, ctx, folds = p8.setup()
    fold_of = ex.drop_duplicates("match_id").set_index("match_id")["fold"].to_dict()
    o["fold"] = o["match_id"].map(fold_of)
    ps = pd.read_parquet(CC / "step3v7_option_psuccess.parquet",
                         columns=KEY + ["player_id", "is_receiver", "p", "sc_xpass_completion", "dest_x", "dest_y"])
    s5 = pd.read_parquet(CC / "step5v3_option_outputs.parquet", columns=KEY + ["player_id", "f", "is_option", "EV_zone"])
    rc = pd.read_parquet(CC / "step2_receptions.parquet", columns=KEY + ["x_rec_event", "y_rec_event"])
    return fits, o, ex, ctx, folds, ps, s5, rc


def rmax_learned(ex, rc):
    e = ex[ex["succ"] == 1].merge(rc, on=KEY)
    d = np.hypot(e["x_rec_event"] - e["bx"], e["y_rec_event"] - e["by"]).to_numpy()
    q = P.V8_SURF_REACH_Q.value
    rm = float(np.quantile(d, q))
    sens = {f"share_outside_q{qq:g}": float((d > np.quantile(d, qq)).mean()) for qq in (0.99, q)}
    sens.update(rmax_q099=float(np.quantile(d, 0.99)), rmax=rm, d_max=float(d.max()), n=len(d))
    return rm, sens


def recv_col(df):
    for c in ("is_receiver", "is_chosen", "chosen"):
        if c in df:
            return c
    raise KeyError("no receiver flag in options frame")


def pass_options(o, mid, eid, s5):
    op = o[(o["match_id"] == mid) & (o["event_id"] == eid)]
    op = op.merge(s5, on=KEY + ["player_id"], how="left", validate="one_to_one")
    rcv = recv_col(op)
    keep = op["is_option"].fillna(True).astype(bool) | op[rcv].astype(bool)
    op = op[keep].copy()
    op.index = np.arange(len(op))
    return op, rcv


def qdest(op, r, ctx):
    pi = v3.traj_prior_apply(r["pim"], op)
    Dx, Dy = v6.exp_dest_frame(op, v4.dest_of_fit(r, ctx), pi, r["spec"]["trajs"])
    return Dx, Dy


def sample_passes(ex, ck):
    rng = np.random.default_rng(P.V8_SURF_SEED.value)
    folds = sorted(ex["fold"].unique())
    per = P.V8_SURF_N_PASS.value // len(folds)
    pick = []
    for f in folds:
        e = ex[ex["fold"] == f]
        pick.append(e.iloc[rng.choice(len(e), per, replace=False)][KEY])
    s = pd.concat(pick)
    s["is_case"] = False
    c = ck.copy()
    c["is_case"] = True
    s = pd.concat([c[KEY + ["is_case"]], s]).drop_duplicates(KEY).reset_index(drop=True)
    return s


def case_table():
    d = pd.read_csv(OUT / "step5_v3_case_dissection.csv")
    d["case"] = d["case"].astype(str)
    return d


# ============================================================================================ one pass
def c7_check(op, r, ctx):
    """plumbing check: the C7 option p rebuilt with the q nodes of the fold record (same frame, theta)."""
    pi = v3.traj_prior_apply(r["pim"], op.assign(succ=0))
    ft = v6.Fitter6(op.assign(succ=0), v4.dest_of_fit(r, ctx)(op), ctx["PA"], ctx["ballp"], ctx["play"], r["spec"],
                    ctx["scal"], pi, tag="chk")
    ft.PA_ = ctx["PA"]
    ch = ft.chunks(dict(r["par"]))
    return p8.layer_p(ft, ch, np.asarray(r["theta"], float))


def run_pass(mid, eid, fits, o, ctx, s5, ps, zone, rmax, h, keep_surface=False, pts=None, rec_pt=None, check=False):
    op, rcv = pass_options(o, mid, eid, s5)
    f = int(op["fold"].iloc[0])
    r = fits[("C", "cv5", f)]
    L, W = float(op["pitch_L"].iloc[0]), float(op["pitch_W"].iloc[0])
    bx, by = float(op["bx"].iloc[0]), float(op["by"].iloc[0])
    if pts is None:
        pts = grid_pts(L, W, bx, by, h, rmax)
    t0 = time.perf_counter()
    p, praw = eval_points(op, pts, r, ctx)
    t_sim = time.perf_counter() - t0
    vs, vl = zone.vals(mid, pts[:, 0], pts[:, 1])
    fj = op["f"].fillna(1.0).to_numpy(float)
    res, lab, EV = options_from(p, praw, pts, fj, vs, vl)
    Dx, Dy = qdest(op, r, ctx)
    tab = op[KEY + ["player_id", rcv, "fold", "x", "y", "vx", "vy", "bx", "by", "f", "is_option", "EV_zone"]].rename(
        columns={rcv: "is_rec"}).reset_index(drop=True)
    tab = pd.concat([tab, res], axis=1)
    tab["qx"], tab["qy"] = Dx, Dy
    tab = tab.merge(ps.drop(columns=["is_receiver"]), on=KEY + ["player_id"], how="left")
    vsq, vlq = zone.vals(mid, tab["qx"].to_numpy(float), tab["qy"].to_numpy(float))
    tab["p_c7"] = tab["p"]
    tab["EV_c7"] = tab["f"].fillna(1.0) * tab["p_c7"] * vsq + (1 - tab["f"].fillna(1.0) * tab["p_c7"]) * vlq
    t0g, vbg = ctx["ballp"]["flight"]["ground"]
    Ts = t0g + np.hypot(tab["sx"] - bx, tab["sy"] - by) / vbg
    tab["d_pos"] = np.hypot(tab["sx"] - tab["x"], tab["sy"] - tab["y"])
    tab["d_cv"] = np.hypot(tab["sx"] - (tab["x"] + np.nan_to_num(tab["vx"]) * Ts),
                           tab["sy"] - (tab["y"] + np.nan_to_num(tab["vy"]) * Ts))
    tab["d_surf_q"] = np.hypot(tab["sx"] - tab["qx"], tab["sy"] - tab["qy"])
    tab["n_pts"], tab["t_sim"], tab["h"] = len(pts), t_sim, h
    tab["pteam_max"] = float(praw.sum(0).max())
    tab["p_orc"], tab["d_orc"] = np.nan, np.nan
    if rec_pt is not None and np.all(np.isfinite(rec_pt)):
        jr = int(np.flatnonzero(tab["is_rec"].astype(bool).to_numpy())[0])
        kk = int(np.argmin(np.hypot(pts[:, 0] - rec_pt[0], pts[:, 1] - rec_pt[1])))
        tab.loc[jr, "p_orc"] = p[jr, kk]
        tab.loc[jr, "d_orc"] = float(np.hypot(pts[kk, 0] - rec_pt[0], pts[kk, 1] - rec_pt[1]))
    tab["p_c7_rebuilt"] = c7_check(op, r, ctx) if check else np.nan
    surf = dict(pts=pts, p=p, praw=praw, lab=lab, EV=EV, op=tab, L=L, W=W, bx=bx, by=by, f=f,
                pidx=int(op["pidx"].iloc[0])) if keep_surface else None
    return tab, surf


# ============================================================================================ maps
def draw_map(s, title, path, ctx):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    pts, op = s["pts"], s["op"]
    lab = s["lab"]
    n_j = s["p"].shape[0]
    pa = s["p"][lab, np.arange(len(lab))]
    ev = s["EV"][lab, np.arange(len(lab))]
    xs, ys = np.unique(pts[:, 0]), np.unique(pts[:, 1])
    ix, iy = np.searchsorted(xs, pts[:, 0]), np.searchsorted(ys, pts[:, 1])
    fig, axs = plt.subplots(1, 2, figsize=(15, 5.4))
    PA = ctx["PA"]
    k = s["pidx"]
    px, py = PA["x"][k], PA["y"][k]
    val, att = PA["valid"][k], PA["is_attacker"][k]
    for ax, Z, nm, cm in ((axs[0], pa, "p (calibrated) of the assigned teammate", "viridis"),
                          (axs[1], ev, "EV of the assigned teammate (zone V)", "RdBu_r")):
        M = np.full((len(xs), len(ys)), np.nan)
        M[ix, iy] = Z
        Lb = np.full((len(xs), len(ys)), np.nan)
        Lb[ix, iy] = lab
        kw = dict(vmin=0, vmax=1) if cm == "viridis" else dict(vmin=-np.nanmax(np.abs(Z)), vmax=np.nanmax(np.abs(Z)))
        im = ax.pcolormesh(xs, ys, M.T, cmap=cm, shading="nearest", **kw)
        plt.colorbar(im, ax=ax, fraction=0.03)
        for j in range(n_j):
            ind = np.where(np.isfinite(Lb), (Lb == j).astype(float), np.nan)
            if np.nansum(ind) > 0:
                ax.contour(xs, ys, ind.T, levels=[0.5], colors="k", linewidths=0.7)
        ax.scatter(px[val & att], py[val & att], c="w", edgecolors="k", s=40, zorder=3, label="attackers")
        ax.scatter(px[val & ~att], py[val & ~att], c="r", edgecolors="k", s=40, zorder=3, label="defenders")
        ax.scatter([s["bx"]], [s["by"]], c="yellow", edgecolors="k", s=70, marker="o", zorder=4, label="ball")
        for _, rw in op.iterrows():
            c = "magenta" if rw["is_rec"] else "k"
            ax.annotate("", xy=(rw["qx"], rw["qy"]), xytext=(rw["x"], rw["y"]),
                        arrowprops=dict(arrowstyle="->", color=c, lw=1.0))
            if np.isfinite(rw["sx"]):
                ax.scatter([rw["sx"]], [rw["sy"]], marker="*", s=110, c=c, edgecolors="w", zorder=5)
        if "rx" in s and np.isfinite(s["rx"]):
            ax.scatter([s["rx"]], [s["ry"]], marker="X", s=90, c="orange", edgecolors="k", zorder=6, label="real reception")
        ax.set_xlim(-s["L"] / 2, s["L"] / 2)
        ax.set_ylim(-s["W"] / 2, s["W"] / 2)
        ax.set_aspect("equal")
        ax.set_title(nm, fontsize=9)
    axs[0].legend(loc="lower left", fontsize=7)
    fig.suptitle(title + "  (arrows: C7 q-expected destination; stars: surface option; black lines: zones; "
                         "magenta = real receiver)", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


# ============================================================================================ stages
def stage_main(a):
    fits, o, ex, ctx, folds, ps, s5, rc = load_all()
    zone = Zone()
    rmax, sens = rmax_learned(ex, rc)
    log("R_max", sens)
    ck = case_table()
    cps = ck[["case", "match_id", "event_id"]].drop_duplicates(KEY)
    smp = sample_passes(ex, cps)
    rnd = smp[~smp["is_case"]].iloc[0]
    if a.limit:
        smp = smp.head(a.limit)
    # premise: OOF q-expected destination error of every completed executed pass
    pre = []
    for f in folds:
        r = fits[("C", "cv5", f)]
        e = ex[ex["fold"] == f]
        Dx, Dy = qdest(e, r, ctx)
        t = e[KEY + ["player_id", "succ", "dist", "traj_obs", "bx", "by"]].copy()
        t = t.loc[:, ~t.columns.duplicated()]
        t["qx"], t["qy"] = Dx, Dy
        pre.append(t)
    pre = pd.concat(pre).merge(rc, on=KEY, how="left")
    pre["d_q"] = np.hypot(pre["x_rec_event"] - pre["qx"], pre["y_rec_event"] - pre["qy"])
    pre["len_real"] = np.hypot(pre["x_rec_event"] - pre["bx"], pre["y_rec_event"] - pre["by"])
    pre.to_parquet(CC / "step3v8_surface_premise.parquet", index=False)
    MAPS.mkdir(exist_ok=True)
    map_cases = {str(c): (m, e) for c, m, e in cps[["case", "match_id", "event_id"]].itertuples(index=False)
                 if str(c) in ("8", "3", "9", "13", "15")}
    map_cases["random"] = (rnd["match_id"], rnd["event_id"])
    rcm = rc.drop_duplicates(KEY).set_index(KEY)
    rows, t_all = [], time.time()
    for i, (mid, eid, isc) in enumerate(smp[KEY + ["is_case"]].itertuples(index=False)):
        want = [c for c, (m, e) in map_cases.items() if m == mid and e == eid]
        t1 = time.perf_counter()
        rp = rcm.loc[(mid, eid), ["x_rec_event", "y_rec_event"]].to_numpy(float) if (mid, eid) in rcm.index else None
        tab, s = run_pass(mid, eid, fits, o, ctx, s5, ps, zone, rmax, H, keep_surface=bool(want), rec_pt=rp,
                          check=i < 12)
        tab["t_pass"] = time.perf_counter() - t1
        tab["is_case"] = isc
        rows.append(tab)
        if want:
            if (mid, eid) in rcm.index:
                s["rx"], s["ry"] = rcm.loc[(mid, eid), ["x_rec_event", "y_rec_event"]].to_numpy(float)
            for c in want:
                draw_map(s, f"case {c}: match {mid} event {eid}", MAPS / f"surface_case{c}_{mid}_{eid}.png", ctx)
                np.savez_compressed(CC / f"step3v8_surface_map_{c}.npz", pts=s["pts"], p=s["p"], praw=s["praw"],
                                    lab=s["lab"], EV=s["EV"])
        if i % 20 == 0:
            log(f"main {i + 1}/{len(smp)}: {len(tab)} options, {int(tab['n_pts'].iloc[0])} pts, "
                f"{tab['t_pass'].iloc[0]:.2f}s/pass; elapsed {time.time() - t_all:.0f}s")
        del s
        gc.collect()
    out = pd.concat(rows, ignore_index=True)
    out.to_parquet(CC / "step3v8_surface_main.parquet", index=False)
    with open(CC / "step3v8_surface_meta.json", "w") as fh:
        json.dump(dict(rmax=rmax, sens=sens, zone_file=zone.file, zone_map=zone.map, zone_err_s=zone.err_s,
                       zone_err_l=zone.err_l, n_pass=int(len(smp)), wall=time.time() - t_all), fh)
    log(f"stage main done: {len(smp)} passes, {time.time() - t_all:.0f}s")


def stage_grid(a):
    fits, o, ex, ctx, folds, ps, s5, rc = load_all()
    zone = Zone()
    rmax, _ = rmax_learned(ex, rc)
    smp = pd.read_parquet(CC / "step3v8_surface_main.parquet")
    sm = smp[~smp["is_case"]].drop_duplicates(KEY)[KEY]
    sm = sm.iloc[np.random.default_rng(P.V8_SURF_SEED.value + 1).permutation(len(sm))[:P.V8_SURF_N_GRID.value]]
    rows = []
    half = P.V8_SURF_C2F_HALF.value
    for mid, eid in sm.itertuples(index=False):
        for h in P.V8_SURF_GRID_CHECK.value:
            t1 = time.perf_counter()
            tab, _ = run_pass(mid, eid, fits, o, ctx, s5, ps, zone, rmax, h)
            tab["t_pass"], tab["scheme"] = time.perf_counter() - t1, f"h{h:g}"
            rows.append(tab)
            if h == max(P.V8_SURF_GRID_CHECK.value):
                coarse = tab
        # coarse-to-fine: 4 m grid + 1 m within +-half of each teammate's coarse optimum (all teammates evaluated)
        t1 = time.perf_counter()
        op, _ = pass_options(o, mid, eid, s5)
        L, W = float(op["pitch_L"].iloc[0]), float(op["pitch_W"].iloc[0])
        bx, by = float(op["bx"].iloc[0]), float(op["by"].iloc[0])
        P4 = grid_pts(L, W, bx, by, max(P.V8_SURF_GRID_CHECK.value), rmax)
        fine = [grid_pts(L, W, bx, by, min(P.V8_SURF_GRID_CHECK.value), rmax, (sx, sy), half)
                for sx, sy in coarse[["sx", "sy"]].to_numpy() if np.isfinite(sx)]
        pts = np.unique(np.round(np.vstack([P4] + fine), 6), axis=0)
        tab, _ = run_pass(mid, eid, fits, o, ctx, s5, ps, zone, rmax, 1.0, pts=pts)
        tab["t_pass"] = time.perf_counter() - t1 + coarse["t_pass"].iloc[0]
        tab["scheme"] = "c2f"
        rows.append(tab)
        log(f"grid {mid} {eid}: " + ", ".join(f"{t['scheme'].iloc[0]} {t['t_pass'].iloc[0]:.1f}s" for t in rows[-4:]))
        gc.collect()
    pd.concat(rows, ignore_index=True).to_parquet(CC / "step3v8_surface_grid.parquet", index=False)
    log("stage grid done")
    # maps (redrawn with single zone boundaries): same 6 passes as the main stage
    ck = case_table()
    cps = ck[["case", "match_id", "event_id"]].drop_duplicates(KEY)
    rnd = sample_passes(ex, cps).loc[lambda d: ~d["is_case"]].iloc[0]
    mc = [(str(c), m_, e_) for c, m_, e_ in cps.itertuples(index=False) if str(c) in ("8", "3", "9", "13", "15")]
    mc.append(("random", rnd["match_id"], rnd["event_id"]))
    rcm = rc.drop_duplicates(KEY).set_index(KEY)
    for c, mid, eid in mc:
        _, s = run_pass(mid, eid, fits, o, ctx, s5, ps, zone, rmax, H, keep_surface=True)
        if (mid, eid) in rcm.index:
            s["rx"], s["ry"] = rcm.loc[(mid, eid), ["x_rec_event", "y_rec_event"]].to_numpy(float)
        draw_map(s, f"case {c}: match {mid} event {eid}", MAPS / f"surface_case{c}_{mid}_{eid}.png", ctx)
    log("maps redrawn")


# ============================================================================================ summary
def boot_ci(df, fn, B=P.V8_SURF_BOOT_B.value, seed=0):
    rng = np.random.default_rng(seed)
    mids = df["match_id"].unique()
    g = {m: d for m, d in df.groupby("match_id")}
    est = fn(df)
    reps = []
    for _ in range(B):
        s = rng.choice(mids, len(mids), replace=True)
        reps.append(fn(pd.concat([g[m] for m in s])))
    lo, hi = np.nanquantile(reps, [0.025, 0.975])
    return est, lo, hi


def band(d):
    return pd.cut(d, [0, 10, 20, 30, np.inf], labels=["0-10", "10-20", "20-30", "30+"], right=False).astype(str)


def ll(y, p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def md_tbl(df, nd=4):
    def f(v):
        if isinstance(v, (float, np.floating)):
            return "" if not np.isfinite(v) else f"{v:.{nd}f}"
        return str(v)
    h = "| " + " | ".join(map(str, df.columns)) + " |"
    sep = "|" + "---|" * len(df.columns)
    return chr(10).join([h, sep] + ["| " + " | ".join(f(v) for v in r) + " |" for r in df.itertuples(index=False)])


def stage_summary(a):
    from scipy.stats import spearmanr
    meta = json.load(open(CC / "step3v8_surface_meta.json"))
    m = pd.read_parquet(CC / "step3v8_surface_main.parquet")
    pre = pd.read_parquet(CC / "step3v8_surface_premise.parquet")
    rc = pd.read_parquet(CC / "step2_receptions.parquet", columns=KEY + ["x_rec_event", "y_rec_event"])
    ck = case_table()
    exe = pd.read_parquet(CC / "step3v7_option_psuccess.parquet", columns=KEY + ["player_id", "is_receiver"])
    lines = ["", "## 1. Results (measured; files `outputs/step3v8_surface_*.csv`, log `step3v8_surface_run.log`)", ""]
    # ---- premise / case 8
    c8 = ck[ck["case"] == "8"].iloc[0]
    pc = pre[pre["succ"] == 1].dropna(subset=["d_q"]).copy()
    pc["band"] = band(pc["dist"])
    r8 = pc[(pc["match_id"] == c8["match_id"]) & (pc["event_id"] == c8["event_id"])]
    prem = pc.groupby(["band", "traj_obs"])["d_q"].describe(percentiles=[0.5, 0.9])[["count", "mean", "50%", "90%"]]
    prem = pd.concat([pc.groupby("band")["d_q"].describe(percentiles=[0.5, 0.9])[["count", "mean", "50%", "90%"]]
                      .assign(traj_obs="all").set_index("traj_obs", append=True), prem]).reset_index()
    allrow = pc["d_q"].describe(percentiles=[0.5, 0.9])
    prem.loc[len(prem)] = ["all", "all", allrow["count"], allrow["mean"], allrow["50%"], allrow["90%"]]
    prem.to_csv(PFX + "premise.csv", index=False)
    lines += ["### Case 8 distance check (premise)", ""]
    if len(r8):
        r8 = r8.iloc[0]
        bnd = pc[pc["band"] == r8["band"]]
        pct = float((bnd["d_q"] < r8["d_q"]).mean())
        lines += [f"- Case 8 (match {c8['match_id']}, event {c8['event_id']}): real reception ({r8['x_rec_event']:.1f}, "
                  f"{r8['y_rec_event']:.1f}); OOF q-expected destination of the real receiver ({r8['qx']:.1f}, "
                  f"{r8['qy']:.1f}); **distance {r8['d_q']:.1f} m**, receiver distance {r8['dist']:.1f} m (band "
                  f"{r8['band']}, trajectory {r8['traj_obs']}); percentile {100 * pct:.1f} % of its band "
                  f"(band median {bnd['d_q'].median():.1f} m, p90 {bnd['d_q'].quantile(0.9):.1f} m).", ""]
    else:
        lines += ["- Case 8: no completed reception point (the pass failed); premise distance not defined.", ""]
    lines += ["All completed executed passes (`step3v8_surface_premise.csv`, distances in m):", "", md_tbl(prem, 2), ""]
    # ---- options of the sample
    m["dist"] = np.hypot(m["x"] - m["bx"], m["y"] - m["by"])
    m["band"] = band(m["dist"])
    m = m.merge(rc, on=KEY, how="left")
    rec = m[m["is_rec"].astype(bool)].copy()
    rec = rec.merge(pre[KEY + ["succ", "traj_obs"]], on=KEY, how="left")
    rec["d_surf"] = np.hypot(rec["x_rec_event"] - rec["sx"], rec["y_rec_event"] - rec["sy"])
    rec["d_q"] = np.hypot(rec["x_rec_event"] - rec["qx"], rec["y_rec_event"] - rec["qy"])
    rec["d_pmax"] = np.hypot(rec["x_rec_event"] - rec["pmx_x"], rec["y_rec_event"] - rec["pmx_y"])
    rec.to_csv(PFX + "executed.csv", index=False)
    smp_rec = rec[~rec["is_case"]]
    n_empty = int((smp_rec["zone_n"] == 0).sum())
    # s1
    s1d = smp_rec[(smp_rec["succ"] == 1) & smp_rec["d_surf"].notna() & smp_rec["d_q"].notna()].copy()
    s1d["delta"] = s1d["d_surf"] - s1d["d_q"]
    s1d["delta_pmax"] = s1d["d_pmax"] - s1d["d_q"]
    s1 = []
    for nm, g in [("all", s1d)] + [(f"band {b}", d) for b, d in s1d.groupby("band")] + \
                 [(f"traj {t}", d) for t, d in s1d.groupby("traj_obs")]:
        e, lo, hi = boot_ci(g, lambda d: d["delta"].mean())
        e2, lo2, hi2 = boot_ci(g, lambda d: d["delta_pmax"].mean())
        s1.append(dict(slice=nm, n=len(g), d_q_median=g["d_q"].median(), d_surf_median=g["d_surf"].median(),
                       d_q_mean=g["d_q"].mean(), d_surf_mean=g["d_surf"].mean(), delta_mean=e, lo=lo, hi=hi,
                       share_surf_closer=(g["delta"] < 0).mean(), d_pmax_median=g["d_pmax"].median(),
                       delta_pmax_mean=e2, lo_pmax=lo2, hi_pmax=hi2))
    s1 = pd.DataFrame(s1)
    s1.to_csv(PFX + "s1.csv", index=False)
    s1_pass = bool(s1.iloc[0]["hi"] < 0)
    # s2
    s2d = smp_rec[smp_rec["p_surf"].notna() & smp_rec["p_c7"].notna()].copy()
    s2 = []
    for nm, col in (("surface option (max EV of zone)", "p_surf"), ("max-p point of zone", "p_pmax"),
                    ("grid point nearest real reception (oracle, completed only)", "p_orc")):
        dd = s2d[s2d[col].notna()]
        e, lo, hi = boot_ci(dd, lambda d, c=col: (ll(d["succ"], d[c]) - ll(d["succ"], d["p_c7"])).mean())
        s2.append(dict(variant=nm, n=len(dd), LL_c7=ll(dd["succ"], dd["p_c7"]).mean(),
                       LL_surf=ll(dd["succ"], dd[col]).mean(), delta=e, lo=lo, hi=hi,
                       mean_p=dd[col].mean(), mean_p_c7=dd["p_c7"].mean(), success=dd["succ"].mean()))
    s2 = pd.DataFrame(s2)
    s2.to_csv(PFX + "s2.csv", index=False)
    s2_pass = bool(s2.iloc[0]["lo"] <= 0)
    # s3
    smo = m[~m["is_case"] & m["EV_surf"].notna()]
    best = smo.loc[smo.groupby(KEY)["EV_surf"].idxmax()]
    cuts = P.V8_SURF_SPACE_CUTS.value
    s3 = []
    for c in ("d_pos", "d_cv", "d_surf_q"):
        qv = best[c].quantile([0.1, 0.25, 0.5, 0.75, 0.9])
        s3.append(dict(distance=c, n=len(best), mean=best[c].mean(), **{f"q{int(100 * k)}": v for k, v in qv.items()},
                       **{f"share_gt_{x:g}m": (best[c] > x).mean() for x in cuts}))
    s3 = pd.DataFrame(s3)
    best_c7 = smo.loc[smo.groupby(KEY)["EV_c7"].idxmax()]
    same_best = float((best.set_index(KEY)["player_id"] == best_c7.set_index(KEY)["player_id"]).mean())
    s3.to_csv(PFX + "s3.csv", index=False)
    # s4
    u = m[~m["is_case"] & ~m["is_rec"].astype(bool) & m["is_option"].fillna(True).astype(bool)
          & m["sc_xpass_completion"].notna()].copy()
    u4 = u[u["p_surf"].notna()]
    def sp(d, c):
        return spearmanr(d[c], d["sc_xpass_completion"]).correlation
    e_d, lo_d, hi_d = boot_ci(u4, lambda d: sp(d, "p_surf") - sp(d, "p_c7"))
    e_m, lo_m, hi_m = boot_ci(u4, lambda d: (d["p_surf"] - d["sc_xpass_completion"]).abs().mean()
                              - (d["p_c7"] - d["sc_xpass_completion"]).abs().mean())
    s4 = pd.DataFrame([dict(n=len(u4), n_empty_zone=int(u["p_surf"].isna().sum()), spearman_surf=sp(u4, "p_surf"),
                            spearman_c7=sp(u4, "p_c7"), d_spearman=e_d, lo=lo_d, hi=hi_d,
                            mae_surf=(u4["p_surf"] - u4["sc_xpass_completion"]).abs().mean(),
                            mae_c7=(u4["p_c7"] - u4["sc_xpass_completion"]).abs().mean(), d_mae=e_m, lo_mae=lo_m,
                            hi_mae=hi_m, mean_p_surf=u4["p_surf"].mean(), mean_p_c7=u4["p_c7"].mean(),
                            mean_sc=u4["sc_xpass_completion"].mean())])
    s4.to_csv(PFX + "s4.csv", index=False)
    s4_pass = bool(s4.iloc[0]["hi"] >= 0)
    # s5
    cm = m[m["is_case"]].merge(ck[["case", "match_id", "event_id", "player_id", "number", "questioned", "is_chosen"]],
                               on=KEY + ["player_id"], how="left")
    s5t = cm[cm["questioned"].fillna(False).astype(bool) | cm["is_rec"].astype(bool)][
        ["case", "number", "player_id", "is_rec", "questioned", "x", "y", "qx", "qy", "p_c7", "EV_c7", "sx", "sy",
         "p_surf", "EV_surf", "zone_n", "d_surf_q", "d_pos", "d_cv", "f"]].sort_values(["case", "is_rec"])
    s5t.to_csv(PFX + "s5.csv", index=False)
    cbest = cm[cm["EV_surf"].notna()].loc[lambda d: d.groupby(KEY)["EV_surf"].idxmax()][
        ["case", "number", "player_id", "is_rec", "sx", "sy", "p_surf", "EV_surf", "d_pos", "d_cv"]]
    cbest.to_csv(PFX + "s5_best.csv", index=False)
    # grid
    gpath = CC / "step3v8_surface_grid.parquet"
    grid_lines, gstable = [], None
    if gpath.exists():
        g = pd.read_parquet(gpath)
        ref = g[g["scheme"] == "h1"].set_index(KEY + ["player_id"])
        rows = []
        for sch, d in g.groupby("scheme"):
            d = d.set_index(KEY + ["player_id"])
            j = d.join(ref[["p_surf", "EV_surf", "sx", "sy"]], rsuffix="_ref", how="inner")
            bb = d.reset_index().loc[lambda x: x.groupby(KEY)["EV_surf"].idxmax()].set_index(KEY)
            br = ref.reset_index().loc[lambda x: x.groupby(KEY)["EV_surf"].idxmax()].set_index(KEY)
            rows.append(dict(scheme=sch, n_opt=len(j), mean_abs_dp=(j["p_surf"] - j["p_surf_ref"]).abs().mean(),
                             max_abs_dp=(j["p_surf"] - j["p_surf_ref"]).abs().max(),
                             mean_abs_dEV=(j["EV_surf"] - j["EV_surf_ref"]).abs().mean(),
                             mean_abs_dEV_best=(bb["EV_surf"] - br["EV_surf"]).abs().mean(),
                             share_same_best_teammate=(bb["player_id"] == br["player_id"]).mean(),
                             median_dloc_m=np.hypot(j["sx"] - j["sx_ref"], j["sy"] - j["sy_ref"]).median(),
                             mean_pts=d["n_pts"].groupby(level=[0, 1]).first().mean(),
                             s_per_pass=d["t_pass"].groupby(level=[0, 1]).first().mean()))
        gt = pd.DataFrame(rows)
        scale = (m["EV_surf"] - m["EV_c7"]).abs().mean()
        tol_ev, tol_p = P.V8_SURF_GRID_TOL.value
        gt["stable"] = (gt["mean_abs_dEV_best"] < tol_ev * scale) & (gt["mean_abs_dp"] < tol_p)
        gt.to_csv(PFX + "grid.csv", index=False)
        gstable = bool(gt.loc[gt["scheme"] == f"h{H:g}", "stable"].iloc[0])
        grid_lines = [f"Reference h = 1 m; n = {g.drop_duplicates(KEY).shape[0]} passes; EV scale mean |EV_surf − EV_C7| "
                      f"= {scale:.4f}.", "", md_tbl(gt, 4), ""]
    # cost
    tp = m.drop_duplicates(KEY)
    n_all = 15572
    cost = pd.DataFrame([dict(h=H, mean_pts=tp["n_pts"].mean(), mean_opts=m.groupby(KEY).size().mean(),
                              s_per_pass=tp["t_pass"].mean(), s_sim_per_pass=tp["t_sim"].mean(),
                              hours_all_options=tp["t_pass"].mean() * n_all / 3600,
                              hours_receiver_only=tp["t_pass"].mean() / m.groupby(KEY).size().mean() * n_all / 3600)])
    cost.to_csv(PFX + "cost.csv", index=False)
    # ---- write md
    chk = m[m["p_c7_rebuilt"].notna()]
    lines += [f"Plumbing check (C7 option p rebuilt with the fold q nodes vs `step3v7_option_psuccess` p, "
              f"{chk.drop_duplicates(KEY).shape[0]} passes, {len(chk)} options): max |dp| = "
              f"{(chk['p_c7_rebuilt'] - chk['p_c7']).abs().max():.2e}. Sum over teammates of raw P(j controls) at a "
              f"point (diagnostic P_team): max per pass median {tp['pteam_max'].median():.2f}.", ""]
    lines += [f"R_max (LEARNED) = {meta['rmax']:.1f} m (q{P.V8_SURF_REACH_Q.value:g} of observed travel distance; "
              f"q0.99 = {meta['sens']['rmax_q099']:.1f} m; max {meta['sens']['d_max']:.1f} m; n {meta['sens']['n']}). "
              f"Zone V: `{meta['zone_file']}`, loss map `{meta['zone_map']}`, reproduction max |err| succ "
              f"{meta['zone_err_s']:.1e}, loss {meta['zone_err_l']:.1e}. Sample: {meta['n_pass']} passes "
              f"({int((~tp['is_case']).sum())} random + {int(tp['is_case'].sum())} case passes); executed receivers with "
              f"an empty zone: {n_empty} of {len(smp_rec)}.", "",
              "### (s1) destination vs real reception (completed, sample)", "", md_tbl(s1, 3), "",
              f"**s1 {'PASS' if s1_pass else 'FAIL'}** (Δ = d_surf − d_q, mean, m; CI upper bound must be < 0).", "",
              "### (s2) OOF log-loss, executed passes", "", md_tbl(s2, 5), "",
              f"**s2 {'PASS' if s2_pass else 'FAIL'}**.", "",
              "### (s3) where the best option lies (sample, max surface EV per pass)", "", md_tbl(s3, 2), "",
              f"Same best teammate as the C7 q option (same EV formula): {same_best:.3f}.", "",
              "### (s4) unchosen options vs SkillCorner xpass_completion", "", md_tbl(s4, 4), "",
              f"**s4 {'PASS' if s4_pass else 'FAIL'}** (direction: Spearman not lower beyond the CI).", "",
              "### (s5) review cases (questioned and real receivers)", "", md_tbl(s5t, 3), "",
              "Best surface option per case pass:", "", md_tbl(cbest, 3), "",
              "### Grid stability", ""] + grid_lines + [
              "### Cost", "", md_tbl(cost, 3), ""]
    gate = s1_pass and s2_pass and bool(gstable)
    lines += [f"**Gate: {'PASSED' if gate else 'FAILED'}** (s1 {s1_pass}, s2 {s2_pass}, grid stable {gstable}).", ""]
    txt = (OUT / "step3v8_surface.md").read_text(encoding="utf-8").split("\n## 1. Results")[0].rstrip("\n")
    (OUT / "step3v8_surface.md").write_text(txt + "\n" + "\n".join(lines), encoding="utf-8")
    export_constants(meta)
    log("summary done", dict(s1=s1_pass, s2=s2_pass, s4=s4_pass, grid=gstable))


def export_constants(meta):
    pth = OUT / "step3v8_constants.csv"
    c = pd.read_csv(pth)
    c = c[~c["name"].astype(str).str.startswith("V8_SURF_")]
    rows = [dict(name=n, tag=v.tag, value=repr(v.value), why=v.why) for n, v in vars(P).items()
            if n.startswith("V8_SURF_") and isinstance(v, P.Param)]
    rows.append(dict(name="V8_SURF_RMAX (fitted row)", tag="LEARNED", value=repr(round(meta["rmax"], 2)),
                     why=f"q{P.V8_SURF_REACH_Q.value:g} of observed ball travel distance; sens {meta['sens']}"))
    pd.concat([c, pd.DataFrame(rows)], ignore_index=True).to_csv(pth, index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["main", "grid", "summary"])
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    {"main": stage_main, "grid": stage_grid, "summary": stage_summary}[a.stage](a)


if __name__ == "__main__":
    main()
