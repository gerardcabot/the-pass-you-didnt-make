"""Step 3 v9: turn time of the passer as physics inside C7 (pre-registration: outputs/step5_gate.md v9.0, FROZEN).

  --stage learn            T(a) release latency from pose (2 matches): rows, LOMO CRPS model selection, validation,
                           final (both matches) + LOMO + press models -> outputs/cache/step3v9_tmodel.pkl, step3v9_learn_*.csv
  --stage nodes [--mids]   delay quadrature nodes per option for the variants main / point / press (all matches) and
                           pose_est / pose_true (pose matches, out-of-match T) -> outputs/cache/step3v9_nodes.npz
  --stage checks           delta=0 exactness vs v4.simulate4, synthetic delay identity, (M, Q) convergence and timing
                           on one match -> outputs/step3v9_checks.csv
  --stage fold --fold F    frozen C7 physics of fold F; inner block refitted in-fold with the delay (as v8); OOF executed
                           and OOF options (all held-out matches) for C7 (delta 0) and each variant
  --stage summary          criteria (1) and (2) -> outputs/step3v9_*.csv; option cache outputs/cache/step3v9_option_p.parquet
Physics frozen = step3v8_v7slim.pkl (C records of step3v7_fits.pkl). Every constant: STEP3_V9_* in params.py.
"""
import _paths  # noqa: F401  (sys.path: pipeline/, pipeline/lib/, src/)
import argparse
import gc
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pipeline"))
sys.path.insert(0, str(ROOT / "src"))
from analytics_cup import params as P  # noqa: E402
from analytics_cup.config import OUTPUT_DIR  # noqa: E402

OUT = OUTPUT_DIR
CC = OUT / "cache"
from analytics_cup.config import POSE_DERIVED_DIR as DER  # noqa: E402
TPKL, NPZ, LOG9 = CC / "step3v9_tmodel.pkl", CC / "step3v9_nodes.npz", OUT / "step3v9_run.log"
POSE = tuple(P.ORIENT_POSE_MATCHES.value)
FPS = P.TRACKING_FPS.value
Q, M = P.STEP3_V9_Q_NODES.value, P.STEP3_V9_M_DRAWS.value
SEED, BOOT = P.STEP3_V9_SEED.value, P.STEP3_V9_BOOT_B.value
AGRID = np.radians(np.arange(0.0, 180.0 + 1e-9, P.STEP3_V9_A_STEP_DEG.value))
OKEY = ["match_id", "event_id", "player_id"]
T0 = time.time()


def log(*a):
    s = f"[{time.time() - T0:7.1f}s] " + " ".join(str(x) for x in a)
    print(s, flush=True)
    with open(LOG9, "a", encoding="utf-8") as fh:
        fh.write(s + "\n")


def wrap(a):
    return (np.asarray(a, float) + np.pi) % (2 * np.pi) - np.pi


# ============================================================================================ T(a) from pose
def pose_rows(mid):
    """one row per (pass, level a in AGRID) in state a: T (s), crossing speed, odist at contact, pass id."""
    gt = pd.read_parquet(DER / f"orient_gt_{mid}.parquet", columns=["frame", "player_id", "torso_n", "spd", "odist"])
    gt = gt[np.isfinite(gt["torso_n"])]
    pc = pd.read_parquet(CC / "orient_passer_contact.parquet")
    pc = pc[pc["match_id"] == mid]
    ob = pd.read_parquet(CC / "orient_option_behind.parquet", columns=OKEY + ["is_receiver", "theta_pose"])
    ob = ob[(ob["match_id"] == mid) & ob["is_receiver"].astype(bool)]
    ps = pd.read_parquet(CC / "step1c_passes.parquet", columns=["match_id", "event_id", "frame_start"])
    ps = ps[ps["match_id"] == mid]
    for d_ in (pc, ob, ps):
        d_["event_id"] = d_["event_id"].astype(str)
    a = pc.merge(ob[["event_id", "theta_pose"]], on="event_id").merge(ps[["event_id", "frame_start"]], on="event_id")
    a = a[np.isfinite(a["face_pose_n"]) & np.isfinite(a["theta_pose"])]
    a["psi"] = wrap(a["face_pose_n"] + a["theta_pose"])  # direction passer -> receiver (theta = wrap(dir - face))
    g = {k: v.sort_values("frame") for k, v in gt.groupby("player_id")}
    rows, cov = [], []
    for r in a.itertuples(index=False):
        s = g.get(r.passer_id)
        if s is None:
            continue
        f0 = min(int(r.frame_start), int(r.frame))
        w = s[(s["frame"] >= f0) & (s["frame"] <= r.frame)]
        if not len(w) or w["frame"].iloc[-1] != r.frame:  # need the pose torso at contact
            continue
        fr, rel = w["frame"].to_numpy(), np.abs(wrap(r.psi - w["torso_n"].to_numpy()))
        spd, od = w["spd"].to_numpy(float), float(w["odist"].iloc[-1])
        cov.append({"match_id": mid, "event_id": r.event_id, "win_frames": r.frame - f0 + 1, "pose_frames": len(w)})
        for ia, lev in enumerate(AGRID):
            idx = np.flatnonzero(rel >= lev - 1e-12)
            if not len(idx):
                continue  # never at >= a: not in state a
            j = idx[-1]
            rows.append((mid, r.event_id, ia, (r.frame - fr[j]) / FPS, spd[j], od))
    R = pd.DataFrame(rows, columns=["match_id", "event_id", "ia", "T", "spd", "odist"])
    log(f"pose rows {mid}: passes {R['event_id'].nunique()} of {len(a)} with pose at contact; rows {len(R)}")
    return R, pd.DataFrame(cov)


class TModel:
    """empirical T | (level, speed bin); k = 0 is M0 (pooled, no angle)."""

    def __init__(self, D, k):
        self.k = k
        self.edges = np.quantile(D["spd"], np.linspace(0, 1, k + 1)[1:-1]) if k > 1 else np.array([])
        sb = np.searchsorted(self.edges, D["spd"].to_numpy(float), side="right")
        ia, T = D["ia"].to_numpy(), D["T"].to_numpy(float)
        self.pool = np.sort(T)
        self.lev = {}
        for i in range(len(AGRID)):
            m = ia == i
            if k == 0:
                continue
            allm = np.sort(T[m])
            for b in range(max(k, 1)):
                x = np.sort(T[m & (sb == b)]) if k > 1 else allm
                self.lev[(i, b)] = x if len(x) else allm
        top = [i for i in range(len(AGRID)) if (ia == i).any()]
        self.imax = max(top) if top else 0
        self.n_empty = sum(1 for kk, v in self.lev.items() if not len(v))

    def sample(self, i, b):
        if self.k == 0:
            return self.pool
        i = min(i, self.imax)
        while i > 0 and not len(self.lev[(i, b)]):  # empty cell (beyond the reached angles): nearest lower level
            i -= 1
        return self.lev[(i, b)]

    def bin(self, s):
        return np.searchsorted(self.edges, np.asarray(s, float), side="right") if self.k > 1 else np.zeros(np.size(s), int)

    def quant(self, a, s, u):
        """quantiles u of T at angles a (rad, array) and speeds s; linear between grid levels (vectorised table)."""
        u = np.asarray(u, float)
        key = tuple(np.round(u, 12))
        if getattr(self, "_qt_key", None) != key:
            nb = max(self.k, 1)
            self._qt = np.array([[np.quantile(self.sample(i, b), u) for b in range(nb)] for i in range(len(AGRID))])
            self._qt_key = key
        a = np.clip(np.asarray(a, float), 0, np.pi)
        x = a / np.radians(P.STEP3_V9_A_STEP_DEG.value)
        i0 = np.minimum(np.floor(x).astype(int), len(AGRID) - 1)
        i1 = np.minimum(i0 + 1, len(AGRID) - 1)
        w = (x - i0)[:, None]
        b = self.bin(s) if self.k > 1 else np.zeros(len(a), int)
        return (1 - w) * self._qt[i0, b] + w * self._qt[i1, b]


def crps_rows(model, D):
    """CRPS of the empirical predictive sample vs observed T, and randomised PIT."""
    rng = np.random.default_rng(SEED)
    b = model.bin(D["spd"].to_numpy(float))
    cr, pit = np.empty(len(D)), np.empty(len(D))
    ia, y = D["ia"].to_numpy(), D["T"].to_numpy(float)
    memo = {}
    for j in range(len(D)):
        key = (ia[j], b[j])
        if key not in memo:
            x = model.sample(*key)
            n = len(x)
            memo[key] = (x, np.cumsum(x), (2 * np.arange(1, n + 1) - n - 1) @ x * 2 / n ** 2)
        x, cs, half = memo[key]
        n = len(x)
        k = np.searchsorted(x, y[j], side="right")
        e_abs = (y[j] * k - cs[k - 1] if k else 0.0) + ((cs[-1] - (cs[k - 1] if k else 0.0)) - y[j] * (n - k))
        cr[j] = e_abs / n - 0.5 * half
        lo = np.searchsorted(x, y[j], side="left")
        pit[j] = (lo + rng.uniform() * (k - lo)) / n
    return cr, pit


def stage_learn(_a):
    parts = [pose_rows(m) for m in POSE]
    D = pd.concat([p[0] for p in parts], ignore_index=True)
    pd.concat([p[1] for p in parts]).describe().to_csv(OUT / "step3v9_learn_coverage.csv")
    D.to_parquet(CC / "step3v9_pose_rows.parquet", index=False)
    cands = [0, 1] + [k for k in P.STEP3_V9_SPEED_BINS.value if k > 1]
    sc, keep = [], {}
    for te in POSE:
        tr = D[D["match_id"] != te]
        Dt = D[D["match_id"] == te]
        for k in cands:
            cr, pit = crps_rows(TModel(tr, k), Dt)
            keep[(te, k)] = (cr, pit)
            sc.append({"test": te, "model": "M0" if k == 0 else f"M{k}", "k": k, "rows": len(Dt), "crps": cr.mean()})
    S = pd.DataFrame(sc)
    pooled = S.groupby("k").apply(lambda g: np.average(g["crps"], weights=g["rows"]), include_groups=False)
    kbest = int(pooled.idxmin())
    S["pooled_crps"] = S["k"].map(pooled)
    S["chosen"] = S["k"] == kbest
    S.to_csv(OUT / "step3v9_learn_select.csv", index=False)
    log("LOMO CRPS:\n" + S.to_string(index=False), f"\nchosen k = {kbest}")
    val = []
    rng = np.random.default_rng(SEED)
    for te in POSE:
        Dt = D[D["match_id"] == te].reset_index(drop=True)
        g = keep[(te, 0)][0] - keep[(te, kbest)][0]  # > 0: chosen better than M0
        pid = pd.factorize(Dt["event_id"])[0]
        sg, nr = np.bincount(pid, g), np.bincount(pid)
        bs = []
        for _ in range(BOOT):
            ix = rng.integers(0, len(sg), len(sg))
            bs.append(sg[ix].sum() / nr[ix].sum())
        pit = keep[(te, kbest)][1]
        val.append({"test": te, "crps_gain_vs_M0": g.mean(), "lo": np.quantile(bs, 0.025), "hi": np.quantile(bs, 0.975),
                    **{f"cover{int(c * 100)}": float(np.mean(np.abs(pit - 0.5) <= c / 2)) for c in (0.5, 0.8, 0.9)},
                    "n_pass": len(sg), "rows": len(Dt)})
        for lo_, hi_ in ((0, 45), (45, 90), (90, 135), (135, 181)):
            m = (np.degrees(AGRID[Dt["ia"]]) >= lo_) & (np.degrees(AGRID[Dt["ia"]]) < hi_)
            val.append({"test": te, "band_deg": f"{lo_}-{min(hi_, 180)}", "median_T": float(np.median(Dt["T"][m])),
                        "share_T0": float(np.mean(Dt["T"][m] == 0)), "rows": int(m.sum())})
    V = pd.DataFrame(val)
    V.to_csv(OUT / "step3v9_learn_validation.csv", index=False)
    log("validation:\n" + V.to_string(index=False))
    press_cut = {te: float(D.loc[D["match_id"] != te].groupby("event_id")["odist"].first().median()) for te in POSE}
    press_cut["all"] = float(D.groupby(["match_id", "event_id"])["odist"].first().median())
    mods = {"k": kbest, "final": TModel(D, kbest), "press": TModel(D[D["odist"] <= press_cut["all"]], kbest),
            "lomo": {te: TModel(D[D["match_id"] != te], kbest) for te in POSE}, "press_cut": press_cut}
    with open(TPKL, "wb") as fh:
        pickle.dump(mods, fh)
    u = (np.arange(Q) + 0.5) / Q
    curve = [{"a_deg": a_, **{f"q{uu:.2f}": v for uu, v in zip(u, mods["final"].quant(np.radians([a_]), [np.median(D["spd"])], u)[0])}}
             for a_ in range(0, 181, 15)]
    pd.DataFrame(curve).to_csv(OUT / "step3v9_learn_curve.csv", index=False)
    log("T(a) quantile nodes at the median crossing speed (final model):\n" + pd.DataFrame(curve).round(3).to_string(index=False))


# ============================================================================================ delay nodes per option
def option_table():
    op = pd.read_parquet(CC / "step5v5_option_outputs.parquet", columns=OKEY + ["x", "y"])
    pc = pd.read_parquet(CC / "orient_passer_contact.parquet")
    for d_ in (op, pc):
        d_["event_id"] = d_["event_id"].astype(str)
    return op.merge(pc, on=["match_id", "event_id"], how="left")


def nodes_for(op, tm, centre, spread, rng, m_draws=M, q=Q):
    """(n_opt, q) delay nodes; NaN facing / spread / x -> 0 (STEP3_V9_NO_ORIENT)."""
    n = len(op)
    psi = np.arctan2(op["y"].to_numpy(float) - op["passer_y"].to_numpy(float),
                     op["x"].to_numpy(float) - op["passer_x"].to_numpy(float))
    c = op[centre].to_numpy(float)
    spd = op["spd"].to_numpy(float)
    u = (np.arange(q) + 0.5) / q
    ok = np.isfinite(psi) & np.isfinite(c) & np.isfinite(spd)
    if spread:
        w, k1, k2 = (op[f"sp_{x}"].to_numpy(float) for x in ("w", "k1", "k2"))
        ok &= np.isfinite(w) & np.isfinite(k1) & np.isfinite(k2)
    out = np.zeros((n, q), np.float32)
    idx = np.flatnonzero(ok)
    for s in range(0, len(idx), 2000):
        ii = idx[s:s + 2000]
        if spread:
            comp = rng.uniform(size=(len(ii), m_draws)) < w[ii, None]
            kap = np.where(comp, k1[ii, None], k2[ii, None])
            e = rng.vonmises(0.0, np.maximum(kap, 1e-8))
            a = np.abs(wrap(psi[ii, None] - (c[ii, None] + e)))
        else:
            a = np.abs(wrap(psi[ii] - c[ii]))[:, None]
        md = a.shape[1]
        Tq = tm.quant(a.ravel(), np.repeat(spd[ii], md), u).reshape(len(ii), md * q)
        out[ii] = np.quantile(Tq, u, axis=1).T
    return out, int((~ok).sum())


def stage_nodes(a):
    with open(TPKL, "rb") as fh:
        mods = pickle.load(fh)
    op = option_table()
    if a.mids:
        op = op[op["match_id"].isin([int(x) for x in a.mids.split(",")])].reset_index(drop=True)
    rng = np.random.default_rng(SEED)
    res = {"match_id": op["match_id"].to_numpy(), "event_id": op["event_id"].to_numpy().astype(str),
           "player_id": op["player_id"].to_numpy()}
    t1 = time.time()
    for var, tm, cen, spr in (("main", mods["final"], "face_n", True), ("point", mods["final"], "face_n", False),
                              ("press", mods["press"], "face_n", True)):
        res[var], nbad = nodes_for(op, tm, cen, spr, rng)
        log(f"nodes {var}: options {len(op)}, fallback delta=0 {nbad}; {time.time() - t1:.0f}s")
    for var, cen, spr in (("pose_est", "pred_lomo", True), ("pose_true", "face_pose_n", False)):
        arr = np.zeros((len(op), Q), np.float32)
        for mid in POSE:
            m = (op["match_id"] == mid).to_numpy()
            if m.any():
                arr[m], nbad = nodes_for(op[m].reset_index(drop=True), mods["lomo"][mid], cen, spr, rng)
                log(f"nodes {var} {mid}: options {m.sum()}, fallback {nbad}")
        res[var] = arr
    np.savez_compressed(NPZ if not a.mids else CC / "step3v9_nodes_pretest.npz", **res)
    log(f"nodes saved; mean delay (s) by variant:", {k: float(np.mean(v)) for k, v in res.items() if k in
                                                     ("main", "point", "press", "pose_est", "pose_true")})


def load_nodes(path=NPZ):
    z = np.load(path, allow_pickle=True)
    keys = pd.DataFrame({"match_id": z["match_id"], "event_id": z["event_id"].astype(str), "player_id": z["player_id"]})
    return keys, {k: z[k] for k in z.files if k not in ("match_id", "event_id", "player_id")}


def map_nodes(frame, keys, arrs, var):
    """per-row nodes aligned to `frame` (KEY + player_id); missing -> 0 (counted)."""
    f = frame[OKEY].copy()
    f["event_id"] = f["event_id"].astype(str)
    j = f.merge(keys.reset_index(), on=OKEY, how="left")["index"].to_numpy()
    miss = ~np.isfinite(j)
    out = np.zeros((len(f), Q), np.float32)
    out[~miss] = arrs[var][j[~miss].astype(int)]
    return out, int(miss.sum())


# ============================================================================================ physics with delay
_qc = None


def lazy_v7():
    global _qc
    if _qc is None:
        import step3v7_quickcheck as qc  # noqa: E402  (v7 patches: layer_icpt, factor bounds)
        _qc = qc
        for m_ in (qc.v7.v2, qc.v3, qc.v4):
            m_.LOG = LOG9
        qc.v4.SIM4_ORIG_V9 = qc.v4.simulate4
        qc.v4.simulate4 = simulate9
    return _qc


def _sim_delay(par, R, ballp, play, mu, dly, chunk, tail_sigmas, dt, want_team):
    """v4.simulate4 (prediction mode) with every player's arrival clock advanced by dly (per row)."""
    v4 = _qc.v4
    EPS, f32 = v4.EPS, np.float32
    n = len(R["opt"])
    tr, vmax, sig_ = f32(par["t_react"]), f32(par["v_max"]), par["sigma"]
    beta = f32(np.pi / (np.sqrt(3.0) * sig_))
    la, kd = par["lambda_att"], par["kappa_def"]
    k = ballp["k_decel"]
    c_apex = f32(ballp["apex_c"])
    team = play["mode"] == "team"
    if team:
        (zf, wf), (zh, wh) = play["feet"], play["head"]
        ha, hd = f32(par["h_att"]), f32(par["h_def"])
    else:
        zq, wq = play["all"]
    dtf = f32(dt)
    out = (np.zeros(n), np.zeros(n))
    for s in range(0, n, chunk):
        sl = slice(s, min(s + chunk, n))
        px, py = R["g_x"][sl], R["g_y"][sl]
        qx = px + R["g_vx"][sl] * tr
        qy = py + R["g_vy"][sl] * tr
        att = R["g_att"][sl]
        lam = (np.where(att, la, la * kd) * R["g_ok"][sl]).astype(f32)
        T = R["T"][sl]
        lofted = R["traj"][sl] == 1
        Dx, Dy = R["tx"][sl], R["ty"][sl]
        b0x, b0y = R["bx"][sl], R["by"][sl]
        dx, dy = Dx - b0x, Dy - b0y
        dl = dly[sl].astype(f32)
        tauD = tr + np.hypot(Dx - qx[:, 0], Dy - qy[:, 0]) / vmax
        t_end = float(np.max(np.maximum(T, tauD + tail_sigmas * sig_)))
        n_steps = int(np.ceil(t_end / dt))
        if k > 1e-6:
            den = (1 - np.exp(-k * T)).astype(f32)
        m_ = len(px)
        S = np.ones(m_, f32)
        A = np.zeros(m_, f32)
        mus = mu[sl].astype(f32)
        pr, pt = np.zeros(m_, f32), np.zeros(m_, f32)
        Tm = np.maximum(T, f32(EPS))
        any_lofted = bool(lofted.any())
        ones = np.ones(m_, f32)
        for st in range(n_steps):
            t = f32((st + 0.5) * dt)
            if k > 1e-6:
                fg = np.where(t < T, (1 - f32(np.exp(-k * t))) / np.maximum(den, f32(EPS)), f32(1))
            else:
                fg = np.minimum(t / Tm, f32(1))
            frac = np.where(lofted, np.minimum(t / Tm, f32(1)), fg)
            cx, cy = b0x + frac * dx, b0y + frac * dy
            if any_lofted:
                z = np.where(lofted & (t < T), f32(4) * c_apex * t * np.maximum(T - t, f32(0)), f32(0))
                if team:
                    sf = np.interp(z, zf, wf).astype(f32)
                    sh = np.interp(z, zh, wh).astype(f32)
                    w = (1 - ha) * sf + ha * sh
                    wm = np.where(att, w[:, None], ((1 - hd) * sf + hd * sh)[:, None])
                else:
                    w = np.interp(z, zq, wq).astype(f32)
                    wm = w[:, None]
            else:
                w = ones
                wm = w[:, None]
            dist = np.hypot(cx[:, None] - qx, cy[:, None] - qy)
            tau = tr + dist / vmax
            with np.errstate(over="ignore"):
                a = f32(1) / (f32(1) + np.exp(beta * (tau - (t + dl[:, None]))))  # v9: clock advanced by the delay
            hz = lam * a * wm
            H = hz.sum(1)
            hr = hz[:, 0]
            ar = a[:, 0] * w
            e = np.exp(-H * (dtf / 2))
            mm = np.exp(-mus * (A + ar * (dtf / 2)))
            pr += S * mm * hr * dtf * e
            if want_team:
                pt += S * mm * (hz * att).sum(1) * dtf * e
            S = S * np.exp(-H * dtf)
            A = A + ar * dtf
        mm = S * np.exp(-mus * A)
        den2 = np.maximum(H + mus * ar, f32(EPS))
        out[0][sl] = pr + mm * hr / den2
        if want_team:
            out[1][sl] = pt + mm * (hz * att).sum(1) / den2
    return out


def simulate9(par, R, ballp, play, mu=None, chunk=P.V2_CHUNK.value, tail_sigmas=P.V2_TAIL_SIGMAS.value, dt=None,
              want_team=True):
    v4 = _qc.v4
    dt = v4.DT if dt is None else dt
    nodes = R.get("dly_nodes")
    if nodes is None and CUR["nodes"] is not None:  # predict4 path (opt_chunk = len(frame): R['opt'] = frame row)
        ix = CUR["off"] + R["opt"]  # chunk offset (frame has a 0..n-1 index) + position in the chunk
        assert int(np.max(ix)) < len(CUR["nodes"]), "R['opt'] outside the current frame"
        nodes = CUR["nodes"][ix]
        CUR["calls"] += 1
    if nodes is None or not np.any(nodes):  # delta = 0: C7 exactly (original function)
        return v4.SIM4_ORIG_V9(par, R, ballp, play, mu=mu, chunk=chunk, tail_sigmas=tail_sigmas, dt=dt,
                               want_team=want_team)
    assert mu is not None, "v9 delay implemented for the prediction mode (C7 logit channel) only"
    acc0, acc1 = np.zeros(len(R["opt"])), np.zeros(len(R["opt"]))
    for qq in range(nodes.shape[1]):
        o0, o1 = _sim_delay(par, R, ballp, play, mu, nodes[:, qq], chunk, tail_sigmas, dt, want_team)
        acc0 += o0
        acc1 += o1
    return acc0 / nodes.shape[1], acc1 / nodes.shape[1]


CUR = {"nodes": None, "calls": 0, "off": 0}


def _wrap_predict_chunk():
    """track the frame offset of each predict4 chunk (v4._predict4 receives frame.iloc[s:s + opt_chunk])."""
    v4 = _qc.v4
    if getattr(v4._predict4, "_v9", False):
        return
    orig = v4._predict4

    def chunk(o, *aa, **kk):
        CUR["off"] = int(o.index[0]) if len(o) else 0
        return orig(o, *aa, **kk)
    chunk._v9 = True
    v4._predict4 = chunk


def opt_predict(r, frame, ctx, theta, platt, row_nodes):
    """option P exactly as step3v4 fit_job4 preds['o_te']: v4.predict4 (= v6 predict6) then Platt on p_raw; the
    delay nodes enter through CUR (one chunk so that R['opt'] is the frame row)."""
    v4, v3 = _qc.v4, _qc.v3
    dest = v4.dest_of_fit(r, ctx)
    _wrap_predict_chunk()
    frame = frame.reset_index(drop=True)
    CUR["nodes"], CUR["calls"] = row_nodes, 0
    try:  # default opt_chunk (as fit_job4): identical chunking, so delta 0 reproduces the file bit for bit
        pr = v4.predict4(frame, dest, r["par"], theta, r["spec"], ctx, r["pim"])
    finally:
        CUR["nodes"] = None
    return v3.platt_apply(pr["p_raw"].to_numpy(), platt)


def set_nodes(ft, row_nodes):
    """row_nodes: (len(frame), Q) aligned to the fitter's frame; R['opt'] = position in the frame."""
    ft.R["dly_nodes"] = None if row_nodes is None else row_nodes[ft.R["opt"]]


# ============================================================================================ fold / checks
def setup():
    qc = lazy_v7()
    o, ex, ctx, folds = qc.dg.setup_all()
    qc.v6.V6F = qc.v7.add_icpt_column(qc.v6.V6F)
    ctx["v6F"] = qc.v6.V6F
    log(f"setup: passes {len(ex)}, options {len(o)}, folds {folds}")
    return o, ex, ctx, folds


def load_slim():
    with open(CC / "step3v8_v7slim.pkl", "rb") as fh:
        return pickle.load(fh)


def layer_p(ft, ch, th):
    qc = _qc
    ell = qc.dg.ell_of(ft, ch, th)
    return qc.sig(ft.L.eta(ell, th[ft.k:], getattr(ch, "dynF", None))[0])


def opt_fitter(r, osub, ctx):
    v4, v3, v6 = _qc.v4, _qc.v3, _qc.v6
    dest = v4.dest_of_fit(r, ctx)
    pio = v3.traj_prior_apply(r["pim"], osub)
    ftO = v6.Fitter6(osub, dest(osub), ctx["PA"], ctx["ballp"], ctx["play"], r["spec"], ctx["scal"], pio, tag="opts")
    ftO.PA_ = ctx["PA"]
    return ftO


def stage_checks(a):
    rows = []
    fits = load_slim()
    o, ex, ctx, folds = setup()
    v4 = _qc.v4
    r = fits[("C", "full", "all")]
    keys, arrs = load_nodes(CC / "step3v9_nodes_pretest.npz")
    mid = int(keys["match_id"].iloc[0])
    e1 = ex[ex["match_id"] == mid].reset_index(drop=True).copy()
    ft, _ = _qc.dg.make_fitter(r, e1, ctx, "v9 check")
    ft.PA_ = ctx["PA"]
    par0, th0 = dict(r["par"]), np.asarray(r["theta"], float)
    n = len(ft.R["opt"])
    nodes, miss = map_nodes(e1, keys, arrs, "main")
    rows.append({"check": f"match {mid}: executed passes without nodes (fallback 0)", "value": miss, "n": len(e1)})
    p_or = v4.SIM4_ORIG_V9(par0, ft.R, ctx["ballp"], ft.play, mu=np.zeros(n), want_team=False)[0]
    ft.R["dly_nodes"] = np.zeros((n, Q), np.float32) + np.float32(1e-30)  # forces the delay code path at ~0
    p_d0 = simulate9(par0, ft.R, ctx["ballp"], ft.play, mu=np.zeros(n), want_team=False)[0]
    rows.append({"check": "delay code path at delta~0 vs v4.simulate4, max |dP_row|", "value": float(np.abs(p_or - p_d0).max())})
    # synthetic: a constant delay d equals shifting t_react by -d for every player (identity of the form)
    ft.R["dly_nodes"] = np.full((n, 1), 0.3, np.float32)
    p_d = simulate9(par0, ft.R, ctx["ballp"], ft.play, mu=np.zeros(n), want_team=False)[0]
    rows.append({"check": "mean P_row: C7 vs constant delay 0.3 s (direction: lower for receiver-far rows)",
                 "value": float(p_or.mean()), "value2": float(p_d.mean())})
    set_nodes(ft, nodes)
    t1 = time.time()
    ch = ft.chunks(par0)
    th, fv = ft.fit_mu(ch, th0)
    rows.append({"check": f"timing: one likelihood eval with Q={Q} nodes (sim + inner fit), match {mid}",
                 "value": time.time() - t1, "n": len(e1), "rows": n})
    p_main = layer_p(ft, ch, th)
    set_nodes(ft, None)
    t1 = time.time()
    ch0 = ft.chunks(par0)
    th0f, _ = ft.fit_mu(ch0, th0)
    rows.append({"check": "timing: same, C7 (delta 0)", "value": time.time() - t1})
    p_c7 = layer_p(ft, ch0, th0f)
    rows.append({"check": "executed P, this match (in-sample inner fit): mean |P_turn - P_C7|, max",
                 "value": float(np.mean(np.abs(p_main - p_c7))), "value2": float(np.max(np.abs(p_main - p_c7)))})
    # (M, Q) convergence on executed passes of this match: 4M draws, 2Q nodes
    with open(TPKL, "rb") as fh:
        mods = pickle.load(fh)
    op = option_table()
    op = op[op["match_id"] == mid].reset_index(drop=True)
    rng = np.random.default_rng(SEED + 1)
    for mm, qq in ((M, Q), (4 * M, 2 * Q)):
        nd, _ = nodes_for(op, mods["final"], "face_n", True, rng, m_draws=mm, q=qq)
        kk = op[OKEY].assign(event_id=op["event_id"].astype(str))
        j = e1[OKEY].assign(event_id=e1["event_id"].astype(str)).merge(kk.reset_index(), on=OKEY, how="left")["index"]
        nd_e = np.zeros((len(e1), qq), np.float32)
        okj = j.notna().to_numpy()
        nd_e[okj] = nd[j[okj].astype(int)]
        ft.R["dly_nodes"] = nd_e[ft.R["opt"]]
        pr = simulate9(par0, ft.R, ctx["ballp"], ft.play, mu=np.zeros(n), want_team=False)[0]
        rows.append({"check": f"physics P_row with M={mm}, Q={qq}: mean", "value": float(pr.mean()),
                     "mean_delay": float(nd_e.mean())})
        if mm == M:
            pr_ref = pr
        else:
            rows.append({"check": f"(M,Q)=({M},{Q}) vs ({4 * M},{2 * Q}): mean |dP_row|, max (includes MC noise)",
                         "value": float(np.abs(pr - pr_ref).mean()), "value2": float(np.abs(pr - pr_ref).max())})
    T = pd.DataFrame(rows)
    T.to_csv(OUT / "step3v9_checks.csv", index=False)
    log("\n" + T.to_string())


def stage_fold(a):
    fits = load_slim()
    o, ex, ctx, folds = setup()
    f = a.fold
    r = fits[("C", "cv5", f)]
    assert r["spec"]["v6"]["name"] == "C7", r["spec"]["v6"]
    keys, arrs = load_nodes(CC / "step3v9_nodes_pretest.npz" if a.smoke else NPZ)
    sfx = "_smoke" if a.smoke else ""
    if a.smoke:  # code smoke test on the pretest matches only (numbers not reported)
        ex = ex[ex["match_id"].isin(keys["match_id"].unique())].reset_index(drop=True)
        f = int(ex.loc[ex["match_id"] == POSE[0], "fold"].iloc[0])
        r = fits[("C", "cv5", f)]
    par0, th_rec = dict(r["par"]), np.asarray(r["theta"], float)
    variants = ["c7"] + [v for v in a.variants.split(",") if v]
    assert "no_refit" not in variants or variants.index("no_refit") > variants.index("main"), "no_refit needs main first"
    ch_main = None
    ft, _ = _qc.dg.make_fitter(r, ex, ctx, f"v9 fold {f}")
    ft.PA_ = ctx["PA"]
    te = (ex["fold"] == f).to_numpy()
    res = ex[_qc.KEY + ["player_id", "fold", "succ", "match_id"]].copy()
    res = res.loc[:, ~res.columns.duplicated()]
    state = {"fold": f, "theta": {}, "train_nll": {}}
    for var in variants:
        t1 = time.time()
        if var == "c7":
            set_nodes(ft, None)
        elif var != "no_refit":
            nd, miss = map_nodes(ex, keys, arrs, var)
            log(f"fold {f} {var}: executed passes without nodes (delta 0) {miss}")
            set_nodes(ft, nd)
        ch = ch_main if var == "no_refit" else ft.chunks(par0)  # no_refit: same physics as main
        if var == "main":
            ch_main = ch
        if var == "no_refit":
            th = th_rec
            fv = np.nan
        else:
            ft.wts = (~te).astype(float)
            th, fv = ft.fit_mu(ch, th_rec)
            ft.wts = np.ones(len(ex))
        li = ft.nll(th, ch, per_pass=True)[0]
        res[f"li_{var}"], res[f"p_{var}"] = li, layer_p(ft, ch, th)
        pl = r["platt"]["p_raw"] if var == "no_refit" else _qc.v3.platt_fit(res[f"p_{var}"].to_numpy()[~te],
                                                                         ex["succ"].to_numpy()[~te])
        state.setdefault("platt", {})[var] = pl
        res[f"pcal_{var}"] = _qc.v3.platt_apply(res[f"p_{var}"].to_numpy(), pl)
        if var == "c7":
            res["pcal_c7rec"] = _qc.v3.platt_apply(layer_p(ft, ch, th_rec), r["platt"]["p_raw"])
        state["theta"][var], state["train_nll"][var] = list(map(float, th)), float(fv)
        log(f"fold {f} {var}: train nll {fv:.6f}; OOF logloss {-li[te].mean():.5f}; {time.time() - t1:.0f}s")
    res.to_parquet(CC / f"step3v9_fold{f}{sfx}.parquet", index=False)
    del ft
    gc.collect()
    # options: ONE frame with all held-out matches, in o's order (= fit_job4 o_te), so the predict4 chunks are identical
    tmid = np.sort(ex.loc[te, "match_id"].unique())
    osub = o[o["match_id"].isin(tmid)].reset_index(drop=True).copy()
    tab = osub[_qc.KEY + ["player_id"]].copy()
    tab["fold"] = f
    vv = [v for v in variants if v in ("c7", "main")]  # options feed step 5 (main) and the C7 check; sensitivities
    for var in vv:                                       # of criterion 1 are executed-pass only (v9.0 2)
        t1 = time.time()
        nd = None if var == "c7" else map_nodes(osub, keys, arrs, "main" if var == "no_refit" else var)[0]
        tv = "main" if var.startswith("pose") else var
        thv = th_rec if var == "no_refit" else np.asarray(state["theta"][tv])
        tab[f"p_{var}"] = opt_predict(r, osub, ctx, thv, state["platt"][tv], nd)
        if var == "c7":  # reproduction check: recorded fold theta and Platt, delta 0
            tab["p_c7rec"] = opt_predict(r, osub, ctx, th_rec, r["platt"]["p_raw"], None)
        log(f"fold {f} options {var}: {len(osub)} options of {list(tmid)}; {time.time() - t1:.0f}s")
    for mid in [m for m in tmid if m in POSE and "main" in state["theta"]]:  # criterion 2: pose match frame only (its own C7 for the comparison)
        pm = (osub["match_id"] == mid).to_numpy()
        osp = osub[pm].reset_index(drop=True)
        tab.loc[pm, "p_c7_pf"] = opt_predict(r, osp, ctx, np.asarray(state["theta"]["c7"]), state["platt"]["c7"], None)
        for var in ("pose_est", "pose_true"):
            t1 = time.time()
            tab.loc[pm, f"p_{var}"] = opt_predict(r, osp, ctx, np.asarray(state["theta"]["main"]), state["platt"]["main"],
                                                  map_nodes(osp, keys, arrs, var)[0])
            log(f"fold {f} options {var} match {mid}: {len(osp)}; {time.time() - t1:.0f}s")
    rows = [tab]
    pd.concat(rows, ignore_index=True).to_parquet(CC / f"step3v9_opts{f}{sfx}.parquet", index=False)
    with open(CC / f"step3v9_state{f}{sfx}.json", "w") as fh:
        json.dump(state, fh, default=lambda x: np.asarray(x).tolist())
    log(f"stage fold {f} done")


def stage_repro(a):
    """check: recorded fold theta + Platt, delta 0 -> step3v7_option_psuccess p on ALL options of the given matches."""
    fits = load_slim()
    o, ex, ctx, folds = setup()
    ps = pd.read_parquet(CC / "step3v7_option_psuccess.parquet", columns=OKEY + ["p"])
    ps["event_id"] = ps["event_id"].astype(str)
    rows = []
    for f in sorted({int(ex.loc[ex["match_id"] == int(m), "fold"].iloc[0]) for m in a.mids.split(",")}):
        r = fits[("C", "cv5", f)]
        tmid = np.sort(ex.loc[ex["fold"] == f, "match_id"].unique())
        osub = o[o["match_id"].isin(tmid)].reset_index(drop=True).copy()
        t1 = time.time()
        p = opt_predict(r, osub, ctx, np.asarray(r["theta"], float), r["platt"]["p_raw"], None)
        k = osub[OKEY].assign(event_id=osub["event_id"].astype(str)).merge(ps, on=OKEY, how="left")
        d = np.abs(p - k["p"].to_numpy(float))
        rows.append({"check": f"options C7 reproduction (recorded theta + Platt, delta 0), fold {f} = all options of "
                              f"matches {list(tmid)}: max |dp|", "value": float(np.nanmax(d)), "value2": float(np.nanmean(d)),
                     "n": len(osub), "n_missing_in_file": int(k["p"].isna().sum()), "secs": time.time() - t1})
        log(rows[-1])
        if a.delay_path:
            nd = np.zeros((len(osub), Q), np.float32) + np.float32(1e-30)  # delay code path at ~0
            p2 = opt_predict(r, osub, ctx, np.asarray(r["theta"], float), r["platt"]["p_raw"], nd)
            rows.append({"check": f"same through the delay code path (delta~0), fold {f}: max |dp| vs file",
                         "value": float(np.nanmax(np.abs(p2 - k["p"].to_numpy(float)))), "n": len(osub),
                         "sim_calls_with_nodes": CUR["calls"], "secs": time.time() - t1})
            log(rows[-1])
    T = pd.DataFrame(rows)
    old = pd.read_csv(OUT / "step3v9_checks.csv") if (OUT / "step3v9_checks.csv").exists() else pd.DataFrame()
    pd.concat([old[~old["check"].isin(T["check"])] if len(old) else old, T],
              ignore_index=True).to_csv(OUT / "step3v9_checks.csv", index=False)
    log("\n" + T.to_string())


# ============================================================================================ summary
def auc(y, p):
    from scipy.stats import rankdata
    r_ = rankdata(p)
    n1 = y.sum()
    return (r_[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1))


def ece(p, y, nb=10):
    q = np.quantile(p, np.linspace(0, 1, nb + 1))
    b = np.clip(np.searchsorted(q, p, side="right") - 1, 0, nb - 1)
    return sum(abs(p[b == i].mean() - y[b == i].mean()) * (b == i).mean() for i in range(nb) if (b == i).any())


def stage_summary(_a):
    folds = sorted(int(p.stem[-1]) for p in CC.glob("step3v9_fold?.parquet"))
    T = pd.concat([pd.read_parquet(CC / f"step3v9_fold{f}.parquet").query("fold == @f") for f in folds], ignore_index=True)
    O = pd.concat([pd.read_parquet(CC / f"step3v9_opts{f}.parquet") for f in folds], ignore_index=True)
    O["event_id"] = O["event_id"].astype(str)
    y, mids = T["succ"].to_numpy(float), T["match_id"].to_numpy()
    um = np.unique(mids)
    rng = np.random.default_rng(SEED)
    idx_of = {m: np.flatnonzero(mids == m) for m in um}
    draws = [np.concatenate([idx_of[m] for m in rng.choice(um, len(um))]) for _ in range(BOOT)]
    snap = pd.read_parquet(CC / "step3v7_pass_diag.parquet", columns=_qc_key() + ["player_id", "C_p_cal"])
    snap["event_id"] = snap["event_id"].astype(str)
    T["event_id"] = T["event_id"].astype(str)
    Tm = T.merge(snap, on=_qc_key() + ["player_id"], how="left")
    ll = lambda p_: -(y * np.log(np.clip(p_, 1e-12, 1 - 1e-12)) + (1 - y) * np.log(np.clip(1 - p_, 1e-12, 1)))  # noqa: E731
    rows = [{"check": "C7 reproduction, executed: max |pcal_c7rec - v7 C_p_cal| (recorded theta + Platt)",
             "value": float(np.nanmax(np.abs(Tm["pcal_c7rec"] - Tm["C_p_cal"])))},
            {"check": "C7 in-fold refit vs v7 file: |OOF logloss(pcal_c7) - logloss(C_p_cal)|",
             "value": abs(float(ll(T["pcal_c7"].to_numpy(float)).mean()) - float(ll(Tm["C_p_cal"].to_numpy(float)).mean()))}]
    ps = pd.read_parquet(CC / "step3v7_option_psuccess.parquet", columns=_qc_key() + ["player_id", "p"])
    ps["event_id"] = ps["event_id"].astype(str)
    Oc = O.merge(ps, on=_qc_key() + ["player_id"], how="left")
    for c_ in ("p_c7rec", "p_c7"):
        rows.append({"check": f"C7 reproduction on options: max / mean |{c_} - step3v7 p|",
                     "value": float(np.nanmax(np.abs(Oc[c_] - Oc["p"]))), "value2": float(np.nanmean(np.abs(Oc[c_] - Oc["p"])))})
    crit = []
    for var in [c[5:] for c in T.columns if c.startswith("pcal_") and c not in ("pcal_c7", "pcal_c7rec")]:
        pv, pc = T[f"pcal_{var}"].to_numpy(float), T["pcal_c7"].to_numpy(float)  # the published p = layer + Platt
        dl = ll(pv) - ll(pc)
        st = {"dlogloss": lambda ix: dl[ix].mean(), "dAUC": lambda ix: auc(y[ix], pv[ix]) - auc(y[ix], pc[ix]),
              "dECE": lambda ix: ece(pv[ix], y[ix]) - ece(pc[ix], y[ix])}
        e = {}
        for nm, fn in st.items():
            bs = np.array([fn(d) for d in draws])
            e[nm] = (fn(np.arange(len(y))), np.quantile(bs, 0.025), np.quantile(bs, 0.975))
        ok = e["dlogloss"][1] <= 0 and e["dAUC"][2] >= 0 and e["dECE"][1] <= 0
        crit.append({"variant": var, **{f"{k}{s}": v[i] for k, v in e.items() for i, s in enumerate(("", "_lo", "_hi"))},
                     "auc_c7": auc(y, pc), "auc": auc(y, pv), "ece_c7": ece(pc, y), "ece": ece(pv, y),
                     "criterion1_pass": ok if var == "main" else np.nan})
    C1 = pd.DataFrame(crit)
    C1.to_csv(OUT / "step3v9_crit1.csv", index=False)
    # criterion (2): pose matches
    pcx = pd.read_parquet(CC / "orient_passer_contact.parquet", columns=["match_id", "event_id", "face_pose_n"])
    pcx["event_id"] = pcx["event_id"].astype(str)
    Pm = O[O["match_id"].isin(POSE)].merge(pcx, on=["match_id", "event_id"], how="left") if "p_pose_est" in O else O.iloc[:0]
    Pm = Pm[Pm["p_pose_est"].notna() & np.isfinite(Pm["face_pose_n"])].copy() if len(Pm) else Pm  # pose facing at contact
    c2 = {}
    if len(Pm):
        de, dt_ = np.abs(Pm["p_pose_est"] - Pm["p_pose_true"]).to_numpy(), np.abs(Pm["p_pose_true"] - Pm["p_c7_pf"]).to_numpy()
        ev = Pm["event_id"].to_numpy()
        ue = np.unique(ev)
        ix_of = pd.Series(np.arange(len(ev))).groupby(ev).apply(np.array).to_dict()
        bs = []
        for _ in range(BOOT):
            ii = np.concatenate([ix_of[u] for u in rng.choice(ue, len(ue))])
            bs.append(np.median(de[ii]) - np.median(dt_[ii]))
        from scipy.stats import spearmanr
        am = Pm.groupby("event_id").apply(lambda g: g["p_pose_est"].to_numpy().argmax() != g["p_pose_true"].to_numpy().argmax(),
                                          include_groups=False)
        c2 = {"n_options": len(Pm), "med_abs_est_minus_pose": np.median(de), "p90_abs_est_minus_pose": np.quantile(de, 0.9),
              "med_abs_turn_effect_pose": np.median(dt_), "p90_abs_turn_effect_pose": np.quantile(dt_, 0.9),
              "diff_medians": np.median(de) - np.median(dt_), "lo": np.quantile(bs, 0.025), "hi": np.quantile(bs, 0.975),
              "spearman_effects": spearmanr(Pm["p_pose_est"] - Pm["p_c7_pf"], Pm["p_pose_true"] - Pm["p_c7_pf"])[0],
              "share_argmax_differs": float(am.mean()), "orientation_dominates": bool(np.median(de) >= np.median(dt_))}
    pd.DataFrame([c2]).to_csv(OUT / "step3v9_crit2.csv", index=False)
    pd.DataFrame(rows).to_csv(OUT / "step3v9_summary_checks.csv", index=False)
    keep = _qc_key() + ["player_id", "fold"] + [c for c in O.columns if c.startswith("p_")]
    O[keep].rename(columns={"p_main": P.STEP5_V9_P_COL.value}).to_parquet(CC / "step3v9_option_p.parquet", index=False)
    log("checks:\n" + pd.DataFrame(rows).to_string(), "\ncriterion 1:\n" + C1.round(5).to_string(),
        "\ncriterion 2:\n" + pd.Series(c2).to_string())


def _qc_key():
    return ["match_id", "event_id"]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["learn", "nodes", "checks", "fold", "summary", "repro"], required=True)
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--mids", default="")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--delay-path", action="store_true")
    ap.add_argument("--variants", default="main,press,point,no_refit")
    a = ap.parse_args()
    if a.stage in ("checks", "fold", "repro"):
        lazy_v7()
    if a.stage == "summary":
        lazy_v7()
    {"learn": stage_learn, "nodes": stage_nodes, "checks": stage_checks, "fold": stage_fold,
     "summary": stage_summary, "repro": stage_repro}[a.stage](a)
