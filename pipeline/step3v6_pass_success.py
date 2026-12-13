"""Step 3 v6: v5 model C (eps OFF) + an option-level log-odds layer INSIDE the likelihood, fitted jointly with the
physics (profiled inner block, analytic gradient). v1-v5 scripts and outputs are untouched; v5 / v4 are imported and
re-pointed exactly the way v5 re-points v4 (factor_names, factor_bounds, predict4, spec_of, Fitter4 monkeypatched).

Spec (outputs/step3v6_READY.md; decision basis outputs/step3v5_nested.md)
  C6 (main)  eta = T(u, pi) * logit p_agg + b1 u + b2 u^2 + b3 pi + x . beta + beta_p K_press(h)
             T = exp(a0 + a1 u + a2 u^2 + a3 pi), u = standardised log distance, pi = lofted prior of the fit
             x = def_n_goalside_rec, def_n_goalside_passer, ball_z_pre, passer_v_along (replaces D_th_v)
             K_press(h) = sum_opp exp(-d^2 / (2 h^2)), d = opponent - passer distance at the contact; h LEARNED
  C6x        C6 + C_tau_best_def, C_time_margin (current physics, at the expected destination), opp_min_d_dest,
             lane kernel sum_opp exp(-s^2 / (2 w^2)) (s = distance to the ball->receiver segment, projection inside),
             w LEARNED
  WHERE the layer acts: on the AGGREGATED option logit (p_agg = q expectation of the v5 node P'). Reasons: (1) every
  v6 feature is an option- (or pass-) level quantity, constant over an option's destination nodes; (2) the nested
  test that selected these groups (step3v5_nested.md) fitted y ~ T(l, pi) z + f with z = the v5 OPTION logit, so
  this is the validated form; (3) per-node application would make T act inside the q expectation, a different model
  that was never tested. The v5 node-level factors (theta_C) stay per node as in v5 and are re-profiled jointly.
  kept from v5  eps OFF, credible receptions, 5-fold grouped CV (cold folds), in-fold Platt, sandwich CIs, fit trace,
                AT_BOUND / NOT_IDENTIFIED, diagnostics, stage-2 power mean (here on top of C6), v4 report
  A / B / Cmax  REUSED from outputs/cache/step3v5_fits.pkl (same data, same folds, same specs; checked by n_train)
Stages
  --stage features  build outputs/cache/step3v6_features.parquet (static per-option features; also built on demand)
  --stage fit       fits (resumable: outputs/cache/step3v6_fits.pkl) + report
  --debug-matches N --debug-dir D  smoke test on the first N matches (fits in D/step3v6_fits_debug.pkl)
Internally the C6 fits are stored under model key "C" (so the v4 / v5 report code runs unchanged); a guard refuses a
cache whose "C" records are not C6. C6x and the add-one models have their own keys ("C6x", "C6tm", ...).
"""
import _paths  # noqa: F401  (sys.path: pipeline/, pipeline/lib/, src/)
import argparse
import gc
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "pipeline"))
os.environ.setdefault("V5_USE_EPS", "0")  # v6 = v5 with eps OFF (inherited by the spawned workers)
from analytics_cup import params as P  # noqa: E402
from analytics_cup.config import OUTPUT_DIR  # noqa: E402
from analytics_cup.frames import V6OutPath  # noqa: E402
import step3v5_pass_success as v5  # noqa: E402  (runs the v5 re-pointing of v2 / v3 / v4)

v4, v2, v3 = v5.v4, v5.v2, v5.v3
assert not v5.USE_EPS, "v6 is defined with eps(T) OFF (set V5_USE_EPS=0)"
CACHE = v5.CACHE                       # v5 contact-frame caches: READ only
PLAIN_CACHE = OUTPUT_DIR / "cache"
LOG6 = OUTPUT_DIR / "step3v6_run.log"
for _m in (v2, v3, v4):
    _m.LOG = LOG6
v4.OUTPUT_DIR = v4.OUT = V6OutPath(str(OUTPUT_DIR))
v4.OUTC = V6OutPath(str(PLAIN_CACHE))
v4.DIAG_MD = v4.OUT / "step3v4_diagnostics.md"      # -> step3v6_diagnostics.md
v4.FITS_PKL = PLAIN_CACHE / "step3v6_fits.pkl"
v4.N_WORKERS = int(os.environ.get("STEP3V6_WORKERS", P.V6_N_WORKERS.value))
FEAT_PQ = PLAIN_CACHE / "step3v6_features.parquet"
V5_FITS = PLAIN_CACHE / "step3v5_fits.pkl"           # read only
V5_DIAG = PLAIN_CACHE / "step3v5_pass_diag.parquet"  # read only
KEY, FPS, CLIP = v4.KEY, v4.FPS, v4.CLIP
FLOOR = P.V4_P_LOGIT_FLOOR.value
log = v4.log
V6_MODELS = tuple(P.V6_GROUPS.value)  # C6, C6x, C6tm, C6land, C6lane
ABL = ("A", "B", "Cmax")

# ---- layer definition (names in theta order: temperature, offsets, linear, dynamic, kernels)
TEMP_NAMES = ["T_a0", "T_a1_u", "T_a2_u2", "T_a3_pi"]
OFF_NAMES = ["off_u", "off_u2", "off_pi"]
ORDER = ["shape", "exec", "tm", "land", "lane"]
LIN = {"shape": ["def_n_goalside_rec", "def_n_goalside_passer"],
       "exec": ["ball_z_pre"] + (["passer_v_along"] if P.V6_USE_TH_V.value else []),
       "land": ["opp_min_d_dest"]}
DYN = {"tm": ["C_tau_best_def", "C_time_margin"]}
KERN = {"exec": [("press_kernel", "log_h_press", "dp")], "lane": [("lane_kernel", "log_w_lane", "dl")]}
STATIC = ["def_n_goalside_rec", "def_n_goalside_passer", "ball_z_pre", "passer_v_along"]
SPEC6 = {}   # learned centres / scales, filled by the fit stage, carried in every spec to the workers
V6F = None   # static feature table (DataFrame indexed by oidx); set in the main process and in fit_job6


def lin_cols(groups):
    return [c for g in ORDER if g in groups for c in LIN.get(g, [])]


def dyn_cols(groups):
    return [c for g in ORDER if g in groups for c in DYN.get(g, [])]


def kernels(groups):
    return [k for g in ORDER if g in groups for k in KERN.get(g, [])]


def layer_names(groups, offset):
    assert "temp" in groups
    return (TEMP_NAMES + (OFF_NAMES if offset else []) + lin_cols(groups) + dyn_cols(groups)
            + [n for kc, kh, _ in kernels(groups) for n in (kc, kh)])


def layer_start(names):
    return np.array([np.log(P.V6_KERNEL_H_START.value) if nm.startswith("log_") else 0.0 for nm in names])


def sig(z):
    return 1 / (1 + np.exp(-np.clip(z, -30, 30)))


# ============================================================================================ static features
def build_static(o, PA, passes, anchor=None):
    """Per-option features at the contact frame (attacking frame already: no attack_sign). Definitions follow
    archive/step3v5_resdiag.py (checked): GK = deepest opponent (max x), goal-side = outfield opponent with larger x
    than the option receiver / the passer. Kernel inputs: opponent-passer distances (dp_*) and, for opponents whose
    projection falls inside the ball->receiver segment, the perpendicular distance (dl_*; NaN otherwise). anchor
    (x, y per row) replaces the receiver position in the receiver-point features (aim options)."""
    pi_, col = o["pidx"].to_numpy(), o["col"].to_numpy()
    n = len(o)
    r = np.arange(n)
    X, Y = PA["x"][pi_].astype(float), PA["y"][pi_].astype(float)
    VX, VY = np.nan_to_num(PA["vx"][pi_].astype(float)), np.nan_to_num(PA["vy"][pi_].astype(float))
    valid, att, isp = PA["valid"][pi_], PA["is_attacker"][pi_], PA["is_passer"][pi_]
    opp = valid & ~att
    rx, ry = (X[r, col], Y[r, col]) if anchor is None else (np.asarray(anchor[0], float), np.asarray(anchor[1], float))
    kp = np.argmax(isp, 1)
    has_p = isp.any(1)
    px, py = np.where(has_p, X[r, kp], np.nan), np.where(has_p, Y[r, kp], np.nan)
    pvx, pvy = np.where(has_p, VX[r, kp], np.nan), np.where(has_p, VY[r, kp], np.nan)
    gk = np.argmax(np.where(opp, X, -np.inf), 1)
    outf = opp.copy()
    outf[r, gk] = False
    F = pd.DataFrame({"oidx": o["oidx"].to_numpy(), "match_id": o["match_id"].to_numpy(),
                      "event_id": o["event_id"].to_numpy(), "player_id": o["player_id"].to_numpy()})
    F["def_n_goalside_rec"] = (outf & (X > rx[:, None])).sum(1).astype(float)
    F["def_n_goalside_passer"] = np.where(has_p, (outf & (X > px[:, None])).sum(1), np.nan)
    ax, ay = o["bx"].to_numpy(float), o["by"].to_numpy(float)  # pass origin = ball at the contact
    lx, ly = rx - ax, ry - ay
    Ln = np.sqrt(np.maximum(lx ** 2 + ly ** 2, np.finfo(float).tiny))
    ux, uy = lx / Ln, ly / Ln
    F["passer_v_along"] = pvx * ux + pvy * uy
    F["passer_speed_chk"] = np.hypot(pvx, pvy)
    F["th_v_chk"] = np.abs(np.angle(np.exp(1j * (np.arctan2(ly, lx) - np.arctan2(pvy, pvx)))))  # as block D th_v
    t = ((X - ax[:, None]) * ux[:, None] + (Y - ay[:, None]) * uy[:, None]) / Ln[:, None]
    s = np.abs((X - ax[:, None]) * uy[:, None] - (Y - ay[:, None]) * ux[:, None])
    dp = np.where(opp, np.hypot(X - px[:, None], Y - py[:, None]), np.nan)
    dl = np.where(opp & (t >= 0) & (t <= 1), s, np.nan)
    K = X.shape[1]
    F = pd.concat([F, pd.DataFrame(dp.astype(np.float32), columns=[f"dp_{j:02d}" for j in range(K)]),
                   pd.DataFrame(dl.astype(np.float32), columns=[f"dl_{j:02d}" for j in range(K)])], axis=1)
    bz = passes[KEY + ["ball_z_pre", "ball_z", "frame"]].copy()
    bz["event_id"] = bz["event_id"].astype(F["event_id"].dtype)
    F = F.merge(bz, on=KEY, how="left", validate="many_to_one")
    assert len(F) == n
    return F


def check_static(F, o):
    """Logged checks: ball_z_pre is the contact frame - 1 (step1c_decision_dataset.py: fpre = f - 1, same period),
    th_v reproduces block D's D_th_v on the executed options, passer_v_along = speed * cos(th_v)."""
    log("ball_z_pre CHECK: step1c_decision_dataset.py sets ball_z_pre = ta.ball[f - 1, 2] (f = contact frame, NaN "
        "across a period change); the contact-frame ball_z is NOT used by v6 (only logged here). NaN share "
        f"{F['ball_z_pre'].isna().mean():.4f}; corr(ball_z_pre, ball_z) {F[['ball_z_pre', 'ball_z']].corr().iloc[0, 1]:.3f}")
    chk = F["passer_speed_chk"] * np.cos(F["th_v_chk"]) - F["passer_v_along"]
    log(f"passer_v_along CHECK: max |speed cos(th_v) - v_along| {np.nanmax(np.abs(chk)):.2e}; NaN share "
        f"{F['passer_v_along'].isna().mean():.4f}")
    if V5_DIAG.exists():
        d = pd.read_parquet(V5_DIAG, columns=KEY + ["player_id", "D_th_v"])
        d["event_id"] = d["event_id"].astype(F["event_id"].dtype)
        m = F.merge(d, on=KEY + ["player_id"])
        if len(m):
            e = np.abs(m["th_v_chk"] - m["D_th_v"])
            log(f"D_th_v CHECK on {len(m)} executed options: median |th_v(v6) - D_th_v(v5 block D)| {np.nanmedian(e):.2e}, "
                f"share > 0.01 rad {(e > 0.01).mean():.4f}; share of passers with speed < 0.5 m/s (angle ill-defined): "
                f"{(m['passer_speed_chk'] < 0.5).mean():.3f} (table only)")
    for c in STATIC:
        log(f"  feature {c}: NaN {F[c].isna().mean():.4f}, mean {F[c].mean():.3f}, sd {F[c].std():.3f}")
    for pref in ["dp", "dl"]:
        D = F[[c for c in F.columns if c.startswith(pref + "_")]].to_numpy(float)
        log(f"  kernel input {pref}: opponents per option {np.isfinite(D).sum(1).mean():.2f}, "
            f"mean count within 2 m {(D < 2).sum(1).mean():.3f} (cf. the v5 count proxy)")


def load_or_build_features(o, PA, path):
    need = o[["oidx", "match_id", "event_id", "player_id"]]
    if path.exists():
        F = pd.read_parquet(path)
        F["event_id"] = F["event_id"].astype(need["event_id"].dtype)
        chk = need.merge(F[["oidx", "match_id", "event_id", "player_id"]], on="oidx", how="left", suffixes=("", "_f"))
        ok = (chk["player_id"] == chk["player_id_f"]).all() and (chk["event_id"] == chk["event_id_f"]).all()
        if ok:
            log(f"v6 features loaded from {path} ({len(F)} options)")
            return F.set_index("oidx")
        log(f"v6 features in {path} do not match the options: rebuilding")
    t0 = time.time()
    passes = pd.read_parquet(CACHE / "step1_passes.parquet", columns=KEY + ["ball_z_pre", "ball_z", "frame"])
    F = build_static(o, PA, passes)
    check_static(F, o)
    F.to_parquet(path, index=False)
    log(f"v6 features built in {time.time() - t0:.0f}s -> {path}")
    return F.set_index("oidx")


# ============================================================================================ option layer
def exp_dest(opt, traj, tx, ty, w, pi, n):
    """pi-mixed q expectation of the destination per option (inside nodes, the weights of the fit)."""
    c = np.where(traj == 1, pi[opt], 1 - pi[opt]) * w
    sw = np.bincount(opt, c, minlength=n)
    ok = sw > 0
    Dx = np.where(ok, np.bincount(opt, c * tx, minlength=n) / np.maximum(sw, 1e-300), np.nan)
    Dy = np.where(ok, np.bincount(opt, c * ty, minlength=n) / np.maximum(sw, 1e-300), np.nan)
    return Dx, Dy


def exp_dest_frame(frame, dest, pi, trajs, chunk=6000):
    n = len(frame)
    Dx, Dy = np.full(n, np.nan), np.full(n, np.nan)
    codes = [1 if t == "lofted" else 0 for t in trajs]
    for s in range(0, n, chunk):
        nd = dest(frame.iloc[s:s + chunk])
        m = np.isin(nd["traj"], codes)
        k = min(chunk, n - s)
        Dx[s:s + k], Dy[s:s + k] = exp_dest(nd["opt"][m], nd["traj"][m], nd["tx"][m].astype(float),
                                            nd["ty"][m].astype(float), nd["w"][m], pi[s:s + k], k)
    return Dx, Dy


def tm_raw(PA, pidx, col, Dx, Dy, par):
    """Spearman arrival times at the expected destination (v4 _predict4 formula): best defender, time margin."""
    tr, vm = par["t_react"], par["v_max"]
    X, Y = PA["x"][pidx], PA["y"][pidx]
    VX, VY = np.nan_to_num(PA["vx"][pidx]), np.nan_to_num(PA["vy"][pidx])
    tau = tr + np.hypot(Dx[:, None] - (X + VX * tr), Dy[:, None] - (Y + VY * tr)) / vm
    opp = PA["valid"][pidx] & ~PA["is_attacker"][pidx]
    tbd = np.where(opp, tau, np.inf).min(1)
    tbd = np.where(np.isfinite(tbd), tbd, np.nan)
    return np.column_stack([tbd, tbd - tau[np.arange(len(col)), col]])


def min_opp_dist(PA, pidx, Dx, Dy):
    X, Y = PA["x"][pidx], PA["y"][pidx]
    opp = PA["valid"][pidx] & ~PA["is_attacker"][pidx]
    d = np.where(opp, np.hypot(Dx[:, None] - X, Dy[:, None] - Y), np.inf).min(1)
    return np.where(np.isfinite(d), d, np.nan)


class OptLayer:
    """Option-level design of one frame of options (training or prediction) for the v6 layer."""

    def __init__(self, frame, spec, PA, pi, Dx, Dy):
        v = spec["v6"]
        self.v, self.groups, self.PA = v, v["groups"], PA
        n = len(frame)
        S = V6F.loc[frame["oidx"].to_numpy()]
        u = (frame["log_dist"].to_numpy(float) - v["u_mean"]) / v["u_sd"]
        self.u, self.pi = u, np.asarray(pi, float)
        self.Bt = np.column_stack([np.ones(n), u, u * u, self.pi])
        self.Bo = np.column_stack([u, u * u, self.pi]) if v["offset"] else np.zeros((n, 0))
        cols = []
        for c in lin_cols(self.groups):
            x = min_opp_dist(PA, frame["pidx"].to_numpy(), Dx, Dy) if c == "opp_min_d_dest" else S[c].to_numpy(float)
            cols.append(np.nan_to_num(x - v["centre"][c]))  # NaN -> centre (mean imputation)
        self.F = np.column_stack(cols) if cols else np.zeros((n, 0))
        self.dyn = dyn_cols(self.groups)
        self.pidx, self.col, self.Dx, self.Dy = frame["pidx"].to_numpy(), frame["col"].to_numpy(), Dx, Dy
        self.K = []
        for _, _, pref in kernels(self.groups):
            D = S[[c for c in S.columns if c.startswith(pref + "_")]].to_numpy(float)
            fin = np.isfinite(D)
            self.K.append((fin, np.where(fin, D, 0.0) ** 2))
        self.names = layer_names(self.groups, v["offset"])

    def dyn_F(self, par):
        if not self.dyn:
            return None
        T = tm_raw(self.PA, self.pidx, self.col, self.Dx, self.Dy, par)
        return np.nan_to_num(T - np.array([self.v["centre"][c] for c in self.dyn]))

    def eta(self, ell, th, dynF, jac=False):
        i = 0
        T = np.exp(np.clip(self.Bt @ th[:4], -30, 30))
        i = 4
        eta = T * ell
        J = [(T * ell)[:, None] * self.Bt] if jac else None
        for M in ([self.Bo, self.F] + ([dynF] if self.dyn else [])):
            k = M.shape[1]
            if k:
                eta = eta + M @ th[i:i + k]
                if jac:
                    J.append(M)
            i += k
        for fin, D2 in self.K:
            b, lh = th[i], th[i + 1]
            h2 = np.exp(2 * lh)
            E = np.where(fin, np.exp(-D2 / (2 * h2)), 0.0)
            Kv = E.sum(1)
            eta = eta + b * Kv
            if jac:
                J += [Kv[:, None], (b * (E * D2).sum(1) / h2)[:, None]]
            i += 2
        assert i == len(th), (i, len(th))
        return eta, T, (np.hstack(J) if jac else None)


def option_p(L, pa, th6, dynF):
    pac = np.clip(pa, FLOOR, 1 - FLOOR)
    eta, T, _ = L.eta(np.log(pac / (1 - pac)), np.asarray(th6, float), dynF)
    return sig(eta), T


# ============================================================================================ v4 / v5 patches
_factor_names5, _factor_bounds5, _predict5, _spec_of4 = v5.factor_names5, v5.factor_bounds5, v5.predict5, v5._spec_of


def is_v6(spec):
    return bool(spec.get("v6"))


def factor_names6(cols, spec):
    base = _factor_names5(cols, spec)
    return base + layer_names(spec["v6"]["groups"], spec["v6"]["offset"]) if is_v6(spec) else base


def factor_bounds6(names):
    out = []
    for nm, b in zip(names, _factor_bounds5(names)):
        if nm in TEMP_NAMES:
            b = P.V6_TEMP_BOUNDS.value
        elif nm.startswith("log_h_") or nm.startswith("log_w_"):
            b = P.V6_LOGH_BOUNDS.value
        elif nm in OFF_NAMES or nm in STATIC or nm in ("opp_min_d_dest", "C_tau_best_def", "C_time_margin",
                                                        "press_kernel", "lane_kernel"):
            b = P.V6_BETA_BOUNDS.value
        out.append(tuple(b))
    return out


def spec_of6(model, play=None, agg=None, channel=None):
    name = "C6" if model == "C" else model
    if name in V6_MODELS:
        s = _spec_of4("C", play, agg, channel)
        return {**s, "v6": {**SPEC6, "groups": tuple(P.V6_GROUPS.value[name]), "name": name}}
    return _spec_of4(model, play, agg, channel)


def predict6(frame, dest, par, theta, spec, ctx, pim, opt_chunk=6000, dt=v4.DT):
    res = _predict5(frame, dest, par, theta, spec, ctx, pim, opt_chunk, dt)
    if not is_v6(spec):
        return res
    pi = res["pi_lofted"].to_numpy()
    Dx, Dy = exp_dest_frame(frame, dest, pi, spec["trajs"], opt_chunk)
    L = OptLayer(frame, spec, ctx["PA"], pi, Dx, Dy)
    k = 1 + len(v3.factors_for(spec["factors"], v4.CLOSING))
    th6 = np.asarray(theta, float)[k:]
    dynF = L.dyn_F(par)
    for c in v4.VARIANTS_Q:
        if c in res:
            p, T = option_p(L, res[c].to_numpy(), th6, dynF)
            res[c.replace("_raw", "_v5layer_raw") if c != "p_raw" else "p_v5layer_raw"] = res[c].to_numpy()
            res[c] = p
            if c == "p_raw":
                res["v6_T"] = T
    res["v6_exp_x"], res["v6_exp_y"] = Dx, Dy
    return res


class _Ch(np.ndarray):
    """Physical node P of one physics evaluation, carrying the physics-dependent option features (tm group)."""
    dynF = None


class Fitter6(v5.Fitter5):
    """v5 Fitter (eps off) + the v6 option layer in the profiled inner block."""

    def __init__(self, ex, dest_ex, PA, ballp, play, spec, scal, pi, wts=None, tag=""):
        super().__init__(ex, dest_ex, PA, ballp, play, spec, scal, pi, wts, tag)
        self.v6 = is_v6(spec) and self.logit
        self.fix = {}
        if self.v6:
            assert not self.eps
            R, n = self.R, len(ex)
            Dx, Dy = exp_dest(R["opt"], R["traj"], R["tx"].astype(float), R["ty"].astype(float), R["w"],
                              np.asarray(pi, float), n)
            self.L = OptLayer(ex, spec, PA, pi, Dx, Dy)
            self.k = self.X.shape[1]
            self.theta = np.r_[self.theta[:self.k], layer_start(self.L.names)]
            self.theta_default = self.theta.copy()
            assert len(self.mu_names) == len(self.theta), (self.mu_names, len(self.theta))

    def chunks(self, par):
        ch = super().chunks(par)
        if self.v6 and self.L.dyn:
            ch = np.asarray(ch).view(_Ch)
            ch.dynF = self.L.dyn_F(par)
        return ch

    def nll(self, theta, ch, per_pass=False):
        if not self.v6:
            return super().nll(theta, ch, per_pass)
        X, agg, y, wts, k = self.X, self.agg, self.y, self.wts, self.k
        chv = np.asarray(ch, float)
        Pp = sig(np.log(chv / (1 - chv)) + X @ theta[:k])
        pa, Ja = agg.p_and_jac(Pp, Pp * (1 - Pp), X)
        inside = (pa > FLOOR) & (pa < 1 - FLOOR)
        pac = np.clip(pa, FLOOR, 1 - FLOOR)
        eta, T, Jl = self.L.eta(np.log(pac / (1 - pac)), theta[k:], getattr(ch, "dynF", None), jac=True)
        J = np.hstack([(T * inside / (pac * (1 - pac)))[:, None] * Ja, Jl])
        p = sig(eta)
        pc = np.clip(p, CLIP, 1 - CLIP)
        li = y * np.log(pc) + (1 - y) * np.log(1 - pc)
        dli = (y / pc - (1 - y) / (1 - pc)) * ((p > CLIP) & (p < 1 - CLIP)) * p * (1 - p)
        gi = dli[:, None] * J
        if per_pass:
            return li, gi
        return -(wts * li).sum() / wts.sum(), -(wts[:, None] * gi).sum(0) / wts.sum()

    def fit_mu(self, ch, theta0):
        if not self.v6:
            return super().fit_mu(ch, theta0)
        from scipy.optimize import minimize
        bounds = factor_bounds6(self.mu_names)
        th0 = np.asarray(theta0, float).copy()
        if self.spec.get("channel") == "logit0":
            bounds[0], th0[0] = (0.0, 0.0), 0.0
        for i, val in self.fix.items():
            bounds[i], th0[i] = (val, val), val
        r = minimize(self.nll, th0, args=(ch,), jac=True, method="L-BFGS-B", bounds=bounds,
                     options={"maxiter": P.V6_INNER_MAXITER.value})
        self.last_inner = {"nit": int(r.nit), "success": bool(r.success), "message": str(r.message)}
        return r.x, r.fun


v4.factor_names, v4.factor_bounds, v4.predict4, v4.spec_of, v4.Fitter4 = (factor_names6, factor_bounds6, predict6,
                                                                          spec_of6, Fitter6)


def fit_job6(job):
    global V6F
    V6F = job[-1]["v6F"]
    r = v4.fit_job4(job)
    if is_v6(r["spec"]):
        log(f"v6 factor list [{r['model']} {r['label']} {r['fold']}]:",
            dict(zip(factor_names6(r["cols"], r["spec"]), np.round(r["theta"], 4).tolist())))
    return r


# ============================================================================================ setup
def setup6(only=None):
    """v5 setup without re-writing any v5 cache (the credible-reception file is only written if missing)."""
    rc_ok, cred_tab, thr = v5.credible_receptions()
    f = CACHE / "step2_receptions.parquet"
    if not (f.exists() and len(pd.read_parquet(f, columns=KEY)) == len(rc_ok)):
        rc_ok.to_parquet(f, index=False)
    cred_tab.to_csv(v4.OUT / "step3v6_credibility_filter.csv", index=False)
    p, o, ex, ctx, learned, btab = v4.setup4(only)
    learned["cred_threshold_ms"] = thr
    return p, o, ex, ctx, learned, btab


def learn_spec6(ex, ctx, learned):
    """Label-free location / scale constants (LEARNED) of the v6 layer on the executed passes."""
    ld = ex["log_dist"].to_numpy(float)
    out = {"u_mean": float(np.mean(ld)), "u_sd": float(np.std(ld)), "offset": bool(P.V6_TEMP_OFFSET.value),
           "centre": {}}
    S = V6F.loc[ex["oidx"].to_numpy()]
    for c in STATIC:
        out["centre"][c] = float(np.nanmean(S[c].to_numpy(float)))
    dq = v4.DestQFixed(learned["q_full"], learned["dir_noise_full"], ctx["ballp"], ["ground", "lofted"])
    pi = v3.traj_prior_apply(v3.traj_prior_fit(ex), ex)
    Dx, Dy = exp_dest_frame(ex, dq, pi, ["ground", "lofted"])
    pidx, col = ex["pidx"].to_numpy(), ex["col"].to_numpy()
    out["centre"]["opp_min_d_dest"] = float(np.nanmean(min_opp_dist(ctx["PA"], pidx, Dx, Dy)))
    T = tm_raw(ctx["PA"], pidx, col, Dx, Dy, P.V3_SCREEN_REF.value)
    out["centre"]["C_tau_best_def"], out["centre"]["C_time_margin"] = (float(np.nanmean(T[:, 0])),
                                                                       float(np.nanmean(T[:, 1])))
    return out


def write_constants(extra):
    path = v4.OUT / "step3v6_constants.csv"
    reg = pd.DataFrame(P.registry())
    if path.exists():
        old = pd.read_csv(path)
        reg = pd.concat([reg, old[~old["name"].isin(reg["name"])]], ignore_index=True)
    reg = reg[~reg["name"].isin([e["name"] for e in extra])]
    pd.concat([reg, pd.DataFrame(extra)], ignore_index=True).to_csv(path, index=False)
    log(f"constants -> {path}")


def spec6_rows():
    rows = [{"name": "V6_U_SCALE (fitted)", "tag": "LEARNED", "value": repr((SPEC6["u_mean"], SPEC6["u_sd"])),
             "why": "mean / sd of log dist, executed passes"}]
    rows += [{"name": f"V6_CENTRE {c} (fitted)", "tag": "LEARNED", "value": repr(v), "why": "mean over executed passes"
              + (" at V3_SCREEN_REF physics" if c in DYN["tm"] else "")} for c, v in SPEC6["centre"].items()]
    return rows


def load_v5_records():
    """Read the v5 cache ONCE, before the setup (lower peak memory: the pkl is ~276 MB), keeping only the A / B / Cmax
    fit records and the v5 power-mean OOF."""
    if not V5_FITS.exists():
        log("v5 fit cache missing: A / B / Cmax not reused")
        return {}
    with open(V5_FITS, "rb") as fh:
        f5 = pickle.load(fh)
    keep = {k: r for k, r in f5.items() if v4.is_fit_key(k) and k[0] in ABL}
    if "power_mean" in f5:
        keep["v5_pm_oof"] = f5["power_mean"]["oof"]
    del f5
    gc.collect()
    log(f"v5 records read: {len(keep)}")
    return keep


def reuse_v5(fits, f5, ex, folds):
    """Copy the v5 A / B / Cmax fit records (and the v5 power-mean OOF) when they match the v6 training sets."""
    need = [(m, "full", "all") for m in ABL] + [(m, "cv5", f) for m in ABL for f in folds]
    n_tr = {"all": len(ex), **{f: int((ex["fold"] != f).sum()) for f in folds}}
    for k in need:
        if k in fits or k not in f5:
            continue
        r = f5[k]
        same = r["n_train"] == n_tr[k[2]] and r["spec"] == _spec_of4(k[0])
        if same:
            fits[k] = r
        log(f"reuse v5 {k}: {'OK' if same else 'NOT reused (n_train / spec differ)'}")
    if "v5_pm_oof" in f5 and "v5_pm_oof" not in fits:
        fits["v5_pm_oof"] = f5["v5_pm_oof"]
    v4.save_fits(fits)


# ============================================================================================ fit stage
def fit_stage(args):
    global V6F
    t_start = time.time()
    log("==== step3v6 FIT start", vars(args), f"workers {v4.N_WORKERS}")
    only, feat_pq, debug = None, FEAT_PQ, bool(args.debug_matches)
    if debug:
        dbg = Path(args.debug_dir)
        dbg.mkdir(parents=True, exist_ok=True)
        v4.OUT = v4.OUTC = V6OutPath(str(dbg))
        v4.FITS_PKL, v4.DIAG_MD = dbg / "step3v6_fits_debug.pkl", dbg / "step3v6_diagnostics_debug.md"
        feat_pq = dbg / "step3v6_features_debug.parquet"
        only = np.sort(pd.read_parquet(CACHE / "step1_passes.parquet", columns=["match_id"])["match_id"].unique())[
            :args.debug_matches]
    f5 = {}
    if not debug and args.stage == "fit":
        have6 = v4.load_fits()
        if not all(k in have6 for k in [(m, "full", "all") for m in ABL]) or "v5_pm_oof" not in have6:
            f5 = load_v5_records()
        del have6
        gc.collect()
    models = ["C" if m.strip() == "C6" else m.strip() for m in args.models.split(",")]
    if "Cmax" in models:
        v3.setup(None)
        gc.collect()
    p, o, ex, ctx, learned, btab = setup6(only)
    V6F = load_or_build_features(o, ctx["PA"], feat_pq)
    if args.stage == "features":
        return
    ctx["v6F"] = V6F
    SPEC6.clear()
    SPEC6.update(learn_spec6(ex, ctx, learned))
    log("v6 learned layer constants", SPEC6)
    write_constants(spec6_rows())
    log(f"fit cache {v4.FITS_PKL}")
    fits = v4.load_fits()
    bad = [k for k, r in fits.items() if v4.is_fit_key(k) and (k[0] == "C" or k[0] in V6_MODELS)
           and r["spec"].get("v6", {}).get("name") != ("C6" if k[0] == "C" else k[0])]
    if bad:
        raise RuntimeError(f"{v4.FITS_PKL} holds records that are not the v6 model of their key: {bad[:3]}")
    p = p[KEY + ["frame_start", "frame_end", "player_targeted_id", "player_id"]].rename(columns={"player_id": "passer_id"})
    matches = np.sort(o["match_id"].unique())
    fold_of = v2.make_folds(matches, P.V2_N_FOLDS.value, P.V2_FOLD_SEED.value)
    ex["fold"] = ex["match_id"].map(fold_of)
    o["fold"] = o["match_id"].map(fold_of)
    folds = sorted(set(fold_of.values()))
    log(f"options {len(o)}, executed {len(ex)}, folds {np.bincount(ex['fold'])}; learned", learned)
    if f5:
        reuse_v5(fits, f5, ex, folds)
        del f5
        gc.collect()

    def rec(r):
        key = (r["model"], r["label"], r["fold"])
        fits[key] = r
        v4.save_fits(fits)
        log(*v4.fit_report_line(key, r))

    def test_m(f):
        return [m for m, g in fold_of.items() if g == f]
    jobs = []
    for model in models:
        spec = v4.spec_of(model)
        if (model, "full", "all") not in fits:
            jobs.append(v4.make_job4("full", model, "all", spec, ex, o, ctx, args.maxiter_full))
        for f in folds:
            if (model, "cv5", f) not in fits:
                jobs.append(v4.make_job4("cv5", model, f, spec, ex, o, ctx, args.maxiter_fold, test_m(f),
                                         with_opts=(model == "C")))
    log(f"fit jobs to run: {len(jobs)} ({models})")
    gc.collect()
    v3.run_pool(fit_job6, jobs, v4.N_WORKERS, rec)
    del jobs
    log(f"fits done {time.time() - t_start:.0f}s")
    if args.no_report:
        return
    have = [m for m in ["C"] + [m for m in V6_MODELS if m != "C6"] if all((m, l, f) in fits for l, f in
                                                                          [("full", "all")] + [("cv5", f) for f in folds])]
    if "C" not in have:
        log("C6 fits incomplete: report skipped")
        return
    for mdl in have:
        pr = pd.concat([fits[(mdl, "cv5", f)]["preds"]["ex_te"] for f in folds])
        assert pr.index.is_unique and len(pr) == len(ex)
        ex = ex.join(pr[["p_cal", "p_raw"] + (["v6_T"] if "v6_T" in pr else [])].add_prefix(f"{mdl}_"))
    full_abl = all((m, "full", "all") in fits for m in ABL) and all((m, "cv5", f) in fits for m in ABL for f in folds)
    if debug or not full_abl:
        log("report PARTIAL (" + ("debug" if debug else "A / B / Cmax missing: add them to --models or keep the v5 "
                                  "cache") + "): v4 report skipped; v6 tables only")
        report6(ex, fits, ctx, folds, have, partial=True)
        log(f"==== FIT done in {time.time() - t_start:.0f}s")
        return
    fC = fits[("C", "full", "all")]
    if "sandwich" not in fits:
        fits["sandwich"] = v4.sandwich4(ex, ctx, fC)
        v4.save_fits(fits)
    for mdl in ABL:
        pr = pd.concat([fits[(mdl, "cv5", f)]["preds"]["ex_te"] for f in folds])
        ex = ex.join(pr.add_prefix(f"{mdl}_"))
    ex = ex.join(pd.concat([fits[("C", "cv5", f)]["preds"]["ex_te"] for f in folds]).drop(
        columns=["p_cal", "p_raw", "v6_T"]).add_prefix("C_"))
    oof_opts = pd.concat([fits[("C", "cv5", f)]["preds"]["o_te"] for f in folds]).sort_index()
    if "full_pred" not in fits:
        dC = v4.dest_of_fit(fC, ctx)
        full_pred = v4.predict4(o, dC, fC["par"], fC["theta"], fC["spec"], ctx, fC["pim"])
        for c, ab in fC["platt"].items():
            full_pred[c.replace("_raw", "_cal")] = v3.platt_apply(full_pred[c].to_numpy(), ab)
        full_pred["p_second_ball"] = v4.second_ball_apply(fC["second_ball"], o, full_pred)
        fM = fits[("Cmax", "full", "all")]
        pm = v4.predict4(o, v4.DestLattice(), fM["par"], fM["theta"], fM["spec"], ctx, fM["pim"])
        full_pred["p_cmax_cal"] = v3.platt_apply(pm["p_raw"].to_numpy(), fM["platt"]["p_raw"])
        fits["full_pred"] = full_pred
        v4.save_fits(fits)
    full_pred = fits["full_pred"]
    if "numeric" not in fits:
        fits["numeric"] = v4.numeric_checks4(o, ex, ctx, fC)
        v4.save_fits(fits)
    exm = o["is_receiver"].to_numpy()
    tx, ty = full_pred["exp_x"].to_numpy(), full_pred["exp_y"].to_numpy()
    o["f_seg_opp"], o["f_n_opp_3m"], o["f_tgt_opp"] = v2.path_features(o, ctx["PA"], tx, ty)
    o["f_speed"] = np.hypot(o["vx"].fillna(0), o["vy"].fillna(0))
    feats = ["dist", "angle", "f_speed", "f_seg_opp", "f_n_opp_3m", "f_tgt_opp", "is_detected"]
    exf = o.loc[exm].reset_index(drop=True)
    ex["p_hgb"] = np.nan
    from sklearn.ensemble import HistGradientBoostingClassifier
    for f in folds:
        trm, tem = (exf["fold"] != f).to_numpy(), (exf["fold"] == f).to_numpy()
        mdl = HistGradientBoostingClassifier(**P.V2_HGB.value).fit(exf.loc[trm, feats].astype(float), exf.loc[trm, "succ"])
        ex.loc[tem, "p_hgb"] = mdl.predict_proba(exf.loc[tem, feats].astype(float))[:, 1]
    f4 = {k: r for k, r in fits.items() if not (v4.is_fit_key(k) and k[0] not in ("A", "B", "C", "Cmax"))}
    ex4 = ex.drop(columns=[c for c in ex.columns if any(c.startswith(m + "_") for m in V6_MODELS)])
    ex4 = ex4.rename(columns={"C_v6_T": "C_T_eff"})
    v4.report4(p, o, ex4, f4, oof_opts, full_pred, learned, ctx, args)
    report6(ex, fits, ctx, folds, have, partial=False)
    write_constants(spec6_rows())
    log(f"==== FIT done in {time.time() - t_start:.0f}s")


# ============================================================================================ v6 report
def _mets(p, y):
    from step3v5_leak_check import mets
    ok = np.isfinite(p)
    return mets(np.asarray(p)[ok], np.asarray(y)[ok])


def _boot(delta, mids, B=P.V6_BOOT_B.value, level=P.V6_CI_LEVEL.value, seed=P.V6_BOOT_SEED.value):
    ok = np.isfinite(delta)
    d, m = delta[ok], mids[ok]
    um, inv = np.unique(m, return_inverse=True)
    s, c = np.bincount(inv, d), np.bincount(inv).astype(float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(um), (B, len(um)))
    bs = s[idx].sum(1) / c[idx].sum(1)
    a = (1 - level) / 2
    return float(d.mean()), float(np.quantile(bs, a)), float(np.quantile(bs, 1 - a)), int(ok.sum())


def _ll(p, y):
    pc = np.clip(p, CLIP, 1 - CLIP)
    return -(y * np.log(pc) + (1 - y) * np.log(1 - pc))


def _node_P6(r, e, ctx, dest, tag):
    pi = v3.traj_prior_apply(r["pim"], e)
    ft = Fitter6(e, dest(e), ctx["PA"], ctx["ballp"], ctx["play"], r["spec"], ctx["scal"], pi, tag=tag)
    ch = ft.chunks(r["par"])
    th = np.asarray(r["theta"], float)
    Pr = sig(np.log(np.asarray(ch) / (1 - np.asarray(ch))) + ft.X @ th[:ft.k])
    R = ft.R
    out = dict(P=Pr, w=R["w"], key=R["opt"] * 2 + R["traj"].astype(np.int64), pi=pi, eps=np.zeros(len(e)), n=len(e),
               p_ref=ft.agg.p(Pr), L=ft.L, th6=th[ft.k:], dynF=getattr(ch, "dynF", None))
    del ft, ch
    return out


def power_mean6(ex, fits, ctx, folds):
    """v5 stage-2 power mean on top of C6: node P' of the fold's C6 fit aggregated by (sum w P'^tau)^(1/tau) per
    trajectory, then the fold's v6 option layer; tau LEARNED per fold, in-fold Platt; all else frozen."""
    from scipy.optimize import minimize_scalar
    oof, rows = np.full(len(ex), np.nan), []
    lo, hi = P.V6_PM_LOGTAU_BOUNDS.value
    for f in folds:
        r = fits[("C", "cv5", f)]
        dest = v4.dest_of_fit(r, ctx)
        tr_m = (ex["fold"] != f).to_numpy()
        tr, te = ex[tr_m].reset_index(drop=True), ex[~tr_m].reset_index(drop=True)
        nd = _node_P6(r, tr, ctx, dest, f"pm tr {f}")
        y = tr["succ"].to_numpy()
        chk = float(np.nanmax(np.abs(v5._pm_agg(nd, 1.0) - nd["p_ref"])))

        def pfun(nd_, tau):
            return np.clip(option_p(nd_["L"], v5._pm_agg(nd_, tau), nd_["th6"], nd_["dynF"])[0], CLIP, 1 - CLIP)

        def nll(a):
            return _ll(pfun(nd, np.exp(a)), y).mean()
        a = minimize_scalar(nll, bounds=(lo, hi), method="bounded").x
        tau = float(np.exp(a))
        ab = v3.platt_fit(pfun(nd, tau), y)
        del nd
        nte = _node_P6(r, te, ctx, dest, f"pm te {f}")
        oof[~tr_m] = v3.platt_apply(pfun(nte, tau), ab)
        del nte
        gc.collect()
        rows.append({"fold": f, "tau": tau, "log_tau": a, "at_bound": min(abs(a - lo), abs(a - hi)) < 1e-3,
                     "platt_a": ab[0], "platt_b": ab[1], "check_tau1_vs_agg_max_abs": chk})
        log(f"v6 power mean fold {f}: tau {tau:.3f}, |tau=1 - mean aggregation| {chk:.2e}")
    return oof, pd.DataFrame(rows)


def kernel_profile(r, ex, ctx, name):
    """Inner block re-profiled with the bandwidth fixed on a grid (physics fixed at the fit): global-minimum check."""
    dest = v4.dest_of_fit(r, ctx)
    ft = Fitter6(ex, dest(ex), ctx["PA"], ctx["ballp"], ctx["play"], r["spec"], ctx["scal"],
                 v3.traj_prior_apply(r["pim"], ex), tag=f"kprof {name}")
    ch = ft.chunks(r["par"])
    th = np.asarray(r["theta"], float)
    i = ft.mu_names.index(name)
    f0 = ft.nll(th, ch)[0]
    rows = [{"param": name, "h_m": float(np.exp(th[i])), "nll_mean": f0, "fitted": True}]
    for h in P.V6_KERNEL_PROFILE_GRID.value:
        ft.fix = {i: float(np.log(h))}
        t2 = th.copy()
        t2[i] = np.log(h)
        _, fv = ft.fit_mu(ch, t2)
        rows.append({"param": name, "h_m": h, "nll_mean": fv, "fitted": False})
    del ft, ch
    tab = pd.DataFrame(rows)
    tab["dnll_total_vs_fit"] = (tab["nll_mean"] - f0) * len(ex)
    log(f"kernel profile {name}:", tab.round(4).to_dict("records"))
    return tab


def factor_table6(fits, folds, have):
    from scipy.stats import norm
    z = norm.ppf(0.5 + P.V6_CI_LEVEL.value / 2)
    rows = []
    sw = fits.get("sandwich")
    for mdl in have:
        r = fits[(mdl, "full", "all")]
        names = factor_names6(r["cols"], r["spec"])
        th = np.asarray(r["theta"], float)
        cv = {c["param"]: c for c in r["curv"]}
        atb = set(v4.factor_at_bound(th, names))
        se_s = {}
        if mdl == "C" and sw is not None:
            V = np.asarray(sw["V_sandwich"])
            se_s = {nm: float(np.sqrt(max(V[j, j], 0))) for j, nm in enumerate(sw["names"]) if np.isfinite(V[j, j])}
        fold_th = np.array([np.asarray(fits[(mdl, "cv5", f)]["theta"], float) for f in folds])
        for j, nm in enumerate(names):
            se = se_s.get(nm, np.nan)
            rows.append({"model": "C6" if mdl == "C" else mdl, "param": nm, "est": th[j],
                         "se_sandwich_cluster": se, "ci_lo": th[j] - z * se, "ci_hi": th[j] + z * se,
                         "se_curvature": cv.get(nm, {}).get("se_fit_space", np.nan),
                         "fold_min": fold_th[:, j].min(), "fold_max": fold_th[:, j].max(),
                         "sign_flip_folds": bool((np.sign(fold_th[:, j]) != np.sign(th[j])).any() and th[j] != 0),
                         "AT_BOUND": nm in atb, "NOT_IDENTIFIED": cv.get(nm, {}).get("flag", "") != "",
                         "natural": (f"h = {np.exp(th[j]):.3f} m" if nm.startswith("log_") else "")})
    return pd.DataFrame(rows)


def efftemp6(fits, folds, have, ex):
    from scipy.stats import norm
    z = norm.ppf(0.5 + P.V6_CI_LEVEL.value / 2)
    sw = fits.get("sandwich")
    rows = []
    for mdl in have:
        for lab, fo in [("full", "all")] + [("cv5", f) for f in folds]:
            r = fits[(mdl, lab, fo)]
            v = r["spec"]["v6"]
            names = factor_names6(r["cols"], r["spec"])
            th = np.asarray(r["theta"], float)
            ia = [names.index(nm) for nm in TEMP_NAMES]
            Va = None
            if mdl == "C" and lab == "full" and sw is not None:
                jj = [sw["names"].index(nm) for nm in TEMP_NAMES]
                Va = np.asarray(sw["V_sandwich"])[np.ix_(jj, jj)]
            for d in P.V6_ET_DISTS.value:
                u = (np.log(d) - v["u_mean"]) / v["u_sd"]
                for pi in P.V6_ET_PI.value:
                    b = np.array([1, u, u * u, pi])
                    lt = float(b @ th[ia])
                    se = float(np.sqrt(max(b @ Va @ b, 0))) if Va is not None and np.isfinite(Va).all() else np.nan
                    rows.append({"model": "C6" if mdl == "C" else mdl, "fit": f"{lab} {fo}", "dist_m": d, "pi": pi,
                                 "T": np.exp(lt), "T_ci_lo": np.exp(lt - z * se), "T_ci_hi": np.exp(lt + z * se)})
    et = pd.DataFrame(rows)
    D = ex.assign(dband=pd.cut(ex["dist"], list(P.V6_SLICE_DIST.value), right=False))
    trows = []
    for mdl in have:
        c = f"{mdl}_v6_T"
        if c not in D:
            continue
        for (tr, db), g in D.groupby(["traj_obs", "dband"], observed=True):
            trows.append({"model": "C6" if mdl == "C" else mdl, "traj_obs": tr, "dband": str(db), "n": len(g),
                          "T_oof_mean": g[c].mean(), "T_oof_q10": g[c].quantile(.1), "T_oof_q90": g[c].quantile(.9)})
    return et, pd.DataFrame(trows)


def report6(ex, fits, ctx, folds, have, partial):
    out = v4.OUT
    y = ex["succ"].to_numpy(float)
    mids = ex["match_id"].to_numpy()
    # stage-2 power mean on top of C6
    if "power_mean6" not in fits:
        pm, tt = power_mean6(ex, fits, ctx, folds)
        fits["power_mean6"] = {"oof": pd.DataFrame({**{k: ex[k].to_numpy() for k in KEY + ["player_id"]},
                                                     "C6_pm_p_cal": pm}), "tau": tt}
        v4.save_fits(fits)
    fits["power_mean6"]["tau"].to_csv(out / "step3v6_power_mean_tau.csv", index=False)
    D = ex[KEY + ["player_id", "succ", "dist", "fold"] + [c for c in ex.columns if c.endswith("_p_cal")
                                                          and c.split("_")[0] in ["C"] + list(V6_MODELS)]].copy()
    D = D.merge(fits["power_mean6"]["oof"], on=KEY + ["player_id"], how="left")
    sl = ["traj_obs", "lofted_type", "tband", "one_touch", "is_header", "is_detected"]
    if V5_DIAG.exists():
        d5 = pd.read_parquet(V5_DIAG, columns=KEY + ["player_id", "C_p_cal"] + sl).rename(columns={"C_p_cal": "v5_C_p_cal"})
        d5["event_id"] = d5["event_id"].astype(D["event_id"].dtype)
        D = D.merge(d5, on=KEY + ["player_id"], how="left")
    if "v5_pm_oof" in fits:
        pm5 = fits["v5_pm_oof"].rename(columns={"C_pm_p_cal": "v5_pm_p_cal"})
        pm5["event_id"] = pm5["event_id"].astype(D["event_id"].dtype)
        D = D.merge(pm5, on=KEY + ["player_id"], how="left")
    D["dband"] = pd.cut(D["dist"], list(P.V6_SLICE_DIST.value), right=False).astype(str)
    models = [("v5 C (contact)", "v5_C_p_cal"), ("v5 C + power mean", "v5_pm_p_cal"), ("v6 C6", "C_p_cal"),
              ("v6 C6 + power mean", "C6_pm_p_cal")] + [(f"v6 {m}", f"{m}_p_cal") for m in V6_MODELS if m != "C6"]
    rows = []
    for by in ["all", "dband"] + sl:
        if by != "all" and by not in D:
            continue
        for lv, g in ([("all", D)] if by == "all" else list(D.groupby(by, observed=True))):
            if len(g) < 30:
                continue
            for name, col in models:
                if col in g and g[col].notna().any():
                    rows.append({"by": by, "level": lv, "model": name, **_mets(g[col].to_numpy(float),
                                                                               g["succ"].to_numpy(float))})
    vt = pd.DataFrame(rows)
    vt.to_csv(out / "step3v6_vs_v5.csv", index=False)
    # C6x / add-one models vs C6: OOF log-loss differences, match bootstrap, pre-registered rule V6_C6X_RULE
    base = _ll(D["C_p_cal"].to_numpy(float), D["succ"].to_numpy(float))
    crow = []
    for m in [m for m in V6_MODELS if m != "C6"]:
        c = f"{m}_p_cal"
        if c not in D:
            continue
        dl = _ll(D[c].to_numpy(float), D["succ"].to_numpy(float)) - base
        for by in ["all", "dband", "traj_obs"]:
            for lv, idx in ([("all", np.arange(len(D)))] if by == "all" else
                            [(k, np.flatnonzero(D[by].astype(str).to_numpy() == k)) for k in sorted(D[by].astype(str).unique())]
                            if by in D else []):
                if len(idx) < 30:
                    continue
                mu, lo, hi, n = _boot(dl[idx], D["match_id"].to_numpy()[idx])
                crow.append({"model": m, "vs": "C6", "by": by, "level": lv, "n": n, "dLL": mu, "ci_lo": lo, "ci_hi": hi,
                             "improves_ci_excl_0": hi < 0})
    ct = pd.DataFrame(crow)
    ct.to_csv(out / "step3v6_c6x_vs_c6.csv", index=False)
    dec = []
    if len(ct):
        allr = ct[ct["by"] == "all"].set_index("model")
        joint = bool(allr.loc["C6x", "improves_ci_excl_0"]) if "C6x" in allr.index else None
        for g, m in [("tm", "C6tm"), ("land", "C6land"), ("lane", "C6lane")]:
            if joint is None:
                verdict = "C6x not fitted"
            elif not joint:
                verdict = "NOT kept (step 1: C6x vs C6 CI does not exclude 0)"
            elif m not in allr.index:
                verdict = f"PENDING: step 1 passed; fit {m} (--models C6,C6x,{m}) for step 2"
            else:
                verdict = "KEPT" if bool(allr.loc[m, "improves_ci_excl_0"]) else "NOT kept (add-one CI includes 0)"
            dec.append({"group": g, "rule": "V6_C6X_RULE", "joint_C6x_improves": joint, "verdict": verdict})
    dt = pd.DataFrame(dec)
    dt.to_csv(out / "step3v6_c6x_decision.csv", index=False)
    ft = factor_table6(fits, folds, have)
    ft.to_csv(out / "step3v6_factors_v6.csv", index=False)
    et, ett = efftemp6(fits, folds, have, ex)  # ex carries traj_obs (v3.prepare)
    et.to_csv(out / "step3v6_efftemp.csv", index=False)
    ett.to_csv(out / "step3v6_efftemp_traj.csv", index=False)
    if "kprof" not in fits:
        kp = [kernel_profile(fits[("C", "full", "all")], ex, ctx, "log_h_press")]
        if ("C6x", "full", "all") in fits:
            kp.append(kernel_profile(fits[("C6x", "full", "all")], ex, ctx, "log_w_lane").assign(model="C6x"))
        fits["kprof"] = pd.concat(kp, ignore_index=True)
        v4.save_fits(fits)
    fits["kprof"].to_csv(out / "step3v6_kernel_profile.csv", index=False)
    v6p = v4.param_table4({k: r for k, r in fits.items() if v4.is_fit_key(k) and k[0] in ["C"] + list(V6_MODELS)})
    v6p.to_csv(out / "step3v6_params_v6.csv", index=False)
    piv = vt.pivot_table(index=["by", "level", "model"], values=["n", "auc", "ece", "slope", "logloss"], aggfunc="first")
    v4.md("\n## v6 additions" + (" (PARTIAL: debug or ablations missing)" if partial else "") +
          "\n\nC6 = v5 C + option layer (temperature T(u, pi), team shape, execution: passer-pressure kernel, "
          "ball_z_pre, passer_v_along). Internally C6 is model key 'C' in the v4 tables.\n\n"
          "v6 vs v5 by slice, OOF, calibrated, each model on its non-NaN rows (`step3v6_vs_v5.csv`):\n\n"
          + v4.tbl(piv, 4)
          + "\n\nFactors, full fits, cluster-robust sandwich CIs for C6 (`step3v6_factors_v6.csv`):\n\n"
          + v4.tbl(ft.set_index(["model", "param"]), 4)
          + "\n\nEffective temperature T(d, pi) (`step3v6_efftemp.csv`; by observed trajectory and distance in "
            "`step3v6_efftemp_traj.csv`):\n\n" + v4.tbl(et[et["fit"] == "full all"].set_index(["model", "dist_m", "pi"]), 3)
          + ("\n\n" + v4.tbl(ett.set_index(["model", "traj_obs", "dband"]), 3) if len(ett) else "")
          + "\n\nKernel bandwidth profile (`step3v6_kernel_profile.csv`):\n\n" + v4.tbl(fits["kprof"], 4)
          + "\n\nStage-2 power mean on C6, tau per fold (`step3v6_power_mean_tau.csv`):\n\n"
          + v4.tbl(fits["power_mean6"]["tau"].set_index("fold"), 4)
          + "\n\nC6x / add-one vs C6, OOF log-loss difference, match bootstrap (`step3v6_c6x_vs_c6.csv`):\n\n"
          + (v4.tbl(ct.set_index(["model", "by", "level"]), 4) if len(ct) else "C6x not fitted.")
          + f"\n\nRule V6_C6X_RULE: {P.V6_C6X_RULE.value}\n\n" + (v4.tbl(dt.set_index("group")) if len(dt) else "") + "\n")
    log("v6 report written:", out)


def main_cli():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="fit", choices=["features", "fit"])
    ap.add_argument("--models", default="C6,C6x")
    ap.add_argument("--maxiter-full", type=int, default=P.V4_MAXITER_FULL.value)
    ap.add_argument("--maxiter-fold", type=int, default=P.V4_MAXITER_FOLD.value)
    ap.add_argument("--debug-matches", type=int, default=0)
    ap.add_argument("--debug-dir", default=str(OUTPUT_DIR / "step3v6_debug"))
    ap.add_argument("--no-report", action="store_true")
    args = ap.parse_args()
    bad = [m for m in args.models.split(",") if m.strip() not in V6_MODELS + ABL]
    if bad:
        raise SystemExit(f"unknown models {bad}; choose from {V6_MODELS + ABL}")
    return fit_stage(args)


if __name__ == "__main__":
    main_cli()
