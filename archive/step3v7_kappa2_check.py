"""Step 3 v7: per-trajectory kappa check (criteria: outputs/step3v7_kappa2_check.md, written before this ran).

Model: C6 - kernel + LEARNED layer intercept + def_n_goalside_rec raw (quick-check (ii) groups), kappa_def applied per
destination-row trajectory (kappa_ground on ground nodes, kappa_lofted on lofted nodes). Frozen physics per point;
inner block (theta_C + option layer, incl. layer_icpt) re-fitted at every point.

simulate4 is monkeypatched at run time (source of v4.simulate4 with the defender-hazard line made per-row; the v4 file
is not edited). par keys 'kappa_ground' / 'kappa_lofted' override kappa_def per row; absent -> kappa_def (so the contest
likelihood, which passes only kappa_def, is unchanged).

Speed: each destination row is simulated independently, so the row P under (kg, kl) equals the ground rows of a
single-kappa simulation at kg and the lofted rows of one at kl. Single-kappa row vectors are cached per (t, kappa); the
2-D grid merges them (checked against the patched simulate4 in stage 'fine').

  --stage coarse            9 x 9 log grid on [0.05, 10] at t_react = C6 fit
  --stage fine --t T        5 x 5 grid (step = coarse step / 4) around the current minimum at t_react T + quadratic
  --stage tprof             1-D t_react profile (joint objective) at the fine minimum
  --stage oof               in-fold kappa pair (3 x 3 sub-grid of the final fine grid) + OOF, unchosen options
  --stage summary           deltas, slices, unchosen table
"""
import _paths  # noqa: F401  (sys.path: pipeline/, pipeline/lib/, src/)
import argparse
import gc
import inspect
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pipeline"))
import step3v7_quickcheck as qc  # noqa: E402  (also applies the v7 / quick-check layer patches)

v7, v6, v4, v3, P, dg = qc.v7, qc.v6, qc.v4, qc.v3, qc.P, qc.dg
OUT, CC, KEY, log, sig = qc.OUT, qc.CC, qc.KEY, qc.log, qc.sig
GROUPS = qc.VAR["(ii) C6-kern+icpt"]
CHI2_2 = 5.991464547107979  # chi2(2) 0.95
Z95 = 1.959963984540054
GRID_LO, GRID_HI, N_COARSE = 0.05, 10.0, 9  # [REGLA] coverage required by the brief
STATE = CC / "step3v7_k2_state.json"
DIRECT = {"ground": (0.11306917197221183, 0.09816406645256684, 0.13004314193118593),
          "lofted": (0.7618815097796946, 0.6929099593576815, 0.8266940168785949)}  # validation only (kappa.csv nn)


# ------------------------------------------------------------------------------------------------ monkeypatch
def patch_simulate4():
    if getattr(v4, "_k2_patched", False):
        return
    src = inspect.getsource(v4._simulate4_orig if hasattr(v4, "_simulate4_orig") else v4.simulate4)
    old = '        lam = (np.where(att, la, la * kd) * R["g_ok"][sl]).astype(f32)\n'
    new = ('        kdr = np.where(R["traj"][sl] == 1, par.get("kappa_lofted", kd), par.get("kappa_ground", kd))[:, None]\n'
           '        lam = (np.where(att, la, la * kdr) * R["g_ok"][sl]).astype(f32)\n')
    assert src.count(old) == 1, "simulate4 source changed"
    v4._simulate4_orig = v4.simulate4
    exec(compile(src.replace(old, new), v4.__file__, "exec"), v4.__dict__)  # rebinds v4.simulate4 (runtime only)
    v4._k2_patched = True


patch_simulate4()


def rd_state():
    return json.loads(STATE.read_text()) if STATE.exists() else {}


def wr_state(**kw):
    s = rd_state()
    s.update(kw)
    STATE.write_text(json.dumps(s, indent=1))


# ------------------------------------------------------------------------------------------------ setup / sims
def setup():
    fits, o, ex, ctx, folds, rC, ft, pi, C = qc.setup()
    D0 = (ft.L.Dx, ft.L.Dy)
    names_full = v6.factor_names6(rC["cols"], rC["spec"])
    th_full = np.asarray(rC["theta"], float)
    spec = qc.vspec(rC, GROUPS)
    th0 = qc.set_layer(ft, ex, spec, pi, D0, th_full, names_full)
    lof = np.asarray(ft.R["traj"]) == 1
    log(f"k2 setup: rows {len(lof)} (lofted {lof.mean():.3f}); layer names {ft.L.names}")
    return dict(fits=fits, o=o, ex=ex, ctx=ctx, folds=folds, rC=rC, ft=ft, pi=pi, C=C, D0=D0, th0=th0, lof=lof,
                spec=spec)


def simvec(S, k, t):
    fn = CC / f"step3v7_k2_sim_t{t:.5f}_k{k:.6f}.npy"
    if fn.exists():
        return np.load(fn)
    t1 = time.time()
    ch = S["ft"].chunks(dict(S["rC"]["par"], kappa_def=float(k), t_react=float(t)))
    a = np.asarray(ch, np.float64)
    np.save(fn, a)
    log(f"  sim t {t:.4f} kappa {k:.4f}: {time.time() - t1:.1f}s")
    return a


def wrap(S, a, par):
    ft = S["ft"]
    if ft.v6 and ft.L.dyn:
        a = a.view(v6._Ch)
        a.dynF = ft.L.dyn_F(par)
    return a


def ch_pair(S, kg, kl, t, cache=None):
    cache = {} if cache is None else cache
    for k in (kg, kl):
        if (k, t) not in cache:
            cache[(k, t)] = simvec(S, k, t)
    a = np.where(S["lof"], cache[(kl, t)], cache[(kg, t)])
    return wrap(S, a, dict(S["rC"]["par"], t_react=t, kappa_ground=kg, kappa_lofted=kl))


def fit_point(S, ch, th0, wts=None):
    ft = S["ft"]
    ft.wts = np.ones(len(S["ex"])) if wts is None else wts
    th, fv = ft.fit_mu(ch, th0)
    return th, float(fv)


def icpt_of(S, th):
    return float(th[S["ft"].mu_names.index("layer_icpt")])


def grid_run(S, gk, gl, t, tag):
    """profile over the grid (resumable: rows are appended to the CSV)."""
    fn = OUT / f"step3v7_kappa2_{tag}.csv"
    done = pd.read_csv(fn) if fn.exists() else pd.DataFrame()
    rows = done.to_dict("records")
    have = {(round(r["kappa_g"], 8), round(r["kappa_l"], 8)) for r in rows}
    n = len(S["ex"])
    th = S["th0"]
    cache = {}
    for kg in gk:
        for kl in gl:
            if (round(kg, 8), round(kl, 8)) in have:
                continue
            t1 = time.time()
            ch = ch_pair(S, kg, kl, t, cache)
            th, fv = fit_point(S, ch, th)
            rows.append({"t_react": t, "kappa_g": kg, "kappa_l": kl, "log_kg": np.log(kg), "log_kl": np.log(kl),
                         "pass_nll_total": fv * n, "layer_icpt": icpt_of(S, th), "secs": time.time() - t1})
            pd.DataFrame(rows).to_csv(fn, index=False)
            log(f"{tag}: kg {kg:.4f} kl {kl:.4f} nll {fv * n:.3f} icpt {rows[-1]['layer_icpt']:.3f} "
                f"({rows[-1]['secs']:.1f}s)")
        for k in list(cache):
            if k[0] == kg and kg not in gl:
                del cache[k]
        gc.collect()
    G = pd.DataFrame(rows)
    G["delta"] = G["pass_nll_total"] - G["pass_nll_total"].min()
    G.to_csv(fn, index=False)
    return G


def quad(G):
    """full quadratic nll = a + b.x + x'Hx/2 in x = (log kg, log kl); returns min, H, fit quality."""
    x, y, z = G["log_kg"].to_numpy(), G["log_kl"].to_numpy(), G["pass_nll_total"].to_numpy()
    X = np.column_stack([np.ones_like(x), x, y, x * x / 2, y * y / 2, x * y])
    c, *_ = np.linalg.lstsq(X, z, rcond=None)
    H = np.array([[c[3], c[5]], [c[5], c[4]]])
    b = c[1:3]
    xs = -np.linalg.solve(H, b)
    res = z - X @ c
    return xs, H, float(np.max(np.abs(res))), float(1 - res.var() / z.var())


# ------------------------------------------------------------------------------------------------ stages
def stage_coarse(a):
    S = setup()
    t = float(S["rC"]["par"]["t_react"])
    gk = list(np.geomspace(GRID_LO, GRID_HI, N_COARSE))
    G = grid_run(S, gk, gk, t, "coarse")
    if a.extend:  # diagnostic only: kappa_g beyond the pre-registered grid (geometric continuation)
        r = gk[1] / gk[0]
        E = grid_run(S, [GRID_HI * r, GRID_HI * r * r, GRID_HI * r ** 3], gk, t, "coarse_ext")
        E["delta_vs_coarse_min"] = E["pass_nll_total"] - G["pass_nll_total"].min()
        E.to_csv(OUT / "step3v7_kappa2_coarse_ext.csv", index=False)
        log("coarse extension (delta vs coarse min; rows kg, cols kl)\n"
            + E.pivot_table(index="kappa_g", columns="kappa_l", values="delta_vs_coarse_min").round(2).to_string())
        log("coarse extension intercept\n" + E.pivot_table(index="kappa_g", columns="kappa_l", values="layer_icpt").round(2).to_string())
        return
    i = int(G["pass_nll_total"].idxmin())
    edge_vals = (np.isclose(G["kappa_g"], gk[0]) | np.isclose(G["kappa_g"], gk[-1]) | np.isclose(G["kappa_l"], gk[0])
                 | np.isclose(G["kappa_l"], gk[-1]))
    edge_vals = np.asarray(edge_vals)
    on_edge = bool(edge_vals[i])
    edge_in_region = bool((G.loc[edge_vals, "delta"] <= CHI2_2 / 2).any())
    wr_state(coarse_min=[float(G.loc[i, "log_kg"]), float(G.loc[i, "log_kl"])], coarse_step=float(np.log(gk[1] / gk[0])),
             coarse_min_on_edge=on_edge, coarse_edge_in_region=edge_in_region, t_c6=t)
    log(f"coarse min: kg {G.loc[i, 'kappa_g']:.4f} kl {G.loc[i, 'kappa_l']:.4f} nll {G.loc[i, 'pass_nll_total']:.3f} "
        f"edge {on_edge}; edge points with delta <= 2.996: {edge_in_region}")
    piv = G.pivot_table(index="kappa_g", columns="kappa_l", values="delta").round(2)
    log("coarse delta (rows kg, cols kl)\n" + piv.to_string())
    piv2 = G.pivot_table(index="kappa_g", columns="kappa_l", values="layer_icpt").round(2)
    log("coarse intercept\n" + piv2.to_string())


def stage_fine(a):
    S = setup()
    st = rd_state()
    t = float(a.t) if a.t is not None else st["t_c6"]
    centre = np.array(st.get("fine_min", st["coarse_min"])) if a.recentre else np.array(st["coarse_min"])
    h = st["coarse_step"] / 4
    off = h * np.arange(-2, 3)
    gk, gl = list(np.exp(centre[0] + off)), list(np.exp(centre[1] + off))
    tag = f"fine_t{t:.3f}"
    G = grid_run(S, gk, gl, t, tag)
    xs, H, maxres, r2 = quad(G)
    ev = np.linalg.eigvalsh(H)
    pd_ = bool(ev.min() > 0)
    Cov = np.linalg.inv(H) if pd_ else np.full((2, 2), np.nan)
    # patched simulate4 vs merged single-kappa rows (one off-diagonal point)
    if not st.get("patch_checked"):
        t1 = time.time()
        par = dict(S["rC"]["par"], t_react=t, kappa_ground=gk[0], kappa_lofted=gl[-1])
        direct = np.asarray(S["ft"].chunks(par), float)
        merged = np.asarray(ch_pair(S, gk[0], gl[-1], t), float)
        err = float(np.max(np.abs(direct - merged)))
        log(f"patch check: max |patched - merged| = {err:.2e} ({time.time() - t1:.0f}s)")
        wr_state(patch_checked=True, patch_err=err)
    # intercept: slope dc*/dx from the grid, conditional variance from the inner Hessian at the nearest grid point
    s = np.linalg.lstsq(np.column_stack([np.ones(len(G)), G["log_kg"], G["log_kl"]]), G["layer_icpt"], rcond=None)[0][1:]
    kg_s, kl_s = float(np.exp(xs[0])), float(np.exp(xs[1]))
    ch = ch_pair(S, kg_s, kl_s, t)
    th, fv = fit_point(S, ch, S["th0"])
    n = len(S["ex"])
    nll_min = fv * n
    ft = S["ft"]
    j = ft.mu_names.index("layer_icpt")

    def grad(th_):
        out = ft.nll(th_, ch)
        return np.asarray(out[1], float) * n

    p = len(th)
    Hi = np.zeros((p, p))
    eps = 1e-4
    for q in range(p):
        e = np.zeros(p)
        e[q] = eps
        Hi[q] = (grad(th + e) - grad(th - e)) / (2 * eps)
    Hi = (Hi + Hi.T) / 2
    bnd = v6.factor_bounds6(ft.mu_names)
    if ft.spec.get("channel") == "logit0":
        bnd[0] = (0.0, 0.0)
    free = [q for q in range(p) if (bnd[q][1] is None or bnd[q][0] is None or bnd[q][1] > bnd[q][0])
            and not any(b_ is not None and abs(th[q] - b_) < 1e-6 for b_ in bnd[q])]
    assert j in free, "layer_icpt fixed or at a bound"
    Hf = Hi[np.ix_(free, free)]
    var_c_cond = float(np.linalg.inv(Hf)[free.index(j), free.index(j)])
    c_star = icpt_of(S, th)
    Sig = np.zeros((3, 3))
    Sig[:2, :2] = Cov
    Sig[:2, 2] = Sig[2, :2] = Cov @ s
    Sig[2, 2] = var_c_cond + s @ Cov @ s
    sd = np.sqrt(np.diag(Sig))
    Corr = Sig / np.outer(sd, sd)
    lo_b, hi_b = P.V7_ICPT_BOUNDS.value
    ext = np.sqrt(CHI2_2 * np.diag(Cov))
    inside = bool(np.all(xs - ext > np.log(GRID_LO)) and np.all(xs + ext < np.log(GRID_HI)))
    res = {"t_react": t, "log_kg": float(xs[0]), "log_kl": float(xs[1]), "kappa_g": kg_s, "kappa_l": kl_s,
           "kg_lo": float(np.exp(xs[0] - Z95 * sd[0])), "kg_hi": float(np.exp(xs[0] + Z95 * sd[0])),
           "kl_lo": float(np.exp(xs[1] - Z95 * sd[1])), "kl_hi": float(np.exp(xs[1] + Z95 * sd[1])),
           "joint_region_kg": [float(np.exp(xs[0] - ext[0])), float(np.exp(xs[0] + ext[0]))],
           "joint_region_kl": [float(np.exp(xs[1] - ext[1])), float(np.exp(xs[1] + ext[1]))],
           "H_eig": [float(e_) for e_ in ev], "H_posdef": pd_, "region_inside_grid": inside,
           "quad_max_resid": maxres, "quad_r2": r2, "nll_at_min": nll_min, "grid_min_nll": float(G["pass_nll_total"].min()),
           "icpt": c_star, "icpt_sd": float(sd[2]), "icpt_lo": c_star - Z95 * sd[2], "icpt_hi": c_star + Z95 * sd[2],
           "icpt_sd_cond": float(np.sqrt(max(var_c_cond, 0))), "icpt_slope": [float(v) for v in s],
           "icpt_at_bound": bool(min(abs(c_star - lo_b), abs(c_star - hi_b)) < 1e-3),
           "corr_kg_kl": float(Corr[0, 1]), "corr_kg_c": float(Corr[0, 2]), "corr_kl_c": float(Corr[1, 2]),
           "min_inside_fine_box": bool(np.all(np.abs(xs - centre) <= 2 * h)), "fine_centre": [float(v) for v in centre],
           "fine_step": h}
    pd.DataFrame([{k: (json.dumps(v) if isinstance(v, list) else v) for k, v in res.items()}]).to_csv(
        OUT / f"step3v7_kappa2_min_{tag}.csv", index=False)
    wr_state(fine_min=[float(xs[0]), float(xs[1])], **{f"min_{tag}": res}, last_fine=tag, last_t=t)
    log(f"fine {tag}: " + json.dumps(res, indent=0))
    log("fine delta\n" + G.pivot_table(index="kappa_g", columns="kappa_l", values="delta").round(3).to_string())


def stage_tprof(a):
    S = setup()
    st = rd_state()
    xs = st["fine_min"]
    kg, kl = float(np.exp(xs[0])), float(np.exp(xs[1]))
    n = len(S["ex"])
    rows = []
    th = S["th0"]
    for t in a.t_grid:
        t1 = time.time()
        par = dict(S["rC"]["par"], t_react=t)
        ch = S["ft"].chunks(dict(par, kappa_ground=kg, kappa_lofted=kl))
        th, fv = fit_point(S, ch, th)
        cn, kc = qc.contest_prof(par, S["C"], S["ctx"])  # contest: own LEARNED kappa_contest, no per-traj keys
        rows.append({"kappa_g": kg, "kappa_l": kl, "t_react": t, "pass_nll_total": fv * n, "contest_nll": cn,
                     "kappa_contest": kc, "joint_total": fv * n + cn, "layer_icpt": icpt_of(S, th),
                     "secs": time.time() - t1})
        log("t profile", rows[-1])
        del ch
        gc.collect()
    T = pd.DataFrame(rows)
    i = int(T["joint_total"].idxmin())
    edge = i in (0, len(T) - 1)
    if not edge:
        x, yv = T["t_react"].to_numpy()[i - 1:i + 2], T["joint_total"].to_numpy()[i - 1:i + 2]
        c2, c1, _ = np.polyfit(x, yv, 2)
        t_star = float(np.clip(-c1 / (2 * c2), x[0], x[2])) if c2 > 0 else float(x[1])
    else:
        t_star = float(T["t_react"].iloc[i])
    T["t_star"], T["t_star_at_grid_edge"] = t_star, edge
    T.to_csv(OUT / "step3v7_kappa2_tprofile.csv", index=False)
    wr_state(t_star=t_star, t_star_edge=edge)
    log(f"t* {t_star:.4f} (edge {edge})")


def fit_inner_at(S, kg, kl, t, wts, th0):
    par = dict(S["rC"]["par"], t_react=t, kappa_ground=kg, kappa_lofted=kl)
    ch = S["ft"].chunks(par)
    th, fv = fit_point(S, ch, th0, wts)
    return ch, th


def stage_oof(a):
    S = setup()
    st = rd_state()
    tag = st["last_fine"]
    t = st["last_t"]
    mres = st[f"min_{tag}"]
    centre, h = np.array(mres["fine_centre"]), mres["fine_step"]
    sub = h * np.array([-2, 0, 2])
    gk, gl = np.exp(centre[0] + sub), np.exp(centre[1] + sub)
    ex, ft = S["ex"], S["ft"]
    li, pp = np.full(len(ex), np.nan), np.full(len(ex), np.nan)
    thetas, frows = {}, []
    cache = {}
    for f in S["folds"]:
        te = (ex["fold"] == f).to_numpy()
        w = (~te).astype(float)
        rows = []
        th = S["th0"]
        for kg in gk:
            for kl in gl:
                ch = ch_pair(S, float(kg), float(kl), t, cache)
                th, fv = fit_point(S, ch, th, w)
                rows.append({"log_kg": np.log(kg), "log_kl": np.log(kl), "pass_nll_total": fv})
        xs, H, _, _ = quad(pd.DataFrame(rows))
        pdf = bool(np.linalg.eigvalsh(H).min() > 0)
        if not pdf:
            j = int(np.argmin([r["pass_nll_total"] for r in rows]))
            xs = np.array([rows[j]["log_kg"], rows[j]["log_kl"]])
        xc = np.clip(xs, centre + sub[0], centre + sub[-1])
        clipped = bool(np.any(np.abs(xc - xs) > 1e-9))
        kg_f, kl_f = float(np.exp(xc[0])), float(np.exp(xc[1]))
        ch, th = fit_inner_at(S, kg_f, kl_f, t, w, S["th0"])
        li[te] = -ft.nll(th, ch, per_pass=True)[0][te]
        ell = dg.ell_of(ft, ch, th)
        pp[te] = sig(ft.L.eta(ell, th[ft.k:], getattr(ch, "dynF", None))[0])[te]
        thetas[f] = (th, list(ft.mu_names), None)
        frows.append({"fold": f, "kappa_g": kg_f, "kappa_l": kl_f, "clipped": clipped, "quad_posdef": pdf,
                      "layer_icpt": icpt_of(S, th), "oof_ll_fold": float(np.mean(li[te]))})
        log("oof fold", frows[-1])
        del ch
        gc.collect()
    ft.wts = np.ones(len(ex))
    F = pd.DataFrame(frows)
    F.to_csv(OUT / "step3v7_kappa2_folds.csv", index=False)
    nm = "(k2) kg,kl+icpt"
    out = ex[KEY + ["player_id"]].copy()
    out = out.loc[:, ~out.columns.duplicated()]
    out[f"li|{nm}"], out[f"p|{nm}"] = li, pp
    out.to_parquet(CC / "step3v7_k2_oof.parquet", index=False)
    log(f"OOF log-loss {np.nanmean(li):.5f}")
    cache.clear()
    gc.collect()
    r0 = F.iloc[0]
    par0 = dict(S["rC"]["par"], t_react=t, kappa_ground=float(r0["kappa_g"]), kappa_lofted=float(r0["kappa_l"]))
    o, ctx, rC = S["o"], S["ctx"], S["rC"]
    del S["ft"]
    gc.collect()
    U = qc.unchosen(o, ctx, rC, par0, {nm: (GROUPS, thetas)}, ex)
    U.to_parquet(CC / "step3v7_k2_unch.parquet", index=False)
    log("stage oof done")


def stage_summary(a):
    from scipy.stats import spearmanr
    D = pd.read_parquet(CC / "step3v7_qc_c6.parquet").merge(pd.read_parquet(CC / "step3v7_k2_oof.parquet"),
                                                             on=KEY + ["player_id"], how="left")
    U = pd.read_parquet(CC / "step3v7_qc_unch_c6.parquet").merge(pd.read_parquet(CC / "step3v7_k2_unch.parquet"),
                                                                  on=KEY + ["player_id"], how="left")
    dgx = pd.read_parquet(CC / "step3v6_pass_diag.parquet", columns=KEY + ["player_id", "traj_obs", "is_header"])
    dgx["event_id"] = dgx["event_id"].astype(D["event_id"].dtype)
    D = D.merge(dgx, on=KEY + ["player_id"], how="left")
    nm = "(k2) kg,kl+icpt"
    var = ["(i) C6", "(ii) C6-kern+icpt", nm]
    mids, y = D["match_id"].to_numpy(), D["succ"].to_numpy(float)
    rows = []
    for v in var:
        for ref in ["(i) C6", "(ii) C6-kern+icpt"]:
            if v == ref:
                continue
            m, lo, hi, n = dg.boot(D[f"li|{v}"].to_numpy() - D[f"li|{ref}"].to_numpy(), mids)
            rows.append({"variant": v, "vs": ref, "oof_logloss": float(D[f"li|{v}"].mean()), "dLL": m, "lo": lo,
                         "hi": hi, "not_worse": lo <= 0, "better_ci_excl_0": hi < 0})
    T = pd.DataFrame(rows)
    T.to_csv(OUT / "step3v7_kappa2_delta.csv", index=False)
    sl = {"all": np.ones(len(D), bool), "0-10 m": (D["dist"] < 10).to_numpy(),
          "20-30 m": ((D["dist"] >= 20) & (D["dist"] < 30)).to_numpy(), "lofted": (D["traj_obs"] == "lofted").to_numpy(),
          "header": D["is_header"].fillna(False).astype(bool).to_numpy()}
    M = pd.DataFrame([{"slice": s_, "variant": v, **v6._mets(D[f"p|{v}"].to_numpy(float)[msk], y[msk])}
                      for s_, msk in sl.items() for v in var])
    M.to_csv(OUT / "step3v7_kappa2_metrics.csv", index=False)
    cols = ["match_id", "event_id", "player_id", "is_receiver", "sc_xpass_completion", "p_full"]
    o5 = pd.read_parquet(CC / "step3v5_option_psuccess.parquet", columns=cols).rename(columns={"p_full": "v5 full"})
    o5["event_id"] = o5["event_id"].astype(U["event_id"].dtype)
    U = U.merge(o5, on=KEY + ["player_id"], how="left")
    un = U[~U["is_receiver"].fillna(False).astype(bool)]
    urows = []
    for v in var + ["v5 full"]:
        q = un[un["sc_xpass_completion"].notna() & un[v].notna()]
        r = {"variant": v, "n_unchosen_sc": len(q), "sc_spearman": spearmanr(q[v], q["sc_xpass_completion"])[0],
             "sc_mae": float((q[v] - q["sc_xpass_completion"]).abs().mean())}
        for ref in ["(i) C6", "(ii) C6-kern+icpt", "v5 full"]:
            g = U[U[v].notna() & U[ref].notna()].groupby(KEY)
            chg = [q_[ref].to_numpy().argmax() != q_[v].to_numpy().argmax() for _, q_ in g if len(q_) >= 3]
            r[f"top_change_vs_{ref}"] = float(np.mean(chg)) if chg else np.nan
            r["n_passes"] = len(chg)
        urows.append(r)
    UT = pd.DataFrame(urows)
    UT.to_csv(OUT / "step3v7_kappa2_unchosen.csv", index=False)
    pd.set_option("display.width", 250)
    log("\nDELTA\n" + T.round(5).to_string() + "\nMETRICS\n" + M.pivot_table(index="variant", columns="slice",
        values=["auc", "ece", "slope"]).round(3).to_string() + "\nUNCHOSEN\n" + UT.round(4).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["coarse", "fine", "tprof", "oof", "summary"], required=True)
    ap.add_argument("--t", type=float, default=None)
    ap.add_argument("--recentre", action="store_true")
    ap.add_argument("--extend", action="store_true")
    ap.add_argument("--t-grid", type=float, nargs="+", default=[0.166, 0.369, 0.533])
    a = ap.parse_args()
    {"coarse": stage_coarse, "fine": stage_fine, "tprof": stage_tprof, "oof": stage_oof,
     "summary": stage_summary}[a.stage](a)
