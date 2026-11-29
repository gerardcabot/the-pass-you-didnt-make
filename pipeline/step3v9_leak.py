"""Leak sensitivity of the option P: player states taken LEAK_LAGS frames before the contact (SkillCorner's tracking is
smoothed non-causally, so the contact-frame state may carry information from after the decision). Reproduces the
measurement of football/leak_measure_2026-11-16 (lag variants, model 'main') as a stage.

  --stage p        for each match of LEAK_MATCHES: per pass x player states at the contact frame (current = the
                   step1c_players state, reproduced and checked; lagK = tracking position and causal velocity at t - K,
                   extrapolated at constant velocity to t; a player without a lagged state keeps the current one),
                   then the option P of the v9 'main' variant with the frozen fold physics, theta and Platt of the
                   match's held-out fold (step3v9_opts / state), for the baseline state (recomputed) and every lag.
                   The variant tables replace x, y, vx, vy of step1c_players / step2c_options for that match only;
                   v3.prepare rebuilds the player arrays and the option frame, the v6 static features of the match are
                   rebuilt, every other context (scalers, ball, playability, q, delay nodes) stays the baseline one.
                   -> outputs/cache/step3v9_leak_states.parquet, outputs/cache/step3v9_leak_p.parquet
  --stage summary  executed passes of those matches: P / EV / D shifts of each lag vs the recomputed baseline
                   (EV = f p V_s + f (1 - p) V_loss + (1 - f) V_feas from step5v9_final_option_values; D = EV_chosen -
                   sum_j pi_j EV_j with the pipeline pi of step5v9_option_outputs held fixed); excess = dP(chosen) -
                   mean dP(unchosen teammates), as measured on 16-11; excess_opt = the same with the unchosen
                   restricted to the option set (is_option); pass bootstrap (STEP3_V9_BOOT_B, STEP3_V9_SEED) at STEP5_CI_LEVEL, for all passes
                   and by receiver detected / extrapolated at the contact.
                   -> outputs/step3v9_leak_summary.csv, outputs/step3v9_leak_checks.csv
"""
import _paths  # noqa: F401  (sys.path: pipeline/, pipeline/lib/, src/)
import argparse
import json
import tempfile
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from analytics_cup import params as P
from analytics_cup.config import OUTPUT_DIR
from analytics_cup.tracking import causal_velocity, tracking_arrays

OUT = OUTPUT_DIR
CC = OUT / "cache"
STATES, PFILE = CC / "step3v9_leak_states.parquet", CC / "step3v9_leak_p.parquet"
SUMMARY, CHECKS = OUT / "step3v9_leak_summary.csv", OUT / "step3v9_leak_checks.csv"
K2 = ["match_id", "event_id"]
K3 = K2 + ["player_id"]
FPS = P.TRACKING_FPS.value
MATCHES, LAGS = tuple(P.LEAK_MATCHES.value), tuple(P.LEAK_LAGS.value)
T0 = time.time()


def log(m: str) -> None:
    print(f"[{time.time() - T0:7.1f}s] {m}", flush=True)


def variants() -> list[str]:
    return ["base"] + [f"lag{k}" for k in LAGS]


def velocity_filter() -> tuple[int, int]:
    s = pd.read_csv(OUT / "step1c_causal_velocity_selection.csv")
    b = s[s["selected"]].iloc[0]
    return int(b["window"]), int(b["order"])


def lagged(xy: np.ndarray, v: np.ndarray, period: np.ndarray, f: int, k: int, cols: np.ndarray) -> np.ndarray:
    """(n, 4) state at f from frame f - k (position + k / FPS * velocity, velocity); NaN when f - k leaves the period
    or the state is missing."""
    g = f - k
    if g < 0 or period[g] != period[f]:
        return np.full((len(cols), 4), np.nan)
    pos, vel = xy[g, cols].astype(float), v[g, cols]
    return np.c_[pos + vel * k / FPS, vel]


def match_states(mid: int, passes: pd.DataFrame, players: pd.DataFrame, window: int, order: int) -> pd.DataFrame:
    ta = tracking_arrays(mid)
    v = causal_velocity(ta.xy, ta.period, window, order)
    col = pd.Series(np.arange(len(ta.player_ids)), index=ta.player_ids)
    pas = passes[(passes["match_id"] == mid) & passes["passer_present"]]
    pl = players[players["match_id"] == mid]
    rows = []
    for r in pas.itertuples(index=False):
        f, s = int(r.frame), float(r.attack_sign)
        q = pl[pl["event_id"] == r.event_id]
        c = col.loc[q["player_id"]].to_numpy()
        out = {"match_id": mid, "event_id": r.event_id, "player_id": q["player_id"].to_numpy(),
               "x0": ta.xy[f, c, 0] * s, "y0": ta.xy[f, c, 1] * s, "vx0": v[f, c, 0] * s, "vy0": v[f, c, 1] * s,
               "det0": ta.detected[f, c]}
        for k in LAGS:
            st = lagged(ta.xy, v, ta.period, f, k, c) * s
            out.update({f"x_l{k}": st[:, 0], f"y_l{k}": st[:, 1], f"vx_l{k}": st[:, 2], f"vy_l{k}": st[:, 3]})
        rows.append(pd.DataFrame(out))
    return pd.concat(rows, ignore_index=True)


def reproduction_error(states: pd.DataFrame, players: pd.DataFrame) -> tuple[float, int]:
    """max |current state - step1c_players| over x, y, vx, vy and the number of NaN-pattern mismatches."""
    chk = states.merge(players[K3 + ["x", "y", "vx", "vy"]], on=K3)
    a, b = chk[["x0", "y0", "vx0", "vy0"]].to_numpy(float), chk[["x", "y", "vx", "vy"]].to_numpy(float)
    return float(np.nanmax(np.abs(a - b))), int((np.isnan(a) != np.isnan(b)).sum())


def replace_state(table: pd.DataFrame, states: pd.DataFrame, var: str) -> tuple[pd.DataFrame, np.ndarray, float]:
    """table with x, y, vx, vy replaced by the variant state where it is finite; the replaced row labels and the share
    of states replaced."""
    k = int(var[3:])
    src = [f"x_l{k}", f"y_l{k}", f"vx_l{k}", f"vy_l{k}"]
    ok = np.isfinite(states[src].to_numpy()).all(1)
    new = states.loc[ok, K3 + src].rename(columns=dict(zip(src, ("x", "y", "vx", "vy"))))
    t = table.astype({c: "float64" for c in ("x", "y", "vx", "vy")})
    j = t[K3].reset_index().merge(new, on=K3, how="inner")
    rows = j["index"].to_numpy()
    for c in ("x", "y", "vx", "vy"):
        t.loc[rows, c] = j[c].to_numpy()
    return t, rows, float(ok.mean())


def option_geometry(op: pd.DataFrame, pl: pd.DataFrame, mid: int) -> pd.DataFrame:
    """dist and angle of every option of the match from the (variant) passer position, so an option that kept its
    current state is still measured from a lagged passer (on the baseline tables this reproduces step2c's dist and
    angle up to float32 rounding)."""
    ps = pl[pl["is_passer"]][K2 + ["x", "y"]].rename(columns={"x": "px_", "y": "py_"})
    rows = op.index[op["match_id"] == mid]
    m = op.loc[rows, K2].merge(ps, on=K2, how="left")
    dx, dy = op.loc[rows, "x"].to_numpy() - m["px_"].to_numpy(), op.loc[rows, "y"].to_numpy() - m["py_"].to_numpy()
    op = op.astype({"dist": "float64", "angle": "float64"})
    op.loc[rows, "dist"], op.loc[rows, "angle"] = np.hypot(dx, dy), np.degrees(np.arctan2(dy, dx))
    return op


@contextmanager
def cache_overlay(module: Any, files: dict[str, Path]) -> Iterator[None]:
    """module.CACHE / name returns files[name] (after the module's own renaming) for the names given."""
    base = module.CACHE
    cls = type(base)

    class LeakOverlay(cls):
        def __truediv__(self, key: str) -> Path:
            p = cls.__truediv__(self, key)
            return files.get(p.name, p)

    module.CACHE = LeakOverlay(base)
    try:
        yield
    finally:
        module.CACHE = base


def fold_of(mid: int) -> int:
    f = pd.read_parquet(CC / "step3v9_option_p.parquet", columns=["match_id", "fold"])
    f = f.loc[f["match_id"] == mid, "fold"].unique()
    if len(f) != 1:
        raise RuntimeError(f"match {mid}: expected one held-out fold in step3v9_option_p, got {list(f)}")
    return int(f[0])


def stage_p(_a: argparse.Namespace) -> None:
    import step3v9_turn as v9
    window, order = velocity_filter()
    passes = pd.read_parquet(CC / "step1c_passes.parquet")
    base_pl, base_op = pd.read_parquet(CC / "step1c_players.parquet"), pd.read_parquet(CC / "step2c_options.parquet")
    for d in (passes, base_pl, base_op):
        d["event_id"] = d["event_id"].astype(str)
    S = pd.concat([match_states(m, passes, base_pl, window, order) for m in MATCHES], ignore_index=True)
    err, nan_mismatch = reproduction_error(S, base_pl)
    log(f"states: {len(S)} rows; current vs step1c_players max |diff| {err:.2e}, NaN mismatches {nan_mismatch}")
    if err > P.LEAK_REPRO_ATOL.value or nan_mismatch:
        raise RuntimeError(f"current state does not reproduce step1c_players (max |diff| {err:.3g}, NaN mismatches "
                           f"{nan_mismatch}; velocity filter window {window} order {order})")
    S.to_parquet(STATES, index=False)
    o, _ex, ctx, _folds = v9.setup()
    qc = v9._qc
    v2, v3, v6 = qc.v7.v2, qc.v3, qc.v6
    F_base = v6.V6F
    fits = v9.load_slim()
    keys, arrs = v9.load_nodes()
    bas = pd.read_parquet(CC / "step1c_passes.parquet", columns=K2 + ["ball_z_pre", "ball_z", "frame"])
    res, checks = [], []
    with tempfile.TemporaryDirectory() as tmp:
        for mid in MATCHES:
            f = fold_of(mid)
            r = fits[("C", "cv5", f)]
            st = json.loads((CC / f"step3v9_state{f}.json").read_text(encoding="utf-8"))
            ref = pd.read_parquet(CC / f"step3v9_opts{f}.parquet", columns=K3 + ["p_main"])
            ref = ref[ref["match_id"] == mid].assign(event_id=lambda x: x["event_id"].astype(str))
            Sm = S[S["match_id"] == mid]
            out = None
            for var in variants():
                if var == "base":
                    osub, ctx_v, Fv, share = o[o["match_id"] == mid].reset_index(drop=True).copy(), ctx, F_base, 0.0
                else:
                    pl, _, share = replace_state(base_pl, Sm, var)
                    op, _, _ = replace_state(base_op, Sm, var)
                    op = option_geometry(op, pl, mid)
                    fp, fo = Path(tmp) / "players.parquet", Path(tmp) / "options.parquet"
                    pl.to_parquet(fp, index=False)
                    op.to_parquet(fo, index=False)
                    with cache_overlay(v2, {"step1c_players.parquet": fp, "step2c_options.parquet": fo}):
                        _p, PA_v, o_v = v3.prepare()[:3]
                    if not ((o_v["player_id"].to_numpy() == o["player_id"].to_numpy()).all()
                            and (o_v["event_id"].astype(str).to_numpy() == o["event_id"].astype(str).to_numpy()).all()):
                        raise RuntimeError(f"{mid} {var}: the variant option frame is not aligned with the baseline")
                    osub = o_v[o_v["match_id"] == mid].reset_index(drop=True).copy()
                    Fn = v6.build_static(osub, PA_v, bas).set_index("oidx")
                    Fv = F_base.copy()
                    cols = [c for c in Fn.columns if c in Fv.columns]
                    Fv.loc[Fn.index, cols] = Fn[cols].to_numpy()
                    ctx_v = dict(ctx, PA=PA_v, v6F=Fv)
                v6.V6F = Fv
                t1 = time.time()
                try:
                    nd = v9.map_nodes(osub, keys, arrs, "main")[0]
                    p = v9.opt_predict(r, osub, ctx_v, np.asarray(st["theta"]["main"]), st["platt"]["main"], nd)
                finally:
                    v6.V6F = F_base
                t = osub[K3].assign(event_id=lambda x: x["event_id"].astype(str))
                t[f"p_{var}"] = p
                out = t if out is None else out.merge(t, on=K3, how="outer")
                checks.append({"match_id": mid, "variant": var, "check": "states replaced (share)", "value": share})
                log(f"{mid} {var}: {len(osub)} options, replaced {share:.4f}, {time.time() - t1:.0f}s, mean P {np.mean(p):.5f}")
            c = out.merge(ref, on=K3, how="left")
            d = np.abs(c["p_base"] - c["p_main"])
            checks.append({"match_id": mid, "variant": "base", "check": "max |p_base - step3v9_opts p_main|",
                           "value": float(np.nanmax(d))})
            checks.append({"match_id": mid, "variant": "base", "check": "mean |p_base - step3v9_opts p_main|",
                           "value": float(np.nanmean(d))})
            res.append(out)
    pd.concat(res, ignore_index=True).to_parquet(PFILE, index=False)
    pd.DataFrame(checks).to_csv(CC / "step3v9_leak_p_checks.csv", index=False)
    log(f"wrote {PFILE.name}, {STATES.name}")


def ev(d: pd.DataFrame, p: pd.Series) -> pd.Series:
    return d["f"] * p * d["V_success"] + d["f"] * (1 - p) * d["V_loss_dest"] + (1 - d["f"]) * d["V_feas"]


def per_pass(d: pd.DataFrame, var: str) -> pd.DataFrame:
    """One row per executed pass: chosen / unchosen P shifts, D under both states, receiver detection."""
    d = d.assign(pb=d["p_base"], pv=d[f"p_{var}"])
    d = d.assign(EVb=ev(d, d["pb"]), EVv=ev(d, d["pv"]), dP=d["pv"] - d["pb"])
    d = d.assign(wb=d["pi"] * d["EVb"], wv=d["pi"] * d["EVv"])
    g = d.groupby(K2, sort=False)
    ch = d[d["is_receiver"]].set_index(K2)
    un = d[~d["is_receiver"]].groupby(K2)["dP"].mean()
    un_opt = d[~d["is_receiver"] & d["is_option"].astype(bool)].groupby(K2)["dP"].mean()
    out = pd.DataFrame({"det": ch["det0"], "dP_ch": ch["dP"], "dP_un": un, "dP_un_opt": un_opt,
                        "dEV_ch": ch["EVv"] - ch["EVb"], "D_b": ch["EVb"] - g["wb"].sum(), "D_v": ch["EVv"] - g["wv"].sum(),
                        "D_file": ch["D_ev"]})
    rb = d.assign(r=g["EVb"].rank(ascending=False, method="min")).loc[d["is_receiver"]].set_index(K2)["r"]
    rv = d.assign(r=g["EVv"].rank(ascending=False, method="min")).loc[d["is_receiver"]].set_index(K2)["r"]
    out["rank_changed"] = rb != rv
    out["excess"] = out["dP_ch"] - out["dP_un"]
    out["excess_opt"] = out["dP_ch"] - out["dP_un_opt"]
    out["dD"] = out["D_v"] - out["D_b"]
    return out.dropna(subset=["dP_ch", "dP_un"])


def boot_ci(x: np.ndarray, B: int, rng: np.random.Generator, level: float) -> tuple[float, float]:
    idx = rng.integers(0, len(x), (B, len(x)))
    m = x[idx].mean(1)
    return float(np.quantile(m, 0.5 - level / 2)), float(np.quantile(m, 0.5 + level / 2))


def summarise(T: pd.DataFrame, var: str, subset: str, B: int, rng: np.random.Generator, level: float) -> dict:
    r = {"variant": var, "subset": subset, "n_pass": len(T)}
    if len(T) < 2:
        return r
    for c in ("dP_ch", "dP_un", "excess", "excess_opt", "dEV_ch", "dD"):
        x = T[c].dropna().to_numpy(float)
        r[c] = float(x.mean())
        r[f"{c}_lo"], r[f"{c}_hi"] = boot_ci(x, B, rng, level)
    r["corr_D"] = float(np.corrcoef(T["D_b"], T["D_v"])[0, 1])
    r["D_sign_flip"] = float((np.sign(T["D_b"]) != np.sign(T["D_v"])).mean())
    r["rankEV_changed"] = float(T["rank_changed"].mean())
    for m in MATCHES:
        r[f"excess_{m}"] = float(T.loc[T.index.get_level_values(0) == m, "excess"].mean())
    return r


def stage_summary(_a: argparse.Namespace) -> None:
    Pv = pd.read_parquet(PFILE)
    fv = pd.read_parquet(CC / "step5v9_final_option_values.parquet",
                         columns=K3 + ["is_receiver", "is_option", "f", "V_success", "V_loss_dest", "V_feas"])
    oo = pd.read_parquet(CC / "step5v9_option_outputs.parquet", columns=K3 + ["pi"])
    ps = pd.read_parquet(CC / "step5v9_pass_outputs.parquet", columns=K2 + ["D_ev"])
    st = pd.read_parquet(STATES, columns=K3 + ["det0"])
    for t in (Pv, fv, oo, ps, st):
        t["event_id"] = t["event_id"].astype(str)
    d = fv[fv["match_id"].isin(MATCHES)].merge(oo, on=K3, how="left").merge(Pv, on=K3, how="inner")
    d = d.merge(st, on=K3, how="left").merge(ps, on=K2, how="left")
    d["pi"] = d["pi"].fillna(0.0)
    level, B = P.STEP5_CI_LEVEL.value, P.STEP3_V9_BOOT_B.value
    rng = np.random.default_rng(P.STEP3_V9_SEED.value)
    rows = []
    checks = pd.read_csv(CC / "step3v9_leak_p_checks.csv").to_dict("records")
    for var in variants()[1:]:
        T = per_pass(d, var)
        if var == variants()[1]:
            checks.append({"match_id": "all", "variant": "base", "check": "executed passes", "value": len(T)})
            checks.append({"match_id": "all", "variant": "base", "check": "max |D recomputed (base P) - D_ev file|",
                           "value": float(np.nanmax(np.abs(T["D_b"] - T["D_file"])))})
        rows.append(summarise(T, var, "all", B, rng, level))
        rows.append(summarise(T[T["det"].eq(True)], var, "receiver detected", B, rng, level))
        rows.append(summarise(T[T["det"].eq(False)], var, "receiver extrapolated", B, rng, level))
    R = pd.DataFrame(rows).assign(ci_level=level, boot_b=B)
    R.to_csv(SUMMARY, index=False)
    pd.DataFrame(checks).to_csv(CHECKS, index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 40):
        print(R[["variant", "subset", "n_pass", "excess", "excess_lo", "excess_hi", "dD", "dD_lo", "dD_hi",
                 "corr_D", "D_sign_flip"]].to_string(index=False))
    log(f"wrote {SUMMARY.name}, {CHECKS.name}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=("p", "summary"), required=True)
    a = ap.parse_args()
    {"p": stage_p, "summary": stage_summary}[a.stage](a)


if __name__ == "__main__":
    main()
