"""Ball-track faults (outputs/step5_gate.md v7.7 3, README limitation): passes whose tracked ball turns by more than
STEP5_V77_TURN_DEG within STEP5_V77_TURN_S with no player within STEP5_V77_FREE_M. No model output is read.

    python pipeline/step5_ball_fault.py                 # -> <OUTPUT_DIR>/step5_ball_fault_summary.csv, step5_ball_fault_passes.csv
    python pipeline/step5_ball_fault.py --stage sens    # -> <OUTPUT_DIR>/step5_ball_fault_sens.csv (after the profiles)

Passes: the final pass set (step3v7_pass_diag). Ball: the tracked ball (extrapolated file) from the contact frame to the
next player_possession start (the frames of step3v5_ball_frames). Heading at frame k: the displacement from k to k + 1,
undefined when it is below half the coordinate step (TRACKING_COORD_STEP, learned per match); a turn at k compares it
with the heading at k + L, L = round(STEP5_V77_TURN_S x TRACKING_FPS). A turn is a fault when every player present in
the tracking frame is farther than the radius at every frame k .. k + L + 1 and the ball is inside the pitch at all of
them (outside it the ball is dead). Variants: main radius, STEP5_V77_FREE_M_SENS, and out-of-pitch frames kept. Share CI:
match bootstrap (STEP5_BOOT_B, STEP5_SEED) at STEP5_CI_LEVEL.
v7.7 (22-10-2026) counted 89 / 15 572 (5 m) and 183 (3 m) with a scratch script on step3v7_ft_frames, where the
nearest-player distance was missing in 30.9 % of the turn frames; here it is computed at every frame.

Stage sens (README "excluding them changes no result"; method of the 29-11-2026 check declared before it was run): the
passes flagged by the main variant are dropped and three headline quantities recomputed, full set vs reduced set:
(a) Spearman of the player decision score (mean Dturn per passer, profile_pass_scores_v9) over the profiled passers of
profiles/profiles_Dturn.csv; (b) share of passes whose best option by EV changes with turn time (as step5_v9_turn crit4:
passes with >= STEP5_V9_MIN_K option or receiver rows, argmax of EV_ev of step5v5 vs step5v9), reduced minus full;
(c) profiled passers whose t_cluster interval excludes the mean of the player means, reduced minus full. CI: paired
match bootstrap (STEP5_BOOT_B, STEP5_SEED, percentile at STEP5_CI_LEVEL), both sets recomputed on the same resample.
"""
import _paths  # noqa: F401  (sys.path: pipeline/, pipeline/lib/, src/)
import argparse
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from scipy.stats import t as tdist

from analytics_cup import params as P
from analytics_cup.config import OUTPUT_DIR
from analytics_cup.loaders import load_match
from analytics_cup.tracking import coordinate_step, tracking_arrays

CACHE = OUTPUT_DIR / "cache"
KEY = ["match_id", "event_id"]
LAG = int(round(P.STEP5_V77_TURN_S.value * P.TRACKING_FPS.value))
COS_MAX = float(np.cos(np.radians(P.STEP5_V77_TURN_DEG.value)))


@dataclass(frozen=True)
class Variant:
    name: str
    free_m: float
    inside_only: bool


VARIANTS = (Variant("main", P.STEP5_V77_FREE_M.value, True),
            Variant("sens: radius", P.STEP5_V77_FREE_M_SENS.value, True),
            Variant("sens: out-of-pitch frames kept", P.STEP5_V77_FREE_M.value, False))


def pass_frames() -> pd.DataFrame:
    diag = pd.read_parquet(CACHE / "step3v7_pass_diag.parquet", columns=KEY)
    p1 = pd.read_parquet(CACHE / "step1c_passes.parquet", columns=KEY + ["frame"])
    bf = pd.read_parquet(CACHE / "step3v5_ball_frames.parquet", columns=KEY + ["k"])
    for t in (diag, p1, bf):
        t["event_id"] = t["event_id"].astype(str)
    b = diag.merge(p1, on=KEY, how="left", validate="one_to_one")
    assert b["frame"].notna().all(), "pass without a contact frame"
    out = bf.merge(b, on=KEY, how="inner", validate="many_to_one")
    assert out[KEY].drop_duplicates().shape[0] == len(diag), "pass without ball frames"
    return out.sort_values(KEY + ["k"], kind="stable").reset_index(drop=True)


def ball_geometry(f: pd.DataFrame) -> pd.DataFrame:
    """Per ball frame: raw ball x, y, ball detected, nearest present player distance, inside the pitch."""
    parts = []
    for mid, g in f.groupby("match_id", sort=True):
        ta = tracking_arrays(int(mid))
        mt = load_match(int(mid))
        fr = g["frame"].to_numpy(int) + g["k"].to_numpy(int)
        ball = ta.ball[fr, :2]
        rel = ta.xy[fr] - ball[:, None, :].astype(np.float32)
        d = np.hypot(rel[..., 0], rel[..., 1])
        present = np.isfinite(d)
        mind = np.where(present.any(1), np.min(np.where(present, d, np.inf), 1), np.nan)
        inside = (np.abs(ball[:, 0]) <= mt["pitch_length"] / 2) & (np.abs(ball[:, 1]) <= mt["pitch_width"] / 2)
        parts.append(g[KEY + ["k"]].assign(bx=ball[:, 0], by=ball[:, 1], bdet=ta.ball_detected[fr], mind=mind,
                                           inside=inside, step=coordinate_step(ta.ball[:, :2])))
    return pd.concat(parts, ignore_index=True)


def turns(x: np.ndarray, y: np.ndarray, step: float) -> tuple[np.ndarray, np.ndarray]:
    """Frames k with a defined heading at k and k + LAG, and the cosine of the angle between the two headings."""
    n = len(x)
    if n < LAG + 2:
        return np.zeros(0, int), np.zeros(0)
    k = np.arange(n - LAG - 1)
    u = np.stack([x[k + 1] - x[k], y[k + 1] - y[k]], 1)
    v = np.stack([x[k + LAG + 1] - x[k + LAG], y[k + LAG + 1] - y[k + LAG]], 1)
    nu, nv = np.hypot(*u.T), np.hypot(*v.T)
    ok = (nu >= step / 2) & (nv >= step / 2)
    cos = (u[ok] * v[ok]).sum(1) / (nu[ok] * nv[ok])
    return k[ok], cos


def scan(g: pd.DataFrame) -> list[dict]:
    """Turn windows (heading turn beyond STEP5_V77_TURN_DEG) of one pass with their nearest-player and pitch flags."""
    x, y = g["bx"].to_numpy(float), g["by"].to_numpy(float)
    k, cos = turns(x, y, float(g["step"].iloc[0]))
    md, ins, det = g["mind"].to_numpy(float), g["inside"].to_numpy(bool), g["bdet"].to_numpy(bool)
    rows = []
    for kk, c in zip(k[cos < COS_MAX], cos[cos < COS_MAX]):
        w = slice(kk, kk + LAG + 2)
        rows.append({"k_turn": int(kk), "turn_deg": float(np.degrees(np.arccos(np.clip(c, -1, 1)))),
                     "min_dist": float(np.min(md[w])) if np.isfinite(md[w]).all() else np.nan,
                     "dist_missing": not np.isfinite(md[w]).all(), "inside": bool(ins[w].all()),
                     "ball_undetected": not det[w].all()})
    return rows


def share_ci(flag: np.ndarray, match: np.ndarray) -> tuple[float, float, float]:
    u, inv = np.unique(match, return_inverse=True)
    num = np.bincount(inv, weights=flag.astype(float), minlength=len(u))
    den = np.bincount(inv, minlength=len(u)).astype(float)
    rng = np.random.default_rng(P.STEP5_SEED.value)
    C = np.stack([np.bincount(rng.integers(0, len(u), len(u)), minlength=len(u)) for _ in range(P.STEP5_BOOT_B.value)])
    reps = (C @ num) / (C @ den)
    a = (1 - P.STEP5_CI_LEVEL.value) / 2
    lo, hi = np.quantile(reps, [a, 1 - a])
    return float(num.sum() / den.sum()), float(lo), float(hi)


def main() -> None:
    geo = ball_geometry(pass_frames())
    passes = geo[KEY].drop_duplicates().reset_index(drop=True)
    tw = []
    for key, g in geo.groupby(KEY, sort=False):
        tw += [dict(zip(KEY, key), **r) for r in scan(g)]
    tw = pd.DataFrame(tw, columns=KEY + ["k_turn", "turn_deg", "min_dist", "dist_missing", "inside", "ball_undetected"])
    rows, flags = [], {}
    for v in VARIANTS:
        sel = tw[tw["inside"]] if v.inside_only else tw
        hit = sel[sel["min_dist"] > v.free_m]
        first = hit.drop_duplicates(KEY)
        flags[v.name] = first.set_index(KEY)
        f = pd.MultiIndex.from_frame(passes).isin(flags[v.name].index)
        share, lo, hi = share_ci(f, passes["match_id"].to_numpy())
        rows.append({"variant": v.name, "free_m": v.free_m, "turn_deg": P.STEP5_V77_TURN_DEG.value,
                     "turn_s": P.STEP5_V77_TURN_S.value, "inside_pitch_only": v.inside_only, "n_passes": len(passes),
                     "n_flagged": int(f.sum()), "share": share, "lo": lo, "hi": hi,
                     "share_flagged_with_undetected_ball": float(first["ball_undetected"].mean()) if len(first) else np.nan,
                     "share_turn_windows_distance_missing": float(sel["dist_missing"].mean()) if len(sel) else np.nan})
    summary = pd.DataFrame(rows)
    summary.to_csv(OUTPUT_DIR / "step5_ball_fault_summary.csv", index=False)
    out = pd.concat([fl.reset_index() for fl in flags.values()]).drop_duplicates(KEY)
    out = out[KEY + ["k_turn", "turn_deg", "min_dist", "inside", "ball_undetected"]].set_index(KEY)
    for name, fl in flags.items():
        out[f"flag {name}"] = out.index.isin(fl.index)
    out.reset_index().sort_values(KEY).to_csv(OUTPUT_DIR / "step5_ball_fault_passes.csv", index=False)
    print(summary.to_string(index=False))


def player_cells(ps: pd.DataFrame, players: np.ndarray, matches: np.ndarray, keep: np.ndarray,
                 col: str = "Dturn") -> tuple[np.ndarray, np.ndarray]:
    """(players, matches) sums and counts of col over the kept passes of the listed passers."""
    pi = pd.Series(np.arange(len(players)), index=players)
    mi = pd.Series(np.arange(len(matches)), index=matches)
    y = ps[col].to_numpy(float)
    ok = keep & ps["passer_id"].isin(players).to_numpy() & np.isfinite(y)
    c = pi.loc[ps.loc[ok, "passer_id"]].to_numpy() * len(matches) + mi.loc[ps.loc[ok, "match_id"]].to_numpy()
    shape = (len(players), len(matches))
    s = np.bincount(c, weights=y[ok], minlength=shape[0] * shape[1]).reshape(shape)
    n = np.bincount(c, minlength=shape[0] * shape[1]).reshape(shape).astype(float)
    return s, n


def t_cluster(s: np.ndarray, n: np.ndarray, w: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Player means with match weights w (bootstrap multiplicities), their match-clustered t interval and validity
    (two or more matches)."""
    alpha = 1 - P.STEP5_CI_LEVEL.value
    sw, nw = s @ w, n @ w
    with np.errstate(invalid="ignore", divide="ignore"):
        th = sw / nw
        u = np.where(n > 0, s - th[:, None] * n, 0.0)
        m = (n > 0).astype(float) @ w
        se = np.sqrt(m / (m - 1) * ((u ** 2) @ w)) / nw
        q = tdist.ppf(1 - alpha / 2, m - 1)
    valid = (m >= 2) & np.isfinite(th) & np.isfinite(se)
    return th, th - q * se, th + q * se, valid


def n_excluding_mean(th: np.ndarray, lo: np.ndarray, hi: np.ndarray, valid: np.ndarray) -> int:
    mu = th[valid].mean()
    return int((((lo > mu) | (hi < mu)) & valid).sum())


def turn_changes() -> pd.DataFrame:
    """Per pass with >= STEP5_V9_MIN_K option or receiver rows: whether the argmax of EV changes with turn time."""
    k3 = KEY + ["player_id"]
    a = pd.read_parquet(CACHE / "step5v5_option_outputs.parquet", columns=k3 + ["is_option", "is_receiver", "EV_ev"])
    b = pd.read_parquet(CACHE / "step5v9_option_outputs.parquet", columns=k3 + ["EV_ev"]).rename(columns={"EV_ev": "EV9"})
    for t in (a, b):
        t["event_id"] = t["event_id"].astype(str)
    o = a.merge(b, on=k3, validate="one_to_one")
    o = o[o["is_option"].astype(bool) | o["is_receiver"].astype(bool)]
    rows = [(m, e, bool(g["EV_ev"].to_numpy().argmax() != g["EV9"].to_numpy().argmax()))
            for (m, e), g in o.groupby(KEY, sort=False) if len(g) >= P.STEP5_V9_MIN_K.value]
    return pd.DataFrame(rows, columns=KEY + ["chg"])


def sens() -> pd.DataFrame:
    fl = pd.read_csv(OUTPUT_DIR / "step5_ball_fault_passes.csv", dtype={"event_id": str})
    flagged = fl.loc[fl["flag main"].astype(bool), KEY].assign(flag=True)
    ps = pd.read_parquet(CACHE / "profile_pass_scores_v9.parquet", columns=KEY + ["passer_id", "Dturn"])
    ps["event_id"] = ps["event_id"].astype(str)
    ps = ps.merge(flagged, on=KEY, how="left", validate="one_to_one")
    ps["flag"] = ps["flag"].notna()
    players = np.sort(pd.read_csv(OUTPUT_DIR / "profiles" / "profiles_Dturn.csv")["passer_id"].to_numpy())
    matches = np.sort(ps["match_id"].unique())
    keep = ~ps["flag"].to_numpy()
    s1, n1 = player_cells(ps, players, matches, np.ones(len(ps), bool))
    s2, n2 = player_cells(ps, players, matches, keep)
    chg = turn_changes().merge(ps[KEY + ["flag"]], on=KEY, how="left")
    chg["flag"] = chg["flag"].eq(True)
    mi = pd.Series(np.arange(len(matches)), index=matches)
    cm = mi.loc[chg["match_id"]].to_numpy()
    y, nf = chg["chg"].to_numpy(float), ~chg["flag"].to_numpy()
    num_f, den_f = np.bincount(cm, y, len(matches)), np.bincount(cm, minlength=len(matches)).astype(float)
    num_r, den_r = np.bincount(cm[nf], y[nf], len(matches)), np.bincount(cm[nf], minlength=len(matches)).astype(float)

    def quantities(w: np.ndarray) -> tuple[float, float, float, int, int]:
        t1, l1, h1, v1 = t_cluster(s1, n1, w)
        t2, l2, h2, v2 = t_cluster(s2, n2, w)
        ok = v1 & v2
        return (float(spearmanr(t1[ok], t2[ok])[0]), (w @ num_f) / (w @ den_f), (w @ num_r) / (w @ den_r),
                n_excluding_mean(t1, l1, h1, v1), n_excluding_mean(t2, l2, h2, v2))

    pt = quantities(np.ones(len(matches)))
    rng = np.random.default_rng(P.STEP5_SEED.value)
    boot = np.array([quantities(w) for w in rng.multinomial(len(matches), np.full(len(matches), 1 / len(matches)),
                                                           size=P.STEP5_BOOT_B.value).astype(float)])
    a = (1 - P.STEP5_CI_LEVEL.value) / 2

    def q(x: np.ndarray) -> np.ndarray:
        return np.quantile(x, [a, 1 - a])

    common = dict(n_flagged=int(ps["flag"].sum()), n_passes=len(ps), n_players=len(players), boot_b=len(boot),
                  ci_level=P.STEP5_CI_LEVEL.value)
    rows = [dict(quantity="player decision score Spearman, full vs without flagged passes", full=np.nan,
                 reduced=np.nan, observed=pt[0], ci_lo=q(boot[:, 0])[0], ci_hi=q(boot[:, 0])[1], **common),
            dict(quantity="share of passes whose best option changes with turn time, without - full", full=pt[1],
                 reduced=pt[2], observed=pt[2] - pt[1], ci_lo=q(boot[:, 2] - boot[:, 1])[0],
                 ci_hi=q(boot[:, 2] - boot[:, 1])[1], **common),
            dict(quantity="profiled passers whose interval excludes the mean, without - full", full=pt[3],
                 reduced=pt[4], observed=pt[4] - pt[3], ci_lo=q(boot[:, 4] - boot[:, 3])[0],
                 ci_hi=q(boot[:, 4] - boot[:, 3])[1], **common)]
    return pd.DataFrame(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=("flags", "sens"), default="flags")
    if ap.parse_args().stage == "sens":
        out = sens()
        out.to_csv(OUTPUT_DIR / "step5_ball_fault_sens.csv", index=False)
        print(out.to_string(index=False))
    else:
        main()
