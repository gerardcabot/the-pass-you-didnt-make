"""WHERE v2 gate statistics from the per-pass files of where_v2_pretest (aims) and the dest files. Every gating interval
is CR2 cluster-robust (clusters = matches) with a t reference on G - 1 df (where_v2.cr2_mean, calibration_slope_cr2)."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import where_aim as W
import where_v2 as V2
from analytics_cup import params as P

KEY = ["match_id", "event_id"]
GATING = ("K1'", "K2a''", "K2b", "K3", "K5", "N1")


def read_dir(folder: Path) -> pd.DataFrame:
    files = sorted(folder.glob("*.parquet"))
    return pd.concat([pd.read_parquet(p) for p in files], ignore_index=True) if files else pd.DataFrame()


def match_map(maps: dict | None, match_id: int) -> dict | None:
    if maps is None:
        return None
    return maps["lomo"].get(str(int(match_id)), maps["frozen"])


def apply_map(nodes: pd.DataFrame, beta: np.ndarray | None, spec: tuple[str, ...]) -> pd.DataFrame:
    if beta is None:
        return nodes.assign(p_v2=nodes["p_success"].to_numpy(float), ev_v2=nodes["ev"].to_numpy(float))
    return V2.recalibrate_nodes(nodes, beta, spec)


def masks_of(scr: pd.DataFrame, rec: pd.Series, support: dict | None) -> dict[str, np.ndarray]:
    import where_v2_pretest as WP2
    geo = dict(bx=float(rec["bx"]), by=float(rec["by"]), L=float(rec["pitch_L"]), Wd=float(rec["pitch_W"]))
    return WP2.lattice_masks(float(rec["rmax"]), float(rec["q_late"]), support)(scr, geo)


def edge_cause(n: int, shp: tuple[int, int], fv: np.ndarray, off: np.ndarray, scr: pd.DataFrame,
               support: dict | None, q_late: float) -> str:
    """Which conditions exclude the infeasible 4-neighbours of an edge node: 'geometry_or_praw' (outside pitch, R_max or
    raw control < EPS_P), else the lateness / support condition that fails ('late', 'offc', 'praw_support'); several
    joined by '+'."""
    i, j = np.unravel_index(n, shp)
    causes = set()
    for a, b in ((i - 1, j), (i + 1, j), (i, j - 1), (i, j + 1)):
        if not (0 <= a < shp[0] and 0 <= b < shp[1]):
            causes.add("geometry_or_praw")
            continue
        m = int(np.ravel_multi_index((a, b), shp))
        if fv[m]:
            continue
        if not off[m]:
            causes.add("geometry_or_praw")
            continue
        late, offc, praw = (float(scr[c].to_numpy()[m]) for c in ("late", "offc", "praw"))
        if support is None:
            causes.add("late" if late > q_late else "other")
            continue
        if late > support["late_hi"]:
            causes.add("late")
        if offc > support["offc_hi"]:
            causes.add("offc")
        if praw < support["praw_lo"]:
            causes.add("praw_support")
    return "+".join(sorted(causes))


def pass_stats(rec: pd.Series, scr: pd.DataFrame, nodes: pd.DataFrame, support: dict | None,
               kernels: tuple[str, ...]) -> dict:
    """Per pass and kernel: best teammate EV (v1.0 options, p_v2), argmax aim per variant (gate / off / half) with its
    EV, node, edge flag and lateness, where-term, and the feasibility of the reception point under the gate."""
    import where_v2_pretest as WP2
    scr = scr.sort_values("node").reset_index(drop=True)
    shp = (int(rec["nx"]), int(rec["ny"]))
    mk = masks_of(scr, rec, support)
    out = {c: rec[c] for c in KEY}
    for k in kernels:
        t = nodes[(nodes["kind"] == "team") & (nodes["kernel"] == k)]
        out[f"ev_team_{k}"] = W.best_option_ev(t["ev_v2"].to_numpy(float), W.option_mask(t)) if len(t) else np.nan
        a = nodes[(nodes["kind"] == "aim") & (nodes["kernel"] == k)]
        nd, ev = a["node"].to_numpy(int), a["ev_v2"].to_numpy(float)
        for v in ("gate", "off", "half"):
            fv = mk[v]
            ok = fv[nd]
            out[f"{v}_status"] = "ok" if ok.any() else "no_feasible"
            if not ok.any():
                continue
            edge = W.edge_mask(fv.reshape(shp)).ravel()
            i = int(np.argmax(np.where(ok, ev, -np.inf)))
            n = int(nd[i])
            out[f"{v}_{k}_edge_cause"] = edge_cause(n, shp, fv, mk["off"], scr, support,
                                                    float(rec["q_late"])) if edge[n] else ""
            out.update({f"{v}_{k}_ev_aim": float(ev[i]), f"{v}_{k}_node": n, f"{v}_{k}_edge": bool(edge[n]),
                        f"{v}_edge_share": float(edge[fv].mean()), f"{v}_{k}_late": float(scr["late"].to_numpy()[n]),
                        f"{v}_{k}_p_v2": float(a["p_v2"].to_numpy()[i]), f"{v}_{k}_praw": float(scr["praw"].to_numpy()[n]),
                        f"{v}_{k}_where_term": float(ev[i]) - out[f"ev_team_{k}"]})
    D = pd.DataFrame(dict(X=[rec["D_x"]], Y=[rec["D_y"]], praw=[rec["D_praw"]], late=[rec["D_late"]], offc=[rec["D_offc"]]))
    geo = dict(bx=float(rec["bx"]), by=float(rec["by"]), L=float(rec["pitch_L"]), Wd=float(rec["pitch_W"]))
    out["D_feas_gate"] = bool(WP2.lattice_masks(float(rec["rmax"]), float(rec["q_late"]), support)(D, geo)["gate"][0])
    out["late_ref"], out["late_expected"] = WP2.late_reference(float(rec["q_late"]), support)
    return out


def clusters(d: pd.DataFrame) -> np.ndarray:
    """Cluster of every row: (match, period) as in WHEN v2; the match alone where the period is unknown."""
    m = d["match_id"].to_numpy(np.int64)
    if "period" not in d:
        return m
    per = pd.to_numeric(d["period"], errors="coerce").to_numpy(float)
    return np.where(np.isfinite(per), m * 10 + np.nan_to_num(per).astype(np.int64), m)


def cr2_row(name: str, kern: str, x: np.ndarray, cl: np.ndarray, rule: str | None) -> tuple:
    est, lo, hi = V2.cr2_mean(x, cl)
    ok = None if rule is None else {"excl0": bool(lo > 0 or hi < 0), "lo_le0": bool(lo <= 0),
                                    "contains0": bool(lo <= 0 <= hi)}[rule]
    return (name, kern, est, lo, hi, len(x), int(len(np.unique(cl))), ok)


def k1_rows(d: pd.DataFrame, kernels: tuple[str, ...], seed: int) -> list[tuple]:
    import where_pretest as WP
    rows = []
    for t, suffix in [(P.WHERE_K1_MATCH_TOL_M.value, "")] + [(s, f"_tol{s:g}") for s in P.WHERE_K1_MATCH_TOL_SENS.value]:
        j = WP.placebo_pairs(d.rename(columns={}), t, seed)
        i = np.flatnonzero(j >= 0)
        rows.append((f"K1'_n_matched{suffix}", "", float(len(i)), np.nan, np.nan, len(d), 0, None))
        for k in kernels:
            wt = d[f"gate_{k}_where_term"].to_numpy(float)
            x = wt[i] - wt[j[i]]
            ok = np.isfinite(x)
            if ok.sum() < 2:
                rows.append((f"K1'_real_minus_placebo{suffix}", k, np.nan, np.nan, np.nan, int(ok.sum()), 0,
                             None if suffix else False))
                continue
            rows.append(cr2_row(f"K1'_real_minus_placebo{suffix}", k, x[ok], clusters(d)[i][ok],
                                None if suffix else "excl0"))
    return rows


def pass_table(out: Path, maps: dict | None, kernels: tuple[str, ...]) -> pd.DataFrame:
    rec = read_dir(out / "aims" / "rec")
    res = []
    spec = tuple(maps["spec"]) if maps else ()
    for _, r in rec.iterrows():
        name = W.batch_path(Path(""), int(r["match_id"]), str(r["event_id"]), None, 0).name
        scr = pd.read_parquet(out / "aims" / "screen" / name)
        nodes = pd.read_parquet(out / "aims" / "nodes" / name)
        mp = match_map(maps, int(r["match_id"]))
        if bool(r["identity"]):
            nodes = apply_map(nodes, None if mp is None else np.asarray(mp["beta"]), spec)
        support = None if mp is None else mp["support"]
        s = pass_stats(r, scr, nodes, support, kernels)
        s.update({c: r[c] for c in ("passer_id", "team_id", "player_id", "x_att", "abs_y", "q_late", "period") if c in r})
        res.append(s)
    return pd.DataFrame(res).sort_values(KEY).reset_index(drop=True)


def dest_rows(dest: pd.DataFrame, maps: dict | None) -> list[tuple]:
    """K2a'' (gating) at the intended destination with P_v2 from each match's map; K2a' at the observed destination and
    K2b_v2 reported; K2b (C7 at the chosen option, observed trajectory) gating as in amendment 3."""
    rows = []
    spec = tuple(maps["spec"]) if maps else ()
    for pt, name, gate in (("int", "K2a''", True), ("obs", "K2a'_observed_destination", False)):
        d = dest[(dest["pt"] == pt)].dropna(subset=["p_success", "succ"]).reset_index(drop=True)
        if not len(d):
            continue
        p = d["p_success"].to_numpy(float).copy()
        if maps is not None:
            for m in d["match_id"].unique():
                i = (d["match_id"] == m).to_numpy()
                mp = match_map(maps, int(m))
                X = V2.recal_design(dict(p=p[i], praw=d.loc[i, "praw"].to_numpy(float), late=d.loc[i, "late"].to_numpy(float),
                                         offc=d.loc[i, "offc"].to_numpy(float), margin=d.loc[i, "margin"].to_numpy(float)), spec)
                p[i] = V2.recal_apply(np.asarray(mp["beta"]), X)
        y, cl = d["succ"].to_numpy(float), clusters(d)
        s = V2.calibration_slope_cr2(p, y, cl)
        s_ok = bool(s[1] <= 1.1 and s[2] >= 0.9)
        c = cr2_row(f"{name}_citl_mean_succ_minus_p", "", y - p, cl, "contains0")
        rows.append((f"{name}_slope", "", *s, len(d), int(len(np.unique(cl))), s_ok if gate else None))
        rows.append(c if gate else (*c[:-1], None))
        rows.append((name, "", np.nan, np.nan, np.nan, len(d), int(len(np.unique(cl))), (s_ok and bool(c[-1])) if gate else None))
    if "p_c7_obs" in dest:
        d = dest[dest["pt"] == "int"].dropna(subset=["p_c7_obs", "succ"]).drop_duplicates(KEY)
        if len(d):
            cl = clusters(d)
            s = V2.calibration_slope_cr2(d["p_c7_obs"].to_numpy(float), d["succ"].to_numpy(float), cl)
            rows.append(("K2b", "", *s, len(d), int(len(np.unique(cl))), bool(s[1] <= 1.1 and s[2] >= 0.9)))
    return rows


def gate_rows(d: pd.DataFrame, kernels: tuple[str, ...], seed: int) -> list[tuple]:
    cl = clusters(d)
    rows = k1_rows(d, kernels, seed)
    for k in kernels:
        ok = (d["gate_status"] == "ok").to_numpy()
        x = (d.loc[ok, f"gate_{k}_edge"].astype(float) - d.loc[ok, "gate_edge_share"]).to_numpy()
        rows.append(cr2_row("K3_edge_gate", k, x, cl[ok], "lo_le0"))
        ok = (d["off_status"] == "ok").to_numpy()
        x = (d.loc[ok, f"off_{k}_edge"].astype(float) - d.loc[ok, "off_edge_share"]).to_numpy()
        rows.append(cr2_row("K3_edge_off", k, x, cl[ok], None))
        x = ((d.loc[ok, f"off_{k}_late"] > d.loc[ok, "late_ref"]).astype(float) - d.loc[ok, "late_expected"]).to_numpy()
        rows.append(cr2_row("K3b_late_share_minus_expected", k, x, cl[ok], None))
        ok = (d["gate_status"] == "ok").to_numpy()
        rows.append(cr2_row("where_term", k, d.loc[ok, f"gate_{k}_where_term"].to_numpy(float), cl[ok], None))
        rows.append(cr2_row("argmax_p_v2", k, d.loc[ok, f"gate_{k}_p_v2"].to_numpy(float), cl[ok], None))
    fe = d["D_feas_gate"].astype(float).to_numpy()
    r = V2.cr2_mean(fe, cl)
    rows.append(("K5_D_feasible_gate", "", *r, len(d), int(len(np.unique(cl))), bool(r[0] >= 0.95 and r[1] >= 0.90)))
    kern = P.WHERE_SCORING_KERNEL.value if P.WHERE_SCORING_KERNEL.value in kernels else kernels[0]
    ok = ((d["gate_status"] == "ok") & (d["half_status"] == "ok")).to_numpy()
    same = (d.loc[ok, f"gate_{kern}_node"] == d.loc[ok, f"half_{kern}_node"]).astype(float).to_numpy()
    rel = float(np.abs(d.loc[ok, f"gate_{kern}_ev_aim"] - d.loc[ok, f"half_{kern}_ev_aim"]).mean()
                / d.loc[ok, f"gate_{kern}_ev_aim"].std())
    rows.append(("N1_argmax_same_half_eps", kern, float(same.mean()), np.nan, np.nan, int(ok.sum()), 0, None))
    rows.append(("N1_mean_abs_dEV_over_SD", kern, rel, np.nan, np.nan, int(ok.sum()), 0, None))
    rows.append(("N1", "", np.nan, np.nan, np.nan, int(ok.sum()), 0, bool(same.mean() >= 0.95 and rel < 0.02)))
    return rows


def verdict(rows: list[tuple], kernels: tuple[str, ...]) -> dict[str, bool | None]:
    t = pd.DataFrame(rows, columns=["criterion", "kernel", "estimate", "lo95", "hi95", "n", "G", "pass"])

    def flag(crit: str, ks: tuple[str, ...] = ("",)) -> bool | None:
        s = t[(t["criterion"] == crit) & t["kernel"].isin(ks)]
        if len(s) < len(ks) or s["pass"].isna().any():
            return None
        return bool(s["pass"].astype(bool).all())
    return {"K1'": flag("K1'_real_minus_placebo", kernels), "K2a''": flag("K2a''"), "K2b": flag("K2b"),
            "K3": flag("K3_edge_gate", kernels), "K5": flag("K5_D_feasible_gate"), "N1": flag("N1")}


def final(flags: dict[str, bool | None]) -> str:
    if any(flags.get(c) is None for c in GATING):
        return "INCOMPLETE"
    return "GO" if all(bool(flags[c]) for c in GATING) else "NO-GO"


def run_problems(rec: pd.DataFrame, dest: pd.DataFrame, matches: tuple[int, ...], kernels: tuple[str, ...]) -> list[str]:
    out = []
    if sorted(rec["match_id"].astype(int).unique()) != sorted(matches):
        out.append(f"aims matches {sorted(rec['match_id'].astype(int).unique())} != {sorted(matches)}")
    if rec["dev"].astype(bool).any() or rec["identity"].astype(bool).any():
        out.append("aims holds development (--dev-pairs / --identity) files")
    if (rec["mode"] != "refine").any() or set(rec["kernels"]) != {",".join(kernels)}:
        out.append("aims not scored in refine mode with every kernel")
    cnt = rec.groupby("match_id").agg(n=("event_id", "nunique"), want=("n_pass_list", "max"))
    if (cnt["n"] != cnt["want"]).any():
        out.append(f"aims incomplete: {cnt[cnt['n'] != cnt['want']].to_dict('index')}")
    if not len(dest) or sorted(dest["match_id"].astype(int).unique()) != sorted(matches) or (dest["limit"] != 0).any():
        out.append("dest files missing, partial or --limit")
    return out


def stage_summary(a: argparse.Namespace) -> None:
    maps = json.loads((a.out / "maps.json").read_text())
    kernels = tuple(a.kernels.split(",")) if a.kernels else tuple(dict(P.WHERE_KERNEL_RHO.value))
    d = pass_table(a.out, maps, kernels)
    dest = read_dir(a.out / "dest")
    matches = tuple(int(m) for m in P.WHERE_V2_MATCHES.value)
    dest = dest[dest["match_id"].isin(matches)] if len(dest) else dest
    rows = gate_rows(d, kernels, P.WHERE_SEED.value) + dest_rows(dest, maps)
    flags = verdict(rows, kernels)
    rec = read_dir(a.out / "aims" / "rec")
    problems = run_problems(rec, dest, matches, kernels)
    res = pd.DataFrame(rows, columns=["criterion", "kernel", "estimate", "lo95", "hi95", "n", "G", "pass"])
    vd = pd.DataFrame([(c, flags[c]) for c in GATING] + [("run_complete", "; ".join(problems) or True),
                                                         ("WHERE_v2", final(flags) if not problems else "INCOMPLETE")],
                      columns=["criterion", "pass"])
    W.atomic_write_parquet(res, a.out / "where_v2_summary.parquet")
    W.atomic_write_parquet(vd.astype({"pass": str}), a.out / "where_v2_verdict.parquet")
    W.atomic_write_parquet(d, a.out / "where_v2_passes.parquet")
    print(res.to_string(index=False))
    print(vd.to_string(index=False))
