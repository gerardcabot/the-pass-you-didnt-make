"""WHERE aim options: aim points scored as extra rows of the v1.0 option table, through the API Mode 2 code path of
one match (pipeline/newmatch_inputs.py) and the run's model bundle; nothing is fitted.

Process environment: OUTPUT_DIR / CACHE_DIR = a copy of the match's Mode 2 scratch run folder
(<run>/mode2_raw/<match>/outputs, written by evaluate_new_match; never the run folder itself, the chain's loggers append
to it), OPENDATA_DIR = its opendata folder. The match is scored with its own fold's models, as in the run.

An aim row is the option row of a candidate receiver j (same pass state, same players, same receiver column) with
  anchor (ax, ay)     the receiving point of the row geometry: x, y, dist, angle, trajectory-prior features, the v6
                      static features (lane, goal-side count, passer velocity along the pass), the incoming-ball angle
                      of f and the turn direction of the delay nodes. v1.0 options: anchor = receiver position.
  P centres           per trajectory (cx, cy, T) of the fold record's destination kernel q (P with turn delay, v6
                      layer, Platt). v1.0: the q centre of the receiver (p + kappa v T).
  V centres           per trajectory (cx, cy, T) of the full record's q, whose expected destination, flight time and
                      trajectory class (p_lofted pi vs p_ground (1 - pi)) build the V states and f's lofted flag
                      (v1.0 rule of the non-chosen options).
  v_fold              True: the V destination is the fold record's expected destination (v1.0 rule of the chosen option).
  scale               multiplies the q scales of both records (kernel bracket rho; 1 = v1.0).
A lattice aim at X: anchor = X, both centres = X with T = t0 + |X - ball| / v_ball per trajectory, v_fold False.
EV = f (P V_s + (1 - P) V_l) + (1 - f) V_ne with the formula of analytics_cup.newmatch.fold_table.
"""
import _paths  # noqa: F401  (sys.path: pipeline/, pipeline/lib/, src/)
import json
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd

from analytics_cup import newmatch as N
from analytics_cup import params as P
from analytics_cup.config import OUTPUT_DIR

CC = OUTPUT_DIR / "cache"
KEYS, OKEYS = N.KEYS, N.OKEYS
TRAJS = ("ground", "lofted")
CENTRE_COLS = [f"{s}_{c}_{tr}" for s in ("pc", "vc") for tr in TRAJS for c in ("x", "y", "T")]


def s_eid(d: pd.DataFrame) -> pd.DataFrame:
    d = d.copy()
    d["event_id"] = d["event_id"].astype(str)
    return d


@dataclass
class Match:
    match_id: int
    fold: int
    bundle: N.Bundle
    o: pd.DataFrame
    ex: pd.DataFrame
    ctx: dict
    r_fold: dict
    r_full: dict
    theta: np.ndarray
    platt: dict
    tmodel: object
    orient: pd.DataFrame
    passes: pd.DataFrame
    v6_base: pd.DataFrame
    vin: pd.DataFrame
    players: pd.DataFrame
    m2: dict
    m3: dict
    motion: dict
    feas_offset: dict
    modules: dict


def load_match(bundle_dir: str) -> Match:
    bundle = N.load_bundle(bundle_dir, verify=False)
    import step3v9_turn as T9
    qc = T9.lazy_v7()
    v4, v2 = qc.v4, qc.v4.v2
    v2.FROZEN = bundle.pickle(P.API_BUNDLE_CTX_FILE.value)
    qc.v6.v5.write_credible()
    av = s_eid(v4.avail_features())
    qc.v3.prepare()
    o, ex, ctx, _ = T9.setup()
    mids = o["match_id"].unique()
    if len(mids) != 1:
        raise RuntimeError(f"scratch option frame holds matches {sorted(mids)}, expected one")
    mid = int(mids[0])
    k = bundle.folds[mid]
    slim = bundle.pickle("cache/step3v8_v7slim.pkl")
    st = json.loads(bundle.path(f"cache/step3v9_state{k}.json").read_text(encoding="utf-8"))
    ps = s_eid(pd.read_parquet(CC / "step1c_passes.parquet", columns=KEYS + ["passer_x", "passer_y", "ball_x", "ball_y"]))
    vin = av.drop_duplicates(KEYS)[KEYS + ["vin_x", "vin_y", "one_touch"]].rename(columns={"one_touch": "one_touch_av"})
    import step4_value as S4
    import step5_feasibility as F
    import step3v6_pass_success as v6
    return Match(match_id=mid, fold=k, bundle=bundle, o=o.reset_index(drop=True), ex=s_eid(ex), ctx=ctx, r_fold=slim[("C", "cv5", k)],
                 r_full=slim[("C", "full", "all")], theta=np.asarray(st["theta"]["main"]), platt=st["platt"]["main"],
                 tmodel=bundle.pickle("cache/step3v9_tmodel.pkl")["final"],
                 orient=s_eid(pd.read_parquet(CC / "orient_passer_contact.parquet")), passes=ps,
                 v6_base=qc.v6.V6F, vin=vin, players=pd.read_parquet(CC / "step1c_players.parquet"),
                 m2=bundle.pickle("cache/step4_models3.pkl")[k], m3=bundle.pickle("cache/step4_models_v3.pkl")[k],
                 motion=bundle.pickle(f"cache/step4_motion_model_f{k}.pkl"),
                 feas_offset=json.loads(bundle.path("cache/step4_v3_feas.json").read_text(encoding="utf-8")),
                 modules=dict(T9=T9, qc=qc, v4=v4, v3=qc.v3, v6=v6, S4=S4, F=F))


def q_centres(M: Match, rows: pd.DataFrame, record: dict) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    v4 = M.modules["v4"]
    F = v4.q_inputs(rows)
    out = {}
    for tr in TRAJS:
        cx, cy, T, *_ = v4.q_geometry(record["q"][tr]["theta"], F, M.ctx["ballp"]["flight"][tr])
        out[tr] = (cx, cy, T)
    return out


def point_centres(M: Match, rows: pd.DataFrame, ax: np.ndarray, ay: np.ndarray) -> dict[str, tuple[np.ndarray, ...]]:
    bx, by = rows["bx"].to_numpy(float), rows["by"].to_numpy(float)
    out = {}
    for tr in TRAJS:
        t0, vb = M.ctx["ballp"]["flight"][tr]
        out[tr] = (np.asarray(ax, float), np.asarray(ay, float), t0 + np.hypot(ax - bx, ay - by) / vb)
    return out


def anchor_geometry(M: Match, rows: pd.DataFrame, ax: np.ndarray, ay: np.ndarray) -> pd.DataFrame:
    """Option rows `rows` with the receiving point moved to (ax, ay): x, y, dist and angle from the passer, and every
    point feature of the trajectory prior (log_dist, lane_log_opp, fwd_cos, rec_x, rec_abs_y); the other prior features
    (is_header, one_touch, press_log_dist) are pass-level."""
    f = rows.reset_index(drop=True).copy()
    f["x"] = np.asarray(ax).astype(f["x"].dtype)
    f["y"] = np.asarray(ay).astype(f["y"].dtype)
    pp = f[KEYS].assign(event_id=f["event_id"].astype(str)).merge(M.passes, on=KEYS, how="left")
    dx, dy = f["x"] - pp["passer_x"].to_numpy(), f["y"] - pp["passer_y"].to_numpy()
    f["dist"] = np.hypot(dx, dy)
    f["angle"] = np.degrees(np.arctan2(dy, dx))
    return M.modules["v3"].receiver_point_features(f, M.ctx["PA"])


def aim_frame(M: Match, rows: pd.DataFrame, ax: np.ndarray, ay: np.ndarray, pc: dict, vc: dict, v_fold: np.ndarray,
              scale: np.ndarray, first_oidx: int) -> pd.DataFrame:
    """Option rows `rows` (of M.o) turned into aim rows: anchor geometry recomputed, centres and scale attached, a new
    oidx per row (first_oidx, first_oidx + 1, ...)."""
    f = anchor_geometry(M, rows, ax, ay)
    f["oidx"] = first_oidx + np.arange(len(f), dtype=np.int64)
    for s, c in (("pc", pc), ("vc", vc)):
        for tr in TRAJS:
            for i, nm in enumerate(("x", "y", "T")):
                f[f"{s}_{nm}_{tr}"] = np.asarray(c[tr][i], float)
    f["v_fold"] = np.asarray(v_fold, bool)
    f["q_scale"] = np.asarray(scale, float)
    return f


def dest_aim(M: Match, record: dict, prefix: str) -> object:
    v4 = M.modules["v4"]

    class DestAim(v4.DestQFixed):
        def all_nodes(self, frame, core=P.V4_Q_CORE_NODES.value, tail=P.V4_Q_TAIL_NODES.value):
            centres = {tr: tuple(frame[f"{prefix}_{c}_{tr}"].to_numpy(float) for c in ("x", "y", "T")) for tr in TRAJS}
            return v4.node_table(frame, self.qth, self.ballp, self.trajs, core, tail, centres,
                                 frame["q_scale"].to_numpy(float))
    return DestAim(record["q"], record["dn"], M.ctx["ballp"], record["spec"]["trajs"], record["spec"].get("out"))


def static_rows(M: Match, f: pd.DataFrame) -> pd.DataFrame:
    v6 = M.modules["v6"]
    passes = pd.read_parquet(v6.CACHE / "step1_passes.parquet", columns=KEYS + ["ball_z_pre", "ball_z", "frame"])
    S = v6.build_static(f, M.ctx["PA"], passes, anchor=(f["x"].to_numpy(), f["y"].to_numpy()))
    S = S.set_index("oidx")
    S["layer_icpt"] = np.float32(1.0)
    return S[M.v6_base.columns]


def delay_nodes(M: Match, f: pd.DataFrame) -> np.ndarray:
    T9 = M.modules["T9"]
    op = s_eid(f[OKEYS + ["x", "y"]]).merge(M.orient, on=KEYS, how="left")
    nodes, _ = T9.nodes_for(op, M.tmodel, "face_n", True, P.STEP3_V9_SEED.value)
    return nodes


def p_success(M: Match, f: pd.DataFrame, nodes: np.ndarray) -> np.ndarray:
    T9, v6, qc = M.modules["T9"], M.modules["v6"], M.modules["qc"]
    ext = pd.concat([M.v6_base, static_rows(M, f)])
    v6.V6F = qc.v6.V6F = ext
    try:
        return T9.opt_predict(M.r_fold, f, M.ctx, M.theta, M.platt, nodes, dest=dest_aim(M, M.r_fold, "pc"))
    finally:
        v6.V6F = qc.v6.V6F = M.v6_base


def no_delay_pred(M: Match, f: pd.DataFrame, record: dict, prefix: str) -> pd.DataFrame:
    v4, v6, qc = M.modules["v4"], M.modules["v6"], M.modules["qc"]
    ext = pd.concat([M.v6_base, static_rows(M, f)])
    v6.V6F = qc.v6.V6F = ext
    try:
        return v4.predict_cal(f.reset_index(drop=True), dest_aim(M, record, prefix), record, M.ctx)
    finally:
        v6.V6F = qc.v6.V6F = M.v6_base


def v_destination(M: Match, f: pd.DataFrame) -> pd.DataFrame:
    """Expected destination, flight time and trajectory class of the V states per aim row."""
    full = no_delay_pred(M, f, M.r_full, "vc")
    pil = full["pi_lofted"].to_numpy()
    lof = pil * full["p_lofted_raw"].to_numpy() > (1 - pil) * full["p_ground_raw"].to_numpy()
    dx, dy = full["exp_x"].to_numpy(float), full["exp_y"].to_numpy(float)
    T = np.where(lof, f["vc_T_lofted"], f["vc_T_ground"]).astype(float)
    vf = f["v_fold"].to_numpy(bool)
    if vf.any():
        fo = no_delay_pred(M, f[vf], M.r_fold, "pc")
        dx[vf], dy[vf] = fo["exp_x"].to_numpy(float), fo["exp_y"].to_numpy(float)
        T[vf] = np.where(lof[vf], f.loc[vf, "pc_T_lofted"], f.loc[vf, "pc_T_ground"])
    return pd.DataFrame({"dest_x_v2": dx, "dest_y_v2": dy, "dest_T_v2": T, "traj": np.where(lof, "lofted", "ground")})


def values(M: Match, f: pd.DataFrame, vd: pd.DataFrame) -> pd.DataFrame:
    """V_success (V3), V_loss (-V2 of the iii loss state of step4 stage_hypo3) and V_not_executed (-V2 of feas_iii)."""
    S4 = M.modules["S4"]
    op = s_eid(f[OKEYS]).join(vd)
    op = op.merge(M.passes[KEYS + ["ball_x", "ball_y"]], on=KEYS, how="left")
    op["opt_row"] = np.arange(len(op))
    op["fold"] = M.fold
    E, e, rs, gk, half = S4.v3_state_inputs(op, M.players)
    r = np.arange(len(op))
    succ = S4.v3_succ_states(op, r, E, e, rs, gk, half, M.motion, M.fold)
    feas = S4.v3_feas_states(op, r, E, e, rs, gk, half, M.motion, M.fold, M.feas_offset)["feas_iii"]
    x = S4.v3_fold_rows(op, r, E, e, rs, half)
    d32 = op[["dest_x_v2", "dest_y_v2"]].to_numpy(np.float32)
    mv = S4.move_players(E, x["er"], x["rr"], d32.astype(float), x["T"], x["lof"], x["b0"], gk, M.motion)
    _, fl = S4.build_states(d32, mv["A"][1], mv["D"][1], x["rr"], x["hv"])
    base = list(S4.BASE)
    return pd.DataFrame({"v_success": M.m3["model"].predict(succ[M.m3["cols"]].to_numpy()),
                         "v_loss": -M.m2["model"].predict(fl[base].to_numpy()),
                         "v_not_executed": -M.m2["model"].predict(feas[base].to_numpy())})


def p_executable(M: Match, f: pd.DataFrame, traj: np.ndarray) -> np.ndarray:
    F, v4 = M.modules["F"], M.modules["v4"]
    S = static_rows(M, f)
    g = s_eid(f[OKEYS + ["x", "y", "bx", "by"]]).merge(M.vin, on=KEYS, how="left")
    g["th_in"] = v4.incoming_angle(np.arctan2(g["y"] - g["by"], g["x"] - g["bx"]), g["vin_x"], g["vin_y"])
    g["one_touch"] = g["one_touch_av"]
    g["traj"] = traj
    for c in ["passer_v_along"] + [f"dp_{j:02d}" for j in range(22)] + [f"dl_{j:02d}" for j in range(22)]:
        g[c] = S[c].to_numpy()
    G = F.kern(F.geometry(g, len(g), 1), *P.STEP5_V5_H.value)
    return N.predict_f(M.bundle, M.fold, G).ravel()


def score(M: Match, f: pd.DataFrame) -> pd.DataFrame:
    """Components and EV of aim rows f (aim_frame), one chunk."""
    f = f.reset_index(drop=True)
    p = p_success(M, f, delay_nodes(M, f))
    vd = v_destination(M, f)
    v = values(M, f, vd)
    fx = p_executable(M, f, vd["traj"].to_numpy())
    out = f[OKEYS].reset_index(drop=True).join(vd).join(v)
    out["p_success"], out["p_executable"] = p, fx
    vs, vl, vne = (out[c].to_numpy(float) for c in ("v_success", "v_loss", "v_not_executed"))
    out["ev"] = fx * p * vs + fx * (1 - p) * vl + (1 - fx) * vne
    return out


def score_chunked(M: Match, f: pd.DataFrame, chunk: int) -> pd.DataFrame:
    return pd.concat([score(M, f.iloc[s:s + chunk]) for s in range(0, len(f), chunk)], ignore_index=True)


def option_rows(M: Match, keys: pd.DataFrame | None = None) -> pd.DataFrame:
    """v1.0 option rows (the step-5 option set: passes with one receiver), optionally restricted to passes `keys`."""
    o = M.o
    nrec = o.groupby(KEYS)["is_receiver"].transform("sum")
    o = o[nrec == 1]
    if keys is not None:
        o = s_eid(o).merge(s_eid(keys[KEYS].drop_duplicates()), on=KEYS)
    return o.sort_values(OKEYS).reset_index(drop=True)


def teammate_aims(M: Match, rows: pd.DataFrame, scale: float, first_oidx: int) -> pd.DataFrame:
    """Aim rows that put every option of `rows` at its v1.0 destination (anchor = receiver position, P / V centres =
    the fold / full record q centres, v1.0 V rule); with scale 1 they are the v1.0 options."""
    return aim_frame(M, rows, rows["x"].to_numpy(), rows["y"].to_numpy(), q_centres(M, rows, M.r_fold),
                     q_centres(M, rows, M.r_full), rows["is_receiver"].to_numpy(bool), np.full(len(rows), scale),
                     first_oidx)


def v10_table(M: Match) -> pd.DataFrame:
    c = pd.read_parquet(CC / P.API_NEWMATCH_COMPONENTS.value.format(fold=M.fold))
    return s_eid(N.fold_table(s_eid(c)))


def simulate_points(M: Match, R: dict) -> np.ndarray:
    """Raw physical control probability of every gathered player of the point rows R (fold physics, no turn delay,
    no miscontrol): (n, K), -1 for defenders."""
    v4 = M.modules["v4"]
    par = dict(M.r_fold["par"])
    play = {"mode": M.r_fold["spec"]["play"], **M.ctx["play"]}
    n, K = R["g_x"].shape
    pj = np.zeros((n, K))
    chunk = P.V2_CHUNK.value
    for s in range(0, n, chunk):
        sl = slice(s, min(s + chunk, n))
        wk = v4.Walk(par, R, M.ctx["ballp"], play, sl, v4.DT, P.V2_TAIL_SIGMAS.value, keep_hz=True)
        pc = np.zeros((wk.m, K))
        for w in wk.steps():
            pc[w.ix] += (w.S_ix * w.dtf * w.e).astype(float)[:, None] * w.hz
        pc += (wk.S / np.maximum(wk.H_end, np.float32(v4.EPS))).astype(float)[:, None] * wk.hz_end
        pj[sl] = np.where(R["g_att"][sl], pc, -1.0)
    return pj


def ball_time(M: Match, row: pd.DataFrame, px: np.ndarray, py: np.ndarray, tr: str) -> np.ndarray:
    t0, vb = M.ctx["ballp"]["flight"][tr]
    return t0 + np.hypot(np.asarray(px, float) - float(row["bx"].iloc[0]), np.asarray(py, float) - float(row["by"].iloc[0])) / vb


def receiver_control(M: Match, row: pd.DataFrame, px: np.ndarray, py: np.ndarray, tr: str) -> np.ndarray:
    """Raw physical control probability of the receiver of option row `row` at the point destinations (px, py),
    trajectory class tr (fold physics, no turn delay, point destination). The receiver is gathered as column 0 with the
    K - 1 players nearest the ball segment, exactly as in the v1.0 option rows."""
    n = len(px)
    dest = dict(opt=np.zeros(n, np.int64), traj=np.full(n, 1 if tr == "lofted" else 0, np.int8),
                tx=np.asarray(px, float), ty=np.asarray(py, float), T=ball_time(M, row, px, py, tr),
                is_feet=np.zeros(n, bool))
    R = M.modules["v3"].build_R(row.reset_index(drop=True), dest, M.ctx["PA"], [tr])
    out = np.empty(n)
    out[R["dest"]] = np.maximum(simulate_points(M, R)[:, 0], 0.0)
    return out


def release_prior(M: Match, row: pd.DataFrame, px: np.ndarray, py: np.ndarray) -> np.ndarray:
    """Trajectory prior pi_lofted (fold record) of a pass aimed at (px, py): known at release (point geometry and
    pass-level features only)."""
    f = row.loc[row.index.repeat(len(px))]
    return M.modules["v3"].traj_prior_apply(M.r_fold["pim"], anchor_geometry(M, f, px, py))


def lateness(M: Match, row: pd.DataFrame, cols: np.ndarray, px: np.ndarray, py: np.ndarray,
             lofted: np.ndarray) -> np.ndarray:
    """Receiver arrival (P's arrival clock, fold t_react / v_max) minus ball arrival at (px, py) for the receivers in PA
    columns cols, ball flight of the release-known trajectory class `lofted` per point (GATE amendment 1)."""
    import where_aim as W
    PA, pidx, par = M.ctx["PA"], int(row["pidx"].iloc[0]), M.r_fold["par"]
    vx, vy = np.nan_to_num(PA["vx"][pidx, cols].astype(float)), np.nan_to_num(PA["vy"][pidx, cols].astype(float))
    tb = np.where(lofted, ball_time(M, row, px, py, "lofted"), ball_time(M, row, px, py, "ground"))
    return W.receiver_lateness(par["t_react"], par["v_max"], PA["x"][pidx, cols].astype(float),
                               PA["y"][pidx, cols].astype(float), vx, vy, px, py, tb)


def screen(M: Match, rows: pd.DataFrame, X: np.ndarray, Y: np.ndarray) -> dict[str, np.ndarray]:
    """Best-placed receiver at every point. Candidates: every v1.0 option of the pass (non-offside or chosen), each
    simulated as the receiver of its own option row. Per candidate, P = mixture of the ground and lofted raw control
    with the release prior pi (v1.0 aggregation); the receiver is the argmax (ties: smallest player id); its
    trajectory class (v1.0 rule pi p_lofted > (1 - pi) p_ground) sets the ball flight of its lateness."""
    import where_aim as W
    X, Y = np.asarray(X, float), np.asarray(Y, float)
    cand, pi, pg, pl = candidate_controls(M, rows, X, Y)
    pm = W.mix_p(pi[:, None], pg, pl)
    ids, cols = cand["player_id"].to_numpy(), cand["col"].to_numpy(int)
    j = W.best_placed(pm, ids)
    r = np.arange(len(X))
    lof = W.lofted_class(pi, pg[r, j], pl[r, j])
    return dict(recv=ids[j], p=pm[r, j], late=lateness(M, cand, cols[j], X, Y, lof), lofted=lof, pi=pi, j=j)


def candidate_controls(M: Match, rows: pd.DataFrame, X: np.ndarray,
                       Y: np.ndarray) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
    """Eligible receivers of a pass (v1.0 options) with the release prior pi and their ground / lofted raw control at
    the points (X, Y): (cand, pi (n,), p_ground (n, k), p_lofted (n, k))."""
    import where_aim as W
    cand = rows[W.option_mask(rows)].reset_index(drop=True)
    pi = release_prior(M, cand.iloc[[0]], X, Y)
    pg = np.column_stack([receiver_control(M, cand.iloc[[j]], X, Y, "ground") for j in range(len(cand))])
    pl = np.column_stack([receiver_control(M, cand.iloc[[j]], X, Y, "lofted") for j in range(len(cand))])
    return cand, pi, pg, pl


def arrival_margin(M: Match, rows: pd.DataFrame, cols: np.ndarray, X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """First opponent arrival minus arrival of the receiver in PA column cols[i] at (X[i], Y[i]) (P's arrival clock)."""
    import where_v2 as V2
    PA, pidx, par = M.ctx["PA"], int(rows["pidx"].iloc[0]), M.r_fold["par"]
    args = [PA[c][pidx].astype(float) for c in ("x", "y", "vx", "vy")]
    out = np.empty(len(X))
    for c in np.unique(cols):
        i = np.flatnonzero(cols == c)
        out[i] = V2.defender_margin(par["t_react"], par["v_max"], *args, PA["is_attacker"][pidx], PA["valid"][pidx],
                                    int(c), np.asarray(X, float)[i], np.asarray(Y, float)[i])
    return out


def centre_offset(M: Match, cand: pd.DataFrame, j: np.ndarray, lofted: np.ndarray, X: np.ndarray,
                  Y: np.ndarray) -> np.ndarray:
    """Distance of each point from the v1.0 q-centre (fold record) of its receiver cand.iloc[j], trajectory class
    `lofted`."""
    qc = q_centres(M, cand, M.r_fold)
    cx = np.where(lofted, qc["lofted"][0][j], qc["ground"][0][j])
    cy = np.where(lofted, qc["lofted"][1][j], qc["ground"][1][j])
    return np.hypot(np.asarray(X, float) - cx, np.asarray(Y, float) - cy)


def point_features(M: Match, rows: pd.DataFrame, X: np.ndarray, Y: np.ndarray) -> dict[str, np.ndarray]:
    """Best-placed receiver screen (screen) plus the recalibration features of WHERE v2 at the points: offc (distance
    from the receiver's q-centre) and margin (first opponent arrival minus receiver arrival)."""
    import where_aim as W
    X, Y = np.asarray(X, float), np.asarray(Y, float)
    sc = screen(M, rows, X, Y)
    cand = rows[W.option_mask(rows)].reset_index(drop=True)
    cols = cand["col"].to_numpy(int)[sc["j"]]
    return dict(sc, offc=centre_offset(M, cand, sc["j"], sc["lofted"], X, Y), margin=arrival_margin(M, rows, cols, X, Y))


def teammate_features(M: Match, tm: pd.DataFrame) -> pd.DataFrame:
    """Recalibration features of scored teammate rows tm (OKEYS, col, traj from scoring) at their own v1.0 destination:
    the fold-record q-centre of the scored trajectory class; offc = 0 by definition."""
    import where_aim as W
    out = []
    for r in range(len(tm)):
        row = tm.iloc[[r]]
        tr = str(row["traj"].iloc[0])
        qc = q_centres(M, row, M.r_fold)[tr]
        X, Y = np.array([qc[0][0]]), np.array([qc[1][0]])
        pi = release_prior(M, row, X, Y)
        pg, pl = receiver_control(M, row, X, Y, "ground"), receiver_control(M, row, X, Y, "lofted")
        lof = np.array([tr == "lofted"])
        out.append(dict(praw=float(W.mix_p(pi, pg, pl)[0]), late=float(lateness(M, row, row["col"].to_numpy(int), X, Y, lof)[0]),
                        offc=0.0, margin=float(arrival_margin(M, row, row["col"].to_numpy(int), X, Y)[0])))
    return pd.DataFrame(out, index=tm.index)


def completed_passes(M: Match) -> pd.DataFrame:
    e = M.ex[M.ex["succ"] == 1].merge(s_eid(M.ctx["rc"][KEYS + ["x_rec_event", "y_rec_event"]]), on=KEYS)
    return e[e["x_rec_event"].notna()].drop_duplicates(KEYS).sort_values(KEYS).reset_index(drop=True)


def realised(M: Match) -> pd.DataFrame:
    """Completed executed passes with a reception point: travel distance from the ball and receiver lateness at the
    reception point with the release-known trajectory class (inputs of the learned R_max and q_late)."""
    import where_aim as W
    e = completed_passes(M)
    e = e[e["is_receiver"].astype(bool)].reset_index(drop=True)
    rows = []
    for i in range(len(e)):
        row = e.iloc[[i]]
        Dx, Dy = row["x_rec_event"].to_numpy(float), row["y_rec_event"].to_numpy(float)
        lof = W.lofted_class(release_prior(M, row, Dx, Dy), receiver_control(M, row, Dx, Dy, "ground"),
                             receiver_control(M, row, Dx, Dy, "lofted"))
        rows.append(dict(match_id=int(row["match_id"].iloc[0]), event_id=str(row["event_id"].iloc[0]), fold=M.fold,
                         travel=float(np.hypot(Dx[0] - float(row["bx"].iloc[0]), Dy[0] - float(row["by"].iloc[0]))),
                         late=float(lateness(M, row, row["col"].to_numpy(int), Dx, Dy, lof)[0])))
    return pd.DataFrame(rows)


def pitch_grid(L: float, Wd: float, h: float) -> tuple[np.ndarray, np.ndarray]:
    nx, ny = int(np.floor(L / 2 / h)), int(np.floor(Wd / 2 / h))
    return np.arange(-nx, nx + 1) * h, np.arange(-ny, ny + 1) * h


def lattice_aims(M: Match, rows: pd.DataFrame, X: np.ndarray, Y: np.ndarray, recv: np.ndarray, rho: float,
                 first_oidx: int) -> pd.DataFrame:
    """Aim rows at the points (X, Y) with the receivers recv (player ids of the option rows `rows`), kernel scale rho:
    anchor = both centres = the point, flight time per trajectory from the point, full-record V rule."""
    base = rows.set_index("player_id").loc[np.asarray(recv)].reset_index()
    c = point_centres(M, base, np.asarray(X, float), np.asarray(Y, float))
    return aim_frame(M, base, X, Y, c, c, np.zeros(len(base), bool), np.full(len(base), rho), first_oidx)


def variants(q_late: float, q_sens: dict[float, float]) -> dict[str, tuple[float, float | None]]:
    eps = P.WHERE_EPS_P.value
    out = {"on": (eps, q_late), "off": (eps, None), "half": (eps * 0.5, q_late)}
    out.update({f"q{q:g}": (eps, ql) for q, ql in q_sens.items()})
    return out


def variant_kernels(name: str) -> tuple[str, ...]:
    return tuple(dict(P.WHERE_KERNEL_RHO.value)) if name in ("on", "off", "half") else (P.WHERE_SCORING_KERNEL.value,)


def with_oidx(M: Match, f: pd.DataFrame) -> pd.DataFrame:
    f = f.reset_index(drop=True)
    f["oidx"] = int(M.v6_base.index.max()) + 1 + np.arange(len(f), dtype=np.int64)
    return f


def refine_nodes(n: int, shp: tuple[int, int], step: int) -> np.ndarray:
    i0, j0 = np.unravel_index(n, shp)
    a = np.arange(max(i0 - step + 1, 0), min(i0 + step, shp[0]))
    b = np.arange(max(j0 - step + 1, 0), min(j0 + step, shp[1]))
    return np.ravel_multi_index(np.meshgrid(a, b, indexing="ij"), shp).ravel()


def pass_aims(M: Match, keys: pd.DataFrame, rec_xy: tuple[float, float], rmax: float, q_late: float,
              q_sens: dict[float, float]) -> tuple[dict, pd.DataFrame]:
    """WHERE statistics of one pass: aim options on the pitch lattice (best-placed receiver); coarse aims fully scored
    at every kernel rho, then the fine neighbours of the best coarse aims per kernel and feasibility variant; argmax
    per kernel and variant; where-term against the best teammate option scored at the same rho and against v1.0."""
    import where_aim as W
    rho = dict(P.WHERE_KERNEL_RHO.value)
    rows = option_rows(M, keys)
    one = rows.iloc[[0]]
    L, Wd = float(one["pitch_L"].iloc[0]), float(one["pitch_W"].iloc[0])
    bx, by = float(one["bx"].iloc[0]), float(one["by"].iloc[0])
    h, step = P.WHERE_AIM_H_M.value, P.WHERE_AIM_COARSE_STEP.value
    gx, gy = pitch_grid(L, Wd, h)
    GX, GY = np.meshgrid(gx, gy, indexing="ij")
    shp = GX.shape
    X, Y = GX.ravel(), GY.ravel()
    sc = screen(M, rows, X, Y)
    var = variants(q_late, q_sens)
    feas = {v: W.feasible(X, Y, sc["p"], sc["late"], bx, by, L, Wd, rmax, e, ql) for v, (e, ql) in var.items()}
    ii, jj = np.unravel_index(np.arange(X.size), shp)
    coarse = np.logical_or.reduce(list(feas.values())) & (ii % step == 0) & (jj % step == 0)
    for fv in feas.values():
        if fv.any() and not (coarse & fv).any():
            coarse |= fv
    scored: dict[str, dict[int, tuple[float, float]]] = {k: {} for k in rho}

    def run(req: dict[str, np.ndarray], extra: list[pd.DataFrame]) -> pd.DataFrame:
        parts = list(extra)
        for k, nodes in req.items():
            if len(nodes):
                parts.append(lattice_aims(M, rows, X[nodes], Y[nodes], sc["recv"][nodes], rho[k], 0)
                             .assign(_k=k, _node=nodes, _kind="aim"))
        if not parts:
            return pd.DataFrame(columns=OKEYS + ["ev", "_k", "_kind"])
        f = with_oidx(M, pd.concat(parts, ignore_index=True))
        res = score_chunked(M, f, P.WHERE_BATCH_AIMS.value)
        for c in ("_k", "_node", "_kind"):
            res[c] = f[c].to_numpy()
        for k, node, ev, p in res.loc[res["_kind"] == "aim", ["_k", "_node", "ev", "p_success"]].itertuples(index=False):
            scored[k][int(node)] = (float(ev), float(p))
        return res[res["_kind"] == "team"]

    cn = np.flatnonzero(coarse)
    tm = run({k: cn for k in rho},
             [teammate_aims(M, rows, r, 0).assign(_k=k, _node=-1, _kind="team") for k, r in rho.items()])
    v1 = v10_table(M).merge(s_eid(keys[KEYS].drop_duplicates()), on=KEYS)
    ev_best_v1 = W.best_option_ev(v1["ev"].to_numpy(), v1["is_option"].to_numpy(bool))
    tm = tm.merge(s_eid(rows[OKEYS + ["offside", "is_receiver"]]), on=OKEYS, how="left", validate="many_to_one")
    tm_opt = W.option_mask(tm)
    up = tm[tm["_k"] == "up"].merge(v1[OKEYS + ["ev"]], on=OKEYS, suffixes=("", "_v1"))
    out: dict = dict(match_id=int(one["match_id"].iloc[0]), event_id=str(one["event_id"].iloc[0]), fold=M.fold,
                     player_id=int(rows.loc[rows["is_receiver"].astype(bool), "player_id"].iloc[0]),
                     ev_best_v1=ev_best_v1, accept_max_abs_dev=float(np.abs(up["ev"] - up["ev_v1"]).max()),
                     n_nodes=int(X.size), n_coarse=int(coarse.sum()), h=h, q_late=q_late, rmax=rmax)
    for k in rho:
        kk = (tm["_k"] == k).to_numpy()
        out[f"ev_best_team_{k}"] = W.best_option_ev(tm.loc[kk, "ev"].to_numpy(), tm_opt[kk])

    want: dict[str, set[int]] = {k: set() for k in rho}
    for v in var:
        cand = np.flatnonzero(coarse & feas[v])
        for k in variant_kernels(v):
            if not len(cand):
                continue
            evs = np.array([scored[k][int(n)][0] for n in cand])
            for n in cand[np.argsort(-evs)[:P.WHERE_AIM_REFINE_TOP.value]]:
                nb = refine_nodes(int(n), shp, step)
                want[k].update(int(x) for x in nb[feas[v][nb]] if int(x) not in scored[k])
    run({k: np.array(sorted(s), dtype=np.int64) for k, s in want.items()}, [])

    for v in var:
        fv = feas[v]
        out[f"{v}_n_feas"] = int(fv.sum())
        out[f"{v}_status"] = "ok" if fv.any() else "no_feasible"
        if not fv.any():
            continue
        edge = W.edge_mask(fv.reshape(shp)).ravel()
        out[f"{v}_edge_share_feasible"] = float(edge[fv].mean())
        for k in variant_kernels(v):
            cand = np.array([n for n in scored[k] if fv[n]], dtype=np.int64)
            evs = np.array([scored[k][int(n)][0] for n in cand])
            n = int(cand[int(np.argmax(evs))])
            out.update({f"{v}_{k}_ev_aim": float(evs.max()), f"{v}_{k}_aim_idx": n, f"{v}_{k}_aim_x": float(X[n]),
                        f"{v}_{k}_aim_y": float(Y[n]), f"{v}_{k}_aim_edge": bool(edge[n]),
                        f"{v}_{k}_aim_late": float(sc["late"][n]), f"{v}_{k}_aim_praw": float(sc["p"][n]),
                        f"{v}_{k}_aim_p": scored[k][n][1], f"{v}_{k}_aim_recv": int(sc["recv"][n]),
                        f"{v}_{k}_aim_lofted": bool(sc["lofted"][n]),
                        f"{v}_{k}_where_term": W.where_term(float(evs.max()), out[f"ev_best_team_{k}"]),
                        f"{v}_{k}_where_term_v1": W.where_term(float(evs.max()), ev_best_v1)})

    Dx, Dy = np.array([rec_xy[0]]), np.array([rec_xy[1]])
    sD = screen(M, rows, Dx, Dy)
    rec_id = rows.loc[rows["is_receiver"].astype(bool), "player_id"].iloc[0]
    out.update(D_late=float(sD["late"][0]), D_praw=float(sD["p"][0]), D_lofted=bool(sD["lofted"][0]),
               D_best_placed=bool(sD["recv"][0] == rec_id),
               **{f"D_feas_{v}": bool(W.feasible(Dx, Dy, sD["p"], sD["late"], bx, by, L, Wd, rmax, e, ql)[0])
                  for v, (e, ql) in var.items()})
    out.update({f"n_scored_{k}": len(s) for k, s in scored.items()})
    nodes = pd.DataFrame([(k, n, ev, p) for k, s in scored.items() for n, (ev, p) in s.items()],
                         columns=["kernel", "node", "ev", "p_success"])
    return out, nodes


FEATURE_COLS = ["praw", "late", "offc", "margin"]


def with_recal(res: pd.DataFrame, recal: tuple[np.ndarray, tuple[str, ...]] | None) -> pd.DataFrame:
    import where_v2 as V2
    if recal is None:
        return res.assign(p_v2=res["p_success"].to_numpy(float), ev_v2=res["ev"].to_numpy(float))
    return V2.recalibrate_nodes(res, recal[0], recal[1])


def pass_nodes(M: Match, keys: pd.DataFrame, rec_xy: tuple[float, float],
               masks: Callable[[pd.DataFrame, dict], dict[str, np.ndarray]], kernels: tuple[str, ...], mode: str,
               recal: tuple[np.ndarray, tuple[str, ...]] | None) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    """WHERE v2 per pass: the full lattice screen (best-placed receiver and point features of every node), the scored
    aim nodes and the scored teammate rows with all EV components, P (C7, kernel) and p_v2 / ev_v2 (recalibrated with
    `recal` = (beta, spec), identity if None). masks(screen, pass geometry) returns boolean lattice masks; "score" is
    the scoring set. mode "all" scores every node of "score"; mode "refine" scores its coarse nodes and the fine
    neighbours of the WHERE_AIM_REFINE_TOP best coarse nodes (by ev_v2) of every other mask."""
    rho_all = dict(P.WHERE_KERNEL_RHO.value)
    rho = {k: rho_all[k] for k in kernels}
    rows = option_rows(M, keys)
    one = rows.iloc[[0]]
    L, Wd = float(one["pitch_L"].iloc[0]), float(one["pitch_W"].iloc[0])
    h, step = P.WHERE_AIM_H_M.value, P.WHERE_AIM_COARSE_STEP.value
    gx, gy = pitch_grid(L, Wd, h)
    GX, GY = np.meshgrid(gx, gy, indexing="ij")
    shp = GX.shape
    X, Y = GX.ravel(), GY.ravel()
    pf = point_features(M, rows, X, Y)
    screen_df = pd.DataFrame(dict(node=np.arange(X.size), X=X, Y=Y, recv=pf["recv"], praw=pf["p"], late=pf["late"],
                                  lofted=pf["lofted"], offc=pf["offc"], margin=pf["margin"], ix=np.unravel_index(
                                      np.arange(X.size), shp)[0], iy=np.unravel_index(np.arange(X.size), shp)[1]))
    geo = dict(bx=float(one["bx"].iloc[0]), by=float(one["by"].iloc[0]), L=L, Wd=Wd, shape=shp)
    masks = masks(screen_df, geo)
    score = masks["score"]
    ii, jj = screen_df["ix"].to_numpy(), screen_df["iy"].to_numpy()
    first = np.flatnonzero(score) if mode == "all" else np.flatnonzero(score & (ii % step == 0) & (jj % step == 0))
    if mode != "all":
        for nm, fv in masks.items():
            if fv.any() and not np.isin(np.flatnonzero(fv), first).any():
                first = np.union1d(first, np.flatnonzero(fv))
    scored: dict[str, pd.DataFrame] = {}

    def run(req: dict[str, np.ndarray], team: bool) -> pd.DataFrame:
        parts = []
        if team:
            parts += [teammate_aims(M, rows, r, 0).assign(_k=k, _node=-1, _kind="team") for k, r in rho.items()]
        for k, nodes in req.items():
            if len(nodes):
                parts.append(lattice_aims(M, rows, X[nodes], Y[nodes], pf["recv"][nodes], rho[k], 0)
                             .assign(_k=k, _node=nodes, _kind="aim"))
        if not parts:
            return pd.DataFrame()
        f = with_oidx(M, pd.concat(parts, ignore_index=True))
        res = score_chunked(M, f, P.WHERE_BATCH_AIMS.value)
        for c in ("_k", "_node", "_kind"):
            res[c] = f[c].to_numpy()
        res["col"] = f["col"].to_numpy()
        aim = (res["_kind"] == "aim").to_numpy()
        nd = res.loc[aim, "_node"].to_numpy(int)
        for c in FEATURE_COLS:
            res.loc[aim, c] = screen_df[c].to_numpy()[nd]
        if team:
            tm = res[~aim]
            first_k = tm[tm["_k"] == next(iter(rho))][OKEYS + ["traj"]]
            tr = s_eid(rows).merge(s_eid(first_k), on=OKEYS, how="inner").reset_index(drop=True)
            tf = teammate_features(M, tr)
            tf.index = tr["player_id"].to_numpy()
            for c in FEATURE_COLS:
                res.loc[~aim, c] = tf.loc[res.loc[~aim, "player_id"].to_numpy(), c].to_numpy()
        return with_recal(res, recal)

    first_res = run({k: first for k in rho}, True)
    team = first_res[first_res["_kind"] == "team"]
    for k in rho:
        scored[k] = first_res[(first_res["_kind"] == "aim") & (first_res["_k"] == k)]
    if mode != "all":
        want: dict[str, set[int]] = {k: set() for k in rho}
        for nm, fv in masks.items():
            if nm == "score":
                continue
            for k in rho:
                s = scored[k]
                s = s[fv[s["_node"].to_numpy(int)]]
                for n in s.sort_values("ev_v2", ascending=False)["_node"].head(P.WHERE_AIM_REFINE_TOP.value):
                    nb = refine_nodes(int(n), shp, step)
                    want[k].update(int(x) for x in nb[fv[nb]] if int(x) not in set(scored[k]["_node"]))
        more = run({k: np.array(sorted(s), dtype=np.int64) for k, s in want.items()}, False)
        if len(more):
            for k in rho:
                scored[k] = pd.concat([scored[k], more[more["_k"] == k]], ignore_index=True)
    nodes = pd.concat([team] + [scored[k] for k in rho], ignore_index=True)
    nodes = nodes.rename(columns={"_k": "kernel", "_node": "node", "_kind": "kind"})
    nodes = nodes.merge(s_eid(rows[OKEYS + ["offside", "is_receiver"]]), on=OKEYS, how="left")
    Dx, Dy = np.array([rec_xy[0]]), np.array([rec_xy[1]])
    pD = point_features(M, rows, Dx, Dy)
    rec = dict(match_id=int(one["match_id"].iloc[0]), event_id=str(one["event_id"].iloc[0]), fold=M.fold,
               player_id=int(rows.loc[rows["is_receiver"].astype(bool), "player_id"].iloc[0]), pitch_L=L, pitch_W=Wd,
               bx=float(one["bx"].iloc[0]), by=float(one["by"].iloc[0]), nx=shp[0], ny=shp[1], h=h, mode=mode,
               D_x=float(rec_xy[0]), D_y=float(rec_xy[1]), D_recv=int(pD["recv"][0]), D_praw=float(pD["p"][0]),
               D_late=float(pD["late"][0]), D_offc=float(pD["offc"][0]), D_margin=float(pD["margin"][0]),
               n_scored=int(sum(len(s) for s in scored.values())))
    keep = ["kind", "kernel", "node", "player_id", "col", "offside", "is_receiver"] + FEATURE_COLS + SCORE_COLS + ["p_v2", "ev_v2"]
    return rec, screen_df, nodes[keep]


def observed_destinations(M: Match) -> pd.DataFrame:
    """Executed passes of the option set with their observed destination D: the reception point if completed, else
    the start of the next event (pass end point); passes without either are left out."""
    e = M.ex[M.ex["is_receiver"].astype(bool)].merge(option_rows(M)[KEYS].drop_duplicates(), on=KEYS)
    e = e.merge(s_eid(M.ctx["rc"][KEYS + ["x_rec_event", "y_rec_event"]]).drop_duplicates(KEYS), on=KEYS, how="left")
    nx = s_eid(pd.read_parquet(CC / "step3v5_next_possession.parquet", columns=KEYS + ["n1_x", "n1_y"]))
    e = e.merge(nx.drop_duplicates(KEYS), on=KEYS, how="left")
    done = (e["succ"] == 1) & e["x_rec_event"].notna()
    e["Dx"] = np.where(done, e["x_rec_event"], e["n1_x"])
    e["Dy"] = np.where(done, e["y_rec_event"], e["n1_y"])
    return e[e["Dx"].notna() & e["Dy"].notna() & e["succ"].notna()].drop_duplicates(KEYS).sort_values(KEYS) \
        .reset_index(drop=True)


def observed_destination_aims(M: Match, limit: int, seed: int) -> pd.DataFrame:
    """K2a' rows (GATE amendment 3): every executed pass scored as an aim option centred at its observed destination D,
    best-placed receiver, rho = 1; with the C7 P of the chosen v1.0 option for the reported dLL."""
    e = observed_destinations(M)
    if limit:
        e = e.iloc[np.sort(np.random.default_rng(seed).choice(len(e), min(limit, len(e)), replace=False))] \
            .reset_index(drop=True)
    parts, info = [], []
    for i in range(len(e)):
        row = e.iloc[[i]]
        rows = option_rows(M, row)
        Dx, Dy = row["Dx"].to_numpy(float), row["Dy"].to_numpy(float)
        sc = screen(M, rows, Dx, Dy)
        parts.append(lattice_aims(M, rows, Dx, Dy, sc["recv"], 1.0, 0))
        info.append(dict(recv=int(sc["recv"][0]), p_raw=float(sc["p"][0]), lofted=bool(sc["lofted"][0])))
    if not parts:
        return pd.DataFrame(columns=KEYS + ["succ", "Dx", "Dy", "p_aim", "p_c7"])
    f = with_oidx(M, pd.concat(parts, ignore_index=True))
    sc = score_chunked(M, f, P.WHERE_BATCH_AIMS.value)
    v1 = v10_table(M)
    c7 = v1[v1["chosen"].astype(bool)][KEYS + ["p_success"]].rename(columns={"p_success": "p_c7"})
    out = e[KEYS + ["player_id", "succ", "Dx", "Dy"]].join(pd.DataFrame(info))
    out["p_aim"] = sc["p_success"].to_numpy(float)
    ch = option_rows(M, e)
    ch = ch[ch["is_receiver"].astype(bool) & ch["traj_obs"].isin(TRAJS)].reset_index(drop=True)
    obs = s_eid(ch[KEYS]).assign(p_c7_obs=c7_observed_trajectory(M, ch))
    return out.merge(c7, on=KEYS, how="left").merge(obs, on=KEYS, how="left")


def initial_direction(M: Match, keys: pd.DataFrame) -> pd.DataFrame:
    """Initial ball direction of executed passes, the v4 rule (step3v4 initial_direction): first tracked frame at least
    V4_DIR_MIN_TRAVEL_M from the pass point and before the next possession. KEYS + theta (NaN when never that far)."""
    k = s_eid(keys[KEYS + ["bx", "by"]].drop_duplicates(KEYS))
    bf = s_eid(pd.read_parquet(CC / "step3v5_ball_frames.parquet", columns=KEYS + ["k", "x", "y"]))
    bf = bf.merge(k, on=KEYS)
    bf = bf[(bf["k"] > 0) & bf["x"].notna()]
    nl = s_eid(pd.read_parquet(CC / "step3v5_ball_flight.parquet", columns=KEYS + ["next_pp_lag_frames"]))
    bf = bf.merge(nl, on=KEYS)
    bf = bf[(np.hypot(bf["x"] - bf["bx"], bf["y"] - bf["by"]) >= P.V4_DIR_MIN_TRAVEL_M.value)
            & (bf["k"] < bf["next_pp_lag_frames"])]
    f = bf.sort_values(KEYS + ["k"]).groupby(KEYS, as_index=False).head(1)
    f = f.assign(theta=np.arctan2(f["y"] - f["by"], f["x"] - f["bx"]))
    return k[KEYS].merge(f[KEYS + ["theta"]], on=KEYS, how="left")


def intended_destinations(M: Match) -> pd.DataFrame:
    """Executed passes of the option set with their outcome-free intended destination D_int: the intended receiver's
    q-centre (fold record, observed trajectory class) projected on the initial ball direction. Passes without a direction,
    with an unknown trajectory class or whose ray does not point at the receiver (projection < V4_DIR_MIN_TRAVEL_M)
    get NaN; the reason is in `int_status`."""
    import where_v2 as V2
    e = observed_destinations(M)
    ch = option_rows(M, e)
    ch = ch[ch["is_receiver"].astype(bool)].drop_duplicates(KEYS).reset_index(drop=True)
    ch = ch.merge(initial_direction(M, ch), on=KEYS, how="left").merge(e[KEYS + ["Dx", "Dy"]], on=KEYS, how="left")
    known = ch["traj_obs"].isin(TRAJS).to_numpy()
    qc = q_centres(M, ch, M.r_fold)
    lof = (ch["traj_obs"] == "lofted").to_numpy()
    cx, cy = np.where(lof, qc["lofted"][0], qc["ground"][0]), np.where(lof, qc["lofted"][1], qc["ground"][1])
    th = ch["theta"].to_numpy(float)
    Dx, Dy, s = V2.ray_destination(ch["bx"].to_numpy(float), ch["by"].to_numpy(float), np.nan_to_num(th), cx, cy,
                                   P.V4_DIR_MIN_TRAVEL_M.value)
    status = np.where(~np.isfinite(th), "no_direction", np.where(~known, "traj_unknown",
                                                                 np.where(np.isfinite(Dx), "ok", "ray_misses_receiver")))
    ok = status == "ok"
    return ch[KEYS + ["player_id", "succ", "traj_obs", "Dx", "Dy"]].assign(
        Dx_int=np.where(ok, Dx, np.nan), Dy_int=np.where(ok, Dy, np.nan), ray_s=s, theta=th, int_status=status)


SCORE_COLS = ["p_success", "p_executable", "v_success", "v_loss", "v_not_executed", "ev", "traj"]


def score_points(M: Match, keys: pd.DataFrame, X: np.ndarray, Y: np.ndarray, rho: float) -> pd.DataFrame:
    """One aim per pass (keys row i at (X[i], Y[i])): point features (best-placed receiver) and the scored components
    of the aim option at kernel scale rho."""
    feats, parts = [], []
    for i in range(len(keys)):
        rows = option_rows(M, keys.iloc[[i]])
        f = point_features(M, rows, X[[i]], Y[[i]])
        feats.append({k: f[k][0] for k in ("recv", "p", "late", "lofted", "offc", "margin")})
        parts.append(lattice_aims(M, rows, X[[i]], Y[[i]], f["recv"], rho, 0))
    if not parts:
        return pd.DataFrame(columns=["recv", "praw", "late", "lofted", "offc", "margin"] + SCORE_COLS)
    sc = score_chunked(M, with_oidx(M, pd.concat(parts, ignore_index=True)), P.WHERE_BATCH_AIMS.value)
    return pd.DataFrame(feats).rename(columns={"p": "praw"}).join(sc[SCORE_COLS])


def destination_table(M: Match, limit: int, seed: int) -> pd.DataFrame:
    """WHERE v2 `dest` rows: every executed pass of the option set scored as an aim (best-placed receiver, rho = 1) at its
    intended destination D_int (pt = "int", the training and K2a'' point) and at its observed destination (pt = "obs",
    the K2a' point of amendment 3, reported only)."""
    e = intended_destinations(M)
    if limit:
        e = e.iloc[np.sort(np.random.default_rng(seed).choice(len(e), min(limit, len(e)), replace=False))] \
            .reset_index(drop=True)
    out = []
    for pt, cx, cy in (("int", "Dx_int", "Dy_int"), ("obs", "Dx", "Dy")):
        q = e[e[cx].notna() & e[cy].notna()].reset_index(drop=True)
        s = score_points(M, q, q[cx].to_numpy(float), q[cy].to_numpy(float), 1.0)
        out.append(q[KEYS + ["player_id", "succ", "traj_obs", "int_status"]].assign(pt=pt, X=q[cx].to_numpy(float),
                                                                                    Y=q[cy].to_numpy(float)).join(s))
    miss = e[e["int_status"] != "ok"][KEYS + ["player_id", "succ", "traj_obs", "int_status"]].assign(pt="int")
    ch = option_rows(M, e)
    ch = ch[ch["is_receiver"].astype(bool) & ch["traj_obs"].isin(TRAJS)].reset_index(drop=True)
    obs = s_eid(ch[KEYS]).assign(p_c7_obs=c7_observed_trajectory(M, ch)) if len(ch) else \
        pd.DataFrame(columns=KEYS + ["p_c7_obs"])
    return pd.concat(out + [miss], ignore_index=True).merge(obs, on=KEYS, how="left")


def c7_observed_trajectory(M: Match, frame: pd.DataFrame) -> np.ndarray:
    """K2b: calibrated C7 P (fold record: v6 layer and Platt of v1.0, no turn delay as in the inherited K2b) with the
    q-integrated raw P of the observed trajectory class in place of the pi mixture."""
    import where_aim as W
    v4, v6 = M.modules["v4"], M.modules["qc"].v6
    base = v6._predict5

    def observed(fr: pd.DataFrame, *a: object, **k: object) -> pd.DataFrame:
        res = base(fr, *a, **k)
        res["p_raw"] = W.observed_trajectory_raw(res["p_ground_raw"].to_numpy(), res["p_lofted_raw"].to_numpy(),
                                                 fr["traj_obs"].to_numpy())
        return res
    v6._predict5 = observed
    try:
        pr = v4.predict_cal(frame.reset_index(drop=True), v4.dest_of_fit(M.r_fold, M.ctx), M.r_fold, M.ctx)
    finally:
        v6._predict5 = base
    return pr["p_cal"].to_numpy(float)
