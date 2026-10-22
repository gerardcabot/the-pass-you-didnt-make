"""Step 5 v3 review support: tracking animations + per-case numeric dissection for the questioned v3 cases.

Stages
  anim  : one GIF per case (real speed 10 fps + half-speed copy) in outputs/step5_review_v3/anim/, plus
          tracking diagnostics (defender-to-ball distance during flight) -> outputs/step5_v3_anim_track_diag.csv
  diag  : numeric dissection of the questioned options -> outputs/step5_v3_case_dissection.csv,
          location-vs-configuration test -> outputs/step5_v3_loc_vs_config.csv, and explicaciones.md
  page  : inserts the animations and explanation links into outputs/step5_review_v3/review_page.md (idempotent)

Raw tracking is rotated to the attacking frame with the passer team's attack_sign (x, y -> s*x, s*y) and checked
against the step1c player positions at the decision frame (assert below).
"""
import _paths  # noqa: F401  (sys.path: pipeline/, pipeline/lib/, src/)
import argparse
import gc
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "pipeline"))
from analytics_cup import loaders as L  # noqa: E402
from analytics_cup.tracking import tracking_arrays  # noqa: E402
import step5_gate as G  # noqa: E402  (constants + log/_es helpers of the v3cases stage)

OUT, CACHE, KEYS, MAIN = G.OUT, G.CACHE, G.KEYS, G.MAIN
RDIR = OUT / "step5_review_v3"
ADIR = RDIR / "anim"
CASES_CSV = OUT / "step5_v3_review_cases.csv"
TRACK_DIAG = OUT / "step5_v3_anim_track_diag.csv"
DISS_CSV = OUT / "step5_v3_case_dissection.csv"
LOC_CSV = OUT / "step5_v3_loc_vs_config.csv"

# ---- display / review constants (TABLE_ONLY: display; set by the review request, no effect on any result) ----
FPS = 10                 # tracking frame rate (data property)
PRE_S, POST_S = 3.0, 3.0  # window before the decision frame / after reception or loss (review request)
MAX_POST_FLIGHT_S = 6.0  # cap on flight length shown if the reception frame is missing
SLOWMO = 2               # half-speed copy
TRAIL = 8                # ball trail length in frames
PTRAIL = 10              # passer / receiver trail length in frames
DPI, FIGSIZE = 100, (8.6, 6.0)
# Questioned options per page section (attacker jerseys, defender jerseys), from the user's questions.
QUESTIONS = {"15": ([], [22]), "9": ([12, 15], [22]), "13": ([20], [27]), "5": ([10], [3]), "3": ([7], [23]),
             "8": ([9], []), "10": ([], [])}
EV_ORDER_CASES = ["3", "9", "1", "6", "7", "11", "v2-10"]  # page section 17 = "Caso v2-10"
COL = {"att": "#0072B2", "def": "#D55E00", "chosen": "#009E73", "best": "#E69F00", "q": "#CC79A7", "ball": "#FFD400"}
VERSION, OPT_PATH, EVN, NCOL = "v3", G.V3_OPT, MAIN, 96  # --version v4 switches to the v4 review set (configure)


def configure(version):
    """v4: cases, options and animations of the v4 review set (EV = final step 4 EV); v3 stays the default."""
    global VERSION, RDIR, ADIR, CASES_CSV, TRACK_DIAG, OPT_PATH, EVN, NCOL
    if version == "v4":
        VERSION, RDIR, OPT_PATH, EVN, NCOL = "v4", G.V4_RDIR, G.V4_OPT, G.V4_MAIN, 64
        ADIR, CASES_CSV, TRACK_DIAG = RDIR / "anim", OUT / "step5_v4_review_cases.csv", OUT / "step5_v4_anim_track_diag.csv"
    if version == "v5":  # same 15 cases as v4, v5 numbers (P_exec in place of f_rel)
        VERSION, RDIR, OPT_PATH, EVN, NCOL = "v5", G.V5_RDIR, G.V5_OPT, G.V4_MAIN, 64
        ADIR, CASES_CSV, TRACK_DIAG = RDIR / "anim", OUT / "step5_v5_review_cases.csv", OUT / "step5_v5_anim_track_diag.csv"


def load_cases():
    c = pd.read_csv(CASES_CSV, dtype={"case": str, "event_id": str})
    return c


def pass_context(cs):
    """Release / reception / next possession frames per case."""
    keys = cs[KEYS]
    p1 = pd.read_parquet(CACHE / "step1c_passes.parquet", columns=KEYS + ["frame", "frame_end", "attack_sign", "team_id",
                                                                          "player_targeted_id"]).merge(keys, on=KEYS)
    dg = pd.read_parquet(CACHE / "step3v7_pass_diag.parquet", columns=KEYS + ["rec_frame"]).merge(keys, on=KEYS)
    nx = pd.read_parquet(CACHE / "step3v5_next_possession.parquet",
                         columns=KEYS + ["n1_player", "n1_same_team", "n1_frame", "n1_start"]).merge(keys, on=KEYS)
    return p1.merge(dg, on=KEYS, how="left").merge(nx, on=KEYS, how="left").rename(columns={"frame": "dec_frame"})


def option_table(keys):
    o = pd.read_parquet(OPT_PATH, columns=KEYS + ["player_id", "is_receiver", "p", "p_raw", "f", "pi", "is_option",
                                                  "offside", f"EV_{EVN}", "EV_zone"]).merge(keys, on=KEYS)
    s3 = pd.read_parquet(CACHE / "step3v7_option_psuccess.parquet",
                         columns=KEYS + ["player_id", "dest_x", "dest_y", "dest_T", "traj", "tau_receiver_full",
                                         "tau_best_def_full", "p_ground_raw_full", "p_lofted_raw_full", "pi_lofted_full",
                                         "n_def_reach_full", "n_att_reach_full", "is_detected"]).merge(keys, on=KEYS)
    ov = pd.read_parquet(CACHE / "step4_option_values.parquet",
                         columns=KEYS + ["player_id", f"V_success_{MAIN}", f"V_loss_{MAIN}", "Zsmooth_succ_v2",
                                         "Zsmooth_loss_v2"]).merge(keys, on=KEYS)
    fe = pd.read_parquet(G.V3_FEAS).merge(keys, on=KEYS).drop(columns=["offside", "is_receiver", "fold"])
    return o.merge(s3, on=KEYS + ["player_id"], how="left").merge(ov, on=KEYS + ["player_id"], how="left").merge(
        fe, on=KEYS + ["player_id"], how="left")


def numbers(mid):
    m = L.load_match(int(mid))
    pt = L.players_table(m)
    return m, pt


# ============================================================================================ anim
def stage_anim(only=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mplsoccer import Pitch
    from PIL import Image
    ADIR.mkdir(parents=True, exist_ok=True)
    cs = load_cases()
    cs = cs[cs["case"].isin(only if only else (QUESTIONS if VERSION == "v3" else cs["case"]))].copy()
    ctx = pass_context(cs)
    cs = cs.merge(ctx.drop(columns=["team_id"]), on=KEYS, how="left", suffixes=("", "_c"))
    keys = cs[KEYS]
    opt = option_table(keys)
    pl = pd.read_parquet(CACHE / "step1c_players.parquet").merge(keys, on=KEYS)
    diag_rows = []
    for mid in cs["match_id"].unique():
        G.log(f"match {mid}: loading tracking")
        ta = tracking_arrays(int(mid))
        m, pt = numbers(mid)
        num = pt.set_index("player_id")["number"].to_dict()
        for rd in cs[cs["match_id"] == mid].to_dict("records"):
            case = rd["case"]
            G.log(f"case {case}: rendering")
            eid = rd["event_id"]
            o = opt[(opt["match_id"] == mid) & (opt["event_id"] == eid)]
            q = pl[(pl["match_id"] == mid) & (pl["event_id"] == eid)]
            passer, rec = int(rd["passer_id"]), int(rd["chosen_player"])
            pc = ta.col(passer)
            team = int(ta.team_ids[pc])
            dec = int(rd["dec_frame"])
            s = float(ta.attack_sign[(team, int(ta.period[dec]))])
            assert s == rd["attack_sign"], (s, rd["attack_sign"])
            # rotation check vs step1c positions at the decision frame
            err = []
            for t in q.itertuples(index=False):
                if int(t.player_id) in set(ta.player_ids):
                    xy = ta.xy[dec, ta.col(int(t.player_id))] * s
                    if np.isfinite(xy).all():
                        err.append(np.hypot(xy[0] - t.x, xy[1] - t.y))
            G.log(f"  rotation check: median |tracking*s - step1c| = {np.median(err):.3f} m (n={len(err)})")
            assert np.median(err) < 0.5, "attacking-frame rotation mismatch"
            release = int(rd["frame_end"]) if np.isfinite(rd["frame_end"]) else dec
            release = max(release, dec)
            end_ev = rd["rec_frame"] if rd["pass_outcome"] == "successful" and np.isfinite(rd["rec_frame"]) else (
                rd["n1_frame"] if np.isfinite(rd["n1_frame"]) else np.nan)
            if not np.isfinite(end_ev):
                end_ev = release + MAX_POST_FLIGHT_S * FPS
            end_ev = int(min(end_ev, release + MAX_POST_FLIGHT_S * FPS))
            per = ta.period[dec]
            f0 = int(dec - PRE_S * FPS)
            f1 = int(end_ev + POST_S * FPS)
            nxt = rd["n1_start"]
            fr = np.arange(f0, f1 + 1)
            fr = fr[(fr >= 0) & (fr < len(ta.frame))]
            fr = fr[ta.period[fr] == per]
            # outcome text
            if rd["pass_outcome"] == "successful":
                res = f"completado: lo recibe #{num.get(rec, '?')}"
            elif np.isfinite(rd["n1_player"]) and not bool(rd["n1_same_team"]):
                res = f"perdido: lo recupera/intercepta #{num.get(int(rd['n1_player']), '?')} (rival)"
            elif np.isfinite(rd["n1_player"]):
                res = f"fallido; siguiente posesión: #{num.get(int(rd['n1_player']), '?')} (mismo equipo)"
            else:
                res = "fallido (sin siguiente posesión: balón fuera o interrupción)"
            # option arrows
            pas_ = q[q["is_passer"]].iloc[0]
            best = int(rd[f"best_player_{EVN}"])
            qa, qd = QUESTIONS[case] if VERSION == "v3" else ([], [])
            att_team_ids = set(ta.player_ids[ta.team_ids == team])
            jer = {int(r.player_id): int(r.number) for r in pt.itertuples() if np.isfinite(r.number)}
            qopt = [p for p, n in jer.items() if n in qa and p in att_team_ids]
            qdef = [p for p, n in jer.items() if n in qd and p not in att_team_ids and p in set(ta.player_ids)]
            arrows = []
            for od in o.to_dict("records"):
                pid = int(od["player_id"])
                roles = []
                if pid == rec:
                    roles.append("elegida")
                if pid == best:
                    roles.append("mejor EV")
                if pid in qopt:
                    roles.append("cuestionada")
                if not roles or not np.isfinite(od["dest_x"]):
                    continue
                c = COL["chosen"] if pid == rec else COL["best"] if pid == best else COL["q"]
                tr = "elev." if od["traj"] == "lofted" else "raso"
                arrows.append((od["dest_x"], od["dest_y"], c,
                               f"#{num.get(pid, '?')} {'/'.join(roles)} · {tr}\np {od['p']:.2f} "
                               f"{'P_ejec' if VERSION == 'v5' else 'f_rel'} {od['f']:.2f} "
                               f"EV {od[f'EV_{EVN}']:.3f}"))
            # tracking diagnostics: questioned defenders + closest defender to the ball during flight
            fl = np.arange(release, end_ev + 1)
            fl = fl[(fl < len(ta.frame)) & (ta.period[fl] == per)]
            ball = ta.ball[fl, :2] * s
            defc = np.flatnonzero(ta.team_ids != team)
            dd = np.hypot(ta.xy[fl][:, defc, 0] * s - ball[:, [0]], ta.xy[fl][:, defc, 1] * s - ball[:, [1]])
            dmin = np.nanmin(np.where(np.isfinite(dd), dd, np.inf), axis=0)
            order = np.argsort(dmin)
            for j in list(order[:2]) + [int(np.flatnonzero(ta.player_ids[defc] == p)[0]) for p in qdef]:
                pid = int(ta.player_ids[defc[j]])
                k = int(np.nanargmin(np.where(np.isfinite(dd[:, j]), dd[:, j], np.inf)))
                diag_rows.append({"case": case, "match_id": mid, "event_id": eid, "def_player": pid,
                                  "def_number": num.get(pid, -1), "questioned": pid in qdef,
                                  "min_dist_ball_flight_m": float(dmin[j]), "t_min_after_release_s": k / FPS,
                                  "flight_s": (len(fl) - 1) / FPS, "ball_detected_share_flight":
                                      float(ta.ball_detected[fl].mean()), "def_detected_share_flight":
                                      float(ta.detected[fl, defc[j]].mean()), "release_frame": release,
                                  "end_frame": end_ev, "result": res})
            # passer heading vs pass direction at the decision frame (case 10)
            pv = q[q["is_passer"]].iloc[0]
            vx = pv["vx"] if np.isfinite(pv["vx"]) else pv["vx_cen"]
            vy = pv["vy"] if np.isfinite(pv["vy"]) else pv["vy_cen"]
            od = o[o["player_id"] == rec].iloc[0]
            ang = np.degrees(np.arctan2(vx * (od["dest_y"] - pv["y"]) - vy * (od["dest_x"] - pv["x"]),
                                        vx * (od["dest_x"] - pv["x"]) + vy * (od["dest_y"] - pv["y"])))
            diag_rows.append({"case": case, "match_id": mid, "event_id": eid, "def_player": -1, "def_number": -1,
                              "questioned": False, "passer_speed_ms": float(np.hypot(vx, vy)),
                              "passer_heading_vs_pass_deg": float(abs(ang)), "result": res})
            # ---- render
            pitch = Pitch(pitch_type="skillcorner", pitch_length=m["pitch_length"], pitch_width=m["pitch_width"],
                          pitch_color="white", line_color="#9a9a9a", line_zorder=1)
            fig, ax = pitch.draw(figsize=FIGSIZE)
            fig.subplots_adjust(left=0.01, right=0.99, top=0.9, bottom=0.08)
            home, away = m["home_team"]["short_name"], m["away_team"]["short_name"]
            fig.suptitle(f"Caso {case} · {home} vs {away} · min {rd['minute_start']} · pasador #{num.get(passer, '?')}"
                         f" → receptor real #{num.get(rec, '?')}", fontsize=11)
            frames_img = []
            dyn = []
            pcols = np.flatnonzero(np.isin(ta.player_ids, list(set(q["player_id"])) + [passer]) |
                                   ta.present[dec])
            for fi in fr:
                for a in dyn:
                    a.remove()
                dyn = []
                t_rel = (fi - dec) / FPS
                if fi >= dec:
                    for (dx_, dy_, c, lab) in arrows:
                        dyn.append(ax.annotate("", xy=(dx_, dy_), xytext=(pas_["x"], pas_["y"]), zorder=3,
                                               arrowprops=dict(arrowstyle="-|>", color=c, lw=2.2, alpha=0.45,
                                                               mutation_scale=14)))
                        ux, uy = dx_ - pas_["x"], dy_ - pas_["y"]
                        nn = max(np.hypot(ux, uy), 1e-6)
                        dyn.append(ax.text(dx_ + 7 * ux / nn, dy_ + 7 * uy / nn, lab, fontsize=6.5, ha="center",
                                           va="center", zorder=12,
                                           color="black", bbox=dict(boxstyle="round,pad=0.15", fc="white", ec=c,
                                                                    lw=0.8, alpha=0.6)))
                for pid_hl, ch in ((passer, "black"), (rec, COL["chosen"])):
                    cc = ta.col(pid_hl)
                    tr_ = np.arange(max(fr[0], fi - PTRAIL), fi + 1)
                    xy = ta.xy[tr_, cc] * s
                    dyn += ax.plot(xy[:, 0], xy[:, 1], color=ch, lw=1.2, alpha=0.6, zorder=6)
                for cc in pcols:
                    xy = ta.xy[fi, cc] * s
                    if not np.isfinite(xy).all():
                        continue
                    pid = int(ta.player_ids[cc])
                    c = COL["att"] if ta.team_ids[cc] == team else COL["def"]
                    det = bool(ta.detected[fi, cc])
                    ec = "black"
                    lw = 0.8
                    if pid == passer:
                        ec, lw = "black", 2.6
                    elif pid == rec:
                        ec, lw = COL["chosen"], 2.6
                    elif pid in qdef:
                        ec, lw = COL["q"], 2.6
                    dyn.append(ax.scatter([xy[0]], [xy[1]], s=150, facecolor=c if det else "white",
                                          edgecolor=c if (not det and lw < 1) else ec, linewidth=lw if det else
                                          max(lw, 1.6), zorder=8))
                    dyn.append(ax.text(xy[0], xy[1], str(num.get(pid, "?")), fontsize=6.5, ha="center",
                                       va="center", zorder=9, color="white" if det else c, fontweight="bold"))
                tb = np.arange(max(fr[0], fi - TRAIL), fi + 1)
                bxy = ta.ball[tb] * np.array([s, s, 1.0])
                for k, (bx, by, bz) in enumerate(bxy):
                    if np.isfinite(bx):
                        al = (k + 1) / len(bxy)
                        sz = 45 + 10 * (bz if np.isfinite(bz) else 0)
                        dyn.append(ax.scatter([bx], [by], s=sz * (0.4 + 0.6 * al), color=COL["ball"],
                                              alpha=0.15 + 0.85 * al, zorder=10, edgecolor="black", linewidth=0.8))
                phase = ("antes del pase" if fi < release else "balón en vuelo" if fi <= end_ev else "después")
                bz_ = ta.ball[fi, 2]
                zt = f" · altura balón {bz_:.1f} m" if np.isfinite(bz_) else " · balón sin dato"
                dyn.append(ax.text(0.01, 0.995, f"t = {t_rel:+.1f} s (0 = decisión) · frame {fi} · {phase}{zt}",
                                   transform=ax.transAxes, fontsize=8.5, va="top", ha="left", zorder=13,
                                   bbox=dict(fc="white", ec="#888888", alpha=0.85, boxstyle="round,pad=0.2")))
                dyn.append(ax.text(0.5, -0.02, f"Qué pasó: {res}" + ("" if fi > end_ev else
                                   ("   (flechas: verde elegida, naranja mejor EV" + (", rosa cuestionada" if qopt or qdef else "") +
                                    "; hueco = posición extrapolada)")),
                                   transform=ax.transAxes, fontsize=8, va="top", ha="center", zorder=13))
                fig.canvas.draw()
                im = Image.frombuffer("RGBA", fig.canvas.get_width_height(), fig.canvas.buffer_rgba()).convert("RGB")
                frames_img.append(im.quantize(colors=NCOL, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE))
            plt.close(fig)
            stem = f"case{case.replace('-', '')}_{mid}_{eid}"
            for suf, dur in (("", 1000 // FPS), ("_slow", SLOWMO * 1000 // FPS)):
                fp = ADIR / f"{stem}{suf}.gif"
                frames_img[0].save(fp, save_all=True, append_images=frames_img[1:], duration=dur, loop=0,
                                   optimize=True, disposal=1)
                if VERSION in ("v4", "v5") and fp.stat().st_size > G.P.STEP5_V4_GIF_MAX_MB.value * 1e6:  # size cap: fewer colours
                    small = [f_.convert("RGB").quantize(colors=24, method=Image.Quantize.MEDIANCUT,
                                                        dither=Image.Dither.NONE) for f_ in frames_img]
                    small[0].save(fp, save_all=True, append_images=small[1:], duration=dur, loop=0, optimize=True,
                                  disposal=1)
                    del small
                G.log(f"  {fp.name}: {len(frames_img)} frames, {fp.stat().st_size / 1e6:.2f} MB")
            del frames_img
            gc.collect()
        del ta
        gc.collect()
    d = pd.DataFrame(diag_rows)
    if only and TRACK_DIAG.exists():
        old = pd.read_csv(TRACK_DIAG, dtype={"case": str, "event_id": str})
        d = pd.concat([old[~old["case"].isin(only)], d], ignore_index=True)
    d.to_csv(TRACK_DIAG, index=False)
    G.log(f"track diag -> {TRACK_DIAG}")


# ============================================================================================ diag
def feas_params():
    fp = pd.read_csv(OUT / "step5_v3_feas_params.csv")
    est = fp.set_index("param")["estimate"]
    note = fp.loc[fp["param"].str.startswith("standardisation"), "note"].iloc[0]
    ms = {}
    for part in note.split(";"):
        k, v = part.strip().split(":")
        mu, sd = v.strip().split("/")
        ms[k.strip()] = (float(mu), float(sd))
    return est, ms


def lane_geometry(q, pas_xy, dest_xy):
    """Per defender: distance to the passer->destination segment, projection fraction, velocity toward the lane."""
    a, b = np.asarray(pas_xy, float), np.asarray(dest_xy, float)
    ab = b - a
    L2 = max(ab @ ab, 1e-9)
    out = []
    for t in q[~q["is_attacker"]].itertuples(index=False):
        pxy = np.array([t.x, t.y])
        u = float(np.clip((pxy - a) @ ab / L2, 0, 1))
        cpt = a + u * ab
        d = float(np.hypot(*(cpt - pxy)))
        vx = t.vx if np.isfinite(t.vx) else t.vx_cen
        vy = t.vy if np.isfinite(t.vy) else t.vy_cen
        n = (cpt - pxy) / max(d, 1e-9)
        out.append({"player_id": int(t.player_id), "d_lane": d, "u_lane": u,
                    "v_toward_lane": float(vx * n[0] + vy * n[1]), "speed": float(np.hypot(vx, vy)),
                    "detected": bool(t.is_detected)})
    return pd.DataFrame(out)


def stage_diag():
    cs = load_cases()
    allc = cs[cs["case"].isin(set(QUESTIONS) | set(EV_ORDER_CASES))].copy()
    keys = allc[KEYS]
    opt = option_table(keys)
    pl = pd.read_parquet(CACHE / "step1c_players.parquet").merge(keys, on=KEYS)
    dg = pd.read_parquet(CACHE / "step3v7_pass_diag.parquet").merge(keys, on=KEYS)
    est, ms = feas_params()
    gk = [k for k in ms]
    # EV identity check
    ev_chk = opt["p"] * opt[f"V_success_{MAIN}"] + (1 - opt["p"]) * opt[f"V_loss_{MAIN}"]
    G.log(f"EV identity max |EV - (p*Vs + (1-p)*Vl)| = {np.nanmax(np.abs(ev_chk - opt[f'EV_{MAIN}'])):.2e}")
    # f identity check: sigmoid(full-fit index) vs f_full
    lin = est["a"] + sum(est[f"b_{k}"] * (opt[f"g_{k}"] - ms[k][0]) / ms[k][1] for k in gk)
    G.log(f"f index check: corr(sigmoid(index), f_full) = "
          f"{np.corrcoef(1 / (1 + np.exp(-lin)), opt['f_full'])[0, 1]:.4f}; max|diff| = "
          f"{np.nanmax(np.abs(1 / (1 + np.exp(-lin)) - opt['f_full'])):.3e}")
    rows = []
    track = pd.read_csv(TRACK_DIAG, dtype={"case": str, "event_id": str}) if TRACK_DIAG.exists() else None
    for rd in allc.to_dict("records"):
        case, mid, eid = rd["case"], rd["match_id"], rd["event_id"]
        m, pt = numbers(mid)
        num = pt.set_index("player_id")["number"].to_dict()
        o = opt[(opt["match_id"] == mid) & (opt["event_id"] == eid)].copy()
        q = pl[(pl["match_id"] == mid) & (pl["event_id"] == eid)]
        pas_ = q[q["is_passer"]].iloc[0]
        att = set(q.loc[q["is_attacker"], "player_id"])
        qa, qd = QUESTIONS.get(case, ([], []))
        jer = {int(r.player_id): int(r.number) for r in pt.itertuples() if np.isfinite(r.number)}
        qdef = [p for p, n in jer.items() if n in qd and p in set(q["player_id"]) and p not in att]
        fmax = o.loc[o["is_option"].astype(bool), "f_oof"].max()
        d1 = dg.iloc[0:0]
        d1 = dg[(dg["match_id"] == mid) & (dg["event_id"] == eid)]
        for od in o.to_dict("records"):
            pid = int(od["player_id"])
            r = {"case": case, "match_id": mid, "event_id": eid, "player_id": pid, "number": num.get(pid, -1),
                 "is_chosen": pid == int(rd["chosen_player"]), "is_best": pid == int(rd[f"best_player_{MAIN}"]),
                 "questioned": jer.get(pid, -99) in qa and pid in att}
            for c in ("p", "p_raw", "f", "f_oof", "pi", "is_option", "offside", "traj", "dest_x", "dest_y", "dest_T",
                      "tau_receiver_full", "tau_best_def_full", "p_ground_raw_full", "p_lofted_raw_full",
                      "pi_lofted_full", "n_def_reach_full", "n_att_reach_full", f"EV_{MAIN}", "EV_zone",
                      f"V_success_{MAIN}", f"V_loss_{MAIN}", "Zsmooth_succ_v2", "Zsmooth_loss_v2"):
                r[c] = od[c]
            r["f_oof_max_pass"] = fmax
            r["f_index"] = est["a"] + sum(est[f"b_{k}"] * (od[f"g_{k}"] - ms[k][0]) / ms[k][1] for k in gk)
            for k in gk:
                r[f"g_{k}"] = od[f"g_{k}"]
                r[f"fc_{k}"] = est[f"b_{k}"] * (od[f"g_{k}"] - ms[k][0]) / ms[k][1]
            if np.isfinite(od["dest_x"]):
                lg = lane_geometry(q, (pas_["x"], pas_["y"]), (od["dest_x"], od["dest_y"]))
                inl = lg[(lg["u_lane"] > 0) & (lg["u_lane"] < 1)].sort_values("d_lane")
                if len(inl):
                    r.update({"lane_def_number": num.get(int(inl.iloc[0]["player_id"]), -1),
                              "lane_def_d": inl.iloc[0]["d_lane"], "lane_def_u": inl.iloc[0]["u_lane"],
                              "lane_def_v_toward": inl.iloc[0]["v_toward_lane"],
                              "lane_def_detected": inl.iloc[0]["detected"]})
                for p in qdef:
                    g = lg[lg["player_id"] == p]
                    if len(g):
                        r.update({"qdef_number": num.get(p, -1), "qdef_d_lane": g.iloc[0]["d_lane"],
                                  "qdef_u_lane": g.iloc[0]["u_lane"], "qdef_v_toward": g.iloc[0]["v_toward_lane"],
                                  "qdef_speed": g.iloc[0]["speed"], "qdef_detected": g.iloc[0]["detected"]})
            if r["is_chosen"] and len(d1):
                tr = "lofted" if od["traj"] == "lofted" else "ground"
                lc = {c.replace("C_logodds_", "").replace(f"_{tr}", ""): d1.iloc[0][c] for c in d1.columns
                      if c.startswith("C_logodds_") and c.endswith(f"_{tr}")}
                r["step3_logodds_" + tr] = "; ".join(f"{k} {v:+.2f}" for k, v in
                                                     sorted(lc.items(), key=lambda kv: -abs(kv[1])))
            rows.append(r)
    D = pd.DataFrame(rows)
    D.to_csv(DISS_CSV, index=False)
    G.log(f"dissection -> {DISS_CSV} ({len(D)} rows)")
    # ---- location vs configuration: population-wide and in the EV-ordering cases
    ov = pd.read_parquet(CACHE / "step4_option_values.parquet",
                         columns=KEYS + ["player_id", f"V_success_{MAIN}", "Zsmooth_succ_v2"]).dropna()
    vs, z = ov[f"V_success_{MAIN}"], ov["Zsmooth_succ_v2"]
    gm = ov.groupby(KEYS)
    vw, zw = vs - gm[f"V_success_{MAIN}"].transform("mean"), z - gm["Zsmooth_succ_v2"].transform("mean")
    b = (vw * zw).sum() / (zw * zw).sum()
    pop = {"scope": "population (all options)", "n": len(ov), "corr_Vs_Z": np.corrcoef(vs, z)[0, 1],
           "R2_Vs_on_Z": np.corrcoef(vs, z)[0, 1] ** 2, "within_pass_corr": np.corrcoef(vw, zw)[0, 1],
           "within_pass_R2": np.corrcoef(vw, zw)[0, 1] ** 2, "within_slope": b,
           "sd_Vs": vs.std(), "sd_resid_Vs_minus_Z": (vs - z).std()}
    lrows = [pop]
    for case in EV_ORDER_CASES:
        g = D[(D["case"] == case) & D["is_option"].astype(bool)]
        a_, z_ = g[f"V_success_{MAIN}"], g["Zsmooth_succ_v2"]
        lrows.append({"scope": f"case {case}", "n": len(g), "corr_Vs_Z": np.corrcoef(a_, z_)[0, 1],
                      "R2_Vs_on_Z": np.corrcoef(a_, z_)[0, 1] ** 2, "sd_Vs": a_.std(),
                      "sd_resid_Vs_minus_Z": (a_ - z_).std(),
                      "rank_agreement_spearman": a_.rank().corr(z_.rank())})
    LV = pd.DataFrame(lrows)
    LV.to_csv(LOC_CSV, index=False)
    G.log(f"loc vs config -> {LOC_CSV}")
    pd.set_option("display.width", 250)
    print(LV.round(4).to_string())
    show = ["case", "number", "is_chosen", "is_best", "questioned", "is_option", "traj", "p", "p_raw", "f", "f_oof",
            "f_oof_max_pass", "tau_receiver_full", "tau_best_def_full", "p_ground_raw_full", "p_lofted_raw_full",
            "pi_lofted_full", "n_def_reach_full", f"EV_{MAIN}", f"V_success_{MAIN}", f"V_loss_{MAIN}",
            "Zsmooth_succ_v2", "Zsmooth_loss_v2", "lane_def_number", "lane_def_d", "lane_def_u", "lane_def_v_toward",
            "qdef_number", "qdef_d_lane", "qdef_u_lane", "qdef_v_toward", "qdef_speed"] + [f"fc_{k}" for k in gk]
    sel = D[(D["is_chosen"] | D["is_best"] | D["questioned"]) & D["case"].isin(QUESTIONS)]
    print(sel[show].round(3).to_string())
    print(D.loc[D["is_chosen"] & D["case"].isin(QUESTIONS), ["case", "step3_logodds_ground", "step3_logodds_lofted"]]
          .to_string() if "step3_logodds_lofted" in D else D.loc[D["is_chosen"], ["case", "step3_logodds_ground"]])
    print(D[D["case"].isin(EV_ORDER_CASES) & D["is_option"].astype(bool)][
        ["case", "number", "is_chosen", "is_best", "p", f"EV_{MAIN}", f"V_success_{MAIN}", "Zsmooth_succ_v2",
         f"V_loss_{MAIN}", "dest_x", "dest_y"]].round(3).to_string())


# ============================================================================================ page
MARK = "<!-- anim -->"


def stage_page():
    cs = load_cases()
    pg = (RDIR / "review_page.md").read_text(encoding="utf-8").splitlines()
    pg = [ln for ln in pg if MARK not in ln]
    pg = [ln for i, ln in enumerate(pg) if ln.strip() or i == 0 or pg[i - 1].strip()]  # collapse blank runs
    note = (f"> {MARK} **Animaciones (nuevo).** Las animaciones salen de los datos de *tracking* (no son vídeo de "
            "televisión), a 10 fotogramas por segundo, en sentido de ataque (el equipo que pasa ataca hacia la "
            "derecha). Círculo hueco = posición extrapolada (jugador fuera de cámara); relleno = detectado. Flechas "
            "tenues desde el momento de la decisión: verde = elegida, naranja = mayor EV, rosa = la opción por la que "
            "preguntaste. Hay copia a media velocidad (enlace «lento»). En las imágenes estáticas, **f_rel** = "
            "factibilidad relativa a la opción más ejecutable de ese pase (1,00 = la más ejecutable, no «seguro»). "
            "Explicación numérica por caso: [explicaciones.md](explicaciones.md).")
    out, done_note = [], False
    for i, ln in enumerate(pg):
        out.append(ln)
        if not done_note and ln.startswith("# "):
            out += ["", note]
            done_note = True
        if ln.startswith("![Caso "):
            case = ln[len("![Caso "):ln.index("]")]
            if case in QUESTIONS:
                r = cs[cs["case"] == case].iloc[0]
                stem = f"case{case.replace('-', '')}_{r['match_id']}_{r['event_id']}"
                out += ["", f"![anim](anim/{stem}.gif) {MARK}", "",
                        f"[lento (media velocidad)](anim/{stem}_slow.gif) · [explicación del caso {case}]"
                        f"(explicaciones.md#caso-{case}) {MARK}"]
    (RDIR / "review_page.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    G.log("review_page.md rebuilt")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=("anim", "diag", "page"), required=True)
    ap.add_argument("--only", default="")
    ap.add_argument("--version", choices=("v3", "v4", "v5"), default="v3")
    a = ap.parse_args()
    configure(a.version)
    only = [c for c in a.only.split(",") if c]
    {"anim": lambda: stage_anim(only or None), "diag": stage_diag, "page": stage_page}[a.stage]()
