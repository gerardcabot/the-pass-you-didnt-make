"""Step 5 v7.6 blind review (outputs/step5_gate.md v7.6, FROZEN 22-10-2026): case selection + blind animations.

Stages
  select : D and O5 at the real choice on the battery population (same code as v7.4), stratified draw of
           STEP5_V76_N_CASES discordant passes (v7.6 1). Writes the KEY (outside the blind folder) and the empty sheet
           outputs/step5_v76_blind/ratings.csv. Prints counts only, never per-case values.
  anim   : one GIF per case (+ half-speed copy) in outputs/step5_v76_blind/, no score, no option marks (v7.6 5).
           A case whose tracking fails the passer / rotation check is replaced by the next candidate of its stratum
           in the seeded order (v7.6 1); the replacement is logged in the key.

Usage (cmd):  python scripts\\step5_v76_blind.py --stage select
              python scripts\\step5_v76_blind.py --stage anim [--limit N]
"""
import _paths  # noqa: F401  (sys.path: pipeline/, pipeline/lib/, src/)
import argparse
import gc
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "pipeline"))
from analytics_cup import params as P  # noqa: E402

OUT = ROOT / "outputs"
CACHE = OUT / "cache"
KEYS = ["match_id", "event_id"]
BLIND = OUT / "step5_v76_blind"
KEYDIR = OUT / "step5_v76_blind_KEY"
KEY_CSV, CAND_CSV = KEYDIR / "key.csv", KEYDIR / "candidates.csv"
FPS = P.TRACKING_FPS.value
T0 = time.perf_counter()
COL = {"att": "#0072B2", "def": "#D55E00", "target": "#009E73", "ball": "#FFD400"}
DPI, FIGSIZE, NCOL = 100, (8.6, 6.0), 64  # display only
TRAIL, PTRAIL = 8, 10  # display only: ball / passer trail length in frames (as step5_animate)


def log(m):
    print(f"[{time.perf_counter() - T0:7.1f}s] {m}", flush=True)


# ============================================================================================ select
def scores():
    """D (O0) and O5 at the real choice, exactly as in the v7.4 battery run; population mask (player set)."""
    import step5_v7_battery as B
    import step5_v7_options as OPT
    d = B.load()
    ps, ci = d["ps"], d["ci"]
    cons = pd.read_csv(OUT / "step5_constants.csv").set_index("name")["value"]
    nmin = float(cons[f"STEP5_LEARNED_NMIN_passer_period_q{P.STEP5_V7_NMIN_Q_MAIN.value:g}"])
    pid, per = ps["passer_id"].to_numpy(), ps["period"].to_numpy()
    cnt = pd.crosstab(pid, per)
    pset = cnt.index[(cnt.get(1, 0) >= nmin) & (cnt.get(2, 0) >= nmin)].to_numpy()
    inset = np.isin(pid, pset)
    sD = B.baseline_specs(d)[0]
    assert sD.name == "D"
    OPT.P_CACHE = CACHE
    ctx = dict(log=B.log, learned=[], ScoreSpec=B.ScoreSpec, out=OUT)
    s5 = OPT.o5_spec(d, ctx, False)
    Dc, O5c = sD.pass_score(d, ci), s5.pass_score(d, ci)
    receiver = pd.read_parquet(CACHE / "step5v5_option_outputs.parquet", columns=["player_id"])["player_id"] \
        .to_numpy().reshape(d["n"], d["K"])[np.arange(d["n"]), ci]
    df = ps[KEYS + ["passer_id", "period"]].copy()
    df["receiver_id"], df["D"], df["O5"], df["inset"] = receiver, Dc, O5c, inset
    log(f"player set {len(pset)} passers (n_min {nmin:g}); passes in set {int(inset.sum())}; "
        f"learned O5 df {ctx['learned'][-1]['value']}")
    return df


def stage_select():
    KEYDIR.mkdir(parents=True, exist_ok=True)
    BLIND.mkdir(parents=True, exist_ok=True)
    assert not (BLIND / "ratings.csv").exists() or pd.read_csv(BLIND / "ratings.csv")["rating"].isna().all(), \
        "ratings already started: selection is frozen"
    df = scores()
    pop = df[df["inset"] & np.isfinite(df["D"]) & np.isfinite(df["O5"])].reset_index(drop=True)
    N = len(pop)
    pop["rD"] = rankdata(pop["D"]) / N
    pop["rO5"] = rankdata(pop["O5"]) / N
    pop["delta"] = pop["rO5"] - pop["rD"]
    pop["absd"] = pop["delta"].abs()
    pop["stratum"] = np.where((pop["rD"] > 0.5) & (pop["rO5"] < 0.5), "A",
                              np.where((pop["rO5"] > 0.5) & (pop["rD"] < 0.5), "B", ""))
    q = P.STEP5_V76_POOL_Q.value
    rng = np.random.default_rng(P.STEP5_V76_SEED.value)
    cand, slog = [], [f"population N = {N}"]
    for s in ("A", "B"):
        g = pop[pop["stratum"] == s]
        thr = g["absd"].quantile(1 - q)
        pool = g[g["absd"] >= thr]
        rest = g[g["absd"] < thr].sort_values("absd", ascending=False)
        order = pd.concat([pool.iloc[rng.permutation(len(pool))], rest])
        order = order.assign(cand_rank=np.arange(len(order)), in_pool=order.index.isin(pool.index),
                             in_pool05=order["absd"] >= g["absd"].quantile(1 - P.STEP5_V76_POOL_Q_SENS.value))
        cand.append(order)
        slog.append(f"stratum {s}: {len(g)} passes; pool (|delta| >= q{1 - q:.2f} = {thr:.4f}) {len(pool)}")
    cand = pd.concat(cand).reset_index(drop=True)
    cand.to_csv(CAND_CSV, index=False)
    # alternate A / B in seeded order, at most one case per (passer, match)
    nh = P.STEP5_V76_N_CASES.value // 2
    used, picks, ptr = set(), {"A": [], "B": []}, {"A": 0, "B": 0}
    lists = {s: cand[cand["stratum"] == s].reset_index(drop=True) for s in ("A", "B")}
    while min(len(picks["A"]), len(picks["B"])) < nh:
        for s in ("A", "B"):
            if len(picks[s]) >= nh:
                continue
            L_ = lists[s]
            while True:
                r = L_.iloc[ptr[s]]
                ptr[s] += 1
                pm = (int(r["passer_id"]), int(r["match_id"]))
                if pm not in used:
                    used.add(pm)
                    picks[s].append(r)
                    break
    sel = pd.DataFrame(picks["A"] + picks["B"])
    slog.append(f"drawn: A {nh}, B {nh}; outside pool (pool exhausted): {int((~sel['in_pool'].astype(bool)).sum())}")
    # blind ids and sheet order (separate stream)
    r2 = np.random.default_rng([P.STEP5_V76_SEED.value, 1])
    alph = np.array(list("ACDEFHJKLMNPRTUVWXY3479"))
    ids = []
    while len(ids) < len(sel):
        c_ = "".join(r2.choice(alph, 4))
        if c_ not in ids:
            ids.append(c_)
    sel = sel.iloc[r2.permutation(len(sel))].reset_index(drop=True)
    sel.insert(0, "case_id", ids)
    sel.insert(1, "slot", np.arange(1, len(sel) + 1))
    sel["vote_if_buena"] = np.where(sel["stratum"] == "A", "D", "O5")
    sel["vote_if_mala"] = np.where(sel["stratum"] == "A", "O5", "D")
    sel["replaced_from"] = ""
    sel["anim_status"] = "pending"
    sel.to_csv(KEY_CSV, index=False)
    # sensitivity of STEP5_V76_POOL_Q (v7.6 1): written to the KEY only
    sm = pd.DataFrame([{"set": nm, "n": len(x), "absd_median": x["absd"].median(), "absd_min": x["absd"].min(),
                        "absd_max": x["absd"].max()} for nm, x in
                       (("population", pop), ("pool_A", cand[(cand["stratum"] == "A") & cand["in_pool"]]),
                        ("pool_B", cand[(cand["stratum"] == "B") & cand["in_pool"]]), ("drawn", sel))])
    sm["drawn_in_top05_pool"] = int(sel["in_pool05"].sum())
    sm.to_csv(KEYDIR / "selection_summary.csv", index=False)
    (KEYDIR / "selection_log.txt").write_text("\n".join(slog) + "\n", encoding="utf-8")
    pd.DataFrame({"case_id": sel["case_id"], "rating": "", "comment": ""}).to_csv(BLIND / "ratings.csv", index=False)
    log(f"selected {len(sel)} cases ({nh} per stratum); key -> {KEYDIR}; sheet -> {BLIND / 'ratings.csv'}")


# ============================================================================================ anim
def render(case_id, r, ta, m, pt, ctxr, q, plt, Pitch, Image):
    """Returns 'ok' or a failure reason (passer missing / rotation)."""
    passer, rec = int(r["passer_id"]), int(r["receiver_id"])
    if passer not in set(ta.player_ids):
        return "passer_not_in_tracking"
    pc = ta.col(passer)
    team = int(ta.team_ids[pc])
    dec = int(ctxr["dec_frame"])
    s = float(ta.attack_sign[(team, int(ta.period[dec]))])
    if s != ctxr["attack_sign"]:
        return "attack_sign_mismatch"
    err = [np.hypot(*(ta.xy[dec, ta.col(int(t.player_id))] * s - [t.x, t.y])) for t in q.itertuples(index=False)
           if int(t.player_id) in set(ta.player_ids) and np.isfinite(ta.xy[dec, ta.col(int(t.player_id))]).all()]
    if not err or np.median(err) >= 0.5:  # same check as step5_animate
        return "rotation_check_failed"
    num = pt.set_index("player_id")["number"].to_dict()
    release = int(ctxr["frame_end"]) if np.isfinite(ctxr["frame_end"]) else dec
    release = max(release, dec)
    succ = ctxr["pass_outcome"] == "successful"
    end_ev = ctxr["rec_frame"] if succ and np.isfinite(ctxr["rec_frame"]) else (
        ctxr["n1_frame"] if np.isfinite(ctxr["n1_frame"]) else np.nan)
    if not np.isfinite(end_ev):
        end_ev = release + P.STEP5_V76_MAX_FLIGHT_S.value * FPS
    end_ev = int(min(end_ev, release + P.STEP5_V76_MAX_FLIGHT_S.value * FPS))
    per = ta.period[dec]
    fr = np.arange(int(dec - P.STEP5_V76_ANIM_PRE_S.value * FPS), int(end_ev + P.STEP5_V76_ANIM_POST_S.value * FPS) + 1)
    fr = fr[(fr >= 0) & (fr < len(ta.frame))]
    fr = fr[ta.period[fr] == per]
    if succ:
        res = f"pase completado: lo recibe #{num.get(rec, '?')}"
    elif np.isfinite(ctxr["n1_player"]) and not bool(ctxr["n1_same_team"]):
        res = f"pase perdido: lo recupera/intercepta #{num.get(int(ctxr['n1_player']), '?')} (rival)"
    elif np.isfinite(ctxr["n1_player"]):
        res = f"pase fallido; siguiente posesión #{num.get(int(ctxr['n1_player']), '?')} (mismo equipo)"
    else:
        res = "pase fallido (balón fuera o interrupción)"
    pitch = Pitch(pitch_type="skillcorner", pitch_length=m["pitch_length"], pitch_width=m["pitch_width"],
                  pitch_color="white", line_color="#9a9a9a", line_zorder=1)
    fig, ax = pitch.draw(figsize=FIGSIZE)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.9, bottom=0.08)
    fig.suptitle(f"Caso {case_id} · pasador #{num.get(passer, '?')} (borde negro) · ataca hacia la derecha →",
                 fontsize=11)
    pcols = np.flatnonzero(np.isin(ta.player_ids, list(set(q["player_id"])) + [passer]) | ta.present[dec])
    imgs, durs, dyn = [], [], []
    for fi in fr:
        for a in dyn:
            a.remove()
        dyn = []
        tr_ = np.arange(max(fr[0], fi - PTRAIL), fi + 1)
        xy = ta.xy[tr_, pc] * s
        dyn += ax.plot(xy[:, 0], xy[:, 1], color="black", lw=1.2, alpha=0.6, zorder=6)
        for cc in pcols:
            xy = ta.xy[fi, cc] * s
            if not np.isfinite(xy).all():
                continue
            pid = int(ta.player_ids[cc])
            c = COL["att"] if ta.team_ids[cc] == team else COL["def"]
            det = bool(ta.detected[fi, cc])
            ec, lw = "black", 0.8
            if pid == passer:
                ec, lw = "black", 2.8
            elif pid == rec and fi >= release:
                ec, lw = COL["target"], 2.8
            dyn.append(ax.scatter([xy[0]], [xy[1]], s=150, facecolor=c if det else "white",
                                  edgecolor=c if (not det and lw < 1) else ec, linewidth=lw if det else max(lw, 1.6),
                                  zorder=8))
            dyn.append(ax.text(xy[0], xy[1], str(num.get(pid, "?")), fontsize=6.5, ha="center", va="center",
                               zorder=9, color="white" if det else c, fontweight="bold"))
        tb = np.arange(max(fr[0], fi - TRAIL), fi + 1)
        bxy = ta.ball[tb] * np.array([s, s, 1.0])
        for k, (bx, by, bz) in enumerate(bxy):
            if np.isfinite(bx):
                al = (k + 1) / len(bxy)
                sz = 45 + 10 * (bz if np.isfinite(bz) else 0)
                dyn.append(ax.scatter([bx], [by], s=sz * (0.4 + 0.6 * al), color=COL["ball"], alpha=0.15 + 0.85 * al,
                                      zorder=10, edgecolor="black", linewidth=0.8))
        phase = ("DECISIÓN (pausa)" if fi == dec else "antes del pase" if fi < release else
                 "balón en vuelo" if fi <= end_ev else "después")
        bz_ = ta.ball[fi, 2]
        zt = f" · altura balón {bz_:.1f} m" if np.isfinite(bz_) else " · balón sin dato"
        dyn.append(ax.text(0.01, 0.995, f"t = {(fi - dec) / FPS:+.1f} s (0 = decisión) · {phase}{zt}",
                           transform=ax.transAxes, fontsize=8.5, va="top", ha="left", zorder=13,
                           bbox=dict(fc="white", ec="#888888", alpha=0.85, boxstyle="round,pad=0.2")))
        foot = (f"Qué pasó: {res}" if fi > end_ev else
                "azul = equipo del pasador · naranja = rival · anillo verde = destinatario (desde el pase) · "
                "hueco = posición extrapolada")
        dyn.append(ax.text(0.5, -0.02, foot, transform=ax.transAxes, fontsize=8, va="top", ha="center", zorder=13))
        fig.canvas.draw()
        im = Image.frombuffer("RGBA", fig.canvas.get_width_height(), fig.canvas.buffer_rgba()).convert("RGB")
        imgs.append(im.quantize(colors=NCOL, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE))
        durs.append(1000 // FPS + (int(P.STEP5_V76_FREEZE_S.value * 1000) if fi == dec else 0))
    plt.close(fig)
    for suf, k in (("", 1), ("_lento", 2)):
        fp = BLIND / f"{case_id}{suf}.gif"
        dd = [x * k if i != list(fr).index(dec) else x for i, x in enumerate(durs)] if dec in fr else [x * k for x in durs]
        imgs[0].save(fp, save_all=True, append_images=imgs[1:], duration=dd, loop=0, optimize=True, disposal=1)
        if fp.stat().st_size > P.STEP5_V4_GIF_MAX_MB.value * 1e6:
            small = [f_.convert("RGB").quantize(colors=24, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
                     for f_ in imgs]
            small[0].save(fp, save_all=True, append_images=small[1:], duration=dd, loop=0, optimize=True, disposal=1)
        log(f"  {fp.name}: {len(imgs)} frames, {fp.stat().st_size / 1e6:.2f} MB")
    return "ok"


def stage_anim(limit=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mplsoccer import Pitch
    from PIL import Image
    from analytics_cup import loaders as L
    from analytics_cup.tracking import tracking_arrays
    import step5_animate as A
    key = pd.read_csv(KEY_CSV, dtype={"event_id": str, "replaced_from": str}, keep_default_na=False)
    cand = pd.read_csv(CAND_CSV, dtype={"event_id": str})
    todo = key.index[key["anim_status"] != "ok"].tolist()
    if limit:
        todo = todo[:limit]
    t_case = []
    for i in todo:
        while True:
            r = key.loc[i]
            t0 = time.perf_counter()
            cs = pd.DataFrame([{"match_id": int(r["match_id"]), "event_id": str(r["event_id"])}])
            cx = A.pass_context(cs).merge(pd.read_parquet(CACHE / "step1c_passes.parquet",
                                                          columns=KEYS + ["pass_outcome"]).merge(cs, on=KEYS), on=KEYS)
            q = pd.read_parquet(CACHE / "step1c_players.parquet").merge(cs, on=KEYS)
            ta = tracking_arrays(int(r["match_id"]))
            m = L.load_match(int(r["match_id"]))
            pt = L.players_table(m)
            st = render(r["case_id"], r, ta, m, pt, cx.iloc[0], q, plt, Pitch, Image)
            del ta
            gc.collect()
            if st == "ok":
                key.loc[i, "anim_status"] = "ok"
                t_case.append(time.perf_counter() - t0)
                log(f"case {r['case_id']}: ok in {t_case[-1]:.1f} s")
                break
            # replacement: next candidate of the same stratum in the seeded order (v7.6 1)
            used = set(zip(key["passer_id"].astype(int), key["match_id"].astype(int)))
            c = cand[(cand["stratum"] == r["stratum"]) & (cand["cand_rank"] > r["cand_rank"])].sort_values("cand_rank")
            c = c[[(int(a), int(b)) not in used for a, b in zip(c["passer_id"], c["match_id"])]].iloc[0]
            log(f"case {r['case_id']}: {st} -> replaced by the next candidate of its stratum")
            old = f"{r['match_id']}_{r['event_id']}:{st}"
            for col in c.index:
                if col in key.columns:
                    key.loc[i, col] = c[col]
            key.loc[i, "replaced_from"] = (str(r["replaced_from"]) + ";" if r["replaced_from"] else "") + old
            key.loc[i, "anim_status"] = "pending"
        key.to_csv(KEY_CSV, index=False)
    log(f"rendered {len(t_case)} cases; mean {np.mean(t_case) if t_case else float('nan'):.1f} s per case; "
        f"done {int((key['anim_status'] == 'ok').sum())}/{len(key)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=("select", "anim"), required=True)
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    stage_select() if a.stage == "select" else stage_anim(a.limit)
