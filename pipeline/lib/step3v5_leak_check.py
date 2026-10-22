"""Step 3 v5 leak check: v4 model C, physics / factors / q / prior / Platt FROZEN at each v4 CV fold fit
(outputs/cache/step3v4_fits.pkl), predicted on the step1c / step2c contact-frame states (positions at the contact,
causal velocities) vs the stored v4 OOF predictions (frame_end, centred velocities). No refit: any change is the
effect of the decision frame and of the velocity filter on the inputs.

The ball physics, playability tables and factor scalers are also v4's (they are part of the fitted model); only the
pass states (PA, option frame, trajectory-prior features) are the contact-frame ones.

Run:  <python> pipeline/lib/step3v5_leak_check.py   (needs step1c and step2c --frame contact; ~10 min)
Writes
  outputs/step3v5_leak_check.md, outputs/step3v5_leak_metrics.csv, step3v5_leak_velocity.csv, step3v5_leak_choice.csv
  outputs/cache/step3v5_leak_pass_diag.parquet   v4 pass diag with the C_* columns recomputed on the contact frame
                                                 (input of archive/step3v5_pretests.py --frame contact)
  outputs/cache/step3v5_leak_options.parquet     per option: old / new OOF p (frozen v4)
  outputs/cache/v5prec_T3_rows.parquet, v5prec_T3_ex_f*.parquet   per-node P on the contact frame (pre-test T3)
"""
import pickle
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "pipeline"))
from analytics_cup import params as P  # noqa: E402
from analytics_cup.config import OUTPUT_DIR  # noqa: E402

C, O = OUTPUT_DIR / "cache", OUTPUT_DIR
KEY = ["match_id", "event_id"]
OLD_PKL = C / "step3v5_leak_old.pkl"  # old frame: shared by the contact-rule variants
TAG = __import__("os").environ.get("AC_CONTACT_TAG", "")  # contact-rule variant (src/analytics_cup/frames.py)
ECE_BINS = P.V2_ECE_BINS.value


def ll(y, p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def ece(p, y, bins=ECE_BINS):
    b = np.clip((p * bins).astype(int), 0, bins - 1)
    return float(sum(abs(p[b == k].mean() - y[b == k].mean()) * (b == k).mean() for k in range(bins) if (b == k).any()))


def slope(p, y):
    z = np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
    return float(LogisticRegression(C=1e6).fit(z[:, None], y).coef_[0, 0])


def tbl(df):
    return "```\n" + df.to_string() + "\n```"


def mets(p, y):
    ok = len(y) >= 30 and 0 < y.mean() < 1
    return dict(n=len(y), rate=y.mean(), mean_p=p.mean(), logloss=ll(y, p), auc=roc_auc_score(y, p) if ok else np.nan,
                ece=ece(p, y), slope=slope(p, y) if ok else np.nan)


# ============================================================================================ old frame (plain v4)
def stage_old():
    """Runs in a child process with the unmodified v4 module: frozen ctx parts and the stored OOF option preds."""
    import step3v4_pass_success as v4
    t0 = time.time()
    p, o, ex, ctx, learned, btab = v4.setup4()
    with open(C / "step3v4_fits.pkl", "rb") as fh:
        fits = pickle.load(fh)
    parts = []
    for f in range(P.V2_N_FOLDS.value):
        pr = fits[("C", "cv5", f)]["preds"]["o_te"]
        parts.append(o.loc[pr.index, KEY + ["player_id", "is_receiver"]].join(
            pr[["p_raw", "p_cal", "p_ground_raw", "p_lofted_raw", "pi_lofted"]]).assign(fold=f))
    keep = {k: ctx[k] for k in ["ballp", "play", "scal", "z_play"]}
    with open(OLD_PKL, "wb") as fh:
        pickle.dump({"ctx": keep, "opts": pd.concat(parts, ignore_index=True), "secs": time.time() - t0}, fh)
    return time.time() - t0


# ============================================================================================ new frame
def stage_new():
    import step3v4_pass_success as v4
    import step3v5_frame as fr
    from analytics_cup.frames import LeakCachePath
    fr.apply(v4.v2, v4.v3, v4, LeakCachePath, f"step3v5_leak{TAG}")
    v3 = v4.v3
    t0 = time.time()
    old = pickle.load(open(OLD_PKL, "rb"))
    p, o, ex, ctx, learned, btab = v4.setup4()
    v4.log(f"leak check: contact-frame setup {time.time() - t0:.0f}s, options {len(o)}, executed {len(ex)}")
    ctx = {**ctx, **old["ctx"]}  # v4 ball physics, playability and scalers (frozen)
    with open(C / "step3v4_fits.pkl", "rb") as fh:
        fits = pickle.load(fh)
    diag = pd.read_parquet(C / "step3v4_pass_diag.parquet")
    fold_of = diag[["match_id", "fold"]].drop_duplicates().set_index("match_id")["fold"]
    o["fold"] = o["match_id"].map(fold_of)
    parts, ex_parts, rows_all = [], [], []
    for f in range(P.V2_N_FOLDS.value):
        r = fits[("C", "cv5", f)]
        ot = o[o["fold"] == f]
        dest = v4.dest_of_fit(r, ctx)
        pr = v4.predict4(ot, dest, r["par"], r["theta"], r["spec"], ctx, r["pim"])
        for c_, ab in r["platt"].items():
            pr[c_.replace("_raw", "_cal")] = v3.platt_apply(pr[c_].to_numpy(), ab)
        parts.append(ot[KEY + ["player_id", "is_receiver"]].join(pr).assign(fold=f))
        # per-node P of the executed passes (pre-test T3 on the contact frame; same format as pretests part b)
        ext = ex[ex["match_id"].map(fold_of) == f].reset_index(drop=True)
        pi = v3.traj_prior_apply(r["pim"], ext)
        ft = v4.Fitter4(ext, dest(ext), ctx["PA"], ctx["ballp"], ctx["play"], r["spec"], ctx["scal"], pi, tag=f"leak f{f}")
        z = np.log((ch := ft.chunks(r["par"])) / (1 - ch)) + ft.X @ r["theta"]
        Pr = 1 / (1 + np.exp(-np.clip(z, -30, 30)))
        R = ft.R
        rows_all.append(pd.DataFrame({"fold": f, "opt_gid": R["opt"] + 10 ** 6 * f, "traj": R["traj"], "w": R["w"],
                                      "T": R["T"], "P": Pr, "pi": pi[R["opt"]], "tx": R["tx"], "ty": R["ty"]}))
        pchk = ft.agg.p(Pr)
        pex = parts[-1].set_index(KEY + ["player_id"]).loc[list(map(tuple, ext[KEY + ["player_id"]].to_numpy())), "p_raw"].to_numpy()
        v4.log(f"leak fold {f}: {len(ot)} options, {len(ext)} executed, |agg - predict4| max {np.nanmax(np.abs(pchk - pex)):.2e}, "
               f"{time.time() - t0:.0f}s")
        ext.assign(opt_gid=np.arange(len(ext)) + 10 ** 6 * f, fold_fit=f, p_raw_ref=pex).to_parquet(C / f"v5prec{TAG}_T3_ex_f{f}.parquet")
        del ft, ch, z
    pd.concat(rows_all, ignore_index=True).to_parquet(C / f"v5prec{TAG}_T3_rows.parquet")
    new = pd.concat(parts, ignore_index=True)
    return p, ex, diag, old["opts"], new, time.time() - t0


# ============================================================================================ analysis
def velocity_table():
    """Receiver / defender velocity towards the ball: old (frame_end, centred) vs new (contact, causal) and the
    decomposition point (contact, centred)."""
    k = KEY + ["player_id"]
    rows = []
    for tag, pf, plf, vcols in [("old: frame_end, centred SG7", "step1_passes", "step1_players", ("vx", "vy")),
                                ("new: contact, centred SG7", f"step1c{TAG}_passes", f"step1c{TAG}_players", ("vx_cen", "vy_cen")),
                                ("new: contact, causal", f"step1c{TAG}_passes", f"step1c{TAG}_players", ("vx", "vy"))]:
        ps = pd.read_parquet(C / f"{pf}.parquet", columns=KEY + ["ball_x", "ball_y", "passer_x", "passer_y", "pass_outcome",
                                                                "set_play_phase", "restart_taker_like", "offside", "passer_present"])
        ps = ps[~ps["set_play_phase"] & ~ps["restart_taker_like"] & ~ps["offside"] & ps["passer_present"]]
        pl = pd.read_parquet(C / f"{plf}.parquet", columns=k + ["is_attacker", "is_receiver", "x", "y", *vcols])
        d = pl.merge(ps, on=KEY)
        bx, by = d["ball_x"].fillna(d["passer_x"]), d["ball_y"].fillna(d["passer_y"])
        ux, uy = bx - d["x"], by - d["y"]
        n = np.hypot(ux, uy).clip(lower=0.1)
        d["v_tb"] = (d[vcols[0]] * ux + d[vcols[1]] * uy) / n
        d["speed"] = np.hypot(d[vcols[0]], d[vcols[1]])
        d["succ"] = d["pass_outcome"].eq("successful")
        rec = d[d["is_receiver"]]
        de = d[~d["is_attacker"]]
        dpp = de.groupby(KEY)["v_tb"].mean()
        # defender nearest to the receiver: velocity towards the receiver
        rr = rec[KEY + ["x", "y"]].rename(columns={"x": "rx", "y": "ry"})
        dd = de.merge(rr, on=KEY)
        dd["dr"] = np.hypot(dd["x"] - dd["rx"], dd["y"] - dd["ry"])
        nd = dd.loc[dd.groupby(KEY)["dr"].idxmin()]
        nd_v = (nd[vcols[0]] * (nd["rx"] - nd["x"]) + nd[vcols[1]] * (nd["ry"] - nd["y"])) / nd["dr"].clip(lower=0.1)
        for sub, m in [("all", slice(None)), ("successful", rec["succ"]), ("failed", ~rec["succ"])]:
            rs = rec[m] if sub != "all" else rec
            rows.append({"state": tag, "passes": sub, "n": len(rs),
                         "receiver_v_toward_ball_median": rs["v_tb"].median(), "receiver_v_toward_ball_mean": rs["v_tb"].mean(),
                         "receiver_speed_median": rs["speed"].median(),
                         "defenders_v_toward_ball_mean_of_pass_means": dpp.loc[dpp.index.isin(list(map(tuple, rs[KEY].to_numpy())))].mean(),
                         "nearest_def_v_toward_receiver_mean": nd_v[nd.set_index(KEY).index.isin(list(map(tuple, rs[KEY].to_numpy())))].mean()})
    return pd.DataFrame(rows)


def choice_table(oldo, newo):
    rows = []
    for tag, d in [("old frame (v4 OOF)", oldo), ("contact frame (v4 frozen)", newo)]:
        for pc in ["p_cal", "p_raw"]:
            g = d.groupby(KEY)
            ch = d[d["is_receiver"]].set_index(KEY)[pc]
            un = d[~d["is_receiver"]].groupby(KEY)[pc]
            mx, mean_un = un.max(), un.mean()
            j = ch.index.intersection(mx.index)
            adv = ch.loc[j] - mx.loc[j]
            rows.append({"frame": tag, "p": pc, "n_passes": len(j), "median_P_chosen": ch.loc[j].median(),
                         "median_max_P_unchosen": mx.loc[j].median(), "median_mean_P_unchosen": mean_un.loc[j].median(),
                         "median_adv_chosen_minus_max_unchosen": adv.median(), "mean_adv": adv.mean(),
                         "share_chosen_is_argmax": float((adv > 0).mean()),
                         "median_options_per_pass": g.size().median()})
    return pd.DataFrame(rows)


def main():
    t0 = time.time()
    if not OLD_PKL.exists():
        with ProcessPoolExecutor(1) as ex_:
            print(f"old-frame stage {ex_.submit(stage_old).result():.0f}s", flush=True)
    p, ex, diag, oldo, newo, secs_new = stage_new()
    newo.to_parquet(C / f"step3v5_leak{TAG}_options.parquet", index=False)
    k = KEY + ["player_id"]
    # ---- executed passes: old vs new, common passes
    nex = newo[newo["is_receiver"]].drop(columns=["is_receiver", "fold"])
    D = diag.merge(nex[k + ["p_cal", "p_raw"]].rename(columns={"p_cal": "new_p_cal", "p_raw": "new_p_raw"}), on=k)
    D["y"] = D["succ"].to_numpy()
    mrows = []
    for by in ["all"] + P.V5_LEAK_SLICES.value:
        groups = [("all", D)] if by == "all" else list(D.groupby(by, observed=True))
        for lv, g in groups:
            if len(g) < 30:
                continue
            for frame, col in [("old (frame_end, centred)", "C_p_cal"), ("contact (causal), v4 frozen", "new_p_cal")]:
                mrows.append({"by": by, "level": lv, "frame": frame, **mets(g[col].to_numpy(), g["y"].to_numpy())})
    mt = pd.DataFrame(mrows)
    mt.to_csv(O / f"step3v5_leak{TAG}_metrics.csv", index=False)
    # ---- contact-frame pass diag for the pre-tests (C_* recomputed; other C_* columns dropped)
    nd = nex.set_index(k).add_prefix("C_")
    keep = [c for c in diag.columns if not c.startswith("C_") or c in nd.columns]
    nd = nd[[c for c in nd.columns if c in diag.columns]]
    d2 = diag[[c for c in keep if c not in nd.columns]].merge(nd.reset_index(), on=k)
    s1c = pd.read_parquet(C / f"step1c{TAG}_passes.parquet", columns=KEY + ["frame_start", "frame_end"])
    d2 = d2.drop(columns=["frame_start", "frame_end"]).merge(s1c, on=KEY, how="left")
    d2.to_parquet(C / f"step3v5_leak{TAG}_pass_diag.parquet", index=False)
    vt = velocity_table()
    vt.to_csv(O / f"step3v5_leak{TAG}_velocity.csv", index=False)
    common = oldo.merge(newo[k], on=k)[KEY].drop_duplicates()
    ct = choice_table(oldo.merge(common, on=KEY), newo.merge(common, on=KEY))
    ct.to_csv(O / f"step3v5_leak{TAG}_choice.csv", index=False)
    # ---- unchosen shift: per option P change, chosen vs unchosen
    j = oldo.merge(newo, on=k, suffixes=("_old", "_new"))
    j["dP"] = j["p_cal_new"] - j["p_cal_old"]
    shift = j.groupby("is_receiver_old")["dP"].agg(["size", "mean", "median"]).rename(index={True: "chosen", False: "unchosen"})
    shift.to_csv(O / f"step3v5_leak{TAG}_option_shift.csv")
    pd.set_option("display.width", 250)
    sel = mt[mt["by"].isin(["all", "tband", "traj_obs", "one_touch"])]
    md = ["# Step 3 v5: decision-frame leak check (v4 C frozen)\n",
          "Written by `pipeline/lib/step3v5_leak_check.py`. v4 model C with physics, factors, q, trajectory prior and in-fold "
          "Platt FROZEN at each v4 CV fold fit (`outputs/cache/step3v4_fits.pkl`), predicted on the contact-frame states "
          "(step1c / step2c: positions at the passer-ball contact, causal velocities). Old = the stored v4 OOF predictions "
          "(frame_end, centred SG7). Every number below is read from the CSVs named. "
          f"Run time {time.time() - t0:.0f}s (contact-frame part {secs_new:.0f}s).\n",
          f"## 1. Executed passes, OOF (`step3v5_leak_metrics.csv`; {len(D)} passes in both frames)\n",
          tbl(sel.round(4).set_index(["by", "level", "frame"])),
          "\n## 2. Velocity towards the ball (`step3v5_leak_velocity.csv`)\n",
          "Receiver: velocity component towards the ball at the decision frame. Defenders: mean over the pass's defenders. "
          "Nearest defender: the defender nearest to the receiver, velocity towards the receiver. The middle row "
          "(contact frame, centred filter) separates the frame shift from the filter change.\n",
          tbl(vt.round(3).set_index(["state", "passes"])),
          "\n## 3. Chosen vs unchosen options (`step3v5_leak_choice.csv`, `step3v5_leak_option_shift.csv`)\n",
          "Advantage = P(chosen) - max P(unchosen) per pass (all options of the pass, offside candidates excluded as in v4).\n",
          tbl(ct.round(4).set_index(["frame", "p"])), "\nMean / median change of P_cal per option (contact - old):\n",
          tbl(shift.round(4))]
    (O / f"step3v5_leak{TAG}_check.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
