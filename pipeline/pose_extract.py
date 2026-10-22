"""Stream a body-pose zip once and dump a compact derived table (NOT in the repo) for analysis.

Output: <POSE_DERIVED_DIR>/pose_<match>.npz (see src/analytics_cup/config.py) with
  frame-level  : f_frame, f_period, f_ball (n,3), f_corners (n,8), f_poss (0 none/1 home/2 away)
  player-frame : pf_frame, pf_pid, pf_x, pf_y, pf_det, pf_jrow (-1 if joints is null)
  joint-level  : J (nj,15,3) float32 xyz of SEL joints, JE (nj,15) float32 p90_mae_cm, JE_mean_all (nj,) mean p90 of all 29
  global       : joint_names_all, err_hist (29, 241 bins of 0.25cm up to 60cm+), z_stats
Usage: python pose_extract.py [match_id ...] [--max-frames N]
"""
import _paths  # noqa: F401  (sys.path: pipeline/, pipeline/lib/, src/)
import argparse, sys, zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import orjson

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from analytics_cup.config import POSE_DIR, POSE_DERIVED_DIR as OUT_DIR  # noqa: E402

ALL = ["nose","neck","lEye","rEye","lEar","rEar","lShoulder","rShoulder","lElbow","rElbow","lWrist","rWrist",
       "lThumb","rThumb","lPinky","rPinky","midHip","lHip","rHip","lKnee","rKnee","lAnkle","rAnkle","lHeel","rHeel",
       "lBigToe","rBigToe","lSmallToe","rSmallToe"]
SEL = ["nose","neck","lEye","rEye","lEar","rEar","lShoulder","rShoulder","midHip","lHip","rHip","lKnee","rKnee","lAnkle","rAnkle"]
CORN = ["x_top_left","y_top_left","x_bottom_left","y_bottom_left","x_bottom_right","y_bottom_right","x_top_right","y_top_right"]
NB = 241


def run(args):
    mid, maxf = args
    fr, per, ball, cor, poss = [], [], [], [], []
    pf_frame, pf_pid, pf_x, pf_y, pf_det, pf_jrow = [], [], [], [], [], []
    J, JE, JEm = [], [], []
    hist = np.zeros((len(ALL), NB), np.int64)
    nan = float("nan")
    n = 0
    with zipfile.ZipFile(POSE_DIR / f"{mid}.jsonl.zip") as zf, zf.open(f"{mid}.jsonl") as fh:
        for line in fh:
            r = orjson.loads(line)
            n += 1
            fr.append(r["frame"]); per.append(r["period"] or 0)
            b = r["ball_data"]; ball.append((b["x"] if b["x"] is not None else nan, b["y"] if b["y"] is not None else nan, b["z"] if b["z"] is not None else nan))
            c = r["image_corners_projection"]; cor.append([c[k] if c[k] is not None else nan for k in CORN])
            g = (r["possession"] or {}).get("group"); poss.append(1 if g == "home team" else 2 if g == "away team" else 0)
            for p in r["player_data"] or []:
                pf_frame.append(r["frame"]); pf_pid.append(p["player_id"])
                pf_x.append(p["x"] if p["x"] is not None else nan); pf_y.append(p["y"] if p["y"] is not None else nan)
                pf_det.append(1 if p["is_detected"] else 0)
                jt = p["joints"]
                if not jt:
                    pf_jrow.append(-1); continue
                pf_jrow.append(len(J))
                a = np.full((len(SEL), 3), nan, np.float32); e = np.full(len(SEL), nan, np.float32)
                for i, k in enumerate(SEL):
                    v = jt.get(k)
                    if v: a[i] = v["xyz"]; e[i] = v["p90_mae_cm"]
                J.append(a); JE.append(e)
                errs = []
                for i, k in enumerate(ALL):
                    v = jt.get(k)
                    if v:
                        m = v["p90_mae_cm"]; errs.append(m)
                        hist[i, min(int(m * 4), NB - 1)] += 1
                JEm.append(np.mean(errs) if errs else nan)
            if maxf and n >= maxf: break
    OUT_DIR.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(OUT_DIR / f"pose_{mid}{'_test' if maxf else ''}.npz",
        f_frame=np.array(fr, np.int32), f_period=np.array(per, np.int8), f_ball=np.array(ball, np.float32),
        f_corners=np.array(cor, np.float32), f_poss=np.array(poss, np.int8),
        pf_frame=np.array(pf_frame, np.int32), pf_pid=np.array(pf_pid, np.int64), pf_x=np.array(pf_x, np.float32),
        pf_y=np.array(pf_y, np.float32), pf_det=np.array(pf_det, np.int8), pf_jrow=np.array(pf_jrow, np.int32),
        J=np.array(J, np.float32), JE=np.array(JE, np.float32), JE_mean_all=np.array(JEm, np.float32),
        err_hist=hist, sel=np.array(SEL), all_joints=np.array(ALL))
    return mid, n


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("ids", nargs="*", type=int, default=[1925299, 1996435])
    ap.add_argument("--max-frames", type=int, default=0); a = ap.parse_args()
    with ProcessPoolExecutor(len(a.ids)) as ex:
        for r in ex.map(run, [(m, a.max_frames) for m in a.ids]): print("done", r)
