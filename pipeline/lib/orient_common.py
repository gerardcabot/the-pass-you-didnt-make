"""Shared code for the orientation study (outputs/orient.md): dense tracking, causal features, chunked pose reader.
All angles in radians, raw tracking coordinates unless stated; 'n' = attack-normalised (x toward the opponent goal)."""
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
try:
    import orjson
except ImportError:  # same parser semantics, slower
    orjson = json

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from analytics_cup import params as P  # noqa: E402
from analytics_cup.config import OUTPUT_DIR  # noqa: E402
from analytics_cup.loaders import match_dir, load_match  # noqa: E402

from analytics_cup.config import POSE_DERIVED_DIR as DER  # noqa: E402
CACHE = OUTPUT_DIR / "cache"
FPS = P.TRACKING_FPS.value
POSE_SEL = ["nose", "neck", "lEye", "rEye", "lEar", "rEar", "lSh", "rSh", "mid", "lHip", "rHip", "lKn", "rKn", "lAnk", "rAnk"]
J_ = {k: i for i, k in enumerate(POSE_SEL)}
ROLE_CODES = {"Goalkeeper": 0, "Central Defender": 1, "Full Back": 2, "Midfield": 3, "Wide Attacker": 4,
              "Center Forward": 5, "Other": 6}


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def ang(vx, vy):
    return np.arctan2(vy, vx)


# --------------------------------------------------------------------------------------------- dense tracking
def dense_tracking(mid, need_frames=None):
    """Dense arrays [frame, player]. need_frames: optional set of tracking frames to parse (others stay NaN)."""
    m = load_match(mid)
    home = m["home_team"]["id"]
    pids = [p["id"] for p in m["players"]]
    pidx = {p: i for i, p in enumerate(pids)}
    team = np.array([p["team_id"] for p in m["players"]], np.int64)
    grp = np.array([ROLE_CODES.get("Goalkeeper" if p["player_role"]["acronym"] == "GK" else
                                   p["player_role"]["position_group"], 6) for p in m["players"]], np.int8)
    npl = len(pids)
    cap = 200_000
    X = np.full((cap, npl), np.nan, np.float32); Y = X.copy(); DET = np.zeros((cap, npl), bool)
    B = np.full((cap, 3), np.nan, np.float32); PER = np.zeros(cap, np.int8); POSS_T = np.zeros(cap, np.int64)
    POSS_P = np.full(cap, -1, np.int32)
    nf = 0
    with open(match_dir(mid) / f"{mid}_tracking_extrapolated.jsonl", "rb") as fh:
        for line in fh:
            if need_frames is not None:
                i0 = line.find(b'"frame": ') + 9
                if int(line[i0:line.find(b",", i0)]) not in need_frames:
                    continue
            r = orjson.loads(line)
            f = r["frame"]; nf = max(nf, f + 1); PER[f] = r["period"] or 0
            b = r["ball_data"]
            B[f] = [np.nan if b[k] is None else b[k] for k in ("x", "y", "z")]
            g = r["possession"]["group"]
            POSS_T[f] = home if g == "home team" else (m["away_team"]["id"] if g == "away team" else 0)
            pp = r["possession"]["player_id"]
            POSS_P[f] = pidx.get(pp, -1) if pp is not None else -1
            for p in r["player_data"]:
                j = pidx.get(p["player_id"])
                if j is None or p["x"] is None:
                    continue
                X[f, j] = p["x"]; Y[f, j] = p["y"]; DET[f, j] = bool(p["is_detected"])
    X, Y, DET, B, PER, POSS_T, POSS_P = (a[:nf].copy() for a in (X, Y, DET, B, PER, POSS_T, POSS_P))
    # attack direction per team and period: match.json home_team_side (project rule, analytics_cup.tracking)
    from analytics_cup.tracking import attack_signs
    att = {(int(t), int(pr)): v for (t, pr), v in attack_signs(m).items()}
    att = {(pr, t): v for (t, pr), v in att.items()}
    L = float(m.get("pitch_length") or 105.0)
    return dict(mid=mid, X=X, Y=Y, DET=DET, B=B, PER=PER, POSS_T=POSS_T, POSS_P=POSS_P, pids=np.array(pids, np.int64),
                pidx=pidx, team=team, grp=grp, att=att, L=L, nf=nf)


def features(D, fi, pj, W_grid):
    """Causal features at rows (frame index fi, player index pj). Returns dict of float32 arrays in the ATTACK frame
    plus 'phi_ball_n' (direction to ball, attack frame) and 's' (attack sign) to rotate predictions back."""
    X, Y, B = D["X"], D["Y"], D["B"]
    per = D["PER"][fi].astype(int)
    s = np.array([D["att"].get((int(a), int(b)), 1.0) for a, b in zip(per, D["team"][pj])], np.float32)

    def pos(k):
        j = fi - k
        ok = j >= 0
        jj = np.where(ok, j, 0)
        x = np.where(ok, X[jj, pj], np.nan); y = np.where(ok, Y[jj, pj], np.nan)
        return x * s, y * s

    def ball(k):
        j = np.where(fi - k >= 0, fi - k, 0)
        return B[j, 0] * s, B[j, 1] * s, B[j, 2]
    x0, y0 = pos(0); x1, y1 = pos(1); x2, y2 = pos(2); x3, y3 = pos(3)
    F = {}
    vx, vy = (x0 - x1) * FPS, (y0 - y1) * FPS
    vxp, vyp = (x1 - x2) * FPS, (y1 - y2) * FPS
    F["vx"], F["vy"] = vx, vy
    F["spd"] = np.hypot(vx, vy)
    F["ax"], F["ay"] = (vx - vxp) * FPS, (vy - vyp) * FPS
    F["v3x"], F["v3y"] = (x0 - x3) * FPS / 3, (y0 - y3) * FPS / 3
    for W in W_grid:
        k = int(round(W * FPS)); xw, yw = pos(k)
        F[f"vbx_{W}"], F[f"vby_{W}"] = (x0 - xw) / W, (y0 - yw) / W
    bx, by, bz = ball(0); bx1, by1, _ = ball(1); bx3, by3, _ = ball(3)
    F["bdx"], F["bdy"] = bx - x0, by - y0
    F["bdist"] = np.hypot(F["bdx"], F["bdy"]); F["bz"] = bz
    F["bvx"], F["bvy"] = (bx - bx1) * FPS, (by - by1) * FPS
    F["bv3x"], F["bv3y"] = (bx - bx3) * FPS / 3, (by - by3) * FPS / 3
    F["bspd"] = np.hypot(F["bv3x"], F["bv3y"])
    # nearest opponent / teammate at frame t
    Xf = X[fi] * s[:, None]; Yf = Y[fi] * s[:, None]
    dx = Xf - x0[:, None]; dy = Yf - y0[:, None]; d = np.hypot(dx, dy)
    same = D["team"][None, :] == D["team"][pj][:, None]
    d[np.arange(len(fi)), pj] = np.nan
    for nm, msk in (("o", ~same), ("t", same)):
        dd = np.where(msk, d, np.inf); dd = np.where(np.isnan(dd), np.inf, dd)
        k = np.argmin(dd, 1); ok = np.isfinite(dd[np.arange(len(fi)), k])
        F[f"{nm}dx"] = np.where(ok, dx[np.arange(len(fi)), k], np.nan); F[f"{nm}dy"] = np.where(ok, dy[np.arange(len(fi)), k], np.nan)
        F[f"{nm}dist"] = np.where(ok, dd[np.arange(len(fi)), k], np.nan)
    F["gdx"], F["gdy"] = D["L"] / 2 - x0, -y0
    F["px"], F["py"] = x0, y0
    F["role"] = D["grp"][pj].astype(np.float32)
    pt = D["POSS_T"][fi]; tm = D["team"][pj]
    F["poss"] = np.where(D["POSS_P"][fi] == pj, 2, np.where(pt == tm, 1, np.where(pt == 0, 0, -1))).astype(np.float32)
    F = {k: np.asarray(v, np.float32) for k, v in F.items()}
    F["phi_ball_n"] = ang(F["bdx"], F["bdy"]).astype(np.float32)
    F["s"] = s
    return F


VEC_PAIRS = [("vx", "vy"), ("ax", "ay"), ("v3x", "v3y"), ("bdx", "bdy"), ("bvx", "bvy"), ("bv3x", "bv3y"),
             ("odx", "ody"), ("tdx", "tdy"), ("gdx", "gdy")]
SCALARS = ["spd", "bdist", "bz", "bspd", "odist", "tdist", "px", "py", "role", "poss"]


def design(F, frame, W):
    """Design matrix in the chosen canonical frame. Returns (Xmat, names, phi0) where target = torso_n - phi0."""
    pairs = VEC_PAIRS + [(f"vbx_{W}", f"vby_{W}")]
    phi0 = np.zeros(len(F["spd"]), np.float32) if frame == "attack" else np.nan_to_num(F["phi_ball_n"])
    c, s_ = np.cos(-phi0), np.sin(-phi0)
    cols, names = [], []
    for a, b in pairs:
        u, v = F[a], F[b]
        cols += [c * u - s_ * v, s_ * u + c * v]; names += [a, b]
    vb = np.hypot(F[f"vbx_{W}"], F[f"vby_{W}"]); cols.append(vb); names.append("vbspd")
    for k in SCALARS:
        cols.append(F[k]); names.append(k)
    if frame == "ball":
        cols += [np.cos(F["phi_ball_n"]), np.sin(F["phi_ball_n"])]; names += ["cb", "sb"]
    return np.column_stack(cols).astype(np.float32), names, phi0


# --------------------------------------------------------------------------------------------- pose
def pose_line_angles(mid, chunk=200_000):
    """Stream J (nj,15,3) in chunks; return per joint-row float32 arrays: forward-normal angles of hip, shoulder,
    ear and eye lines (L->R rotated +90 deg), nose-minus-neck angle, and hip/shoulder widths."""
    zf = zipfile.ZipFile(DER / f"pose_{mid}.npz")
    fh = zf.open("J.npy")
    ver = np.lib.format.read_magic(fh)
    shape, fortran, dtype = (np.lib.format.read_array_header_1_0 if ver == (1, 0) else np.lib.format.read_array_header_2_0)(fh)
    assert not fortran and shape[1:] == (15, 3), shape
    n = shape[0]
    out = {k: np.empty(n, np.float32) for k in ("hip", "sh", "ear", "eye", "nose", "hipw", "shw")}
    i = 0
    rb = 15 * 3 * dtype.itemsize
    while i < n:
        m = min(chunk, n - i)
        a = np.frombuffer(fh.read(m * rb), dtype=dtype).reshape(m, 15, 3)[:, :, :2].astype(np.float64)
        for k, (l, r) in (("hip", ("lHip", "rHip")), ("sh", ("lSh", "rSh")), ("ear", ("lEar", "rEar")), ("eye", ("lEye", "rEye"))):
            d = a[:, J_[r]] - a[:, J_[l]]
            out[k][i:i + m] = np.arctan2(d[:, 0], -d[:, 1])
            if k == "hip": out["hipw"][i:i + m] = np.hypot(d[:, 0], d[:, 1])
            if k == "sh": out["shw"][i:i + m] = np.hypot(d[:, 0], d[:, 1])
        d = a[:, J_["nose"]] - a[:, J_["neck"]]
        out["nose"][i:i + m] = np.arctan2(d[:, 1], d[:, 0])
        i += m
    return out


def von_mises_kappa(R):
    """A1^{-1}(R) (Best & Fisher approximation)."""
    R = np.asarray(R, float)
    k = np.where(R < 0.53, 2 * R + R ** 3 + 5 * R ** 5 / 6,
                 np.where(R < 0.85, -0.4 + 1.39 * R + 0.43 / (1 - R), 1 / (R ** 3 - 4 * R ** 2 + 3 * R)))
    return k


def vm_halfwidth(kappa, level, ngrid=721):
    """Half-width h of the central von Mises interval with coverage `level` (numeric, vectorised over kappa)."""
    from scipy.special import i0e
    th = np.linspace(0, np.pi, ngrid)
    kap = np.asarray(kappa, float)[:, None]
    dens = np.exp(kap * (np.cos(th)[None] - 1)) / (2 * np.pi * i0e(kap))
    cdf = np.cumsum(dens, 1) * (th[1] - th[0]) * 2
    cdf /= cdf[:, -1:]
    idx = np.argmax(cdf >= level, 1)
    return th[idx]
