"""WHEN + WHERE v3 phases A (pool) and B (validation), GATE_when_where_v3.md draft 3.

Layout under --work W (phase P = A or B):
  W/bundles/f<k>/b<b>      replicate bundles (boot_refit.replicate_bundle), b = 0..WW3_B
  W/maps/b<b>/maps.json    P_v2 maps of replicate b (boot_refit --stage maps)
  W/<P>/m<M>/plan.json     possessions, release / placebo frames, subset flag, batches (stage build)
  W/<P>/m<M>/b<i>/         scratch (Mode 2 build of every candidate frame of the batch), point/ (point estimates per
                           clone), all/ (subset: every node), rep/<round>/b<b>.parquet, res/<possession>.npz
  W/A/delta.json, W/A/learned.json, W/frozen.json, W/B/verdict.json (ww3_verdict.py)

Stages (one process per (match, batch) for point / reps / assemble; environment = the batch scratch):
  build      --phase P --match M            candidate frames, possessions (A: WW3_POOL_N seeded; B: all), batches,
                                            one Mode 2 build per batch
  point      --phase P --match M --batch i  v1.0 bundle + map b0: every clone, coarse-to-fine lattice (gate F)
  reps       --phase P --match M --batch i --round x|r1|r2
                                            x: subset possessions, every option under every replicate;
                                            r1 / r2: the two pruning rounds (lib/ww3.py) for the other possessions
  learn-delta (A)                           delta per alpha from the pool subset, N-prune leave-one-possession-out
  assemble   --phase P --match M --batch i  res/<possession>.npz (options, point values, scored replicate matrix)
  learn (A)                                 alpha* (CITL root, whole pool) and LOMO roots -> W/A/learned.json
  freeze (A)                                W/frozen.json (every value phase B reads) and its sha256
Phase B stages refuse to run without W/frozen.json and an approval marker naming its sha256 and the GATE's.
Validation matches are refused in phase A and pool matches in phase B.
"""
import _paths  # noqa: F401  (sys.path: pipeline/, pipeline/lib/, src/)
import argparse
import gc
import json
import os
import resource
import subprocess
import time
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

import lcb as L
import where_aim as W
import ww3 as X
from analytics_cup import params as P

KEY = ["match_id", "event_id"]
GATE = Path(os.environ.get("HOME", "")) / "Desktop/z_repos/the-pass-you-didnt-make/football/when_where_2026-12-02/where_v2/GATE_when_where_v3.md"
POINT_COLS = ["kind", "node", "player_id", "is_receiver", "offside", "p_success", "p_v2", "ev_v2", "praw", "late", "offc",
              "X", "Y", "edge"]


def log(*a: object) -> None:
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def peak_gb() -> float:
    return max(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
               resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss) / 2 ** 30


def write_json(path: Path, obj: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=float), encoding="utf-8")
    tmp.replace(path)


def clone_parts(event_id: str) -> tuple[str, int]:
    base, frame = str(event_id).rsplit(P.WHEN_CLONE_SEP.value, 1)
    return base, int(frame)


def guard(phase: str, match: int | None, work: Path) -> None:
    if match is not None:
        if phase == "A" and match not in set(P.WW3_POOL.value):
            raise SystemExit(f"phase A runs on the burned pool only, not {match}")
        if phase == "B" and match not in set(P.WW3_VALIDATION.value):
            raise SystemExit(f"phase B runs on the validation matches only, not {match}")
    if phase == "B":
        probs = X.approval_problems(work / "frozen.json", GATE, work / "GATE_APPROVED.txt")
        if probs:
            raise SystemExit("phase B refused: " + "; ".join(probs))


def possession_order(event_ids: np.ndarray, seed: int, match: int) -> np.ndarray:
    """Seeded permutation of the possessions of a match (the subset and the pool sample are its first elements)."""
    e = np.sort(np.unique(np.asarray(event_ids).astype(str)))
    return e[np.random.default_rng([seed, match]).permutation(len(e))]


def placebo_frame(frames: np.ndarray, possession: str, seed: int) -> int:
    """W2: a release frame drawn uniformly from the possession's candidate frames (seeded per possession)."""
    f = np.sort(np.asarray(frames, int))
    return int(f[np.random.default_rng([seed, zlib.crc32(possession.encode())]).integers(len(f))])


def plan_possessions(cands: pd.DataFrame, phase: str, match: int, seed: int) -> pd.DataFrame:
    order = possession_order(cands["event_id"].to_numpy(), seed, match)
    if phase == "A":
        order = order[:P.WW3_POOL_N.value]
    sub = set(order[:P.WW3_SUBSET_N.value])
    g = cands[cands["event_id"].isin(order)].groupby("event_id")
    rows = [dict(possession=e, release=int(c["t_release"].iloc[0]), t0=int(c["t0"].iloc[0]), n_frames=len(c),
                 placebo=placebo_frame(c["frame"].to_numpy(), e, seed), subset=e in sub,
                 passer_id=int(c["passer_id"].iloc[0]), period=int(c["period"].iloc[0])) for e, c in g]
    return pd.DataFrame(rows).sort_values("possession").reset_index(drop=True)


def batches_of(plan: pd.DataFrame, size: int) -> list[list[str]]:
    out, cur, n = [], [], 0
    for r in plan.itertuples(index=False):
        if cur and n + r.n_frames > size:
            out.append(cur)
            cur, n = [], 0
        cur.append(r.possession)
        n += r.n_frames
    return out + ([cur] if cur else [])


def mdir(work: Path, phase: str, match: int) -> Path:
    return work / phase / f"m{match}"


def stage_build(a: argparse.Namespace) -> None:
    from analytics_cup import newmatch as N
    from analytics_cup import when_releases as WRel
    from analytics_cup.config import match_dir
    from analytics_cup.loaders import load_events
    from analytics_cup.tracking import tracking_arrays
    import ww3_pilot as WP
    d = mdir(a.work, a.phase, a.match)
    d.mkdir(parents=True, exist_ok=True)
    pf = d / "plan.json"
    if pf.exists():
        plan = pd.DataFrame(json.loads(pf.read_text(encoding="utf-8"))["possessions"])
        bl = json.loads(pf.read_text(encoding="utf-8"))["batches"]
    else:
        passes = pd.read_parquet(a.run / "cache" / "step1c_passes.parquet",
                                 filters=[("match_id", "in", list(P.WW3_POOL.value) + [a.match])])
        dist_max, z_max = WP.pool_controlled_limits(passes, a.match)
        pm = passes[passes["match_id"] == a.match].sort_values("frame_start")
        cands = WRel.candidate_frames(tracking_arrays(a.match), pm, dist_max, z_max)
        plan = plan_possessions(cands, a.phase, a.match, P.WW3_SEED.value)
        bl = batches_of(plan, P.WHEN_CHUNK_RELEASES.value)
        cands[cands["event_id"].isin(plan["possession"])].to_parquet(d / "cands.parquet", index=False)
        write_json(pf, dict(match=a.match, phase=a.phase, limits=[dist_max, z_max], n_executed=int(pm["event_id"].nunique()),
                            possessions=plan.to_dict("records"), batches=bl))
    cands = pd.read_parquet(d / "cands.parquet")
    events = load_events(a.match)
    bundle = N.load_bundle(a.bundle, verify=False)
    for i, poss in enumerate(bl):
        b = d / f"b{i}"
        if (b / "built.json").exists():
            continue
        t = time.time()
        c = cands[cands["event_id"].isin(poss)]
        mdir_ = WRel.write_release_match(match_dir(a.match), b / "match", WRel.release_events(events, c), a.match)
        N.build_components(mdir_, bundle, b / "scratch", extra_env={"AC_CONTACT_RULE": P.WHEN_CONTACT_RULE.value})
        write_json(b / "built.json", dict(possessions=poss, clones=len(c), build_s=time.time() - t, peak_gb=peak_gb()))
        log(f"match {a.match} batch {i}: {len(poss)} possessions, {len(c)} clones, {time.time() - t:.0f} s")


def load_plan(work: Path, phase: str, match: int) -> tuple[pd.DataFrame, list[list[str]]]:
    js = json.loads((mdir(work, phase, match) / "plan.json").read_text(encoding="utf-8"))
    return pd.DataFrame(js["possessions"]).set_index("possession"), js["batches"]


def fold_of(work: Path, match: int) -> int:
    from analytics_cup import newmatch as N
    return int(N.load_bundle(work / "bundles" / "f0" / "b0", verify=False).folds[int(match)])


def map_of(work: Path, b: int, phase: str, match: int) -> dict:
    """P_v2 map of replicate b: LOMO for a pool match (phase A), the frozen pool map for a validation match."""
    import where_v2_pretest as WV
    maps = json.loads((work / "maps" / f"b{b}" / "maps.json").read_text(encoding="utf-8"))
    m = WV.map_for(maps, match) if phase == "A" else maps["frozen"]
    return dict(beta=m["beta"], support=m["support"], spec=maps["spec"])


def pool_thresholds(v1_out: Path, match: int) -> tuple[float, float]:
    """R_max and q_late from the WHERE v1 realised files of the burned pool, without the match itself."""
    pool = set(int(m) for m in P.WW3_POOL.value) - {int(match)}
    files = [p for p in sorted((v1_out / "realised").glob("m*.parquet")) if int(p.stem[1:]) in pool]
    if len(files) != len(pool):
        raise SystemExit(f"realised files of the pool missing in {v1_out}/realised")
    r = pd.concat([pd.read_parquet(p) for p in files], ignore_index=True)
    late = r["late"].to_numpy(float)
    return (W.learned_quantile(r["travel"].to_numpy(float), P.V8_SURF_REACH_Q.value),
            W.learned_quantile(late[np.isfinite(late)], P.WHERE_Q_LATE.value))


def gate_masks(rmax: float, q_late: float, support: dict):
    import where_v2_pretest as WV
    base = WV.lattice_masks(rmax, q_late, support)

    def build(s: pd.DataFrame, geo: dict) -> dict[str, np.ndarray]:
        m = base(s, geo)
        return dict(score=m["gate"], gate=m["gate"])
    return build


def dest_rows(work: Path, phase: str, match: int) -> pd.DataFrame:
    """D_int rows of the match (int_status ok): pool from the b0 dest stage, validation from the phase-B dest stage."""
    p = work / "dest" / "b0" / "dest" / f"m{match}.parquet" if phase == "A" else work / "B" / "dest" / "dest" / f"m{match}.parquet"
    d = pd.read_parquet(p)
    d["event_id"] = d["event_id"].astype(str)
    return d[d["pt"] == "int"].set_index("event_id")


def batch_dir(a: argparse.Namespace) -> Path:
    return mdir(a.work, a.phase, a.match) / f"b{a.batch}"


def require_done(bd: Path, parts: list[str]) -> None:
    """A stage reads only the outputs of earlier stages that finished: each writes <part>/done.json at its end."""
    miss = [p for p in parts if not (bd / p / "done.json").exists()]
    if miss:
        raise SystemExit(f"{bd}: earlier stage not finished: {', '.join(miss)}")


def clone_rows(M, poss: list[str]) -> pd.DataFrame:
    import where_options as WO
    rows = WO.option_rows(M)[KEY].drop_duplicates().reset_index(drop=True)
    parts = rows["event_id"].map(clone_parts)
    rows["possession"], rows["frame"] = parts.str[0], parts.str[1].astype(int)
    return rows[rows["possession"].isin(poss)].sort_values(["possession", "frame"]).reset_index(drop=True)


def stage_point(a: argparse.Namespace) -> None:
    import where_options as WO
    plan, bl = load_plan(a.work, a.phase, a.match)
    bd = batch_dir(a)
    poss = bl[a.batch]
    M = WO.load_match(str(a.work / "bundles" / f"f{fold_of(a.work, a.match)}" / "b0"))
    mp = map_of(a.work, 0, a.phase, a.match)
    recal = (np.asarray(mp["beta"]), tuple(mp["spec"]))
    rmax, q_late = pool_thresholds(a.v1_out, a.match)
    masks = gate_masks(rmax, q_late, mp["support"])
    dest = dest_rows(a.work, a.phase, a.match)
    kern = P.WHERE_SCORING_KERNEL.value
    rows = clone_rows(M, poss)
    for r in rows.itertuples(index=False):
        sub = bool(plan.loc[r.possession, "subset"])
        for tag, mode in [("point", "refine")] + ([("all", "all")] if sub else []):
            out = bd / tag / f"{r.event_id}.parquet"
            if out.exists():
                continue
            out.parent.mkdir(parents=True, exist_ok=True)
            t = time.time()
            row = pd.DataFrame({"match_id": [M.match_id], "event_id": [r.event_id]})
            rec, scr, nodes = WO.pass_nodes(M, row, (0.0, 0.0), masks, (kern,), mode, recal)
            geo = dict(bx=rec["bx"], by=rec["by"], L=rec["pitch_L"], Wd=rec["pitch_W"], shape=(rec["nx"], rec["ny"]))
            gate = masks(scr, geo)["gate"]
            edge = W.edge_mask(gate.reshape(rec["nx"], rec["ny"])).ravel()
            aim = (nodes["kind"] == "aim").to_numpy()
            nd = nodes["node"].to_numpy(int)
            team_xy = WO.option_rows(M, row).set_index("player_id")[["x", "y"]]
            nodes["X"] = np.where(aim, scr["X"].to_numpy()[np.where(aim, nd, 0)],
                                  team_xy.reindex(nodes["player_id"])["x"].to_numpy())
            nodes["Y"] = np.where(aim, scr["Y"].to_numpy()[np.where(aim, nd, 0)],
                                  team_xy.reindex(nodes["player_id"])["y"].to_numpy())
            nodes["edge"] = np.where(aim, edge[np.where(aim, nd, 0)], False)
            extra = {}
            if r.frame == int(plan.loc[r.possession, "release"]) and r.possession in dest.index:
                dr = dest.loc[r.possession]
                j = int(np.argmin(np.hypot(scr["X"].to_numpy() - dr["X"], scr["Y"].to_numpy() - dr["Y"])))
                extra = dict(d_edge=bool(edge[j]), d_in_f=bool(gate[j]), d_node=j)
            W.atomic_write_parquet(nodes[POINT_COLS].assign(event_id=r.event_id, frame=int(r.frame), **extra), out)
            del nodes, scr
            gc.collect()
            log(f"{tag} {r.event_id}: {int(aim.sum())} aims, {time.time() - t:.1f} s, peak {peak_gb():.2f} GB")
    write_json(bd / "point" / "done.json", dict(clones=len(rows), possessions=sorted(set(rows["possession"]))))


def options(bd: Path, tag: str, poss: str, rel: pd.Series) -> pd.DataFrame:
    """Options of a possession over every candidate frame: opt id, frame, level vs the release, point values."""
    files = sorted((bd / tag).glob(f"{poss}{P.WHEN_CLONE_SEP.value}*.parquet"))
    if not files:
        return pd.DataFrame(columns=POINT_COLS + ["event_id", "frame", "opt", "comp_chosen", "comp_placebo"])
    t = pd.concat([pd.read_parquet(p) for p in files], ignore_index=True)
    team = (t["kind"] == "team").to_numpy()
    t["opt"] = np.where(team, "t" + t["player_id"].astype(str), "a" + t["node"].astype(str))
    t["comp_chosen"] = team & t["is_receiver"].astype(bool) & (t["frame"] == int(rel["release"]))
    t["comp_placebo"] = team & t["is_receiver"].astype(bool) & (t["frame"] == int(rel["placebo"]))
    t = t[~(team & t["offside"].astype(bool)) | t["comp_chosen"] | t["comp_placebo"]]
    return t.sort_values(["frame", "opt"]).reset_index(drop=True)


def scorable(t: pd.DataFrame) -> bool:
    """A possession enters the analysis only when the pipeline kept its release clone with the played receiver
    (otherwise its chosen option does not exist and nothing is paired against it)."""
    return int(t["comp_chosen"].astype(bool).sum()) == 1


def comparators(t: pd.DataFrame) -> dict[str, int]:
    out = {}
    for name in ("chosen", "placebo"):
        j = np.flatnonzero(t[f"comp_{name}"].to_numpy())
        if len(j) == 1:
            out[name] = int(j[0])
    if "chosen" not in out:
        raise RuntimeError("possession without its chosen option")
    return out


def level_of(t: pd.DataFrame, release: int) -> np.ndarray:
    return X.levels((t["kind"] == "aim").to_numpy(), t["frame"].to_numpy(), release)


def rep_table(bd: Path, rounds: list[str]) -> pd.DataFrame:
    """Every replicate score of the batch: (event_id, opt) x b -> ev_v2."""
    parts = []
    for rd in rounds:
        for p in sorted((bd / "rep" / rd).glob("b*.parquet")):
            parts.append(pd.read_parquet(p).assign(b=int(p.stem[1:])))
    if not parts:
        return pd.DataFrame(columns=["event_id", "opt", "b", "ev_v2"])
    return pd.concat(parts, ignore_index=True).drop_duplicates(["event_id", "opt", "b"])


def matrix(t: pd.DataFrame, reps: pd.DataFrame, n_b: int) -> tuple[np.ndarray, np.ndarray]:
    """(scored mask, E of the scored rows) for the options t from the replicate table (rows scored under every b)."""
    key = t["event_id"] + "|" + t["opt"]
    w = reps.assign(k=reps["event_id"] + "|" + reps["opt"]).pivot_table(index="k", columns="b", values="ev_v2")
    w = w.reindex(columns=range(1, n_b + 1))
    full = w.dropna()
    m = key.isin(full.index).to_numpy()
    return m, full.loc[key[m]].to_numpy(float)


def alphas_for(a: argparse.Namespace) -> list[tuple[float, float]]:
    """(alpha, delta) pairs whose pruning must be exact: phase A every grid level, phase B alpha* only."""
    if a.phase == "A":
        d = json.loads((a.work / "A" / "delta.json").read_text(encoding="utf-8"))
        return [(float(x), float(y)) for x, y in zip(d["grid"], d["delta"])]
    fz = json.loads((a.work / "frozen.json").read_text(encoding="utf-8"))
    return [(float(fz["alpha"]), float(fz["delta"]))]


Want = dict[str, tuple[np.ndarray, np.ndarray]]


def wanted(a: argparse.Namespace, bd: Path, plan: pd.DataFrame, poss: list[str]) -> Want:
    """event_id (clone) -> (aim nodes, teammate player ids) to score in this round."""
    want: dict[str, tuple[set[int], set[int]]] = {}
    reps = rep_table(bd, ["r1"]) if a.round == "r2" else None
    for pos in poss:
        sub = bool(plan.loc[pos, "subset"])
        if (a.round == "x") != sub:
            continue
        rel = plan.loc[pos]
        t = options(bd, "point", pos, rel)
        if not scorable(t):
            continue
        cmp = comparators(t)
        if a.round == "x":
            m = np.ones(len(t), bool)
        else:
            gap = t["ev_v2"].to_numpy(float) - t["ev_v2"].to_numpy(float)[cmp["chosen"]]
            m = X.first_round(gap, level_of(t, int(rel["release"])), list(cmp.values()), P.WW3_ROUND1_SHARE.value)
            if a.round == "r2":
                sc, E = matrix(t, reps, P.WW3_B.value)
                need = np.zeros(len(t), bool)
                for name, c in cmp.items():
                    if not sc[c]:
                        raise RuntimeError(f"{pos}: comparator {name} not scored in round 1")
                    rf = int(rel["release"] if name == "chosen" else rel["placebo"])
                    lv = level_of(t, rf)
                    g = t["ev_v2"].to_numpy(float) - t["ev_v2"].to_numpy(float)[c]
                    cr = int(np.flatnonzero(np.flatnonzero(sc) == c)[0])
                    for alpha, delta in alphas_for(a):
                        need |= X.round_two(g, lv, sc, L.paired_lcb(E, cr, alpha), delta)
                m = need & ~sc
        aim = (t["kind"] == "aim").to_numpy()
        sel = t[m]
        for e, n, pid, is_aim in zip(sel["event_id"], sel["node"], sel["player_id"], aim[m]):
            w = want.setdefault(e, (set(), set()))
            if is_aim:
                w[0].add(int(n))
            else:
                w[1].add(int(pid))
    return {e: (np.array(sorted(n), dtype=np.int64), np.array(sorted(p), dtype=np.int64)) for e, (n, p) in want.items()}


def score_many(M, want: Want, recal: tuple, rho: float) -> pd.DataFrame:
    """The aim nodes and teammates want[clone] = (nodes, player ids) of every clone under the loaded model: ev_v2 (point
    features recomputed for those nodes only; no lattice screen). All clones go through one chunked scoring call, so
    the fixed cost of a call is paid once per batch; a row's score does not depend on the other rows of its chunk."""
    import where_options as WO
    keys = pd.DataFrame({"match_id": M.match_id, "event_id": list(want)})
    rows_all = WO.option_rows(M, keys)
    parts = []
    for e, (nodes, team) in want.items():
        rows = rows_all[rows_all["event_id"] == e].reset_index(drop=True)
        tr = rows[rows["player_id"].isin(team)].reset_index(drop=True)
        if len(tr):
            parts.append(WO.teammate_aims(M, tr, rho, 0).assign(_node=-1, _kind="team"))
        if len(nodes):
            one = rows.iloc[[0]]
            gx, gy = WO.pitch_grid(float(one["pitch_L"].iloc[0]), float(one["pitch_W"].iloc[0]), P.WHERE_AIM_H_M.value)
            GX, GY = np.meshgrid(gx, gy, indexing="ij")
            Xn, Yn = GX.ravel()[nodes], GY.ravel()[nodes]
            pf = WO.point_features(M, rows, Xn, Yn)
            a = WO.lattice_aims(M, rows, Xn, Yn, pf["recv"], rho, 0).assign(_node=nodes, _kind="aim")
            for c, k in zip(WO.FEATURE_COLS, ("p", "late", "offc", "margin")):
                a[f"_f_{c}"] = np.asarray(pf[k], float)
            parts.append(a)
    f = WO.with_oidx(M, pd.concat(parts, ignore_index=True))
    res = WO.score_chunked(M, f, P.WHERE_BATCH_AIMS.value)
    for c in ("_node", "_kind"):
        res[c] = f[c].to_numpy()
    aim = (res["_kind"] == "aim").to_numpy()
    for c in WO.FEATURE_COLS:
        res[c] = np.nan
        res.loc[aim, c] = f.loc[aim, f"_f_{c}"].to_numpy(float)
    if aim.all():
        return finish(res, aim, recal)
    tm = res[~aim]
    tr = WO.s_eid(rows_all).merge(WO.s_eid(tm[WO.OKEYS + ["traj"]]), on=WO.OKEYS, how="inner").reset_index(drop=True)
    tf = WO.teammate_features(M, tr)
    tf.index = pd.MultiIndex.from_arrays([tr["event_id"].astype(str), tr["player_id"].to_numpy()])
    ix = pd.MultiIndex.from_arrays([res.loc[~aim, "event_id"].astype(str), res.loc[~aim, "player_id"].to_numpy()])
    for c in WO.FEATURE_COLS:
        res.loc[~aim, c] = tf.loc[ix, c].to_numpy()
    return finish(res, aim, recal)


def finish(res: pd.DataFrame, aim: np.ndarray, recal: tuple) -> pd.DataFrame:
    import where_options as WO
    res = WO.with_recal(res, recal)
    opt = np.where(aim, "a" + res["_node"].astype(str), "t" + res["player_id"].astype(str))
    return pd.DataFrame({"event_id": res["event_id"].astype(str).to_numpy(), "opt": opt,
                         "ev_v2": res["ev_v2"].to_numpy(float)})


def stage_reps(a: argparse.Namespace) -> None:
    import where_options as WO
    plan, bl = load_plan(a.work, a.phase, a.match)
    bd = batch_dir(a)
    require_done(bd, ["point"] + (["rep/r1"] if a.round == "r2" else []))
    want = wanted(a, bd, plan, bl[a.batch])
    k = fold_of(a.work, a.match)
    rho = dict(P.WHERE_KERNEL_RHO.value)[P.WHERE_SCORING_KERNEL.value]
    out = bd / "rep" / a.round
    out.mkdir(parents=True, exist_ok=True)
    n_opt = sum(len(v[0]) + len(v[1]) for v in want.values())
    log(f"match {a.match} batch {a.batch} round {a.round}: {len(want)} clones, {n_opt} options per replicate")
    for b in range(1, P.WW3_B.value + 1):
        f = out / f"b{b}.parquet"
        if f.exists() or not want:
            continue
        t = time.time()
        M = WO.load_match(str(a.work / "bundles" / f"f{k}" / f"b{b}"))
        mp = map_of(a.work, b, a.phase, a.match)
        recal = (np.asarray(mp["beta"]), tuple(mp["spec"]))
        res = score_many(M, want, recal, rho)
        W.atomic_write_parquet(res, f)
        del M, res
        gc.collect()
        log(f"  b {b}: {time.time() - t:.0f} s, peak {peak_gb():.2f} GB")
    write_json(out / "done.json", dict(clones=len(want), aims=n_opt, b=P.WW3_B.value))


def possession_arrays(bd: Path, pos: str, rel: pd.Series, reps: pd.DataFrame) -> dict:
    t = options(bd, "point", pos, rel)
    sc, E = matrix(t, reps, P.WW3_B.value)
    cmp = comparators(t)
    arr = {c: t[c].to_numpy() for c in ("frame", "opt", "kind", "player_id", "p_success", "p_v2", "ev_v2", "praw",
                                         "late", "offc", "X", "Y", "edge")}
    arr["kind"] = arr["kind"].astype(str)
    arr["opt"] = arr["opt"].astype(str)
    arr.update(scored=sc, E=E.astype(np.float32), chosen=cmp["chosen"], placebo=cmp.get("placebo", -1),
               release=int(rel["release"]), placebo_frame=int(rel["placebo"]), t0=int(rel["t0"]),
               subset=bool(rel["subset"]))
    for c in ("d_edge", "d_in_f", "d_node"):
        v = t[c].dropna() if c in t else pd.Series(dtype=float)
        arr[c] = float(v.iloc[0]) if len(v) else np.nan
    return arr


def stage_assemble(a: argparse.Namespace) -> None:
    plan, bl = load_plan(a.work, a.phase, a.match)
    bd = batch_dir(a)
    require_done(bd, ["point", "rep/x", "rep/r1", "rep/r2"])
    reps = rep_table(bd, ["x", "r1", "r2"])
    (bd / "res").mkdir(parents=True, exist_ok=True)
    for pos in bl[a.batch]:
        f = bd / "res" / f"{pos}.npz"
        if f.exists() or (bd / "res" / f"{pos}.dropped.json").exists():
            continue
        if not scorable(options(bd, "point", pos, plan.loc[pos])):
            write_json(bd / "res" / f"{pos}.dropped.json", dict(possession=pos, reason="release clone or chosen option "
                                                                 "not produced by the pipeline"))
            log(f"{pos}: dropped (no chosen option)")
            continue
        arr = possession_arrays(bd, pos, plan.loc[pos], reps)
        if arr["subset"] and not arr["scored"].all():
            raise RuntimeError(f"{pos}: subset possession not scored on every option")
        tmp = f.with_name(f.name + ".part")
        with open(tmp, "wb") as fh:
            np.savez_compressed(fh, **arr)
        tmp.replace(f)
    log(f"match {a.match} batch {a.batch}: {len(bl[a.batch])} possessions assembled")


def all_res(work: Path, phase: str, matches: tuple[int, ...]) -> list[tuple[int, str, dict]]:
    out = []
    for m in matches:
        for f in sorted(mdir(work, phase, m).glob("b*/res/*.npz")):
            z = np.load(f, allow_pickle=False)
            out.append((m, f.stem, {k: z[k] for k in z.files}))
    return out


def subset_mats(work: Path, phase: str, matches: tuple[int, ...]) -> list[tuple[int, str, np.ndarray, np.ndarray, list]]:
    """Subset possessions straight from the point tables and round x (before assemble)."""
    out = []
    for m in matches:
        plan, bl = load_plan(work, phase, m)
        for i, poss in enumerate(bl):
            bd = mdir(work, phase, m) / f"b{i}"
            sub = [p for p in poss if bool(plan.loc[p, "subset"])]
            if not sub:
                continue
            require_done(bd, ["point", "rep/x"])
            reps = rep_table(bd, ["x"])
            for pos in sub:
                t = options(bd, "point", pos, plan.loc[pos])
                if not scorable(t):
                    continue
                sc, E = matrix(t, reps, P.WW3_B.value)
                if not sc.all():
                    raise RuntimeError(f"{m} {pos}: round x incomplete")
                out.append((m, pos, t["ev_v2"].to_numpy(float), E, list(comparators(t).values())))
    return out


def stage_learn_delta(a: argparse.Namespace) -> None:
    mats = subset_mats(a.work, "A", tuple(P.WW3_POOL.value))
    grid = [float(x) for x in P.WW3_ALPHA_GRID.value]
    if len(mats) < 2:
        raise SystemExit(f"learn-delta needs at least two exhaustive possessions, found {len(mats)}")
    deltas, nprune = [], []
    for alpha in grid:
        own = [X.delta_over(e, E, cmp, alpha) for _, _, e, E, cmp in mats]
        deltas.append(float(max(own)))
        for i, (_, pos, e, E, cmp) in enumerate(mats):
            d = max(v for j, v in enumerate(own) if j != i)
            nprune.append(dict(alpha=alpha, possession=pos, held_out_ok=bool(own[i] <= d)))
    np_ = pd.DataFrame(nprune).groupby("alpha")["held_out_ok"].mean().to_dict()
    write_json(a.work / "A" / "delta.json", dict(grid=grid, delta=deltas, n_possessions=len(mats),
                                                  n_prune_share_held_out_within=np_))
    log(dict(zip(grid, np.round(deltas, 5))), np_)


def possession_stats(arr: dict, alpha: float) -> dict:
    """Decomposition and argmaxes of one possession at alpha (scored rows only: exact by the pruning rule)."""
    sc = arr["scored"]
    idx = np.flatnonzero(sc)
    ch = int(np.flatnonzero(idx == int(arr["chosen"]))[0])
    lv = X.levels(arr["kind"][sc] == "aim", arr["frame"][sc], int(arr["release"]))
    Lp = L.paired_lcb(arr["E"].astype(float), ch, alpha)
    out = X.decomposition(X.set_refs(Lp, lv))
    for s, mem in X.MEMBERS.items():
        m = np.isin(lv, mem)
        out[f"j_{s}"] = int(idx[np.flatnonzero(m)[np.argmax(Lp[m])]])
    if int(arr["placebo"]) >= 0:
        pl = int(np.flatnonzero(idx == int(arr["placebo"]))[0]) if sc[int(arr["placebo"])] else -1
        if pl >= 0:
            lvp = X.levels(arr["kind"][sc] == "aim", arr["frame"][sc], int(arr["placebo_frame"]))
            out["R_T_placebo"] = X.decomposition(X.set_refs(L.paired_lcb(arr["E"].astype(float), pl, alpha), lvp))["R_T"]
    return out


def sel_played(arr: dict, st: dict, recv: int, d_int: tuple[float, float] | None) -> dict[str, tuple[bool, float]]:
    """Selected-and-played flags and P_v2 of the selected option for the three levels (design section 3)."""
    out = {}
    for lvl, j in (("choice", st["j_C"]), ("time", st["j_F"]), ("where", st["j_CW"])):
        lv = X.levels(np.array([arr["kind"][j] == "aim"]), np.array([arr["frame"][j]]), int(arr["release"]))[0]
        f = X.selected_and_played(lv, int(arr["player_id"][j]), int(arr["frame"][j]),
                                  (float(arr["X"][j]), float(arr["Y"][j])), recv, int(arr["release"]), d_int,
                                  P.WW3_TIME_K.value, P.WHERE_AIM_H_M.value)
        out[lvl] = (bool(f[lvl]), float(arr["p_v2"][j]))
    return out


def outcomes(work: Path, phase: str, m: int) -> pd.DataFrame:
    d = dest_rows(work, phase, m)
    return d[["succ", "X", "Y", "player_id", "int_status"]]


def stage_learn(a: argparse.Namespace) -> None:
    grid = [float(x) for x in P.WW3_ALPHA_GRID.value]
    res = all_res(a.work, "A", tuple(P.WW3_POOL.value))
    rows = []
    for m, pos, arr in res:
        oc = outcomes(a.work, "A", m)
        if pos not in oc.index:
            continue
        o = oc.loc[pos]
        d_int = (float(o["X"]), float(o["Y"])) if o["int_status"] == "ok" else None
        recv = int(arr["player_id"][int(arr["chosen"])])
        for alpha in grid:
            sp = sel_played(arr, possession_stats(arr, alpha), recv, d_int)
            for lvl, (flag, p) in sp.items():
                if flag:
                    rows.append(dict(match=m, possession=pos, alpha=alpha, level=lvl, succ=float(o["succ"]), p=p))
    t = pd.DataFrame(rows, columns=["match", "possession", "alpha", "level", "succ", "p"])
    if t.empty:
        raise SystemExit(f"no selected-and-played event in {len(res)} pool possessions: alpha* is not identified")
    curve = t.groupby("alpha").apply(lambda g: X.citl(g["succ"], g["p"]), include_groups=False).reindex(grid)
    alpha, status = L.alpha_root(grid, curve.to_numpy())
    lomo = {}
    for m in P.WW3_POOL.value:
        c = t[t["match"] != m].groupby("alpha").apply(lambda g: X.citl(g["succ"], g["p"]), include_groups=False)
        lomo[str(m)] = L.alpha_root(grid, c.reindex(grid).to_numpy())
    dl = json.loads((a.work / "A" / "delta.json").read_text(encoding="utf-8"))
    out = dict(alpha=alpha, status=status, citl=curve.to_dict(), lomo=lomo, n_events=t.groupby("alpha").size().to_dict(),
               delta=X.delta_at(alpha, dl["grid"], dl["delta"]), n_possessions=len(res),
               akm_fallback=status != "interior")
    write_json(a.work / "A" / "learned.json", out)
    log(out)


def stage_freeze(a: argparse.Namespace) -> None:
    ln = json.loads((a.work / "A" / "learned.json").read_text(encoding="utf-8"))
    dl = json.loads((a.work / "A" / "delta.json").read_text(encoding="utf-8"))
    files = sorted(list((a.work / "maps").glob("b*/maps.json")) + list((a.work / "bundles").glob("f*/b*/cache/*")))
    thresholds = {str(m): pool_thresholds(a.v1_out, m) for m in P.WW3_VALIDATION.value}
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    fz = dict(alpha=ln["alpha"], alpha_status=ln["status"], akm_fallback=ln["akm_fallback"], delta=ln["delta"],
              delta_grid=dl, frame_step=P.WW3_FRAME_STEP.value, B=P.WW3_B.value, subset_n=P.WW3_SUBSET_N.value,
              round1_share=P.WW3_ROUND1_SHARE.value, thresholds=thresholds, commit=commit,
              params={k: getattr(P, k).value for k in dir(P) if k.startswith("WW3_")},
              files={str(p.relative_to(a.work)): X.sha256_file(p) for p in files if p.is_file()})
    write_json(a.work / "frozen.json", fz)
    log(f"frozen: alpha {fz['alpha']} ({fz['alpha_status']}), delta {fz['delta']}, sha256 "
        f"{X.sha256_file(a.work / 'frozen.json')}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["build", "point", "reps", "learn-delta", "assemble", "learn", "freeze"])
    ap.add_argument("--phase", choices=["A", "B"], required=True)
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--match", type=int)
    ap.add_argument("--batch", type=int)
    ap.add_argument("--round", choices=["x", "r1", "r2"])
    ap.add_argument("--run", type=Path, default=Path(os.environ.get("HOME", "")) / "Desktop/z_repos/tpydm_run_final2")
    ap.add_argument("--bundle", type=Path)
    ap.add_argument("--v1-out", type=Path, default=Path(os.environ.get("HOME", "")) / "Desktop/z_repos/where_work/out")
    a = ap.parse_args()
    if a.stage in ("learn-delta", "learn", "freeze") and a.phase != "A":
        raise SystemExit(f"{a.stage} is a phase A stage")
    guard(a.phase, a.match, a.work)
    if a.bundle is None:
        a.bundle = a.run / "cache" / "model_bundle"
    {"build": stage_build, "point": stage_point, "reps": stage_reps, "learn-delta": stage_learn_delta,
     "assemble": stage_assemble, "learn": stage_learn, "freeze": stage_freeze}[a.stage](a)


if __name__ == "__main__":
    main()
