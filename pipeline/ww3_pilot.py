"""Pilot A0 of WHEN + WHERE v3 (GATE_when_where_v3.md section 6): cost of the full space-time product on burned data.

The option set of a possession is the full product: at EVERY candidate frame from reception to release (when_releases.
candidate_frames, the WHEN definition) the teammates and the aim points of the h-lattice (coarse-to-fine, where_options.
pass_nodes). Stages:

    build   --run R --work W [--match M] [--n N]   seeded N possessions of M (every executed pass, failed ones too),
            one Mode 2 build of all their candidate frames -> W/rel/<M> (kept: the scratch the next stages run in)
    points  --bundle B --work W --tag T [--mode refine|all] [--possessions K]
            (process environment = the scratch W/rel/<M>) every clone event scored with bundle B -> W/<T>/rec, W/<T>/nodes
    summary --work W                               cost per possession (candidates, ms per frame, RSS), the N-lattice
            check (refine vs all), the frame-step NW check, pruning across frames on the replicate-scored possessions
            and the projected cost of the full run -> W/pilot_summary.json

A points run with a replicate bundle (boot_refit.replicate_bundle) on the first WW3_PILOT_EXHAUSTIVE possessions in
mode all gives the replicate matrix of every option of those possessions (N-prune, learned delta).
"""
import _paths  # noqa: F401  (sys.path: pipeline/, pipeline/lib/, src/)
import argparse
import gc
import json
import os
import resource
import time
from pathlib import Path

import numpy as np
import pandas as pd

import lcb as L
import where_aim as W
from analytics_cup import params as P

KEY = ["match_id", "event_id"]


def log(*a: object) -> None:
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def peak_gb() -> float:
    return max(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
               resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss) / 2 ** 30


def pick_possessions(event_ids: np.ndarray, n: int, seed: int) -> np.ndarray:
    """n seeded possessions (sorted event ids) of a match; all of them when n >= their number."""
    e = np.sort(np.unique(np.asarray(event_ids).astype(str)))
    if n >= len(e):
        return e
    return np.sort(np.random.default_rng(seed).choice(e, n, replace=False))


def clone_parts(event_id: str) -> tuple[str, int]:
    base, frame = str(event_id).rsplit(P.WHEN_CLONE_SEP.value, 1)
    return base, int(frame)


def pool_controlled_limits(passes: pd.DataFrame, match_id: int) -> tuple[float, float]:
    """WHEN q_ctrl limits (when_releases.controlled_limits) learned on the burned pool matches other than match_id: no
    validation or excluded match enters."""
    from analytics_cup import when_releases as WRel
    return WRel.controlled_limits(passes[passes["match_id"].isin(P.WW3_POOL.value)], match_id)


def stage_build(a: argparse.Namespace) -> None:
    from analytics_cup import newmatch as N
    from analytics_cup import when_releases as WRel
    from analytics_cup.config import match_dir
    from analytics_cup.loaders import load_events
    from analytics_cup.tracking import tracking_arrays
    if a.match not in set(P.WW3_POOL.value):
        raise SystemExit("the pilot runs on a burned pool match only")
    run, d = Path(a.run), a.work / "rel" / str(a.match)
    d.mkdir(parents=True, exist_ok=True)
    passes = pd.read_parquet(run / "cache" / "step1c_passes.parquet", filters=[("match_id", "in", list(P.WW3_POOL.value))])
    dist_max, z_max = pool_controlled_limits(passes, a.match)
    pm = passes[passes["match_id"] == a.match].sort_values("frame_start")
    n_match = int(pm["event_id"].nunique())
    pm = pm[pm["event_id"].astype(str).isin(pick_possessions(pm["event_id"].to_numpy(), a.n, P.WW3_SEED.value))]
    ta = tracking_arrays(a.match)
    cands = WRel.candidate_frames(ta, pm, dist_max, z_max)
    del ta, passes
    cands.to_parquet(d / "cands.parquet", index=False)
    t = time.time()
    mdir = WRel.write_release_match(match_dir(a.match), d / "match", WRel.release_events(load_events(a.match), cands),
                                    a.match)
    bundle = N.load_bundle(run / "cache" / "model_bundle", verify=False)
    N.build_components(mdir, bundle, d / "scratch", extra_env={"AC_CONTACT_RULE": P.WHEN_CONTACT_RULE.value})
    info = dict(match=a.match, possessions=int(cands["event_id"].nunique()), clones=len(cands),
                n_executed_in_match=n_match, build_s=time.time() - t, peak_gb=peak_gb())
    (d / "build.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    log(info)


def score_masks(rmax: float, q_late: float, only_nodes: np.ndarray | None):
    import where_v2_pretest as WV
    base = WV.lattice_masks(rmax, q_late, None)

    def build(s: pd.DataFrame, geo: dict) -> dict[str, np.ndarray]:
        m = base(s, geo)
        if only_nodes is None:
            return m
        keep = np.zeros(len(s), bool)
        keep[only_nodes] = True
        return dict(score=m["score"] & keep)
    return build


def stage_points(a: argparse.Namespace) -> None:
    import where_options as WO
    import where_v2_pretest as WV
    M = WO.load_match(str(a.bundle))
    if M.match_id not in set(P.WW3_POOL.value):
        raise SystemExit("the pilot runs on a burned pool match only")
    rows = WO.option_rows(M)[KEY].drop_duplicates().reset_index(drop=True)
    parts = rows["event_id"].map(clone_parts)
    rows["possession"], rows["frame"] = parts.str[0], parts.str[1].astype(int)
    keep = np.sort(rows["possession"].unique())[:a.possessions] if a.possessions else rows["possession"].unique()
    rows = rows[rows["possession"].isin(keep)].sort_values(["possession", "frame"]).reset_index(drop=True)
    rmax, q_late = WV.thresholds(a.v1_out, M.match_id)
    ref = a.work / a.ref_tag / "nodes" if a.ref_tag else None
    dirs = {k: a.work / a.tag / k for k in ("rec", "nodes")}
    for p in dirs.values():
        p.mkdir(parents=True, exist_ok=True)
    kern = (P.WHERE_SCORING_KERNEL.value,)
    for r in rows.itertuples(index=False):
        out = W.batch_path(dirs["rec"], M.match_id, r.event_id, None, 0)
        if out.exists():
            continue
        only = None
        if ref is not None:
            prev = pd.read_parquet(W.batch_path(ref, M.match_id, r.event_id, None, 0), columns=["kind", "node"])
            only = prev.loc[prev["kind"] == "aim", "node"].to_numpy(int)
        row = pd.DataFrame({"match_id": [M.match_id], "event_id": [r.event_id]})
        t, c = time.time(), time.process_time()
        rec, _, nodes = WO.pass_nodes(M, row, (0.0, 0.0), score_masks(rmax, q_late, only), kern,
                                      "all" if only is not None else a.mode, None)
        rec.update(wall_s=time.time() - t, cpu_s=time.process_time() - c, peak_gb=peak_gb(), possession=r.possession,
                   frame=int(r.frame), tag=a.tag, mode="all" if only is not None else a.mode, bundle=str(a.bundle))
        cols = ["kind", "node", "player_id", "is_receiver", "offside", "p_success", "ev"]
        W.atomic_write_parquet(nodes[cols].assign(match_id=M.match_id, event_id=r.event_id),
                               W.batch_path(dirs["nodes"], M.match_id, r.event_id, None, 0))
        W.atomic_write_parquet(pd.DataFrame([rec]), out)
        del nodes
        gc.collect()
        log(f"{r.event_id}: {rec['n_scored']} aim nodes, {rec['wall_s']:.1f} s, peak {rec['peak_gb']:.2f} GB")


def option_table(work: Path, tag: str) -> pd.DataFrame:
    """Every scored option of a points run: possession, frame, option id (kind:node or team:player), ev, chosen flag.
    option = the v1.0 option set (not an offside teammate, or the chosen one: the played pass is always the
    comparator, also when its receiver is flagged offside)."""
    nd = pd.concat([pd.read_parquet(p) for p in sorted((work / tag / "nodes").glob("*.parquet"))], ignore_index=True)
    parts = nd["event_id"].map(clone_parts)
    nd["possession"], nd["frame"] = parts.str[0], parts.str[1].astype(int)
    team = nd["kind"] == "team"
    nd["opt"] = np.where(team, "t" + nd["player_id"].astype(str), "a" + nd["node"].astype(str))
    nd["chosen"] = team & nd["is_receiver"].astype(bool)
    last = nd.groupby("possession")["frame"].transform("max")
    nd["chosen"] &= nd["frame"] == last
    nd["option"] = ~(team & nd["offside"].astype(bool)) | nd["chosen"]
    return nd


def frame_step_check(tab: pd.DataFrame, k: int) -> dict[str, float | bool]:
    """NW criterion (GATE_when_where_v3.md section 4) of keeping every k-th candidate frame counted back from the
    release (the release frame always kept) against every frame, on point estimates: per possession the argmax frame
    and Ref = max gap to the chosen option."""
    t = tab[tab["option"]]
    last = t.groupby("possession")["frame"].transform("max")
    keep = ((last - t["frame"]) % k) == 0
    rows = []
    for pos, g in t.groupby("possession"):
        ch = float(g.loc[g["chosen"], "ev"].max())
        full = g.loc[g["ev"].idxmax()]
        gk = g[keep.loc[g.index]]
        sub = gk.loc[gk["ev"].idxmax()]
        rows.append((float(full["ev"]) - ch, float(sub["ev"]) - ch, int(full["frame"]), int(sub["frame"])))
    r = pd.DataFrame(rows, columns=["ref", "ref_k", "f", "f_k"])
    sd = float(r["ref"].std(ddof=1)) if len(r) > 1 else np.nan
    within = float((np.abs(r["f"] - r["f_k"]) <= P.WHEN_NW_FRAME_TOLERANCE.value).mean())
    dshare = float(np.abs(r["ref"] - r["ref_k"]).mean() / sd) if sd and sd > 0 else np.nan
    return dict(k=k, n=len(r), argmax_within_tol=within, d_ref_share_sd=dshare,
                accept=bool(within >= P.WHEN_NW_ARGMAX_SHARE.value and dshare <= P.WHEN_NW_DR_SD_SHARE.value))


def per_possession_ref(tab: pd.DataFrame) -> pd.Series:
    """Per possession (Ref = max ev - ev of the chosen option, argmax option id) over the options of tab."""
    out = {}
    for pos, g in tab[tab["option"]].groupby("possession"):
        out[pos] = (float(g["ev"].max() - g.loc[g["chosen"], "ev"].max()), g.loc[g["ev"].idxmax(), "opt"])
    return pd.Series(out, dtype=object)


def lattice_check(refine: pd.DataFrame, full: pd.DataFrame) -> dict[str, float | bool]:
    """N-lattice: coarse-to-fine (refine) against every feasible node (all) on the same possessions, same NW criterion
    on the per-possession Ref and argmax option."""
    a, b = per_possession_ref(refine), per_possession_ref(full)
    common = a.index.intersection(b.index)
    ra, rb = np.array([a[i][0] for i in common]), np.array([b[i][0] for i in common])
    same = float(np.mean([a[i][1] == b[i][1] for i in common])) if len(common) else np.nan
    sd = float(rb.std(ddof=1)) if len(rb) > 1 else np.nan
    dshare = float(np.abs(ra - rb).mean() / sd) if sd and sd > 0 else np.nan
    return dict(n=len(common), argmax_identical=same, d_ref_share_sd=dshare,
                accept=bool(same >= P.WHEN_NW_ARGMAX_SHARE.value and dshare <= P.WHEN_NW_DR_SD_SHARE.value))


def replicate_matrix(work: Path, point_tag: str, rep_tags: list[str]) -> dict[str, tuple[np.ndarray, np.ndarray, int]]:
    """Per possession scored under every replicate: (point estimates e, replicate matrix E, chosen row) over the
    options of the full product."""
    base = option_table(work, point_tag)
    reps = [option_table(work, t) for t in rep_tags]
    key = ["possession", "frame", "opt"]
    out = {}
    for pos in sorted(set.intersection(*[set(r["possession"]) for r in reps])):
        g = base[(base["possession"] == pos) & base["option"]].set_index(key)
        cols = [r[(r["possession"] == pos) & r["option"]].set_index(key)["ev"] for r in reps]
        idx = g.index
        for c in cols:
            idx = idx.intersection(c.index)
        g = g.loc[idx]
        ch = np.flatnonzero(g["chosen"].to_numpy())
        if len(ch) != 1:
            raise RuntimeError(f"possession {pos}: {len(ch)} chosen rows scored under every replicate, expected 1")
        E = np.column_stack([c.loc[idx].to_numpy(float) for c in cols])
        out[pos] = (g["ev"].to_numpy(float), E, int(ch[0]))
    return out


def prune_check(mats: dict[str, tuple[np.ndarray, np.ndarray, int]], alpha: float) -> tuple[list[dict], float]:
    """N-prune without circularity: the delta of possession i is learned on the other possessions (leave one possession
    out) and the pruned max is compared with the exhaustive max on i. Returns the per-possession rows and the delta
    learned on all possessions (the value phase A would use)."""
    own = {pos: L.learn_delta(L.paired_lcb(E, c, alpha), e - e[c], c) for pos, (e, E, c) in mats.items() if len(e) > 1}
    rows = []
    for pos, (e, E, c) in mats.items():
        others = [v for q, v in own.items() if q != pos]
        if not others:
            continue
        delta = float(max(others))
        full, j = L.ref_max(L.paired_lcb(E, c, alpha), np.ones(len(e), bool))
        pr, jp, done = L.pruned_max(e, c, lambda rows, E=E: E[rows], alpha, delta)
        rows.append(dict(alpha=alpha, possession=pos, n=len(e), scored=len(done), delta=delta,
                         same=bool(jp == j and abs(pr - full) < 1e-12)))
    return rows, float(max(own.values())) if own else np.nan


def prune_table(pr: pd.DataFrame, delta_all: dict[float, float]) -> pd.DataFrame:
    """Per alpha: share of options scored after pruning, share of held-out possessions whose pruned max equals the
    exhaustive one, the largest held-out delta used and the delta learned on all possessions."""
    t = pr.groupby("alpha").agg(scored=("scored", "sum"), n=("n", "sum"), same=("same", "mean"),
                                delta_held_out_max=("delta", "max")).reset_index()
    return t.assign(share_scored=t["scored"] / t["n"], delta_all=t["alpha"].map(delta_all))


def stage_summary(a: argparse.Namespace) -> None:
    rec = pd.concat([pd.read_parquet(p) for p in sorted((a.work / a.point_tag / "rec").glob("*.parquet"))],
                    ignore_index=True)
    tab = option_table(a.work, a.point_tag)
    per = tab.groupby("possession").agg(frames=("frame", "nunique"), candidates=("opt", "size"))
    sec = rec.groupby("possession")["wall_s"].sum()
    out: dict = dict(point_tag=a.point_tag, possessions=int(len(per)),
                     frames_per_possession=float(per["frames"].mean()),
                     candidates_per_possession=float(per["candidates"].mean()),
                     candidates_per_frame=float(per["candidates"].sum() / per["frames"].sum()),
                     ms_per_frame=float(1000 * rec["wall_s"].mean()),
                     ms_per_candidate=float(1000 * rec["wall_s"].sum() / len(tab)),
                     point_s_per_possession=float(sec.mean()), peak_gb=float(rec["peak_gb"].max()))
    out["frame_step"] = [frame_step_check(tab, k) for k in P.WW3_FRAME_STEP_CANDIDATES.value]
    ok = [c["k"] for c in out["frame_step"] if c["accept"]]
    out["frame_step_learned"] = max(ok) if ok else 1
    if a.all_tag:
        out["lattice"] = lattice_check(tab, option_table(a.work, a.all_tag))
    if a.rep_tags:
        tags = a.rep_tags.split(",")
        mats = replicate_matrix(a.work, a.all_tag or a.point_tag, tags)
        rr = pd.concat([pd.read_parquet(p) for t in tags for p in sorted((a.work / t / "rec").glob("*.parquet"))],
                       ignore_index=True)
        ms_rep = float(1000 * rr["wall_s"].sum() / sum(E.size for _, E, _ in mats.values())) if mats else np.nan
        prune, delta_all = [], {}
        for alpha in (0.5, 0.25, 0.1, 0.05):
            rows, delta_all[alpha] = prune_check(mats, alpha)
            prune += rows
        pr = pd.DataFrame(prune, columns=["alpha", "possession", "n", "scored", "delta", "same"])
        out["replicates"] = dict(tags=tags, possessions=len(mats), ms_per_option_replicate=ms_rep,
                                 prune_check="leave one possession out: delta learned on the other possessions",
                                 by_alpha=prune_table(pr, delta_all).to_dict("records"))
        build = json.loads(next((a.work / "rel").glob("*/build.json")).read_text(encoding="utf-8"))
        sel = pr[pr["alpha"] == 0.25]
        share = float(sel["scored"].sum() / sel["n"].sum()) if len(sel) else np.nan
        per_pos = (out["point_s_per_possession"] / out["frame_step_learned"]
                   + P.WW3_B.value * share * out["candidates_per_possession"] / out["frame_step_learned"]
                   * ms_rep / 1000)
        n_pos = build["n_executed_in_match"] * 19
        out["projection"] = dict(s_per_possession=per_pos, possessions_19_matches=n_pos,
                                 cpu_hours=per_pos * n_pos / 3600,
                                 wall_hours_workers=per_pos * n_pos / 3600 / P.WW3_WORKERS.value,
                                 assumptions="19 matches with the pilot match's executed passes; replicate share "
                                             "scored at alpha 0.25; frame step as learned")
    (a.work / "pilot_summary.json").write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    log(json.dumps(out, indent=1, default=float))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["build", "points", "summary"])
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--run", type=Path)
    ap.add_argument("--bundle", type=Path)
    ap.add_argument("--match", type=int, default=P.WW3_PILOT_MATCH.value)
    ap.add_argument("--n", type=int, default=P.WW3_PILOT_POSSESSIONS.value)
    ap.add_argument("--tag", default="point")
    ap.add_argument("--ref-tag", default="")
    ap.add_argument("--mode", default="refine", choices=["refine", "all"])
    ap.add_argument("--possessions", type=int, default=0)
    ap.add_argument("--v1-out", type=Path, default=Path(os.environ.get("HOME", "")) / "Desktop/z_repos/where_work/out")
    ap.add_argument("--point-tag", default="point")
    ap.add_argument("--all-tag", default="")
    ap.add_argument("--rep-tags", default="")
    a = ap.parse_args()
    {"build": stage_build, "points": stage_points, "summary": stage_summary}[a.stage](a)


if __name__ == "__main__":
    main()
