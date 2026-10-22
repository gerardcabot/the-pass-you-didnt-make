"""Step 3 v5: in-likelihood check of eps(T) before the full fit. At the v4 C full-fit physics (frozen), on the
contact-frame states, profile the inner block (logit0 factors) without and with (e0, e1); report the log-likelihood
gain, the fitted (e0, e1) and whether they are at a bound. Cheap (~2 min); no fit.

Run:  <python> archive/step3v5_eps_check.py      Writes outputs/step3v5_eps_check.csv
"""
import _paths  # noqa: F401  (sys.path: pipeline/, pipeline/lib/, src/)
import pickle
import time

import numpy as np
import pandas as pd

import step3v5_pass_success as v5

v4, v3 = v5.v4, v5.v3


def main():
    t0 = time.time()
    p, o, ex, ctx, learned, btab = v5.setup5(None)
    fC = pickle.load(open(v5.V4_FITS, "rb"))[("C", "full", "all")]
    dest = v4.dest_of_fit(fC, ctx)
    pi = v3.traj_prior_apply(fC["pim"], ex)
    rows = []
    for name, extra in [("v4 C inner block (no eps)", None), ("+ eps(T): e0, e1", {"eps_fix_e1": False}),
                        ("+ eps constant: e0 only", {"eps_fix_e1": True})]:
        spec = dict(fC["spec"]) if extra is None else {**fC["spec"], "eps": True, "eps_c": learned["eps_c"], **extra}
        ft = v5.Fitter5(ex, dest(ex), ctx["PA"], ctx["ballp"], ctx["play"], spec, ctx["scal"], pi, tag="eps check")
        th, f, _ = ft.profile(fC["par"])
        names = v5.factor_names5(ft.cols, spec)
        rows.append({"model": name, "n": len(ex), "nll_mean": f, "loglik_total": -f * len(ex),
                     "e0": th[-2] if ft.eps else np.nan, "e1": th[-1] if ft.eps else np.nan,
                     "at_bound": ",".join(v4.factor_at_bound(th, names)), "theta": np.round(th, 3).tolist()})
        v4.log(f"eps check {name}: nll {f:.6f}", rows[-1]["at_bound"], np.round(th, 3).tolist())
        del ft
    t = pd.DataFrame(rows)
    t["lr_vs_no_eps"] = 2 * (t["loglik_total"] - t["loglik_total"].iloc[0])
    t.to_csv(v4.OUT / "step3v4_eps_check.csv", index=False)  # -> step3v5_eps_check.csv
    print(t.drop(columns="theta").round(5).to_string(), f"\n{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
