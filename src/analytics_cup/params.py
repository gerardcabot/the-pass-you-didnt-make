"""Every constant of steps 1-3, in one place (plan section 0, constants rule of 11-10-2026).

Each entry is a `Param` with a tag and a one-line reason:
  LEARNED     estimated from the data by the step that uses it (the value here is only a start / default; the
              fitted value is written to the step's outputs)
  REGLA       declared practical rule without demonstrated basis; must get a sensitivity analysis in step 7
  GEOMETRY    follows from the pitch or the data format (per-match pitch length, frame rate)
  TABLE_ONLY  only used to summarise results in tables / plots; never changes a model output
  NUMERIC     numerical resolution or tolerance of an algorithm (grid step, iterations, chunk size, workers);
              results must not depend on it beyond the stated check
Fit bounds are deliberately wide and physically generous: a fitted value that ends at a bound is reported as a
model misspecification, the bound is not moved to hide it.
"""
import os
from dataclasses import dataclass, replace
from typing import Any

import numpy as np


@dataclass(frozen=True)
class Param:
    value: Any
    tag: str
    why: str


TAGS = ("LEARNED", "REGLA", "GEOMETRY", "TABLE_ONLY", "NUMERIC")

# ============================================================================================ geometry
TRACKING_FPS = Param(10, "GEOMETRY", "SkillCorner broadcast tracking is 10 fps (also in config.TRACKING_FPS)")
PITCH_THIRD_FRACTION = Param(1 / 3, "GEOMETRY", "pitch thirds are L/3 of each match's real pitch_length")
TRACKING_COORD_STEP = Param(None, "LEARNED",
                            "quantisation step of the tracking coordinates (SkillCorner writes 2 decimals: 0.01 m), "
                            "learned per match by tracking.coordinate_step = smallest gap between distinct ball "
                            "coordinates; check (raises): every coordinate is a multiple of the step within the float64 "
                            "rounding bound of the parse. Used by block D: an incoming velocity whose implied displacement "
                            "over the filter window is below step / 2 is set to 0 and its direction is undefined (th_in "
                            "NaN, the existing missing-direction path; step3v5_frame.incoming_velocity). 11-19 inputs: "
                            "step 0.01 m on all 20 matches, 1 pass affected (1996436 8_681: the ball stops at the last "
                            "window frame, filter output 1.6e-15 m/s on v1.0, 1.1e-16 on 11-19, whose angle moved f by "
                            "up to 0.37); the smallest other speed is 0.05 m/s = one step over the window")


def third_x(pitch_length: float) -> float:
    """|x| of the boundary between the middle third and the other thirds (coordinates centred on the pitch)."""
    return pitch_length * PITCH_THIRD_FRACTION.value / 2


# ============================================================================================ model selection (all steps)
SELECTION_ENV = Param("AC_SELECTION_RULE", "NUMERIC", "environment variable that selects SELECTION_RULE for a "
                                                      "sensitivity run (READY_robust_selection.md in git history); "
                                                      "unset = the value below")
SELECTION_RULES = Param(("one_se", "argmin"), "NUMERIC", "accepted values of SELECTION_RULE (checked at import)")
SELECTION_RULE = Param(os.environ.get(SELECTION_ENV.value, "one_se"), "REGLA",
                       "rule of every grid selection scored by inner cross-validation in the final chain (step 4 "
                       "kernel / HGB / zone / press radius, motion HGB, step 3 v9 turn-model order, orientation "
                       "config): 'one_se' = the simplest candidate (SELECTION_SIMPLER) whose mean CV loss exceeds the "
                       "best candidate's by at most one standard error of their PAIRED per-fold difference "
                       "(analytics_cup.selection.select; folds = whole matches or time blocks, scored by every "
                       "candidate, so the fold difficulty shared by all candidates cancels; one-SE rule of Hastie, "
                       "Tibshirani & Friedman 2009 ESL 2nd ed. sec. 7.10 and Breiman et al. 1984 CART sec. 3.4.3). With "
                       "fewer than three folds (step 3 v9: two pose matches) the paired SE has < 2 degrees of freedom "
                       "and the argmin is kept. Adopted 19-11-2026 after the 11-19 from-raw run: plain argmin flipped "
                       "between candidates 0.01-0.3% apart under 1-ulp BLAS noise (v3fit fold 3 radius 5 -> 2, motion "
                       "fold 2 d_perp leaves 15 -> 7). 'argmin' = v1.0 (sensitivity)")
if SELECTION_RULE.value not in SELECTION_RULES.value:
    raise ValueError(f"{SELECTION_ENV.value}={SELECTION_RULE.value!r} is not one of {SELECTION_RULES.value}")
SELECTION_SIMPLER = Param(dict(
    hgb=(("max_leaf_nodes", "smaller"), ("min_samples_leaf", "larger")),
    kernel_h=((None, "larger"),),
    zone_grid=((0, "smaller"),),
    zone_smooth_h=((None, "larger"),),
    press_r=((None, "smaller"),),
    turn_speed_bins=((None, "smaller"),),
    orient=((2, "smaller"), (1, ("attack", "ball")))), "REGLA",
    "simplicity order of each grid, compared lexicographically, ties broken by the lower CV loss; (key, direction): key "
    "None = the candidate itself, a name = dict field, an int = tuple position; direction 'smaller' / 'larger' = which "
    "value is simpler, a tuple = values from simplest to most complex. hgb: fewer leaves, then larger leaves (more "
    "regularisation); kernel_h / zone_smooth_h: wider smoothing; zone_grid: fewer cells (nx = 2 ny on every candidate); "
    "press_r: smaller radius, because as r -> 0 press_n_r and n_def_cone_r are 0 on every state and the model reduces "
    "to the nested one without them (share of zeros by radius in READY_robust_selection.md, git history); "
    "turn_speed_bins: fewer "
    "speed bins (k = 0 is the speed-free model); orient: fewer leaves, then the attack frame (2 fewer features than "
    "the ball frame); the history window W has no complexity order (one feature either way), so it is not ordered")


# ============================================================================================ step 1
STEP1_SG_WINDOW = Param(7, "REGLA", "Savitzky-Golay window (0.7 s) for velocities; user decision 09-10, sg5/sg11 "
                                   "reported as sensitivity")
STEP1_SG_POLY = Param(2, "REGLA", "Savitzky-Golay polynomial degree; user decision 09-10")
STEP1_SPEED_VARIANT_WINDOWS = Param({"sg7": 7, "sg5": 5, "sg11": 11}, "TABLE_ONLY",
                                    "smoothing windows compared in step1_speed_reference.csv")
STEP1_SPEED_FLAG_MS = Param(12.0, "TABLE_ONLY", "speed above which a value is counted as implausible (plan criterion)")
STEP1_RESTART_START_TYPES = Param("throw_in|free_kick|corner|goal_kick|penalty", "REGLA",
                                  "start_type values that mark the reception of a restart (set-play definition, "
                                  "user decision 09-10)")
STEP1_N_NEAR_OPP_COVERAGE = Param(3, "TABLE_ONLY", "nearest opponents counted in the detection-coverage table")
STEP1_COVERAGE_DIST_BANDS = Param([0, 10, 20, 30, 45, 200], "TABLE_ONLY", "receiver-distance bands of step1_coverage")
STEP1_BALL_SPEED_PRE_WINDOW_FRAMES = Param(10, "TABLE_ONLY", "1 s window for the descriptive ball_speed_pre_start")
STEP1_FRAME_OFFSETS = Param(range(-10, 11), "TABLE_ONLY", "frame offsets scanned in step1_pass_frame")
STEP1_FRAME_DIST_THRESHOLDS_M = Param((1, 2, 3), "TABLE_ONLY", "ball-passer distance shares in step1_pass_frame")
STEP1_N_WORKERS = Param(2, "NUMERIC", "processes for the per-match loops of steps 1-2 (memory, not results); was 6, "
                                      "lowered to 2 for the step-2 re-run of 11-10 (7.8 GB machine, ~1 GB free)")

# ============================================================================================ step 2
STEP2_DIST_BANDS = Param([0, 10, 20, 30, 45, np.inf], "TABLE_ONLY", "distance bands for tables (no model uses them)")
STEP2_DIST_BAND_LABELS = Param(["0-10", "10-20", "20-30", "30-45", "45+"], "TABLE_ONLY", "labels of the bands above")
STEP2_PASSER_X_BANDS = Param([-np.inf, -35, -17.5, 0, 17.5, 35, np.inf], "TABLE_ONLY",
                             "passer-x bands of the offside false-positive table")
STEP2_PASSER_X_LABELS = Param(["<-35", "-35..-17.5", "-17.5..0", "0..17.5", "17.5..35", ">35"], "TABLE_ONLY",
                              "labels of the bands above")
STEP2_RECEPTION_OFFSETS = Param(range(-3, 6), "TABLE_ONLY", "frame offsets checked against the event reception")
STEP2_MAX_REC_LAG_FRAMES = Param(50, "REGLA", "step 2 only: the receiver's next possession counts as the reception "
                                              "within 5 s (descriptive tables). Step 3 v2 does NOT use it")
STEP2_ANGLE_BUCKETS_DEG = Param((45, 135), "TABLE_ONLY", "forward / lateral / backward split of the option angle")
STEP2_ABSY_BUCKETS_M = Param((10, 22), "TABLE_ONLY", "|y| buckets of the missingness tables")
STEP2_MIN_LEVEL_N = Param(30, "TABLE_ONLY", "levels with fewer rows dropped from the missingness regression")
STEP2_TABLE_MARGIN_M = Param(1.0, "TABLE_ONLY", "offside-margin / reception-distance share threshold in tables")
STEP2_TABLE_DISPLACEMENT_M = Param(5.0, "TABLE_ONLY", "receiver displacement share threshold in tables")
STEP2_SC_OPTION_SCORE =Param(0.6, "TABLE_ONLY", "SkillCorner's own predicted_passing_option threshold (matches "
                                                 "their flag in 100%), used only to compare option sets")

# ============================================================================================ step 3 (v1, reference)
V1_DT = Param(0.05, "NUMERIC", "v1 integration step (s)")
V1_POST_S = Param(2.0, "REGLA", "v1: control competition window after the ball arrives (removed in v2)")
V1_MAX_RUN_S = Param(3.0, "REGLA", "v1: cap on the receiver run for the space target (removed in v2)")
V1_MAX_REC_LAG_S = Param(5.0, "REGLA", "v1: receptions used for T(d) (removed in v2)")
V1_CHUNK = Param(4000, "NUMERIC", "v1 rows per vectorised chunk")
V1_MAXITER_FULL = Param(500, "NUMERIC", "v1 Nelder-Mead iterations, full-data fit")
V1_MAXITER_FOLD = Param(150, "NUMERIC", "v1 Nelder-Mead iterations per LOMO fold (warm start)")
V1_LIT = Param(dict(t_react=0.7, v_max=5.0, sigma=0.45, lambda_att=4.3, kappa_def=1.0, k_decel=0.0), "REGLA",
               "literature values (Spearman 2018 / Shaw implementation), the v1 'physics only' variant")
V1_LIT_BALL = Param(dict(t0=0.0, v_ball=15.0), "REGLA", "literature ball speed for the v1 literature variant")
V1_BOUNDS = Param(dict(t_react=(0.0, 1.5), v_max=(2.0, 12.0), sigma=(0.05, 2.0), lambda_att=(0.3, 30.0),
                       kappa_def=(0.2, 5.0), k_decel=(0.0, 3.0)), "REGLA", "v1 fit bounds (v_max hit 2.0 at feet)")

# ============================================================================================ step 3 (v2)
# ---- ball physics, learned from the tracking of executed passes (ball height used ONLY here and for validation)
V2_TRAJ_MIXTURE_COMPONENTS = Param(2, "REGLA", "MODEL FORM (two trajectory physics). BIC on log10 max z prefers 4 components (dBIC: 1 -> 10059, 2 -> 3456, 3 -> 132, 4 -> 0; outputs/step3v5_unhardcode_mixture.csv): the ground mode is not Gaussian; the extra components split it (0.20 / 0.22 / 0.94 m). Kept at 2, flagged for the user. " "ground / lofted = 2-component Gaussian mixture on log10(max ball z "
                                               "during the flight); the histogram is bimodal (modes ~0.15 m, ~5 m)")
V2_BALL_FLIGHT = Param(dict(ground=(None, None), lofted=(None, None)), "LEARNED",
                       "T(d) = t0 + d / v per trajectory, median regression of reception lag on distance to the "
                       "event reception location, all completed passes with a reception (no lag cutoff)")
V2_GROUND_K_DECEL = Param(None, "LEARNED", "ground-ball deceleration shape s(t)/d = (1-e^-kt)/(1-e^-kT), least "
                                           "squares on the tracked ball path of completed ground passes")
V2_LOFT_APEX_C = Param(None, "LEARNED", "lofted apex H = c T^2 (median regression through the origin of the "
                                        "tracked max z on T^2); gravity without drag predicts c = g/8 = 1.23")
V2_LOFT_BOUNCE = Param(dict(bounce_h=None, bounce_z=None), "LEARNED",
                       "landing of a lofted ball (impact model with restitution coefficients, Cross 2002 Am. J. Phys. "
                       "70:482): horizontal speed after / before the landing (bounce_h) and vertical restitution "
                       "sqrt(first bounce apex / flight apex) (bounce_z), medians over lofted passes whose tracked ball "
                       "lands before the next possession (step3v2 fit_bounce; match-bootstrap 95% interval logged)")
V2_FREE_ROLL = Param(dict(form=None, theta=None), "LEARNED",
                     "free-ball rolling law, least squares on the tracked position of ground balls with no player "
                     "within the touch reach (whole matches, step3v2 fit_roll; no pass outcome): E dv/dt = -k v, "
                     "C = -mu (Coulomb rolling resistance, ASTM G194 concept), EC, Q = -c v^2 (quadratic aerodynamic "
                     "drag, Goff & Carre 2009 Am. J. Phys. 77:1020), QC = -c v^2 - mu; the simplest form E is kept "
                     "unless others beat it out of match (second half of each run predicted from its first half, "
                     "match folds, match-bootstrap interval below 0), then the best of those. Fixed during the C7 fit")
V2_ROLL_BOOT_B = Param(50, "NUMERIC", "match-bootstrap replicates of the selected rolling-law parameters (interval "
                                      "reported only)")
V2_ROLL_BISECT_ITERS = Param(60, "NUMERIC", "bisection steps for the start speed of a free-ball flight (speed "
                                            "resolution 40 m/s / 2^60)")
V2_ROLL_TOUCH_Q = Param(0.95, "REGLA", "touch reach = this quantile of the ball-player distance at possession starts "
                                       "(detected ball); a free ball has nobody nearer; sensitivity 0.90 and 0.99")
V2_ROLL_TRIM_FRAMES = Param(4, "REGLA", "frames dropped at both ends of a free-ball run (non-causal smoothing of "
                                        "+-0.3-0.4 s, kick / touch); sensitivity 2 and 6")
V2_ROLL_DETECTED_ONLY = Param(True, "REGLA", "free-ball runs use detected ball frames only (extrapolated frames are "
                                             "model output, not measurement); sensitivity False")
V2_ROLL_MIN_FRAMES = Param(10, "REGLA", "minimum kept run length (frames after trimming, 1 s)")
V2_ROLL_V0_GRID = Param((0.25, 40.0), "NUMERIC", "start-speed grid (step, max m/s) of the per-run fit for the forms "
                                                 "without a closed form; half the step moves QC (c, mu) from (0.0360, "
                                                 "0.469) to (0.0356, 0.491), inside the match-bootstrap interval "
                                                 "(0.017-0.052, 0.07-0.81) (2026-11-16)")
V2_BOUNCE_FALLBACK = Param(dict(bounce_h=1.0, bounce_z=0.0), "REGLA",
                           "no-impact limit of the landing model, used (and logged) only for a coefficient that "
                           "fit_bounce cannot learn (no landing observed, or a non-physical median e_h <= 0 / e_z >= 1): "
                           "the ball keeps its horizontal speed and does not rebound")
V2_BOUNCE_WINDOW_FRAMES = Param((2, 5), "REGLA",
                                "frames (lo, hi) after / before the landing frame between which the horizontal speeds "
                                "are measured, outside the +-0.3-0.4 s non-causal smoothing of the tracked ball; "
                                "sensitivity (1, 4) and (3, 6)")
# ---- interception / control model (Spearman time-to-intercept + competing hazards), maximum likelihood
V2_PHYS_START = Param(dict(t_react=0.7, v_max=5.0, sigma=0.45, lambda_att=4.3, kappa_def=1.0, sigma_run=0.5,
                           h_reach=2.0, kappa_loft=1.0, g_toward=0.0, g_perp=0.0), "NUMERIC",
                      "optimiser start (literature values where they exist); the fitted values are the result")
V2_PHYS_BOUNDS = Param(dict(t_react=(0.0, 2.0), v_max=(0.5, 12.0), sigma=(0.02, 3.0), lambda_att=(0.05, 50.0),
                            kappa_def=(0.02, 50.0), sigma_run=(0.0, 5.0), h_reach=(0.1, 6.0),
                            kappa_loft=(0.01, 10.0), g_toward=(-5.0, 5.0), g_perp=(-5.0, 5.0)), "REGLA",
                       "wide physical bounds; a fit at a bound is reported as misspecification")
V2_MU_BOUNDS = Param(dict(log_mu0=(np.log(1e-5), np.log(20.0)), beta=(-5.0, 5.0)), "REGLA",
                     "ball-loss hazard mu0 (1/s) and log-linear factor coefficients; wide")
# ---- numerical resolution
V2_DT = Param(0.1, "NUMERIC", "integration step (s) = tracking frame period; checked against 0.05 on a sample")
V2_RUN_STEP_M = Param(1.0, "NUMERIC", "spacing (m) of candidate destinations along the receiver's run; checked "
                                      "against 0.5 m on a sample")
V2_K_PLAYERS = Param(16, "NUMERIC", "players simulated per row: the receiver + the 15 others nearest to the ball "
                                    "segment (parameter-free geometry); vs all 21 on 2 matches: max |dP| 0.0098, mean 1e-5 (K=10: max 0.31)")
V2_TAIL_SIGMAS =Param(3.0, "NUMERIC", "numerical integration of a row runs until its ball is static and every "
                                       "player is 3 timing-sigmas past arrival at the ball's final point (or "
                                       "V4_SURVIVAL_EPS); the rest is integrated analytically with frozen hazards "
                                       "(checked against a long horizon). v1.0: receiver only, chunk maximum")
V2_CHUNK = Param(6000, "NUMERIC", "rows per vectorised chunk (memory); results do not depend on it (per-row "
                                  "horizon, tests/test_ball_continuation.py)")
BALL_ENV = Param("AC_BALL_AFTER_T", "NUMERIC", "environment variable that selects V4_BALL_AFTER_T for a separate "
                                               "refit run (READY_physics_continue.md in git history); "
                                               "unset = the value below")
V4_BALL_AFTER_T = Param(os.environ.get(BALL_ENV.value, "rest"), "REGLA",
                        "ball after the flight time T: 'continue' = the ball keeps moving along the pass line from its "
                        "speed at T (ground: the flight's; lofted: lands at D, keeps bounce_h of its horizontal speed "
                        "and bounces with restitution bounce_z under the learned apex gravity 8 c) under the free-ball "
                        "rolling law V2_FREE_ROLL measured from ball kinematics; nobody can control it once it has left "
                        "the pitch. 'rest' = v1.0 (ball waits at D). Stays 'rest' unless the full C7 refit with "
                        "'continue' passes the pre-registered gate docs/physics_continue_gate.md")
V4_FLIGHT_K = Param("pass", "REGLA",
                    "deceleration of the in-flight ground ball: 'pass' = k_decel (v1.0, endpoint-normalised least "
                    "squares on tracked completed ground passes), 'free' = the free-ball law V2_FREE_ROLL started at "
                    "the speed that covers d in T (one ball, one law before and after T); sensitivity 'free'. On the "
                    "tracked flights of completed ground passes (detected frames, second half predicted from the "
                    "first) the free-ball QC law beats k_decel: rmse 1.47 vs 2.35 m, difference -0.88 [-0.99; -0.76] "
                    "(match bootstrap, outputs/phys_pretest/inflight_check.py); kept 'pass' until a refit decides")
PHYS_GATE_BOOT_B = Param(2000, "NUMERIC", "match-bootstrap replicates of tools/physics_gate.py "
                                          "(docs/physics_continue_gate.md)")
PHYS_GATE_SEED = Param(20261116, "NUMERIC", "seed of the physics gate bootstrap (pre-registered)")
V4_REST_EPS_M = Param(0.05, "NUMERIC", "a continued ball counts as at rest once its remaining roll is below this "
                                       "distance (m); integration horizon only, checked against half of it")
V4_SURVIVAL_EPS = Param(1e-4, "NUMERIC", "a row's integration stops once its ball is static and the probability "
                                         "that nobody has controlled it is below this; the rest is integrated "
                                         "analytically with frozen hazards (error bounded by it); checked against a "
                                         "tenth of it")
V2_MAXITER_FULL = Param(600, "NUMERIC", "Nelder-Mead iterations cap, full-data fit (convergence logged)")
V2_MAXITER_FOLD = Param(150, "NUMERIC", "Nelder-Mead iterations cap per CV fold (warm start at the full fit, as v1)")
V2_NM_SIMPLEX_STEP = Param(0.3, "NUMERIC", "initial Nelder-Mead simplex step in log-parameter space")
V2_NM_XATOL = Param(1e-3, "NUMERIC", "Nelder-Mead tolerance on log-parameters")
V2_NM_FATOL = Param(1e-5, "NUMERIC", "Nelder-Mead tolerance on mean log-loss (1e-5 x 15.5k passes = 0.16 log-lik)")
V2_N_WORKERS = Param(2, "NUMERIC", "processes (env STEP3V2_WORKERS); machine has 7.8 GB RAM")
# ---- validation and reporting
V2_N_FOLDS = Param(5, "REGLA", "grouped CV, 5 folds of 4 matches (user decision 11-10, accepted if no loss vs 20)")
V2_FOLD_SEED = Param(20261011, "NUMERIC", "seed of the match-to-fold assignment (fixed, documented)")
V2_BOOT_B = Param(200, "NUMERIC", "bootstrap-by-match replicates for the factor coefficients")
V2_BOOT_SEED = Param(7, "NUMERIC", "bootstrap seed")
V2_ECE_BINS = Param(10, "TABLE_ONLY", "ECE / reliability bins (plan criterion)")
V2_TABLE_BANDS = Param([0, 10, 20, 30, np.inf], "TABLE_ONLY", "distance bands for breakdown tables only")
V2_TABLE_BAND_LABELS = Param(["0-10", "10-20", "20-30", "30+"], "TABLE_ONLY", "labels of the bands above")
V2_PROB_CLIP = Param(1e-4, "NUMERIC", "probability clip inside log-loss / logit")
V2_PLATT_C = Param(1e6, "NUMERIC", "inverse L2 strength for Platt scaling = effectively unregularised")
V2_HGB = Param(dict(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=50, random_state=0),
               "TABLE_ONLY", "learned comparator (benchmark row only), v1 settings")

# ============================================================================================ step 3 (v3)
# Everything not listed here is inherited from the V2_ block above (ball flight, ground deceleration, lofted apex,
# trajectory mixture, bounds, dt, K players, chunk, tail, folds, seeds, Platt, ECE bins, table bands, HGB).
# ---- receiver: no run branch (sigma_run removed); every player, receiver included, arrives with Spearman's
# time to intercept. Candidate destinations = lattice around the receiver's constant-velocity path.
V3_REACH_QUANTILE = Param(0.95, "REGLA", "candidate destinations cover the q-quantile of the receiver's distance "
                                         "between his constant-velocity position at the reception time and the "
                                         "real reception point (completed passes); sensitivity 0.90 / 0.99")
V3_REACH_LINE = Param((None, None), "LEARNED", "R(t) = a + b t, quantile regression (q = V3_REACH_QUANTILE) of "
                                              "|reception - (p + v t)| on the reception lag t, tracking of completed "
                                              "passes; a destination D is a candidate if |D - (p + v T(D))| <= R(T(D))")
V3_DEST_GRID_STEP_M = Param(1.5, "NUMERIC", "lattice spacing (m) of candidate destinations in the receiver's velocity "
                                            "frame; checked against 1.0 m on a sample")
V3_DEST_TOP_M = Param(8, "NUMERIC", "destinations kept per option and trajectory after screening the full lattice "
                                    "(plus the feet point); P max checked against the full lattice at the final "
                                    "parameters on 2 matches")
V3_SCREEN_REF = Param(dict(t_react=0.9004, v_max=4.807, sigma=0.3557, lambda_att=5.5138, kappa_def=0.8425,
                           log_mu=-4.104), "NUMERIC",
                      "reference parameters used ONLY to rank lattice destinations for the screening: v3 model B "
                      "preliminary fit on the first 5 matches (smoke test, 16 evaluations); a first try with the v2 "
                      "C physics (t_react 0.15) gave mean |dP| 0.011 vs the full lattice on the smoke test. The "
                      "screening is checked against the full lattice at the final parameters (numeric_checks)")
# ---- lofted ball playability (replaces h_reach, which was not identified in v2)
V3_PLAY_Z = Param((None, None), "LEARNED", "w(z) = share of first contacts of lofted passes (completed and failed, "
                                           "tracked ball z at the start of the next player possession) made at "
                                           "height >= z; stored as a quantile table; fixed in the likelihood")
V3_PLAY_Z_FORM = Param("survival", "REGLA", "playability of a ball at height z = empirical survival of contact "
                                            "heights (alternative hard thresholds at p50 / p90 / p99 reported)")
V3_PLAY_Z_QUANTILES = Param(np.linspace(0, 1, 101), "NUMERIC", "quantile grid of the playability table")
# ---- trajectory prior (the passer's choice ground / lofted), learned in-fold from the GMM label of executed passes
V3_TRAJ_PRIOR_FEATURES = Param(["log_dist", "is_header", "one_touch", "lane_log_opp", "fwd_cos", "rec_x", "rec_abs_y",
                                "press_log_dist"], "REGLA",
                               "features of the logistic trajectory prior pi(lofted | geometry); z is only the label")
# ---- opponent-closing factor variants (diagnosis point 4) and selection rule
V3_CLOSING_VARIANTS = Param(["press_closing", "dest_opp_closing", "dest_time_adv", "none"], "REGLA",
                            "definitions tried: v2 (nearest opponent closing on the passer), nearest opponent "
                            "closing on the destination, receiver time advantage at the destination (Spearman, "
                            "screening parameters), none")
V3_CLOSING_RULE = Param("sign interpretable, all 5 fold signs equal, bootstrap 95% CI excludes 0; then lowest OOF "
                        "log-loss; else drop", "REGLA", "decision rule fixed before looking at the results")
# ---- fitting
V3_PHYS_NAMES = Param(["t_react", "v_max", "sigma", "lambda_att", "kappa_def"], "REGLA",
                      "physics block of v3 (sigma_run and h_reach removed)")
V3_MAXITER_FULL = Param(600, "NUMERIC", "Nelder-Mead iteration cap, full-data fits")
V3_MAXITER_FOLD = Param(400, "NUMERIC", "Nelder-Mead iteration cap, CV folds started COLD at V2_PHYS_START")
V3_TRACE_EVERY = Param(25, "NUMERIC", "log the fit trace every N likelihood evaluations")
V3_AT_BOUND_REL = Param(0.01, "TABLE_ONLY", "a parameter within 1% of a bound is flagged AT_BOUND")
V3_CURV_STEP = Param(0.05, "NUMERIC", "finite-difference step in log-parameter space for curvature, Hessian and "
                                      "scores (checked against 0.10 on the diagonal)")
V3_FLAT_SE = Param(0.5, "REGLA", "a parameter is flagged NOT_IDENTIFIED if its conditional-profile curvature is <= 0 "
                                 "or implies a standard error > 0.5 in log space (95% CI wider than x/÷ 2.7)")
V3_BOOT_B = Param(30, "NUMERIC", "full-refit bootstrap-by-match replicates (physics + factors), warm started")
V3_BOOT_MAXITER = Param(100, "NUMERIC", "Nelder-Mead cap per bootstrap refit (warm start, convergence logged)")
V3_BOOT_SIMPLEX = Param(0.1, "NUMERIC", "initial simplex step of warm-started bootstrap refits")
V3_MU_BOOT_B = Param(100, "NUMERIC", "mu-block-only bootstrap replicates for the closing-variant screen")
V3_WORST_N = Param(50, "TABLE_ONLY", "rows of the worst-cases table")

# ============================================================================================ step 3 (v4)
# Everything not listed here is inherited from the V3_ / V2_ blocks (ball flight, deceleration, apex, trajectory
# mixture and prior, closing variant dest_time_adv selected in v3, bounds, dt, K players, chunk, tail, folds, seeds,
# Platt, ECE bins, table bands, HGB, curvature step, AT_BOUND / NOT_IDENTIFIED rules).
# ---- intended destination: P(option) = sum_D q(D | state) P(D) instead of max_D P(D)
V4_Q_FORM = Param("scale mixture of 2 anisotropic Gaussians in the receiver frame, centre c = p + kappa v T(c), "
                  "log sd = a_axis + b_T log T(c) + b_s |v| + b_h header, tail sd = core sd x exp(tau), tail weight "
                  "logistic(omega); separate parameters per trajectory", "REGLA",
                  "parametric family of the destination distribution (diagnosis A: unimodal offsets around the "
                  "constant-velocity point, heavy tails, spread growing with T and speed); parameters LEARNED")
V4_Q_PARAMS = Param(None, "LEARNED", "q parameters per trajectory, maximum likelihood, in-fold (outputs/step3v4_q_params.csv)")
V4_Q_BOUNDS = Param(dict(kappa=(-1.0, 3.0), a_al=(-5.0, 4.0), a_pe=(-5.0, 4.0), b_T=(-5.0, 5.0), b_s=(-3.0, 3.0),
                         b_h=(-5.0, 5.0), tau=(0.0, 5.0), omega=(-10.0, 10.0)), "REGLA",
                    "wide bounds of the q parameters; tau >= 0 orders the components (tail at least as wide as core)")
V4_Q_FAILED_INFO = Param("direction", "REGLA",
                         "completed passes enter q's likelihood with their reception point (event location); failed "
                         "passes only with their initial ball direction (angular-Gaussian marginal of q plus "
                         "direction-measurement noise): the end point of a failed pass is where it was stopped, not "
                         "where it was aimed (diagnosis A2). Completed-only fit reported as a variant")
V4_DIR_MIN_TRAVEL_M = Param(3.0, "NUMERIC", "check (outputs/step3v5_unhardcode_dir.csv): median |direction change| vs 3 m is 0.7-2.1 deg over 1.5-7 m, < 1/4 of the angle noise sd (eps/d ~ 10 deg); the threshold-free LS line with K learned by one-step error picks K = 1 (ball still at the foot), so it is not usable. Was REGLA. " "initial ball direction = ball position at the first tracked frame >= 3 m "
                                          "from the pass point and before the next possession (sensitivity 2 / 5 m)")
V4_DIR_NOISE = Param(None, "LEARNED", "direction-measurement noise sd(angle) = eps / d, d = distance travelled at the "
                                       "direction frame; MLE of eps on completed passes (initial direction vs "
                                       "direction to the reception point). A form sqrt(s0^2 + (eps/d)^2) was tried "
                                       "first: s0 -> 0 (boundary), so the constant term was dropped")
V4_Q_FRAME_MIN_SPEED = Param(0.1, "REGLA", "v4 only; v5 uses V5_Q_AXIS_BLEND (LEARNED). " "below this receiver speed (m/s) the q frame axis is the direction to the "
                                           "ball instead of the velocity (as the v3 lattice; only matters through "
                                           "a_al != a_pe)")
V4_Q_CENTRE_ITERS = Param(8, "NUMERIC", "fixed-point iterations for the centre c = p + kappa v T(c) (contraction "
                                        "|kappa v| / v_ball < 1; residual logged)")
V4_Q_CORE_NODES = Param(3, "NUMERIC", "Gauss-Hermite nodes per axis for the core component (3 x 3 = 9 nodes); "
                                      "checked against 5 x 5 at the final parameters")
V4_Q_TAIL_NODES = Param("cubature4", "NUMERIC", "tail component integrated with the 4-point degree-3 cubature "
                                                "(+-sqrt(2) sd on each axis); checked against 3 x 3 Gauss-Hermite")
V4_OUT_OF_PITCH = Param("truncate", "REGLA",
                        "q is truncated to the pitch (nodes outside are dropped and the weights renormalised). "
                        "Declared first as 'zero' (outside node = ball out, P = 0); changed in A-iteration 2 (pure "
                        "physics at fixed v3 parameters, 5 matches: AUC 0.880 with 'zero' vs 0.891 truncated; the "
                        "outside mass is a Gaussian artefact near the touchlines, completed passes are received "
                        "inside). 'zero' is reported as a variant (sensitivity)")
V4_DEST_CHOICE = Param("passer choice", "REGLA",
                       "intended destination distribution q_g(D) ~ q(D) P(D)^g: q = receiver-motion prior (V4_Q_FORM), "
                       "P(D)^g = the passer prefers destinations where the pass succeeds; g LEARNED with the mu block "
                       "(g = 0: plain expectation under q, the first v4 design; g -> inf: max over q's nodes). Added in "
                       "A-iteration 3 (diagnostics, iteration log)")
V4_FACTOR_CHANNEL = Param("logit0", "REGLA",
                          "football factors adjust the log-odds of the physical success probability at each destination: "
                          "P'(D) = logistic(logit P(D) + x(D) beta), no intercept (the physics keeps the level: with a "
                          "free intercept the refit drove kappa_def and sigma to their bounds, A-iteration 5); no "
                          "miscontrol hazard. "
                          "Replaces the v2 / v3 receiver miscontrol hazard after A-iteration 4: under the expectation the "
                          "physical P is too LOW on average, a hazard can only lower it, so mu0 -> 0 and every factor "
                          "became NOT_IDENTIFIED (iteration log). 'hazard' (v3 channel) is kept for the iteration log")
V4_INTERCEPT_BOUNDS = Param((-10.0, 10.0), "REGLA", "wide bounds of the log-odds intercept of the factor block")
V4_P_LOGIT_FLOOR = Param(1e-6, "NUMERIC", "physical P clipped to [floor, 1 - floor] before the logit")
V4_SOFT_GAMMA_BOUNDS = Param((1e-3, 1e3), "REGLA", "wide bounds of g (log scale); a fit at a bound is reported")
V4_SOFT_GAMMA_START = Param(1.0, "NUMERIC", "start of g in the profiled mu-block optimisation")
V4_SOFT_P_FLOOR = Param(1e-6, "NUMERIC", "P floor inside P^g (log-domain weights); P below it are numerically zero")
V4_MU_RESTART_LOGMU = Param(-6.0, "NUMERIC", "if the warm-started mu-block fit ends with log mu0 below this (miscontrol "
                                             "hazard < 0.0025 /s, flat likelihood), the default start is also tried "
                                             "and the better kept (the flat region traps a warm start)")
# ---- lofted contest
V4_PLAY_FORM = Param("team mixture", "REGLA",
                     "playability of a lofted ball at height z for a player of team T: w_T(z) = (1 - h_T) S_feet(z) + "
                     "h_T S_head(z); S_* = survival of the first-contact heights of lofted passes whose next player "
                     "in possession did (head) / did not (feet, body) play a header (events), LEARNED from tracking; "
                     "header propensities h_att, h_def LEARNED in the likelihood")
V4_PHYS_NAMES = Param(["t_react", "v_max", "sigma", "lambda_att", "kappa_def", "h_att", "h_def"], "REGLA",
                      "physics block of v4 models B / C (A has the first five)")
V4_PHYS_BOUNDS = Param(dict(h_att=(0.0, 1.0), h_def=(0.0, 1.0)), "GEOMETRY",
                       "header propensities are mixture weights in [0, 1]; other bounds = V2_PHYS_BOUNDS")
V4_PHYS_START = Param(dict(h_att=0.5, h_def=0.5), "NUMERIC", "optimiser start of the header propensities; other "
                                                             "starts = V2_PHYS_START (folds start cold)")
V4_LOGIT_SHIFT = Param(1e-4, "NUMERIC", "h in [0, 1] is optimised as logit((h + e) / (1 + 2e)) so the bounds are reachable")
# ---- lofted diagnostics and second ball
V4_PLAY_TIME_Z = Param(None, "LEARNED", "z at which a descending lofted ball 'becomes playable' for the per-pass "
                                        "fields t_play / n in reach = median header contact height (tracking)")
V4_REACH_RADII_M = Param((2.0, 5.0), "TABLE_ONLY", "radii of the landing area counted in the lofted diagnosis")
V4_LOFT_TYPE_RULES = Param(dict(switch_dy_frac=1 / 3, long_ball_min_m=30.0), "TABLE_ONLY",
                           "lofted-pass types of the diagnosis: GK distribution (passer role), flick-on (passer "
                           "header), cross (passer wide of the box, ball landing in the box; box = GEOMETRY "
                           "40.32 x 16.5 m), long ball from the back (passer in own third, >= 30 m), long switch "
                           "(|dy| >= W / 3), other")
V4_BOX = Param(dict(depth=16.5, half_width=20.16), "GEOMETRY", "penalty area (laws of the game)")
V4_SECOND_BALL_FEATURES = Param(["n_att_reach", "n_def_reach", "land_x", "land_abs_y"], "REGLA",
                                "logistic model of 'passing team recovers the loose ball' on failed lofted passes "
                                "whose next possession starts as a recovery / keep_possession; n_* = expected number "
                                "of players of each team in reach of the expected landing point when the ball lands "
                                "(Spearman arrival probabilities, fold physics). Extra output; not part of P(success) "
                                "(the label does not count second balls, diagnosis B)")
V4_BETA_PROFILE_GRID = Param([-7.0, -5.0, -4.0, -3.0, -2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0, 5.0, 7.0], "TABLE_ONLY",
                             "values of the lofted coefficient in its conditional profile (diagnostic; values beyond "
                             "the +-5 bounds only locate the optimum, they are never a fit)")
V4_AITER_MATCHES_FIXED = Param(5, "TABLE_ONLY", "matches (first by id) of the fixed-physics A-iteration comparisons "
                                                "(iteration log only, never a model output)")
V4_AITER_MATCHES_REFIT = Param(4, "TABLE_ONLY", "matches (first by id) of the A-iteration refits (iteration log only)")
# ---- D: pass availability (choice model; geometry and passer state only)
V4_INCOMING_WINDOW_FRAMES = Param(5, "REGLA", "v4 only; v5 uses V5_INCOMING_FILTER (LEARNED). " "incoming ball velocity = tracked ball displacement over the 5 frames "
                                              "(0.5 s) before the passer's first touch (frame_start); sensitivity 3 / 8")
V4_AVAIL_HARMONICS = Param(2, "LEARNED", "angular terms cos(k theta), k = 1..2; selected by out-of-fold choice "
                                         "log-loss over 1-3 harmonics x 3-10 knots (outputs/step3v5_unhardcode_avail.csv): "
                                         "2 beats 1 by 0.010, 3 adds nothing")
V4_AVAIL_KNOT_QUANTILES = Param([0.05, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.95], "LEARNED",
                                "natural-spline knots of log pass distance at these quantiles of the chosen passes; "
                                "10 knots = best out-of-fold log-loss (1.5075); the curve is flat beyond 6 knots "
                                "(6 -> 10: -0.0004), so the grid edge is a plateau, not an unexplored optimum")
# ---- fitting
V4_NM_XATOL = Param(0.01, "NUMERIC", "Nelder-Mead tolerance on transformed physics parameters (1% in log space; v3 used "
                                     "1e-3). The sandwich SEs of the v3 physics are 0.03-0.10 in log space, so 0.01 is "
                                     "well inside the statistical precision; adopted because a second user process "
                                     "halved the evaluation speed (27 s per evaluation on the full data)")
V4_MAXITER_FULL = Param(600, "NUMERIC", "Nelder-Mead iteration cap, full-data fits")
V4_MAXITER_FOLD = Param(500, "NUMERIC", "Nelder-Mead iteration cap, CV folds started COLD")
V4_MAXITER_ITER = Param(400, "NUMERIC", "Nelder-Mead iteration cap of the lofted-iteration fits (full data, model B)")
V4_N_WORKERS = Param(2, "NUMERIC", "processes (env STEP3V4_WORKERS); 7.8 GB machine with ~1.3 GB free")

# ============================================================================================ step 1c / 2c (contact frame)
STEP1C_CONTACT_WINDOW = Param((-5, 3), "LEARNED", "= [Q0.01, Q0.99] of the one-touch contact offsets under the widest stored search (-8, +5), learned-tie rule (one-touch: frame_start does not bound the search; outputs/step3v5_unhardcode_window.csv; the coverage level is REGLA). Was REGLA. " "decision frame = passer-ball contact, searched in [frame_end - 5, "
                              "frame_end + 3] (window of the v5 pre-tests T1); sensitivity (-3, +3) and (-8, +5) in "
                              "outputs/step1c_contact_sensitivity.csv")
STEP1C_CONTACT_MULTI_FROM_START = Param(True, "REGLA", "multi-touch passes: the search starts no earlier than the "
                                        "passer's first touch (frame_start), so the reception touch is never the "
                                        "contact; one-touch passes (frame_start = frame_end): the window only")
STEP1C_CONTACT_TIE_M = Param(0.10, "REGLA", "passer-ball distances within 0.10 m of the minimum are ties (position "
                             "resolution); the LATEST tied frame is the contact (the kick is the last touch); "
                             "sensitivity 0.0 / 0.25 m in step1c_contact_sensitivity.csv")
STEP1C_CONTACT_RULE = Param("tie_learned", "REGLA", "contact-frame definition (default tie_learned, 15-10-2026; tolerance LEARNED = 0.083 m): tie_fixed (STEP1C_CONTACT_TIE_M) | tie0 | "
                             "tie_learned (z * sqrt(2) * passer-ball distance noise sd, LEARNED) | impulse (argmax of the "
                             "ball's second difference, no constant); env AC_CONTACT_RULE overrides; comparison in "
                             "outputs/step3v5_contact_tol_*.csv (scripts/step1c_contact_tol.py)")
STEP1C_BOOTSTRAP_RULE = Param("tie_fixed", "REGLA", "contact rule of the first step1c_decision_dataset run in "
                               "run_all.py: tie_learned needs outputs/step3v5_contact_tol_noise.csv, which "
                               "step1c_contact_tol.py learns from that run's step1c_passes (event flags only); "
                               "step1c is then re-run with STEP1C_CONTACT_RULE")
STEP1C_CONTACT_TIE_Z = Param(1.96, "REGLA", "tie_learned: two distances are tied when their difference is within z noise "
                             "sd of a difference (95 % two-sided)")
STEP1C_CONTACT_FALLBACK = Param("match median", "LEARNED", "no ball / passer data in the window: contact = frame_end + "
                                "median contact offset of the same match and touch class (one- / multi-touch)")
STEP1C_CONTACT_FAR_M = Param(2.0, "TABLE_ONLY", "flag 'far': minimum passer-ball distance above 2 m (contact not seen)")
STEP1C_DIST_OFFSETS = Param(range(-8, 6), "TABLE_ONLY", "passer-ball distance stored at frame_end + k (sensitivity)")
STEP1C_CAUSAL_GRID = Param(dict(windows=(2, 3, 4, 5, 6, 7, 9, 11), orders=(1, 2, 3)), "NUMERIC",
                           "search grid of the causal (one-sided) local-polynomial velocity filter")
STEP1C_CAUSAL_CRITERION = Param("one-step-ahead position MSE, detected player frames, all matches", "REGLA",
                                "selection criterion of the causal filter (the LEARNED window / order); the noise and "
                                "lag vs the centred SG7 filter are reported in step1c_causal_velocity_selection.csv")
STEP1C_CAUSAL_WINDOW = Param(None, "LEARNED", "causal filter window (frames); outputs/step1c_causal_velocity_selection.csv")
STEP1C_CAUSAL_ORDER = Param(None, "LEARNED", "causal filter order; outputs/step1c_causal_velocity_selection.csv")
STEP1C_LAG_SCAN = Param(range(0, 7), "TABLE_ONLY", "lags (frames) scanned between the causal and the centred velocity")
STEP1C_SPEED_HIST_STEP = Param(0.01, "NUMERIC", "bin (m/s) of the pooled speed histogram (exact quantiles to 0.01)")
STEP1C_SPEED_QUANTILES = Param((0.99, 0.995, 0.999, 0.9999), "TABLE_ONLY", "pooled detected-speed quantiles reported")

# ============================================================================================ step 3 v5
V5_INCOMING_RULE = Param("strictly pre-contact", "REGLA", "block D incoming ball = displacement over "
                         "V4_INCOMING_WINDOW_FRAMES ending at min(frame_start, contact - 1)")
V5_INCOMING_FILTER = Param("learned", "LEARNED", "block D incoming ball velocity = derivative at min(frame_start, "
                           "contact - 1) of a causal least-squares polynomial on the ball positions; (window, order) = "
                           "argmin one-step-ahead error on the pre-contact ball (outputs/step3v5_unhardcode_incoming.csv; "
                           "W3 order 2). Replaces V4_INCOMING_WINDOW_FRAMES = 5 in v5")
V5_Q_AXIS_BLEND = Param("learned", "LEARNED", "q frame axis = blend of velocity and ball directions, weight "
                        "s^2 / (s^2 + 2 sigma_v^2), sigma_v = causal-velocity noise sd per coordinate (0.047 m/s, "
                        "outputs/step3v5_unhardcode_sigv.csv). Replaces the switch V4_Q_FRAME_MIN_SPEED = 0.1 in v5")
V5_CRED_SPEED_Q = Param(0.999, "REGLA", "reception-credibility filter: a completed pass is not credible when "
                        "|reception - receiver at the decision frame| / flight time > the q-quantile of detected player "
                        "speed (threshold LEARNED from step1c, causal filter); sensitivity 0.995 / 0.9999 (counts); "
                        "applied to the destination model (q, direction noise, reach) and destination metrics only")
V5_CRED_SPEED_Q_SENS = Param((0.995, 0.9999), "TABLE_ONLY", "sensitivity levels of V5_CRED_SPEED_Q")
V5_USE_EPS = Param(False, "REGLA", "lofted execution error eps(T) in C's likelihood. OFF (user decision 15-10-2026): at the "
                   "v4 C physics e0 goes to its -10 bound with no likelihood gain (step3v5_eps_check.csv); the lofted / "
                   "is_header factors absorb it. --eps turns it on (code kept)")
V5_EPS_FORM = Param("P = pi (1 - eps) P_L + (1 - pi) P_G, logit eps = e0 + e1 (log T_L - c)", "REGLA",
                    "lofted execution error (pre-test T4b GO); T_L = q-weighted mean flight time of the lofted nodes")
V5_EPS_BOUNDS = Param((-10.0, 10.0), "REGLA", "wide bounds of e0, e1; a value at a bound is reported AT_BOUND")
V5_EPS_START = Param((-1.86, 0.0), "NUMERIC", "start of (e0, e1): the T4b post-hoc estimate")
V5_EPS_CENTRE = Param(None, "LEARNED", "c = median log T_L over all executed passes (no labels; a reparametrisation "
                      "of e0 only, so it carries no fold information)")
V5_EPS_E1_RULE = Param("cluster-robust 95% CI", "REGLA", "keep e1 only if its cluster-robust 95% CI at the C full "
                       "fit excludes 0; otherwise e1 = 0 and the inner block is re-profiled at the fitted physics "
                       "(full + folds; --e1-refit refits the physics too)")
V5_LEAK_SLICES = Param(["tband", "traj_obs", "one_touch", "is_header", "is_detected"], "TABLE_ONLY",
                       "slices of the leak check")
V5_N_WORKERS = Param(2, "NUMERIC", "processes (env STEP3V5_WORKERS); 7.8 GB machine")

# ============================================================================================ step 3 v6
# v6 = v5 model C (eps OFF) + an option-level log-odds layer inside the likelihood (outputs/step3v6_READY.md;
# decision basis outputs/step3v5_nested.md). Every coefficient below is LEARNED jointly with the physics (profiled
# inner block, analytic gradient); these entries only declare the form, the wide bounds, starts and rules.
V6_LAYER_FORM = Param("eta = T(u, pi) * logit p_agg + b1 u + b2 u^2 + b3 pi + x_lin . beta + sum_k beta_k K_k(h_k); "
                      "T = exp(a0 + a1 u + a2 u^2 + a3 pi)", "REGLA",
                      "model form: applied to the AGGREGATED option logit (q expectation of the v5 node P'), "
                      "the level at which the nested test validated it; u = standardised log distance")
V6_TEMP_OFFSET = Param(True, "REGLA", "include the additive u, u^2, pi terms of the nested-selected temperature form "
                       "(deg 2 in log dist + pi_L, no header): the nested M1 form had both z*l^j and l^j terms")
V6_TEMP_BOUNDS = Param((-5.0, 5.0), "REGLA", "wide bounds of a0..a3 (T in [e^-5, e^5] at u = 0); AT_BOUND reported")
V6_BETA_BOUNDS = Param((-10.0, 10.0), "REGLA", "wide bounds of every v6 linear / kernel coefficient (natural units)")
V6_LOGH_BOUNDS = Param((float(np.log(0.25)), float(np.log(30.0))), "REGLA",
                       "wide bounds of log kernel bandwidths (m): passer pressure h, lane width w")
V6_KERNEL_H_START = Param(2.0, "NUMERIC", "start of h and w (m) = the 2 m radius of the count proxies; the fitted value "
                          "is checked against a profile over V6_KERNEL_PROFILE_GRID (step3v6_kernel_profile.csv)")
V6_KERNEL_PROFILE_GRID = Param((0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0), "TABLE_ONLY",
                               "bandwidths (m) of the post-fit profile check of h / w (global-minimum diagnostic)")
V6_INNER_MAXITER = Param(500, "NUMERIC", "L-BFGS-B iteration cap of the profiled inner block (v5: 300; more params)")
V6_CENTRE = Param("mean over executed passes", "LEARNED",
                  "location of every linear v6 feature (label-free; the logit0 channel has no intercept, so a factor "
                  "at its mean = no adjustment, as for the v4 factors); NaN -> centre (mean imputation, REGLA)")
V6_U_SCALE = Param("mean / sd of log dist over executed passes", "LEARNED",
                   "u = (log dist - m) / s; the quadratic T and offset are invariant to this affine map (wide bounds)")
V6_TM_REF = Param("V3_SCREEN_REF", "REGLA", "centres of C_tau_best_def / C_time_margin computed at the v3 screening "
                  "reference physics (the features themselves use the CURRENT physics at every evaluation)")
V6_USE_TH_V = Param(True, "REGLA", "execution group includes passer_v_along = passer velocity . pass unit vector "
                    "(m/s, contact frame, causal velocity); replaces the angle D_th_v, undefined for a still passer")
V6_GROUPS = Param({"C6": ("temp", "shape", "exec"), "C6x": ("temp", "shape", "exec", "tm", "land", "lane"),
                   "C6tm": ("temp", "shape", "exec", "tm"), "C6land": ("temp", "shape", "exec", "land"),
                   "C6lane": ("temp", "shape", "exec", "lane")}, "REGLA",
                  "feature groups per v6 model (C6 = main; C6x = ablation with the three stack-redundant groups; "
                  "C6tm / C6land / C6lane = add-one fits, run only if the C6x rule passes)")
V6_C6X_RULE = Param("keep a C6x group only if adding it lowers OOF log-loss with a match-bootstrap 95% CI excluding 0 "
                    "(upper bound < 0); no delta threshold. Step 1: C6x vs C6 jointly; if its CI excludes 0, step 2: "
                    "each add-one model (C6 + group) vs C6 under the same rule; if step 1 fails, no group is kept",
                    "REGLA", "pre-registered 16-10-2026, before any v6 fit")
V6_BOOT_B = Param(1000, "NUMERIC", "match-bootstrap replicates of the OOF log-loss differences")
V6_CI_LEVEL = Param(0.95, "REGLA", "confidence level of every v6 CI (bootstrap and sandwich)")
V6_BOOT_SEED = Param(20261016, "NUMERIC", "bootstrap seed")
V6_PM_LOGTAU_BOUNDS = Param((-3.0, 3.0), "REGLA", "bounds of log tau of the stage-2 power mean (as v5)")
V6_ET_DISTS = Param((5.0, 10.0, 15.0, 25.0, 40.0), "TABLE_ONLY", "distances (m) of the effective-temperature table")
V6_ET_PI = Param((0.0, 0.5, 1.0), "TABLE_ONLY", "lofted priors of the effective-temperature table")
V6_SLICE_DIST = Param((0.0, 10.0, 20.0, 30.0, 1e9), "TABLE_ONLY", "distance bands (m) of the v6 vs v5 slices "
                      "(S1 0-10 m, S2 20-30 m of the nested test)")
V6_N_WORKERS = Param(2, "NUMERIC", "processes (env STEP3V6_WORKERS); 7.8 GB machine, ~1.3 GB free")

# ============================================================================================ step 3 v7
V7_GROUPS = Param({"C7": ("temp", "icpt", "shape7", "execlin"),
                   "C7x": ("temp", "icpt", "shape7", "execlin", "tm", "land", "lane"),
                   "C7tm": ("temp", "icpt", "shape7", "execlin", "tm"),
                   "C7land": ("temp", "icpt", "shape7", "execlin", "land"),
                   "C7lane": ("temp", "icpt", "shape7", "execlin", "lane"),
                   "C7free": ("temp", "icpt", "shape7", "execlin")}, "REGLA",
                  "feature groups per v7 model: C7 = C6 - press_kernel/log_h_press + layer intercept (icpt); shape7 = "
                  "def_n_goalside_passer (+ def_n_goalside_rec per V7_GSR_MODE); execlin = ball_z_pre, passer_v_along; "
                  "C7x = C7 + the C6x groups (tm, land, lane kernel with learned width); add-ones = C7 + one group; "
                  "C7free = C7 with kappa_def free (fitted) instead of fixed at the independent estimate")
V7_GSR_MODE = Param("raw", "REGLA", "def_n_goalside_rec in C7: 'raw' | 'drop' ('resid' is quick-check only); chosen "
                    "by the pre-registered rule of outputs/step3v7_quickcheck.md section 2, see section R there")
V7_KAPPA_MODE = Param("free", "REGLA",
                      "kappa_def in C7 / C7x / add-ones: 'free' = fitted (user decision 17-10: kappa is an EFFECTIVE "
                      "parameter, not a physical constant - it absorbs post-touch failures; the per-trajectory, "
                      "factorised and tracking-label checks showed it cannot be measured physically with these data: "
                      "outputs/step3v7_kappa2_check.md, step3v7_factor_check.md, step3v7_ft_label.md). 'independent' "
                      "= fixed at the lofted-pass estimate, rejected as arbitrary (one of two disagreeing measurements)")
V7_KAPPA_SOURCE = Param(("pass_lofted", "nn"), "REGLA", "row (sample, definition) of step3v7_kappa.csv used as the "
                        "independent kappa (the pre-registered lofted-contest estimator of step3v6_diag)")
V7_ICPT_BOUNDS = Param((-10.0, 10.0), "REGLA", "wide bounds of the LEARNED layer intercept (logit units)")
V7_CONTEST_JOINT = Param(True, "REGLA", "maximise log L_pass + log L_contest (unit weight: each datum once; the "
                         "contest data are disjoint from the pass likelihood); False = pass likelihood only")
V7_LOOSE_BUILD_TYPES = Param(("clearance", "possession_loss", "unknown"), "TABLE_ONLY",
                             "player-possession end types stored by step3v7_contest.py build (reported by end type)")
V7_LOOSE_END_TYPES = Param(("clearance",), "REGLA",
                           "end types of the L_contest sample: only 'clearance' is defined by the action and not by its "
                           "outcome ('possession_loss' / 'unknown' are outcome-labelled: selection bias towards the "
                           "opponent winning); passes are in L_pass (each datum once) and shots are excluded")
V7_LOOSE_MIN_LAG = Param(1, "REGLA", "the ball must be free >= 1 tracking frame between release and the next "
                         "possession (a contest, not a hand-over); no other filter")
V7_LOOSE_RULES = Param("same period; no game interruption after the release nor before the next possession; "
                       "winner = team of the next player possession; 'attacking' team = team that released the ball; "
                       "all players on the pitch take part (the releaser too); contest point = ball at the next "
                       "possession's frame_start (that player's position if the ball is missing); T = lag / fps; "
                       "lofted if the max ball z in between exceeds the LEARNED trajectory cut", "REGLA",
                       "definition of a loose-ball contest")
V7_REACH_LOGL_BOUNDS = Param((float(np.log(0.25)), float(np.log(30.0))), "REGLA",
                             "wide bounds of log l (m) of the 'all within reach' kappa definition (as V6_LOGH_BOUNDS)")
V7_KAPPA_BOOT_B_REACH = Param(200, "NUMERIC", "bootstrap replicates of the reach definition (l re-profiled in every "
                              "replicate; the cubic definition uses V6_BOOT_B)")
V7_KAPPA_AGREE_RULE = Param("ground and lofted kappa agree if the match-bootstrap CI (V6_CI_LEVEL) of the difference "
                            "in log kappa contains 0; pooled = common c0 with kind-specific cubic g, only if they agree",
                            "REGLA", "pre-registered in outputs/step3v7_quickcheck.md section 0")
V7_ACCEPT_RULE = Param("accept a v7 spec if kappa_def is inside the independent CI or the joint-fit CI AND its OOF "
                       "log-loss is not worse than C6 beyond C6's match-bootstrap 95% CI", "REGLA",
                       "pre-registered with the user (outputs/step3v7_quickcheck.md section 1)")
V7_C7X_RULE = Param("V6_C6X_RULE with C7 as the base: step 1 C7x vs C7 jointly; step 2 (only if step 1 passes) each "
                    "add-one C7tm / C7land / C7lane vs C7; keep a group only if the OOF CI excludes 0", "REGLA",
                    "pre-registered (same rule as v6)")
V7_T_PROFILE = Param((0.166, 0.369, 0.533), "TABLE_ONLY",
                     "t_react grid of the quick-check 1-D profile (the C6x / C6 / v5 fit-record values); the minimum is "
                     "refined by parabolic interpolation (a grid-edge minimum is flagged)")
V7_CONTEST_SHARE = Param("motion", "REGLA",
                         "L_contest shares the motion physics (t_react, v_max, sigma, lambda_att, h_att, h_def, ball "
                         "model) with L_pass; kappa_contest is its OWN LEARNED parameter (profiled, bounds of "
                         "V2_PHYS_BOUNDS kappa_def), because the independent estimates reject one kappa across contexts "
                         "(outputs/step3v7_kappa.csv: clearance / lofted-pass ratio CI excludes 1). 'full' = share "
                         "kappa_def too")
V7_N_WORKERS = Param(2, "NUMERIC", "processes (env STEP3V7_WORKERS); 7.8 GB machine, ~1.3 GB free")

# ============================================================================================ step 3 v8 (path term)
V8_PATH_FORM = Param("in-flight defender hazard x rho_path", "REGLA",
                     "model form: during flight (t < T) every defender hazard of v4.simulate4 (lambda_att kappa_def "
                     "a_j(b(t)) w(z(t))) is multiplied by rho_path; after arrival unchanged; teammates / receiver keep "
                     "their v4 in-flight hazards. rho_path = 1 is C7 exactly (ablation), 0 = destination-only")
V8_RHO_BOUNDS = Param((0.01, 100.0), "REGLA", "wide bounds of rho_path (optimised as log rho); value LEARNED")
V8_RHO_START = Param(1.0, "NUMERIC", "optimiser start of rho_path (= C7)")
V8_RHO_GRID = Param((0.0, 0.5, 1.0, 2.0, 4.0, 8.0), "NUMERIC",
                    "pre-test profile grid of rho_path (frozen C7 fold physics; 0 = destination-only premise check); "
                    "interior minimum refined by a parabola in log rho")
V8_REACH_LEVEL = Param(0.5, "REGLA",
                       "confidence level: a defender is 'in reach' of the moving ball when the learned arrival law "
                       "gives a_j(t) w(z(t)) >= 0.5 (its median) for some t < T (p3 lane-regime definition)")
V8_RHO_IN_CONTEST = Param(False, "REGLA",
                          "rho_path is NOT applied in L_contest (clearances: the 'defending' side is the non-clearing "
                          "team, kappa_contest LEARNED separately); True = shared")
V8_N_WORKERS = Param(2, "NUMERIC", "processes (env STEP3V8_WORKERS); 7.8 GB machine, ~1.3 GB free")
# ---- v8 surface pre-test (full-pitch destinations; outputs/step3v8_surface.md, criteria written before the run)
V8_SURF_FORM = Param("every grid point D is a destination; p(j, D) = C7 node physics + C7 node factors + C7 layer with "
                     "teammate j's option-level inputs; D assigned to argmax_j raw pi-mixed P(j controls); option of j = "
                     "max EV point of his zone", "REGLA", "model form of the surface (user decision 19-10-2026)")
V8_SURF_GRID_M = Param(2.0, "NUMERIC", "main grid spacing h in m; stability checked against 1 m (and 4 m, c2f)")
V8_SURF_GRID_CHECK = Param((1.0, 2.0, 4.0), "NUMERIC", "grid spacings of the stability check (1 m = reference)")
V8_SURF_C2F_HALF = Param(4.0, "NUMERIC", "coarse-to-fine: 1 m refinement within +-4 m of each coarse (4 m) optimum")
V8_SURF_REACH_Q = Param(0.999, "REGLA", "confidence level: R_max = this quantile of observed ball travel distance "
                                        "(completed executed passes); value LEARNED; sensitivity 0.99")
V8_SURF_N_PASS = Param(250, "REGLA", "pre-test sample: executed passes, equal per fold, plus all review cases")
V8_SURF_N_GRID = Param(20, "REGLA", "passes of the grid-stability subset")
V8_SURF_SEED = Param(20261019, "REGLA", "sample seed")
V8_SURF_BOOT_B = Param(1000, "NUMERIC", "match-bootstrap replicates")
WHERE_EPS_P = Param(1e-4, "NUMERIC", "aim feasibility: receiver raw control probability >= this (checked at half, GATE N1)")
WHERE_Q_LATE = Param(0.99, "REGLA", "aim feasibility: receiver lateness (P's arrival minus ball arrival) <= this quantile of "
                                    "the lateness at real completed receptions, leave-one-match-out (GATE amendment 1); "
                                    "sensitivity 0.95 / 0.995 / none")
WHERE_Q_LATE_SENS = Param((0.95, 0.995), "REGLA", "sensitivity levels of WHERE_Q_LATE")
WHERE_KERNEL_RHO = Param({"lo": 0.5, "mid": 0.7071067811865476, "up": 1.0}, "REGLA",
                         "execution kernel of an aim option = the v1.0 destination kernel q (core and tail) centred on "
                         "the aim with its scales x rho; sigma not identified (pretest 3), bracket lo / mid / up; up = "
                         "the v1.0 q; scoring kernel mid; the teammate reference is scored at the same rho")
WHERE_SCORING_KERNEL = Param("mid", "REGLA", "kernel of the reported where-term")
WHERE_BATCH_AIMS = Param(1000, "NUMERIC", "max aim option rows per scoring chunk (memory bound: < 3 GB per process)")
WHERE_AIM_H_M = Param(2.0, "NUMERIC", "aim lattice spacing (m) of the feasibility screen and of the fine aims; GATE "
                                      "sensitivity h vs h/2")
WHERE_AIM_COARSE_STEP = Param(2, "NUMERIC", "coarse aims = every 2nd fine lattice node per axis, all fully scored")
WHERE_AIM_REFINE_TOP = Param(5, "NUMERIC", "coarse best aims per kernel and feasibility variant whose fine neighbours "
                                           "(within one coarse step) are fully scored; argmax over coarse + fine")
WHERE_AIM_RECEIVER = Param("best_placed", "REGLA", "receiver of an aim point: the eligible teammate (non-offside or "
                                                   "chosen) with the largest raw physical control probability at the "
                                                   "point (fold physics, no turn delay, point destination); the pretest-3 "
                                                   "zone rule")
WHERE_AIM_V_RULE = Param("full", "REGLA", "V states of an aim option from the full record's expected destination, "
                                          "flight time and trajectory class, the v1.0 rule of every non-chosen option")
WHERE_SEED = Param(20261202, "REGLA", "bootstrap / null seed")
WHERE_K1_MATCH_TOL_M = Param(5.0, "REGLA", "K1' placebo state (GATE amendment 3): matched frame within this distance in "
                                           "ball x (attacking direction) and in |ball y|")
WHERE_K1_MATCH_TOL_SENS = Param((3.0, 8.0), "REGLA", "K1' match tolerance sensitivity (reported)")
WHERE_PRETEST_MATCHES = Param((1925299, 2007721, 2015213, 1874553), "REGLA",
                              "seeded pretest matches of the WHEN + WHERE GATE (section 2)")
WHERE_V2_DRAW_SEED = Param(20261203, "REGLA", "WHERE v2 match draw: rng.choice(sorted candidates, 4, replace=False); "
                                             "candidates = 20 matches minus the 4 burned pretest matches, minus the 4 "
                                             "WHEN v2 matches (1996435, 1899585, 2006229, 2010085), minus 2013725")
WHERE_V2_MATCHES = Param((2006363, 2007448, 2011166, 2016236), "REGLA", "WHERE v2 pretest matches (WHERE_V2_DRAW_SEED)")
WHERE_V2_FIT_POOL = Param((1874553, 1925299, 2007721, 2013725, 2015213), "REGLA",
                          "matches whose intended destinations fit the WHERE v2 recalibration map: the 4 burned pretest "
                          "matches and 2013725 (Figure 1 case, already inspected); no WHERE v2 match, no WHEN v2 match and "
                          "none of the 7 untouched matches. Pool matches get a leave-one-match-out map, others the frozen "
                          "map of the whole pool")
WHERE_V2_RECAL_SPEC = Param(("lp",), "REGLA", "WHERE v2 recalibration features (where_v2.recal_design): logit P_v2 = "
                                              "b0 + b1 logit P; chosen by leave-one-match-out log-loss on the fit pool "
                                              "(development); sensitivity: + lpraw, late_pos, offc, margin")
WHERE_V2_SUPPORT_Q = Param(0.01, "REGLA", "WHERE v2 support box: an aim needs praw >= the q-quantile and late, offc <= "
                                          "the (1 - q)-quantiles of the played intended destinations of the fit pool; "
                                          "sensitivity 0.005 / 0.02 / none")
V8_SURF_SPACE_CUTS = Param((5.0, 10.0), "REGLA", "descriptive cut points (m) of s3 distances")
V8_SURF_GRID_TOL = Param((0.10, 0.02), "REGLA", "grid stability: mean |dEV_best| < 10 % of mean |EV_surf - EV_C7|; "
                                                "mean |dp| < 0.02")

# ============================================================================================ step 4 (V(s))
# Learned values (bandwidth, hyper-parameters, zone resolutions, A2 window) are written per fold to
# outputs/step4_learned.csv and merged into outputs/step4_constants.csv.
STEP4_TARGET = Param("possession_epv_for_start - possession_epv_against_start", "REGLA",
                     "variant B target (user decision 18-10): SkillCorner net EPV at the START of a player_possession "
                     "(= the receiver's first touch), README: 'value for the attacking team at the start of the "
                     "possession' minus 'the equivalent against'; net = P(score) - P(concede), antisymmetric under a "
                     "team swap, so one V serves success and loss")
STEP4_FOLDS_CSV = Param("step3v2_folds.csv", "REGLA", "outer CV: the step 3 match-to-fold assignment (5 x 4 matches)")
STEP4_INNER = Param("the 4 other outer folds", "REGLA", "inner grouped CV design: leave-one-training-fold-out (4 inner folds)")
STEP4_KERNEL_H_GRID = Param((1.0, 2.0, 3.0, 5.0, 8.0, 12.0, 18.0, 27.0, 40.0), "REGLA",
                            "wide grid (m) of the Gaussian density-kernel bandwidth; value LEARNED by inner CV per fold "
                            "(an edge choice is flagged; 27 / 40 m added after the 10-match smoke test chose the 18 m edge)")
STEP4_HGB_GRID = Param(dict(max_leaf_nodes=(7, 15, 31), min_samples_leaf=(20, 100)), "REGLA",
                       "wide grid of the gradient-boosting hyper-parameters; values LEARNED by inner CV per fold")
STEP4_HGB_DEFAULT = Param(dict(max_leaf_nodes=15, min_samples_leaf=20), "REGLA",
                          "hyper-parameters used only while the bandwidth and the A2 window are being chosen (two-stage "
                          "inner CV, declared CV design)")
STEP4_HGB_LR = Param(0.1, "REGLA", "learning rate; with early stopping it trades speed for resolution only")
STEP4_HGB_MAX_ITER = Param(1000, "NUMERIC", "boosting-iteration cap; the number of iterations is LEARNED by early stopping. "
                                            "Check (step4_value.check_stopped raises): every early stop of the final-chain "
                                            "fits happens before the cap (11-19 run: V / V3 / alt / A2 stop at 45-169)")
STEP4_HGB_ES = Param(dict(validation_fraction=0.1, n_iter_no_change=30), "NUMERIC",
                     "early-stopping split and patience (row-wise split inside the training set: declared); the motion "
                     "HGB uses held-out inner folds instead (STEP4_MOTION_ITERATIONS, STEP4_MOTION_ES_PATIENCE)")
STEP4_ZONE_GRIDS = Param(((4, 2), (6, 3), (8, 4), (10, 5), (12, 6), (16, 8), (20, 10), (26, 13)), "REGLA",
                         "(nx over the length, ny over |y|) zone-grid candidates; resolution LEARNED by inner CV")
STEP4_ZONE_SMOOTH_H = Param((1.5, 2.5, 4.0, 6.0, 9.0, 14.0), "REGLA",
                            "Gaussian smoothing bandwidths (m) of the smooth zone baseline; LEARNED by inner CV")
STEP4_ZONE_BIN_M = Param(1.0, "NUMERIC", "bin size of the smooth zone baseline before smoothing")
STEP4_HALF_LEN_MAX = Param(53.0, "GEOMETRY", "largest half pitch length of the 20 matches (zone grid x range)")
STEP4_HALF_WID_MAX = Param(34.0, "GEOMETRY", "half pitch width (zone grid |y| range; values beyond are clipped)")
STEP4_GOAL_WIDTH = Param(7.32, "GEOMETRY", "goal width (Laws of the Game), for the goal-angle feature")
STEP4_USE_ABS_Y = Param(True, "REGLA", "left-right symmetry: ball |y| in the features and zone baselines")
STEP4_BALL_FALLBACK = Param("carrier position", "REGLA",
                            "real states whose tracking ball is missing at frame_start take the carrier's position (flagged)")
STEP4_A2_WINDOWS_S = Param((3, 5, 8, 10, 15, 20, 30, 45, 60, 90), "REGLA",
                           "A2 window grid (s); window LEARNED by out-of-fold information gain")
STEP4_A2_WINDOW_CRITERION = Param("OOF multinomial log-loss gain per state vs the training class prior", "REGLA",
                                  "AUC is base-rate invariant and favours ever-shorter windows (few, trivially predictable "
                                  "shots); the information gain trades predictability against the number of events. "
                                  "The AUC-argmax window is reported as a sensitivity")
STEP4_HYP_MAIN = Param("ii", "REGLA",
                       "hypothetical state (user decision 18-10): ball at the step 3 C7 expected destination, players "
                       "advanced from the contact frame at constant causal velocity for the flight time T; the receiver "
                       "placed at the destination. Model form tested by criterion (c). Variant (i) = all frozen at contact")
STEP4_HYP_NAN_VEL = Param("zero", "REGLA", "players whose causal velocity is undefined at contact are not advanced (counted)")
STEP4_LOSS_STATE = Param("rotate 180 deg, swap teams, carrier = attacker nearest the ball; V_loss = -V", "REGLA",
                         "user decision 5; the loss point is the option's destination (step 5 may move it). Variant "
                         "(ii): the intended receiver is advanced but NOT placed on the ball; the opponent nearest the "
                         "destination is placed on it (symmetric with the success state; fix after the 10-match smoke "
                         "test showed nn_def_d = 0 in 100% of loss states when the receiver sat on the ball). (i): frozen")
STEP4_BOOT_B = Param(1000, "NUMERIC", "match-bootstrap resamples")
STEP4_CI_LEVEL = Param(0.95, "REGLA", "confidence level of every CI")
STEP4_NOISE_DRAWS = Param(20, "NUMERIC", "noise draws per state in criterion (d)")
STEP4_SIGMA_SOURCE = Param("step3v5_unhardcode_sigv.csv", "LEARNED",
                           "position / velocity noise per coordinate measured from the causal one-step residuals")
STEP4_EXTRAP_ERR = Param(((1, 10, 0.67), (11, 30, 1.69), (31, 100, 3.80), (101, np.inf, 6.10)), "LEARNED",
                         "sensitivity of (d): median pose-anchor vs tracking distance (m) by frames since the last "
                         "detection (outputs/extrapolation_quality.md); sigma per coordinate = median / sqrt(2 ln 2)")
STEP4_NN_Q = Param(0.95, "REGLA", "quantile of the real held-out nearest-neighbour distance that defines 'off support'")
STEP4_NN_SUB = Param(20000, "NUMERIC", "hypothetical states sampled per variant for the nearest-neighbour check")
STEP4_SEED = Param(20261018, "NUMERIC", "seed of bootstrap, noise draws, subsamples and boosting")
STEP4_GAME_STATE = Param("ablation only", "REGLA",
                         "score state (winning / drawing / losing) is defined for both real and hypothetical states but "
                         "is context, not position (plan 2.2: context enters as variables, never redefines V); tested "
                         "as an add-one ablation, not in the main V")
# ---- step 4 v2: learned motion (variant iii)
STEP4_MOTION_TARGETS = Param(("d_par", "d_perp", "ve_par", "ve_perp"), "REGLA",
                             "model form: displacement relative to constant velocity and end velocity, in the player's "
                             "frame (par = towards the destination, perp = across it)")
STEP4_MOTION_END = Param("success: step 2c rec_frame (rec_ok); otherwise: next player_possession start after contact",
                         "REGLA", "end of the real pass used as the motion horizon T_real")
STEP4_MOTION_T_MAX = Param("max dest_T over all step 3 options", "REGLA",
                           "training horizon restricted to the support of the hypothetical T (data-derived bound)")
STEP4_MOTION_HGB_GRID = Param(dict(max_leaf_nodes=(7, 15, 31), min_samples_leaf=(100,)), "REGLA",
                              "motion HGB grid (inner CV); first grid (15, 31, 63) put 3 of 4 targets at the lower edge on fold 0, so shifted down")
STEP4_MOTION_ITERATIONS = Param("mean held-out inner-CV curve", "REGLA",
                                 "number of boosting iterations of the motion HGB, adopted 19-11-2026: each inner-CV "
                                 "fit is scored at every iteration on its held-out inner fold (whole matches, "
                                 "step4_value.inner_cv_curves; folds that stop early are continued to the longest fit); each "
                                 "grid point takes the iteration count with the lowest fold-weighted mean held-out MSE "
                                 "(early stopping decided out of match) and is scored nested (each fold at the count the "
                                 "other folds chose, step4_value.nested_curve_score), which also feeds the HGB-vs-OLS "
                                 "choice; the grid point is chosen by SELECTION_RULE, the final fit uses that count "
                                 "without early stopping. v1.0 stopped on a row-wise 10% split: rows of one pass share its geometry, so "
                                 "the split leaks (validation MSE 0.87-1.14 vs out-of-match 2.1-3.0, fold 2, 15 leaves) "
                                 "and never stopped before the 1000 cap (19 of 20 final fits at the cap, 11-19 run); "
                                 "letting it decide (cap 20000) stops at 1229-3999 iterations and RAISES the out-of-match "
                                 "MSE (ve_perp +1.7%, d_perp +0.5%) while the out-of-match optimum lies at 648-1723 "
                                 "(READY_robust_selection.md, git history)")
STEP4_MOTION_ES_PATIENCE = Param(1000, "NUMERIC",
                                 "iterations an inner-CV motion fit runs past its best held-out score before it stops "
                                 "(only shortens the fits). Check (step4_value.pick_motion raises): every mean curve is "
                                 "observed this many iterations past its minimum; 500 left a mean curve still falling at "
                                 "the shortest fit once (7 leaves, d_perp fold 2, ulp-perturbed inputs)")
STEP4_MOTION_HGB_MAX_ITER = Param(10000, "NUMERIC",
                                  "boosting-iteration cap of the motion HGB; the iterations are chosen on the held-out "
                                  "curves (STEP4_MOTION_ITERATIONS). Check (step4_value.check_stopped raises): every "
                                  "inner fit stops before the cap. 10000 = 2.5 x the latest stop measured even with the "
                                  "leaky row-wise split (3999)")
STEP4_MOTION_CHOICE = Param("per target and fold: HGB vs per-role parametric OLS, lower inner-CV MSE", "REGLA",
                            "model-class choice rule (pre-registered)")
STEP4_MOTION_PARAM_BASIS = Param("d: T, T^2, v_par T, v_perp T, T log1p(d_dest), T log1p(d_path), T lofted, T rank; "
                                 "ve: 1, v_par, v_perp, T, log1p(d_dest), log1p(d_path), lofted, rank (per role)",
                                 "REGLA", "physically shaped parametric competitor (zero displacement at T = 0)")
STEP4_MOTION_GK = Param("player_role acronym == 'GK' (match metadata)", "REGLA", "goalkeeper role")
STEP4_V2_FEATURES = Param("BASE (no density kernel)", "REGLA",
                          "v1 inner-CV kernel profile flat over 1-40 m: bandwidth not identified, kernel removed")
STEP4_V2_STEP3_OOF = Param("chosen option: dest = C_exp_x/y, T = C_T_centre_<traj> (step3v7_pass_diag, cv5 fold fits); "
                           "unchosen options and traj label: full C7 fit", "REGLA",
                           "out-of-fold step 3 inputs where cheaply available")

# ============================================================================================ registry


def registry() -> list[dict]:
    """All constants as rows (name, tag, value, why) for the run log / CSV."""
    rows = []
    for name, v in globals().items():
        if isinstance(v, Param):
            assert v.tag in TAGS, name
            rows.append({"name": name, "tag": v.tag, "value": repr(v.value), "why": v.why})
    return rows
STEP4_V2_HGB_GRID = Param(dict(max_leaf_nodes=(3, 5, 7, 15), min_samples_leaf=(5, 20, 100)), "REGLA",
                          "V grid without kernel: the shared v1 grid put all 5 folds at its lower corner (7, 20), "
                          "so it is extended below")

# ============================================================================================ step 5 (EV + failure gate)
STEP5_VARIANTS = Param((("ii2", "V_success_ii2", "V_loss_ii2", 1.0), ("iii", "V_success_iii", "V_loss_iii", 1.0),
                        ("i2", "V_success_i2", "V_loss_i2", 1.0), ("zone", "Zsmooth_succ_v2", "Zsmooth_loss_v2", -1.0)),
                       "REGLA", "(name, V_success col, V_loss col, sign of loss col) from step4_option_values; ii2 = main "
                                "(step 4 v2 refit of the accepted constant-velocity variant); zone = Zsmooth at the iii "
                                "destination (loss column stored unsigned, so -1)")
STEP5_MAIN = Param("ii2", "REGLA", "main variant (step 4 pre-registered rule accepted (ii), (iii) not accepted)")
STEP5_P_COL = Param("p", "REGLA", "step3v7 C7 out-of-fold calibrated P(success)")
STEP5_EV = Param("EV = p V_success + (1 - p) V_loss", "REGLA", "plan step 5 (model form)")
STEP5_REAL_VALUE = Param("successful: OOF V at the step 2c reception state (step 4 link: match, rec_frame, receiver); "
                         "otherwise: next player_possession (step3v5_next_possession n1), +V if same team, -V if opponent",
                         "REGLA", "real outcome on the same V and sign convention as step 4 (loss = -V of the opponent)")
STEP5_KERNEL = Param("gaussian in |dist_j - dist_chosen| (passer-option distance)", "REGLA",
                     "continuous distance-similarity weighting, no bands (plan section 2.2, revised 09-10)")
STEP5_H_GRID = Param((0.5, 1.0, 2.0, 3.0, 5.0, 8.0, 12.0, 18.0, 27.0, 40.0, np.inf), "REGLA",
                     "wide kernel-width grid in m (inf = unweighted percentile); h* LEARNED, written to step5_constants.csv")
STEP5_H_RULE = Param("argmax over the grid of the split-half (Spearman-Brown) reliability of the player decision score, "
                     "main split and main n_min, per variant", "REGLA", "pre-registered learning rule for h")
STEP5_FLAT_RULE = Param("profile called flat if the CI of rel(h*) - rel(inf) includes 0", "REGLA", "pre-registered")
STEP5_TIE_CREDIT = Param(0.5, "REGLA", "mid-rank credit for EV ties in the percentile")
STEP5_SPLIT_MAIN = Param("period 1 vs period 2 (passes of each player)", "REGLA", "split-half design (CV design)")
STEP5_SPLIT_SENS = Param("odd vs even match of the player (by match_id order; not necessarily chronological)", "REGLA", "sensitivity split")
STEP5_NMIN_QS = Param((0.25, 0.5, 0.75), "REGLA",
                      "n_min = quantile of per-player-half counts among players in both halves; main = 0.5, "
                      "sensitivity 0.25 / 0.75; the values are LEARNED (step5_constants.csv)")
STEP5_SUPPORT_Q = Param((0.05, 0.10, 0.20), "REGLA",
                        "verdict 'no good option': max EV below the q-th OOF conditional quantile of max EV; main 0.10")
STEP5_SUPPORT_Q_MAIN = Param(0.10, "REGLA", "confidence-type level for the main verdict")
STEP5_CONTEXT = Param(("ball_x", "ball_absy"), "REGLA", "comparability context: ball zone at the pass (phase-free)")
STEP5_QREG = Param(dict(max_leaf_nodes=15, min_samples_leaf=100, learning_rate=0.1, max_iter=200), "REGLA",
                   "HGB quantile regression of the conditional references (fitted out of fold by the step 3 match folds)")
STEP5_VIABLE_Q = Param(0.5, "REGLA", "viable line: p >= OOF conditional q-quantile of the p of chosen options (median)")
STEP5_AHOGADO_Q = Param(0.5, "REGLA", "ahogado: n viable lines < OOF conditional median of n viable; else yermo")
STEP5_AVAIL_RULE = Param("p_avail_oof multiplies the kernel weights as a sensitivity; adopted only if the reliability "
                         "gain has a CI excluding 0", "REGLA", "data decides whether executability enters the weighting")
STEP5_SC_AGGS = Param(("pass_epv_total", "xpass", "succ_minus_xpass", "possession_epv_for_start"), "REGLA",
                      "SkillCorner player aggregates (means over the player's passes) for G1/G3")
STEP5_G1_CV = Param(5, "REGLA", "KFold over players for the out-of-fold R2 of the decision score from SC aggregates")
STEP5_BOOT_B = Param(1000, "NUMERIC", "match-bootstrap resamples")
STEP5_CI_LEVEL = Param(0.95, "REGLA", "confidence level of every CI")
STEP5_SEED = Param(20261019, "NUMERIC", "seed of bootstrap, KFold, case sampling")
STEP5_CASES_PER_STRATUM = Param(8, "TABLE_ONLY", "cases listed per stratum for video review (G4)")

# ---------------------------------------------------------------------------------------- step 5 v2 (pre-registered 19-10)
STEP5_V2_CHOICE_COL = Param("p_avail_oof", "REGLA",
                            "step 3 block D conditional-logit choice probability, out of fold (execution geometry + "
                            "passer state, no value inputs); renormalised to sum 1 per pass")
STEP5_V2_DECISION = Param("D = EV_chosen - sum_j pi_j EV_j (all 10 teammates); Dpct = sum_j pi_j [1(EV_j<EV_c) + "
                          "tie_credit 1(EV_j=EV_c)]", "REGLA", "decision relative to the typical (learned) choice; "
                                                               "no distance kernel (kernel kept as step 7 sensitivity)")
STEP5_V2_SITUATION = Param(("ball_x_ctx", "ball_absy", "n_ahead", "dx_mean", "dx_max", "dy_sd", "dist_min", "dist_med"),
                           "REGLA", "situation features of the support references: ball zone + shape of the 10 options "
                                    "relative to the ball (n_ahead = options with dx > 0)")
STEP5_V2_SLOT = Param(("dx", "dy", "dist"), "REGLA",
                      "own-slot features added to the situation for the player-level support reference")
STEP5_V2_VIABLE_Q = Param((0.05, 0.10, 0.20), "REGLA",
                          "viable line: p >= OOF conditional q_v-quantile (given situation) of chosen-option p; "
                          "main 0.10, sensitivity 0.05 / 0.20; tau LEARNED")
STEP5_V2_VIABLE_Q_MAIN = Param(0.10, "REGLA", "main viability level (confidence-type)")
STEP5_V2_AHOGADO_Q = Param(0.5, "REGLA", "ahogado: n_viable < OOF conditional median of n_viable given situation")
STEP5_V2_CI = Param("BCa: match bootstrap (same B resamples as v1), z0 from share of replicates below the estimate "
                    "(clipped to [1/(B+1), B/(B+1)]), acceleration from leave-one-match-out jackknife", "REGLA",
                    "bias-corrected CI (v1 percentile CIs were skewed)")
STEP5_V2_G3_REFS = Param(("pass_epv_total", "succ_minus_xpass", "xpass"), "REGLA",
                         "SC player scores for G3; a reference is testable if its split-half rho has BCa lower > 0")
STEP5_V2_RESID_DEC = Param((("ball_x_ctx",), ("ball_x_ctx", "dist_chosen"), ("ball_x_ctx", "dist_chosen", "xpass")),
                           "REGLA", "role/risk covariate sets for the residual reliability of the decision score")
STEP5_V2_RESID_SUP = Param((("x",), ("x", "dist")), "REGLA",
                           "position covariate sets for the residual reliability of the support score")
STEP5_V2_CASE_STRATA = Param((("decision high", 4), ("decision low", 4), ("ahogado", 2), ("yermo", 2), ("random", 3)),
                             "REGLA", "G4 review cases per stratum (15)")
STEP5_V2_CASE_TAIL = Param(0.10, "TABLE_ONLY", "decision high / low cases are drawn from the top / bottom decile of D")
STEP5_V2_CASE_SEED = Param(20261019, "REGLA", "seed of the G4 case draw (= STEP5_SEED)")

# ---------------------------------------------------------------------------------------- pi' (receiver context, 28-11)
PI_CTX_ENV = Param("AC_PI_CTX", "NUMERIC", "environment variable that sets PI_CTX for a sensitivity run ('1' = pi', '0' "
                                           "= block-D pi as in v1.0); unset = the value below")
PI_CTX_VALUES = Param(("0", "1"), "NUMERIC", "accepted values of PI_CTX_ENV (checked at import)")
_PI_CTX_SETTING = os.environ.get(PI_CTX_ENV.value, "1")
if _PI_CTX_SETTING not in PI_CTX_VALUES.value:
    raise ValueError(f"{PI_CTX_ENV.value}={_PI_CTX_SETTING!r} is not one of {PI_CTX_VALUES.value}")
PI_CTX = Param(_PI_CTX_SETTING == "1", "REGLA",
               "reference pi of D = pi' (block D + restricted cubic spline of receiver pressure D1a, step5_gate.py "
               "--stage pictx, column PI_CTX_COL) instead of block D alone (STEP5_V2_CHOICE_COL), in step5_gate "
               "--stage final and step5_v9_turn --stage ev, so the battery, profiles, figures and evaluate_possession "
               "read it through their pi column. Adopted 28-11-2026 by the pre-registered pi' stage-2 gate "
               "(football/pi_receiver_context_2026-11-28/stage2/GATE.md, outside the repo): nested out-of-match choice "
               "LL over M +0.040 [0.032, 0.048] (dev, 15 matches), holdout +0.031 [0.019, 0.045] (REPLICATED); battery "
               "recovery under pi' agents not worse; V4 period reliability 0.524 -> 0.578 (paired +0.054 [0.011, "
               "0.126]). A normative choice of reference: D credits a choice only beyond what a typical passer does "
               "given the receiver's pressure; it does not change that D punishes cautious passers. Sensitivity: "
               "AC_PI_CTX=0 (the v1.0 pi)")
PI_CTX_STATES = Param("ii2", "REGLA",
                      "hypothetical success state whose nn_def_d (distance from the option's destination dest_x_v2 / "
                      "dest_y_v2 to the nearest defender, receiver at the destination) gives D1a: 'ii2' = players "
                      "advanced at constant velocity for dest_T_v2 (step4_value --stage v2, hypo3), the builder the gate "
                      "was run with (11-19 run outputs, same K = 7 spline and LOFO machinery): Spearman 0.9992 with the "
                      "pretest's D1a, median |diff| 0.03 m; paired dLL (ii2 - pretest D1a) dev -0.0001 [-0.0004, "
                      "+0.0002], holdout -0.0003 [-0.0009, +0.0003]. Sensitivity 'iii' = learned motion "
                      "(step4_v3_states_succ_iii): defenders end closer (median 4.2 m vs 6.6 m), dLL over block D dev "
                      "+0.057 [0.046, 0.068], holdout +0.047 [0.031, 0.066], paired over ii2 +0.017 [0.014, 0.021]; "
                      "not adopted because the battery and reliability criteria of the gate were not run with it")
PI_CTX_STATE_FILES = Param({"ii2": "step4_hyp_ii2_succ.parquet", "iii": "step4_v3_states_succ_iii_f*.parquet"},
                           "REGLA", "cache files of PI_CTX_STATES: ii2 keyed by (match_id, event_id, player_id); iii "
                                    "per fold, keyed by opt_row = row of step4_hyp3_options.parquet")
PI_CTX_FLOOR_M = Param(0.1, "REGLA",
                       "floor (m) of nn_def_d in D1a = -log(max(nn_def_d, floor)): the floor block D applies to passer "
                       "pressure (step3v2 pass_features, log(max(dn, 0.1))); 29 of 155 750 ii2 options are below it. "
                       "Sensitivity no floor (stage-1 S2, linear D1a): dLL dev +0.0177 vs +0.0178, holdout +0.0151 vs "
                       "+0.0150")
PI_CTX_KNOT_Q = Param({3: (0.10, 0.50, 0.90), 4: (0.05, 0.35, 0.65, 0.95), 5: (0.05, 0.275, 0.50, 0.725, 0.95),
                       6: (0.05, 0.23, 0.41, 0.59, 0.77, 0.95), 7: (0.025, 0.1833, 0.3417, 0.50, 0.6583, 0.8167, 0.975)},
                      "REGLA", "knot positions of the D1a restricted cubic spline (linear beyond the boundary knots, K "
                               "knots -> K - 1 columns, step3v4 ns_basis): Harrell's quantiles for K knots (Regression "
                               "Modeling Strategies, 2nd ed., table 2.3) of D1a over the chosen options of each fit's "
                               "training rows; every column standardised by mean / SD over those options")
PI_CTX_KNOTS = Param(7, "LEARNED",
                     "knot count, LEARNED by the stage-2 pretest and frozen 28-11-2026 like the other run-time "
                     "selections: argmax of the mean out-of-match choice LL over M, leave-one-fold-out over the pipeline "
                     "folds on the 15 dev matches (holdout untouched), candidates K = 3-7 at PI_CTX_KNOT_Q plus K = 10 at "
                     "V4_AVAIL_KNOT_QUANTILES, ties -> fewer knots; K = 7 in every nested outer fold and dev-wide (LL_M "
                     "K3 -1.4595, K4 -1.4491, K5 -1.4435, K6 -1.4407, K7 -1.4384, K10 -1.4392; linear -1.4606; block D "
                     "-1.4784)")
PI_CTX_MAXITER = Param(2000, "NUMERIC", "L-BFGS-B iteration cap of the first phase of a pi' fit (as block D, step3v4 "
                                        "clogit_fit); the fit is finished by Newton steps (PI_CTX_NEWTON_MAX)")
PI_CTX_GTOL = Param(1e-6, "NUMERIC",
                    "a pi' fit has converged when max |gradient| of the mean NLL per pass <= this (the conditional-logit "
                    "NLL is convex, so this is the optimum). L-BFGS-B's success flag is not used: after a warm restart it "
                    "can stop on the relative reduction of f on the flat spline ridge (tests/test_pi_ctx.py data: 1.4e-4 "
                    "nats/pass short of a BFGS reference at gtol 1e-10)")
PI_CTX_NEWTON_MAX = Param(50, "NUMERIC",
                          "damped Newton steps (exact Hessian, Armijo backtracking) after L-BFGS-B; --stage pictx raises "
                          "when max |gradient| is still above PI_CTX_GTOL after this many. Replaces the pretest's warm "
                          "restarts: on the 11-19 inputs (fold 0 training rows) four L-BFGS-B restarts of 2000 iterations "
                          "left max |gradient| 9e-5 to 4e-4 with the NLL still falling 4e-5 to 3e-4 per restart")
PI_CTX_ARMIJO = Param(1e-4, "NUMERIC", "sufficient-decrease constant of the Newton line search (Nocedal & Wright 2006, "
                                        "ch. 3)")
PI_CTX_REPRO_ATOL = Param(1e-12, "NUMERIC",
                          "max |block-D refit - p_avail_oof| --stage pictx accepts (it raises above): the refit uses "
                          "the avail stage's frame, scalings (step3v4 avail_scaling), design, folds and optimiser, so it "
                          "can differ only by floating-point summation order (pretest rebuild: 0)")
PI_CTX_FILE = Param("step5_pi_ctx", "REGLA", "stem of the --stage pictx outputs: cache/<stem>.parquet (per block-D "
                                             "option: p_avail_oof, nn_def_d, d1a, PI_CTX_COL) and <stem>_checks.csv")
PI_CTX_COL = Param("p_avail_ctx_oof", "REGLA", "pi' column: out-of-fold choice probability over every teammate of the "
                                               "pass (as p_avail_oof); stage_v2build renormalises it over M")
PI_CTX_MODELS_FILE = Param("step5_pi_ctx_models.pkl", "REGLA",
                           "cache file of --stage pictx with the fitted pi models that the OOF columns come from: the run's "
                           "avail_scaling (knots, scalings) and per outer fold the block-D beta and the pi' spline fit "
                           "(beta, knots, mu, sd); read by the model bundle (API Mode 2)")

# ---------------------------------------------------------------------------------------- step 5 v3 (pre-registered 19-10)
STEP5_V3_OFFSIDE_RULE = Param("options with offside=True are not options (EV max, pi weights, support, viable); the "
                              "chosen option is always kept; offside-kept = sensitivity S1", "REGLA",
                              "user decision (review of v2 cases 10, 11): the offside law applies")
STEP5_V3_FEAS_FORM = Param("P(choose j) = f_j exp(beta EV_j) / sum_k f_k exp(beta EV_k), f_j = sigmoid(a + b.g_j)",
                           "REGLA", "structural choice model separating 'cannot' (f) from 'does not want to' (EV)")
STEP5_V3_FEAS_ASSUMPTION = Param("players choose among feasible options roughly by EV", "REGLA",
                                 "identifying assumption of the feasibility model")
STEP5_V3_FEAS_G = Param(("v_along", "cos_in_x_one_touch", "Kp", "lofted", "ground_x_Kl", "lofted_x_Kl", "lofted_x_Kp"),
                        "REGLA", "execution geometry + passer state only: no pass distance, no value terms")
STEP5_V3_FEAS_AVAIL_PQ = Param("step3v5_avail.parquet", "REGLA",
                               "block D per-option angles (th_in, one_touch); the file whose p_avail_oof equals step3v7's")
STEP5_V3_FEAS_H_GRID = Param((0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0), "REGLA",
                             "wide grid (m) for the pressure and lane kernel bandwidths; h LEARNED in fold by likelihood")
STEP5_V3_FEAS_EV_VARIANT = Param("ii2", "REGLA", "EV entering beta.EV in the choice model (main variant)")
STEP5_V3_FEAS_BOUNDS = Param(dict(a=(-20.0, 20.0), b=(-20.0, 20.0), beta=(-2000.0, 2000.0)), "REGLA",
                             "wide optimiser bounds (standardised g; beta per EPV unit); a fit at a bound is reported")
STEP5_V3_FEAS_MAXITER = Param(2000, "NUMERIC", "L-BFGS-B iterations")
STEP5_V3_LOSS_STATE = Param("destination", "REGLA",
                            "failure to execute = V_loss at the option destination (step 4 has no passer-location loss)")
STEP5_V3_ALT_F = Param("p_exec_oof / max_j p_exec_oof (per pass, non-offside options)", "REGLA",
                       "simpler feasibility, sensitivity S2")
STEP5_V3_LOWF_Q = Param(0.05, "REGLA", "low-feasibility threshold = this quantile of chosen-option f (LEARNED value)")
STEP5_V3_USER_FLAGGED = Param((8, 10, 12, 13, 14), "TABLE_ONLY", "v2 cases whose best option the user judged infeasible")
STEP5_V3_USER_OK = Param((1, 2, 3, 4, 5, 7, 9, 15), "TABLE_ONLY", "v2 cases the user judged OK / reasonable")
STEP5_V3_RERENDER = Param((8, 10, 11, 12, 13, 14), "TABLE_ONLY", "v2 cases re-rendered with v3 outputs")
STEP5_V3_CASE_SEED = Param(20261020, "REGLA", "seed of the v3 review-case draw (new, recorded)")
STEP5_V3_F_MAIN = Param("f / max_k f_k per pass over non-offside options", "REGLA",
                        "amendment v3.0b: raw sigmoid level identified only by functional form (a = -3.96); "
                        "raw f = sensitivity S3")
STEP5_V3_SENS = Param((("v3s1", "norm", False, False), ("v3s2", "alt", True, False), ("v3s3", "raw", True, False),
                       ("v3s4", "norm", True, True)), "REGLA",
                      "(tag, f mode, drop offside, loss near passer): S1 offside kept, S2 f = normalised p_exec_oof, "
                      "S3 raw sigmoid f, S4 failure to execute = V_loss at the option destination nearest the ball "
                      "(post-hoc, after the v3 case review showed infeasible far passes winning on a cheap loss)")

# ---------------------------------------------------------------------------------------- step 5 v4 (pre-registered 20-10)
STEP5_V4_FINAL_PQ = Param("step4_final_option_values.parquet", "REGLA",
                          "final step 4 per-option file (BA reading): EV = f p V_s + f (1-p) V_loss_dest + (1-f) V_feas, "
                          "V_success = v3 (validated), V_feas at the passer")
STEP5_V4_VARIANTS = Param((("ev", "EV"), ("ev_v2", "EV_v2"), ("ev_v4", "EV_v4"), ("ev_v4j", "EV_v4j"), ("zone", None)),
                          "REGLA", "(name, EV column of the final file); first = main; zone (None) = sensitivity (c), "
                                   "built from the step 4 zone columns with STEP5_V4_ZONE_FORM")
# ---------------------------------------------------------------------------------------- final chain (v2 STEP 0.3, frozen 27-10-2026)
# Run-time selections of v1.0 frozen as constants so the final chain no longer runs the historical versions that only
# fed the selection. Each value was copied from the v1.0 artefacts (football/football-project/outputs, read-only).
STEP4_FINAL_V_SUCCESS = Param("v3", "LEARNED",
                              "frozen 27-10-2026: V_success variant picked at run time by the pre-registered BA rule of "
                              "step4_value.py --stage jdrep (rule '2. BA rule, with v4j') over v2 (iii) / v3 / v4 / v4j; "
                              "v1.0 cache/step4_final_option_values.parquet: V_success_variant = 'v3' on every row, "
                              "V_success_validated = True (outputs/step5_gate.md v4.0 reads it as 'V_success = v3 "
                              "(validated)'). Built by step4_value.py --stage final without the v4 / PT / OS / JD states")
STEP4_FINAL_V_SUCCESS_COLS = Param({"v2 (iii)": "V_success_iii", "v3": "V_success_v3"}, "REGLA",
                                   "frozen 27-10-2026: V_success variants kept in the final file (both from "
                                   "step4_v3_option_values); v4 / v4j needed the v4 / JD states and fed only the rule")
STEP4_FINAL_P_FROM_P5 = Param(True, "LEARNED",
                              "frozen 27-10-2026: jdrep took p_step3 = clip(p5 / f) with p5 = the step 5 v3 p (= p_raw f), "
                              "the branch e1 <= e2 of its p identity check (step4_value.py jdrep 'popt'); checked: the "
                              "rebuilt p_step3 equals v1.0 cache/step4_final_option_values.p_step3 bit for bit")
STEP5_LEARNED_NMIN = Param({
    "STEP5_LEARNED_NMIN_passer_period_q0.25": 11.0,
    "STEP5_LEARNED_NMIN_passer_period_q0.5": 21.0,
    "STEP5_LEARNED_NMIN_passer_period_q0.75": 39.0,
    "STEP5_LEARNED_NMIN_offball_period_q0.25": 154.0,
    "STEP5_LEARNED_NMIN_offball_period_q0.5": 256.0,
    "STEP5_LEARNED_NMIN_offball_period_q0.75": 395.0,
    "STEP5_LEARNED_NMIN_passer_oddeven_q0.25": 9.0,
    "STEP5_LEARNED_NMIN_passer_oddeven_q0.5": 25.0,
    "STEP5_LEARNED_NMIN_passer_oddeven_q0.75": 44.0,
    "STEP5_LEARNED_NMIN_offball_oddeven_q0.25": 125.0,
    "STEP5_LEARNED_NMIN_offball_oddeven_q0.5": 295.0,
    "STEP5_LEARNED_NMIN_offball_oddeven_q0.75": 407.0}, "LEARNED",
    "frozen 27-10-2026: n_min per (player role, split, quantile STEP5_NMIN_QS), LEARNED by step5_gate.py --stage report "
    "(v1 gate) and stored only in outputs/step5_constants.csv; values copied from the v1.0 "
    "football/football-project/outputs/step5_constants.csv (same values as the tracked outputs/step5_constants.csv). "
    "Main: passer_period_q0.5 = 21 (profiles, battery); offball_period_q0.5 = 256")


def learned_nmin(name: str) -> float:
    """n_min of STEP5_LEARNED_NMIN by its step5_constants.csv name (e.g. STEP5_LEARNED_NMIN_passer_period_q0.5)."""
    return float(STEP5_LEARNED_NMIN.value[name])


STEP5_FINAL_VARIANTS = Param((("ev", "EV"), ("ev_v2", "EV_v2"), ("zone", None)), "REGLA",
                             "frozen 27-10-2026: STEP5_V4_VARIANTS without ev_v4 / ev_v4j (their V_success columns need "
                             "the v4 / JD states). Main = ev (gate v12.0 section 1: D = D_ev with turn-time p); zone is a "
                             "V1 truth of the battery (STEP5_V7_V1_TRUTHS_V73)")
STEP5_FINAL_EV_V_SUCCESS = Param({"EV": "V_success", "EV_v2": "V_success_iii"}, "REGLA",
                                 "EV column -> V_success column of the final file, for the EV rebuild checks of "
                                 "step5_feasibility --stage v5 and step5_v9_turn --stage ev (STEP5_FINAL_VARIANTS)")
STEP5_V4_ZONE_FORM = Param("f (p Zs_succ - (1-p) Zs_loss) + (1-f) (-Zs_loss at the non-offside destination nearest the "
                           "ball)", "REGLA", "zone baseline has no value at the passer's location: failure to execute is "
                                             "valued with the v3 S4 proxy (nearest destination to the ball)")
STEP5_V4_SUPPORTED_COL = Param("b4b_supported", "REGLA",
                               "step 4 B4b support indicator; sensitivity (a) keeps only supported options (chosen always "
                               "kept) in EV max, pi, support and viable counts")
STEP5_V4_G3_REFS = Param(("succ_minus_xpass", "xpass"), "REGLA",
                         "amendment approved by the user (20-10-2026): G3 is judged against the SC xPass-based "
                         "references, which have power")
STEP5_V4_G3_NOPOWER = Param(("pass_epv_total",), "REGLA",
                            "G3 vs SC EPV-added reported as 'not evaluable (no power)', not as a fail: its split-half "
                            "rho is 0.18 [0.06; 0.38] (v2/v3), so the attainable d is too small to test (user-approved)")
STEP5_V4_CASE_SEED = Param(20261021, "REGLA", "seed of the v4 review-case draw (new, recorded)")
STEP5_V4_RECHECK_V2 = Param((8, 10, 12, 13, 14), "TABLE_ONLY", "user-reviewed v2 cases re-checked with the final EV")
STEP5_V4_RECHECK_V3 = Param(("3", "5", "8", "9", "13", "15", "10"), "TABLE_ONLY",
                            "user-reviewed v3 cases re-checked with the final EV")
STEP5_V4_GIF_MAX_MB = Param(2.0, "TABLE_ONLY", "display: GIF size cap (re-quantised to fewer colours above it)")

# ---------------------------------------------------------------------------------------- step 5 v5 (pre-registered 19-10)
# f as a calibrated execution probability P_exec (criteria: outputs/step5_gate.md, v5.0). Exported to
# outputs/step5_v5_constants.csv by scripts/step5_gate.py --stage v5report.
STEP5_V5_LABEL = Param("immediate failure = lost pass (next possession opponent) with time to loss <= t*, t* re-derived "
                       "by the step 4 v3 A.2 method (STEP4_V3_IMM_GMM_K, STEP4_V3_IMM_POST)", "REGLA",
                       "observable 'failed to execute' label on executed passes; t* LEARNED")
STEP5_V5_H = Param((8.0, 8.0), "REGLA", "kernel bandwidths (h_p, h_l) of g = the v3 LEARNED full-data values, reused")
STEP5_V5_MODELS = Param(("M1_direct", "M2_joint", "M3_calmap"), "REGLA",
                        "candidate P_exec calibrations: direct logit on g; joint choice + label likelihood (shared a, b); "
                        "logit map of the v3 OOF structural index z")
STEP5_V5_SELECT = Param("lowest OOF log-loss of y_exec; if CI of the difference to the lowest contains 0: slope closer to 1, "
                        "then lower ECE", "REGLA", "pre-registered model selection (v5.0)")
STEP5_V5_ECE_BINS = Param(10, "REGLA", "deciles of predicted P(fail) for the calibration table and ECE")
STEP5_V5_SUPPORT_Q = Param((0.01, 0.99), "REGLA", "g support: quantiles of the chosen model's linear index among chosen "
                                                  "options; outside = g_supported False (extrapolated, flagged)")
STEP5_V5_DC_RULE = Param("p_ge = sigma(d0 + d1 logit p) OOF on executed passes if the BCa CI of observed/mean p on executed "
                         "passes lies above 1; else p_ge = p", "REGLA", "double-counting rule for step 3 p (v5.0 section 3)")
STEP5_V5_F2_MIN = Param(0.9, "REGLA", "(f2) minimum mean P_exec of chosen options on completed passes")
STEP5_V5_F2_CASE_EV = Param(-0.1, "REGLA", "(f2) v4 review case 8 must have chosen EV above this value")
STEP5_V5_F2_CASE = Param("8", "TABLE_ONLY", "v4 review case quoted in v4.11 (completed long pass, EV -0.175)")
STEP5_V5_LOWF_Q = Param(0.05, "REGLA", "(f3) low-feasibility threshold = this quantile of chosen-option OOF P_exec "
                                       "(value LEARNED)")
STEP5_V5_SUPPORT_COL = Param("g_supported", "REGLA", "sensitivity (d): keep only g-supported options (chosen kept)")
STEP5_V5_FINAL_PQ = Param("step5v5_final_option_values.parquet", "REGLA",
                          "v5 per-option file: f = P_exec (OOF), p_step3 = p_ge, EV = P_exec p V_s + P_exec (1-p) V_loss_dest "
                          "+ (1-P_exec) V_feas")
STEP5_V5_MODELS_FILE = Param("step5v5_feas_models.pkl", "REGLA",
                             "cache file of step5_feasibility --stage v5 with the fitted f models the OOF P_exec comes "
                             "from: per outer fold mu, sd (standardisation of g), sdE, th1 (M1), th2 (M2), th3 (M3), the "
                             "chosen model, whether the double-counting rule fired and the per-fold p_ge coefficients; "
                             "read by the model bundle (API Mode 2)")
STEP5_V5_EV_TOL = Param(1e-9, "NUMERIC", "max abs error when reproducing the final file's v4 EV columns from f")
STEP5_V5_GIF_REUSE = Param("reuse a v4 GIF only if chosen, best and typical options are unchanged and EV labels are not "
                           "drawn", "REGLA", "review-set animation reuse rule")


# ============================================================================================ step 4 v3
# loss valued where it happens + pressure-aware V (criteria: outputs/step4_value.md, v3.0). Exported to
# outputs/step4_v3_constants.csv by scripts/step4_value.py --stage v3report.
STEP4_V3_LOSS_FORM = Param("V_loss_loc = sum_b m_b V_loss(state_b) / sum_b m_b over the C7 defender-control density "
                           "(frozen fold physics, simulate4 integration); bins: t/T in flight + resting ball at D",
                           "REGLA", "loss valued where the opponent gains control, not at the destination")
STEP4_V3_FLIGHT_BINS = Param(3, "NUMERIC", "equal-width t/T bins of the in-flight loss density (main)")
STEP4_V3_FLIGHT_BINS_CHECK = Param(6, "NUMERIC", "finer bins for the numeric check (a multiple of the main)")
STEP4_V3_BIN_TOL = Param(0.10, "REGLA", "numeric check: mean |dV_loss_loc| (main vs check bins) < this x between-option SD")
STEP4_V3_CONTROLLER = Param("defender nearest the loss point at the loss time (after motion) takes the ball", "REGLA",
                            "who controls; agreement with the real next-possession player is reported")
STEP4_V3_MOTION_MAIN = Param("iii", "REGLA", "players advanced to the loss time by the step 4 learned motion model "
                                            "(destination = loss point, T = loss time); ii = constant velocity sensitivity")
STEP4_V3_IMM_GMM_K = Param((1, 2, 3), "REGLA", "mixture sizes on log time-to-loss of failed passes, chosen by BIC")
STEP4_V3_IMM_POST = Param(0.5, "REGLA", "posterior of the lowest-mean component that defines the immediate threshold")
STEP4_V3_FEAS_LOC = Param("ball + median (along, perp) offset of immediate failures (intended-pass frame), median time",
                          "REGLA", "failure-to-execute loss point; the offsets and the time are LEARNED")
STEP4_V3_PRESS_R_GRID = Param((1.0, 2.0, 3.0, 5.0, 8.0, 12.0), "REGLA",
                              "wide grid of the pressure-count radius; r LEARNED per fold by inner CV")
STEP4_V3_HGB_GRID = Param(dict(max_leaf_nodes=(7, 15, 31, 63), min_samples_leaf=(5, 20, 100)), "REGLA",
                          "V3 hyper-parameter grid (inner CV); a choice at an edge is reported")
STEP4_V3_FEATURES = Param(("press_n", "n_def_cone", "nn2_def_d", "nn_def_close", "front_space", "carrier_vx",
                           "carrier_vgoal"), "REGLA", "receiver-relative configuration features added to BASE")
STEP4_V3_SURF_N = Param(20, "REGLA", "L4 small sample of random executed passes (seed STEP4_SEED); sized to fit one 15-min run")
STEP4_V3_SURF_H = Param(2.0, "NUMERIC", "L4 grid spacing (the surface pre-test main)")
STEP4_V3_IMP_SUB = Param(4000, "NUMERIC", "states per fold for permutation importance and the NN support check")


# ============================================================================================ step 4 v4
# Monte Carlo hypothetical states from the motion predictive distribution (criteria: outputs/step4_value.md, v4.0).
# Exported to outputs/step4_v4_constants.csv by scripts/step4_value.py --stage v4report.
STEP4_V4_FORM = Param("E[V] = mean_k V(state_k); state_k = contact + vT + R(u)(mean + s(x) z_k), z_k joint 4-vector "
                      "residual draw (d_par, d_perp, ve_par, ve_perp)", "REGLA", "model form of the hypothetical success V")
STEP4_V4_SCALE_CANDIDATES = Param(("role", "role_T", "hgb_var"), "REGLA",
                                  "residual-scale candidates; the one used is chosen by OOF interval coverage (M0)")
STEP4_V4_TBINS = Param(5, "REGLA", "equal-count T bins of candidate role_T (edges LEARNED per fold); candidate only, "
                                   "kept or dropped by M0")
STEP4_V4_COVER_LEVELS = Param((0.5, 0.8, 0.95), "REGLA", "nominal levels of the M0 predictive-interval coverage")
STEP4_V4_XCORR_TOL = Param(0.10, "REGLA", "cross-player residual correlation is negligible if every CI lies within +-tol")
STEP4_V4_K_GRID = Param((4, 8, 16, 32, 64), "REGLA", "wide grid of MC draws; K* chosen by the K rule (NUMERIC check)")
STEP4_V4_K_TOL = Param(0.05, "REGLA", "K rule: mean |E_K[V] - E_2K[V]| < tol x between-option SD of E[V]")
STEP4_V4_SUB_DRAWS = Param(8, "NUMERIC", "draws kept per option of the random B4 subsample (STEP4_V3_IMP_SUB per fold)")
STEP4_V4_COND_BINS = Param(3, "REGLA", "terciles (training edges) of T and of the initial speed for the conditional M0 "
                                       "coverage that chooses the scale model (v4.0 amendment)")

# ============================================================================================ step 4 pressure test (PT)
# Mechanism test + variant-neutral calibration-in-pressure test + the step 5 choice of V (criteria: outputs/step4_value.md,
# PT.0). Exported to outputs/step4_pt_constants.csv by scripts/step4_value.py --stage ptest.
STEP4_PT_FORM = Param("move ONLY the defender nearest the state's ball radially (offset x exp(delta)), velocity kept; "
                      "all features recomputed with the variant's own feature function", "REGLA",
                      "the same physical intervention in real, mean-motion and MC states")
STEP4_PT_DELTA_FRACS = Param((-1.0, -0.5, 0.5, 1.0), "REGLA",
                             "intervention grid in units of the LEARNED IQR of log nn_def_d over the real reception "
                             "states of the pass set; the response is per realised change of log1p nn_def_d")
STEP4_PT_NBINS = Param(5, "REGLA", "quantile bins (real-state / pass-set edges) for the stratified derivative and the "
                                   "calibration tails")
STEP4_PT_SEED_OFFSET = Param(5000, "NUMERIC", "offset of STEP4_SEED for the fresh v4 MC draws of the mechanism test")
STEP4_PT_K = Param("K* of the v4 K rule, read from outputs/step4_v4_K.csv", "NUMERIC",
                   "MC draws per pass in the mechanism test (the rule that makes E[V] stable per option)")
STEP4_PT_RULE = Param("PASS if the CI of b (e = V_hyp - EPV_real on log1p contact nn-defender distance | Zsmooth at "
                      "destination) contains 0; informative only if the zone reference fails", "REGLA",
                      "pre-registered PT rule (PT.0)")
STEP4_PT_SELECT = Param("eligible = B1, B2, B4 (section-0 form), B5, PT all pass; choose min mean |V_hyp - EPV_real|; "
                        "none eligible -> provisional = fewest failures, ties by that error", "REGLA",
                        "pre-registered step 5 choice of V (PT.0)")

# ============================================================================================ step 4 off-support fix (OS)
# Diagnosis of why hypothetical reception states are off the support of real states (B4), the learned construction fix
# and the unchanged PT.0 rule re-run (outputs/step4_value.md, section "off-support fix (OS)"). Exported to
# outputs/step4_os_constants.csv by scripts/step4_value.py --stage osrep.
STEP4_OS_COMPONENTS = Param(("ball", "rpos", "rvel", "att", "def"), "REGLA",
                            "construction components swapped one at a time between the hypothetical and the real "
                            "reception state of the same executed pass: ball point, receiver position (snap), receiver "
                            "velocity, other attackers, defenders (+ the timing T, rebuilt separately)")
STEP4_OS_SEED_OFFSET = Param(6000, "NUMERIC", "offset of STEP4_SEED for the OS draws (diagnosis MC draw, donor draws)")
STEP4_OS_DOMAIN_FORM = Param("HGB classifier hypothetical (B4 subsample, one state per option) vs real states, outer "
                             "folds = step 3 match folds, class-balanced weights, STEP4_HGB_DEFAULT; AUC OOF; "
                             "importance = OOF AUC drop when one feature is permuted", "REGLA",
                             "domain classifier: what gives hypothetical states away (reported, not in the rule)")
STEP4_OS_DONOR_K_GRID = Param((5, 10, 20, 40, 80, 160), "REGLA",
                              "wide grid of donor neighbourhood sizes for the receiver velocity at reception; k chosen "
                              "per outer fold by inner grouped CV on the energy score (LEARNED, outputs/step4_os_donor_cv.csv)")
STEP4_OS_K = Param(32, "NUMERIC", "draws per option of the fixed states (donor receiver velocity, + MC players for v4); "
                                  "check: the v4 K rule (STEP4_V4_K_TOL) applied to E_K/2 vs E_K, outputs/step4_os_K.csv")

# ============================================================================================ step 4 B4 amendment + v4j
# B4 amendment (B4a / B4b) and v4 with joint donor sampling of the whole-pass residuals (outputs/step4_value.md, section
# "B4 amendment (BA)"). Exported to outputs/step4_jd_constants.csv by scripts/step4_value.py --stage jdrep.
STEP4_JD_FORM = Param("v4 state (contact + vT + R(u)(mean + residual), receiver snapped) with the residuals of ALL players "
                      "taken jointly from one real donor pass per draw (uniform among the k most similar training "
                      "passes), mapped by the v4 canonical slots; missing slot -> independent same-role draw", "REGLA",
                      "v4j model form (BA.0)")
STEP4_JD_DONOR_FEATS = Param(("T", "lofted", "dist", "dest_x", "dest_y", "rec_v_par", "rec_v_perp", "rec_d_dest",
                              "nd_d_dest", "nd_d_path", "nd_v_par", "nd_v_perp", "nd2_d_dest", "na_d_dest"), "REGLA",
                             "pass-level motion-model inputs for donor similarity (standardised, equal weights)")
STEP4_JD_K_GRID = Param((5, 10, 20, 40, 80, 160), "REGLA",
                        "wide grid of donor set sizes (the OS grid); k LEARNED per outer fold by inner grouped CV on the "
                        "energy score of the receiver + nearest-defender residual 8-vector (outputs/step4_jd_cv.csv)")
STEP4_JD_SCALE_CANDIDATES = Param(("scaled", "raw"), "REGLA",
                                  "donor residual transfer: z_donor x s(x_option) or raw r_donor; LEARNED by the same CV")
STEP4_JD_SEED_OFFSET = Param(7000, "NUMERIC", "offset of STEP4_SEED for the v4j donor draws")
STEP4_JD_ENERGY_CHUNK = Param(16, "NUMERIC", "rows per chunk of the energy-score computation (memory only, no effect)")
STEP4_JD_B4A_RULE = Param("PASS if the CI upper bound of mean(off_hyp - off_real) <= 0, paired over the executed pass "
                          "set, off = NN beyond the real held-out STEP4_NN_Q quantile in the variant's own space",
                          "REGLA", "B4a, amended support criterion used for selection (BA.0)")
STEP4_JD_B4B_SUPPORTED = Param(1.0, "REGLA", "B4b: an option is 'supported' if NN distance / real q (mean over draws) "
                                             "<= this value (= the B4 off-support threshold itself)")
STEP4_JD_J1_RULE = Param("PASS if every receiver x nearest-defender CI of rho_drawn - rho_real contains 0", "REGLA",
                         "J1, pre-registered (BA.0)")
STEP4_JD_J2_FEATS = Param(("nn_def_close", "carrier_speed", "carrier_vx"), "REGLA", "J2 features (BA.0)")

# ============================================================================================ orientation (ORIENT_)
# Passer body orientation learned from tracking, ground truth from the 2 body-pose matches (outputs/orient.md).
# Exported to outputs/orient_constants.csv by scripts/orient_model.py.
ORIENT_POSE_MATCHES = Param((1925299, 1996435), "GEOMETRY", "the two matches with SkillCorner body pose")
ORIENT_POSE_PER_TRACK = Param(2.5, "GEOMETRY", "pose frame = 2.5 x tracking frame (data_inventory 6.5, measured)")
ORIENT_FLIP_JUMP_DEG = Param(150.0, "REGLA", "a > 150 deg change between consecutive tracking frames counts as a "
                                             "front/back flip (front/back rule selection, pre-registered)")
ORIENT_RULE_TIE_PP = Param(0.1, "REGLA", "front/back rules tie if flip shares differ by < 0.1 pp -> R0 (labels only)")
ORIENT_TORSO_FORM = Param("unit-vector mean of hip and shoulder normals", "REGLA", "torso target (pre-registered)")
ORIENT_RUN_SPEED = Param(3.0, "REGLA", "running-direction check speed (m/s), same as data_inventory 6.4")
ORIENT_W_GRID = Param((0.5, 1.0, 2.0), "REGLA", "causal history window grid (s); W LEARNED by inner CV")
ORIENT_FRAME_GRID = Param(("attack", "ball"), "REGLA", "canonical frame grid; LEARNED by inner CV")
ORIENT_HGB_LEAVES = Param((15, 63), "REGLA", "HGB max_leaf_nodes grid; LEARNED by inner CV")
ORIENT_HGB_LR = Param(0.1, "REGLA", "HGB learning rate (early stopping chooses the number of trees)")
ORIENT_HGB_MAXITER = Param(400, "REGLA", "number of boosting iterations of the orientation HGB, a fixed count (early stopping off since 19-11-2026: its row-wise split of autocorrelated 10-fps frames never stopped, 4000 of 4000 iterations on the 11-19 inputs). Measured leave-one-match-out mean |error| with that split (train 1996435, test 1925299, cfg (2.0, ball, 63)): 18.80 / 18.73 / 18.73 / 18.79 / 18.87 / 18.95 deg at 100 / 200 / 400 / 1000 / 2000 / 4000 iterations, so 400 sits at the out-of-match optimum; sensitivity: the cv stage logs the x2.5 refit (READY_robust_selection.md in git history)")
ORIENT_INNER_BLOCKS = Param(3, "REGLA", "inner CV: contiguous time blocks of the training data")
ORIENT_TB_BLOCKS = Param(5, "REGLA", "outer time-blocked CV within each match: contiguous blocks")
ORIENT_INNER_SUB = Param(80_000, "NUMERIC", "rows subsampled for the inner grid search (memory/time); check: chosen "
                                             "config re-scored on a second subsample, same winner (logged)")
ORIENT_SPEED_BINS = Param((0, 0.5, 1, 2, 3, 5, 12), "TABLE_ONLY", "speed bins (m/s) for error tables")
ORIENT_SSTAR_QBINS = Param(10, "REGLA", "s*: deciles of speed in the GT rows (o2)")
ORIENT_BOOT_B = Param(2000, "NUMERIC", "bootstrap replicates (o1, e1)")
ORIENT_BOOT_BLOCK_S = Param(60.0, "REGLA", "o1 bootstrap block length (s) within each match")
ORIENT_CAL_LEVELS = Param((0.5, 0.8, 0.9), "REGLA", "o3 nominal coverages")
ORIENT_CAL_TOL = Param(0.05, "REGLA", "o3 tolerance on observed - nominal coverage")
ORIENT_SEED = Param(20261019, "NUMERIC", "seed for subsampling and bootstrap")
ORIENT_RCLIP = Param((1e-3, 0.999), "NUMERIC", "clip of R-hat before inverting A1 (kappa finite)")
ORIENT_E_FORM = Param("logit y ~ logit(P_exec or p) + (1 - cos theta)", "REGLA", "e1 model form (pre-registered)")
ORIENT_SPREAD_CANDIDATES = Param(("VM0", "VM1", "WC", "MIX"), "REGLA",
                                 "o3' predictive-spread candidates (orient.md 2.1); chosen by out-of-match log score")
ORIENT_SPREAD_X = Param("1, logit R, log1p spd, log1p bdist, role one-hot, poss one-hot", "REGLA",
                        "covariates of every spread parameter (linear link)")
ORIENT_SPREAD_LEVELS = Param((0.5, 0.8, 0.9, 0.95), "REGLA", "o3' nominal coverages")
ORIENT_SPREAD_CI = Param(0.95, "REGLA", "o3' bootstrap CI level; pass iff |obs - nominal| <= CI half-width")
ORIENT_SPREAD_MAXITER = Param(3000, "NUMERIC", "L-BFGS max iterations; check: convergence flag logged")
ORIENT_BEHIND_DEG = Param((90.0, 135.0), "REGLA", "per-option P(|theta| > t) thresholds (task spec)")

# ============================================================================================ execution support (EXSUP_)
EXSUP_FEATURES = Param(("Ecos", "absSinA", "spd", "g_v_along", "g_Kp", "g_cos_in_x_one_touch", "one_touch",
                        "g_lofted", "g_ground_x_Kl", "g_lofted_x_Kl", "g_lofted_x_Kp", "Ecos_x_spd", "Ecos_x_Kp"),
                       "REGLA", "propensity features: execution geometry only (exec_support.md 0.2)")
EXSUP_DIST_SENS = Param("log_dist", "REGLA", "distance enters only in the +distance sensitivity")
EXSUP_INNER_FOLDS = Param(4, "REGLA", "inner match-grouped folds for in-fold Platt calibration")
EXSUP_LOGIT_C = Param(1e4, "NUMERIC", "logistic L2 C (effectively unpenalised); check: OOF log-loss vs C=1e2 logged")
EXSUP_H_GRID = Param((0.025, 0.05, 0.1, 0.2, 0.4, 0.8, 1.6), "REGLA",
                     "kernel bandwidth grid (log-odds units); h LEARNED by OOF log-loss; check: not at an edge")
EXSUP_PRIOR_A = Param(1.0, "REGLA", "pseudo-passes at the training base rate in the kernel success rate")
EXSUP_CONF = Param(0.95, "REGLA", "main confidence level of the Wilson half-width")
EXSUP_CONF_SENS = Param((0.90, 0.99), "REGLA", "sensitivity confidence levels")
EXSUP_SPREAD = Param("sd of step 3 p over the pass's options", "REGLA", "between-option spread (rule 0.4)")
EXSUP_TOP_Q = Param(0.75, "TABLE_ONLY", "'long' / 'under pressure' = top quartile (report types only)")
EXSUP_STRICT_MAX = Param(0.05, "REGLA", "rule 'too strict' if > 5% of chosen options are flagged (diagnostic)")
EXSUP_CHUNK = Param(2048, "NUMERIC", "rows per kernel chunk (memory); exact, no approximation")
EXSUP_SEED = Param(20261019, "NUMERIC", "seed for bootstrap")

# ============================================================================================ step 4 ALT (STEP4_ALT_)
STEP4_ALT_TARGET = Param("y_W = sum over shots in [t, t+W] of the same period of +q (team in possession at t) / -q (opponent)",
                         "REGLA", "two-sided fixed-horizon value target, no possession boundary (ALT.0 section 1)")
STEP4_ALT_W_GRID = Param((5, 8, 10, 15, 20, 30, 45, 60), "REGLA",
                         "horizon grid (s); W_main LEARNED = argmax OOF R2 of y_W; includes 15 and 30 s (task)")
STEP4_ALT_W_SENS = Param(30, "REGLA", "long-horizon sensitivity fitted and run through step 5 when W_main differs")
STEP4_ALT_XG_FORM = Param("logit P(goal) = a + b log(distance) + c opening angle (OOF by match fold)", "REGLA",
                          "shot-quality model form; used only if OOF log-loss beats the base rate (CI upper < 0)")
STEP4_ALT_XG_MAXITER = Param(1000, "NUMERIC", "lbfgs iteration cap; check: n_iter below the cap (logged)")
STEP4_ALT_XG_C = Param(1e4, "NUMERIC", "logistic L2 C (effectively unpenalised); check: coefficients finite (logged)")
STEP4_ALT_LOSS_INDEX = Param("c = -m_f / (m_s - m_f)", "REGLA", "scale-free loss-cost index (ALT.0 section 2)")
STEP4_ALT_ZONE = Param("passer third: ball x at the passer's possession start vs +-L/6", "TABLE_ONLY",
                       "loss-cost table by third")

# ============================================================================================ step 5 v6 (STEP5_V6_)
STEP5_V6_FINAL_PQ = Param("step5v6_final_option_values.parquet", "REGLA",
                          "v5 final file + EV_alt columns (P_exec, p_ge, option set unchanged)")
STEP5_V6_VARIANTS = Param((("ev", "EV_alt"), ("ev_sc", "EV")), "REGLA",
                          "main = EV with V_alt; ev_sc = the v5 EV (SkillCorner-distilled V), side by side")
STEP5_V6_RECHECK_V2 = Param((8, 10, 12, 13, 14), "TABLE_ONLY", "user-reviewed v2 cases (task)")
STEP5_V6_RECHECK_V3 = Param(("3", "5", "8", "9", "13", "15"), "TABLE_ONLY", "user-reviewed v3 cases (task)")
STEP5_V6_QUESTION = Param("YES iff |rho(D_v6, xPass)| - |rho(D_v5, xPass)| has BCa CI upper < 0 AND G1a passes (v6 main)",
                          "REGLA", "pre-registered question (v6.0)")

# ============================================================================================ step 5 v7 (STEP5_V7_)
# Pre-registered in outputs/step5_gate.md v7.0 (20-10-2026, before any v7 number). Sensitivity grids: v7.0 section 8.
STEP5_V7_SEED = Param(20261022, "NUMERIC", "seed of v7 bootstrap, synthetic agents and placebo draws")
STEP5_V7_CASE_SEED = Param(20261022, "REGLA", "seed of the v7 V6 blind-review case draw (new, recorded)")
STEP5_V7_NMIN_Q_MAIN = Param(0.5, "REGLA", "main n_min quantile (replaces the hard-coded QN_MAIN of step5_gate.py for v7); "
                                           "sens 0.25, 0.75")
# DEPRECATED by v7.1 amendment (20-10-2026), kept for the record; not read by v7.1 code
STEP5_V7_EQ_SHARE = Param(0.10, "REGLA", "max share of the score's true-score (reliable) variance allowed from risk "
                                         "appetite / artefact; margins +-sqrt(s) on V1b, V2, V3; sens 0.05, 0.20")
# DEPRECATED by v7.1 amendment (20-10-2026), kept for the record; not read by v7.1 code
STEP5_V7_TOST_ALPHA = Param(0.05, "REGLA", "TOST level per side (equivalence = 90% CI inside the margin); sens 0.025, 0.10")
# v7.2 (20-10-2026): 200 failed the MC check in the baseline run (90 % of CI bounds need ~1100); raised to 2000
STEP5_V7_REPS = Param(2000, "NUMERIC", "synthetic / placebo replicates (each with a match-bootstrap draw); check: MC SE "
                                      "of every CI bound < 1/10 of the CI half-width")
STEP5_V7_REPS_O3 = Param(100, "NUMERIC", "replicates for O3 (refit per replicate); same MC check")
# DEPRECATED by v7.1 amendment (20-10-2026), kept for the record; not read by v7.1 code
STEP5_V7_V1_RISK_Q = Param((0.10, 0.90), "REGLA", "quantiles of real passers' excess risk (mean logit P_c - E_pi) that "
                                                  "calibrate agents b (seeker) / c (averse); gamma LEARNED by 1-D root; "
                                                  "sens (0.05, 0.95), (0.25, 0.75)")
# DEPRECATED by v7.1 amendment (20-10-2026), kept for the record; not read by v7.1 code
STEP5_V7_V1_BETA_MULT = Param((0.5, 1.0, 2.0), "REGLA", "skill levels = m x beta0_hat (beta0 LEARNED: OOF conditional "
                                                        "logit of real choices on EV/sd, offset log pi); sens (0.25, 1, 4)")
# DEPRECATED by v7.1 amendment (20-10-2026), kept for the record; not read by v7.1 code
STEP5_V7_V1_TRUTH = Param("EV main (v5)", "REGLA", "value followed by the skilled agents; sens EV_zone")
STEP5_V7_O1_FORM = Param("conditional logit over J_i: p_avail geometry features + logit(P_exec p_ge), no V; OOF match "
                         "folds", "REGLA", "model form of the risk-matched reference pi' (coefficients LEARNED)")
# DEPRECATED by v7.3 amendment (20-10-2026), kept for the record; not read by v7.3 code
STEP5_V7_O2_ALPHA_GRID = Param((0.0, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0), "LEARNED",
                               "Pareto margin in pooled within-pass SD units; alpha LEARNED by OOF choice log-likelihood "
                               "(utility log pi - theta dom(alpha)); check: not at an edge")
STEP5_V7_O3_PEN_GRID = Param(tuple(float(x) for x in np.logspace(-3, 3, 13)), "LEARNED",
                             "Gaussian shrinkage strength of player (b1, b2); LEARNED by OOF match-fold choice "
                             "log-likelihood; check: not at an edge")
STEP5_V7_O3_VAR = Param("three-point outcome variance {V_s, V_loss_dest, V_feas}", "REGLA",
                        "model form of the O3 risk term; sens SD instead of variance")
STEP5_V7_O4_FEAS = Param("independent inclusion of each unchosen option with probability P_exec", "REGLA",
                         "model form of the O4 feasible set; sens inclusion = 1 (plain regret)")
STEP5_V7_O5_DF_GRID = Param((2, 3, 4, 5, 6, 8), "LEARNED",
                            "natural-spline df of logit P_c in the O5 residualisation; LEARNED by OOF MSE; check: not at "
                            "an edge")
STEP5_V7_O6_RULE = Param("adopt loss-at-loss-point V only if step 4 v3 L1 AND L2 pass with the final V (v3)", "REGLA",
                         "pre-registered adoption rule of the O6 pre-test; sens L2 only")
STEP5_V7_V5_CONTROLS = Param(("xpass_A", "pass_epv_total_A", "ball_x_ctx_B"), "REGLA",
                             "V5 controls (player means); sens without ball_x_ctx_B; with mean real_ev_A added")
STEP5_V7_SPLIT_V5 = Param("period", "REGLA", "V5 split (A = period 1, B = period 2, both directions); sens odd/even")
# DEPRECATED by v7.3 amendment (20-10-2026), kept for the record; not read by v7.3 code
STEP5_V7_TIE_ORDER = Param(("O5", "O1", "O2", "O4", "O3"), "REGLA",
                           "last tiebreak (fewest learned components) after V5 b and V4 reliability")
STEP5_V7_V6_CASES = Param(24, "TABLE_ONLY", "blind-review cases (selected option + O0), with animation")
# DEPRECATED by v7.1 amendment (20-10-2026), kept for the record; not read by v7.1 code
STEP5_V7_SELECT = Param("candidate = pass V1(a,b) + V2(i,ii) + V3(both X) + V4(both splits); several -> V5 b, then V4 "
                        "rel, then STEP5_V7_TIE_ORDER; none -> no quality score published, no post-hoc relaxation; "
                        "O0 must pass V1a and fail V1b or the battery is invalid", "REGLA",
                        "pre-registered selection rule (v7.0 section 5)")

# ---------------------------------------------------------------------------- step 5 v7.1 amendment (20-10-2026)
# Pre-registered in outputs/step5_gate.md v7.1 (FROZEN 20-10-2026, before any v7 number). Replaces the absolute margins
# (EQ_SHARE, TOST_ALPHA) and hand-set agent levels (V1_RISK_Q, V1_BETA_MULT) with comparative selection, a placebo null
# and population-learned agent levels.
# DEPRECATED by v7.3 amendment (20-10-2026), kept for the record; not read by v7.3 code
STEP5_V7_V1_TRUTHS = Param((("main", "EV_ev"), ("alt", "EV_zone")), "REGLA",
                           "values the skilled V1 agents maximise (columns of step5v5_option_outputs); V1a must pass in "
                           "both, V1b bias = worst case over both (circularity check); sens + EV_alt (v6) third truth")
STEP5_V7_V1_APPETITE = Param("seeker/median/averse = max/median/min of EB-shrunk passer excess risk (logit P_c - E_pi)",
                             "LEARNED", "full observed range of true appetite; gamma by monotone 1-D root; no percentile")
STEP5_V7_V1_SKILL = Param("levels {0, beta_min, beta0_hat, beta_max}: beta0_hat = population conditional logit (offset "
                          "log pi, free logit-P term), beta_min/max = min/max of EB-shrunk per-passer betas",
                          "LEARNED", "skill scale from the real population; sens beta0_hat at its 95% CI ends")
STEP5_V7_EB_FORM = Param("normal-normal empirical Bayes, tau^2 by DerSimonian-Laird moments", "REGLA",
                         "model form of the shrinkage of passer excess risk and passer beta; sens no shrinkage")
STEP5_V7_V1B_BIAS = Param("max over {r0, r1} x truths of |S_seeker - S_averse| / Delta_skill(med), per replicate",
                          "REGLA", "V1b bias statistic (v7.1 A1.3)")
STEP5_V7_RANK_RULE = Param("leader = argmax P(smallest bias) over common-random-number replicates; outright win iff "
                           "every paired-difference STEP5_CI_LEVEL percentile CI < 0, else tied set -> V5", "REGLA",
                           "comparative selection, no margin (v7.1 A1.4); sens STEP5_CI_LEVEL 0.90, 0.99")
# DEPRECATED by v7.3 amendment (20-10-2026), kept for the record; not read by v7.3 code
STEP5_V7_NULL = Param("placebo null: V1b from two independent reference agents; |rho| from score and risk of independent "
                      "placebo draws; beyond chance iff observed median > STEP5_CI_LEVEL quantile of the null", "REGLA",
                      "chance reference (v7.1 A2); reported as percentile; the label is used only for the O0 control")
# DEPRECATED by v7.3 amendment (20-10-2026), kept for the record; not read by v7.3 code
STEP5_V7_V2_RULE = Param("(i) 95% CI of mean placebo player score contains 0; (ii) one-sided 95% upper bound of artefact "
                         "share a < 1", "REGLA", "V2 without margins (v7.1 A2.5); a reported for all options")
# DEPRECATED by v7.3 amendment (20-10-2026), kept for the record; not read by v7.3 code
STEP5_V7_V5_VETO = Param(0.95, "REGLA", "BCa level of the V5 veto: vetoed iff V5 evaluable and lower bound of b <= 0 "
                                        "(v7.1 A1.5); sens 0.90")
# DEPRECATED by v7.3 amendment (20-10-2026), kept for the record; not read by v7.3 code
STEP5_V7_ELIGIBLE = Param("eligible = V1a (both truths) + V2 + V4; winner by STEP5_V7_RANK_RULE; V5 veto/tie-break; "
                          "then V4 rel, then STEP5_V7_TIE_ORDER; none -> no score published, no post-hoc relaxation; O0 "
                          "must pass V1a (both truths) and be beyond chance on V1b (main) or V1 is uninformative",
                          "REGLA", "selection rule v7.1 (replaces STEP5_V7_SELECT)")
STEP5_V7_NEWTON_TOL = Param(1e-8, "NUMERIC", "conditional-logit Newton convergence (max |step|); check: log-lik change "
                                             "< 1e-6 at the solution")
STEP5_V7_NEWTON_MAXIT = Param(50, "NUMERIC", "conditional-logit Newton iterations; non-convergence is logged")
STEP5_V7_ROOT_TOL = Param(1e-6, "NUMERIC", "gamma root-search tolerance on mean excess risk (logit units)")
STEP5_V7_PRETEST_REPS = Param(10, "NUMERIC", "replicates of the timing pretest (never reported as results)")

# ---------------------------------------------------------------------------- step 5 v7.3 amendment (20-10-2026)
# Pre-registered in outputs/step5_gate.md v7.3 (FROZEN 20-10-2026, after the v7.2 baseline of O0 only, before any O1-O6
# number). Replaces V2 (ii) ratio, V3 disattenuation, the 2-truth V1, the asymmetric V1b null and the V5 veto/tie-break.
STEP5_V7_V1_TRUTHS_V73 = Param((("main", "EV_ev", "step5v5_option_outputs"), ("zone", "EV_zone", "step5v5_option_outputs"),
                                ("alt", "EV_alt", "step5v6_final_option_values")), "REGLA",
                               "values the skilled V1 agents maximise; all share P_exec*p_ge (no cached truth with an "
                               "independent P exists); bias = worst case over usable truths; sens: drop alt (= v7.1)")
STEP5_V7_TRUTH_USABLE = Param("truth t is usable iff O0 (D v5) passes V1a under t (positive control); unusable truths "
                              "are reported and leave eligibility and the worst case", "REGLA",
                              "keeps a truth no EV score can track from vetoing every option; sens: all truths required")
STEP5_V7_BETA0_PROPAGATION = Param("beta0_hat_t refitted on every replicate's match-bootstrap weights (warm start); the "
                                   "beta0 agents, Delta_skill(med) and r1 use the replicate value; beta_min/max fixed",
                                   "REGLA", "propagates beta0 uncertainty incl. between-match heterogeneity (fold spread); "
                                            "sens: beta0 fixed at full sample (v7.2 behaviour, flag --beta0-fixed)")
STEP5_V7_NULL_V73 = Param("null bias = max over usable truths x {n0_t, n1_t}: n0_t = |S(a1)-S(a2)|/Delta_t (independent "
                          "reference agents of the score), n1_t = |S(m1_t)-S(m2_t)|/Delta_t (independent beta0_t, gamma_med "
                          "agents); same term count and denominators as the observed bias", "REGLA",
                          "symmetric chance level of V1b (v7.3 A5); V3 null unchanged")
STEP5_V7_V2_RULE_V73 = Param("(i) STEP5_CI_LEVEL percentile CI of mean placebo player score contains 0; (ii) dA = "
                             "rel_placebo*Var_placebo - rel_real*Var_real per replicate, PASS iff its one-sided "
                             "STEP5_CI_LEVEL upper percentile < 0", "REGLA",
                             "V2 without a ratio (v7.3 A1); same hypothesis as a < 1, no unstable denominator")
STEP5_V7_V3_FORM_V73 = Param("raw player Spearman rho(score, risk) with placebo-null percentile; split-half rank "
                             "reliabilities reported separately; no disattenuation", "REGLA",
                             "V3 informative only (v7.1 A1.7); disattenuated rho unbounded and failed the MC check")
STEP5_V7_V5_ROLE_V73 = Param("diagnostic only: no veto, no tie-break; b and the rel of residualised Y_B reported",
                             "REGLA", "Y_B rel 0.10 [-0.27; 0.46] in v7.2 and Y_B does not depend on the option")
STEP5_V7_O0_COMPARATOR = Param("O0 enters the bias ranking; if O0 leads or is in the tied set, no new score is selected",
                               "REGLA", "a new score must beat D v5 on bias with a paired CI, not only be eligible")
STEP5_V7_TIE_ORDER_V73 = Param(("O5", "O1", "O4", "O3"), "REGLA",
                               "last tiebreak after V4 rel paired difference: fewest learned components; O2 excluded")
STEP5_V7_ELIGIBLE_V73 = Param("eligible = V1a (every usable truth) + V2 (i, ii) + V4 (both splits); ranking by "
                              "STEP5_V7_RANK_RULE over eligible options and O0; tied set -> V4 rel (period) paired BCa "
                              "difference -> STEP5_V7_TIE_ORDER_V73; none -> no score published, no post-hoc relaxation",
                              "REGLA", "selection rule v7.3 (replaces STEP5_V7_ELIGIBLE)")
STEP5_V7_O2_STATUS = Param("EXCLUDED: the cache has no per-option standard errors of P (P_exec, p_ge), so the "
                           "probabilistic dominance of v7.0 O2 cannot be computed", "REGLA", "v7.3 A6")
# ---------------------------------------------------------------------------- v7.4 options O1, O3, O4, O5 (20-10-2026)
# Implementation choices the v7.0/v7.1/v7.3 pre-registration does not fix. Each is the most neutral reading, declared
# here, with its sensitivity (opt-in specs of scripts/step5_v7_options.py, role "info", never ranked).
STEP5_V7_V74_OPTIONS = Param(("O1", "O3", "O4", "O5"), "REGLA",
                             "ranked option specs run by default (v7.0 section 3; O2 excluded by v7.3 A6, O6 is a "
                             "separate pre-test)")
STEP5_V7_V74_SENS_SPECS = Param(("O1geo", "O3sd", "O3pen-", "O3pen+", "O4plain", "O5knots"), "REGLA",
                                "opt-in sensitivity specs (role info, via --options): O1geo = STEP5_V7_O1_GEOM_FORM "
                                "sens; O3sd = STEP5_V7_O3_VAR sens; O3pen-/+ = penalty at the adjacent grid points; "
                                "O4plain = STEP5_V7_O4_FEAS sens; O5knots = STEP5_V7_O5_KNOTS sens")
STEP5_V7_O1_GEOM_FORM = Param("geometry enters pi' as log p_avail_oof (renormalised pi) with a free coefficient, plus "
                              "logit P; conditional logit, OOF by match fold", "REGLA",
                              "the full p_avail design (step3v4 avail_design) cannot be rebuilt from the caches: "
                              "press_log_dist and the passer-state scalings are not cached. The pi log-index carries "
                              "all geometry terms; sens O1geo adds the option-varying bases that ARE cached "
                              "(natural spline of log dist at V4_AVAIL_KNOT_QUANTILES, cos k th_in, cos k th_v, "
                              "k <= V4_AVAIL_HARMONICS) so the geometry can re-weight given logit P")
STEP5_V7_TABLE_FIXED = Param("pi' (O1) and g_hat (O5) are learned once on the real choices (OOF) and applied as fixed "
                             "tables to every synthetic and placebo choice; only O3 is refitted (v7.0 O3)", "REGLA",
                             "the score is a fixed function of the choice given its learned model; their coefficient "
                             "uncertainty is not propagated to V1/V2 (stated limit); no sensitivity")
STEP5_V7_O3_PEN_FORM = Param("one isotropic Gaussian penalty pen/2 * sum_k (d1_k^2 + d2_k^2) on the player deviations "
                             "of the standardised coefficients (EV / pooled SD, risk / pooled SD); theta, mu1, mu2 "
                             "unpenalised and refitted in every fit; pen LEARNED once on real choices (OOF match "
                             "folds, all passers) and kept fixed in the refits", "REGLA",
                             "v7.0 gives one grid (STEP5_V7_O3_PEN_GRID) for one strength; standardising makes one "
                             "strength meaningful for both coefficients; sens O3pen-/O3pen+")
STEP5_V7_O3_CENTRE = Param("quality_k = shrunk b1_k - mu1_hat, mu1_hat = population EV coefficient of the real "
                           "full-sample fit on the player set", "REGLA",
                           "centring on the score's own reference (v7.0 section 2), so placebo choices from the "
                           "population model give ~0; a constant shift: V1, V2 (ii), V3, V4 are invariant, only "
                           "V2 (i) uses it; no sensitivity")
STEP5_V7_O3_REF = Param("placebo / n0 reference of O3 = population model (theta, mu1, mu2) of the real full-sample fit "
                        "on the player set, applied to every pass", "REGLA",
                        "v7.0 V2 says 'population model without player deviations'; in-sample like pi of O0 "
                        "is OOF only through p_avail; no sensitivity")
STEP5_V7_O3_APPETITE_FORM = Param("appetite b2_k (shrunk, standardised) and lambda_k = -(b2_k/sd_risk)/(b1_k/sd_EV) "
                                  "in natural units (EV per unit of risk), reported only where the STEP5_CI_LEVEL "
                                  "Laplace CI of b1_k (penalised observed information) is > 0", "REGLA",
                                  "v7.0 O3 output; the CI form is a model form (Laplace / penalised likelihood); "
                                  "next to it the raw passer excess risk (v7.4 decision b)")
STEP5_V7_O5_KNOTS = Param("natural cubic spline of logit P_c with df-1 interior knots at equally spaced quantiles of "
                          "the training-fold chosen logit P and boundary knots at its range (R ns convention); linear "
                          "beyond the boundary", "REGLA",
                          "v7.0 fixes the basis family and learns df, not the knot placement; sens O5knots: knots at "
                          "the same quantiles of every in-set option's logit P")
STEP5_V7_O5_SAMPLE = Param("g_hat fitted on every pass (not only the player set), OOF by match fold (column fold = "
                           "STEP4_FOLDS_CSV), outcome D at the real choice; df chosen by pooled OOF MSE", "REGLA",
                           "v7.0 O5 says OOF match folds; all passes = all the data the residualisation can use; "
                           "no sensitivity")

# ---------------------------------------------------------------- step 5 v7.5 (POST-HOC, written after v7.4 results)
STEP5_V75_ORACLE_DESIGN = Param("oracle of V2 (ii): per real passer k an agent with the EB-shrunk per-passer beta_k,t "
                                "(LEARNED, v7.1 A3.2) and a COMMON learned gamma_g, g in (lo, med, hi); one synthetic "
                                "choice set per configuration (seeded stream); oracle score D_t = EV_t,c - E_pi EV_t; "
                                "9 configurations = 3 truths x 3 appetites; battery V2 (ii) procedure unchanged",
                                "REGLA",
                                "valid by construction: reliable between-player variance from skill only (appetite "
                                "common, pi placebo has no skill); model form, no sensitivity (size control reported)")
STEP5_V75_ORACLE_BROKEN_SHARE = Param(0.5, "REGLA",
                                      "pre-registered decision rule (v7.5 1): V2 (ii) mis-designed iff the oracle "
                                      "fails in >= this share of the 9 configurations (the gate rejects a valid score "
                                      "at least as often as it accepts it); sens: any failure (> 0) and all fail (1)")
STEP5_V75_V2_RULE = Param("T = rel*Var of the player score at w = 1 (fixed player set); null = T under "
                          "STEP5_V7_REPS reference draws at w = 1; PASS iff T_obs > STEP5_CI_LEVEL quantile of the "
                          "null (Monte Carlo test, exact size 1 - STEP5_CI_LEVEL)", "REGLA",
                          "post-hoc correction (v7.5 2), used only if the oracle declares V2 (ii) mis-designed; "
                          "same chance convention as v7.1 A2.4, no margin; sens (s1) BCa lower bound of rel*Var "
                          "(V4 EngineJ rows, period) > null quantile, (s2) STEP5_CI_LEVEL 0.90 / 0.99")

# ---------------------------------------------------------------- step 5 v7.6 blind review (pre-registered 22-10-2026)
STEP5_V76_SELECTION = Param("population = v7 player-set passes with D and O5 finite at the real choice; r = mid-rank "
                            "percentiles; strata A (r_D > 0.5, r_O5 < 0.5) and B (r_O5 > 0.5, r_D < 0.5); pool = top "
                            "STEP5_V76_POOL_Q of |r_O5 - r_D| per stratum; seeded random order, alternate A/B, at most "
                            "one case per (passer, match); pool exhausted -> next by decreasing |delta|", "REGLA",
                            "pre-registered decision rule (step5_gate.md v7.6 1); balanced strata make each case a "
                            "vote and cancel the rater's base rate; no sensitivity (review not repeatable)")
STEP5_V76_POOL_Q = Param(0.10, "REGLA",
                         "top share of disagreement |delta| per stratum from which cases are drawn (v7.6 1): strong "
                         "disagreement without restricting to the extreme edge of g_hat; sens: drawn cases' |delta| vs "
                         "pool and population, and count also in the top 0.05 pool (reported)")
STEP5_V76_SEED = Param(20261022, "NUMERIC", "seed of the v7.6 case draw; case ids and sheet order use the stream "
                                            "[seed, 1]")
STEP5_V76_N_CASES = Param(24, "REGLA",
                          "cases = 12 per stratum, set by the owner's review cost; one-sided exact sign test "
                          "alpha 0.05: 80 % power at theta ~0.76 (no abstention) / ~0.78 (25 %); sens: power table "
                          "n = 16..32 in step5_gate.md v7.6 4")
STEP5_V76_RATING_SCALE = Param(("buena", "dudosa", "mala"), "REGLA",
                               "fixed 3-level scale for 'was the decision good given the options?'; dudosa = "
                               "abstention; A: buena -> D, mala -> O5; B: buena -> O5, mala -> D (v7.6 2)")
STEP5_V76_TEST = Param("one-sided exact binomial sign test on non-abstaining votes, H1 P(vote O5) > 0.5; O5 "
                       "confirmed iff p < 1 - STEP5_CI_LEVEL, else D stays", "REGLA",
                       "pre-registered decision rule (v7.6 3); one-sided because only that tail changes the action; "
                       "sens: Fisher exact one-sided on stratum x {buena, mala} (base-rate free), reported only")
STEP5_V76_BLINDING = Param("random 4-char case ids, random sheet order, no score / P / xPass / EV / option marks / "
                           "team names / minute in animations or sheet; key in outputs/step5_v76_blind_KEY/",
                           "REGLA", "blinding design (v7.6 5); no sensitivity")
STEP5_V76_ANIM_PRE_S = Param(4.0, "TABLE_ONLY", "display: seconds shown before the decision frame")
STEP5_V76_ANIM_POST_S = Param(3.0, "TABLE_ONLY", "display: seconds shown after reception / loss")
STEP5_V76_FREEZE_S = Param(2.0, "TABLE_ONLY", "display: freeze at the decision frame")
STEP5_V76_POOL_Q_SENS = Param(0.05, "TABLE_ONLY", "reporting: drawn cases also inside the top-0.05 |delta| pool "
                                                  "(sensitivity of STEP5_V76_POOL_Q, v7.6 1)")
STEP5_V76_POWER_THETAS = Param((0.65, 0.70, 0.75, 0.80, 0.85), "TABLE_ONLY",
                               "reporting: theta grid of the power at the realised m (v7.6 3-4)")
STEP5_V76_MAX_FLIGHT_S = Param(6.0, "TABLE_ONLY", "display: cap on flight shown when the end frame is missing "
                                                  "(= step5_animate MAX_POST_FLIGHT_S)")
STEP5_V77_TURN_DEG = Param(90.0, "REGLA",
                           "ball-track fault (v7.7 3, README limitation): the heading of the tracked ball turns by more "
                           "than this angle within STEP5_V77_TURN_S with no player within STEP5_V77_FREE_M; above 90 deg "
                           "the ball reverses its velocity along the old heading, which rolling, drag or a bounce cannot "
                           "do without a contact; smaller turns are not counted, so the count is a lower bound. No "
                           "demonstrated basis (declared with the v7.7 count); sens: none")
STEP5_V77_TURN_S = Param(0.3, "REGLA",
                         "time between the two headings compared (round(0.3 s x TRACKING_FPS) = 3 frames): one turn "
                         "event, not a slow curve; declared with the v7.7 count, no demonstrated basis; sens: none")
STEP5_V77_FREE_M = Param(5.0, "REGLA",
                         "no player (any team, tracked or extrapolated position) within this distance of the ball at "
                         "any frame of the turn, so the turn cannot be a touch; declared with the v7.7 count, no "
                         "demonstrated basis; sens STEP5_V77_FREE_M_SENS")
STEP5_V77_FREE_M_SENS = Param(3.0, "REGLA", "sensitivity of STEP5_V77_FREE_M (v7.7 3 also counted 3 m)")
STEP5_V8_FOV_DEG = Param(60.0, "REGLA",
                         "half-angle of the head field of view (v8.0 1): no gaze ground truth, cannot be learned; "
                         "matches the scratch feasibility study; sens STEP5_V8_FOV_GRID")
STEP5_V8_FOV_GRID = Param((45.0, 60.0, 90.0), "REGLA", "sensitivity grid of STEP5_V8_FOV_DEG (v8.0 1)")
STEP5_V8_SCAN_T_S = Param(2.0, "REGLA",
                          "scan window before contact in seconds (v8.0 1): decision moment not observed; matches the "
                          "scratch study; sens STEP5_V8_SCAN_T_GRID")
STEP5_V8_SCAN_T_GRID = Param((1.0, 2.0, 4.0), "REGLA", "sensitivity grid of STEP5_V8_SCAN_T_S (v8.0 1)")
STEP5_V8_HEAD_COVERAGE = Param("complete", "REGLA",
                               "main sample = head_n in every window frame (no partial threshold); sens 'any' = >= 1 "
                               "head frame, missing frames = not looking (v8.0 1)")
STEP5_V8_BOOT_UNIT = Param("passer_within_match", "REGLA",
                           "passer cluster bootstrap stratified by match (2 matches: match bootstrap impossible); "
                           "sens 'pass' = iid pass bootstrap (v8.0 3)")
STEP5_V8_SEED = Param(20261023, "NUMERIC", "seed of the v8 bootstrap, agent draws and example draw")
STEP5_V8_N_EXAMPLES = Param(4, "TABLE_ONLY", "display: number of illustrative animations (v8.0 6)")
STEP5_V8_POSE_MATCHES = Param((1925299, 1996435), "GEOMETRY", "the two matches with body pose (data_inventory 6)")
STEP5_V8_VIDEO_CASE_COLUMN = Param("chosen_scanned", "REGLA",
                                   "the video shows the first row of step5_v8_examples/cases.csv (rows in the order of "
                                   "the draw seeded by STEP5_V8_SEED, so the case is reproducible) whose value in this "
                                   "boolean column is True: the chosen option was in the passer's view cone, the "
                                   "situation of the scene-4 narration (chosen option in view 94 % of the time); every "
                                   "drawn case has an unscanned best option, the other half of the scene")

# ---------------------------------------------------------------------------- step 4/5 v10: loss valued at the loss point
# Pre-registered in outputs/step5_gate.md v10.0 (FROZEN 22-10-2026). Option O6 of v7.0. Code: scripts/step5_v10_lossloc.py
STEP5_V10_LOSS_MAIN = Param("V_loss_loc", "REGLA",
                            "loss-point value with the v2 (iii) V model = the model of the current V_loss_dest, so only "
                            "the location changes (step4_v3_option_values); sens STEP5_V10_LOSS_SENS")
STEP5_V10_LOSS_SENS = Param("V_loss_loc_v3", "REGLA", "sensitivity: loss-point value with the V3 model (V_success model)")
STEP4_V10_DEST_BIN = Param(3, "GEOMETRY", "index of the destination bin in step4_v3_pred_loss_iii (= STEP4_V3_FLIGHT_BINS: "
                                          "flight bins 0..B-1, destination bin B); asserted in code")
STEP5_V10_MIN_K = Param(3, "REGLA", "min options in the set for a within-pass Spearman(EV, p) (with 2 it is +-1); "
                                    "sens STEP5_V10_MIN_K_SENS")
STEP5_V10_MIN_K_SENS = Param(5, "REGLA", "sensitivity of STEP5_V10_MIN_K")
STEP5_V10_TRUTH_SENS = Param(("loss", "EV_loss", "step5_v10_option_ev"), "REGLA",
                             "sensitivity only: EV_loss added as a 4th V1 truth (main truths stay STEP5_V7_V1_TRUTHS_V73)")
STEP5_V10_EV_PQ = Param("step5_v10_option_ev.parquet", "REGLA", "cache of EV_ev (rebuilt) and EV_loss per option")

# ---------------------------------------------------------------------------- step 3/5 v9: turn time of the passer
# Pre-registered in outputs/step5_gate.md v9.0 (FROZEN 22-10-2026). Code: scripts/step3v9_turn.py, scripts/step5_v9_turn.py
STEP3_V9_FORM = Param("per option a release delay delta >= 0; every player's arrival logistic runs on t + delta "
                      "(a_j = sigma(beta (t + delta - tau_j))), ball path and clock unchanged; physical P = E_delta "
                      "[P_phys(delta)] per destination row, before the factors and the option layer", "REGLA",
                      "model form of the turn delay inside the C7 competing-hazards physics (v9.0 1)")
STEP3_V9_T_DEF = Param("T(a) = time from the last pose frame in [possession frame_start, contact] with "
                       "|wrap(psi - phi_torso)| >= a to the contact frame; 0 if |theta| at contact >= a; a pass never at "
                       ">= a in its possession is not in state a", "REGLA",
                       "release latency given a torso offset a (v9.0 1); its distribution is LEARNED from pose")
STEP3_V9_A_STEP_DEG = Param(5.0, "NUMERIC", "angle grid step of T(a) (deg); check: 2.5 deg changes the LOMO CRPS and the "
                                            "pretest P by less than the reported MC/grid noise")
STEP3_V9_SPEED_BINS = Param((1, 2, 3), "REGLA", "candidate numbers of speed bins (training quantiles of the speed at the "
                                               "crossing); 1 = angle only; chosen by LOMO CRPS (LEARNED)")
STEP3_V9_Q_NODES = Param(28, "NUMERIC", "delay quadrature nodes per option (mid-quantiles). Pretest on match 1874553 "
                                          "(physics P_row): (M,Q)=(64,7) vs (256,14) mean |dP| 0.0074; (256,14) vs "
                                          "(1024,28) mean 0.0036, max 0.039 (~5% of the row-level turn effect) -> "
                                          "(1024, 28) by the fix-if-fixable rule (owner rule); (256, 14) = pretest setting")
STEP3_V9_M_DRAWS = Param(1024, "NUMERIC", "orientation draws per pass from the MIX predictive (see STEP3_V9_Q_NODES)")
STEP3_V9_SEED = Param(20261022, "NUMERIC", "seed of the orientation draws and the bootstraps. Orientation draws "
                                           "(30-11-2026): one generator per option, numpy default_rng with entropy "
                                           "[STEP3_V9_SEED, match_id, crc32(event_id as UTF-8), player_id] "
                                           "(step3v9_turn.option_seed), so an option's delay nodes are the same "
                                           "alone, in its match, in a full run and in API Mode 2; before, one "
                                           "sequential stream over all options of the run")
STEP3_V9_BOOT_B = Param(2000, "NUMERIC", "match / pass bootstrap replicates (v9 criteria 1, 2, 4)")
STEP3_V9_NO_ORIENT = Param("delay 0 (= C7) where the passer's facing or spread is NaN or the option has no x, y; "
                           "count reported", "REGLA", "fallback (v9.0 1)")
STEP3_V9_LAYER = Param("main: inner block (theta_C + option layer) refitted in-fold at the frozen C7 fold physics, as v8; "
                       "sens: the C7 recorded theta, not refitted", "REGLA", "v9.0 2 criterion 1")
STEP3_V9_SENS = Param(("press", "point", "no_refit"), "REGLA",
                      "sensitivities: press = T learned only on passes with nearest-opponent distance at contact <= "
                      "its training median; point = point facing, no spread; no_refit = STEP3_V9_LAYER sens")
LEAK_MATCHES = Param(ORIENT_POSE_MATCHES.value, "REGLA",
                     "matches of the leak sensitivity (pipeline/step3v9_leak.py): the two pose matches of the "
                     "16-11-2026 measurement (football/leak_measure_2026-11-16), kept so the stage reproduces it; the "
                     "lag variants need tracking only (stage p: 4.4 min for both on a clone of the 11-19 run)")
LEAK_LAGS = Param((2, 4, 6), "REGLA",
                  "frames between the state and the contact in the lag variants: SkillCorner's tracking is smoothed "
                  "non-causally over about +-300-400 ms (3-4 frames), so 4 covers the half-window and 2 / 6 bracket it "
                  "(16-11-2026 measurement: lag 4 excess dP +0.0037 [+0.0026; +0.0050], corr(D, D_lag4) 0.991)")
LEAK_REPRO_ATOL = Param(1e-9, "NUMERIC",
                        "the current-state rebuild of step3v9_leak.py must reproduce step1c_players x, y, vx, vy within "
                        "this (16-11-2026: 2.8e-13, float rounding); raises otherwise")
STEP5_V9_MIN_K = Param(3, "REGLA", "min options in the set for a within-pass Spearman(EV, p) (same as STEP5_V10_MIN_K)")
STEP5_V9_P_COL = Param("p_turn", "REGLA", "step 5 v9 option P = OOF C7 with turn delay (scripts/step3v9_turn.py)")
STEP5_V9_WORLD_SENS = Param("truths and agents' risk axis rebuilt with p_turn (EV_ev, EV_zone, EV_alt with p_turn)",
                            "REGLA", "sensitivity world of criterion 3; main world = v7.3 truths unchanged")

# ============================================================================================ step 5 v11 (does risk pay?)
# Pre-registration: outputs/step5_gate.md v11.0 (FROZEN 22-10-2026). Script: pipeline/step5_v11_riskpays.py.
STEP5_V11_TREAT = Param("T = 1 iff logit P_c < E_pi[logit P] over J_i (pi = D reference, renormalised)", "REGLA",
                        "risky-vs-safe arm anchored on D's own reference (v11.0 1); sens STEP5_V11_TREAT_SENS")
STEP5_V11_TREAT_SENS = Param(("pi1_mean", "continuous_r"), "REGLA",
                             "sensitivities: threshold E_pi'[logit P]; continuous r = E_pi[ell] - ell_c (method B)")
STEP5_V11_PROPENSITY = Param("pi1", "REGLA",
                             "behaviour model = O1 pi' (clogit on log pi, logit P; OOF by match fold; coefs LEARNED); "
                             "sens: pi. Check: OOF log-lik = STEP5_V7_DIAG_O1_oof_ll (v7.4) to STEP5_V11_REPRO_TOL")
STEP5_V11_REPRO_TOL = Param(1e-6, "NUMERIC", "tolerance of the pi' reproduction check against v7.4")
STEP5_V11_OUTCOMES = Param((("main", "sc_next", "EV_ev"), ("sens1", "real_ev", "EV_ev"),
                            ("sens2", "yW30_next", "EV_alt_sens"), ("sens3", "yW5_next", "EV_alt"),
                            ("desc_goals", "gW30_next", None), ("mech_loss", "loss_next", "one_minus_P")), "REGLA",
                           "(role, Y, model EV counterpart); next state = step3v5_next_possession n1, sign +1 same team; "
                           "W = 30 s is STEP4_ALT_W_SENS (REGLA), W = 5 s learned in ALT.2 (v11.0 2)")
STEP5_V11_PLACEBO = Param("sc_pre", "REGLA", "placebo Y_pre = SkillCorner net EPV at the passer's own possession start "
                                             "(step 4 real state of the pass event); model counterpart 0 (v11.0 4)")
STEP5_V11_TRIM = Param("crump2009", "LEARNED", "optimal overlap trimming e in [alpha, 1 - alpha], alpha LEARNED from e "
                                               "(Crump, Hotz, Imbens, Mitnik 2009); sens: none, overlap weights")
STEP5_V11_WEIGHT_SENS = Param(("none", "overlap"), "REGLA",
                              "trimming sensitivities: no trimming; overlap weights T(1-e) / (1-T)e (Li et al. 2018)")
STEP5_V11_METHOD_B = Param("OLS u = a + c r + gamma'S, S = STEP5_V2_SITUATION + Y_pre; delta_B = c (mean r|T=1 - "
                           "mean r|T=0)", "REGLA", "covariate-adjusted calibration regression (v11.0 3, method B)")
STEP5_V11_POWER = Param(0.80, "REGLA", "power of MDE = (z_{1-(1-CL)/2} + z_power) SE_boot(delta); powered iff "
                                       "MDE <= |tau_model|; sens 0.90")
STEP5_V11_POWER_SENS = Param(0.90, "REGLA", "sensitivity of STEP5_V11_POWER")
STEP5_V11_SYNTH_K = Param(-1.0, "NUMERIC", "plumbing check only: synthetic Y = EV_c + k sd(EV_c) r_std must give delta < 0 "
                                           "(sign test of the code, not a criterion)")
STEP5_V11_N_ANIM = Param(4, "REGLA", "illustrative passes per arm (largest |u|), seed STEP5_V7_SEED (review rule)")
STEP5_V11_DECISION = Param("moot: tau_model CI incl 0; H_inflat: delta CI hi < 0; H_real: delta CI incl 0 and tau_real "
                           "CI lo > 0 and powered; H_extra: delta CI lo > 0; else inconclusive; placebo rule first",
                           "REGLA", "v11.0 6 (no margins)")
# v11.1 amendment (22-10-2026, before any full v11 run): shots co-principal, combined verdict
STEP5_V11_COPRIMARY = Param((("EPV", ("main",)), ("shots", ("sens2", "sens3"))), "REGLA",
                            "components of the combined verdict: EPV = main (sc_next vs EV_ev); shots = xG-weighted "
                            "shots for - against in the ALT windows W = 30 s (vs EV_alt_sens) and W = 5 s (vs EV_alt); "
                            "the two windows are combined by intersection-union (both must give the same category)")
STEP5_V11_SHOTS_FREE = Param((("shots30_free", "yW30_next", None), ("shots5_free", "yW5_next", None)), "REGLA",
                             "value-model-free shots check: Hajek IPW arm difference of y_W (outcome model 0); "
                             "reported, not a criterion (v11.1 3)")
STEP5_V11_COMBINED_RULE = Param("moot: EPV tau_model CI incl 0; H_inflat: >= 1 component REJECT_DOWN and no "
                                "contrary evidence (REJECT_UP anywhere, or EPV REJECT_DOWN against powered shots "
                                "SUPPORT); H_real: EPV delta CI incl 0 and EPV tau_real CI lo > 0 and shots SUPPORT "
                                "(both windows: delta CI incl 0, tau_real CI lo > 0, MDE80 <= |tau_model_alt|); "
                                "H_extra: shots REJECT_UP and EPV not REJECT_DOWN; else NO_CONCLOENT with reason",
                                "REGLA", "v11.1 4 (no margins; EPV alone cannot confirm H_real or H_extra)")

# ---------------------------------------------------------------------------------------- player profiles (22-10-2026)
# Final decision score frozen by the owner (22-10-2026): D with the turn-delay P (v9, "Dturn"); O5 = risk-neutral
# sensitivity; risk appetite shown beside it. Inputs: scripts/profile_inputs_v9.py; profiles: scripts/build_profiles.py.
STEP5_PROFILE_SCORE_COL = Param("Dturn", "REGLA", "owner decision 22-10-2026: per-pass D_ev of step5v9_pass_outputs "
                                                  "(turn-delay P); sens O5turn (O5 recomputed on the v9 world), Dv5")
STEP5_PROFILE_SIM_REPS = Param(2000, "NUMERIC", "Monte Carlo replicates per m in the CI coverage simulation "
                                                "(MC se of a 0.95 coverage ~ 0.005)")
STEP5_PROFILE_SIM_B = Param(500, "NUMERIC", "bootstrap resamples inside each simulated replicate (coverage check only)")
STEP5_PROFILE_MIN_COVERAGE = Param(0.90, "REGLA", "a player is profiled only if a player with his number of matches gets "
                                                  "simulated CI coverage >= this floor (nominal STEP5_CI_LEVEL); "
                                                  "STEP5_PROFILE_MIN_MATCHES is LEARNED from it; sens 0.85, 0.925")
STEP5_PROFILE_MIN_COVERAGE_SENS = Param((0.85, 0.925), "REGLA", "sensitivity of STEP5_PROFILE_MIN_COVERAGE")
STEP5_PROFILE_CI_FORM = Param("t_cluster", "LEARNED",
                              "CI of a player mean: cluster-robust (CR1, match clusters) linearised ratio SE with t_{m-1} "
                              "quantiles. Chosen by scripts/profile_inputs_v9.py --stage sim among {match-bootstrap "
                              "percentile, BCa, t_cluster} as the form with the smallest player-weighted |coverage - "
                              "STEP5_CI_LEVEL| (0.002 vs 0.27 percentile, 0.28 BCa; outputs/profile_ci_coverage_sim.csv). "
                              "Percentile kept as sensitivity (--ci-form percentile)")
STEP5_PROFILE_MIN_MATCHES = Param(2, "LEARNED", "smallest m with simulated t_cluster coverage >= STEP5_PROFILE_MIN_COVERAGE "
                                                "(0.950 at m = 2; same m for the 0.85 / 0.925 floors); m = 1 has no "
                                                "between-match variance, so no CI (outputs/profile_ci_coverage_sim.csv)")
STEP5_PROFILE_RANK_FORM = Param("independent t draws", "REGLA",
                                "percentile-rank interval: STEP5_BOOT_B joint draws theta_k + se_k T_{m_k-1}, players "
                                "independent, rank among eligible players; consistent with the t_cluster mean CI "
                                "(ignores the correlation of team-mates who share matches); the point is the median of the same "
                                "simulated rank distribution, so it lies inside its interval (league-table convention, "
                                "Goldstein & Spiegelhalter 1996, JRSS-A 159(3):385-443; Marshall & Spiegelhalter 1998, "
                                "BMJ 316:1701)")

# ---- README figures (pipeline/readme_figures.py); display only, no effect on any result ----
README_FIG1_SEED = Param(20261022, "TABLE_ONLY",
                         "seed of the uniform draw of the FIGURE_1 case among the eligible passes (rule fixed before "
                         "looking at any case: best option by EV with turn time != best option by EV without it, "
                         "passer orientation available); the value is the freeze date. SUPERSEDED 22-10-2026 by "
                         "README_FIG1_METRIC (reason: explainability; the draw gave a near tie, EV 0.0330 vs 0.0324); "
                         "still drawn and kept as the 'superseded_random_draw' row of fig1_case_selection.csv")
# FIGURE_1 rule v2 (22-10-2026), written before any case was ranked. Universe and eligibility unchanged (finite D_ev,
# best option by EV with turn time != best option by EV without it, finite passer orientation face_n).
README_FIG1_METRIC = Param("EV_turn(best_turn) - EV_turn(best_noturn)", "REGLA",
                           "rank eligible passes by the turn-time regret: the EV (headline formula, P with turn time) "
                           "lost by following the option that is best WITHOUT turn time. >= 0, = 0 at a tie, so a "
                           "near tie ranks last. Chosen over 'EV_noturn(best_noturn) - EV_turn(best_noturn)' (drop of "
                           "the old best's own EV), which can be large while the new best is still almost tied. "
                           "Ties: larger P drop of best_noturn (p_step3_v5 - p_turn), then (match_id, event_id) "
                           "ascending. FIGURE_1 = rank 1 unless the owner picks another after viewing the GIFs")
README_FIG1_N_CANDIDATES = Param(5, "REGLA", "top-k of README_FIG1_METRIC rendered to outputs/figures/fig1_candidates/ "
                                 "for owner review (review_with_animations)")
README_FIG1_EXCLUDE = Param([(2006363, "8_224"), (1959846, "8_38")], "REGLA",
                            "passes with a known ball-track fault (PLYU, 4UJ4: step5_gate.md v7.7 §3) removed from the "
                            "ranking. No per-pass fault indicator exists in outputs/cache (the 89-pass count of §3 was "
                            "a scratch count), so other faulty passes are not filtered: the GIF review covers them")
README_GIF_FPS = Param(5, "TABLE_ONLY", "GIF playback rate of the FIGURE_1 clip (tracking is 10 fps -> half speed)")
README_PROFILE_IDS = Param((133498, 9520), "REGLA",
                           "frozen 27-10-2026 (was readme_figures.PROFILE_IDS): PLAYER_A, PLAYER_B of FIGURE_2 = the "
                           "most-passing eligible player of two teams (docs/profile_spec.md); PLAYER_A's card is also "
                           "copied to outputs/figures/profile_<id>.png")
README_FIG1_CASE = Param((2013725, "8_380"), "REGLA",
                         "the FIGURE_1 case the README caption and the video describe: an illustrative example chosen "
                         "by the authors by hand (01-12-2026) among the top README_FIG1_N_CANDIDATES candidates of rule "
                         "v6 (rank 4; docs/notes/fig1_selection_rule.md) on the final run tpydm_run_final2. The "
                         "evidence is the aggregate results; this pass only illustrates. readme_figures --stage select "
                         "writes it to fig1_case_choice.csv when it is among the candidates, else rank 1 with a warning. "
                         "History: rule v3 froze 1899585 8_414 (v1.0 rank 1 of the turn-time regret), re-frozen 29-11 "
                         "to 1899585 8_106; rule v4 showed that no priority changes its best option, so rule v5 selected "
                         "by the coach output (rank 1: 1996435 8_337); rule v6 (01-12-2026) makes the candidates")
README_FIG1_CASE_LABEL = Param("illustrative example chosen by the authors", "TABLE_ONLY",
                               "selected_by of fig1_case_choice.csv and the FIGURE_1 title note for README_FIG1_CASE")
README_FIG1_CASE_TITLE = Param("illustrative example chosen by the author", "TABLE_ONLY",
                                "title note of Figure 1 when the README case is shown")
README_FIG1_NOISE_SCALE = Param(0.00876271, "LEARNED",
                                "rule v3 only (superseded by rule v5; kept for tools/fig1_regret_noise.py): SD of "
                                "the change of the turn-time regret between two runs = SCALE * m ** POWER (one "
                                "run's deviation: that / sqrt(2)); scale = root mean square of d / m ** POWER over the "
                                "1 684 passes with a regret > 0 in the v1.0 run (football/football-project/outputs, "
                                "22-10-2026) or the 11-19 run, each run with its own bests (d = change, m = mean "
                                "regret); tools/fig1_regret_noise.py. Check: standardised changes rms 1.000, 6.2 % "
                                "beyond +-1.96. Sensitivity: the 1 135 pairs with the same two bests give 0.0147 * "
                                "m ** 0.540, smaller at the top (0.0019 vs 0.0022 at m = 0.022)")
README_FIG1_NOISE_POWER = Param(0.36684, "LEARNED",
                                "exponent of README_FIG1_NOISE_SCALE: OLS slope of log|d| on log m, same passes (the SD "
                                "grows less than proportionally with the regret)")
README_FIG1_WEAK_TOP_Q = Param(0.95, "REGLA",
                              "FIGURE_1 rule v6: the weak passes the weak-zone cut points are learned from are those "
                              "with Delta = our P - xPass at or above this quantile, i.e. the top ventile of the 01-12 P "
                              "checks (football/model_checks_2026-12-01, c_amend_delta_ventiles.csv), where our P runs "
                              "furthest above xPass and real completion lies between the two")
README_FIG1_WEAK_LENGTH_M = Param(12.1401, "REGLA",
                                  "FIGURE_1 rule v6 weak zone: an option is in it when its pass length (reception "
                                  "point minus ball) is at most this and its def_dist_at_reception_cv at most "
                                  "README_FIG1_WEAK_DEF_DIST_M. Learned once by tools/fig1_weak_zone.py: one-sided "
                                  "Kolmogorov-Smirnov point argmax_x F_weak(x) - F_all(x) of the chosen option's length "
                                  "(weak = README_FIG1_WEAK_TOP_Q passes, all = the 14 730 passes with xPass; gap 0.219; "
                                  "median weak 10.4 m vs all 14.3 m). Check on all 15 572 real passes, chosen option in "
                                  "the zone (n 4 558): observed 0.835, ours 0.839, observed - ours -0.004 [-0.016; "
                                  "+0.006], so the zone alone is not where ours runs high on average; it holds 55 % of "
                                  "the weak passes and 29 % of all, and the exclusion is a precaution "
                                  "(docs/notes/fig1_selection_rule.md, rule v6)")
README_FIG1_WEAK_DEF_DIST_M = Param(7.3460, "REGLA",
                                    "FIGURE_1 rule v6 weak zone: the nearest-defender distance at reception "
                                    "(def_dist_at_reception_cv, m) bound; same rule and tool as README_FIG1_WEAK_LENGTH_M "
                                    "(gap 0.303; median weak 4.3 m vs all 6.9 m)")
README_FIG1_SIZE = Param((12.0, 7.7), "TABLE_ONLY", "FIGURE_1 size in inches (display only)")
README_FIG1_PRESETS = Param(("typical", "progress", "free_receiver"), "TABLE_ONLY",
                            "priority presets whose best option and EV cost FIGURE_1 shows next to the best by EV "
                            "(display rule v4, docs/notes/fig1_selection_rule.md)")

# ============================================================================================ data download (data/download.py)
DATA_OPENDATA_URL = Param("https://github.com/SkillCorner/opendata.git", "GEOMETRY", "SkillCorner open data repository")
DATA_OPENDATA_COMMIT = Param("4340d274572876239c154c90bc507a9b3250a656", "GEOMETRY",
                             "the opendata version every result was computed on ('Refresh four matches to dynamic events "
                             "v3'; docs/data_inventory.md)")
DATA_LFS_POINTER = Param("version https://git-lfs", "GEOMETRY", "first bytes of a Git LFS pointer file (data not pulled)")
DATA_OPENDATA_MEDIA_URL = Param("https://media.githubusercontent.com/media/SkillCorner/opendata/{commit}/{path}", "GEOMETRY",
                                "GitHub download URL of one Git LFS file of the opendata repository at a commit; used "
                                "when git-lfs is not installed (size and SHA-256 checked against the pointer file)")
DATA_POSE_URL = Param("https://huggingface.co/datasets/SkillCorner/opendata-bodypose/resolve/{revision}/raw/{name}",
                      "GEOMETRY", "Hugging Face download URL of one pose file")
DATA_POSE_REVISION = Param("a62e1ec1e3b82952042a7f7fa9dafd77c0e0822a", "GEOMETRY",
                           "SkillCorner/opendata-bodypose revision used for every pose result")
DATA_POSE_FILES = Param({"1925299.jsonl.zip": (623408231, "0415665098d594fb5681815000f7a6312037788a3237910a9f41bb8de5c336a0"),
                         "1996435.jsonl.zip": (644327811, "64bcab2be9776172d062521d9a97e0e6f391fc9cacb331f9e42a6fe88cf8434b")},
                        "GEOMETRY", "pose files: (size in bytes, SHA-256) of the files the results were computed on; "
                                    "both equal the Hugging Face X-Linked-Size / X-Linked-ETag at the revision (checked 26-10-2026)")
DATA_DOWNLOAD_CHUNK = Param(1 << 20, "NUMERIC", "bytes per read while downloading and hashing")
DATA_DOWNLOAD_TIMEOUT_S = Param(60, "NUMERIC", "socket timeout (s) of every pose download request")
DATA_DOWNLOAD_RETRIES = Param(5, "NUMERIC", "attempts per pose file; each retry resumes the .part file with an HTTP Range request")
DATA_DOWNLOAD_BACKOFF_S = Param(5, "NUMERIC", "wait (s) before retry k is k times this")

# ============================================================================================ fast mode (run_all.py --fast)
# Proves that the chain runs end to end in a clean environment. Nothing computed in fast mode is a result.
FAST_ENV = Param("AC_FAST", "NUMERIC", "environment variable that run_all.py --fast sets to '1' in every stage; "
                                       "activates FAST_OVERRIDES in this module")
FAST_MATCHES = Param((1874553, 1886347, 1925299, 1996435), "NUMERIC",
                     "fast-mode match subset: the two matches with body pose (= ORIENT_POSE_MATCHES), so the pose "
                     "stage runs too, plus the two lowest match ids: step 4's inner CV by match needs >= 2 training "
                     "matches per outer fold; run_all.py --fast points OPENDATA_DIR at a matches.json holding only these")
FAST_OUTPUT_SUBDIR = Param("fast", "NUMERIC", "fast mode writes to outputs/<this>/ (cache in outputs/<this>/cache) "
                                              "through OUTPUT_DIR, never to the real outputs/cache")
FAST_SKIP_COMMANDS = Param(("pipeline/step5_v8_perception.py --stage anim", "pipeline/make_video.py"), "NUMERIC",
                           "run_all.py commands (labels) not run in fast mode: the v8 GIF and the video need ffmpeg "
                           "and are presentation only (they read OUTPUT_DIR, so fast mode would not overwrite the "
                           "tracked figures); the v8 per-pass head-scan table (--stage stats) runs, because "
                           "evaluate_pass reads it (API_PERCEPTION_FILE)")
FAST_OVERRIDES = Param(dict(V2_N_FOLDS=3, V2_BOOT_B=2, V2_MAXITER_FULL=20, V2_MAXITER_FOLD=10, V3_MAXITER_FULL=20,
                            V3_MAXITER_FOLD=10, V3_BOOT_B=2, V3_BOOT_MAXITER=5, V3_MU_BOOT_B=2, V4_MAXITER_FULL=20,
                            V4_MAXITER_FOLD=10, V4_MAXITER_ITER=10, V6_INNER_MAXITER=50, V6_BOOT_B=20,
                            V8_SURF_BOOT_B=20, STEP4_HGB_MAX_ITER=50, STEP4_MOTION_HGB_MAX_ITER=50, STEP4_MOTION_ES_PATIENCE=10,
                            STEP4_BOOT_B=20,
                            STEP5_BOOT_B=20,
                            STEP5_V3_FEAS_MAXITER=200, ORIENT_HGB_MAXITER=50, ORIENT_BOOT_B=20,
                            ORIENT_SPREAD_MAXITER=300, STEP4_ALT_XG_MAXITER=200, STEP5_V7_REPS=10,
                            STEP3_V9_M_DRAWS=64, STEP3_V9_BOOT_B=20, STEP5_PROFILE_SIM_REPS=20,
                            STEP5_PROFILE_SIM_B=20, README_PROFILE_IDS=(26766, 287934)),
                       "NUMERIC", "values that replace these constants when FAST_ENV is '1': 3 folds (step 4's leave-one-fold-out inner CV needs >= 2 training folds), "
                                  "iteration caps and bootstrap / replicate counts cut so the chain runs in minutes; README_PROFILE_IDS = two "
                                  "players that have a profile card in the FAST_MATCHES subset (the real ones are not in it)")

RUN_ALL_PREFLIGHT_SHOWN = Param(20, "REGLA",
                                "run_all.py pre-flight: how many foreign files of a contaminated OUTPUT_DIR / CACHE_DIR are "
                                "listed before the exit message (the count is always printed); display only")
RUN_ALL_PREFLIGHT_IGNORED_NAMES = Param(("logs", ".DS_Store", ".gitkeep"), "NUMERIC",
                                        "run_all.py pre-flight: directory and file names never counted as foreign: run logs "
                                        "the user redirects into OUTPUT_DIR, the Finder's folder metadata and the empty "
                                        "placeholder of a copied outputs/ folder")
RUN_ALL_MTIME_TOLERANCE_S = Param(2.0, "NUMERIC",
                                  "run_all.py pre-flight: a file counts as older than the oldest current stamp only when its "
                                  "modification time is more than this many seconds before the command's start (FAT / exFAT "
                                  "drives store modification times with 2 s resolution)")


def fast_mode() -> bool:
    return os.environ.get(FAST_ENV.value) == "1"


if fast_mode():
    for _name, _value in FAST_OVERRIDES.value.items():
        globals()[_name] = replace(globals()[_name], value=_value, why=globals()[_name].why + " [fast-mode override]")

# ============================================================================================ v1.0 comparison (tools/compare_v1.py)
COMPARE_V1_REF_DIR = Param("football/football-project/outputs", "TABLE_ONLY", "v1.0 reference outputs (read-only)")
COMPARE_V1_PROFILE_RTOL = Param(3e-11, "NUMERIC", "max |difference| / max |value| per column of the profile tables on the same inputs: the "
                                                  "measured drift across numpy 2.2.6 -> 2.4.6 (run_all.py docstring)")
COMPARE_V1_RAW_ATOL = Param(1e-3, "NUMERIC", "absolute tolerance of p, p_turn, EV and D in a from-raw run (STEP 0.3 "
                                             "Level 2): v1.0 ran on Windows and the step 3 fits end unconverged")
COMPARE_V1_NN_ATOL = Param(1e-12, "NUMERIC", "b4b_nnq (1-NN distance ratio, sklearn): measured 2.1e-14 between the v1.0 "
                                             "Windows run and macOS on the same inputs; b4b_supported identical")
COMPARE_V1_FIT_ATOL = Param(1e-9, "NUMERIC", "P_exec (step5_feasibility --stage v5 logistic fits) and the EVs built on it: "
                                             "measured 4.4e-10 between v1.0 (Windows) and macOS / numpy 2.4.6 / scipy "
                                             "1.17.1 with the v1.0 code and the v1.0 input file; downstream exact checks "
                                             "start from the v1.0 step5v5 / v5v6 final files")

# ============================================================================================ public API (analytics_cup.evaluate)
# evaluate_pass / evaluate_possession read the frozen chain's cached outputs (no refit). Every file and column choice
# follows the frozen headline (STEP5_PROFILE_SCORE_COL = Dturn: D_ev of the v9 world, P with turn time).
API_PASS_FILE = Param("step5v9_pass_outputs", "REGLA", "per-pass D, EV of the chosen and of the typical option and the "
                                                       "support verdict of the headline (v9 world)")
API_OPTION_FILE = Param("step5v9_option_outputs", "REGLA", "per-option EV, pi (typical-player choice probability: pi' when "
                                                           "PI_CTX), option set and viability of the headline (v9 world)")
API_VALUE_FILE = Param("step5v9_final_option_values", "REGLA", "per-option P with turn time (p_step3 = p_turn), P without "
                                                               "turn time (p_step3_v5), f, V_success, V_loss_dest, V_feas")
API_DEST_FILE = Param("step4_hyp3_options", "REGLA", "hypothetical reception point (dest_x_v2, dest_y_v2) of the success "
                                                     "states V_success is evaluated in; its row order is opt_row")
API_STATE_GLOB = Param("step4_v3_states_succ_iii_f*.parquet", "REGLA",
                       "success states per outer fold (opt_row, nn_def_d): nn_def_d = distance from the reception point to "
                       "the nearest defender once every player is advanced to the ball's arrival (step 4 v3 states)")
API_TURN_FILE = Param("step3v9_nodes.npz", "REGLA", "turn-delay quadrature nodes per option (mid-quantiles of the release "
                                                    "delay, s); the API reports their mean = expected delay")
API_TURN_VARIANT = Param("main", "REGLA", "nodes variant of the headline P (STEP3_V9_SENS sensitivities: point, press)")
API_PERCEPTION_FILE = Param("step5_v8_perpass.csv", "REGLA", "per-pass head-scan flags of the pose matches at the main v8 "
                                                             "configuration (STEP5_V8_FOV_DEG, STEP5_V8_SCAN_T_S, "
                                                             "STEP5_V8_HEAD_COVERAGE); missing for the other matches")
API_PLAYERS_FILE = Param("step1c_players", "REGLA", "every player at the decision frame, attacking frame (plot only)")
API_EV_VARIANT = Param("ev", "REGLA", "headline EV variant of the pass and option files (STEP5_FINAL_VARIANTS main, gate "
                                      "v12.0 section 1)")
API_POSSESSION_RULE = Param("a possession is a maximal run of player_possession events (dynamic events, `index` order) "
                            "of one team in one period, broken before any event with a game interruption before it "
                            "(game_interruption_before not empty); numbered from 1 per match", "REGLA",
                            "SkillCorner's first/last_player_possession_in_team_possession flags enclose possession losses "
                            "(match 1874553: one flagged possession of team 866 holds three possession_loss ends)")
API_GOAL_FILE = Param("step4_states_meta", "REGLA",
                      "half_len per match (half the pitch length of the match json, written by step4_value --stage "
                      "all) = goal_x, the x of the opponent goal centre in the attacking frame (the goal of d_goal)")
API_LOG_PI_TERM = Param("log_pi", "REGLA",
                        "reserved priority term: log pi', the log of the typical-player choice probability (the pi "
                        "column of the option table, the reference D is scored against: PI_CTX), unscaled, in nats. A "
                        "priority set that holds it is a choice model: utility = w log pi' + sum_d w_d dim_d / s_d "
                        "(s_d = API_PRIORITY_SCALE, also for ev), so its best option is the mode of pi' ^ w "
                        "exp(sum_d w_d z_d), an exponential tilt of the normal passer's choice; priority_score is that "
                        "utility (nats), not EPV. Without it, priority_score = s_ev sum_d w_d dim_d / s_d (EPV). Only "
                        "the descriptive preset 'typical' and custom weight sets use it; the coach presets "
                        "(API_COACH_PRESETS, API_COACH_OBJECTIVES) never do")
API_PRIORITY_PRESETS = Param({"ev": {"ev": 1.0}, "typical": {"log_pi": 1.0}}, "REGLA",
                             "named weight sets for the priorities argument of evaluate_*; any dimension with values "
                             "(VALUE or PREFERENCE, analytics_cup.dimensions) and the term API_LOG_PI_TERM may carry "
                             "weight, per API_PRIORITY_SCALE. 'ev' (default) ranks options by EV alone. 'typical' "
                             "(owner's decision 01-12-2026) = the NORMAL PLAYER, descriptive: the pass an average passer "
                             "would most likely make in this situation, argmax of pi', the out-of-fold choice model D "
                             "uses (PI_CTX_COL, renormalised over the option set), so 'typical' and D share one "
                             "reference player. It says what players do, not what a coach wants: the coach's idea is a "
                             "separate objective (API_COACH_PRESETS) and the two are never mixed. Until 01-12 'typical' "
                             "meant the pooled choice weights without log pi' (pipeline/typical_priorities.py, "
                             "API_POOLED_WEIGHTS_FILE); those weights are partial effects beyond log pi' in a joint "
                             "model, describe no passer on their own and are no longer a preset")
API_COACH_OBJECTIVES = Param({"expected_progression": "p_success * dim_progression",
                              "expected_space": "p_success * def_dist_at_reception_cv"}, "REGLA",
                             "reserved priority terms of the coach's idea, each an expected value in its own unit, "
                             "unscaled: expected_progression = P(success) x progression (m gained towards the opponent "
                             "goal; a failed pass gains 0 m; a backward option has negative progression and so a "
                             "negative product, kept as is: the argmax still ranks it, and among backward options it "
                             "prefers the one that gives up the least ground in expectation); expected_space = "
                             "P(success) x def_dist_at_reception_cv (m from the reception point to the nearest defender "
                             "with every player advanced at constant velocity, the distance pi' and receiver_pressure "
                             "use; a failed pass gives no space). P = p_success, P with the passer's turn time (the "
                             "headline P); f (p_executable) is not in it, the owner's definition 01-12-2026. Neither "
                             "holds EV: EV enters only as the guard of the feasible set (API_COACH_FEASIBLE) and as "
                             "ev_cost. A term is used alone (no other weight in "
                             "the set), so its best option is its argmax and priority_score is the term itself (its "
                             "unit, times the weight)")
API_COACH_FEASIBLE = Param("options whose ev >= ev of the normal player's option (argmax pi', preset typical) of the "
                           "same pass", "REGLA",
                           "feasible set of the coach presets (owner's decision 01-12-2026, after the unconstrained "
                           "version picked the goalkeeper in all 5 rule-v6 candidates): the coach's objective is "
                           "maximised only over options that give up no value compared with what a normal player would "
                           "do there. The normal player's option is always in the set, so it is never empty; a pass "
                           "without pi' has no normal player's option and no coach best. EV = the ev column the API "
                           "reports (API_EV_VARIANT). No hand-set weight and no forward / backward rule: the value of "
                           "what the receiver can do next is in V(s) and so in EV (continuation pretest 2, clean rerun, "
                           "football/continuation_pretest2_2026-11-28/rerun_clean: H1, the receiver's own option set "
                           "beyond V, NOT SUPPORTED, negligible at 1 SD of D; known exception H2a, V over-values "
                           "pressed receivers with no free option, README Limitations), so EV is the guard; a back "
                           "pass to the keeper usually fails it (low EV)")
API_COACH_EV_TOL = Param(1e-12, "NUMERIC",
                         "float tolerance of the API_COACH_FEASIBLE comparison: an option is feasible when ev >= ev of "
                         "the normal player's option - this. EVs are built by the same float64 formula from P, f and V "
                         "(|EV| <= 1, eps 2.2e-16), so two options equal in exact arithmetic differ by round-off far "
                         "below this, while real EV differences between options are >= 1e-6; the value of "
                         "API_MODE2_EXACT_ATOL for the same reason. Ties in the objective: the first option in table "
                         "order (is_group_max)")
API_COACH_PRESETS = Param({"progress": {"expected_progression": 1.0}, "free_receiver": {"expected_space": 1.0}},
                          "REGLA",
                          "coach presets (owner's decision 01-12-2026, final): each maximises its own objective in "
                          "expectation (API_COACH_OBJECTIVES) over the feasible set API_COACH_FEASIBLE (EV at least "
                          "the normal player's): progress = argmax P x progression (expected metres gained), "
                          "free_receiver = argmax P x space at reception (expected space, m): 'find the freest "
                          "teammate without losing value relative to a normal player'. No hand-set weight: one term "
                          "alone, so the scale and the weight do not change the argmax. The coach's idea is a target, independent of what a normal player "
                          "does (API_PRIORITY_PRESETS 'typical'); a pass follows it when the chosen option is its best "
                          "(follows_priority), and ev_cost = EV of the best by EV minus EV of the preset's best is "
                          "what the idea costs in EV. The two main scenarios of the blind analyst review "
                          "(football/blind_review_2026-11-29/GATE.md, Amendments 2 and 3). Superseded the same day: "
                          "z_ev + 1 z_d (EV dominated: in 4 of the 5 rule-v6 candidates the coach's best was the best "
                          "by EV, and free_receiver kept a receiver 0.43 m from a defender), then the objectives "
                          "without a feasible set (free_receiver picked the goalkeeper in all 5 candidates), and "
                          "before that log pi' plus the weight (API_DERIVED_PRESETS)")
API_PRIORITY_SCALE = Param("pooled within-option-set SD over every option set of the run", "REGLA",
                           "standardisation of the priorities: best option = argmax over the pass's option set "
                           "(is_option) of sum_d w_d dim_d / s_d, s_d = sqrt(sum over passes of sum_j (dim_dj - mean "
                           "over the set)^2 / sum over passes of (n_set - 1)), computed by the API from the run's "
                           "cached outputs (all its matches; 20 in a full run) and memoised until a file changes. Why "
                           "this scale: the argmax compares options within one set, so a per-pass shift (the pass's "
                           "position, a centring) cannot change it and only the within-set spread is the size of a "
                           "choice; it is the scale of the choice-dims pretest "
                           "(football/choice_dims_pretest_2026-11-28/GATE.md section 2), where a weight is the "
                           "conditional-logit coefficient per within-set SD, so pooled choice-model ratios "
                           "beta_d / beta_EV can be used as weights directly. priority_score = s_ev sum_d w_d dim_d / "
                           "s_d is in EPV (= ev for {'ev': 1}): w_d / w_ev = within-set SDs of EV one within-set SD "
                           "of d is worth. Not the SD over all options: that mixes the between-pass spread (EV and "
                           "progression vary mostly with where the ball is) into a scale used only within passes")
API_POOLED_WEIGHTS_FILE = Param("typical_priorities", "REGLA",
                                "stem of the outputs of pipeline/typical_priorities.py: <OUTPUT_DIR>/<stem>.csv (the "
                                "pooled choice weights of the passers with CIs: evidence that the PREFERENCE dimensions "
                                "explain choice beyond log pi'; every team the same, per-team weights failed the "
                                "pre-registered rule, football/team_weights_sim_2026-11-29/v2/GATE.md) and "
                                "<OUTPUT_DIR>/cache/<stem>.json (those weights and the run's within-set scales s_d, "
                                "which API Mode 2 reads from the model bundle). Not a priority preset since 01-12-2026 "
                                "(API_PRIORITY_PRESETS); the stem keeps its old name so the caches and bundles of "
                                "existing runs stay valid")
API_POOLED_DIMENSIONS = Param(("ev", "receiver_pressure", "progression"), "REGLA",
                              "dimensions of the pooled choice model of pipeline/typical_priorities.py (ev, the VALUE "
                              "one, and the two PREFERENCE dimensions with values); log pi' enters as a fourth, free "
                              "term. Choice model of the team-weights v2 study: conditional logit of the chosen option "
                              "over the option set (is_option), terms log pi' / s_logpi and dim_d / s_d, s_d = "
                              "API_PRIORITY_SCALE (s_logpi = its own pooled within-set SD over the usable passes), no "
                              "intercept; usable pass = chosen option in the set, set size >= 2, every term finite. "
                              "Weight w_d = beta_d / beta_ev; CI = match bootstrap (STEP5_BOOT_B, STEP5_SEED) at "
                              "STEP5_CI_LEVEL, percentile, the scales held at the run's values")
API_COACH_MODEL_FEATURES = Param({"p_success": "p_success",
                                  "space": "def_dist_at_reception_cv",
                                  "expected_progression": "p_success * dim_progression",
                                  "expected_space": "p_success * def_dist_at_reception_cv",
                                  "log_pi": "log pi"}, "REGLA",
                                 "features a coach model (analytics_cup.coach) may weigh besides every registered "
                                 "dimension with values (ev, receiver_pressure, progression): P(success) with turn time, "
                                 "the space at reception (m, the distance pi' and receiver_pressure use), the two coach "
                                 "objectives of API_COACH_OBJECTIVES and log pi' (the normal player's tendency, nats). "
                                 "Option columns the API already reports; nothing new is estimated")
API_COACH_MODEL_DEFAULT_FEATURES = Param(("ev", "p_success", "progression", "receiver_pressure"), "REGLA",
                                         "features of fit_coach_model when none are given: the value of the option "
                                         "(EV), its safety (P), the ground it gains and the pressure on the receiver, "
                                         "the four things the owner listed (04-12-2026); a coach's labels decide their "
                                         "weights. Space is left out by default because receiver_pressure is a "
                                         "transform of the same distance")
API_COACH_MODEL_GUARD = Param(False, "REGLA",
                              "default choice set of a coach model's recommendations: every option (is_option). "
                              "Owner's decision 04-12-2026: a coach's own model may value what EV does not see, so it "
                              "is not held to the normal player's EV by default; what it gives up is always reported "
                              "instead (ev_cost against the best by EV, ev_cost_vs_normal against the normal "
                              "player's option). guard=True restricts the pick to the coach presets' feasible set "
                              "API_COACH_FEASIBLE. The fit always learns over every option, so labels below the "
                              "normal player's EV are accepted. The presets keep their own feasible set")
API_COACH_MODEL_SCALE = Param("API_PRIORITY_SCALE of the table the model is built from", "REGLA",
                              "a coach model's weights are per pooled within-option-set SD of each feature, computed "
                              "over every option (is_option) of the table passed to fit_coach_model / "
                              "declare_coach_model (give the run's whole table), and stored in the model, so a model "
                              "scores any later table on the same scale; the reason of API_PRIORITY_SCALE")
API_COACH_FIT_PENALTY = Param("firth", "REGLA",
                              "estimator of fit_coach_model: conditional logit of the coach's pick over the choice set "
                              "(the pi' / pooled-weights model, pipeline/step5_v7_battery.clogit), with Firth's "
                              "Jeffreys-prior penalty 0.5 log det I(beta) (Firth 1993; for conditional logistic "
                              "regression Heinze & Puhr 2010). Why: a coach who labels by a consistent rule gives few, "
                              "often perfectly separable labels, where the maximum-likelihood weights go to infinity; "
                              "Firth's estimate stays finite, removes the O(1/n) bias and has no tuning constant; with "
                              "many labels it equals maximum likelihood (penalty='none' gives the unpenalised fit, "
                              "equal to the battery's clogit). Coverage of the resulting intervals is checked by "
                              "simulation (tools/coach_model_validation.py)")
API_COACH_SE = Param("cluster-robust (CR1) sandwich by match, t with (matches - 1) df", "REGLA",
                     "standard errors of a fitted coach model: H^-1 (sum over matches of the match score outer "
                     "product) H^-1 x G / (G - 1), H = Fisher information of the fit, G = matches with labels; "
                     "interval = weight +- t_{G-1} SE at STEP5_CI_LEVEL, the form STEP5_PROFILE_CI_FORM learned for "
                     "match-clustered means. Passes of one match share the game state, so they are not independent "
                     "labels. Missing with labels from one match (no between-match spread to estimate)")
API_COACH_STABILITY = Param(0.9, "REGLA",
                            "when a coach model's labels are enough (check_labels, fit_coach_model's warning, "
                            "labels_needed): label sets of the same size simulated from the model (the fitted one after "
                            "a fit) and refitted must recommend the model's own option on at least this share of "
                            "held-out passes (those of the other matches when there are any), i.e. a new label set "
                            "would change at most 1 recommendation in 10. How 0.9 was set: chosen to reproduce, on the "
                            "validation coaches (tools/coach_model_validation.py, final run, labels over every match), "
                            "the label counts of the earlier rule (every non-zero weight's interval excludes 0 in 80 % "
                            "of fits): the refit agreement first reaches 0.9 at 50 labels for 'decisive' (0.913) and "
                            "200 for 'progress_minded' (0.915; 0.877 at 100), where that rule gave 50 and 200. It is a "
                            "calibration to the former rule, not derived from first principles. A target from the "
                            "coach's own reproducibility (agreement at least as high as his own noisy pick's) was tried "
                            "first and never warned, not even at 8 labels, so it was dropped. Sensitivity (validation "
                            "CSV): at 0.85 the counts halve (100 and 25), at 0.95 they quadruple (800 and 200). The "
                            "test is on the recommendations, not on each weight: a "
                            "weight near 0 (a feature the coach ignores) barely moves the pick, while an interval "
                            "excluding 0 for it needs unbounded labels, so the former rule warned every coach. Short "
                            "only when the upper STEP5_CI_LEVEL bound of the simulated agreement is below the target "
                            "(Monte Carlo error alone does not warn); per-weight interval half-widths stay in "
                            "CoachModel.summary(). check_labels simulates the real labels' match structure (same "
                            "matches, same counts per match) and reports the agreement on the same and on other "
                            "matches; but the simulated coach has the same weights in every match, so the structure "
                            "barely moves the agreement (validation, labels from 4 matches: same and other matches "
                            "within 0.002, labels needed 200 and 50 as from 20 matches, where the earlier per-weight "
                            "rule asked 400 and 200). Between-match variation of the coach himself is only seen by the "
                            "weights' match-clustered intervals; labels from one match are not checked "
                            "(NOT_IDENTIFIABLE)")
API_COACH_CHECK_REPS = Param(100, "NUMERIC",
                             "simulated label sets per size in check_labels (Monte Carlo SE of the mean agreement "
                             "below 0.02; fewer than API_COACH_SIM_REPS because it runs after every fit)")
API_COACH_SIM_SIZES = Param((25, 50, 100, 200, 400, 800, 1600), "NUMERIC",
                            "label counts of label_power by default (doubling grid; labels_needed reports the first "
                            "size of the grid that reaches API_COACH_STABILITY, so its resolution is a factor 2)")
API_COACH_SIM_REPS = Param(200, "NUMERIC",
                           "simulated label sets per size in label_power (Monte Carlo SE of a coverage near 0.95 is "
                           "about 0.015, of a power near 0.8 about 0.028)")
API_COACH_MAX_HALVINGS = Param(5, "NUMERIC",
                               "step halvings of fit_coach_model's Fisher scoring while the (penalised) "
                               "log-likelihood decreases, then the step is taken anyway (logistf's maxhs = 5). Firth "
                               "scoring converges linearly and the last steps change the log-likelihood by round-off "
                               "only, where an unbounded line search would stall; convergence is judged on the step "
                               "(STEP5_V7_NEWTON_TOL), not on this")
API_COACH_MAXIT = Param(200, "NUMERIC",
                        "iterations of fit_coach_model's Fisher scoring before it raises: with Firth's penalty the "
                        "scoring converges linearly (28 iterations to STEP5_V7_NEWTON_TOL on 25 perfectly separated "
                        "labels in the tests, rate about 0.5 per iteration), so the battery's 50 Newton iterations "
                        "(STEP5_V7_NEWTON_MAXIT) are too few; non-converged fits are counted in label_power")
API_LABEL_MIN_LEAD_S = Param(1.0, "REGLA",
                             "blind labelling (analytics_cup.labelling): the clip starts at the passer's reception "
                             "(frame_start of the player possession) or this many seconds before the release, whichever "
                             "is earlier, so a first-time pass still shows the ball arriving")
API_LABEL_FREEZE_S = Param(3.0, "REGLA",
                           "blind labelling: seconds the clip holds the release frame at its end (the coach picks on "
                           "it; the PNG is that frame). Nothing after the release is ever read or drawn")
API_LABEL_SEED = Param(20261204, "NUMERIC",
                       "seed of the shuffled order of the passes in export_blind_labelling, so the coach does not "
                       "label them in match order (one possession's passes in a row would anchor on each other)")
API_COACH_MODEL_FORMAT = Param(1, "NUMERIC", "format version of the JSON a CoachModel is saved to")
API_PLOT_STYLE = Param(dict(cmap="viridis", attacker="#0072B2", defender="#D55E00", chosen="#009E73", best="#E69F00",
                            pitch_line="#9a9a9a", figsize=(10.5, 7.4), marker_size=150, ring_alpha=0.6, zoom_pad_m=8.0,
                            label_offset_m=3.0),
                       "TABLE_ONLY", "plot_pass display: the palette of pipeline/step5_animate.COL and README FIGURE_1")
ANIM_FPS = Param(25, "REGLA", "animate_pass video frame rate (video standard); the 10 fps tracking is interpolated "
                              "linearly between frames, so the play runs at real speed")
ANIM_SECONDS_BEFORE = Param(4.0, "REGLA", "animate_pass: seconds of play shown before the decision frame (the blind "
                                          "review clips' lead-in), never before the start of the period")
ANIM_SECONDS_AFTER = Param(3.0, "REGLA", "animate_pass: seconds of play shown after the decision frame, enough for the "
                                         "ball to reach the receiver in most open-play passes (README FIGURE_1 case: "
                                         "1.9 s from decision to reception), never past the end of the period")
ANIM_PAUSE_S = Param(1.5, "REGLA", "animate_pass: pause on the decision frame before the coach view (or before the "
                                   "ball travels, without it)")
ANIM_OPTIONS_S = Param(4.0, "REGLA", "animate_pass coach view: seconds showing every option with P and EV before the "
                                     "first priority")
ANIM_PRIORITY_S = Param(3.5, "REGLA", "animate_pass coach view: seconds per priority (star move + caption)")
ANIM_STAR_MOVE_S = Param(0.8, "REGLA", "animate_pass coach view: seconds the star takes to move from the previous "
                                       "priority's best option to the next (smoothstep), inside ANIM_PRIORITY_S")
ANIM_HOLD_S = Param(1.5, "REGLA", "animate_pass: still frames at the end of the clip")
ANIM_TRAIL_S = Param(1.0, "REGLA", "animate_pass: length of the ball trail")
ANIM_GIF_FPS = Param(10, "REGLA", "animate_pass GIF frame rate (the tracking rate; the GIF is made from the MP4)")
ANIM_GIF_WIDTH_PX = Param(960, "REGLA", "animate_pass GIF width (half of 1080p: a README-sized file)")
ANIM_CRF = Param(18, "TABLE_ONLY", "animate_pass H.264 quality (x264 CRF; 18 = visually lossless for figures)")
ANIM_ROTATION_TOL_M = Param(0.5, "REGLA", "animate_pass: the median distance between the tracking at the decision frame "
                                          "turned to the attacking frame and the table's teammate positions must be "
                                          "below this, else the table and the tracking are not the same pass (the "
                                          "check of pipeline/step5_animate)")
ANIM_STYLE = Param(dict(width_px=1920, height_px=1080, dpi=100, marker_size=380, line_scale=1.6, font_header=26,
                        font_sub=18, font_number=11, font_table=19, font_legend=15, font_caption=30, font_note=18,
                        font_clock=20, font_label=15, highlight="#FFE8B0", detected_edge="#222222"),
                   "TABLE_ONLY", "animate_pass layout at 1080p: frame size, markers, line widths (times those of "
                                 "plot_pass) and font sizes in points; colours otherwise from API_PLOT_STYLE")
ANIM_PRIORITY_LABELS = Param({"ev": "highest EV", "typical": "normal player", "progress": "coach: progress",
                              "free_receiver": "coach: free receiver"}, "TABLE_ONLY",
                             "animate_pass caption name of each priority preset")
ANIM_PRIORITY_NOTES = Param({"ev": "the pass with the highest expected value",
                             "typical": "what an average passer would most likely do here (descriptive)",
                             "progress": "the coach's idea: most ground gained in expectation, without losing EV "
                                         "against the normal player",
                             "free_receiver": "the coach's idea: most space at reception in expectation, without "
                                              "losing EV against the normal player"},
                            "TABLE_ONLY", "animate_pass: one plain line under the caption per priority preset "
                                          "(API_PRIORITY_PRESETS, API_COACH_PRESETS)")
REVIEW_SECONDS_AFTER = Param(2.0, "REGLA", "review_pass: seconds of play shown after the release (decision) frame, "
                                            "enough for the ball to travel most of the way to the receiver (README "
                                            "FIGURE_1 case: 1.9 s from decision to reception), never past the end of "
                                            "the period")
REVIEW_MIN_SECONDS_BEFORE = Param(3.0, "REGLA", "review_pass: the clip starts at the passer's possession start, or this "
                                                "many seconds before the release if the possession is shorter, so the "
                                                "turn before the release is always visible (T(a) delays are of the "
                                                "order of a second)")
REVIEW_VIDEO_FPS = Param(5, "REGLA", "review_pass video frame rate: every video frame is one 10 fps tracking frame (no "
                                     "interpolation, so the frame number shown is exact) played at half real time, so "
                                     "the author can follow it against the broadcast")
REVIEW_HOLD_S = Param(1.5, "REGLA", "review_pass: seconds the clip stays on the release frame so the option table can "
                                    "be read")
REVIEW_PRIORITIES = Param(("typical", "progress", "free_receiver"), "REGLA",
                          "review_pass: the priorities whose best option is marked (normal player = N, coach progress "
                          "= K, coach free receiver = F); the chosen pass is always marked C")
REVIEW_ARROW_M = Param(3.0, "TABLE_ONLY", "review_pass: length (m) of the facing arrows drawn at the passer")
REVIEW_ORIENT_MODEL_FILE = Param("orient_model.pkl", "REGLA", "review_pass: the fitted orientation model (cache file), "
                                                              "applied per frame without refitting")
REVIEW_POSE_DIR = Param("pose_derived", "REGLA", "review_pass: folder under <outputs>/cache with the compact pose files "
                                                 "(pipeline/pose_extract.py), pose matches only")
REVIEW_POSE_FILE = Param("orient_gt_{match_id}.parquet", "REGLA", "review_pass: per-frame pose torso facing (torso_n, "
                                                                  "attacking frame) of a pose match")
REVIEW_ARRIVAL_FILE = Param("step3v7_option_psuccess", "REGLA", "review_pass: arrival times at the expected destination "
                                                                "of the receiver and of the best defender "
                                                                "(tau_receiver_full, tau_best_def_full, C7 physics)")
REVIEW_MODELS = Param(("all", "orient_pose", "flight_lofted", "flight_ground", "turn_long", "arrival_contested",
                       "normal_differs"), "REGLA",
                      "sample_review_cases by_model: all = every evaluated pass; orient_pose = passes of the pose "
                      "matches (orientation vs pose can be checked); flight_lofted / flight_ground = the chosen "
                      "option's trajectory class (ball-flight model); turn_long = chosen release delay at or above the "
                      "median of the run (turn model); arrival_contested = defender-minus-receiver arrival margin of "
                      "the chosen option at or below the median of the run (arrival model); normal_differs = the "
                      "chosen option is not the normal player's (argmax pi) pick")
REVIEW_STYLE = Param(dict(width_px=1760, height_px=984, dpi=100, marker_size=330, font_header=22, font_clock=24,
                          font_number=10, font_table=14, font_label=12, font_note=11, predicted="#111111",
                          pose="#CC79A7", ball_pred="#56B4E9", turn="#7B3294", release="#009E73", ball="#FFD400"),
                     "TABLE_ONLY", "review_pass layout and palette (colours otherwise from API_PLOT_STYLE)")
REVIEW_SAMPLE_COLUMNS = Param(("match_id", "pass_id", "period", "clock", "minute", "frame", "home_team", "away_team",
                               "date_utc", "team", "passer_number", "passer_name", "by_model"), "TABLE_ONLY",
                              "sample_review_cases: columns of the CSV the author uses to find the moment on the "
                              "broadcast (clock = match clock of the release frame, as on the broadcast)")
API_BUNDLE_DIR = Param("model_bundle", "REGLA", "folder under <OUTPUT_DIR>/cache that pipeline/model_bundle.py writes: "
                                                "everything API Mode 2 reads (docs/notes/api_mode2.md section 3)")
API_BUNDLE_CACHE_FILES = Param(("step3v8_v7slim.pkl", "step3v9_state{fold}.json", "step3v9_tmodel.pkl",
                                "orient_model.pkl", "orient_spread.pkl", "step3v7_contest.npz",
                                "step4_motion_model_f{fold}.pkl", "step4_models3.pkl", "step4_models_v3.pkl",
                                "step4_v3_feas.json", PI_CTX_MODELS_FILE.value, STEP5_V5_MODELS_FILE.value,
                                f"{API_POOLED_WEIGHTS_FILE.value}.json"), "REGLA",
                               "cache files the bundle copies ({fold} = every outer fold of the run): C7 records "
                               "(cv5 per fold + full), turn-time refit per fold, T(a), orientation, trajectory cut, "
                               "motion and value models per fold, loss-location constants, pi and f fold models, the "
                               "pooled weights file with the run's within-set scales of the priorities")
API_BUNDLE_RUN_FILES = Param((STEP4_FOLDS_CSV.value, "step3v7_kappa.csv", "step3v5_unhardcode_incoming.csv",
                              "step3v5_unhardcode_sigv.csv", "step1c_causal_velocity_selection.csv",
                              "step3v5_contact_tol_noise.csv", "step1c_speed_quantiles.csv"), "REGLA",
                             "run-level files learned from every match of the run that the per-match feature code reads "
                             "from <OUTPUT_DIR> (feature-stage map, docs/notes/api_mode2.md section 4)")
API_BUNDLE_CTX_FILE = Param("step3_ctx.pkl", "REGLA", "bundle file with the step-3 run-level context of the run")
API_BUNDLE_MAIN_MODULES = Param({"cache/step3v9_tmodel.pkl": "step3v9_turn"}, "NUMERIC",
                                "bundle pickles written by a pipeline script run as __main__ (they reference "
                                "__main__.<class>), with the module that defines the class; newmatch.Bundle.pickle "
                                "resolves __main__ to it. Found 30-11-2026 by scanning the bundle: only the T(a) model")
API_MODE2_EXACT_ATOL = Param(1e-12, "NUMERIC",
                             "adoption rule of API Mode 2 (docs/notes/api_mode2.md section 5, amended 30-11-2026): max "
                             "|Mode 2 - run| of the out-of-fold P, EV and D of a held-out match built from raw must not "
                             "exceed this float64 round-off bound (|P|, |EV|, |D| <= 1, eps 2.2e-16: room for "
                             "reordered sums and BLAS paths over thousands of operations, far below the 1e-4 seed noise "
                             "of D); the computation is the same, so the expected value is 0")
API_BUNDLE_CTX_KEYS = Param(("ballp", "play", "z_play", "scal"), "REGLA",
                            "keys of step3v6_diag.setup_all's ctx that are learned from every match of the run (ball "
                            "physics, playability tables, scalers) and must be frozen for a new match")
API_NEWMATCH_COMMANDS = Param((("lib/step1_decision_dataset.py",), ("step1c_decision_dataset.py",),
                               ("step2_option_set.py", "--frame", "event"), ("step2_option_set.py", "--frame", "contact"),
                               ("step3v4_pass_success.py", "--stage", "next")), "REGLA",
                              "per-match feature commands of the chain (class A of the feature-stage map, "
                              "docs/notes/api_mode2.md section 4) that API Mode 2 runs, in chain order, on a scratch run "
                              "folder holding only the new match; step1c with the run's default contact rule and the "
                              "bundle's causal-velocity selection and contact-noise files")
API_NEWMATCH_RESTORE = Param(("step1c_speed_quantiles.csv",), "REGLA",
                             "run-level files a per-match command rewrites from the scratch match only; API Mode 2 "
                             "restores the bundle's copy after the commands (step1c rewrites the pooled speed quantiles "
                             "that the reception credibility threshold reads)")
API_NEWMATCH_DRIVER = Param("newmatch_inputs.py", "REGLA",
                            "pipeline script that builds the per-option component tables of the scratch match with the "
                            "bundle's models (frozen step-3 context, orientation, delay nodes, P, step 4 states, f, pi)")
API_NEWMATCH_COMPONENTS = Param("newmatch_components_f{fold}.parquet", "REGLA",
                                "component table of the scratch match for one fold's models, written by "
                                "API_NEWMATCH_DRIVER under <scratch OUTPUT_DIR>/cache")
API_NEWMATCH_F_INPUTS = Param("newmatch_f_inputs.parquet", "REGLA",
                              "per-option inputs of f (step5_feasibility.kern columns) of the scratch match, written by "
                              "API_NEWMATCH_DRIVER under <scratch OUTPUT_DIR>/cache (diagnostic; the WHEN pretest's W4b)")
API_BUNDLE_CUT_KEY = Param("traj_cut", "REGLA",
                           "entry of the bundle's step-3 context holding the run's trajectory cut (m, the GMM cut of "
                           "step3v2 classify_trajectories on every pass of the run), used by step3v2 ball_physics when "
                           "FROZEN is set to label the trajectories of a new match")

# ============================================================================================ WHEN pretest (timing regret)
# Pre-registered in football/when_where_2026-12-02/GATE.md (section 1 definitions, section 3 criteria).
WHEN_CLONE_SEP = Param("~", "NUMERIC", "separator in the event_id of a hypothetical release (<possession event_id>~<frame>); "
                                      "step3v9_turn.option_seed keys the orientation draws on the part before it, so the "
                                      "releases of one possession share their random numbers")
WHEN_CONTACT_RULE = Param("event_frame", "REGLA", "step1c contact rule (AC_CONTACT_RULE) of the hypothetical releases: the "
                                                 "contact frame is read from the events file column WHEN_CONTACT_COLUMN, "
                                                 "no search around frame_end")
WHEN_CONTACT_COLUMN = Param("when_contact_frame", "NUMERIC", "events-file column holding the release frame of a "
                                                            "hypothetical release")
WHEN_Q_CTRL = Param(0.95, "REGLA", "quantile of passer-ball distance and of ball height at the real contact frames that "
                                  "bounds a controlled frame; sensitivity 0.90 / 0.99; the value applied to a match is "
                                  "taken from the other matches (leave-one-match-out)")
WHEN_Q_CTRL_SENSITIVITY = Param((0.90, 0.99), "REGLA", "GATE section 6 sensitivity values of WHEN_Q_CTRL")
WHEN_K_FRAMES = Param(4, "REGLA", "release tolerance k (frames, 0.4 s): tracking is smoothed non-causally by +-300-400 ms "
                                  "(skillcorner_data_timing_facts), so the release frame is blurred by up to 4 frames")
WHEN_K_GRID = Param((0, 1, 2, 3, 4), "REGLA", "k values of the R_T(k) curve (W3)")
WHEN_SHIFTS = Param((-4, -3, -2, -1, 0, 1, 2, 3, 4), "REGLA", "release-frame shifts s of the time-shift placebo (W3), frames")
WHEN_NULL_DRAWS = Param(200, "NUMERIC", "noise-null draws per possession (W1)")
WHEN_NULL_SCALES = Param((1.0, 2.0), "REGLA", "residual-scale bracket of the noise null: x1 primary, x2 because the smoother "
                                              "absorbs part of the noise")
WHEN_SMOOTH_BANDWIDTHS = Param((0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0), "NUMERIC",
                               "candidate Gaussian-kernel bandwidths (frames) of the EV_best(t) smoother; the value is "
                               "LEARNED by leave-one-frame-out CV on the other matches")
WHEN_MIN_SMOOTH_FRAMES = Param(3, "NUMERIC", "fewest frames of a possession whose path is smoothed (leave-one-frame-out "
                                             "needs two others)")
WHEN_ACF_MAX_LAG = Param(12, "NUMERIC", "largest lag (frames) searched for the first lag whose residual ACF interval "
                                       "contains 0 (block length of the null)")
WHEN_BOOT_B = Param(2000, "REGLA", "cluster bootstrap replicates (GATE section 2)")
WHEN_BOOT_SEED = Param(20261202, "REGLA", "seed of every bootstrap and null draw of the WHEN pretest (GATE section 2)")
WHEN_CI_LEVEL = Param(0.95, "REGLA", "interval level of the pretest (GATE section 2)")
WHEN_HOLD_STRATA = Param(5, "REGLA", "quantile strata (quintiles) of the hold time tR - t0 in W4a; cut points LEARNED from "
                                     "the real releases")
WHEN_SUPPORT_Q = Param((0.005, 0.995), "REGLA", "per-feature support of f at contact frames (W4b), LEARNED quantiles of "
                                              "the other matches' contact frames")
WHEN_MIN_PASSERS = Param(30, "REGLA", "W6: fewest passers with enough possessions for the reliability to be estimable")
WHEN_MIN_POSS_PER_PASSER = Param(6, "REGLA", "W6: fewest possessions with more than one candidate frame per passer")
WHEN_SPLITS = Param(200, "NUMERIC", "W6: random half-splits averaged inside the split-half reliability")
WHEN_NW_FRAME_STEP = Param(2, "REGLA", "NW: every 2nd candidate frame against every frame")
WHEN_NW_Q_NODES = Param(14, "REGLA", "NW: STEP3_V9_Q_NODES = 14 against 28")
WHEN_NW_ARGMAX_SHARE = Param(0.95, "REGLA", "NW: share of possessions whose argmax frame is identical (GATE section 3)")
WHEN_NW_FRAME_TOLERANCE = Param(1, "REGLA", "NW frame step: argmax frames within this many frames count as matched; with every 2nd frame dropped an identical argmax is impossible when the full-resolution argmax is a dropped frame, and 1 frame is the coarse grid resolution (GATE amendment 2, 2026-12-02); the Q-node check keeps 0")
WHEN_NW_DR_SD_SHARE = Param(0.02, "REGLA", "NW: mean |d R_T| as a share of SD(R_T) (GATE section 3)")
WHEN_NW_SUBSET = Param(300, "NUMERIC", "NW: possessions of the first pretest match re-scored with Q = 14")
WHEN_CHUNK_RELEASES = Param(1000, "NUMERIC", "hypothetical releases scored per Mode 2 batch (peak memory: measured, see "
                                             "football/when_where_2026-12-02/when_pretest_command.md)")
WHEN_PRETEST_MATCHES = Param((1925299, 2007721, 2015213, 1874553), "REGLA", "seeded pretest matches (GATE section 2)")
WHEN_POSE_MATCH = Param(1925299, "REGLA", "pretest match with pose ground truth (W5)")
WHEN_Q_NODES_ENV = Param("AC_WHEN_Q_NODES", "NUMERIC", "environment variable that overrides STEP3_V9_Q_NODES in a process "
                                                      "(NW only)")

# ===================================================================================== WHEN pretest v2 (GATE_v2, 2026-12-03)
# Pre-registered in football/when_where_2026-12-02/when_v2/GATE_v2.md; reasons in when_v2/diagnosis.md.
WHEN_NULL_LOO_RESIDUALS = Param(True, "REGLA", "noise null (W1) built from leave-one-frame-out residuals of EV_best(t): "
                                               "at the learned bandwidth (0.5-0.75 frames on the v1 pretest) the in-sample "
                                               "smooth nearly interpolates the path, so in-sample residuals were ~5x too "
                                               "small and the v1 null mean was 1e-5 against R_T 1.6e-3; sensitivity False "
                                               "(v1 null) reported")
WHEN_W4A_SIMS = Param(1000, "NUMERIC", "W4a v2: outcome draws from the pooled recalibrated P that give the null "
                                       "distribution of the hold-stratum likelihood-ratio statistic")
WHEN_W5_BLOCK_FRAMES = Param(3000, "REGLA", "W5 v2: cluster = (period, 5-min block of the release frame, 10 fps) for the "
                                            "bootstrap inside the one pose match; the v1 (match, period) clusters gave 2 "
                                            "clusters, whose bootstrap interval is the range of the two period means")
WHEN_W5_BLOCK_SENSITIVITY = Param((1200, 6000), "REGLA", "W5 v2: 2-min and 10-min blocks, reported")
WHEN_V2_SEED = Param(20261203, "REGLA", "seed of the v2 match draw (GATE_v2 section 2)")
WHEN_V2_PRETEST_MATCHES = Param((1996435, 1899585, 2006229, 2010085), "REGLA",
                                "v2 pretest matches drawn with WHEN_V2_SEED from the 15 matches not in the v1 pretest and "
                                "not 2013725 (GATE_v2 section 2)")
WHEN_V2_POSE_MATCH = Param(1996435, "REGLA", "v2 pretest match with pose ground truth (W5); the only pose match left")

# ============================================================== WHEN + WHERE v3 (LCB reference, GATE_when_where_v3.md)
# Design: football/when_where_2026-12-02/where_v2/design_lcb.md (author decisions of 2026-12-03).
WW3_POOL = Param((1925299, 2007721, 2015213, 1874553, 1996435, 1899585, 2006229, 2010085), "REGLA",
                 "burned matches (WHEN v1 + WHERE v1 pretest, WHEN v2 pretest): development, the alpha root, the P_v2 map, "
                 "the support box and R_max; LOMO inside the pool")
WW3_VALIDATION = Param((2006363, 2007448, 2011166, 2016236, 1886347, 1927964, 1953632, 1959846, 1986691, 1996436, 2017461),
                       "REGLA", "the 11 matches with no WHEN or WHERE outcome computed (4 WHERE v2 reserved + 7 untouched); "
                                "read only in phase B, after the GATE is approved")
WW3_EXCLUDED = Param((2013725,), "REGLA", "Figure 1 / video case, inspected by the author: no evaluation, no pool layer "
                                          "(still training data inside the v1.0 folds and the bootstrap multisets)")
WW3_B = Param(50, "NUMERIC", "match-bootstrap refits per fold (author decision 2026-12-03); checked on the exhaustive "
                             "subset against B = 25 (LCB-argmax identical >= 95 %, mean |dRef| < 2 % SD(R))")
WW3_SEED = Param(20261203, "REGLA", "seed of the bootstrap multisets (seed + 1000 fold + replicate) and of the subsets")
WW3_POOL_BOOT_SEED = Param(20361203, "REGLA", "seed of the pool resampling of the P_v2 map refit (seed + replicate): "
                                              "a stream apart from the fold multisets of WW3_SEED (offset 100000, "
                                              "above 1000 x folds + WW3_B)")
WW3_ALPHA_GRID = Param((0.50, 0.45, 0.40, 0.35, 0.30, 0.25, 0.20, 0.15, 0.10, 0.05, 0.025, 0.01), "NUMERIC",
                       "grid on which CITL(alpha) of the selected-and-played options is evaluated; the root is LEARNED "
                       "(WW3_LCB_ALPHA); a root at the grid edge is flagged")
WW3_LCB_ALPHA = Param(None, "LEARNED", "quantile level of the bootstrap distribution of EV_b(o) - EV_b(chosen): the root "
                                       "of CITL(alpha) = 0 over the selected-and-played options of the pool (stage alpha); "
                                       "sensitivity: its match-bootstrap 2.5 / 97.5 % quantiles. None until phase A")
WW3_PRUNE_DELTA = Param(None, "LEARNED", "upper bound of L_pair(o) - (EV(o) - EV(chosen)) over fully scored options of "
                                         "the pool, used to stop replicate scoring; checked by N-prune. None until phase A")
WW3_SUBSET_N = Param(3, "NUMERIC", "seeded possessions per match scored exhaustively (every option of the full space-time "
                                   "product under every replicate): delta (pool), N-prune, N-B, N-lattice, K1b and the "
                                   "null of H_T / H_W. 3 = cost (pilot A0: 44 CPU-min per exhaustive possession; 57 "
                                   "possessions = 42 CPU-h); GATE draft 3")
WW3_COARSE_STEP = Param(2, "NUMERIC", "coarse-to-fine lattice of every candidate frame: coarse aims on every 2nd node of "
                                      "the h = 2 m lattice (WHERE_AIM_COARSE_STEP), fine neighbours of the best coarse "
                                      "aims; accepted only by N-lattice (refine vs every node, NW criterion) on the "
                                      "exhaustive subset, else every node is scored")
WW3_FRAME_STEP_CANDIDATES = Param((2, 3), "NUMERIC", "frame steps tried by the frame-step NW check (every k-th candidate "
                                                     "frame counted back from the release, release kept)")
WW3_FRAME_STEP = Param(1, "LEARNED", "largest k of WW3_FRAME_STEP_CANDIDATES whose per-possession argmax frame is "
                                        "within WHEN_NW_FRAME_TOLERANCE of the every-frame argmax in >= "
                                        "WHEN_NW_ARGMAX_SHARE of the burned pilot possessions and mean |d Ref| <= "
                                        "WHEN_NW_DR_SD_SHARE SD(Ref); 1 (every frame) if none passes. Pilot A0: k = 2 "
                                        "gave 0.917 < 0.95, so 1")
WW3_PILOT_EXHAUSTIVE = Param(5, "NUMERIC", "pilot A0: possessions scored on every feasible node under every pilot "
                                           "replicate (learned delta, share of options scored after pruning)")
WW3_TAIL_Q = Param(0.05, "REGLA", "K3-tail: tail mass of the real (played) distribution against which the selected "
                                  "options are compared; sensitivity 0.01 / 0.10")
WW3_HOLD_BINS = Param(5, "REGLA", "K3-tail hold-time PIT: window-length bins at these many quantiles (bin edges LEARNED "
                                  "on the pool)")
WW3_HOLM_FWER = Param(0.05, "REGLA", "family-wise error of the claims family (H_T, H_W, K1*-T, K1*-W, W2), Holm")
WW3_AKM_BETA_SHARE = Param(0.1, "REGLA", "AKM hybrid: projection level beta = this share of alpha (the paper's default)")
WW3_AKM_SIMS = Param(10000, "NUMERIC", "draws of max_j |xi_j| / sigma_j for the AKM projection critical value")
WW3_AKM_MAX_FLOATS = Param(2 ** 24, "NUMERIC", "AKM projection: draws are made in chunks of at most this many floats "
                                               "(chunk x K, 128 MB); the K x K eigendecomposition is not chunked, so K "
                                               "must be the pruned candidate set (a few thousand at most)")
WW3_WORKERS = Param(10, "NUMERIC", "parallel processes of phases A and B (author decision 2026-12-04: 14 cores, 36 "
                                   "GB; pilot A0 peak 1.7-2.7 GB per process)")
WW3_POOL_N = Param(300, "NUMERIC", "seeded executed-pass possessions per pool match scored in phase A (alpha and delta "
                                   "learning; author decision 2026-12-04, sampling_vs_full_power.md)")
WW3_ROUND1_SHARE = Param(0.02, "NUMERIC", "replicate round 1 scores the C options, the comparators and this share of the "
                                          "largest gaps; round 2 every option the exact bound does not exclude. Cost "
                                          "only: the Refs are exact for any value (lib/ww3.py, tested); pilot A0 "
                                          "exhaustive data: 2-66 % of options scored per possession")
WW3_TIME_K = Param(4, "REGLA", "time level of the selected-and-played sample: argmax over F within this many frames of "
                              "the release, same receiver (design_lcb.md section 3)")
WW3_PILOT_FOLD = Param(4, "REGLA", "pilot A0: refits of this fold (pool test matches 1874553, 1996435)")
WW3_PILOT_MATCH = Param(1874553, "REGLA", "pilot A0: scored match (burned pool)")
WW3_PILOT_REPS = Param(20, "NUMERIC", "pilot A0: bootstrap replicates of WW3_PILOT_FOLD (plus the identity replicate 0)")
WW3_PILOT_POSSESSIONS = Param(50, "NUMERIC", "pilot A0: seeded possessions of WW3_PILOT_MATCH")
WW3_IDENTITY_TOL = Param(0.02, "NUMERIC", "pilot A0 reproduction check: identity replicate (every training match once) vs "
                                          "the v1.0 fold record, max relative |d par| (Nelder-Mead tolerance)")
WW3_A1_DRAWS = Param(20, "NUMERIC", "K1b-A1: seeded Boltzmann choices of the EV-tilted agent per exhaustive subset "
                                    "possession, over the full space-time product (each draw is one point of the "
                                    "estimated-on-true regression)")
WW3_HOLD_TAIL = Param("lower", "REGLA", "K3-tail-hold: tail of the pool's real release-hold distribution in which the "
                                        "hold of o*_F is compared with the possession's own real hold (lower = earlier "
                                        "after the reception, where P and f are off their release frames; the upper "
                                        "tail is vacuous since the hold of o*_F <= the real hold, reported)")
WW3_N1_EPS_FACTOR = Param(0.5, "REGLA", "N1: the subset re-run scores the aims with WHERE_EPS_P times this factor "
                                        "(GATE_when_where_v3 4b: EPS_P vs EPS_P / 2)")
WW3_REFREEZE_FREE = Param(("pipeline/ww3_verdict.py", "pipeline/ww3_refreeze.py", "pipeline/ww3_sens.py",
                           "pipeline/lib/ww3_checks.py"), "REGLA",
                          "files a re-freeze after phase A may change freely (verdict, re-freeze and re-run drivers, "
                          "their helpers: no phase A stage imports them); besides these only tests/, *.md and new "
                          "params of WW3_REFREEZE_ADDITIVE may change, else the re-freeze is refused")
WW3_REFREEZE_ADDITIVE = Param(("src/analytics_cup/params.py",), "REGLA",
                              "files a re-freeze may change only by adding new top-level assignments: every statement "
                              "of the phase A commit is kept, unchanged and in order")
WW3_AKM_ALPHA = Param(0.05, "REGLA", "AKM reference (GATE_when_where_v3 4d step 3): level alpha_AKM of the hybrid lower "
                                    "bound, the 95 % level of every other interval of the gate; beta = "
                                    "WW3_AKM_BETA_SHARE x this, conditional level (alpha - beta) / (1 - beta)")
WW3_AKM_TRUNC_TOL = Param(1e-12, "NUMERIC", "AKM truncation: an option with |1 - Sigma_kj / Sigma_jj| below this puts "
                                            "no bound on the winner's estimate (its constraint does not involve it)")
WW3_AKM_BISECT_ITERS = Param(200, "NUMERIC", "bisection steps of the hybrid lower bound on [g - c sigma, g + c sigma], "
                                             "past the float64 resolution of the bracket")
WW3_AKM_PRUNE_TOL = Param(1e-9, "REGLA", "N-prune-AKM (GATE 4d): the truncation bounds (lo, hi) of the pruned and the "
                                         "exhaustive set are equal when they differ by at most this")
WW3_AKM_MDE_POWER = Param(0.8, "REGLA", "reported MDE of H_T / H_W under AKM (GATE 4d): power, two-sided at "
                                        "WW3_AKM_ALPHA, CR2 t(G - 1) (the section 1 form)")
WW3_AKM_TIE_TOL = Param(1e-12, "NUMERIC", "AKM: a winner whose gap is within this of the upper truncation bound "
                                          "(a tie on the binding side) has a degenerate conditional law; its set "
                                          "uses the projection bound g - c sigma and its median-unbiased estimate is "
                                          "not defined (counted, reported)")
WW3_AKM_MEDIAN_BRACKET_SD = Param(50.0, "NUMERIC", "AKM median-unbiased estimate (GATE 4c, reported): bisection on "
                                                   "g +- this many sigma (lcb.akm_winner)")

if os.environ.get(WHEN_Q_NODES_ENV.value):
    STEP3_V9_Q_NODES = replace(STEP3_V9_Q_NODES, value=int(os.environ[WHEN_Q_NODES_ENV.value]),
                               why=STEP3_V9_Q_NODES.why + " [WHEN NW override]")
