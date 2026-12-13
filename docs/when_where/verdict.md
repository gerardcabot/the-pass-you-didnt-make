# WHEN + WHERE v3 verdict, AKM reference (alpha_AKM 0.05, 8382 possessions, 11 matches)

- WHEN: NO-GO ['K-sel', 'W4a', 'N-prune-AKM', 'N-B', 'NW']
- WHERE: NO-GO ['K-sel', 'K3-edge', 'K3-tail-space', 'K5', 'N-prune-AKM', 'N-B', 'N1']
- L_pair at alpha* 0.0100 (not gating), WHEN: NO-GO ['K-sel', 'W4a', 'K3-tail-hold', 'N-B']
- L_pair at alpha* 0.0100 (not gating), WHERE: NO-GO ['H_W', 'K-sel', 'K3-edge', 'K3-tail-space', 'K5', 'N-B', 'N1']

| claim | p (AKM) | Holm rejected | p (L_pair) |
|---|---|---|---|
| H_T | 3.782e-09 | True | 8.539e-06 |
| H_W | 4.196e-09 | True | 0.9999 |
| K1*-T | 3.185e-08 | True | 1.179e-09 |
| K1*-W | 8.233e-09 | True | 6.129e-10 |
| W2 | 1.062e-07 | True | 1.772e-06 |

| check | pass (AKM) | pass (L_pair) |
|---|---|---|
| K1b-A1 | True | True |
| K3-tail-hold | True | False |
| W4b | True | True |
| K-sel | False | False |
| K1b-A0 | True | True |
| K3-edge | False | False |
| K3-tail-space | False | False |
| N-prune | True | True |
| N-B | False | False |
| N-prune-AKM | False | - |
| NW | False | True |
| N1 | False | False |
| K2b | True | True |
| W4a | False | False |
| K2a'' | True | True |
| K5 | False | False |
| N-lattice | True | True |
| N-frame | True | True |

Deviations from the GATE text:
- N-lattice: computed on the point regret, not Ref_AKM: the every-node tables have no replicates
- N-prune-AKM: bounds-equal share and mean |d Ref_AKM| over the (possession, set) pairs where a version has truncation bounds (winner gap > 0, sigma > 0), as the pool emulation of 4d counted (22 of 24)
- simulated_c: the reported simulated constant uses the scored rows of the set only (no replicates elsewhere)
- trunc_tol: options with |1 - Sigma_kj / Sigma_jj| < WW3_AKM_TRUNC_TOL put no bound on the winner (dropped from the truncation)
- tie_fallback: a winner tied with the upper truncation bound (hi - g <= WW3_AKM_TIE_TOL) uses the projection bound g - c sigma (the conditional law is degenerate there); counted per set. A tie with the lower bound needs no change (the hybrid is the projection bound there); in both cases the reported median-unbiased estimate is undefined (NaN, counted)
- unscored_winner: an AKM winner (chosen or W2 placebo comparator) with a positive gap and no replicates is a run problem: both verdicts INCOMPLETE (the 4d pruning argument needs delta >= 0)
- W4b: possessions whose reduced-set winner was not scored are excluded (4d); the L_pair exactness filter of 4b is not applied
