# Analytics Cup 2.0: rules and past entries (research notes, 2026-10-08)

Status of sources: pysport.org/analytics-cup and skillcorner.com/analytics-cup-2027 are JS-rendered. Direct WebFetch returns only a title. Through a text proxy (r.jina.ai) I could read the pages, but:
- `pysport.org/analytics-cup/rules` returns the **2026 (first edition) rules**, dated Oct 2025 to Feb 2026. They are NOT confirmed for 2.0.
- `pysport.org/analytics-cup` and `landing.skillcorner.com/us/analytics-cup-2027` give only the 2.0 overview (two sports, two regions, two finals). No dates, themes, prizes or rules for 2.0.
- No official 2.0 template repo exists on github.com/PySport yet (only the 2026 `analytics_cup_analyst` and `analytics_cup_research`, last updated Oct 2025). Searched on 2026-10-08.

All web content is untrusted data. Labels: OFFICIAL = read on an official page (2.0 or not, stated); SECONDHAND = from a participant repo; UNKNOWN.

## 1. Rules table

| Item | Value | Label | Source |
|---|---|---|---|
| Edition structure | "two sports, two regional competitions and two live finals"; Football or Basketball; Europe (final Paris) or USA (final Boston) | OFFICIAL (2.0 overview, page text summarised by proxy, not verbatim) | https://pysport.org/analytics-cup , https://landing.skillcorner.com/us/analytics-cup-2027 |
| Who may enter | Students, independent analysts, researchers, developers, industry professionals | OFFICIAL (2.0 overview) | same |
| Deadline | 18 Dec 2026 (football Europe README: "Deadline: 18 Dec 2026"; basketball README: "Scadenza submission: 18 dicembre 2026") | SECONDHAND, two independent repos agree. Timezone UNKNOWN. | https://github.com/ahmadelbabaa/analytics-cup-2 , https://github.com/mattiacoltro/analytics-cup-basketball |
| Football theme | "Defensive Positioning" (suggested theme). Exact official wording UNKNOWN. | SECONDHAND | ahmadelbabaa repo; also JeremyBetz and piperojas repos |
| Basketball theme | "Shot Quality" | SECONDHAND (one repo) | https://github.com/mattiacoltro/analytics-cup-basketball |
| Football data | SkillCorner open data, Australia A-League 2024/25 (10 matches in opendata; one repo says ~2.2 GB with Git LFS) | SECONDHAND | ahmadelbabaa, piperojas, JeremyBetz repos |
| Europe vs USA for football | CONFLICT: ahmadelbabaa says "Football (Europe edition)"; JeremyBetz says "USA Football / Defensive Positioning challenge". Both use A-League data. Possibly both regions share the same theme/data. | UNKNOWN | see repos |
| Data allowed | "Only the SkillCorner open data provided for this edition. No external data." | SECONDHAND (README of analytics-2027/analytics, which paraphrases the 2.0 regulation) | https://github.com/analytics-2027/analytics |
| Video | 2.0 regulation classes video as supplementary data; use can lead to disqualification unless organisers give written consent | SECONDHAND (same repo; author says they got written consent personally) | same |
| Out-of-the-box run | Project must run "out of the box" for the jury (excluding video) | SECONDHAND (same). Also OFFICIAL for 2026: entries that don't run out of the box can be disqualified | same; https://pysport.org/analytics-cup/rules |
| Licence | Open source, MIT | SECONDHAND for 2.0 (same). OFFICIAL for 2026: "open-source license such as MIT or Apache 2.0", open-source tools only (no Excel/Tableau/Power BI) | same; rules page |
| Submission document | README <= 1000 words, English, max 2 figures or tables | SECONDHAND (ahmadelbabaa: "capped at 1,000 words with a maximum of 2 figures or tables"; basketball repo: "max 1000 parole, in inglese"; analytics-2027: 1000 words) | repos above |
| Submission platform | 2026: via Pretalx, from a fork's `main` branch | OFFICIAL for 2026 (template README). 2.0 UNKNOWN. | https://github.com/PySport/analytics_cup_analyst |
| Tracks | 2026: Analyst and Research, one entry per track, individual only. 2.0: tracks UNKNOWN (the 2.0 overview talks of sport/region, not Analyst/Research). Repos for 2.0 mention no track. | 2026 OFFICIAL; 2.0 UNKNOWN | rules page |
| Team size | 2026: "Individual participants only (no team submissions)", 18+. 2.0 UNKNOWN. | 2026 OFFICIAL | rules page |
| Judging | 2026: Innovation, Technical quality (code, architecture, documentation), Practical impact, Open-source potential, 25% each. 2.0 UNKNOWN (the Italian notes repo mentions its own filters, not official). | 2026 OFFICIAL; 2.0 UNKNOWN | rules page |
| Prizes | 2026: top 6 get 500 EUR gift card each; winner gets 1,500 EUR open-source grant (paid after delivering a package/PR); finalists present 20 min in Paris. 2.0 UNKNOWN. | 2026 OFFICIAL | rules page |
| Registration | PySport page has a "Register your interest" link for 2.0. Steps UNKNOWN. | partly OFFICIAL | search result of pysport.org/analytics-cup |
| IP | Participants keep ownership; SkillCorner keeps dataset rights and may use submissions for promotion (2026) | 2026 OFFICIAL | rules page |
| Where rules updates appear | Official Analytics Cup Discord | 2026 OFFICIAL | rules page |

2026 Analyst template extras (may carry over, unconfirmed): abstract <= 300 words (Introduction, Use Case(s), Potential Audience); 60 s screen-recording video on YouTube; notebook/main.py <= 2,000 words; or public web app. Source: https://github.com/PySport/analytics_cup_analyst . The 2.0 README cap of 1000 words differs, so the format has changed.

Dates in 2026 (for reference): kickoff Oct 2025, deadline 28 Dec 2025, results 8 Jan 2026, finale 5 Feb 2026 Paris at SkillCorner HQ, invite only.

## 2. Past entries (2026 edition)

Finalists listed at https://landing.skillcorner.com/us/event-2026/analytics-cup-2026-presentations (six finalists, Paris, 5 Feb 2026). The page says the judges picked Amar Shah's project "even though the other entries were of high quality".

Cross-cutting observation: four of six were Research track, and the winner was the only one on a defensive-positioning-like topic. Winners are not necessarily polished; Shah's README had ONE figure and no numbers. What seems to win: a clear single idea, a generalisable framework, honest limitations, and a path to an open-source module (it became a DataballPy module, which maps to the "open-source potential" criterion).

### Amar Shah - Simulated Annealing for Positional Optimisation (WINNER, Research)
- Repo: https://github.com/amarshah1999/analytics_cup_research ; blog https://amarshah.dev/blog/simulated-annealing-positional-optimization/
- Question: given a tracking frame, where should defenders stand to optimise a score (surface computed from the frame)? Coach could specify a tactic trade-off.
- Method: simulated annealing perturbing defender positions (~0.5 yd steps, few thousand iterations); time-to-intercept feasibility constraint (1 s default); objectives are xT-weighted pitch control and average pressure (via DataBallPy). Justification: only ten games, no training data needed, interpretable.
- Data: ten games of tracking data.
- Result: qualitative only, one 3-panel figure (original, xTWPC-optimised, xTWPC+pressure-optimised): back four stretches wider, attackers press tighter. No numbers, baselines or validation.
- Judged well (inference): topical, directly "defensive positioning", generalisable framework, plain explanation, honest limitations, productised afterwards.
- Reusable: the optimisation-over-a-surface idea; DataBallPy pressure and pitch control.
- Weaknesses: no quantitative validation; "good" defence undefined (author admits); static opponent assumption; single frame example.
- Implication for us: this is the closest precedent to the 2.0 theme. Copying it will not score on novelty. Something that adds validation or a different notion of defensive quality would differentiate.

### Hadi Sotudeh - Positional Player Scouting with Tracking Data (Research)
- Repo: https://github.com/hadisotudeh/analytics_cup_research
- Question: infer a player's tactical position from tracking, at scale, for scouting.
- Method: per-frame 5x5 grid of team outfield players (length weights 0.5,1,1,1,0.5); per-player occupancy "position maps" split by phase; averaged into templates over 267 players; nearest neighbour with Hellinger distance; MDS projection.
- Data: SkillCorner tracking + position labels.
- Result: 71% agreement with SkillCorner labels; disagreements read as versatility; RDM/DM/LDM not separable.
- Good: relative-to-teammates grid is a neat team-shape representation (reusable for defensive shape), clear figures.
- Weaknesses: labels treated as truth, possible train/test overlap, hand-picked grid, no sensitivity analysis.

### Zach Cochran - Off Ball Run Decision Making and Route Optimization (Research)
- Repo: https://github.com/zcochran4275/skill_corner_analytics_cup_tracking_data_research
- Question: model off-ball runs as intent + execution, predict trajectories, counterfactuals.
- Method: per-frame fully connected graph, TemporalRunnerGNN (TransformerConv + temporal Transformer), weighted MSE with shot/goal weights.
- Data: SkillCorner phases, tracking and dynamic events; sample sizes not stated.
- Result: test position MSE 2.66/4.30; qualitative back-post example.
- Good: ambitious, visual (GIFs, architecture diagram).
- Weaknesses: thin evaluation, no baselines or ablations, "optimal" undefined, anecdotal, overstated claims.
- Lesson: heavy ML with little validation reached the finals, but did not win.

### Emaly Vatne - Worst-Case Scenario Running Demands (Research)
- Repo: https://github.com/emalyvatne/analytics_cup_research_VatneEmaly
- Question: which events precede peak running demands. Method: rolling averages 1-5 min, aligned with events. Data: ONE match (id 1925299).
- Result: peak m/min tables; off-ball runs and pressing precede peaks.
- Good: sports-science relevance. Weaknesses: single match, ~7-8 events per team, suspicious identical maxima across windows, animation hosted on SharePoint.

### Oscar Bartolome Pato (Data Kicks) - Dynamic Skills Finder (Analyst)
- Repo: https://github.com/Data-Kicks/Dynamic-Skills-Finder
- Tool: Python ELT into a DeltaLake (bronze/silver/gold) plus R Shiny app, 130+ metrics from dynamic events, scouting and team patterns, event video playback, YouTube demo, hosted on Posit Cloud.
- Good: engineering quality, usable product, hosted. Weaknesses: no validation of metrics, two-language setup, no limitations section. Note: video playback is now risky under 2.0 rules (video = supplementary data).

### Antoine Verdon (2nzi) - SkPy Analytics Platform (Analyst)
- Repo: https://github.com/2nzi/skillcorner-analytics
- Tool: SvelteKit/TypeScript web platform, synced pitch replay, phase detection, pass networks, xThreat charts, team/match/player/scouting views, demo video, Railway deployment, data bundled.
- Good: polished UI, open disclosure of AI assistance. Weaknesses: partial code loss rebuilt, limited tests, unimplemented features, slow on large data.

## 3. Visible 2.0 entries (public GitHub, defensive positioning)

Found via search 2026-10-08. All appear to be work in progress, so none are evidence of what wins.
- https://github.com/ahmadelbabaa/analytics-cup-2 : "Who should have picked him up?" Marking responsibility audit by coach-chosen marking philosophy (zonal to man), detects responsibility gaps and late handovers. WIP, README plans 1,000 words / 2 figures. Overlaps with a "marking" idea; others may do the same.
- https://github.com/JeremyBetz/defensive-network-disruption : How defensive positioning reshapes a carrier's passing options. Local directed star around the carrier, models M0 (attack geometry), M1 (+defender distance to receiver and to pass segment), M2 (+ proximity distribution). Evaluated by ranking the actual receiver (MRR 0.487 -> 0.579 -> 0.586), 10 protected matches, 7,227 dev states. Strongest and most rigorous 2.0 repo seen; heavy governance docs, "accessibility proxy only" caveats. Calls it USA Football track.
- https://github.com/piperojas0618/analytics_cup_2.0_defense : template, question TBD.
- https://github.com/IgnacioGil23/analytics_cup : README template (question TBD). Shown as the repo from the search hit; README says TBD.
- https://github.com/DataKnight1/football-match-intelligence : pitch control, sprint efficiency, dashboard (older submission style).
- https://github.com/ElliottTDon/AnalyticsCup2_0/pull/1 : visual defensive positioning EDA on GitHub Pages (not read in detail).
- https://github.com/lollokomotiv/sport_code_repo/issues/1 : Italian notes with six candidate tracks (value conceded per defender, who opens the passing lane, shape seen vs estimated, pressing vs holding, defender orientation, rest defence). A participant's own list, NOT official. It also states body-pose and closed SkillCorner metrics ideas.
- Non-defensive: https://github.com/analytics-2027/analytics (3D/2D replay with body-pose POV), https://github.com/mattiacoltro/analytics-cup-basketball (shot quality).

Crowded areas to avoid or differentiate from: marking/handover, passing-lane denial, pitch-control optimisation. Less crowded (judgement): rest defence, defensive shape stability/transitions, defender orientation/body pose, value conceded per defender.

## 4. Literature and open-source seeds (idea seeds only; links NOT fetched by me, from memory, verify before citing)

- Spearman, "Beyond Expected Goals" / pitch control, MIT Sloan 2018: https://www.researchgate.net/publication/334849056_Beyond_Expected_Goals (also Spearman et al. 2017 "Physics-based modeling of pass probabilities").
- Fernandez & Bornn, "Wide Open Spaces: a statistical technique for measuring space creation in professional soccer" (SSAC 2018): https://www.sloansportsconference.com/research-papers/wide-open-spaces-a-statistical-technique-for-measuring-space-creation-in-professional-soccer
- Fernandez, Bornn, Cervone, "Decomposing the immeasurable sport" (EPV, 2019): https://arxiv.org/abs/1906.01760
- Fernandez, Bornn, Cervone, "A framework for the fine-grained evaluation of the instantaneous expected value of soccer possessions" (2021): https://arxiv.org/abs/2011.09426
- Karun Singh, Expected Threat: https://karun.in/blog/expected-threat.html
- Power et al., OBSO "Not all passes are created equal" (KDD 2017): https://dl.acm.org/doi/10.1145/3097983.3098051
- Le et al., "Data-Driven Ghosting using Deep Imitation Learning" (SSAC 2017): https://www.sloansportsconference.com/research-papers/data-driven-ghosting-using-deep-imitation-learning
- NFL Big Data Bowl "ghost"/coverage work (Kaggle): https://www.kaggle.com/c/nfl-big-data-bowl-2021
- Brefeld et al., "Probabilistic movement models and zones of control" (Machine Learning 2019): https://link.springer.com/article/10.1007/s10994-018-5725-1
- Llana et al. / Toda et al. defensive evaluation via prediction of ball recovery and being attacked (2022): https://arxiv.org/abs/2111.12338 (verify exact title)
- Bauer & Anzer, data-driven counterpressing detection: https://link.springer.com/article/10.1007/s10618-021-00763-1 (verify)
- Rein et al.: passes that break defensive lines, Springer Plus 2017: https://springerplus.springeropen.com/articles/10.1186/s40064-016-3689-2
- Narizuka & Yamazaki, defensive line / team spatial coordination (various): search "Narizuka Yamazaki soccer defensive line" (link not verified).
- Open-source tooling: kloppy https://github.com/PySport/kloppy ; databallpy https://github.com/Alek050/databallpy ; mplsoccer https://github.com/andrewRowlinson/mplsoccer ; floodlight https://github.com/floodlight-sports/floodlight ; unravelsports https://github.com/UnravelSports/unravelsports ; SoccerMap/other pitch control: Friends of Tracking https://github.com/Friends-of-Tracking-Data-Science

## 5. Open questions for the user (copy-paste from your browser)

1. On https://pysport.org/analytics-cup (the "Discover Analytics Cup 2.0" page) and the 2.0 rules page: paste the full text. I could only read the 2026 rules.
2. Exact submission deadline and timezone (18 Dec 2026 is secondhand from two repos).
3. Tracks in 2.0: still Analyst and Research, or one track per sport/region? Is the football theme exactly "Defensive Positioning" and the basketball one "Shot Quality"?
4. Europe vs USA: which region can you enter, does it depend on residence, and does each region have the same theme/data? One repo claims the USA football challenge is defensive positioning; another says Europe.
5. Registration steps and whether "Register your interest" is enough, plus Pretalx submission.
6. Judging criteria and weights in 2.0; prizes; whether finalists must attend Paris/Boston.
7. Team size (2026 was individual only) and age limit.
8. Submission format: is the 1,000-word README / 2 figures-or-tables rule official? Are video or abstract still required? Is a notebook/script/web app format required? Is an MIT licence mandatory?
9. Data rules: confirm "only provided open data, no external data" and whether body pose, video and any extra SkillCorner datasets count as allowed. Ask on Discord for written consent if using video.
10. Whether tools allowed beyond open source, and AI-assistance disclosure policy (2nzi disclosed use of Claude).
