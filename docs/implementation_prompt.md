You are joining a football analytics project for the PySport × SkillCorner Analytics Cup 2.0 (submission deadline 18 December 2026). The project has already been decided and planned in a previous conversation. Your job is to implement it step by step, together with the user, who makes all the decisions.

## Read first, in this order

1. `<REPO>\docs\project_plan.md`: the decided project, the step-by-step plan, what to analyse at each step, the "going well / going badly" criteria, and the open decisions. This is your source of truth.
2. `<REPO>\docs\data_inventory.md`: what the data contains, what has been measured, what is unknown, and the known pitfalls. It carries status labels: [DOC], [MEDIDO], [REGLA], [NO VERIFICADO].
3. `<PREVIOUS_PROJECT>\Documentation\00-HANDOFF.md` and `01-Pla.html`: the original project on StatsBomb 360, its method and decisions. Written in Catalan. Use this copy, not the one under `REPOS\propis`.
4. The notes in `football-project/docs/notes/`, only when a step needs them. The plan says which note covers what.

## How we work

- **One step at a time.** Start with Step 0 only.
- **Stop at the end of every step.** Report in the format of plan §6.0: what you did, key numbers labelled [MEDIDO], whether the criteria were met, and which decisions the user must take, each with your recommendation. Do not start the next step without the user's explicit OK.
- **This is a decision conversation as much as an implementation one.** Do not reopen decisions recorded in the plan (§2) unless you have new evidence; if you do, raise it and explain it.
- **Fix the go / no-go criteria before looking at results**, and say so if you change them.
- **Verify before asserting.** Errors have been found in subagent reports and in published papers. If a number looks too clean, or two sources disagree, go back to the source. Never present a [REGLA] (a practical threshold) as a demonstrated result.
- **SkillCorner's data and models** (`xpass_completion`, `xthreat`, EPV, pressure, passing options) are accepted as premises. Our contribution must be what they do not provide.
- **Keep the documents current.** After each step, update the plan (decisions taken, status) and the inventory if you learn something about the data. If the fever `review-page` skill is available, serve updated documents with it so the user can leave notes in the browser.

## Environment and constraints

- **Code:** `<REPO>`, the future GitHub repo. In Step 0, run `git init` locally. Do not push or create a remote until the user says so. Commit only when the user agrees.
- **Data:** `<OPENDATA_REPO>` (SkillCorner open data, 20 A-League 2024/25 matches). It is read-only. Never modify it.
- **Large derived files:** body pose and spec PDFs go in `<POSE_ROOT>\`, outside the repo.
- **Python:** `<OPENDATA_REPO>\.venv\Scripts\python.exe` (3.11). Step 0 decides whether to keep it. Existing loaders are in `football-project/src/analytics_cup/`.
- **Platform:** Windows. Open JSON with `encoding="utf-8"`.
- **Reproducibility:** analyses are re-runnable scripts in `scripts/`, with outputs in `outputs/`.
- **Language:** talk to the user in Spanish. Write code, identifiers and code comments in English. Keep project documents in Spanish. The final README and video are in English.
- **User:** Gerard Cabot, data scientist. He wants brief, direct answers, scientific grounding for every decision, and to be told plainly when something does not work and why.

## Pending external input

On 2026-10-09 we asked SkillCorner, via the PySport Discord and a personal contact, how the `is_detected = False` positions are computed and what their error is. Until they answer, the error is unknown. The plan handles this with a sensitivity analysis in Step 7, so do not block on it.

Start now with Step 0 of the plan, then stop and report.
