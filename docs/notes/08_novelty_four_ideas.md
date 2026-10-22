# 08 · Novedad de cuatro ideas candidatas (revisión, 2026-10-09)

Continúa `07_literature_ideas.md`; no repito lo que ya está allí (cito sus refs como R1–R35). Mismo criterio de etiquetas:
- **VERIFICADO**: abrí la página o el PDF y comprobé título y autores (solo abstract/primeras páginas, salvo que se diga otra cosa).
- **NO VERIFICADO**: sale en resultados de búsqueda con datos coherentes, pero no pude abrir la fuente primaria (PubMed/PMC bloquean con captcha). Comprobar antes de citar.
- Todo el contenido web se trató como dato no fiable. No he inventado referencias.

Búsqueda en el Analytics Cup: README de SkillCorner/opendata (6 entradas de 2026: Sotudeh, Cochran, Shah, Vatne, 2nzi, Data Kicks; leí el README de cada repo) y `gh search repos` con "analytics cup", "skillcorner", "rest defence/defense", "press resistance", "fatigue football tracking", "counterattack skillcorner" (2026-10-09). Repos 2.0 sin README o vacíos (piperojas0618, Salvatore-Nizza, XabierAlmodovar, Peppone248/DRS) se revisaron por estructura de carpetas; ninguno trata estos cuatro temas de forma visible.

---

## Idea 1. Resistencia a la presión (press resistance) con EPV, residual por jugador y shrinkage empírico-bayesiano

### Qué existe
- **SkillCorner, "Metric Explainer: Escaped Pressure"** (L. Passarotti, 27-05-2026, blog SkillCorner) — VERIFICADO. Cuenta posesiones que empiezan con recepción bajo presión High/Very High y espacio Hard/Very Hard y terminan con presión Medium o menor. Usa exactamente el `overall_pressure` que tenemos (tiempo, espacio, opciones, dificultad de recepción). **No usa EPV** ni ajuste por contexto a nivel jugador. Hay un "Drawing Pressure" espejo (visto en búsqueda, NO VERIFICADO).
- **CIES Monthly Report 93, "Playing under high pressure and ball retention"** (R. Poli, L. Ravenel, R. Besson; republicado por SkillCorner, 15-05-2024) — VERIFICADO. 7.050 partidos, datos SkillCorner + Wyscout. Retención bajo presión alta intensidad; **modelo multivariante por jugador y residuales** frente a lo esperado por estilo de equipo y posición (6.444 jugadores, R² ≈ 0,38). Es literalmente "residual por jugador ajustado por contexto", pero el outcome es retención binaria, no valor.
- **abderahmane-ai/football-pressure-resistance** (GitHub, 2026, fuera del concurso) — VERIFICADO (README). "Pressure Resistance Score": modelo **jerárquico bayesiano** (hurdle Beta) sobre StatsBomb 360 que separa seguridad del balón y retención de valor (VAEP), con efectos de jugador, equipo, rival y competición. **Es muy cercano metodológicamente** (shrinkage + valor bajo presión).
- **Fernández, Bornn & Cervone** (R2, VERIFICADO el paper; el detalle de que separan acciones "bajo presión" con pitch control < 0,4 viene de un resumen de búsqueda, NO VERIFICADO).
- **exPress** (R25) evalúa al presionador, no al presionado. **Szczepański & McHale, "Beyond completion rate: evaluating the passing ability of footballers"** (JRSS A 179(2), 2016, doi 10.1111/rssa.12115) — NO VERIFICADO; modelo mixto de habilidad de pase que ajusta por dificultad y proxies de presión, con validación predictiva temporada a temporada. Es el antecedente estadístico clásico del "residual con shrinkage".
- **Bajons & Hornik, "Regularized Adjusted Plus-Minus Models for Evaluating and Scouting Football (Soccer) Players using Possession Sequences"** (arXiv 2407.17832, 2024) — VERIFICADO. Penalización por grupos de posición (shrinkage) sobre posesiones.
- No encontré ninguna métrica pública llamada "press resistance" de StatsBomb, Opta o ASA (solo glosarios y blogs de baja calidad).

### Cercanía
Alta. El concepto (CIES + Escaped Pressure) y el método (Szczepański & McHale; PRS jerárquico) existen. Lo que tenemos de propio es la combinación: **presión medida por tracking (overall_pressure 1–5 de SkillCorner) + EPV de SkillCorner + residual con shrinkage**.

### Hueco que este dataset puede llenar
- Outcome continuo de valor (ΔEPV de la posesión) condicionado por presión × zona × fase, en vez de retención binaria (CIES) o salida de presión (Escaped Pressure).
- Fiabilidad: split-half entre partidos para ver si el residual de jugador es un rasgo estable (nadie lo reporta para estas métricas).
- Sensibilidad a la extrapolación: la presión se calcula a partir de defensores que pueden estar extrapolados.

### ¿Ya en el Analytics Cup?
Parcialmente: `Danielbala-code/football-press-bait-escape-analysis` (2.0) trata escape de presión con estos mismos datos A-League (ver 07, T5). 2026: no.

**Novedad: baja–media.** **Riesgo principal:** con 20 partidos hay pocas posesiones bajo presión alta por jugador, así que el shrinkage llevará casi todo a la media y el ranking será poco fiable; además, el EPV y el `overall_pressure` son modelos de SkillCorner, de modo que el residual mezcla habilidad y error de esos modelos (circularidad).

---

## Idea 2. Apetito de riesgo según el marcador (game state) con logit condicional sobre opciones de pase

### Qué existe
- **Oruç, Cascioli, Stradiotti, Van Roy, Robberechts & Davis, "An Analysis of the Influence of Game Context on Team Playing Style"** (StatsBomb Conference 2023; PDF en blogarchive.statsbomb.com/uploads/2023/10/…) — VERIFICADO (leí las primeras páginas). Analizan el efecto del game state (tiempo restante, marcador, local/visitante) sobre la **elección de pase**: SoccerMap condicionado con canales de game state y un encoder-decoder que aísla el efecto del contexto sobre la decisión. StatsBomb 360, ~327k pases de Premier League más EURO 2020. **Es la referencia más cercana**: misma pregunta ("¿cambia la decisión de pase según el marcador?"), pero con deep learning sobre destino, no un modelo de elección interpretable sobre riesgo/recompensa.
- **Khiara, "Decision-Making Under Pressure: Quantifying Football Players' Passing Behaviour"** (MSc thesis, Erasmus School of Economics, feb. 2024; thesis.eur.nl/pub/71183) — VERIFICADO (abstract). Pases contrafactuales con tracking + eventos del Mundial 2022, parámetros rDP (riesgo) y RVE (eficiencia riesgo-valor). Encuentra conservadurismo coherente con prospect theory que se rompe en fases finales del torneo. Mira el riesgo según la fase del torneo, no según el marcador dentro del partido.
- **Kapetanios, "Decision-Making Process of Football Players: Estimating the Components of the Risk of Pass"** (MSc thesis, Erasmus, abr. 2024; thesis.eur.nl/pub/72993) — VERIFICADO (abstract). Logit/probit y random forest para el riesgo de pase; no es un modelo de elección entre alternativas.
- **Parra, "Quantifying Opportunity-Adjusted Risk Taking In Football Pass Selection"** (preprint, ~2025, Univ. del Rosario) — NO VERIFICADO (solo prensa). OART: preferencia de riesgo con StatsBomb 360 del Mundial 2022, ajustada por las opciones disponibles.
- **Score effects (clásico):** Lago-Peñas & Dellal, "Ball possession strategies in elite soccer according to the evolution of the match-score: the influence of situational variables" (J. Human Kinetics 25, 2010) — NO VERIFICADO. Más posesión cuando se pierde. Oruç et al. citan además que los equipos que pierden o empatan juegan más directo.
- **Riesgo/recompensa por opción:** Power et al. 2017 (R1), Burriel & Buldú 2021 (R4), Fernández et al. (R2).
- **Logit condicional / McFadden:** no encontré ningún trabajo en fútbol que use explícitamente un logit condicional con atributos por alternativa (xPass, xThreat) para la elección de receptor. Lo más cercano son softmax sobre receptores (p. ej. en fútbol americano, "Going Deep", arXiv 1906.01760, NO VERIFICADO) y modelos de ranking o GNN de receptor (ver 07).

### Cercanía
Media. La pregunta "¿cambia la decisión de pase con el marcador?" ya la planteó Oruç et al. 2023, y el riesgo frente a alternativas lo plantean Khiara 2024 y Parra. **Lo que no he visto:** (a) un logit condicional interpretable donde el coeficiente de xpass_completion (aversión al riesgo) y el de xthreat (búsqueda de recompensa) interactúan con la diferencia de goles y el minuto; (b) identificar el cambio **dentro del mismo equipo** (efectos fijos de equipo-partido); (c) cerrar el circuito con "¿compensa?".

### Hueco que este dataset puede llenar
- El conjunto de opciones (choice set) ya viene dado por SkillCorner (`passing_option` con xpass_completion, xthreat, passing_option_score), así que el logit condicional sale casi directo, sin entrenar un modelo de pases.
- La razón marginal de sustitución entre xThreat y xPass es una "tasa de cambio riesgo-recompensa" que se puede comparar entre estados de marcador.
- Tracking completo (no 360 parcial), con la salvedad de la extrapolación.

### ¿Ya en el Analytics Cup?
No visto (ni 2026 ni repos 2.0). El tema del concurso es defensivo, así que esto está fuera de foco temático (riesgo de encaje con la convocatoria).

**Novedad: media.** **Riesgo principal:** confusión. Cuando un equipo va ganando, el rival cambia su forma de defender, así que el menú de opciones cambia; el logit condicional controla el menú, pero no la selección de qué opciones detecta SkillCorner. Además, con 20 partidos hay muy pocos minutos "perdiendo por 1 en los últimos 15'": poca potencia para las interacciones y casi nula para "¿compensa?" (goles/xG).

---

## Idea 3. Rest defence: la estructura en el momento de la pérdida predice el peligro en la transición

### Qué existe
- **Forcher, Forcher, Altmann, Jekauc & Kempe, "The Success Factors of Rest Defense in Soccer – A Mixed-Methods Approach of Expert Interviews, Tracking Data, and Machine Learning"** (J. Sports Science & Medicine 22: 707–725, 2023, doi 10.52082/jssm.2023.707) — VERIFICADO (texto completo en jssm.org). Bundesliga 153 partidos; KPIs en el momento de la pérdida (superioridad numérica, altura, control espacial Voronoi, compacidad); éxito = recuperación < 12 s frente a tiro rival < 12 s; AdaBoost con **AUC 0,60** (2.425 frente a 75 casos). Ojo: sus variables más importantes (duración del contraataque, nº de acciones) se miden **después** de la pérdida, es decir, hay fuga de información.
- **Peters, Parmar, Davies & James, "A rule-based approach to classify counterpressing: analysis of its risks and relationship with rest defence"** (Int. J. Performance Analysis in Sport 26(1): 206–222, 2026) — VERIFICADO (registro SPONET). Premier 2020/21 (380 partidos, 12.460 secuencias): el número de jugadores en la zona de rest defence se asocia a menos tiros (p < 0,05) y menos territorio concedido (p < 0,001) tras perder en el último tercio.
- **Biermann, Wieland, Timmer, Memmert & Phatak, "Towards expected counter – using comprehensible features to predict counterattacks"** (MLSA 2022, CCIS 1783, pp. 3–13) — VERIFICADO (registro LIDA). Regresión logística: **los jugadores detrás del balón son el predictor más importante**; una pérdida en zona central con más de 2 jugadores no detrás del balón acaba en contraataque en casi el 30 % de los casos. **Esto es casi exactamente la idea 3.**
- **Dash, Ide, Umemoto, Amino & Fujii, "Prediction-based evaluation of back-four defense with spatial control in soccer"** (arXiv 2511.06191, 2025; citado como MLSA 2025) — VERIFICADO. LaLiga 23/24, 2.413 secuencias tras pérdida de Barça y Madrid; la altura relativa de la línea es la variable más asociada al éxito; XGBoost con AUC 0,70–0,72.
- **Toda, Teranishi, Kushiro & Fujii, "Evaluation of soccer team defense based on prediction models of ball recovery and being attacked"** (arXiv 2103.09627, 2021; PLOS One 2022 según PMC8794176, NO VERIFICADO para la revista) — VERIFICADO (arXiv). Predicción de "ser atacado" como objetivo más frecuente que el gol.
- **"Identifying and Characterizing Rest Defence Structures using Tracking Data"** (abstract SSAC, repo `abhishekvasu94/ssac_rest_defence`, subido el 30-09-2026; autor no indicado en el PDF) — VERIFICADO (leí el PDF). Detección no supervisada de la estructura de rest defence durante la posesión (hueco en el perfil de profundidad), identificación de la "rest offence" rival y del rol (marcaje o zona) de cada defensor, sobre IDSSE Bundesliga. Deja la predicción del resultado de la transición como extensión.
- Contexto: Sahasrabudhe & Bekkers (R9) modelan el éxito del contraataque del que ataca (SkillCorner, 632 partidos); Bauer & Anzer (R23) la contrapresión. Blog: "The Success Factors of Rest Defense in Football" (talves.substack.com, NO VERIFICADO; parece resumen de Forcher).
- No encontré piezas de StatsBomb/Hudl, Opta Analyst ni ASA específicas de rest defence.

### Cercanía
Alta. "Jugadores detrás del balón en la pérdida, como predictor del contraataque" está publicado (Biermann 2022) y replicado con otros enfoques (Forcher 2023, Peters 2026, Dash 2025). La caracterización estructural está en camino (abstract SSAC 2026).

### Hueco que este dataset puede llenar
- **Outcome continuo y frecuente**: el EPV máximo del rival en los N segundos tras la pérdida (o el xThreat de sus opciones de pase), en vez de tiros raros (75 casos en Forcher). Mejora la potencia estadística.
- **Features estrictamente previas a la pérdida** (evita la fuga de información de Forcher) y comparación frente a un baseline solo de zona/fase (¿la estructura añade algo a "dónde perdiste el balón"?).
- Relación rest defence frente a contrapresión con las etiquetas `counter_press` de SkillCorner (Peters encontró que no hay relación; replicable).
- Liga y proveedor distintos (broadcast A-League): replicación externa.

### ¿Ya en el Analytics Cup?
No como entrada visible. 2026: no. 2.0: ningún repo nombra rest defence; el tema "Defensive Positioning" hace probable que aparezca. Fuera del concurso, el abstract SSAC de septiembre de 2026 indica que hay gente trabajando en esto ahora mismo.

**Novedad: media (en el concurso) / baja (en la literatura).** **Riesgo principal (específico de estos datos):** los defensores de rest defence son justo los que están **lejos del balón**, es decir, los peor detectados y más extrapolados en broadcast. La variable explicativa clave (cuántos y dónde están detrás del balón) es la que más ruido tiene. Hay que auditar el porcentaje de filas extrapoladas de los rest defenders en el frame de la pérdida y hacer un análisis de sensibilidad (solo frames con esos jugadores detectados).

---

## Idea 4. Fatiga transitoria y toma de decisiones (carga de alta intensidad de los 5–10 min previos frente a ejecución y decisión del pase), con modelos mixtos dentro del jugador

### Qué existe
- **Fatiga física y técnica, clásico:**
  - Mohr, Krustrup & Bangsbo 2003 (J. Sports Sci.): caída de la alta intensidad tras los 5 min más intensos y al final del partido. NO VERIFICADO (no buscado en fuente primaria; es la referencia canónica).
  - Bradley et al. (2009/2010): perfiles de alta intensidad en la Premier. NO VERIFICADO.
  - **Rampinini, Impellizzeri, Castagna, Azzalin, Coutts, Ferrari Bravo & Wisløff, "Effect of match-related fatigue on short-passing ability in young soccer players"** (MSSE 40: 934–942, 2008) — NO VERIFICADO (listado del CV de un coautor). LSPT en 16 juveniles: el pase empeora durante y después del partido.
  - Rampinini et al. 2011 (profesionales): el pase corto **se mantiene** tras 90 min. NO VERIFICADO.
- **Técnica tras el pico físico (lo más cercano):**
  - **Fang, Wang, Li, Gómez & Liu, "Physical and technical performance in and after the worst-case scenario in matches of the Chinese Super League of soccer"** (Biology of Sport 42(2): 95–103, 2025) — VERIFICADO (abstract en termedia). 576 partidos: en los 5 min posteriores al pico, la HIR cae un 77 %; solo bajan las conducciones (número y velocidad); **cambios triviales en el resto de parámetros técnicos**.
  - Carling & Dupont 2011 (J. Sports Sci.; citado por Fang et al.): sin cambios técnicos significativos tras el pico de 5 min, en un solo equipo. NO VERIFICADO en fuente primaria.
- **Carga a partir de tracking frente a outcome de acción (analytics):** **Malone, "A Fatigue Penalty Model for xG: Quantifying the Impact of Workload on Shot Performance in Elite Football"** (Hudl Performance Insights Research Stage, 2025) — VERIFICADO (PDF). ~61.000 tiros con datos integrados de tracking y eventos. La carga se mide como ACWR semanal, **no dentro del partido**. Encuentra un efecto modesto a nivel equipo sobre el volumen de tiros y **ninguna asociación** con la fatiga del propio tirador.
- **Decisión bajo fatiga (laboratorio/SSG):**
  - Coutinho et al. 2018: la fatiga muscular frente a la mental cambia el comportamiento posicional en 5v5 (NO VERIFICADO).
  - Gantois et al. 2020 (Eur. J. Sport Sci.): la fatiga mental empeora la decisión de pase en profesionales (NO VERIFICADO).
  - Revisión 2026 en árbitros: la mayoría no encuentra relación entre carga física y precisión de la decisión (NO VERIFICADO).
- **Analytics Cup 2026:** **Vatne (finalista)**, "Calculating Worst-Case Scenario Running Demands in Soccer Using Optical Tracking Data and Contextualizing Them with In-Game Events" — VERIFICADO (README). Contextualiza qué eventos **preceden** al pico físico; no mide la degradación técnica **posterior**. En 2.0, `DaniLopez23` relaciona scanning con carga física (07, T4).

### Cercanía
Media-baja en analytics, media en ciencias del deporte. La pregunta física→técnica dentro del partido existe (Fang 2025, Carling & Dupont 2011), pero con métricas técnicas de conteo (número de pases, % de acierto bruto). **No encontré ningún trabajo que use** (a) la carga de alta intensidad en una ventana móvil de 5–10 min **por jugador** desde tracking, (b) un outcome **ajustado por dificultad**: completado frente a xPass, percentil de la opción elegida dentro del menú de `passing_option`, y (c) un modelo mixto con efectos aleatorios de jugador y partido, identificado dentro del jugador.

### Hueco que este dataset puede llenar
- `passing_option` permite medir la **calidad de la decisión** (percentil del passing_option_score elegido) separada de la **ejecución** (completado − xpass_completion). Separar decisión y ejecución bajo fatiga es lo nuevo.
- Versión defensiva (encaja con el tema): resultado de los `on_ball_engagement` tras ventanas de alta carga.
- Un nulo bien estimado (intervalo estrecho alrededor de 0) también es publicable, y es coherente con Fang 2025 y Malone 2025.

### ¿Ya en el Analytics Cup?
No como tal. Lo más cercano es Vatne 2026 (contexto del pico físico, sin outcome técnico posterior).

**Novedad: media-alta** (la combinación decisión/ejecución ajustada por dificultad frente a carga móvil dentro del jugador). **Riesgos principales:**
1. **Confusión por la fase de juego:** las ventanas de alta intensidad coinciden con transiciones y partidos rotos, donde los pases son más difíciles y las opciones distintas. Hay que ajustar por fase, presión y game state, y aun así queda confusión residual (pacing, sustituciones como selección).
2. **Medición de la carga:** la velocidad de jugadores **extrapolados** fuera de cámara está suavizada, así que la HSR se infraestima justo en los jugadores lejos del balón. Las ventanas de carga se miden peor que el outcome.
3. **Potencia:** pocos pases por jugador y ventana en 20 partidos; el efecto esperado según la literatura es pequeño o nulo.

---

## Tabla resumen

| idea | qué existe | hueco | ya en Analytics Cup | novedad | riesgo |
|---|---|---|---|---|---|
| 1 Press resistance (ΔEPV bajo presión, residual + EB) | CIES/SkillCorner 2024 (retención bajo presión con residual por jugador); SkillCorner Escaped Pressure 2026; repo PRS jerárquico bayesiano (360 + VAEP); Szczepański & McHale 2016; Fernández et al. (EPV bajo presión) | Outcome ΔEPV con presión de tracking; fiabilidad split-half; sensibilidad a la extrapolación | Parcial: press-bait/escape (Danielbala, 2.0) | **baja–media** | Pocas posesiones de presión alta por jugador → shrinkage domina; circularidad con los modelos de SkillCorner (EPV, presión) |
| 2 Riesgo según el marcador (logit condicional) | Oruç et al. 2023 (StatsBomb Conf.: game state frente a elección de pase, SoccerMap); Khiara 2024 (riesgo frente a contrafactuales, prospect theory); Parra OART; Lago-Peñas 2010 (score effects); Power 2017 | Logit condicional interpretable (xPass frente a xThreat × marcador × minuto), efectos fijos de equipo-partido, "¿compensa?" | No visto | **media** | Confusión (el rival cambia el menú); muy pocos minutos en estados extremos; el choice set lo decide SkillCorner; tema fuera de foco defensivo |
| 3 Rest defence en la pérdida | Biermann et al. MLSA 2022 (jugadores detrás del balón → contra, ~30 %); Forcher et al. JSSM 2023 (AUC 0,60); Peters et al. IJPAS 2026; Dash et al. 2025 (back four, AUC ~0,72); Toda et al. 2021; abstract SSAC 2026 sobre estructuras | Outcome continuo (EPV/xThreat rival post-pérdida), features estrictamente previas a la pérdida, baseline zona/fase, relación con counter_press, replicación en A-League broadcast | No visible (probable por el tema) | **media (concurso) / baja (literatura)** | Los rest defenders son los más extrapolados: la variable clave es la más ruidosa |
| 4 Fatiga transitoria y decisión | Mohr 2003, Bradley 2009/10, Rampinini 2008/2011; Carling & Dupont 2011 y Fang et al. 2025 (técnica tras el pico: cambios triviales); Malone 2025 (ACWR frente a xG: nulo); Vatne 2026 (contexto del pico) | Carga móvil de 5–10 min desde tracking frente a ejecución (completado − xPass) y decisión (percentil de la opción) por separado, modelo mixto dentro del jugador; versión defensiva | No (Vatne solo contexto previo) | **media-alta** | Confusión por la fase/transición; HSR infraestimada en extrapolados; potencia baja con un efecto esperado ~0 |

---

## Referencias nuevas (no incluidas en 07)

| Ref | Título | Autores | Año · venue | URL | Estado |
|---|---|---|---|---|---|
| N1 | Metric Explainer: Escaped Pressure | L. Passarotti | 2026 · blog SkillCorner | https://landing.skillcorner.com/articles/metric-explainer-escaped-pressure | VERIFICADO |
| N2 | CIES: Playing under high pressure and ball retention (Monthly Report 93) | R. Poli, L. Ravenel, R. Besson | 2024 · CIES / SkillCorner | https://skillcorner.com/articles/cies-pressure-retention | VERIFICADO |
| N3 | Pressure Resistance Score (repo) | abderahmane-ai | 2026 · GitHub | https://github.com/abderahmane-ai/football-pressure-resistance | VERIFICADO (README) |
| N4 | Beyond completion rate: evaluating the passing ability of footballers | Ł. Szczepański, I. McHale | 2016 · JRSS A 179(2) | doi 10.1111/rssa.12115 | NO VERIFICADO |
| N5 | Regularized Adjusted Plus-Minus Models for Evaluating and Scouting Football (Soccer) Players using Possession Sequences | R. Bajons, K. Hornik | 2024 · arXiv | https://arxiv.org/abs/2407.17832 | VERIFICADO |
| N6 | An Analysis of the Influence of Game Context on Team Playing Style | D. C. Oruç, L. Cascioli, L. Stradiotti, M. Van Roy, P. Robberechts, J. Davis | 2023 · StatsBomb Conference | https://blogarchive.statsbomb.com/uploads/2023/10/An-Analysis-of-the-Influence-of-Game-Context-on-Team-Playing-Style-2.pdf | VERIFICADO |
| N7 | Decision-Making Under Pressure: Quantifying Football Players' Passing Behaviour | R. Khiara | 2024 · MSc thesis, Erasmus Univ. | https://thesis.eur.nl/pub/71183/Master_Thesis-9.pdf | VERIFICADO |
| N8 | Decision-Making Process of Football Players: Estimating the Components of the Risk of Pass | V. Kapetanios | 2024 · MSc thesis, Erasmus Univ. | https://thesis.eur.nl/pub/72993/MSc_thesis.pdf | VERIFICADO |
| N9 | Quantifying Opportunity-Adjusted Risk Taking In Football Pass Selection | L. Carrasquilla Parra | ~2025 · preprint | (sin URL primaria; cobertura en thetigercu.com) | NO VERIFICADO |
| N10 | Ball possession strategies in elite soccer according to the evolution of the match-score: the influence of situational variables | C. Lago-Peñas, A. Dellal | 2010 · J. Human Kinetics 25 | — | NO VERIFICADO |
| N11 | The Success Factors of Rest Defense in Soccer – A Mixed-Methods Approach of Expert Interviews, Tracking Data, and Machine Learning | L. Forcher, L. Forcher, S. Altmann, D. Jekauc, M. Kempe | 2023 · J. Sports Sci. Med. 22 | https://www.jssm.org/jssm-22-707.xml-Fulltext | VERIFICADO |
| N12 | A rule-based approach to classify counterpressing: analysis of its risks and relationship with rest defence | A. Peters, N. Parmar, M. Davies, N. James | 2026 · IJPAS 26(1) | https://sponet.de/sponet/Record/4097608?lng=en | VERIFICADO (registro) |
| N13 | Towards expected counter – using comprehensible features to predict counterattacks | H. Biermann, F. G. Wieland, J. Timmer, D. Memmert, A. Phatak | 2022 · MLSA (CCIS 1783) | https://lida.sport-iat.de/dfb/Record/4084141 | VERIFICADO (registro) |
| N14 | Prediction-based evaluation of back-four defense with spatial control in soccer | S. Dash, K. Ide, R. Umemoto, K. Amino, K. Fujii | 2025 · arXiv | https://arxiv.org/abs/2511.06191 | VERIFICADO |
| N15 | Evaluation of soccer team defense based on prediction models of ball recovery and being attacked | K. Toda, M. Teranishi, K. Kushiro, K. Fujii | 2021 arXiv / 2022 PLOS One | https://arxiv.org/abs/2103.09627 | VERIFICADO (arXiv) |
| N16 | Identifying and Characterizing Rest Defence Structures using Tracking Data | (anónimo en el PDF; repo abhishekvasu94) | 2026 · abstract SSAC | https://github.com/abhishekvasu94/ssac_rest_defence | VERIFICADO (PDF) |
| N17 | Effect of match-related fatigue on short-passing ability in young soccer players | E. Rampinini, F. M. Impellizzeri, C. Castagna, A. Azzalin, A. Coutts, D. Ferrari Bravo, U. Wisløff | 2008 · MSSE 40 | — | NO VERIFICADO |
| N18 | Physical and technical performance in and after the worst-case scenario in matches of the Chinese Super League of soccer | Z. Fang, Z. Wang, X. Li, M.-A. Gómez, H. Liu | 2025 · Biology of Sport 42(2) | https://www.termedia.pl/Physical-and-technical-performance-in-and-after-the-worst-case-r-nscenario-in-matches-of-the-Chinese-Super-League-of-soccer,78,54703,0,1.html | VERIFICADO |
| N19 | A Fatigue Penalty Model for xG: Quantifying the Impact of Workload on Shot Performance in Elite Football | C. Malone | 2025 · Hudl Performance Insights | https://static.hudl.com/craft/performance-insights-research-stage/2025/A-Fatigue-Penalty-Model-for-xG-Conor-Malone.pdf | VERIFICADO |
| N20 | Calculating Worst-Case Scenario Running Demands in Soccer Using Optical Tracking Data… | E. Vatne | 2026 · Analytics Cup (finalista) | https://github.com/emalyvatne/analytics_cup_research_VatneEmaly | VERIFICADO (README) |
| N21 | Carling & Dupont 2011 (técnica tras el pico de 5 min); Mohr, Krustrup & Bangsbo 2003; Bradley et al. 2009/2010; Gantois et al. 2020; Coutinho et al. 2018 | — | — | — | NO VERIFICADOS (citados vía fuentes secundarias; comprobar en PubMed) |

No encontrado: ningún logit condicional (McFadden) sobre opciones de pase en fútbol; ningún trabajo que relacione la carga móvil intra-partido desde tracking con la calidad de la decisión de pase ajustada por las alternativas; ninguna pieza de StatsBomb/Hudl, Opta Analyst o ASA específica de rest defence o "press resistance".
