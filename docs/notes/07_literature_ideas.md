# 07 · Estado del arte y huecos aprovechables (revisión bibliográfica, 2026-10-09)

Contexto: PySport x SkillCorner Analytics Cup 2.0 (fútbol, tema que circula como "Defensive Positioning"; ver `04_rules_and_past_entries.md`). Datos: tracking broadcast A-League 2024/25 a 10 fps (~43 % de filas de jugador extrapoladas fuera de cámara), Dynamic Events (player_possession, passing_option con xpass_completion / xthreat / passing_option_score / peak_passing_option_frame, off_ball_run, on_ball_engagement con pressing / counter_press / recovery_press), fases de juego, EPV y pose 3D (29 articulaciones, 25 fps) para 2 partidos.
Nota: el README de github.com/SkillCorner/opendata (leído hoy) sigue diciendo "10 matches"; el usuario habla de 20. Confirmar en local.

Cómo leer las etiquetas:
- **VERIFICADO**: abrí la página del abstract (arXiv, Sloan, StatsBomb, etc.) y comprobé título y autores. Solo comprobé el abstract, no leí el paper entero.
- **NO VERIFICADO**: la referencia sale en resultados de búsqueda con datos coherentes, pero la página dio 403, no se pudo leer, o no la abrí. Verificar antes de citarla.
- Todo el contenido web se trató como dato no fiable. No me he inventado ninguna referencia; si algo no lo encontré, lo digo.

Entradas previas consultadas: las 6 finalistas de 2026 (Shah, Sotudeh, Cochran, Vatne, Data Kicks, 2nzi; listadas en el README de SkillCorner/opendata, "PySport competition results") y los repos 2.0 visibles en GitHub (búsqueda `gh search repos "analytics cup"` y `skillcorner`, 2026-10-09).

---

## T1. Calidad de la decisión de pase (pase elegido frente a alternativas)

### Estado del arte
- **Riesgo/recompensa por pase con tracking.** Power, Ruiz, Wei & Lucey (KDD 2017) separan el riesgo (probabilidad de completar) de la recompensa (probabilidad de generar ocasión), usando tracking de dos temporadas. Es el origen de la valoración "risk-aware" de pases.
- **EPV descompuesto con superficies de pase.** Fernández, Bornn & Cervone (2019 en Sloan; versión extendida en Machine Learning 2021, arXiv 2011.09426) descomponen el EPV en componentes: probabilidad de éxito del pase, valor si sale bien y valor si sale mal (turnover). Así evalúan acciones reales **y potenciales**. SoccerMap (Fernández & Bornn, ECML-PKDD 2020) da las superficies de probabilidad, de selección y de valor esperado del pase. **Esta es la respuesta a "¿quién hizo el valor con coste de pérdida?"**: Power et al. 2017 (riesgo y recompensa) y sobre todo el EPV de Fernández et al., que incluye explícitamente el valor esperado si se pierde el balón.
- **Decisión frente a alternativas.** Burriel & Buldú (StatsBomb Conf. 2021) definen parámetros de decisión de riesgo y de ganancia con EPV sobre 360 (solo verifiqué título y autores). Van Roy et al. ("Leaving Goals on the Pitch", Sloan 2021) evalúan la decisión de tirar frente a pasar. Robberechts, Van Roy & Davis (un-xPass, KDD 2023) puntúan como "creativo" un pase que se aparta de la elección típica y rinde más que ella, combinando probabilidad de destino, éxito y valor (usa StatsBomb 360, no tracking).
- **Disponibilidad del receptor.** Dick, Link & Brefeld (DMKD 2022) definen la disponibilidad como la probabilidad de que un pase llegue sin intercepción, agregando dinámica del balón, movimiento de los jugadores y habilidad del pasador (58 partidos).
- **Destino óptimo con RL.** "Towards maximizing expected possession outcome in soccer" (IJSSC 2024; los autores Rahimian, Van Haaren y Toka **no están confirmados**) usa deep RL sobre tracking para recomendar el destino óptimo del balón.
- **GNN.** Sahasrabudhe & Bekkers (Sloan 2023) usan GNN sobre tracking SkillCorner para el éxito de contraataques. Más reciente: DEFCON (Kim et al., arXiv 2512.10355, 2025) usa GAT para estimar el éxito y el valor de cada opción de ataque. **Monte Carlo Pass Search** (Kang & Narasimhan, CVSports@CVPR 2026, arXiv 2606.11120) genera pases contrafactuales con un world model de trayectorias y puntúa el "execution surplus" de cada pase real frente a sus variantes.
- **Lo que trae SkillCorner.** El propio dataset ya incluye xpass_completion, xthreat y passing_option_score por opción, es decir, un modelo de opciones de pase hecho por SkillCorner.

### Hueco con estos datos
Comparar el pase elegido con las opciones ya está muy trabajado. Lo nuevo no sería el concepto, sino:
- (a) validar o calibrar el `passing_option_score` de SkillCorner frente a lo que el jugador realmente elige y lo que realmente pasa;
- (b) propagar la incertidumbre del tracking extrapolado (el 43 % fuera de cámara) a la puntuación de la decisión. Nadie lo ha hecho en fútbol; el repo de baloncesto `gordondiair/shotchoice` lo hace para tiros;
- (c) darle la vuelta defensiva: cuánto valor de opción quita la defensa (enlaza con T6, que es el tema del concurso).

### ¿Ya hecho en el Analytics Cup?
- 2026: ningún finalista hizo calidad de decisión de pase.
- 2.0: `JeremyBetz/defensive-network-disruption` (opciones de pase del portador frente a la posición defensiva, con un ranking del receptor real) es la entrada más cercana y la más rigurosa. En baloncesto, `gordondiair/shotchoice` compara tirar frente a pasar con incertidumbre. **Novedad baja** si se plantea como "pase elegido frente a alternativas".

---

## T2. Timing del pase (cuándo se suelta frente al momento óptimo)

### Estado del arte
- **"Valuing La Pausa: Quantifying Optimal Pass Timing Beyond Speed"** (Lee, Jo, Hong, Bauer & Ko, MIT Sloan SSAC 2026). Define PAUSA: separa la decisión en *temporal judgment* y *spatial selection* con OBSO, y compara el valor en el momento del pase con el máximo alcanzable en una ventana temporal. Concluye que correlaciona con el rendimiento del equipo mejor que las métricas de velocidad. **Esto cubre casi exactamente la idea de "release time frente a óptimo".**
- "Right Move, Right Time" (Iwashita, …, Fujii, arXiv 2603.06585, 2026): plataforma multideporte con evaluaciones espaciales que tienen en cuenta el timing, incluido cuándo arrancar un desmarque.
- Tecnicismos previos: la sincronización de pases entre eventos y tracking (Biermann et al., Sci. Rep. 2023, NO VERIFICADO) es un requisito para medir el tiempo de liberación.

### Hueco con estos datos
PAUSA usa OBSO sobre tracking completo (Bundesliga/DFL). Aquí hay dos cosas propias:
- `peak_passing_option_frame` de SkillCorner, que da directamente el frame en que cada opción alcanza su pico. Con él se puede medir el retraso entre el pico y la liberación sin construir OBSO;
- pose 3D: si la preparación del golpeo (postura) se adelanta o se retrasa respecto al pico.

También queda abierta la versión defensiva: cuánto tarda la defensa en cerrar la ventana de la opción. Hay que citar PAUSA y presentarlo como replicación o extensión en broadcast, no como algo inédito.

### ¿Ya hecho en el Analytics Cup?
No encontré ninguna entrada (2026 ni 2.0 visibles) sobre timing del pase. **Novedad media** en el concurso, **baja** en la literatura (PAUSA, 2026).

---

## T3. Valor del apoyo sin balón (off-ball support / runs)

### Estado del arte
- Spearman (Sloan 2018, "Beyond Expected Goals"): OBSO, que combina pitch control, probabilidad de transición y de tiro.
- Fernández & Bornn (Sloan 2018, "Wide Open Spaces"): ocupación y generación de espacio (SOG/SGG).
- Llana, Burriel, Madrero & Fernández (arXiv 2204.02313, 2022): contextualizan las carreras de alta intensidad y les asignan valor con un modelo de posesión.
- Hay más trabajo (charla "Off-Ball Run Value" con estado contrafactual sin carrera; un paper en PLOS ONE sobre valor de carreras), visto solo en búsqueda, NO VERIFICADO.
- SkillCorner ya entrega `off_ball_run` categorizado.

### Hueco con estos datos
Es un tema maduro. Un hueco posible es el apoyo que **no** es carrera (quedarse quieto en la sombra correcta) y su atribución bajo incertidumbre del tracking extrapolado. Novedad limitada.

### ¿Ya hecho en el Analytics Cup?
**Sí.** Cochran (finalista 2026) modeló desmarques con un GNN y optimización de ruta. Además existe `reagangonzales/skillcorner_off_ball_runs_CMSAC2026` (CMSAC, README vacío). **Novedad baja.**

---

## T4. Scanning, orientación corporal y engaño (disguise)

### Estado del arte
- **Jordet, Bloomfield & Heijmerikx** (Sloan 2013, "The hidden foundation of field vision in EPL soccer players"): 118 jugadores y 1.279 situaciones. Escanear más se asocia con mayor acierto en el pase.
- **Jordet et al. 2020** (Frontiers in Psychology, 27 jugadores, 9.574 posesiones): el efecto es positivo pero pequeño, y depende del contexto (NO VERIFICADO; no abrí la página).
- **Orientación automática desde vídeo.**
  - Arbués-Sangüesa et al. (CVPR CVSports 2020, arXiv 2004.07209): la orientación corporal por pose mejora la factibilidad del pase y el EPV.
  - "Always Look on the Bright Side of the Field" (arXiv 2003.00943): mediana de error de unos 27°.
  - "Learning Football Body-Orientation as a Matter of Classification" (arXiv 2106.00359): error menor de 12° frente a wearables.
  - Honda et al. (CVPRW 2022): predicción del receptor usando vídeo.
  - Estos tres últimos son NO VERIFICADO.
- **Engaño o disguise:** **no encontré ningún trabajo** que mida cuantitativamente la orientación engañosa del pasador (la orientación indica A y el pase va a B). La orientación siempre se usa como restricción de factibilidad, no como señal fingida.

### Hueco con estos datos
- Detectar el scanning (giros de cabeza) desde pose 3D a 25 fps está poco hecho y es factible aquí.
- "Disguise" es un hueco real: mide la discrepancia entre orientación (pelvis/hombros/cabeza) y dirección del pase, y si esa discrepancia retrasa la reacción defensiva (tiempo de reacción del defensor más cercano en el tracking) o mejora el xpass realizado.
- Limitaciones fuertes: solo 2 partidos con pose (muestra pequeña), y la cabeza desde broadcast es ruidosa.

### ¿Ya hecho en el Analytics Cup?
- **Scanning: sí, en 2.0.** `DaniLopez23/skillcorner-analytics-cup-2027` detecta scanning a partir de pose y orientación antes de la recepción y lo relaciona con la carga física y la presión.
- `robertsoliva/skillcorner-analytics-cup` hace similitud biomecánica de jugadores con la pose. `analytics-2027/analytics` hace un replay 3D con vista POV.
- Disguise o engaño: no visto. **Scanning con novedad baja; disguise con novedad alta**, pero con riesgo de muestra.

---

## T5. Pressing y contrapresión (detección y evaluación)

### Estado del arte
- Andrienko et al. (DMKD 2017, "Visual analysis of pressure in football"): modelo de presión sobre el portador con DFL a 25 Hz.
- Bauer & Anzer (DMKD 2021, "Data-driven detection of counterpressing in professional football"): XGBoost con 134 features, más de 20.000 transiciones etiquetadas, AUC 0,874 y 6 temporadas de Bundesliga.
- Bekkers (arXiv 2501.04712, 2024/25, "Pressing Intensity"): probabilidad de intercepción frame a frame, implementada en unravelsports.
- Lee, Jo, Hong, Bauer & Ko (Sloan 2026, "exPress"): Expected Pressing Value con 360.
- Bojinov & Bornn ("The Pressing Game: Optimal Defensive Disruption in Soccer", Sloan): mapas de disrupción defensiva por equipo. Página verificada; el año no figura en ella, creo que es 2016.
- Hay más trabajo visto solo en búsqueda (NO VERIFICADO): "Player Pressure Map" (arXiv 2401.16235); un estudio en Bundesliga con modelo lineal mixto; el proyecto CMU SURE 2025 "Forced Turnover" con tracking SkillCorner MLS.

### Hueco con estos datos
El tema está **saturado**. Además, SkillCorner ya etiqueta pressing, counter_press y recovery_press, así que la detección no aporta. Solo quedaría evaluar la *calidad* del press en términos de opciones suprimidas (ver T6), no si hubo press.

### ¿Ya hecho en el Analytics Cup?
**Sí.** En 2.0, `Danielbala-code/football-press-bait-escape-analysis` (press-bait, escape y trampa de presión con A-League), y la lista de ideas de `lollokomotiv` incluye "pressing vs holding". En 2026, Vatne relacionó el pressing con los picos físicos. **Novedad baja.**

---

## T6. Supresión defensiva de opciones (líneas de pase, cover shadows)

### Estado del arte
- Cascioli, Wang et al. (KU Leuven, Hudl Performance Insights 2025, "Quantifying Off-Ball Defensive Impact through Cover Shadows") valoran el bloqueo de líneas de pase con 360. Afirman que nadie lo había cuantificado explícitamente antes (NO VERIFICADO, el PDF dio 403; lo vi en resultados de búsqueda).
- Bischofberger, Ma, Bauer, Arnsmeyer & Baca (arXiv 2606.19931, 2026, "Blame is easier than praise"): atribuyen a cada defensor los cambios de expected threat mediante *defensive pressure areas*, con un protocolo de validación con proxies. La "culpa" funciona mejor que el "mérito".
- Kim et al. (DEFCON, arXiv 2512.10355): GAT que reparte crédito defensivo según cuánto baja el EPV del rival, con Eredivisie.
- Van Roy, Robberechts & Davis ("Optimally Disrupting Opponent Build-ups", StatsBomb 2021).
- Bojinov & Bornn ("The Pressing Game").
- En la línea de Shah 2026 (optimización de posiciones), "A Machine Learning Framework for Off Ball Defensive Role and Performance Evaluation" (arXiv 2601.00748, NO VERIFICADO).

### Hueco con estos datos
SkillCorner da, por opción de pase, `xpass_completion`, `xthreat` y `passing_option_score` en cada posesión. Eso permite definir la **supresión de opciones** como la caída del valor máximo o la entropía del menú de opciones atribuible a cada defensor (contrafactual quitándolo o desplazándolo), sin entrenar un modelo propio de pases.

Lo que no veo hecho:
- (i) hacerlo con las opciones de un proveedor como referencia y medir su fiabilidad;
- (ii) separar lo que suprime un defensor visible frente a uno extrapolado;
- (iii) relacionarlo con el timing (T2): cuánto tarda la defensa en cerrar la opción pico.

Cuidado: Bischofberger 2026 y DEFCON 2025 ya hacen el reparto de crédito defensivo con EPV. Hay que citarlos y diferenciarse por la granularidad (opción a opción) y por la honestidad sobre la incertidumbre.

### ¿Ya hecho en el Analytics Cup?
**Parcialmente y con fuerza.**
- `JeremyBetz/defensive-network-disruption` (2.0) mide cómo la defensa reconfigura las opciones del portador (MRR 0,487 a 0,586).
- `ahmadelbabaa/analytics-cup-2` hace auditoría de marcajes.
- Shah (ganador 2026) optimizó posiciones defensivas con pitch control ponderado por xT.
- **Novedad media-baja:** es la zona del tema del concurso y está concurrida.

---

## T7. Imputación de jugadores fuera de cámara (broadcast)

### Estado del arte
- Le, Carr, Yue & Lucey (Sloan 2017, "Data-Driven Ghosting using Deep Imitation Learning") son el antecedente del "ghosting" (NO VERIFICADO; la página de Sloan y la de Disney aparecen en búsqueda).
- **Omidshafiei et al.** (DeepMind + Liverpool, Scientific Reports 2022, "Multiagent off-screen behavior prediction in football"; preprint arXiv 2106.04219): Graph Imputer (GN + VAE, bidireccional) con un modelo de cámara proyectiva simulada y 105 partidos de EPL propietarios. Da una **distribución** de trayectorias (NO VERIFICADO; lo vi en búsqueda, no abrí PMC).
- **MIDAS** (Choi, Kim, Lee, Jeong, Kim, Yoon & Ko, ECML-PKDD 2025, arXiv 2408.10878): Set Transformer con acumulación de derivadas. Incluye un escenario de oclusión por cámara y usos posteriores (distancia, probabilidad de pase).
- **TranSPORTmer** (Capellera et al., ACCV 2024, arXiv 2410.17785): un transformer unificado para forecasting, imputación e inferencia del balón.
- **Choi 2026** (arXiv 2607.11548, "Training-Free Off-Screen Player Imputation for Broadcast-Based Spatial Football Analytics"): benchmark abierto con un viewport broadcast simulado sobre Metrica (3 partidos). Muestra que ignorar a los jugadores fuera de cámara infla el error de pitch control y que el "role-anchored centroid voting" reduce a la mitad el error en la zona oculta (mediana de 3,3 a 8,9 m en oclusiones de 9,6 s o menos).
- **Validación de SkillCorner:** no encontré ningún estudio público independiente que valide específicamente las posiciones **extrapoladas** de SkillCorner. Hay un test interno de SkillCorner sobre la posición de cámara (Sunderland) y la marca FIFA Basic (EPTS), pero sin cifras de extrapolación.

### Hueco con estos datos
- No hay ground truth fuera de cámara, pero sí hay un **"sintético interno"**: tomar tramos en los que un jugador está detectado, ocultarlo artificialmente con el polígono de cámara de otro frame y comparar contra la extrapolación (o contra un imputador propio). Es exactamente la metodología de Choi 2026 y de Omidshafiei, pero sobre datos broadcast reales.
- Lo más valioso para el concurso es **propagar la incertidumbre de la extrapolación a las métricas defensivas** (¿cambia el ranking de defensores si se excluyen o ponderan las filas extrapoladas?). No lo he visto en fútbol. El análogo en baloncesto, `gordondiair/shotchoice`, propaga la incertidumbre del tracking, pero es otro deporte.

### ¿Ya hecho en el Analytics Cup?
No como tema central. JeremyBetz tiene "accessibility proxy only" y otros caveats, pero no cuantifica el efecto de la extrapolación. **Novedad media-alta como capa de robustez** (no como modelo de imputación nuevo, que exigiría más datos).

---

## T8. Forecasting de trayectorias multiagente (deep learning)

### Estado del arte
- FootBots (Capellera et al., ICIP 2024, arXiv 2406.19852): transformer con atención temporal y social desacopladas, y predicción condicionada al balón.
- TranSPORTmer (ACCV 2024).
- GraN-MA (arXiv 2106.00173, graph + multi-head attention, NO VERIFICADO).
- Graph Imputer (2022).
- Monte Carlo Pass Search (2026) adapta SMART, un generador autoregresivo de tokens que viene de la conducción autónoma, como world model con datos Bundesliga con balón 3D.
- Cochran (finalista 2026) hizo un TemporalRunnerGNN.

**Escala de datos:**
- Graph Imputer: 105 partidos EPL.
- Sahasrabudhe & Bekkers: 632 partidos (20.863 frames de contra).
- Bauer & Anzer: 97 partidos etiquetados más 6 temporadas.
- No hay una cifra canónica de "datos necesarios". Los trabajos de transformer/GNN usan del orden de 100 o más partidos (FootBots no da el tamaño en el abstract).

### Hueco con estos datos
Con 10 a 20 partidos y un 43 % de filas extrapoladas, entrenar un modelo de trayectorias competitivo no es creíble, y además se estaría aprendiendo en parte el extrapolador de SkillCorner. Lo útil sería, como mucho, un baseline físico o de velocidad constante para contrafactuales a corto plazo (≤1–2 s). **No recomendable** como eje.

### ¿Ya hecho en el Analytics Cup?
Sí: Cochran 2026 (GNN más Transformer, evaluación débil). **Novedad baja** y riesgo técnico alto.

---

## Tabla resumen

| tema | estado del arte | hueco aprovechable con estos datos | ¿ya hecho en Analytics Cup? | fuentes verificadas |
|---|---|---|---|---|
| T1 Decisión de pase | Muy maduro: risk/reward (Power 2017), EPV con superficies y coste de pérdida (Fernández 2019/2021, SoccerMap 2020), un-xPass 2023, disponibilidad (Dick 2022), contrafactuales MCPS 2026, GNN (DEFCON 2025) | Validar o calibrar `passing_option_score` de SkillCorner; incertidumbre por extrapolación; versión defensiva (T6) | Sí, cerca: JeremyBetz (2.0); shotchoice (baloncesto) | 2011.09426, 2010.10202, Leaving Goals (Sloan), Burriel & Buldú (título), GNN counterattacks, 2512.10355, 2606.11120 |
| T2 Timing del pase | PAUSA (Sloan 2026) ya cuantifica el momento óptimo con OBSO; Right Move Right Time 2026 | `peak_passing_option_frame` para medir el retraso respecto al pico sin OBSO; preparación vista en la pose; cierre defensivo de la ventana | No visto | La Pausa (Sloan), 2603.06585 |
| T3 Apoyo sin balón | Maduro: OBSO 2018, Wide Open Spaces 2018, Llana 2022 | Poco: apoyo estático y robustez a la extrapolación | Sí: Cochran 2026; repo CMSAC sobre runs | Wide Open Spaces (Sloan, título), 2204.02313 |
| T4 Scanning / orientación / disguise | Scanning manual (Jordet 2013/2020); orientación desde vídeo (2020–21); disguise: **nada encontrado** | Scanning desde pose 3D; **disguise** (orientación frente a dirección del pase y efecto en la reacción defensiva); solo 2 partidos | Scanning: sí (DaniLopez23, 2.0). Disguise: no | Jordet 2013 (Sloan), 2004.07209 |
| T5 Pressing | Saturado: Andrienko 2017, Bauer & Anzer 2021, Pressing Intensity 2025, exPress 2026 | Casi nada; SkillCorner ya etiqueta el pressing | Sí: press-bait (2.0), Vatne 2026 | 2501.04712, exPress (Sloan), The Pressing Game (Sloan) |
| T6 Supresión de opciones | Cover shadows 2025, Blame-is-easier 2026, DEFCON 2025, disrupción de build-up 2021 | Supresión opción a opción con las opciones de SkillCorner; visible frente a extrapolado; enlace con el timing | Sí, fuerte: JeremyBetz, ahmadelbabaa (2.0), Shah 2026 | 2606.19931, 2512.10355, Disrupting Build-ups (título, StatsBomb 2021) |
| T7 Imputación fuera de cámara | Ghosting 2017, Graph Imputer 2022, MIDAS 2025, TranSPORTmer 2024, Choi 2026 (sin entrenamiento, Metrica). Ninguna validación pública de la extrapolación de SkillCorner | Ocultación sintética sobre frames detectados para estimar el error de la extrapolación; **propagar la incertidumbre a las métricas defensivas** | No | 2607.11548, 2408.10878, 2410.17785 |
| T8 Forecasting de trayectorias | FootBots 2024, TranSPORTmer 2024, MCPS/SMART 2026; usan del orden de 100 o más partidos | Solo baselines físicos a corto plazo; no entrenar modelos grandes | Sí: Cochran 2026 | 2406.19852, 2410.17785, 2606.11120 |

---

## Lista de referencias

| Ref | Título exacto | Autores | Año · venue | URL/DOI | Qué hace | Estado |
|---|---|---|---|---|---|---|
| R1 | Not All Passes Are Created Equal: Objectively Measuring the Risk and Reward of Passes in Soccer from Tracking Data | P. Power, H. Ruiz, X. Wei, P. Lucey | 2017 · KDD | https://doi.org/10.1145/3097983.3098051 | Valora los pases en dos dimensiones (riesgo y recompensa) con tracking de dos temporadas | NO VERIFICADO (ACM dio 403; datos coherentes en varias fuentes) |
| R2 | A framework for the fine-grained evaluation of the instantaneous expected value of soccer possessions | J. Fernández, L. Bornn, D. Cervone | 2020 arXiv / 2021 Machine Learning | https://arxiv.org/abs/2011.09426 · doi 10.1007/s10994-021-05989-6 | EPV descompuesto en componentes (éxito, valor si sale bien o mal) con superficies de pase por deep learning | VERIFICADO |
| R3 | SoccerMap: A Deep Learning Architecture for Visually-Interpretable Analysis in Soccer | J. Fernández, L. Bornn | 2020 · ECML-PKDD ADS | https://arxiv.org/abs/2010.10202 | Red totalmente convolucional que da superficies de probabilidad, selección y valor del pase; riesgo por jugador | VERIFICADO |
| R4 | The quest for the right pass: Quantifying player's decision making | J. M. Buldú, B. Burriel | 2021 · StatsBomb Conference | https://blogarchive.statsbomb.com/news/statsbomb-conference-2021-research-papers/ | Parámetros de decisión de riesgo y ganancia con EPV y 360 (contenido según fuente secundaria) | VERIFICADO (título y autores); contenido NO VERIFICADO |
| R5 | un-xPass: Measuring Soccer Player's Creativity | P. Robberechts, M. Van Roy, J. Davis | 2023 · KDD (pp. 4768–4777) | https://lirias.kuleuven.be/retrieve/715497 | Creative Decision Rating: pase atípico que rinde más que la elección típica (StatsBomb 360) | NO VERIFICADO (el PDF no se pudo leer; datos coherentes en dblp/búsqueda) |
| R6 | Who can receive the pass? A computational model for quantifying availability in soccer | U. Dick, D. Link, U. Brefeld | 2022 · Data Mining and Knowledge Discovery 36 | doi 10.1007/s10618-022-00827-2 (sin confirmar) | Disponibilidad como probabilidad de pase sin intercepción; 58 partidos | NO VERIFICADO |
| R7 | Towards maximizing expected possession outcome in soccer | (Rahimian, Van Haaren, Toka: **sin confirmar**) | 2024 · Int. J. Sports Science & Coaching 19(1) | doi 10.1177/17479541231154494 | Deep RL sobre tracking para recomendar el destino óptimo del balón | NO VERIFICADO |
| R8 | Leaving Goals on the Pitch: Evaluating Decision Making in Soccer | M. Van Roy, P. Robberechts, W.-C. Yang, L. De Raedt, J. Davis | 2021 · MIT Sloan SSAC | https://www.sloansportsconference.com/research-papers/leaving-goals-on-the-pitch-evaluating-decision-making-in-soccer | Evaluación de la decisión de tirar o pasar (abstract no visible en la página) | VERIFICADO (título y autores) |
| R9 | A Graph Neural Network deep-dive into successful counterattacks | A. Sahasrabudhe, J. Bekkers | 2023 · MIT Sloan SSAC (arXiv 2411.17450) | https://www.sloansportsconference.com/research-papers/a-graph-neural-network-deep-dive-into-successful-counterattacks | GNN sobre tracking SkillCorner (632 partidos) para el éxito del contraataque | VERIFICADO |
| R10 | Better Prevent than Tackle: Valuing Defense in Soccer Based on Graph Neural Networks | H. Kim, S. Seo, H. Choi, T. Boomstra, J. Yoon, C. Park | 2025 · arXiv | https://arxiv.org/abs/2512.10355 | DEFCON: GAT que valora cada opción y la responsabilidad defensiva; crédito por la caída del EPV | VERIFICADO |
| R11 | Monte Carlo Pass Search: Using Trajectory Generation for 3D Counterfactual Pass Evaluation in Football | A. Kang, P. Narasimhan | 2026 · CVSports@CVPR | https://arxiv.org/abs/2606.11120 | Pases contrafactuales con world model (SMART) y execution surplus | VERIFICADO |
| R12 | Valuing La Pausa: Quantifying Optimal Pass Timing Beyond Speed | M. Lee, G. Jo, M. Hong, P. Bauer, S.-K. Ko | 2026 · MIT Sloan SSAC | https://www.sloansportsconference.com/research-papers/valuing-la-pausa-quantifying-optimal-pass-timing-beyond-speed | PAUSA: timing óptimo del pase con OBSO, separando lo temporal de lo espacial | VERIFICADO |
| R13 | Right Move, Right Time: Multi-Sport Space Evaluation Platform for Ultimate Frisbee, Basketball, and Soccer | S. Iwashita, T. Jeannot, B. Eberhard, J. Miller, R. Kono, C. Yeung, K. Fujii | 2026 · arXiv | https://arxiv.org/abs/2603.06585 | Plataforma de evaluación espacial con timing, incluido el inicio de carreras | VERIFICADO |
| R14 | Beyond Expected Goals | W. Spearman | 2018 · MIT Sloan SSAC | (sin URL primaria encontrada) | OBSO: pitch control por probabilidad de tiro | NO VERIFICADO |
| R15 | Wide Open Spaces: A statistical technique for measuring space creation in professional soccer | J. Fernández (y L. Bornn según las citas) | 2018 · MIT Sloan SSAC | https://www.sloansportsconference.com/research-papers/wide-open-spaces-a-statistical-technique-for-measuring-space-creation-in-professional-soccer | Ocupación y generación de espacio (SOG/SGG) | VERIFICADO (título; la página solo lista a Fernández) |
| R16 | Is it worth the effort? Understanding and contextualizing physical metrics in soccer | S. Llana, B. Burriel, P. Madrero, J. Fernández | 2022 · arXiv | https://arxiv.org/abs/2204.02313 | Valor añadido de las carreras sin balón con un modelo de posesión | VERIFICADO |
| R17 | The hidden foundation of field vision in English Premier League (EPL) soccer players | G. Jordet, J. Bloomfield, J. Heijmerikx | 2013 · MIT Sloan SSAC | https://sloansportsconference.com/research-papers/the-hidden-foundation-of-field-vision-in-english-premier-league-epl-soccer-players | Scanning previo a la recepción asociado a más acierto en el pase | VERIFICADO |
| R18 | Scanning, contextual factors, and association with performance in English Premier League footballers: an investigation across a season | G. Jordet et al. | 2020 · Frontiers in Psychology | doi 10.3389/fpsyg.2020.553813 | 9.574 posesiones; efecto pequeño y positivo del scanning | NO VERIFICADO |
| R19 | Using Player's Body-Orientation to Model Pass Feasibility in Soccer | A. Arbués-Sangüesa, A. Martín, J. Fernández, C. Ballester, G. Haro | 2020 · CVSports@CVPR | https://arxiv.org/abs/2004.07209 | Orientación desde pose para la factibilidad del pase; mejora el EPV | VERIFICADO |
| R20 | Always Look on the Bright Side of the Field: Merging Pose and Contextual Data to Estimate Orientation of Soccer Players | Arbués-Sangüesa et al. | 2020 · arXiv | https://arxiv.org/abs/2003.00943 | Orientación desde OpenPose y contexto; unos 27° de error | NO VERIFICADO |
| R21 | Learning Football Body-Orientation as a Matter of Classification | (autores no confirmados) | 2021 · arXiv | https://arxiv.org/abs/2106.00359 | Orientación por clasificación en bins; menos de 12° frente a wearables | NO VERIFICADO |
| R22 | Visual Analysis of Pressure in Football | G. Andrienko, N. Andrienko, G. Budziak, J. Dykes, G. Fuchs, T. von Landesberger, H. Weber | 2017 · DMKD 31(6) | doi 10.1007/s10618-017-0513-2 | Modelo de presión y herramienta "time mask" con DFL | NO VERIFICADO |
| R23 | Data-driven detection of counterpressing in professional football | P. Bauer, G. Anzer | 2021 · DMKD 35(5) | https://link.springer.com/article/10.1007/s10618-021-00763-7 | Detección supervisada de contrapresión (AUC 0,874) | NO VERIFICADO |
| R24 | Pressing Intensity: An Intuitive Measure for Pressing in Soccer | J. Bekkers | 2024/2025 · arXiv | https://arxiv.org/abs/2501.04712 | Probabilidad de intercepción frame a frame (unravelsports) | VERIFICADO |
| R25 | exPress: Contextual Valuation of Individual Players Within Pressing Situations in Soccer | M. Lee, G. Jo, M. Hong, P. Bauer, S.-K. Ko | 2026 · MIT Sloan SSAC | https://www.sloansportsconference.com/research-papers/contextual-valuation-of-individual-players-within-pressing-situations-in-football | Expected Pressing Value con XGBoost y 360 | VERIFICADO |
| R26 | The Pressing Game: Optimal Defensive Disruption in Soccer | I. Bojinov, L. Bornn | MIT Sloan SSAC (año no mostrado; probablemente 2016) | https://www.sloansportsconference.com/research-papers/the-pressing-game-optimal-defensive-disruption-in-soccer | Mapas de disrupción defensiva por equipo | VERIFICADO (año sin confirmar) |
| R27 | Quantifying Off-Ball Defensive Impact through Cover Shadows | L. Cascioli, A. Wang et al. | 2025 · Hudl Performance Insights Research Stage | https://static.hudl.com/craft/performance-insights-research-stage/2025/Quantifying-Off-Ball-Defensive-Impact-through-Cover-Shadows-Lorenzo-Casciolio-Allen-Wang.pdf | Valor del bloqueo de líneas de pase (360) | NO VERIFICADO (403) |
| R28 | Blame is easier than praise: Measuring off-ball defensive performance in football | J. Bischofberger, R. Ma, P. Bauer, K. Arnsmeyer, A. Baca | 2026 · arXiv | https://arxiv.org/abs/2606.19931 | Atribución de xT a defensores con defensive pressure areas; validación con proxies; código abierto | VERIFICADO |
| R29 | Optimally Disrupting Opponent Build-ups | M. Van Roy, P. Robberechts, J. Davis | 2021 · StatsBomb Conference | https://blogarchive.statsbomb.com/news/statsbomb-conference-2021-research-papers/ | Patrones de salida y posicionamiento defensivo para romperlos | VERIFICADO (título en el listado) |
| R30 | Data-Driven Ghosting using Deep Imitation Learning | H. M. Le, P. Carr, Y. Yue, P. Lucey | 2017 · MIT Sloan SSAC | https://www.sloansportsconference.com/research-papers/data-driven-ghosting-using-deep-imitation-learning | Ghosting: defensa "media de liga" por imitation learning | NO VERIFICADO |
| R31 | Multiagent off-screen behavior prediction in football | S. Omidshafiei et al. (DeepMind/LFC) | 2022 · Scientific Reports (arXiv 2106.04219) | doi 10.1038/s41598-022-12547-0 | Graph Imputer: imputación probabilística de jugadores fuera de cámara | NO VERIFICADO |
| R32 | Trajectory Imputation in Multi-Agent Sports with Derivative-Accumulating Self-Ensemble | H.-J. Choi, H. Kim, M. Lee, M. Jeong, C.-J. Kim, J. Yoon, S.-K. Ko | 2025 · ECML-PKDD | https://arxiv.org/abs/2408.10878 | MIDAS: imputación con física, incluida oclusión de cámara | VERIFICADO |
| R33 | TranSPORTmer: A Holistic Approach to Trajectory Understanding in Multi-Agent Sports | G. Capellera, L. Ferraz, A. Rubio, A. Agudo, F. Moreno-Noguer | 2024 · ACCV | https://arxiv.org/abs/2410.17785 | Transformer unificado para forecasting, imputación e inferencia del balón | VERIFICADO |
| R34 | Training-Free Off-Screen Player Imputation for Broadcast-Based Spatial Football Analytics | S. Choi | 2026 · arXiv | https://arxiv.org/abs/2607.11548 | Benchmark de viewport broadcast; imputación sin entrenamiento; efecto sobre el pitch control | VERIFICADO |
| R35 | FootBots: A Transformer-based Architecture for Motion Prediction in Soccer | G. Capellera, L. Ferraz, A. Rubio, A. Agudo, F. Moreno-Noguer | 2024 · ICIP | https://arxiv.org/abs/2406.19852 | Forecasting de jugadores y balón con atención temporal y social | VERIFICADO |

No encontrado: ningún trabajo cuantitativo sobre engaño o disguise del pasador por orientación corporal; ninguna validación pública independiente de las posiciones extrapoladas de SkillCorner.
