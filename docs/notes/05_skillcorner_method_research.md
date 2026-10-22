# 05 - Investigación: cómo produce SkillCorner las posiciones no detectadas, y qué validación existe

Fecha de la búsqueda: 2026-10-08. Todo lo que sigue sale de páginas realmente abiertas (lista al final). Etiquetas: **OFICIAL** = publicado por SkillCorner; **TERCERO** = publicado por otros; **DESCONOCIDO** = no encontrado. Las citas están en su idioma original. Aviso de método: parte de las páginas se leyeron con WebFetch (un modelo pequeño resume la página); las citas marcadas **[raw]** se comprobaron además descargando el texto bruto con curl. Las demás son citas tal como las devolvió el lector y conviene revisarlas en la fuente antes de reproducirlas en una entrega.

## Resumen ejecutivo

1. **SkillCorner no publica cómo se calculan las posiciones `is_detected = False`.** Lo único oficial es marketing: "our extrapolation model predicts their most likely positions" y que usan "temporal and graph-based networks". No hay arquitectura, entradas, causalidad ni longitud máxima de hueco publicadas.
2. **No hay cifra oficial de error de posición en metros** (ni visible ni extrapolada). Lo publicado: identidad ~97% (README), identificación 90-98% y balón >92% (artículo de cámaras, sin definir la métrica), PSV-99 MAE 0,73 km/h (MAPE 2,56%), y un informe técnico que no se pudo abrir.
3. **Hay un estudio académico independiente (Crang et al., arXiv 2508.19477) con 3 proveedores comerciales ANONIMIZADOS.** No identifica a SkillCorner. Aun así es la mejor evidencia pública sobre el orden de magnitud: con tres proveedores, el error de posición en frames no detectados fue de **4,6 a 12,2 m RMSE** (mejor proveedor 4,6 m; otros 10-11,6 m) frente a **0,4 a 2,2 m** cuando el jugador sí era detectado. No se puede atribuir a SkillCorner.
4. **Los productos derivados sí consumen posiciones extrapoladas**: documentado para distancia recorrida (`distance_covered`), indicado por el flag `fully_extrapolated`, y confirmado por un tercero (Bekkers y Sahasrabudhe usan "SkillCorner's predicted coordinates" para completar 22 jugadores). SkillCorner no publica precisión para los modelos (receiver, xThreat, pass completion, EPV, presión).
5. **Balón**: no hay declaración oficial sobre cuándo no se detecta ni cómo se rellena. Solo que el z se estima desde una cámara, sin triangulación.
6. **`image_corners_projection`**: solo existe la definición de una línea en el README. No hay explicación pública de su relación con la detección.

---

## 1. Cómo produce SkillCorner las posiciones de jugadores no visibles

### 1.1 Lo oficial (todo de alto nivel)

- **OFICIAL** (https://skillcorner.com/products/football/xy-tracking-data): "our extrapolation model predicts their most likely positions" cuando los jugadores salen del encuadre; "accurately map all 22 players, even when off-screen, thanks to intelligent extrapolation"; y el uso de "temporal and graph-based networks" (esta última expresión viene de los resúmenes de la búsqueda sobre las páginas de producto, no de una cita directa de la página abierta; **no verificada literalmente**).
- **OFICIAL** (README opendata, https://github.com/SkillCorner/opendata): "is_detected: flag that mentions if the player is detected on the screen or extrapolated". El fichero se llama `{id}_tracking_extrapolated.jsonl`. No define "extrapolated" más allá de eso.
- **OFICIAL** (Data On Demand, https://skillcorner.com/articles/data-on-demand): atribuye la mejora a "continuous improvement in line detection, extrapolation and homography". Confirma que la extrapolación es un componente propio del pipeline y que mejora entre versiones.
- **OFICIAL** (Training Ground Guru, entrevista al fundador Hugo Bordigoni, https://archive.trainingground.guru/articles/why-liverpool-hired-french-start-up-to-turn-video-into-data): "We have to be really, really smart to estimate where the players are, even if we don't see them in that particular frame." y "We know this isn't perfect, but broadcast tracking is the only way to do recruitment". Dice también que lo probaron en distintos estadios y que es "very accurate" sin cifras. Fecha del artículo no comprobada.
- **OFICIAL** (blog Medium 2020, https://medium.com/skillcorner/a-new-world-of-performance-insight-from-video-tracking-technology-f0d7c0deb767): lista los componentes del pipeline: "View segmentation", "Detection of players, referees and the ball", "Homography estimation", "Tracking the players, referees and the ball: adding temporal information to track the detection from one frame to the next sequential frame", "Recognition of the players". En 2020 decía "the data generation is not continuous so no positional data can be provided when the broadcast director switches to a player close up or shows replays". **Es una descripción de la versión de 2020 (sin extrapolación)**; no describe el tracking v3 del open data.
- **OFICIAL, producto distinto** (https://skillcorner.crunch.help/en/models-general-concepts/physical-load-prediction-model **[raw]**): existe un "Extrapolation Model" que NO es el de posiciones: "The load prediction tool is an extrapolation model which takes the non-continuous x,y tracking data collected whilst players are visible in the main broadcast video and applies a range of machine learning techniques to provide full match prediction for a range of aggregated physical variables". Es una regresión sobre métricas físicas agregadas, con características como "number of frames when the player is visible", "position of the player", "proportion of main camera/other camera when the player is not visible, metric of other player when the player is not visible". Describe un tracking antiguo ("collect XY tracking data on every player in the main broadcast camera field of view"). No hay que confundirlo con la extrapolación posicional frame a frame de `tracking_extrapolated.jsonl`. Además: "PSV99 ... no extrapolation is applied for that specific metric" y "The extrapolation model has been trained on official data ... The results have been demonstrated in a number of validation studies which are available from SkillCorner on request."

### 1.2 Lo que pregunta el usuario y no está publicado (DESCONOCIDO)

| Pregunta | Estado |
|---|---|
| Método (interpolación, modelo cinemático, modelo aprendido, forma de equipo, reidentificación) | DESCONOCIDO. Solo hay "model", "temporal and graph-based networks" (marketing). |
| ¿Causal o usa detecciones futuras? | DESCONOCIDO. Ninguna fuente lo dice. (Nuestra deducción geométrica en `docs/data_inventory.md` 2.4 sugiere que usa la detección posterior; es medido por nosotros, no documentado.) |
| Longitud máxima de hueco | DESCONOCIDO. |
| Patentes | No se encontró ninguna patente de SkillCorner SAS. Las búsquedas web devolvieron patentes ajenas. La solicitud USPTO 12462416 que apareció en una búsqueda ("Estimating missing player locations in broadcast video feeds") no se pudo leer (PDF escaneado) y **no se pudo confirmar el titular**; no atribuirla a SkillCorner. Google Patents no es consultable con WebFetch (JS). |
| Charlas (MIT Sloan, StatsBomb, Barça Innovation Hub, SoccerNet, CVPR) | No se encontró ninguna charla de SkillCorner sobre extrapolación. |
| Discord / issues de PySport o SkillCorner | Revisados los issues del repo opendata (13 en total, API de GitHub). Solo el nº 1, "[Question] Accuracy of tracking data" (2022): "I noticed that the exact accuracy of the tracking data (e.g. MAE: xx cm) is not described in this project, would you please provide the accuracy or some reference documents?". Está cerrado y **sin comentarios de respuesta**. Discord no es accesible. |
| Artículos de SkillCorner en arXiv | No se encontró ninguno que describa el modelo de extrapolación. |

### 1.3 Terceros útiles (no son SkillCorner)

- **TERCERO** (Penn, Donnelly, Bhatt, arXiv 2311.14642): método para generar tracking continuo desde datos discretos; dice usar "open-source tracking data". **El abstract no menciona SkillCorner**. La cifra de 7,33 m que apareció en un resumen de búsqueda no se pudo verificar y no hay que usarla.
- **TERCERO** (https://github.com/magnificentdud/skillcorner-team-shape, README, repo personal, sin revisión): sus métricas de forma de equipo coinciden con las de `phases_of_play` con mediana de error 0,01 m (r 0,99), pero "About 15% of phases differ by more than 0.5 m. These cluster in frames where fewer players are visible on camera ... consistent with SkillCorner computing phase metrics on a slightly different version of the extrapolated (off camera) positions for some matches". Es una hipótesis del autor del repo, no una declaración de SkillCorner. Relevante para nosotros: sugiere que dos "versiones" de las posiciones extrapoladas circulan dentro del propio producto.
- **TERCERO**: la nota de The Significant Game (https://www.thesignificantgame.com/portfolio/first-look-at-skillcorner-s-free-tracking-dataset/) describe el dataset abierto de 2020-21 en el que "SkillCorner does not provide tracking data" durante los huecos y el autor interpola él mismo. **Versión antigua del dato, no aplica al v3 actual**.

---

## 2. Precisión y validación publicadas

### 2.1 Cifras oficiales de SkillCorner

| Cifra | Qué es | Fuente | Qué NO dice |
|---|---|---|---|
| "Around 97% of the player identity we provide are accurate." | Identidad del jugador, no posición | README opendata, **OFICIAL** | Con qué referencia, ni si es por frame o por jugador |
| Identificación 90-98%; balón "above 92% for most camera positions" | Experimento de 10 cámaras en el Stadium of Light (Sunderland) contra "ground truth from the official English Premier League tracking system" | https://skillcorner.com/articles/does-camera-position-and-capture-style-affect-tracking-quality, **OFICIAL** (el lector de la página devolvió esas cifras; verificar) | Definición de "ball tracking" (recall, error en cm), error de posición, desglose visible/extrapolado. Dice que el informe técnico (https://eu1.hubs.ly/H0t20Dg0, redirige a un visor HubSpot en JS) contiene "more information on the methodology and results": **no se pudo abrir** |
| PSV-99: "single game player level accuracy (MAE for all players/positions) was shown as 0.73 km/h ... (MAPE 2.56%)" | Velocidad máxima p99 | https://skillcorner.crunch.help/en/glossaries/peak-sprint-velocity, **OFICIAL [raw]** | Contra qué sistema; remite a "our dedicated validation study" sin enlace utilizable |
| Peak Velocity: correlación con tracking óptico R2 0,96 o 0,92 "Averaging the top three values of each metric per player" | Velocidad pico | https://www.skillcorner.com/articles/skillcorner-releases-new-peak-velocity-metric, **OFICIAL [raw]** | Es correlación, no error; sistema óptico no nombrado |
| "~75% of HI activity is generally visible when ball is in play" | Visibilidad de la actividad de alta intensidad | peak-sprint-velocity, **OFICIAL [raw]** | Indirectamente confirma que una cuarta parte de lo relevante no se ve |
| "absence of any manual QC means there is always a risk that erroneous peak speeds will exist" | Admisión de ausencia de control manual | peak-sprint-velocity, **OFICIAL [raw]** | |
| Marca "FIFA Basic" (marzo 2024) | Certificación EPTS | https://skillcorner.com/blog/fifa-epts, **OFICIAL**: "a rigorous process of data testing and benchmarking"; "uses broadcast or tactical video to track and predict the position of all players on the pitch" | Ninguna cifra. Según la búsqueda sobre las páginas de FIFA, "FIFA Basic" es una prueba de seguridad, no de calidad de datos (**TERCERO/OFICIAL FIFA, no abierto directamente por mí**); la marca de precisión es "FIFA Quality" y no se encontró informe de SkillCorner |
| Estándares de calidad (https://skillcorner.crunch.help/en/working-with-the-data/data-quality-standards **[raw]**) | "data generation is a fully automated process with no human intervention, quality control or error checking"; los partidos que no pasan el control automático no se entregan; causas: homografía y identidad de jugadores | **OFICIAL** | Umbrales numéricos |
| "continuous product validation", "a number of significant data validation studies" | Sin detalles | páginas de producto, **OFICIAL** | Todo |

No hay en las fuentes abiertas ninguna cifra oficial de **error de posición en metros** para jugadores visibles ni para extrapolados, ni comparación nominal con Second Spectrum, Hawk-Eye, Metrica, ChyronHego o GPS. Lo más cercano es el experimento de Sunderland contra el tracking de la Premier League (proveedor no citado en lo que pude leer).

### 2.2 Validación académica independiente

- **TERCERO** Crang ZL, Johnston RD, Mills KL, Billingham J, Robertson S, Cole MH, Weakley J, Hewitt A, Duthie GM. "Concurrent validity of computer-vision artificial intelligence player tracking software using broadcast footage", arXiv:2508.19477 (https://arxiv.org/abs/2508.19477; texto completo leído desde el PDF). Un partido del Mundial FIFA 2022, tres proveedores comerciales voluntarios invitados por FIFA, comparados con TRACAB Gen 5 (RMSE 0,08 m en posición frente a captura de movimiento), 25 Hz, porteros excluidos (27 jugadores), tres señales de vídeo (programa, "camera 1", táctica) a 720p y 1080p. **Los proveedores son "Provider 1/2/3" y el texto no los nombra** (búsqueda de "SkillCorner" en el texto completo: cero resultados). Que SkillCorner sea uno de ellos es **DESCONOCIDO**.
  - Definición, cita: "The software understands when a player is on or off the field. Therefore, when processing the image, if a player is expected to be present but is not detected by the software, the embedded AI model is used to generate the player's position and speed data." Es el mismo esquema detectado/no detectado que el de SkillCorner, pero describe a los proveedores del estudio en general.
  - Posición, RMSE detectado: 0,44 a 2,23 m (proveedores 1 y 2); proveedor 1 con señal de programa 1,07-1,14 m. RMSE no detectado: proveedor 1, 4,62 a 12,23 m según configuración (4,6 m con señal de programa); proveedor 2, 4,96 a 11,56 m; proveedor 3, 10,0 a 19,4 m. Sesgo medio en no detectados hasta 7,75 m (proveedor 2, programa 720p) con límites de acuerdo de hasta +-16 m. Cita: "Overall, the providers are not currently capable of accurately estimating position when players are not detected by the software (e.g., outside of the field of view of the camera)."
  - Velocidad: RMSE detectado <0,35 m/s (proveedor 1) y <0,46 m/s (proveedor 2); no detectado 0,78 a 1,13 m/s. Cita: "Speed however is deemed suitable for Providers 1 and 2".
  - Fracción detectada: señal de programa 36-42%, "camera 1" 56-64%, táctica 89-96%. (Para comparar: el open data de A-League tiene ~57% de filas detectadas según nuestras mediciones.)
  - Distancia total: error -5,73% a +3,78% para proveedores 1 y 2 con "camera 1"/táctica; 14,5% a 24,3% para el 3.
  - Cita sobre el porqué: "most of the overall error can be attributed to when the player is undetected, further highlighting that refining the extrapolation models used to estimate position and speed is pivotal to enhancing overall accuracy."
  - Cita práctica: "If it is found that the player was not detected, this data should not be used in such contexts." (refiriéndose a analizar periodos aislados como acciones a balón parado).
  - Límites declarados: un partido, un estadio, un emisor, "prime conditions". El umbral de aceptabilidad que adoptan es ~1 m en posición y ~1 m/s en velocidad.
  - **Cómo usarlo**: como orden de magnitud plausible para una familia de tecnologías, **no como cifra de SkillCorner**. Una señal táctica fija da más detección que la señal de emisión del A-League, así que el error aquí probablemente no es mejor que el de ese estudio, pero eso es una inferencia, no un hecho publicado.
- **TERCERO** Bekkers J, Sahasrabudhe A, arXiv 2411.17450 (https://arxiv.org/html/2411.17450v1): usan "SkillCorner broadcast spatiotemporal (10Hz) tracking data", solo "games that have a SkillCorner player and ball quality ratings of 4 out of 5 or above", y "use SkillCorner's predicted coordinates for these out-of-view players". No validan la extrapolación; admiten que el trabajo "certainly lacks a thorough validation of the model performance". Útil por el índice de calidad 1-5.
- No se encontró ningún artículo revisado por pares (Journal of Sports Sciences, Science and Medicine in Football, PLOS One, MIT Sloan) que valide SkillCorner con nombre. La búsqueda no es exhaustiva (no se pudo usar Google Scholar).

---

## 3. ¿Los productos derivados consumen posiciones extrapoladas?

- **OFICIAL**: "Dynamic Events are generated using SkillCorner Tracking v3." y "In order to produce Dynamic events, we combine SkillCorner Tracking data with Wyscout Events." (https://skillcorner.crunch.help/en/glossaries/off-ball-run-dynamic-events). Los eventos solo se proveen para partidos con "A quality index above 4 for both the players and the ball" y con emparejamiento suficiente de eventos Wyscout. La calidad depende de "Video feed quality and associated production limitations", ubicación de cámara y condiciones del estadio.
- **OFICIAL [raw]** (https://skillcorner.crunch.help/en/glossaries/coordinates-distance-speeds-and-directions): "distance_covered takes into account the distance covered when the player is detected but also when he is extrapolated while speed is only computed based on the frame where the player is detected". La velocidad media exige "at least 5 frames where the player is detected"; falta cuando "The player is not detected (especially when they are off-camera) during the whole event. This is often the case for passing options." Para un partido: Player Possession 91,6% con speed_avg, Passing Options 71,2%, Off Ball Run 97,9%. **Esto confirma que, en esas métricas, el modelo de eventos distingue detectado/extrapolado y que las opciones de pase incluyen jugadores completamente extrapolados.**
- **OFICIAL** (PDF de especificación, según `docs/notes/01_pdf_specs.md`): `fully_extrapolated` = "TRUE if the player is never detected in the video during the whole event meaning that his position is totally predicted by our extrapolation model". Presente solo en player possession y passing option. Y: "If we are not able to match any of these, the quality of the data associated with these particular moments can be lowered."
- **OFICIAL** Modelos (todos en https://skillcorner.crunch.help/en/models-general-concepts/...):
  - Passing option / Receiver Model: "Graph Neural Network", entradas "The player and ball position and movement" e "the interactions between the players". No dice nada de extrapolación.
  - Threat: GNN "trained on millions of pass situations", etiqueta "goal ... within 10 seconds after the player received the ball"; entradas posiciones y movimiento (velocidad, ángulo), distancias y ángulos entre jugadores. No dice si usa extrapoladas.
  - Pressure detection: LSTM; para cada uno de los 15 frames (~1,5 s) previos al evento, posición, velocidad, ángulo de movimiento, distancia y ángulo a portería del poseedor y del defensor, distancia y ángulo entre ambos, profundidad y altura del equipo; entrenado con "About 8,000 examples of defensive engagements" de cinco ligas. Dice que se ejecuta "At each event ... reported by Wyscout". Sin precisión publicada, sin tratamiento de extrapoladas.
  - Pass Completion Probability: la página solo tiene un título y un vídeo; **sin contenido textual**.
  - EPV: no se encontró documentación en las páginas abiertas (hay un artículo de blog sobre EPV en skillcorner.com que **no abrí**).
- Conclusión: es **un hecho** que Dynamic Events usa el tracking v3 y que algunas métricas manejan explícitamente jugadores extrapolados; es **DESCONOCIDO** si los modelos aprendidos (receptor, threat, presión, EPV) reciben las posiciones extrapoladas igual que las detectadas, o si se enmascaran o ponderan. No hay precisión publicada de ninguno de ellos.

---

## 4. Balón

- **OFICIAL** (README opendata): `ball_data` = "the tracking data for the ball at this frame". Hay `is_detected` también en el balón (según nuestro `docs/data_inventory.md`, formato confirmado en el README de body pose). No se define.
- **OFICIAL** (Medium 2020): "Tracking of the ball in 3 dimensions: at any given time, one should be able to locate the x, y & z coordinates of the ball. The broadcast feed only includes one camera at a given time, so this estimation needs to be done from a single point of view, triangulation cannot be used."
- **OFICIAL** (physical-load-prediction-model, versión antigua): "the XYZ position of the ball and the XY position of the match referee are also collected when the main broadcast camera is active."
- **OFICIAL**: balón ">92% for most camera positions" (artículo de cámaras; métrica sin definir).
- **DESCONOCIDO**: cuándo el balón se marca no detectado, cómo se rellena x,y cuando `is_detected = False` (nuestro `data_inventory.md` midió que hay tres situaciones: detectado, relleno, ausente), error del balón en metros, error del z. No hay declaración pública.

---

## 5. `image_corners_projection`

- **OFICIAL** (README opendata): "image_corners_projection: coordinates of polygon of the detected area." Es la única definición.
- **OFICIAL** (README body pose, https://github.com/SkillCorner/opendata/blob/master/data/bodypose/README.md): solo aparece en el ejemplo (`{"x_top_left": -44.26, ...}`); además "Body Pose is only provided for detected players", "`joints` field is `null` when pose was not resolved", y "XY Tracking data and Body Pose are generated separately" con posibles "minor misalignments between the XY attributes (positions, `is_detected` flag) and the Body Pose joints".
- **DESCONOCIDO**: si "detected area" es el trapecio visible de la cámara proyectado en el campo, si `is_detected` equivale a "dentro del polígono", si hay jugadores dentro del polígono con `is_detected = False` (oclusión) o fuera con True, y cómo se trata el borde. Nuestra discrepancia sin reconciliar del 86% frente al 1% (`data_inventory.md`) cae precisamente aquí.

---

## 6. Preguntas para enviar a contactos de SkillCorner

1. En `tracking_extrapolated.jsonl` (tracking v3), ¿cómo se calculan las posiciones con `is_detected = False`: interpolación entre detecciones, modelo cinemático, modelo aprendido (¿GNN/LSTM?) o una combinación? ¿Qué entradas usa (otros jugadores, balón, fase de juego, rol)?
2. ¿La extrapolación es causal (solo usa frames pasados) o usa también la siguiente detección del mismo jugador? ¿Se aplica un suavizado posterior, y se calcula offline sobre todo el partido?
3. ¿Existe una longitud máxima de hueco tras la cual se cambia de método o se deja de estimar la posición (por ejemplo, un jugador que no se ve en 2 minutos)? ¿Cómo se trata cuando hay cortes a primer plano o repeticiones, donde 0 jugadores son detectados?
4. ¿Cuál es el error de posición (RMSE o MAE en metros) frente a un tracking óptico de referencia, separado por jugadores detectados y no detectados, y por distancia del jugador al borde del polígono de cámara? ¿Se puede compartir el informe técnico del experimento de Sunderland y el "dedicated validation study" de PSV-99?
5. En el artículo de las 10 cámaras, ¿qué mide exactamente "ball tracking above 92%" (recall del frame, error de posición, tolerancia en metros) y qué cámaras quedaron por debajo? ¿Y la identificación "90-98%": por frame, por jugador o por minutos?
6. ¿Qué significa exactamente `image_corners_projection` ("polygon of the detected area")? ¿Es el campo visible de la cámara en coordenadas del campo, y es `is_detected = True` equivalente a "dentro del polígono y no ocluido"? ¿Cuántos jugadores dentro del polígono se marcan no detectados?
7. En `ball_data`, ¿cuándo `is_detected = False` con x,y presentes, de dónde sale ese valor (interpolación, modelo con la posesión)? ¿Y qué error tiene el z?
8. Los Dynamic Events (on_ball_engagement, passing options, xThreat, xPass, EPV, presión), ¿usan las posiciones extrapoladas como entrada de los modelos? ¿Se enmascaran o ponderan por `is_detected`? ¿`fully_extrapolated = TRUE` implica menor precisión medida, y hay umbral recomendado para excluir esos eventos?
9. ¿Las métricas de `phases_of_play` (anchura, longitud, altura de línea) se calculan sobre las mismas posiciones del fichero de tracking que entregan, o sobre otra versión de la extrapolación? (Un tercero observa que ~15% de las fases difieren más de 0,5 m en frames con pocos jugadores visibles.)
10. ¿Qué significa el índice de calidad 1-5 de jugadores y balón (umbral "above 4" para generar eventos)? ¿Qué porcentaje de jugadores detectados o qué error lo define, y cuál tienen los 20 partidos del open data de A-League?

---

## Qué sigue desconocido

- Método, causalidad (pasado/futuro), suavizado y longitud máxima de hueco de la extrapolación posicional. Nada oficial.
- Cualquier error de posición en metros, para visibles y para extrapolados, atribuible a SkillCorner. El único estudio independiente (Crang et al.) **anonimiza** a los proveedores; no es atribuible. Sus órdenes de magnitud (4,6 a 12 m RMSE no detectado frente a 0,4 a 2,2 m detectado) son una guía de familia de tecnologías, no un dato de SkillCorner.
- Contenido del informe técnico del experimento de Sunderland (visor HubSpot, JS, no abierto) y de los "validation studies available on request".
- Definición de "ball tracking above 92%", error del balón y política de relleno del balón.
- Significado operativo de `image_corners_projection` y su relación con `is_detected`.
- Si los modelos derivados reciben posiciones extrapoladas sin enmascarar; precisión de receptor/xThreat/pass completion/EPV/presión.
- Significado del índice de calidad 1-5, y si existe una "versión" distinta de la extrapolación en `phases_of_play`.
- Si existe alguna patente de SkillCorner sobre el tema (no se pudo consultar Google Patents/Espacenet; la solicitud USPTO 12462416 no se pudo leer ni atribuir).
- No accesibles: Discord de PySport/Analytics Cup, LinkedIn, vídeos de YouTube, Kaggle writeup (solo título), Google Scholar.

## Fuentes realmente abiertas

OFICIAL SkillCorner: https://github.com/SkillCorner/opendata (README); https://github.com/SkillCorner/opendata/blob/master/data/bodypose/README.md; API de issues de GitHub del repo opendata (nº 1); https://skillcorner.com/products/football/xy-tracking-data; https://skillcorner.com/us/products/physical-data-football; https://skillcorner.com/articles/does-camera-position-and-capture-style-affect-tracking-quality; https://skillcorner.com/blog/fifa-epts; https://skillcorner.com/articles/data-on-demand; https://www.skillcorner.com/articles/skillcorner-releases-new-peak-velocity-metric; https://medium.com/skillcorner/a-new-world-of-performance-insight-from-video-tracking-technology-f0d7c0deb767; ayuda: https://skillcorner.crunch.help/en (índice), /glossaries (índice), /models-general-concepts (índice), /working-with-the-data (índice), /models-general-concepts/{pressure-detection, pass-completion-probability, passing-option, threat, physical-load-prediction-model}, /glossaries/{physical-data-glossary, peak-sprint-velocity, off-ball-run-dynamic-events, coordinates-distance-speeds-and-directions, passing-moment-frame-selection, dynamic-events-csv-specifications, game-intelligence-v2-metrics}, /working-with-the-data/data-quality-standards.

TERCERO: https://arxiv.org/abs/2508.19477 (PDF leído); https://arxiv.org/abs/2411.17450 (html leído); https://arxiv.org/abs/2311.14642 (solo abstract); https://arxiv.org/abs/2504.18250 (sin relación con SkillCorner); https://github.com/magnificentdud/skillcorner-team-shape; https://www.thesignificantgame.com/portfolio/first-look-at-skillcorner-s-free-tracking-dataset/; https://archive.trainingground.guru/articles/why-liverpool-hired-french-start-up-to-turn-video-into-data. Intentadas sin éxito: https://skillcorner.com/tracking-data (404), https://skillcorner.com/articles/introducing-peak-velocity-our-latest-physical-data-update (404), https://eu1.hubs.ly/H0t20Dg0 (visor JS vacío), Google Patents (JS), USPTO 12462416 (PDF escaneado, ilegible), Kaggle writeup (solo título).
