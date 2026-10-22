# 09 · Áreas menos típicas y factibles (lluvia de ideas + shortlist, 2026-10-09)

Objetivo: encontrar temas **analíticos** (estadística / ML / visualización), con base científica, **fuera de los temas saturados** (calidad/timing de pase, EPV/xThreat, apoyo sin balón/OBSO, pressing y contrapresión, scanning con pose, supresión de líneas de pase, forecasting de trayectorias) y **fuera de tu portafolio** (fatiga y decisión, rest defence, resistencia a la presión, apetito de riesgo por marcador, atraer defensores, compactación vs rupturas de línea, basculación del bloque, engaño corporal con pose, imputación fuera de cámara).

Convenciones: **[MEDIDO]** = calculado por mí hoy con scripts en el scratchpad (cargadores `src/analytics_cup/loaders.py`, 20 partidos, periodos 1–2). **[LEÍDO]** = cifra de `docs/data_inventory.md`. Referencias marcadas **VERIFICADO** (título/autores/venue vistos en una búsqueda web hoy) o **NO VERIFICADO**.

## 0. Comprobaciones de datos hechas para esta nota

| Comprobación | Resultado |
|---|---|
| ¿Hay árbitros en el tracking? | **No.** `referees` es una lista vacía en los 20 `match.json`; en frames de fase hay como máximo 22 objetos y **0** ids que no estén en la plantilla [MEDIDO]. El tema "posicionamiento arbitral" queda descartado. |
| ¿Rol jugado ≠ rol nominal en eventos? | La `player_position` de los eventos coincide con el rol de `match.json` en 18.709 de 18.710 posesiones; 0 de 614 jugador-partido tienen >1 posición [MEDIDO]. **Los eventos no capturan cambios de rol**: hay que inferirlos del tracking. |
| Sustituciones | 183 jugadores entran tras el inicio (≈9,2 por partido; la primera en el 13', las últimas en el 94') [MEDIDO]. |
| Balones aéreos (balón detectado, z > 3 m, ≥ 1 s, pico ≥ 4 m, dentro de fase) | **2.034 episodios** (mediana 1,7 s, pico mediano 6,0 m). Con posesión conocida antes y 2–4 s después: 1.821; **cambia la posesión en el 33%**. En el aterrizaje hay una mediana de **8 jugadores detectados a < 15 m** del balón y ≥ 6 en el 71% [MEDIDO]. |
| `high_pass` / `is_header` | 986 / 984 posesiones. `high_pass` solo está marcado en pases **completados** (986 de 986 `successful`): no sirve como etiqueta de balón aéreo; hay que usar z [MEDIDO]. |
| Despejes | 341; el equipo que despeja tiene la siguiente posesión en el 20% [MEDIDO]. |
| Reanudaciones (posesión que empieza tras saque) | Saque de banda 819 (698 recepción + 121 interceptación), falta 354, saque de puerta 230, córner 130 [MEDIDO]. Jugadores detectados en el frame de recepción (mediana): banda 15, córner 17, falta 15, puerta 12 [MEDIDO]. |
| Fases `set_play` | 360; 104 terminan en disparo y 11 en gol [MEDIDO]. |
| Porteros | Detección del portero en frames de fase: 18% [MEDIDO, coincide con LEÍDO]. **Pero en el frame del disparo el portero defensor está detectado en 479 de 526 disparos (91%)** [MEDIDO]. 64 disparos con `lead_to_goal` [MEDIDO]. |
| Tiempo de reanudación (fin de la posesión previa → inicio de la siguiente, mismo periodo) | 1.614 reanudaciones medibles. Mediana por tipo y marcador del equipo que saca: banda 14,3 s perdiendo / 15,9 empatando / **18,9 ganando**; córner 31,3 / 36,7 / 40,0; puerta 32,2 / 35,0 / 30,2; falta 28,2 / 30,4 / 25,3 [MEDIDO]. |
| Marcadores | 66 goles; 11 victorias locales, 2 empates, 7 visitantes; 13 equipos [MEDIDO]. |

## 1. Lista larga (una línea por área)

| # | Área | Datos clave y n | Veredicto rápido |
|---|---|---|---|
| 1 | **Balones aéreos y segundas pelotas** (dónde cae, quién llega, estructura para la segunda jugada) | ball z, 2.034 episodios, 1.821 con resultado | **Shortlist.** Datos 3D poco explotados, buena detección cerca del balón. |
| 2 | **Saques de banda: rutinas ofensivas y estructura defensiva** | 819 saques con recepción, ~15 detectados | **Shortlist.** Literatura casi toda con eventos. |
| 3 | Córners y faltas con tracking (tipo TacticAI) | 130 recepciones de córner, 360 fases `set_play` | Descartar como núcleo: n pequeño y TacticAI ocupa el espacio. |
| 4 | **Porteros: colocación ante el disparo** | 526 disparos, portero detectado en 479, 64 goles | **Shortlist** (con potencia estadística limitada). |
| 5 | Portero líbero (sweeping) con el balón lejos | portero detectado 18% en fase | Descartar: lo que interesa ocurre fuera de cámara. |
| 6 | **Sustituciones: efecto táctico y cambios de rol en el partido** | 183 cambios; roles solo inferibles del tracking | **Shortlist.** |
| 7 | Arbitraje desde el tracking | 0 árbitros en datos | **Infactible.** |
| 8 | **Gestión del tiempo muerto: velocidad de reanudación según marcador y su efecto** | 1.614 reanudaciones medibles | **Shortlist** (giro táctico con tracking durante el balón parado). |
| 9 | Tempo/ritmo de la posesión (entropía de la velocidad del balón, RQA) | 18.710 posesiones, 8.834 fases | Posible, pero roza tu "apetito de riesgo por marcador" y es difícil de traducir para un entrenador. |
| 10 | Polígono de cámara como variable (qué ve la tele frente a lo que pasa) | `image_corners_projection` en todos los frames | Se solapa con tu imputación fuera de cámara; además hay preprint reciente (arXiv 2607.11548). |
| 11 | Sincronía/coordinación del equipo (fase relativa, cluster phase, entropía) | 22 jugadores × 10 fps | Riesgo alto: la interpolación de SkillCorner suaviza las trayectorias (sección 2.4 del inventario) y **inflaría** la sincronía de forma artificial. |
| 12 | Huellas de estilo transferibles entre ligas | una sola liga | Infactible de validar (no hay segunda liga; datos externos prohibidos). |
| 13 | Postura (pose) de porteros y defensas: preparación, flexión de rodilla | pose en 2 partidos; portero con pose 23–25% | n muy bajo en momentos clave (~60 disparos en 2 partidos). Bueno como anexo de #4. |
| 14 | Transiciones tras despeje | 341 despejes, 20% retenidos | Encaja como submódulo de #1, no como proyecto propio. |
| 15 | Ventaja local | 20 partidos (11-2-7) | Sin potencia estadística. |
| 16 | Saques de puerta y primera salida (regla de 2019) | 230 recepciones tras saque de puerta | Se solapa con pressing/salida de balón (saturado). |
| 17 | "Momentum" / rachas de dominio (HMM sobre territorio y peligro) | 20 partidos, series por minuto | Posible, literatura previa abundante; resultado poco accionable. |
| 18 | Duelos 1v1 por banda (encaradores vs laterales) | `on_ball_engagement` 17.445 con resultado | Muy cerca de pressing/engagement (saturado). |

## 2. Shortlist detallada

### S1. Balones aéreos y segundas pelotas: "¿quién llega a la segunda jugada y por qué?"

- **Pregunta.** Cuando el balón va por el aire (balón largo, despeje, saque de puerta, centro), ¿qué colocación previa del equipo hace que recupere la segunda pelota? ¿Qué jugadores anticipan la zona de caída mejor de lo esperado?
- **Datos y n.** Tracking: `ball_data.z` + `is_detected`, posiciones; episodios aéreos [MEDIDO] = 2.034 (≥ 1 s, pico ≥ 4 m); 1.821 con posesión antes y 2–4 s después; cambio de posesión 33%. Eventos para contexto: `is_header` (984), `end_type = clearance` (341), `start_type` (`recovery` 1.556, `pass_interception` 1.561), fases, `game_state`.
- **Método.** (1) Ajuste balístico por episodio (parábola en z con resistencia simple; recta en xy) para estimar punto y tiempo de caída, con residuo como control de calidad. (2) Modelo físico de llegada (tiempo de interceptación tipo Spearman 2017, con velocidad y reacción) de cada jugador a la zona de caída y a la zona de rebote → "control de la segunda pelota" como superficie. (3) Modelo aprendido de quién recupera (gradient boosting con variables geométricas y, como alternativa de estado del arte, una GNN pequeña con jugadores como nodos relativos al punto de caída), comparado con la superficie física. (4) Métricas: estructura de segunda jugada del equipo (cuántos y a qué distancia en el momento del golpeo) y "anticipación" por jugador (llegada real menos esperada). Visualización: mapas de caída por equipo, "abanicos" de llegada, pequeños múltiplos de estructuras ganadoras/perdedoras.
- **Validación.** Validación cruzada agrupada por partido; log-loss/Brier y calibración frente a bases simples (jugador más cercano, recuento en radio de 10 m); análisis de sensibilidad a los umbrales de z y duración; comprobación física: tiempo de vuelo coherente con g a partir del pico.
- **Riesgo principal.** La z es una estimación monocular de SkillCorner y **su precisión no está documentada** [NO VERIFICADO]; los saltos de z o picos de 14 m sugieren ruido. Mitigación: usar el ajuste balístico y descartar episodios con mal ajuste. Etiqueta de "posesión" depende del modelo de SkillCorner.
- **Dependencia de posiciones extrapoladas.** Baja-media: mediana de 8 detectados a < 15 m de la caída, ≥ 6 en el 71%. Los "llegadores lejanos" sí pueden ser extrapolados → reportar resultados solo con detectados como robustez.
- **Novedad.** **Alta.** Lo publicado es con eventos (Sunjic et al. 2025, World Cups) o blogs con Opta (Lamberts); no encontré trabajo con tracking 3D del balón ni entrada del Analytics Cup sobre esto.

### S2. Saques de banda: rutinas de ataque y estructuras de defensa

- **Pregunta.** ¿Qué estructuras defensivas alrededor del saque de banda reducen la retención y la progresión rival? ¿Qué rutinas ofensivas (movimientos de desmarque, apoyo de espaldas, saque largo) generan opciones libres?
- **Datos y n.** 819 posesiones que empiezan con saque de banda (698 recepciones + 121 interceptaciones); 841 posesiones terminan en saque de banda (`game_interruption_after`) [MEDIDO]; detectados en la recepción: mediana 15 de 22 [MEDIDO]. Además `passing_option` (con `xpass_completion`, `xthreat`) y `off_ball_run` en la ventana del saque, EPV de la posesión siguiente, fases.
- **Método.** (1) Detectar el frame del saque (inicio de fase / reaparición del balón en juego) y construir una "foto" local (±25 m). (2) Alinear jugadores con asignación húngara a plantillas y agrupar rutinas (k-means / mixtura gaussiana sobre configuraciones relativas, al estilo de Shaw y Glickman para formaciones). (3) Modelo jerárquico (efectos aleatorios de equipo) de retención a 5 y 10 s y de progresión/EPV, con variables de tracking (superioridad numérica local, distancia del marcador a cada receptor, defensores entre balón y portería) frente a una base solo con la ubicación del saque (réplica del enfoque con eventos de Stone et al.). (4) Elección de receptor como logit condicional sobre compañeros (¿se elige al más libre?).
- **Validación.** CV agrupada por partido; ganancia de log-loss del modelo con tracking frente al de solo ubicación; estabilidad de clusters (bootstrap, índice de Rand ajustado); comprobar que las tasas base reproducen el orden de magnitud publicado (≈ 54% de retención en la Premier, Stone et al. 2021).
- **Riesgo principal.** n por equipo pequeño (~60 por equipo, 13 equipos): conclusiones a nivel liga, no por club. Definir con precisión el frame del saque.
- **Dependencia de extrapolación.** Media-baja (balón cerca de la banda, la cámara encuadra la zona; mediana 15 detectados). Los defensores del lado contrario sí pueden estar extrapolados, pero importan poco en un saque.
- **Novedad.** **Media-alta.** Con eventos: Stone et al. (EPL, 16.154 saques). Con tracking: Epasinghege Dona y Swartz (hacia dónde sacar, efecto en disparos). Defensa del saque largo: Greenhalgh y Anghel (Hudl StatsBomb 2025, 360 data). No encontré nada con estructura defensiva completa en el Analytics Cup.

### S3. Porteros: colocación en el momento del disparo

- **Pregunta.** ¿Cuánto se desvían los porteros de la colocación geométrica óptima ante el disparo y cuánto cuesta en goles? ¿Cambia con el tipo de jugada (centro, contraataque, balón parado) o con la presión defensiva?
- **Datos y n.** 526 disparos (`end_type = shot`), 64 con `lead_to_goal`; portero defensor detectado en el frame del disparo en 479 (91%) [MEDIDO]. Contexto: fase, `is_header`, defensores entre balón y portería (tracking). Opcional: pose del portero en los 2 partidos con pose (≈ 60 disparos; flexión de rodilla, altura de cadera, orientación de hombros).
- **Método.** (1) Óptimo geométrico: bisectriz del ángulo de tiro y profundidad que maximiza la fracción de portería cubierta con un radio de alcance (como el "run model" de Fatayri et al. 2022 y el "positioning error" de StatsBomb). (2) Modelo jerárquico bayesiano de gol con geometría del tiro + bloqueadores + desviación del portero (efecto aleatorio por portero), comparado con un xG sin portero. (3) Visualización: "conos" de cobertura y mapa de errores por portero.
- **Validación.** Comparación de modelos por LOO/WAIC o CV por partido; intervalos bootstrap; test de permutación de la desviación del portero.
- **Riesgo principal.** **Potencia estadística**: solo 64 goles y no hay "a puerta"/"parada" en los datos; además la altura del balón al disparar no está modelada. Puede quedar en un resultado descriptivo.
- **Dependencia de extrapolación.** Baja en el instante del disparo (91% detectado); alta para cualquier análisis del portero fuera de esos instantes (18%).
- **Novedad.** **Media.** Existen StatsBomb (freeze frames) y Fatayri et al.; ninguna entrada del Analytics Cup vista. El valor diferencial sería el uso de tracking continuo (movimiento del portero en el segundo previo) y la pose como anexo.

### S4. Sustituciones: efecto táctico y cambios de rol durante el partido

- **Pregunta.** ¿Qué cambia realmente en el equipo cuando entra un suplente: solo la persona, o también la estructura (formación, roles, altura, amplitud, reparto de fases)? ¿Qué cambios "estructurales" se asocian a mejoras en el peligro generado/concedido?
- **Datos y n.** 183 sustituciones (≈ 9 por partido) con tiempos de `match.json` [MEDIDO]; los eventos no reflejan cambios de rol (posiciones fijas) [MEDIDO], así que roles y formación salen del tracking. Resultados: amplitud/longitud por fase (`phases_of_play`), mezcla de fases, `xthreat`/EPV de posesiones, `on_ball_engagement`, `lead_to_shot`, `game_state`.
- **Método.** (1) Asignación de roles por frame y detección de puntos de cambio de formación y de roles (SoccerCPD, Kim et al. 2022, que usa precisamente tracking a 10 Hz). (2) Clasificar cada cambio en "equivalente" (mismo rol) o "estructural" (punto de cambio detectado en ±5 min). (3) Estudio de eventos / diferencias en diferencias con ventanas pre-post de 10 min, controlando minuto, marcador y fatiga del rival (diseño cuasi-experimental; emparejamiento con ventanas sin cambio y mismo estado de marcador).
- **Validación.** Pruebas placebo con tiempos de cambio falsos; permutación; robustez usando solo jugadores detectados; contraste visual con las alineaciones (los roles nominales del suplente en `match.json`).
- **Riesgo principal.** Endogeneidad (se cambia cuando se va perdiendo o se está cansado) y heterogeneidad con n = 183; la forma del equipo completo depende de **posiciones extrapoladas** (~43% de filas).
- **Dependencia de extrapolación.** **Alta** para formación/roles (se usan los 22). Mitigación: agregar por ventanas de minutos (los errores de interpolación promedian), y comparar con métricas solo de detectados.
- **Novedad.** **Media.** Un estudio con Bundesliga (659 sustituciones, Research Quarterly for Exercise and Sport 2022) ya mide forma antes/después; SoccerCPD detecta cambios. La combinación (CPD + diseño causal + valor) no la he visto en el Analytics Cup.

### S5. Gestión del balón parado: velocidad de reanudación, marcador y reorganización defensiva

- **Pregunta.** ¿Cuánto retrasan las reanudaciones los equipos que ganan y cuánto aceleran los que pierden? Y la parte táctica con tracking: **¿cuánto tarda el rival en reorganizarse y cuándo compensa sacar rápido?**
- **Datos y n.** 1.614 reanudaciones con hueco medible (banda 832, falta 391, puerta 253, córner 138) [MEDIDO]. Señal ya visible: banda 18,9 s (ganando) vs 14,3 s (perdiendo); córner 40,0 vs 31,3 s [MEDIDO, medianas]. Tracking fuera de fase con jugadores: 258.485 frames [LEÍDO]. Resultado tras el saque: retención, progresión, `lead_to_shot`, EPV.
- **Método.** (1) Modelos de supervivencia (AFT o Cox) para el tiempo hasta la reanudación, con fragilidad por equipo y partido y covariables variables en el tiempo (minuto, diferencia de goles, local/visitante, tipo y zona del saque). (2) Reorganización defensiva: compacidad y número de defensores "en sitio" (goal-side) en función del tiempo transcurrido desde que el balón salió. (3) Efecto de sacar rápido: ponderación por probabilidad inversa (IPW) o emparejamiento para estimar el efecto de un saque rápido sobre retención/peligro, condicionado al estado de reorganización. Visualización: curvas de supervivencia por marcador; "reloj de reorganización" del bloque.
- **Validación.** Robustez a la definición del hueco (fin de posesión, fin de fase, frames sin jugadores); placebo con la primera parte a 0-0; bootstrap por partido.
- **Riesgo principal.** El hueco incluye causas que no vemos (lesiones, VAR, tarjetas, sustituciones, repeticiones de TV): ruido grande. Mitigación: excluir huecos con sustitución en curso, usar la mediana y modelos robustos, y centrarse en saques de banda (los más limpios).
- **Dependencia de extrapolación.** Nula para la parte de tiempos; media para la reorganización (durante parones la cámara a menudo no muestra el campo; 54% del balón fuera de fase es rellenado [LEÍDO]).
- **Novedad.** **Media.** El tiempo perdido según marcador está estudiado con eventos (Rudi, Walvekar y Greve 2019; estudios de interrupciones de Augsburgo). La parte de reorganización defensiva con tracking y el "cuándo compensa sacar rápido" no la he encontrado; ninguna entrada del Analytics Cup sobre esto.

## 3. Tabla resumen (1 = bajo, 5 = alto)

| Área | Novedad | Factibilidad (n) | Valor práctico | Profundidad analítica | Dependencia de extrapolación (5 = poca) | Total /25 |
|---|---|---|---|---|---|---|
| S1 Balones aéreos y segundas pelotas | 5 | 4 (2.034 episodios) | 5 | 5 (balística + modelo físico + GBM/GNN) | 4 | **23** |
| S2 Saques de banda | 4 | 4 (819 saques) | 5 | 4 (clustering + jerárquico + logit condicional) | 4 | **21** |
| S5 Gestión del balón parado | 3 | 5 (1.614 reanudaciones) | 4 | 4 (supervivencia + IPW) | 4 | **20** |
| S4 Sustituciones y roles | 3 | 3 (183 cambios) | 4 | 5 (CPD + causal) | 2 | **17** |
| S3 Porteros ante el disparo | 3 | 3 (526 disparos, 64 goles) | 4 | 3 (geometría + bayesiano) | 4 (en el disparo) | **17** |

Recomendación: **S1 como proyecto principal**, con S2 o la parte de despejes como extensión natural (ambos son "balón disputado tras una acción no posicional"). S1 + S2 juntos forman un tema coherente: *la segunda jugada y el balón parado menor*, poco tratado y muy útil para cuerpos técnicos de equipos medianos.

## 4. Referencias

| Referencia | Estado |
|---|---|
| Sunjic, Pavlinovic, Skomrlj, Morgans, Modric (2025). *Win the second balls! The impact of strategic ball recovery on match performance in elite soccer*. International Journal of Performance Analysis in Sport 25(5), 881–899. DOI 10.1080/24748668.2025.2462399 | VERIFICADO (ficha bibliográfica en búsqueda; no leído el texto completo) |
| Lamberts, M. *Introducing Expected Second Ball Retention: adding value to second balls* (Substack, blog, datos Opta) — https://marclamberts.substack.com/p/introducing-expected-second-ball | VERIFICADO (existe; no revisado por pares) |
| Stone, Smith, Barry (2021). *The undervalued set piece: Analysis of Soccer Throw-ins during the English Premier League 2018-2019 Season* — https://shura.shu.ac.uk/27964/ | VERIFICADO (título y repositorio; cifras de 16.154 saques y 54% según el resumen de búsqueda) |
| Epasinghege Dona, N. y Swartz, T. Artículo sobre saques de banda con tracking — https://www.sfu.ca/~tswartz/papers/throwins.pdf | Autores y existencia VERIFICADOS por búsqueda; **título exacto NO VERIFICADO** (no pude extraer el PDF) |
| Greenhalgh, S. y Anghel, D. (2025). *Defending the Long Throw: A Dual Model Framework for Minimising Defensive Risk* (Hudl StatsBomb) | VERIFICADO (PDF listado en búsqueda) |
| Wang et al. (2024). *TacticAI: an AI assistant for football tactics*. Nature Communications (s41467-024-45965-x) | VERIFICADO (blog de DeepMind y prensa); lista de autores NO VERIFICADA |
| Fatayri, Serykh, Gumin (2022). *What drives a goalkeepers' decisions?* arXiv:2211.00374 | VERIFICADO |
| StatsBomb. *Introducing Goalkeeper Radars* (positioning error con freeze frames) — https://blogarchive.statsbomb.com/articles/soccer/introducing-goalkeeper-radars/ | VERIFICADO (existe; contenido según resumen de búsqueda) |
| Kim et al. (2022). *SoccerCPD: Formation and Role Change-Point Detection in Soccer Matches Using Spatiotemporal Tracking Data*. KDD 2022, arXiv:2206.10926 | VERIFICADO |
| *The effect of substitutions on team tactical behavior in professional soccer*. Research Quarterly for Exercise and Sport (2022), Bundesliga 2016-17, 659 sustituciones | Título y revista VERIFICADOS; autores NO VERIFICADOS |
| Rudi, Walvekar, Greve (2019). *Strategic rule breaking: Time wasting to win soccer games*. PLOS ONE | VERIFICADO |
| Estudio de interrupciones (Universidad de Augsburgo), manuscrito "IJPAS Game stoppages" | Existencia VERIFICADA; título y autores NO VERIFICADOS |
| Folgado et al. *Exploring how movement synchronization is related to match outcome in elite professional football* | Título VERIFICADO; año y revista NO VERIFICADOS |
| Carrilho et al. (2020). *Using Optical Tracking System Data to Measure Team Synergic Behavior: Synchronization of Player-Ball-Goal Angles in a Football Match*. Sensors 20(17), 4990 | VERIFICADO |
| Duarte et al. (2013). *Capturing complex, non-linear team behaviours during competitive football performance* | Título VERIFICADO; revista NO VERIFICADA |
| Preprint sobre pitch control con jugadores ocultos en la cámara de retransmisión, arXiv:2607.11548 | Existencia VERIFICADA; título NO VERIFICADO |
| Spearman et al. (2017). *Physics-Based Modeling of Pass Probabilities in Soccer* (MIT Sloan) | NO VERIFICADO hoy (de memoria, citado en la nota 04) |
| Shaw y Glickman. *Dynamic analysis of team strategy in professional football* (formaciones) | NO VERIFICADO (de memoria) |
| Bialkowski et al. (2014). *Large-Scale Analysis of Soccer Matches using Spatiotemporal Tracking Data* (ICDM) | NO VERIFICADO (de memoria) |

Búsqueda de entradas del Analytics Cup 2.0 sobre balón parado, porteros, balones aéreos o sustituciones: **ninguna encontrada** (búsqueda web hoy + lista de la nota 04). Eso no garantiza que no existan repositorios privados.

## 5. Reproducibilidad

Scripts usados (scratchpad de la sesión, no en el repo): `ev_counts.py` (eventos, fases, `match.json`), `trk_counts.py` (árbitros, z del balón, portero en disparos), `trk2.py` (episodios aéreos, detección en reanudaciones). Umbrales de episodio aéreo (z > 3 m, ≥ 1 s, pico ≥ 4 m, huecos de 1 frame permitidos) son **[REGLA]** sin derivación; deben someterse a análisis de sensibilidad.
