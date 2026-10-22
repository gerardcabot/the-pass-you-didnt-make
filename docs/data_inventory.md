---
title: Inventario de datos y validaciones
---

# Inventario de datos y validaciones

Documento de trabajo del proyecto *Analytics Cup 2.0 · Fútbol · Defensive Positioning*. Su objetivo es que puedas decidir qué datos usar y cuáles no, sabiendo **qué dice SkillCorner, qué hemos medido nosotros y qué es solo una regla práctica sin base demostrada**.

## 0. Cómo leer este documento

Cada afirmación lleva una etiqueta de **estatus**. Si una afirmación no tiene etiqueta, es una descripción de la estructura de los ficheros.

| Etiqueta | Significado |
|---|---|
| **[DOC]** | Lo afirma SkillCorner (README, PDF o tarjeta de Hugging Face). Lo citamos tal cual. No lo hemos demostrado nosotros. |
| **[MEDIDO]** | Lo hemos calculado con un script reproducible sobre los datos. Se indica el script o el CSV. |
| **[REGLA]** | Decisión práctica o umbral elegido por nosotros (o por un subagente) **sin derivación científica**. No debe usarse como fundamento de una conclusión. |
| **[NO VERIFICADO]** | Lo hemos leído o supuesto, pero no comprobado. |

Dos límites generales que afectan a todo lo demás:

1. **No existe verdad de terreno (*ground truth*) en ninguno de los ficheros.** No hay posiciones de referencia (por ejemplo, de cámaras de estadio) con las que comparar el tracking. Todo lo que llamamos "validación" es **consistencia interna** o comparación con otra señal de SkillCorner, no precisión absoluta.

   **Criterio de confianza que seguimos.** SkillCorner es el proveedor y el organizador, así que tomamos como **premisa** lo que afirman y certifican (por ejemplo, que ~97% de las identidades son correctas, las definiciones de los PDF y que sus etiquetas son su mejor estimación). Lo que no podemos hacer es presentar como "demostrado" algo que **ellos mismos no certifican**: la precisión en metros de las posiciones extrapoladas, o la exactitud de los modelos de eventos. En esos casos sí hay que contrastarlo, y por eso las secciones 8 y 10 separan lo que se asume de lo que hay que demostrar.
2. **Muchas columnas no son observaciones, son salidas de modelos de SkillCorner** (EPV, presión, detección de *engagements*, estructura defensiva, etc.). Su fiabilidad es la del modelo, que no se documenta con cifras.

### 0.1 Correcciones a lo que te dije antes

Lo que sigue corrige o precisa mensajes anteriores de esta sesión:

| Lo que dije | Estado real |
|---|---|
| "Las métricas por defensor solo son fiables con al menos 3 defensas detectados." | **[REGLA]**. El umbral (3 de unos 4 defensas) lo propuso un subagente al tabular qué porcentaje de frames sobrevive a cada filtro (`outputs/filter_survival.csv`). **No hay ningún experimento que demuestre que 3 sea mejor que 2 o que 4.** Detalle en la sección 8. |
| "Los ojos del modelo de pose son ruido, no usarlos." | Es un juicio de un subagente basado en un **argumento geométrico**, no en una validación: el desplazamiento horizontal entre la nariz y el punto medio de los ojos es de unos 2,6 cm, mientras que el error predicho de esas articulaciones es de unos 7 cm. Con eso la señal no puede resolverse. La comprobación empírica (38° de diferencia mediana frente a la dirección de carrera) usa un sustituto débil. **Revisado con una comprobación independiente**: el argumento de ruido no se sostiene como tal; solo la definición "nariz menos ojos" es mala, y la línea ojo-ojo es utilizable (equivalente a la de orejas). Ver sección 6.4. |
| "Los bloques alto/medio/bajo muestran cuánto de adelantada está la línea defensiva." | **Falso.** Son una función fija de la fase del equipo atacante (1 a 1 en las 8.834 fases). La altura real de la línea está en otras columnas. Ver sección 4. |
| "Los eventos y las fases usan el mismo marco de coordenadas." | Parcialmente. Fases y eventos de posesión usan *el equipo con posesión ataca hacia +x*. En los eventos `on_ball_engagement` el marco es el del defensor. Ver sección 3.3. |
| "El dataset tiene 10 partidos." | Son **20 partidos completos**. El README está desactualizado. |

Además, resolví una contradicción entre dos informes de subagentes sobre la orientación de los eventos de `on_ball_engagement`: **verificado por mí en 4 partidas** (1925299, 1996435, 2007448, 2017461; ~2.600 eventos de este tipo), el signo de la coordenada de cada evento coincide el 100% de las veces con la dirección de ataque del equipo que realiza el evento, que en un `on_ball_engagement` es el equipo defensor. Es decir: en estas filas, **el equipo del defensor ataca hacia +x**.

## 1. Inventario de ficheros

| Qué | Dónde | Volumen | Resolución |
|---|---|---|---|
| Lista de partidos | `opendata/data/matches.json` | 20 partidos | – |
| Metadatos por partido | `…/matches/<id>/<id>_match.json` | 20 ficheros | por partido |
| Tracking | `…/<id>_tracking_extrapolated.jsonl` | ~60.000 frames por partido (~70.000 en 5 partidos, con cola sin periodo) | 10 fps |
| Eventos dinámicos | `…/<id>_dynamic_events.csv` | 94.361 filas en total, 322 columnas | por evento |
| Fases de juego | `…/<id>_phases_of_play.csv` | 8.834 fases en total (383–490 por partido), 41 columnas | por fase |
| Agregados de temporada | `opendata/data/aggregates/*.csv` | 3 CSV (físico, carreras sin balón, pases), ~406 filas jugador-equipo-posición | por jugador |
| Body pose completo | `<POSE_DIR>\<id>.jsonl.zip` | 2 partidos (1925299 y 1996435), ~620–640 MB comprimido cada uno | 25 fps |
| Body pose de muestra | `opendata/data/bodypose/sample_1925299_phase406.jsonl.gz` | 1 fase de 12,3 s | 25 fps |
| Especificaciones PDF | `<POSE_ROOT>\docs\` | 2 PDF (89 y 8 páginas) | – |
| Volcado compacto de pose | `<POSE_DERIVED_DIR>\pose_<id>.npz` | ~250 MB cada uno | derivado nuestro |

**Integridad.** Los dos ZIP de pose coinciden en tamaño y SHA-256 con `MANIFEST.json`, y los hashes coinciden con los de Hugging Face **[MEDIDO]**. El repositorio de Hugging Face contiene solo 4 ficheros (los dos ZIP, el README y `.gitattributes`); no hay más partidos ni datos adicionales **[MEDIDO]**. Licencia MIT.

**Integridad de `opendata` (09-10-2026) [MEDIDO]**: los 87 ficheros de `data/` en disco coinciden por hash con el commit `4340d27` ("Refresh four matches to dynamic events v3") de su repo, incluidos los `.jsonl` de LFS. El índice git de esa carpeta está vacío (todo figura como borrado y sin seguimiento); es un estado del índice, no de los datos, y no se ha modificado. Los loaders y los volúmenes de este documento y del plan se reproducen con `pipeline/step0_load_check.py`.

**Eventos por tipo (20 partidos, [MEDIDO])**: `passing_option` 48.308 · `player_possession` 18.710 · `on_ball_engagement` 17.445 · `off_ball_run` 9.898.

**Sobre "los eventos": son 4 tipos, y no son datos de eventos clásicos.** Los 94.361 eventos pertenecen a solo **4 tipos** de los *Dynamic Events* de SkillCorner (los cuatro de arriba). Son eventos **derivados del tracking** por modelos de SkillCorner, centrados en la posesión del balón. **No hay datos de eventos "clásicos"** (tipo Opta/Wyscout: cada pase, disparo, entrada, intercepción, falta, saque como fila propia). El README lo dice así: "We are not an event data provider ourself". Lo que sí hay son señales sueltas dentro de las filas de posesión (`end_type`: pase, disparo, despeje, pérdida; `pass_outcome`; `lead_to_shot`; `lead_to_goal`), y las fases tienen `team_possession_lead_to_shot` y `team_possession_lead_to_goal`. No hay filas de disparo, gol, falta, tarjeta, sustitución ni intercepción como tales.

**Qué no hay además**: no hay vídeo, no hay formaciones nominales (solo `defensive_structure`, dinámica y a menudo vacía) y no hay referencia externa de calidad del tracking.

## 2. Tracking (10 fps)

### 2.1 Estructura de cada frame

Cada línea del `.jsonl` es un frame con: `frame`, `timestamp`, `period` (1 o 2), `ball_data` (x, y, z, `is_detected`), `possession` (`group` y `player_id`), `image_corners_projection` (polígono del área visible, 8 valores) y `player_data` (lista de jugadores con `player_id`, `x`, `y`, `is_detected`). **[DOC]** (README).

- Unidades: metros, origen en el centro del campo; eje x a lo largo, eje y a lo ancho. **[DOC]**; verificado con el rango de coordenadas y la posición media de los porteros en los 20 partidos **[MEDIDO]** (`validate_data.py`).
- El campo mide 104, 105 o 106 m de largo según el partido, y 68 m de ancho **[MEDIDO]**. Casi todos los tutoriales fijan 105×68.
- El índice de frames empieza en 0 y es contiguo; es el mismo reloj que usan eventos y fases **[MEDIDO]**.
- Las coordenadas son **crudas**: no están giradas por periodo. Los equipos cambian de campo en el descanso, y `home_team_side` de `match.json` da la dirección de cada uno. Comprobado contra la posición media de los porteros en los 20 partidos, ambos periodos **[MEDIDO]**.

### 2.2 Cobertura: qué hay realmente

Todas estas cifras son **[MEDIDO]** (`pipeline/validate_data.py`, `outputs/data_summary.csv`, `detection_by_*.csv`).

| Aspecto | Resultado |
|---|---|
| Frames sin ningún jugador (ni balón) | ~26% de los frames dentro de periodo (19–34% según partido). Son pausas, repeticiones o planos sin juego. Tramos vacíos de hasta 1–3 minutos. **No nos afectan casi nada**: las fases solo existen con el balón en juego, y dentro de las fases solo ~2% de los frames están vacíos. Los frames vacíos caen casi todos fuera de las fases (el ~56% de los frames fuera de fase están vacíos). |
| Frames con datos | Siempre aparecen exactamente 22 jugadores (11 por equipo). |
| Jugadores realmente detectados por frame (`is_detected = True`) | Media de 12,5 sobre los frames con datos (10,8–14,5 según partido), es decir ~57% de las filas. |
| Frames con datos pero con 0 detectados | ~15%. En ellos todas las posiciones son extrapoladas. |
| Balón detectado | ~60% de los frames dentro de periodo (53–65%) **si se cuentan todos**, incluidas pausas y frames vacíos. Ese porcentaje engaña; el desglose real está justo debajo de esta tabla. |
| Detección por rol (fijo de `match.json`) | Defensas (centrales y laterales) 53%, centrocampistas y delanteros 66%, portero 18%. |
| Dentro de las fases de juego | Solo ~2% de los frames están vacíos: las fases cubren sobre todo juego visible. |
| Cola del partido | En 5 partidos (2011166, 2013725, 2015213, 2016236, 2017461) hay 11–13 mil frames finales con `period` nulo. Hay que filtrar a los periodos 1 y 2. |
| Partido 1953632 | `match.json` dice `not_started`, pero tiene datos completos y marcador. |

**El balón (script `archive/checks_20_matches.py`, 20 partidos, [MEDIDO]).** Hay tres situaciones distintas: balón detectado (`is_detected = True`), balón "rellenado" (hay x,y pero `is_detected = False`, es decir, **sí hay posiciones de balón extrapoladas**) y balón ausente (sin x,y):

| Frames dentro de periodo | Frames | Balón detectado | Balón rellenado (no detectado) | Balón ausente |
|---|---|---|---|---|
| **Con balón en juego (dentro de una fase) y con jugadores** | 620.378 | **94,5%** | 5,5% | 0% |
| Con balón en juego pero sin jugadores | 10.593 | 0% | 0% | 100% |
| Sin balón en juego (fuera de fase) con jugadores | 258.485 | 45,8% | 54,2% | 0% |
| Sin balón en juego y sin jugadores | 292.788 | 0% | 0% | 100% |

Es decir, el ~60% global mezcla pausas y frames vacíos. **Con el balón en juego, el balón está detectado en el 93% de todos los frames de fase (94,5% de los que tienen jugadores), rellenado en el 5%, y ausente solo en el 1,7%** (frames vacíos). Por fase del equipo atacante, el balón detectado va del 86,9% (direct) y 87,7% (build_up) al 97,2% (finish). **No sabemos cómo se rellena el balón cuando no se detecta**, igual que con los jugadores.

Jugadores de campo detectados por frame del equipo que defiende (de 10 en el campo), por tipo de fase defensiva **[MEDIDO]** (`detection_by_phase.csv`; muestra de 1 de cada 5 frames). La columna de defensas va aparte porque es la que peor cobertura tiene:

| Fase del equipo defensor | Jugadores de campo detectados (de 10) | Frames con ≥6 de campo detectados | Defensas detectados (de ~4) | Frames con ≥3 defensas detectados |
|---|---|---|---|---|
| high_block | 5,09 | 48% | 0,66 | 6,6% |
| defending_transition | 6,53 | 76% | 2,95 | 68% |
| chaotic | 6,90 | 78% | 2,23 | 44% |
| defending_direct | 6,98 | 76% | 2,75 | 62% |
| medium_block | 7,06 | 79% | 2,18 | 46% |
| defending_quick_break | 7,29 | 87% | 3,45 | 83% |
| low_block | 8,19 | 93% | 3,59 | 86% |
| defending_set_play | 8,35 | 92% | 3,44 | 85% |

Una precisión que importa: el bloque defensivo son **los 10 jugadores de campo más el portero**, no solo los defensas. Las dos primeras columnas dan el panorama del equipo entero; la de defensas la dejo porque la línea defensiva es lo que peor se ve. "Defensa" es el rol fijo de `match.json`, que puede no coincidir con el rol jugado en una fase concreta.

### 2.2.1 Interpretación (opinión nuestra)

La detección es baja en bloque alto probablemente porque la línea defensiva está lejos del balón y la cámara sigue el balón. **[NO VERIFICADO]**: no hemos comprobado la causa; solo la correlación.

### 2.3 Qué dice la documentación sobre las posiciones no detectadas

Citas literales del README de `opendata` **[DOC]**:

- "`is_detected`: flag that mentions if the player is detected on the screen or extrapolated"
- "Some data points are erroneous. Around 97% of the player identity we provide are accurate."
- "Some speed or acceleration smoothing and control should be applied to the raw data."
- El nombre del fichero es `*_tracking_extrapolated.jsonl`.

**No se explica en ningún documento** cómo se producen las posiciones no detectadas (interpolación, extrapolación, modelo, trayectorias parciales), ni hay un máximo de longitud de hueco, ni una cifra de error, ni un filtro recomendado. Los tutoriales nunca usan `is_detected` (revisado en los 5 itinerarios de notebooks y los docstrings de `src/`). Buscado por un subagente: README, `docs/`, `mkdocs.yml`, `src/README.md`, README de body pose y todos los notebooks.

El **97%** es la exactitud de la **identidad** del jugador (qué jugador es cada punto). **No es una cifra de precisión de posición.** Por tanto, el dato que sí necesitamos (cuántos metros se equivocan las posiciones extrapoladas) **no está publicado**.

**Investigación pública sobre cómo lo hacen (nota `05_skillcorner_method_research.md`; ~70 fuentes consultadas por un subagente, parte verificada en texto bruto y parte no).** Resumen:

- **El método no está publicado.** Solo hay texto de marketing de SkillCorner: "our extrapolation model predicts their most likely positions" y "accurately map all 22 players, even when off-screen, thanks to intelligent extrapolation". No hay detalle de si es causal o usa detecciones futuras, ni de si hay un hueco máximo ni de qué suavizado se aplica. No se encontraron patentes, charlas ni respuestas en los *issues* del repo (el *issue* nº 1, "Accuracy of tracking data", pidió el error medio en 2022 y no tiene respuesta). Cuidado: el "Extrapolation Model" de su centro de ayuda es **otro producto** (predicción de carga física agregada), no la extrapolación posicional de nuestro fichero.
- **No hay una cifra oficial de error de posición en metros.** Lo publicado por SkillCorner: ~97% de identidad (README); balón detectado ">92% en la mayoría de posiciones de cámara" e identificación 90–98% (experimento de 10 cámaras; el informe técnico no se pudo abrir); velocidad máxima (PSV-99) con error medio de 0,73 km/h frente a tracking óptico. La propia SkillCorner dice que no hay intervención humana ni control de errores en el tracking ("no human intervention, quality control or error checking").
- **Único estudio independiente: Crang et al., arXiv:2508.19477** ([enlace](https://arxiv.org/abs/2508.19477)). Compara **tres proveedores comerciales anónimos** de tracking por vídeo de retransmisión con TRACAB en un partido del Mundial 2022. **No dice cuál es SkillCorner, así que no se puede atribuir**. Resumen verificado: el error de posición (RMSE) global va de 1,68 a 16,39 m según proveedor y configuración. Según el texto completo leído por el subagente (no contrastado por mí): con jugadores detectados 0,44–2,23 m; con jugadores **no detectados** de ~4,6 m (el mejor proveedor) a ~19 m, y la conclusión de los autores es que "most of the overall error can be attributed to when the player is undetected". Sirve como **orden de magnitud para esta tecnología**, no como cifra de SkillCorner; además es un solo partido.
- **Qué implica para nosotros:** si la tecnología de SkillCorner se parece a la de esos proveedores, el error de las posiciones no detectadas podría ser de varios metros, bastante mayor que el suelo de 0,3–1,6 m que midió nuestra prueba de enmascarado (que usa el extremo futuro real y jugadores visibles). Es una **hipótesis**, no un resultado sobre SkillCorner.
- **Sobre los modelos de eventos:** la ayuda de SkillCorner confirma que `distance_covered` incluye frames extrapolados y la velocidad solo usa frames detectados (mínimo 5), y que los eventos solo se generan con un "índice de calidad" por encima de 4 (sin explicar qué mide). No declaran si los modelos (receptor, threat, presión...) usan o enmascaran posiciones extrapoladas, ni su precisión. Un tercero (arXiv 2411.17450) usa "SkillCorner's predicted coordinates" para jugadores fuera de vista y filtra partidos por calidad.
- **Una observación de un tercero, sin revisar:** un repositorio de GitHub (`magnificentdud/skillcorner-team-shape`) afirma que ~15% de las fases difieren más de 0,5 m de su recálculo en frames con pocos jugadores visibles, y especula que SkillCorner usa "a slightly different version of the extrapolated positions" en algunas partidas.
- **Balón:** solo hay la cifra de ">92%" sin definir; no hay nada sobre cuándo no se detecta ni cómo se rellena.
- **`image_corners_projection`:** solo hay la definición de una línea del README.

**Lo que sigue desconocido**: el método, el error en metros atribuible a SkillCorner, el relleno del balón y si los modelos derivados enmascaran lo extrapolado. La nota 05 termina con **10 preguntas concretas** para enviar a tus contactos de SkillCorner.

### 2.4 Qué hemos medido sobre las posiciones extrapoladas

Estas pruebas están en `archive/extrapolation_quality.py` y `outputs/extrapolation_quality.md`. Todas **[MEDIDO]**, pero con las limitaciones que se indican.

**(a) ¿Dónde están las filas extrapoladas?** *Qué muestra esta tabla:* un "hueco" es un periodo continuo en el que un jugador concreto no está detectado (entre dos detecciones suyas). Cada fila `is_detected = False` pertenece a un hueco, y el hueco tiene una duración. La tabla reparte **todas las filas extrapoladas** según lo largo que sea el hueco en el que caen. Sirve para saber si lo extrapolado son sobre todo ratos cortos (fáciles de reconstruir) o largos (difíciles): por ejemplo, el 4,9% de las filas extrapoladas están en huecos de 3 segundos o menos, y el 36,3% en huecos de más de 30 segundos.

| Duración del hueco | Parte de las filas extrapoladas |
|---|---|
| ≤ 3 s | 4,9% |
| ≤ 5 s | 12,0% |
| ≤ 10 s | 29,1% |
| ≤ 30 s | 62,2% |
| > 30 s | 36,3% |
| Entre periodos / antes de la primera detección | 0,8% + 0,8% |

La mayor parte de lo extrapolado está en huecos demasiado largos para compararlo con cualquier modelo sencillo.

**(b) Prueba de huecos (84.500 huecos con detección en ambos extremos).** El camino extrapolado enlaza con la siguiente detección sin saltos: la velocidad de salida (percentil 90) es de 3,3–4,7 m/s para cualquier duración; solo el 0–0,2% de los huecos contiene un paso de más de 12 m/s. Las posiciones **no** están congeladas (1–3% de pasos inmóviles en jugadores de campo). La desviación mediana respecto a la recta entre los dos extremos es de 0,09 m (6–10 frames), 0,39 m (21–30), 0,67 m (31–50), 1,32 m (51–100) y 2,34 m (101–300).

> *Interpretación*: los valores del fichero se comportan como una interpolación entre detecciones (usan la detección posterior), no como una extrapolación causal. Es una deducción a partir de la geometría, **no un comportamiento documentado**.

**(c) Prueba de enmascarado.** Ocultamos tramos en los que el jugador sí está detectado y medimos el error de métodos sencillos frente a la posición real. Error medio a lo largo del hueco, mediana / percentil 90, en metros:

| Hueco | Mantener última posición | Velocidad constante | Desplazamiento respecto al centroide del equipo | Interpolación lineal entre los extremos reales |
|---|---|---|---|---|
| 1 s | 1,04 / 2,45 | 0,31 / 0,84 | 0,70 / 1,62 | 0,11 / 0,28 |
| 2 s | 2,02 / 4,65 | 0,88 / 2,27 | 1,31 / 2,99 | 0,34 / 0,87 |
| 3 s | 3,00 / 6,72 | 1,67 / 4,14 | 1,88 / 4,18 | 0,68 / 1,65 |
| 5 s | 4,82 / 10,4 | 3,66 / 8,48 | 2,85 / 6,10 | 1,56 / 3,31 |
| 10 s | 8,49 / 17,5 | 9,55 / 20,3 | 4,41 / 8,85 | 3,90 / 7,30 |

Limitaciones importantes de esta prueba:

- La última columna usa **el extremo futuro real**, así que es un suelo de error optimista, no un método causal. Los métodos causales son más imprecisos.
- Es un experimento sobre jugadores *visibles*: los huecos reales ocurren cuando el jugador sale de pantalla, por lo que la dificultad real puede ser distinta (sesgo de selección).
- Las posiciones detectadas tienen su propio ruido (~0,2–0,3 m entre dos estimadores distintos, ver sección 6.5).
- El modelo real de SkillCorner **no lo hemos ejecutado ni replicado**. Esta prueba mide el error de métodos sencillos nuestros, **no el error de las posiciones del fichero**.
- Los caminos extrapolados del fichero son más suaves que los reales: 0,39 / 0,67 / 1,32 m de la recta frente a 0,68 / 1,56 / 3,90 m en caminos reales de igual duración. No sabemos cuánto error hay encima.

**(d) Ancla independiente: la pose.** *"Fila detectada"* significa una fila de tracking (jugador en un frame) con `is_detected = True`. Comprobado de forma independiente (nota `06_pose_independent_check.md`, código propio desde cero, 2 partidos):

- Con jugadores **detectados**: 98,28% tienen articulaciones (620.277 filas).
- Con jugadores **extrapolados que están en el campo**: solo el **2,18%** tienen articulaciones (8.409 de 385.959 filas; 2,68% y 1,50% por partido). **Corrección**: el informe anterior decía "1,06% (12.500 de 800.000)"; el porcentaje se reproduce, pero el "12.500" estaba mal (son 8.463) y el denominador de 800.000 incluía ~414.000 filas de jugadores que no estaban en el campo (banquillo). Por tanto **para los jugadores extrapolados prácticamente no hay información de pose** (97,8% sin articulaciones), como dice el README ("Body Pose is only provided for detected players").
- **Dato nuevo que no teníamos:** cuando un jugador extrapolado sí tiene pose, la posición x,y del fichero de pose está a una **mediana de 3,2–3,3 m de su posición de tracking** (77% por encima de 1 m; n = 5.956 y 2.453). **No sabemos la causa**: podría ser error de la extrapolación, de identidad, o de la propia bandera `is_detected`. Es, con todo, la única señal externa que tenemos de que las posiciones extrapoladas pueden fallar por metros, y concuerda en orden de magnitud con el estudio independiente de la sección 2.3. Es una muestra pequeña y seleccionada (jugadores que la pose ve aunque el tracking los marque como no detectados, en su mayoría dentro del polígono de cámara).

Medición anterior (por tiempo desde la última detección; ancla = tobillo, misma advertencia sobre el denominador): 0,67 m de mediana a 1–10 frames, 1,69 m a 11–30, 3,80 m a 31–100 y 6,10 m a más de 100 frames.

**(e) Forma del equipo.** Con los 22 jugadores, la amplitud y la longitud del bloque defensivo coinciden con las columnas `team_out_of_possession_width/length_*` de `phases_of_play.csv`: diferencia absoluta mediana de 0,10 m (amplitud) y 0,12 m (longitud), correlación 0,99 y 0,98, sobre 17.200 límites de fase. **Es circular**: SkillCorner calcula esas columnas con las mismas posiciones extrapoladas, así que la coincidencia **no valida la extrapolación**; solo demuestra que sus números y los nuestros usan los mismos datos. La longitud debe incluir al portero (sin él sale un sesgo de −20,6 m). Con solo los jugadores detectados, la amplitud sale sesgada a la baja respecto a la de los 22 (−0,2 m de media, −2,8 m con solo 6–7 detectados); ese "sesgo" se mide **suponiendo que los 22 son la referencia**, lo cual no está demostrado.

**(f) Identidad.** De 10,88 millones de pasos entre posiciones detectadas, 280 (0,0026%) superan 12 m/s, y solo 9 son intercambios mutuos claros entre dos jugadores. Los errores de identidad que producen velocidades imposibles son rarísimos. **Un intercambio persistente que no produce salto, o que ocurre dentro de un hueco, no se puede detectar con este método**, y es justo el tipo de error al que se refiere el ~3% del README.

**¿Hay que suavizar?** El README dice: "Some speed or acceleration smoothing and control should be applied to the raw data". Sí, lo tomamos como premisa. Los saltos imposibles son muy raros (0,0026% de los pasos), pero el suavizado sigue siendo necesario para calcular velocidades y aceleraciones sin ruido (a 10 fps una diferencia entre frames amplifica el error de posición). Cómo (ventana, filtro) es una decisión de diseño pendiente, y debe hacerse **por tramos continuos**, no a través de huecos. Solo hace falta si usamos velocidades o aceleraciones; para posiciones instantáneas no es imprescindible.

### 2.5 Conclusión sobre el tracking

Podemos afirmar: la cobertura, la estructura, la ausencia de saltos, y que el fichero se comporta como una interpolación suave. **No podemos afirmar la precisión en metros de las posiciones no detectadas.** Cualquier umbral de "posición utilizable" es, hoy, una decisión de diseño que habría que justificar por análisis de sensibilidad (sección 8).

## 3. Eventos dinámicos

### 3.1 Qué son

Una tabla plana de 322 columnas con **cuatro tipos de evento, todos ligados a la posesión de un jugador** **[DOC]** (PDF de especificación, 2025-02-16):

| Tipo | Qué es | Quién lo realiza |
|---|---|---|
| `player_possession` | Jugador con control del balón, del primer al último toque | Equipo con posesión |
| `passing_option` | Compañero con probabilidad alta de recibir (puntuación del modelo de receptor > 0,6 durante ≥0,3 s), o receptor real de un pase | Equipo con posesión |
| `off_ball_run` | Carrera de ataque: ≥0,7 s, velocidad >4,2 m/s, visible ≥0,5 s | Equipo con posesión |
| `on_ball_engagement` | **Único evento defensivo.** Defensor que interactúa con el portador | Equipo sin posesión |

Subtipos de `on_ball_engagement` **[DOC]**: `pressing` (presión dentro de una cadena de presión), `pressure` (presión individual), `counter_press` (en los 3 s siguientes a perder el balón), `recovery_press` (el defensor corre hacia atrás para presionar) y `other` (marcaje sin presión directa, duelos, etc.). Una "cadena de presión" son dos posesiones presionadas con menos de 4 s de diferencia, solo en fases de ataque build_up, direct o create.

### 3.2 Cómo se generan: son salidas de modelos

Según el PDF **[DOC]**: "Many Dynamic Event attributes are derived either directly from tracking data or through machine learning models using tracking data as input. Hence the quality of Dynamic Events depends on the quality of SkillCorner Tracking v3." Los modelos incluyen un modelo de receptor, xThreat, completación de pase, clasificación de carreras, **detección y clasificación de *engagements* (GNN-LSTM)**, **EPV** (probabilidad de marcar en los próximos 90 s) y un modelo de progresión. **No se publican métricas de precisión de ninguno de ellos** en los documentos que hemos leído.

**¿Usan estos modelos las posiciones extrapoladas?** El PDF lo da a entender: define la columna `fully_extrapolated` como "TRUE if the player is never detected in the video during the whole event meaning that his position is totally predicted by our extrapolation model", y añade que, si no se logra emparejar, "the quality of the data associated with these particular moments can be lowered". Es decir, **los eventos se calculan también cuando la posición del jugador es totalmente extrapolada** (7.674 filas de posesión y opciones tienen ese indicador activo). Lo que **no** sabemos es si la extrapolación que ven sus modelos es *la misma* que la del fichero que nos dan; el PDF no lo dice. Está incluido en la investigación pendiente (nota 05).

Consecuencia: las columnas como `possession_danger`, `beaten_by_movement`, `force_backward` o `reduce_possession_danger` no son hechos observados, son **juicios de un modelo**. Úsalas como "lo que SkillCorner infiere", no como verdad.

### 3.3 Grupos de columnas relevantes para defensa

| Grupo | Columnas | Dónde se rellena [MEDIDO, 3 partidos] | Notas |
|---|---|---|---|
| Tiempo y ubicación | `frame_start`, `frame_end`, `x_start`, `y_start`, `period`, `phase_index`, `game_state`, marcador | 0% nulos en todos los tipos | `frame_*` indexa el tracking. El 100% de los frames de eventos existen en el tracking. |
| Inicio físico del defensor | `frame_physical_start` | Solo `on_ball_engagement`, 0% nulos | Frame en que el defensor supera 15 km/h. Igual a `frame_start` en el 63% de los casos. |
| Geometría defensor-portador | `interplayer_distance_start`, `_min`, `_start_physical`, `goal_side_start/_end`, `close_at_player_possession_start`, `angle_of_engagement` | Solo `on_ball_engagement`, 0% nulos | Distancia mediana al inicio 6,1 m, mínima 3,0 m. |
| Resultado del engagement | `possession_danger`, `force_backward`, `reduce_possession_danger`, `stop_possession_danger`, `beaten_by_movement`, `beaten_by_possession`, `lead_to_shot` | Solo `on_ball_engagement`, 0% nulos | Tasas en la partida 1925299: `possession_danger` 32%, `force_backward` 6,6%, `reduce_possession_danger` 3,7%, `stop_possession_danger` 1,5%, `beaten_by_possession` 1,0%, `beaten_by_movement` 0,7%. Las últimas son muy raras. |
| Cadena de presión | `pressing_chain`, `pressing_chain_length`, `pressing_chain_end_type` | Cadena nula 65%, tipo de final nulo 85% en `on_ball_engagement` | |
| Línea defensiva | `last_defensive_line_x_*`, `last_defensive_line_height_*`, `delta_to_last_defensive_line_*` | Todos los tipos, ~0% nulos | **Aquí está la altura real de la línea.** Para posesión/opciones/carreras es la línea del equipo que defiende. |
| Estructura defensiva | `organised_defense`, `defensive_structure`, `n_defensive_lines`, columnas de ruptura de línea | `defensive_structure` nula en ~51% de posesiones y ~45% de opciones | Solo si el modelo considera "organizada" a la defensa. |
| Presión y dificultad sobre el portador | `overall_pressure_*`, `space_constraint_start`, `time_to_impact_*`, `passing_option_ease_*`, `reception_difficulty_start` | Solo `player_possession`, ~11% nulos | **No están en el PDF**, solo se mencionan en el README. No hay definición oficial de cómo se calculan. |
| EPV | 12 columnas `possession_epv_*`, `pass_*epv*` | Solo `player_possession`, 3,7–19,5% nulos según columna | **No están en el PDF.** |
| Calidad del dato | `fully_extrapolated`, `is_*_matched` | `fully_extrapolated` solo en posesión y opciones | Es verdadero en 7.674 filas de posesión/opción: el jugador nunca se detectó en todo el evento. |

### 3.4 Orientación de coordenadas (importante para cruzar con el tracking)

- **Tracking**: crudo, sin girar por periodo.
- **Fases y eventos de posesión/opción/carrera**: normalizados para que *el equipo con posesión ataque hacia +x*. **[DOC]** (PDF); `attacking_side` de fases coincide al 100% con `match.json` **[MEDIDO]**.
- **Eventos `on_ball_engagement`**: normalizados para que *el equipo del defensor ataque hacia +x*. El PDF dice lo contrario; el comportamiento real está **comprobado en los 20 partidos [MEDIDO]** (`archive/checks_20_matches.py`, `outputs/check_event_orientation.csv`): en los 12.697 eventos `on_ball_engagement` con posición comparable, el giro aplicado coincide el **100%** con la dirección de ataque del equipo que realiza el evento (el defensor). Lo mismo ocurre en el 99,9% o más de `player_possession` (13.438), `passing_option` (32.632) y `off_ball_run` (6.549).
- Las filas de `on_ball_engagement` **no traen la posición del portador** (`player_in_possession_x/y` es 100% nulo); hay que obtenerla de la fila de posesión asociada (`associated_player_possession_event_id`) o del tracking.
- Los eventos están en metros del campo real, **sin reescalar**: la línea de gol está en ±52,0 / ±52,5 / ±53,0 m según el partido **[MEDIDO]**. El README dice que "requieren ajuste"; el único ajuste necesario es la longitud del campo y el giro de orientación.

### 3.5 Discrepancias entre el PDF y los datos reales **[MEDIDO]**

- 28 de las 322 columnas **existen en el CSV pero el PDF no las describe** (las 16 de presión/dificultad y las 12 de EPV); solo las describe el README. No es un cambio de nombre: el PDF es anterior a ellas. Aparte, el PDF menciona algunos nombres que ya no existen en el CSV (nombres antiguos o erratas, por ejemplo `physical_frame_start`, que en el CSV es `frame_physical_start`); esas son las columnas que sí aparecen "con otro nombre". Es decir, hay dos casos distintos: columnas del CSV que faltan en el PDF (28) y nombres del PDF que no están en el CSV (unos pocos).
- El PDF llama `defensive_engagement` a lo que en el CSV es `on_ball_engagement`.
- `xloss_*` y `xshot_*` (6 columnas) están documentadas para las posesiones, pero **en los 20 partidos son 100% nulas en `player_possession`, `passing_option` y `off_ball_run`** **[MEDIDO]** (`outputs/check_xloss_xshot_nulls.csv`). **Sí tienen valores en las filas `on_ball_engagement`**: ahí el porcentaje de nulos va del 0% al 48% según el partido. Es decir, lo documentado para posesiones no existe en estos ficheros, y lo que hay está en otro tipo de evento. No sabemos por qué.
- La cabecera es idéntica en los 20 partidos.
- Las marcas del PDF que indican a qué tipo de evento se aplica cada columna se perdieron en la extracción de texto; la aplicabilidad se dedujo de los nulos reales.

## 4. Fases de juego

Cada fila describe un tramo con balón en juego y las fases **simultáneas** de los dos equipos **[DOC]**. Sin balón en juego no hay fase.

| Fase del equipo con posesión | Fase correspondiente del equipo que defiende |
|---|---|
| build_up | **high_block** |
| create | **medium_block** |
| finish | **low_block** |
| direct | defending_direct |
| quick_break | defending_quick_break |
| transition | defending_transition |
| set_play | defending_set_play |
| chaotic | chaotic |

*Estatus de la tabla:* que cada fase de ataque tiene una fase de defensa asociada está en el README **[DOC]** ("Each in-possession phase directly corresponds to an out-of-possession phase"); la pareja concreta de cada tipo (build_up con high_block, etc.) está en la tabla del PDF **[DOC]**; y que se cumple sin excepciones en los datos lo hemos comprobado nosotros **[MEDIDO]**.

**La relación es 1 a 1 en las 8.834 fases de los 20 partidos [MEDIDO].** Esto significa que "bloque alto/medio/bajo" **no mide cómo de adelantado está el defensor**. La definición del PDF de la fase *low_block* del defensor es la fase *finish* del atacante: balón en el último tercio, línea defensiva cerca del área y posesión consolidada ≥1 s. La altura de la línea interviene en la clasificación, pero junto con la posición del balón y la presión sobre el portador.

Duración total de fases defensivas en los 20 partidos **[MEDIDO]**: medium_block 2.880 fases (24.900 s), low_block 1.623 (13.900 s), high_block 1.196 (10.300 s), chaotic 1.802 (6.000 s), defending_set_play 360, defending_direct 677, defending_transition 185, defending_quick_break 111.

Anchura y longitud de equipo por fase (`team_out_of_possession_width/length_start/end`): **el PDF no las define** (¿rango en y y en x?, ¿casco convexo?, ¿solo jugadores de campo?). Con nuestra definición (rango en y para anchura; rango en x con portero para longitud) coinciden con las suyas a 0,1 m, lo que sugiere que son rangos, pero es una **deducción nuestra, no documentada** y circular respecto a la extrapolación (sección 2.4e).

## 5. Agregados de temporada

Tres CSV por jugador (físico, carreras sin balón y pases), para la liga A-League 24/25, con filtro de más de 60 minutos.

- **Corrección** **[MEDIDO]**: los tutoriales los llaman "totales de temporada", pero son **medias por partido** (ej.: Adam Taggart figura con `count_match` = 24, `minutes_full_all` = 96,8 y `total_distance_full_all` = 10.515 m, que solo tiene sentido como distancia de un partido de ~97 minutos). `count_match` tiene mediana 5 y rango 1–29.
- Contenido defensivo: solo el rendimiento físico dividido por tiempo sin posesión (`*_otip`). Los de carreras y pases describen al atacante, no al defensa.
- 406 filas de jugador-equipo-posición (268 jugadores distintos).
- Los nombres de equipo difieren entre ficheros ("Brisbane FC" y "Brisbane Roar FC"): unir por `team_id`.

## 6. Body pose (Hugging Face, 2 partidos)

### 6.1 Qué es **[DOC]**

29 articulaciones por jugador con coordenadas 3D en el campo, a 25 fps, con un error predicho por articulación. Solo para jugadores detectados. Posición z "relativa al centroide del jugador". Generado por separado del tracking XY, por lo que puede haber "desajustes menores".

### 6.2 Cobertura **[MEDIDO]**

- Con pose: 31,4% (partido 1925299) y 36,4% (1996435) de las ranuras jugador-frame. La denominador incluye 32 ranuras por frame, no solo los jugadores en el campo.
- Entre jugadores marcados como detectados: 98–99% tienen articulaciones en cualquier rol, fase o zona del campo.
- Defensores del equipo que defiende con pose (sobre todos los que están en el campo): centrales 48% / 66%, laterales 55% / 75%, centrocampistas 79% / 85%, portero 23% / 25% (partido 1 / partido 2).
- Por tipo de fase defensiva: low_block ~85%, high_block 40% / 53%.
- Defensas a más de 40 m de su portería (línea alta): solo 13% (partido 1) y 30% (partido 2) de los centrales. Es un sesgo de selección: la cámara sigue al balón.
- Tramos continuos con pose: mediana de 8–12 s por jugador; los huecos son bloques, no parpadeo.
- **Discrepancia revisada y resuelta** (nota 06): no hay contradicción, son dos condicionales distintos y ambas cifras se reproducen. Entre los jugadores **detectados**, tienen articulaciones el 98,64% de los que están dentro del polígono de cámara y el 86,04% de los que están fuera (n = 11.804, solo el 1,9% de los detectados), así que el 86% apenas mueve el 98,3% global. Entre los **extrapolados en el campo**, tienen pose el 42,9% de los que están dentro del polígono y el 0,51% de los que están fuera. Ojo: las esquinas superiores del polígono están recortadas en y = 39 en el 77–87% de los frames, así que el borde lejano no es un límite real, y el resultado cambia si se usa la posición de pose en vez de la de tracking para decidir dentro/fuera.

### 6.3 Calidad de las articulaciones

- El error por articulación (`p90_mae_cm`) es una **predicción del modelo, no una medición contra la realidad** **[MEDIDO]** como número; su validez **[NO VERIFICADO]**. Mediana por articulación: cuello 4,9 cm, hombros 5,6, orejas/ojos 6,6–6,9, caderas 7,1–7,4, nariz 7,4, rodillas ~10, tobillos 12,6, puntas de los pies y dedos 15–17.
- El error predicho casi no varía con la distancia a la cámara; parece un valor fijo por articulación, por lo que no sirve para decidir qué frames son malos.
- La coordenada z se comporta aproximadamente como altura sobre el suelo (nariz 1,6 m, tobillo 0,2 m), contra lo que dice la tarjeta; tiene valores atípicos (tope de 2,5 m en un partido, hasta 8 m en otro).
- Posiciones muy suaves (variación de 1–2,5 cm entre frames): la pose se estima de verdad a 25 fps, no se interpola desde 10 fps.

### 6.4 Orientación del cuerpo y de la cabeza

Todas las medidas son de **consistencia** con otra señal, no contra una orientación real conocida **[MEDIDO]** (`archive/pose_analyze.py`).

| Señal | Diferencia mediana respecto a la dirección de carrera (velocidad > 3 m/s) | Fracción con menos de 30° |
|---|---|---|
| Línea de caderas | 12,0° / 12,5° | 85% / 86% |
| Línea de hombros | 15,8° / 15,3° | 78% / 79% |
| Cabeza (línea de orejas) | 29° / 29° | 52% / 51% |
| Cabeza (nariz menos orejas) | 31° / 32° | 48% / 47% |
| Cabeza (nariz menos ojos) | 38° | 40% |

Frente a la dirección del balón (jugadores casi parados a menos de 25 m del balón): cabeza 18,8° / 16,2°, hombros 27,4° / 25,1°, caderas 28,7° / 26,7° (azar ≈ 90°).

**Los ojos: resultado de la comprobación independiente (nota 06).** El argumento anterior ("ruido, no usar") **no se sostiene tal como se formuló**, y lo corregimos:

- La **definición "nariz menos punto medio de los ojos"** sí es la peor: separación horizontal de 2,55 cm frente a un error predicho de 6,9 cm; 38° respecto al movimiento (las demás definiciones, 29–31°); 22° respecto al torso; 0,18% de saltos de más de 150° en 40 ms (las demás, 0,04–0,07%). Confirmado: **esa definición no sirve**.
- La **línea ojo-ojo** (6,6 cm de separación) da prácticamente lo mismo que la línea de orejas (1,2° de diferencia mediana; 28,8° frente al movimiento; 19,8° / 17,4° frente al balón; el ojo izquierdo queda a la izquierda del derecho en el 99,94% de las filas). Es **utilizable**, pero **no aporta información independiente** de las orejas (correlación 0,98): los puntos de la cabeza parecen moverse casi como un bloque rígido.
- El **jitter** fotograma a fotograma es muy bajo (0,15–0,42 cm por componente), así que "error predicho de 7 cm = ruidoso" **no se sostiene como ruido temporal**. Un sesgo fijo no es medible con estos datos.
- Pruebas sin movimiento ni balón: la oreja izquierda queda a la izquierda de la derecha en el 99,97% de las filas, la nariz delante de las orejas en el 99,77% y delante de los ojos en el 98,49% (control con marco barajado: ~50%).
- Todas las definiciones de cabeza señalan al balón mucho mejor que al azar (16,7–19,8° frente a ~90°) y mejor que los hombros (25–29°); la desviación cabeza-torso se correlaciona con la desviación balón-torso (r = 0,47; control ~0).
- **Qué no prueba**: la cabeza no tiene por qué ir alineada con el movimiento, el balón no discrimina entre definiciones y **sigue sin haber verdad de terreno de la orientación de la cabeza**.

Conclusión actual: descartar solo la definición nariz-ojos; la línea de orejas y la de ojos son utilizables y equivalentes, con la limitación de que **no hay verdad de terreno**. Los números de las notas 03 y 06 coinciden en lo demás (error predicho por articulación, alineación con el tracking, orientación frente a movimiento y balón).

Sobre confiar en SkillCorner: su propia tarjeta de Hugging Face dice que el error típico de las articulaciones es de 7–15 cm y que el torso y la cabeza salen mejor que las extremidades; es decir, **no afirman que se pueda medir la dirección de la mirada**, ni publican una validación de la orientación de la cabeza. Aceptamos lo que dicen; lo que no nos dicen, lo comprobamos. Además, *dirección de carrera* es un mal sustituto de *dirección de la cabeza* (un jugador puede correr mirando hacia otro lado), así que ninguna de estas cifras valida la orientación de la cabeza, ni a favor ni en contra. **No tenemos verdad de terreno para la orientación de la cabeza.**

### 6.5 Alineación con el tracking **[MEDIDO]**

- La posición x,y del fichero de pose frente a la del tracking en los mismos frames: mediana de 17–20 cm, percentil 90 de 40–53 cm, 1,4–2,8% con más de 1 m. No es un retraso temporal (el error es mínimo a desfase cero y crece a ambos lados) ni depende de la velocidad; son dos estimadores distintos.
- Los tobillos van ~20 cm por detrás de la posición del tracking en la dirección de carrera.
- Reloj: `pose_frame = 2,5 × tracking_frame`; solo cada 5.º frame de pose coincide exactamente con un frame par de tracking.

### 6.6 ¿Hay suficientes datos defensivos con pose?

Solo 2 partidos de una liga, así que **no se puede generalizar**. En frames de las fases defensivas (muestras a 5 Hz): ≥3 defensas de la línea con pose en el 46% / 67% de los frames; ≥5 jugadores de campo con pose en el 84% / 91%. En bloque bajo ~89% / 97% de los frames tienen ≥3 de la línea; en bloque alto solo 4% / 14%.

## 7. Validaciones realizadas: qué demuestran y qué no

| # | Validación | Resultado | Qué demuestra | Qué NO demuestra | Dónde |
|---|---|---|---|---|---|
| V1 | Lectura de los 20 partidos, índices contiguos, 22 jugadores por frame | Sin errores | El fichero es legible y consistente | Que las posiciones sean correctas | `validate_data.py` |
| V2 | Convención de direcciones (portero medio frente a `home_team_side`) | Coincide en 20/20 partidos y ambos periodos | Qué lado ataca cada equipo en cada periodo | – | `validate_data.py` |
| V3 | Eventos frente a tracking (posición del jugador en `frame_start`) | 96–99% a menos de 1,5 m tras aplicar el giro; mi comprobación de `on_ball_engagement` en 4 partidos: signo 100% coherente | Marco de coordenadas de los eventos | La precisión de las posiciones | subagente tutoriales + scratch propio |
| V4 | Enlaces entre ficheros (`phase_index`, frames) | 100% | Joins fiables | – | `01_pdf_specs.md` |
| V5 | Emparejamiento fase atacante-defensora | 1 a 1 en 8.834 fases | Los bloques son una función de la fase del atacante | – | `02_repo_tutorials_code.md` |
| V6 | PDF frente a CSV (columnas, nulos) | 28 columnas fuera del PDF; discrepancias de nombres | Qué está documentado | Cómo se calculan | `01_pdf_specs.md` (nulos en 3 partidos) |
| V7 | Cobertura de detección | Ver 2.2 | Dónde faltan datos | La causa | `detection_by_*.csv` |
| V8 | Prueba de huecos | Camino suave y sin saltos | Las posiciones no detectadas se comportan como interpolación | El error en metros | `extrapolation_quality.py` |
| V9 | Prueba de enmascarado | Tabla de la sección 2.4c | Error de métodos sencillos sobre jugadores visibles | El error del modelo de SkillCorner | ídem |
| V10 | Pose como ancla | 1% de cobertura; error mediano 0,67–6,1 m según el tiempo | Una señal débil de que el error crece con el tiempo | Una cifra de error fiable (muestra pequeña y seleccionada) | ídem |
| V11 | Coincidencia con anchura/longitud de SkillCorner | 0,10 / 0,12 m | Que usamos la misma definición | **Nada sobre precisión (es circular)** | ídem |
| V12 | Cambios de identidad por salto de velocidad | 0,0026% de los pasos | Los saltos por identidad son rarísimos | El ~3% de errores de identidad sin salto | ídem |
| V13 | Pose: cobertura, orientación, alineación, jitter | Ver sección 6 | Consistencia interna | Verdad de terreno | `pose_analyze.py` |
| V14 | Integridad de ficheros de pose | SHA-256 coincide | Descarga correcta | – | `MANIFEST.json` |
| V15 | Velocidades crudas | Percentil 99,9 = 7,9 m/s, máximo 14 m/s en una partida | Pocos valores imposibles | Que no haya ruido en la aceleración | subagente tutoriales |

## 8. Umbrales y reglas usadas hasta ahora, con su base real

Estás en lo cierto: **ninguna de estas reglas se puede usar como base de una conclusión tal como está.** Se listan para que quede constancia de su origen real. El plan para sustituirlas por algo demostrado es: (1) averiguar si SkillCorner publica una precisión de sus posiciones extrapoladas (investigación en curso, nota 05); (2) no filtrar con un umbral fijo, sino **medir cuánto cambia el resultado final** al variar el umbral (análisis de sensibilidad) y al **propagar un error de posición realista** (simulación) a la métrica; (3) presentar los resultados con y sin filtro. Hasta entonces, cualquier filtro es provisional.

| Regla | Origen | Estatus | Qué haría falta para justificarla |
|---|---|---|---|
| "≥ 3 defensas detectados" | Un subagente tabuló la supervivencia de varios filtros (`filter_survival.csv`) y propuso este | **[REGLA]**, sin derivación | Análisis de sensibilidad: calcular la métrica final con 2, 3 y 4 y mostrar que las conclusiones no cambian, o que cambian de forma controlada |
| "Defensas vistos hace ≤ 3 s" | Elegido mirando la tabla del enmascarado (error de 0,68 m a 3 s con interpolación al extremo real) | **[REGLA]**, base débil | Definir qué error acepta la métrica final (depende de su sensibilidad) y mostrar que el error causal a 3 s lo cumple. Hoy la cifra causal a 3 s es de 1,67 m (velocidad constante) |
| "Huecos ≤ 2–3 s utilizables; 3–5 s dudosos" | Misma tabla | **[REGLA]** | Ídem |
| "≥ 6 jugadores de campo detectados" | Sesgo de la anchura con solo detectados | **[REGLA]** | Mismo análisis de sensibilidad |
| "Usar los 22 para anchura y longitud" | Coincide con SkillCorner (circular) y los subconjuntos detectados dan menos anchura | Hecho observado, pero **sin demostrar que los 22 sean correctos** | Simulación de propagación de errores (sección 10) |
| "Incluir al portero en la longitud" | Sin él sale un sesgo de −20,6 m respecto a SkillCorner | **[MEDIDO]** | – |
| Recorte de velocidades a ~12 m/s | Práctica habitual; los saltos son raros (<0,003%) | **[REGLA]** | Citar literatura o calibrar con la distribución de velocidades |
| Filtro de error de pose ≤ 15 cm | Tutorial de SkillCorner | **[DOC]** | – |
| Suavizar orientaciones con ≥ 0,3–0,5 s | Ruido de 1,2–1,9° a 25 fps y oscilación real de la marcha | Medido, pero la ventana la elegimos nosotros | – |

## 9. Trampas y errores conocidos del material

| Aspecto | Qué pasa | Dónde |
|---|---|---|
| Codificación | Abrir `match.json` sin `encoding="utf-8"` falla en Windows | Notebooks del repo |
| Fechas | `pd.read_json` estropea el `timestamp` del tracking | Notebooks |
| Nombres | `Brisbane FC` y `Brisbane Roar FC` según el fichero | Unir por `team_id` |
| Subtipo de carrera | Un tutorial busca `in_behind`; el valor real es `behind` | Tutorial 02, parte 3 |
| Aggregators | `PhasesOfPlayAggregator` solo funciona con un partido a la vez; `DynamicEventAggregator` es lento | `src/features` |
| Duración | Los tutoriales usan 90 min si falta `end_time` | Notebooks |
| Frames | Cada periodo y los 5 partidos con cola sin periodo | Filtrar a periodos 1 y 2 |
| Suavizado | No hay código de suavizado a pesar de que el README lo recomienda | – |
| Pitch control | No existe en el repositorio (solo un Voronoi en el visor HTML) | – |
| `xloss_*`, `xshot_*` | 100% nulas en la partida 1925299 | Comprobar en el resto |
| `game_interruption_*` | Estaban invertidas en versiones antiguas del PDF; corregido en esta | PDF |

## 10. Qué no sabemos y cómo podría comprobarse

Ordenado por cuánto condiciona cualquier idea.

1. **Error real de las posiciones no detectadas.** No hay verdad de terreno. Opciones: (a) buscar si SkillCorner ha publicado una validación del tracking de retransmisión frente a un sistema óptico de estadio; (b) propagar el error empírico (tabla de la sección 2.4c, tomada como cota optimista) a nuestra métrica final mediante simulación (Monte Carlo) y ver cuánto varía; (c) comparar la métrica entre subconjuntos con distinta fracción detectada. **Hecho (búsqueda pública)**: no hay cifra de SkillCorner; el único estudio independiente (Crang et al.) anonimiza a los proveedores y sugiere errores de varios metros en jugadores no detectados (sección 2.3). **Siguen abiertas las vías (b) y (c)** y la pregunta a tus contactos de SkillCorner (10 preguntas listas en la nota 05, sección 6).
2. **Cómo se generan las posiciones no detectadas.** Solo hay una deducción geométrica (parece interpolación). **Hecho (búsqueda pública): no está publicado.** Solo hay texto de marketing. Pendiente de preguntar a tus contactos de SkillCorner (preguntas 1–3 de la nota 05).
3. **Precisión de los modelos de eventos** (detección de `on_ball_engagement`, EPV, presión). No publicada. Se podría comprobar contra una anotación manual de una muestra, con las limitaciones que eso tiene.
4. **Orientación de cabeza y cuerpo reales.** No hay referencia. Solo se puede evaluar consistencia.
5. **Generalización.** Solo 20 partidos de una liga y 2 con pose. Cualquier conclusión debe indicarlo.
6. **Comprobaciones en los 20 partidos: hechas.** Nulidad de `xloss/xshot` y orientación de los eventos (secciones 3.4 y 3.5). Siguen limitados a 2 partidos los datos de pose.
7. **Discrepancia de cobertura de pose: resuelta** (secciones 2.4d y 6.2). No era contradicción. Queda abierta una pregunta nueva: ¿por qué los jugadores extrapolados que sí tienen pose están a una mediana de ~3,2 m de su posición de tracking? (puede ser error de extrapolación, de identidad o de la bandera `is_detected`).

## 11. Tabla de decisión: qué datos usar

Columna *Decisión* rellenada con lo que anotaste en la página (por tanto "Sí" significa "usar", no "demostrado fiable"; la fiabilidad está en la columna anterior). Lo marcado *por analizar* queda abierto.

| Dato | Cobertura | Fiabilidad demostrada | Principal riesgo | Decisión |
|---|---|---|---|---|
| Posiciones detectadas (tracking, `is_detected = True`) | ~57% de las filas con datos | Consistentes; sin referencia externa | Ruido de ~0,2–0,3 m entre estimadores | **Sí** |
| Posiciones no detectadas (tracking) | ~43% de las filas | Suaves y sin saltos; error en metros **desconocido** | La mayoría está en huecos de más de 30 s | **Por analizar más** |
| Balón (x, y, z) | Con juego en marcha: 93% detectado, 5% rellenado, 2% ausente (ver 2.2) | Sin evaluar; no sabemos cómo se rellena | z sin evaluar | **Sí** (esencial) |
| `possession` del tracking | Hay valor solo con balón en juego | Sin evaluar | – | **Sí** |
| Fases de juego (tipo, anchura, longitud) | 100% de las fases | Etiquetas de SkillCorner, aceptadas como premisa; enlaces correctos; bloques = fase del atacante | La anchura/longitud no están definidas en el PDF | **Sí** |
| `on_ball_engagement` y sus columnas de geometría | ~17.400 eventos | Salida de un modelo sin precisión publicada (premisa: etiqueta de SkillCorner) | Marco de coordenadas propio (el del defensor) | **Sí** |
| Indicadores de resultado (`possession_danger`, `force_backward`, ...) | 100% de los engagements | Basados en EPV (modelo) | `beaten_*` y `stop_*` casi no aparecen | **Sí** |
| `last_defensive_line_*` | ~100% de los eventos | Sin evaluar contra tracking | Marco de coordenadas | **Sí** |
| `defensive_structure`, rupturas de línea | ~50% de posesiones/opciones | Modelo; solo si la defensa es "organizada" | Faltan según la situación, no al azar (ver nota debajo de la tabla) | **Interesante; por explorar** |
| Presión, EPV (por posesión) | ~89–96% de las posesiones | El README las describe (qué columnas hay y sus niveles) pero **no cómo se calculan**; el PDF no las incluye | Metodología no publicada | **Sí** |
| Opciones de pase (`passing_option`) | 48.308 eventos | Modelo de receptor | – | **Sí** |
| Agregados de temporada | 406 filas | Medias por partido | Contenido defensivo mínimo | **Sí** |
| Body pose (2 partidos) | 31–36% de las ranuras; 40–85% de los defensas según fase | Error predicho, no medido | Solo 2 partidos y sesgo hacia el balón | **Sí; falta decidir CÓMO se usa** |

**Qué significa "faltan no al azar".** Si los datos que faltan fueran un sorteo (por ejemplo, un 50% de las filas desaparece al azar), las que quedan serían una muestra representativa y se podrían analizar sin más. Aquí no es así: `defensive_structure` está vacía precisamente cuando el modelo de SkillCorner considera que la defensa **no está organizada** (contraataques, fases caóticas, defensas muy desordenadas). Por tanto, quedarnos solo con las filas donde sí hay valor equivale a analizar únicamente las defensas ordenadas, y las conclusiones no valdrían para el resto. Lo mismo pasa con los jugadores no detectados: faltan sobre todo los que están lejos del balón, no un subconjunto aleatorio.

## 12. Proyecto decidido

**Decisión (09-10-2026): The Pass You Didn't Make con tracking.** Para cada pase se evalúan todas las opciones que tenía el jugador y se separan **decisión**, **ejecución** y **apoyo**. El plan completo, con los pasos, lo que se analiza en cada uno, los criterios de "va bien / va mal" y las decisiones abiertas, está en **`docs/project_plan.md`**.

Resumen de cómo se llegó aquí:

- El tema defensivo era solo una sugerencia ("There are no fixed tracks in Analytics Cup 2.0"; Joris, PySport: "Yes, they are merely suggestions").
- Los datos y modelos de SkillCorner se aceptan como premisa; nuestra aportación es lo que ellos no dan (opciones completas, P(éxito) propia, V(s) consultable en estados hipotéticos y la descomposición).
- La idea general de valorar pases no elegidos **ya está publicada** (Fernández et al., MCPS, PAUSA); lo que reclamamos es la descomposición y, sobre todo, la salida de **apoyo**.
- La principal limitación de los datos para este proyecto: el **75,5%** de las opciones de más de 45 m tienen al receptor sin detectar en todo el evento, frente al 2,1% a menos de 10 m (sección 2.4 y plan §4.2).
- Ideas descartadas o aparcadas, y por qué: presión y contrapresión (saturado); escaneo con pose (ya lo hace otro participante de 2.0); apoyo sin balón como proyecto propio (finalista 2026); resistencia a la presión (ya existe); xG con pose (60 tiros); EPV propio desde cero (poca muestra); predicción de trayectorias (necesita muchos más partidos); buscador de jugadas (más software que análisis); *rest defence* (bien cubierta y muy dependiente de la extrapolación); balones aéreos y otras áreas menos típicas (poco interés). **Fatiga y decisión** y **apetito de riesgo según el marcador** quedan como capítulos opcionales del plan, igual que **percepción y elección con body pose** (¿el pasador vio la mejor opción?), que es el capítulo opcional preferido (2 partidos, prueba de concepto). Detalle en `docs/notes/07`, `08` y `09`.

## 12bis. Hallazgos del paso 1 (09-10-2026)

Todos **[MEDIDO]** con `archive/step1_pass_frame.py` y `pipeline/lib/step1_decision_dataset.py`.

- **Un id de jugador distinto en eventos y en tracking.** Partido 1953632: M. Ghossaini es `973077` en los eventos (35 filas en `player_id`, 2 en `player_in_possession_id`, 5 en `player_targeted_id`) y `972981` en `match.json` y en el tracking. Mismo nombre, equipo y rol, y todos sus eventos caen dentro de los frames en que `972981` está en el tracking. Es el único caso en los 20 partidos. Corregido en `load_events` (`PLAYER_ID_ALIASES`).
  - *Note (22-10-2026): `event_match_rows` = 970 vs 971 for 1953632.* The committed `outputs/data_summary.csv` was written in Step 0 (commit 2809376), before the alias existed (added in Step 1, commit 79129c0). `event_match_rows` counts `player_possession` events (deduplicated on frame_start, player_id) whose player is found in the tracking at `frame_start`. Ghossaini has exactly 1 such event (frame 56766); under `973077` it has no tracking match, under the alias `972981` it does (972981 is in the tracking at frame 56766). Hence 970 -> 971 with the current code. Not a data change (the 3 files of 1953632 match opendata `4340d27` by git hash) and not a pandas-version effect. No pipeline script reads `data_summary.csv`; every step-1 cache (`step1*`, `step1c*`) was written after the alias was added, so the decision dataset already includes this possession. Harmless; the CSV is left as written in Step 0.
- **Orientación de los eventos de posesión: giro completo de 180°** (x e y), no solo de x. La posición del pasador en `frame_start` coincide con el tracking girado a menos de 1,5 m en el 96–100% de los casos por partido (mediana 0–0,17 m).
- **`frame_end` de una posesión que acaba en pase es el último toque.** La opción de pase "targeted" acaba en el mismo frame en el 100% de los casos.
- **El saque de un balón parado casi nunca es una posesión.** Las posesiones con `game_interruption_before` son, en su gran mayoría, la del receptor del saque (`start_type` `*_reception` o `*_interception`: 1.243 pases). Quedan 116 con `start_type = unknown` cuyo balón está casi parado antes de empezar (mediana 3,7 m/s frente a 8,0 en juego abierto): probablemente el propio lanzador.
- **El campo `possession.player_id` del tracking** coincide con el pasador en `frame_end` solo en el 38,6% de los pases. No lo usamos.
- **La etiqueta `pass_outcome = offside` no cuadra con la geometría (paso 2).** De los 62 pases así etiquetados, nuestra regla de fuera de juego (ley, línea con los 11 rivales) marca al receptor en 6 (9,7%). En el frame del pase el receptor está de mediana 3,9 m **por detrás** de la línea, y en el 63% de los casos **ningún** atacante está más allá de la línea, tampoco 1 s antes ni 0,5 s después. Hay receptores en su propio campo. En cambio, entre los 13.130 pases completados la regla marca al receptor solo en el 0,67%. No sabemos qué significa exactamente la etiqueta (¿el silbato llega en otra acción?, ¿receptor mal asignado?). Consecuencia: **no sirve como verdad de terreno** para medir cuántos fueras de juego reales detecta nuestra regla. Comprobación en el historial de esta sesión, pendiente de convertir en script si se usa.
- **`high_pass` depende del resultado (paso 3).** Los 935 pases con `high_pass = True` de la muestra base son **todos completados**: la columna solo se informa bien en los pases que llegan (el PDF ya dice que en los incompletos solo es TRUE o None). No sirve como variable explicativa ni como desglose del éxito del pase.
- **Los jugadores extrapolados en el frame del pase llevan mucho tiempo sin detectar**: mediana de 8,1 s desde su última detección, percentil 90 de 61 s; 548 filas sin ninguna detección previa. Por tanto en los frames de decisión domina la extrapolación de huecos largos, la peor medida en la sección 2.4.

## 12ter. Hallazgos del paso 3 v2 (11-10-2026)

Todos **[MEDIDO]** con `pipeline/step3v2_pass_success.py`.

- **La altura del balón separa dos tipos de pase.** La altura máxima durante el vuelo tiene dos modos (0,20 m y 3,48 m; 76% / 24%), corte a 0,92 m.
- **El tiempo hasta la recepción en elevados está contaminado** si se usan todas las recepciones: el 30% de los desfases superan 5 s. Se ajusta solo con recepciones limpias (la siguiente posesión es la del receptor).
- **La altura de contacto en pases elevados** tiene mediana 0,77 m, percentil 90 2,15 m.

## 12quater. Hallazgos de los pasos 3 v3–v7 (12 a 18-10-2026)

Todos **[MEDIDO]**; detalle en los `outputs/step3v*_*.md` citados.

- **`frame_end` no es el contacto.** En el 78% de los pases (los que no son al primer toque) el contacto pasador-balón ocurre ~2 frames (0,2 s) antes de `frame_end`; en los elevados el balón ya sube en `frame_end` (+0,195 m) (`step3v5_pretest_T1_contact.csv`). Ruido de la distancia pasador-balón entre frames σ = 0,030 m; tolerancia de empate aprendida 0,083 m (`step3v5_contact_tol_*.csv`).
- **El centroide del jugador está a ~0,9 m del balón incluso al tocarlo** (percentil 95: 1,7 m). Con 10 fps no se distingue un toque de un paso cercano: una etiqueta de primer toque construida con el tracking contradice el resultado en el 18% de los pases (`step3v7_ft_label.md`).
- **La "siguiente posesión" de los eventos no es siempre el primer toque físico**: contradice el resultado del pase en el 6,6% (444 recuperaciones del rival que acaban como pase completado; 577 al revés), sobre todo por reanudaciones y recuperaciones tardías (`step3v7_factor_check.md`).
- **Quién toca primero a igual distancia (defensa frente a atacante)**: 0,11 en pases rasos, 0,76 en elevados, 2,1 en despejes (`step3v7_kappa.csv`). Depende del contexto; no hay una constante única.
- **Éxito de un centro ≠ control**: solo el 45% de los centros "completados" acaban en posesión del receptor; el resto es un toque seguido de balón suelto (`step3v7_cross_diag.md`).
- **`difficult_pass_target` de SkillCorner es su propia `xpass_completion` cortada en 0,65** (AUC 1,000): no es información independiente (`step3v5_resdiag.md`).
- **Altura máxima del balón**: el BIC prefiere 4 componentes, pero el grupo de ~0,9 m es un pase raso que bota, no una trayectoria distinta (`step3v5_traj3_pretest.md`).
- **Recepciones físicamente imposibles**: 44 completados exigirían al receptor más de 8,28 m/s (cuantil 0,999 de la velocidad observada) (`step3v5_credibility_filter.csv`).
- **Volumen para V(s)**: 66 goles y 526 tiros en 20 partidos.

## 13. Dónde está cada cosa

- **Plan del proyecto**: `docs/project_plan.md`.
- Notas detalladas: `docs/notes/01_pdf_specs.md`, `02_repo_tutorials_code.md`, `03_huggingface_bodypose.md`, `04_rules_and_past_entries.md`; `05_skillcorner_method_research.md` (hecho); `06_pose_independent_check.md` (hecho); ideas y literatura: `07_literature_ideas.md`, `08_novelty_four_ideas.md`, `09_less_typical_areas.md`.
- Resultados numéricos: `outputs/*.csv` y `outputs/extrapolation_quality.md`.
- Scripts reproducibles: `pipeline/validate_data.py`, `validate_pose.py`, `extrapolation_quality.py`, `checks_20_matches.py`, `pose_extract.py`, `pose_analyze.py`, `pose_align_scan.py`.
- Comando general (ejemplo): `<OPENDATA_REPO>\.venv\Scripts\python.exe pipeline/validate_data.py`.
