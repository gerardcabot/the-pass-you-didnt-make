---
title: Plan del proyecto
---

# Plan del proyecto: The Pass You Didn't Make (tracking)

Analytics Cup 2.0 (PySport × SkillCorner) · Fútbol · entrega 18-12-2026 · versión del 09-10-2026

Este documento recoge **las decisiones tomadas** y **el plan paso a paso** para implementarlas. Lo leerá una conversación nueva, sin contexto, que se encargará de la implementación. **Este documento decide qué se hace; la implementación no reabre decisiones sin motivo nuevo y sin consultarlo.**

## 0. Cómo usar este documento

- **Un paso cada vez.** Al terminar cada paso, la implementación se para y entrega un informe al usuario (sección 6.0). No se avanza sin su visto bueno.
- **Etiquetas** (las mismas del inventario de datos): **[DOC]** lo dice SkillCorner o un artículo; **[MEDIDO]** calculado por nosotros con un script reproducible; **[REGLA]** decisión práctica sin base demostrada (no puede sostener una conclusión); **[NO VERIFICADO]**.
- **Verificar antes de afirmar.** En este proyecto se han encontrado errores reales en informes de subagentes y en artículos publicados. Si un número parece demasiado limpio o dos fuentes se contradicen, se vuelve a la fuente.
- Los criterios de "va bien / va mal" de cada paso se fijan **antes** de ver los resultados; si se cambian, se dice por qué.
- **Norma de constantes (11-10-2026)**: ningún valor fijado en silencio. Toda constante **se aprende de los datos** o es una **[REGLA] declarada** con su justificación y un análisis de sensibilidad en el paso 7. Todas viven en un único fichero (`src/analytics_cup/params.py`). Los límites de los ajustes son amplios; un parámetro que queda en el límite es un fallo del modelo, no se arregla moviendo el límite. La geometría (tercios = L/3) usa la longitud real de cada partido.

## 1. La decisión

### 1.1 Qué es el proyecto

Cuando un jugador hace un pase, no evaluamos solo el pase que hizo, sino **todos los que podría haber hecho**, y separamos tres cosas:

| Salida | Pregunta | Definición |
|---|---|---|
| **Decisión** | ¿Eligió bien entre lo que tenía? | Percentil de la opción elegida entre las disponibles, por bandas de distancia |
| **Ejecución** | ¿Ejecutó bien lo que eligió? | Resultado real menos el EV de la opción elegida |
| **Apoyo** | ¿Le dieron opciones sus compañeros? | Veredicto "no había buena opción", atribuido a los jugadores sin balón, separando **ahogado** (pocas líneas viables) de **yermo** (hay líneas, pero no llevan a ningún sitio) |

**Titular**: el resultado (quién decide, ejecuta y apoya bien), **no** "cómo hacerlo con datos de retransmisión". La robustez frente a la extrapolación es una sección del proyecto, no su motivo.

### 1.2 Qué reclamamos y qué no

- **Reclamamos**: la descomposición decisión / ejecución / apoyo **para todos los pases**, y sobre todo la salida de **apoyo** (según la revisión de la bibliografía del 26-08-2026 nadie publica un veredicto por pase de "no había buena opción" atribuido a los compañeros).
- **No reclamamos** (se cita): la maquinaria de enumerar opciones, valorarlas y comparar (Power et al. 2017; Fernández, Bornn & Cervone 2019/2021; Dick, Link & Brefeld 2022); el *timing* óptimo del pase (PAUSA, Sloan 2026); la evaluación contrafactual de pases (MCPS, Kang & Narasimhan, CVSports 2026); la atribución a defensores (DEFCON, 2025).
- **Frase prohibida**: "hemos construido un modelo contrafactual de opciones de pase". Existe.
- **Criterio de fracaso** (del plan original): si la descomposición no aporta nada que no se vea ya con el EPV o el xPass de SkillCorner, no hay proyecto, aunque la canalización funcione. Se comprueba **pronto** (paso 5).

### 1.3 Niveles de "lo que no pasó"

| Nivel | Qué es | Estado |
|---|---|---|
| 1 | Foto congelada en el momento del pase (el plan original sobre 360) | Base |
| **2** | **Simulación física corta**: vuelo del balón y llegada de cada jugador con su velocidad; pases al espacio (el receptor donde llegaría) | **Núcleo del proyecto** |
| 3 | Simulación aprendida de cómo sigue la jugada (modelo generativo de los 22 jugadores) | **Experimento opcional** con criterio de abandono fijado antes (paso 9) |

## 2. Premisas y decisiones heredadas

### 2.1 Premisas acordadas

- **Los datos y modelos de SkillCorner se aceptan como premisa** (tracking, eventos, fases, `xpass_completion`, `xthreat`, EPV, presión). Regla: **son materia prima o referencia de comparación; nuestra aportación es lo que ellos no dan**.
- Su EPV existe **solo para lo que pasó** (una columna por evento real). Para valorar opciones no elegidas hace falta una V(s) **nuestra** que se pueda consultar en estados hipotéticos.
- La precisión de las posiciones extrapoladas es **desconocida** (pregunta enviada a SkillCorner el 09-10-2026 por el Discord de PySport y a un contacto). El proyecto no se bloquea esperando: se diseña con análisis de sensibilidad (paso 7).

### 2.2 Decisiones heredadas del plan original (no reabrir sin motivo nuevo)

| Decisión | Motivo (del handoff) |
|---|---|
| **Percentil, no *argmax*** | El máximo es frágil; una sola opción mal estimada domina, y E[max de k] crece con k |
| **Recompensa universal; preferencia de riesgo por equipo** | Condicionar V por equipo es circular. La condicionalidad por equipo es de Rahimian, Van Haaren & Toka: citar, no titular |
| **V(s) entrenada, no xT** | xT es una rejilla estática ciega a los defensores |
| **Una sola V(s) para éxito y pérdida** | Si salen de estimadores distintos, la diferencia arrastra sesgo de arquitectura |
| **Sin umbral de viabilidad** | Enumerar todas las opciones y ponderar; un pase del 35% hacia una zona mucho mejor puede dominar |
| **P(éxito) por vía física primero** | Evita la censura: las opciones no elegidas nunca se observan con éxito |
| **Excluir balón parado** | El mayor error individual de Ferreira es un lanzamiento de falta |
| **Sin aprendizaje por refuerzo en la v1** | Queremos puntuar decisiones, no prescribir una política; basta una función de valor |
| **Percentil condicionado por la distancia** | Las opciones lejanas están peor observadas (sección 4.2). **Revisado el 09-10-2026 con evidencia nueva** (paso 2): se cambian las bandas por una ponderación continua por distancia, y se ha medido que dentro de una misma distancia la extrapolación depende del ángulo, así que el condicionamiento no la vuelve uniforme; se trata con análisis de sensibilidad (paso 7) |
| **Calidad del receptor y contexto de partido: fuera de la v1** | Trampas de muestra, circularidad y comparabilidad. El contexto entra como variables, sin redefinir V |

### 2.3 Lo que cambia respecto al plan original sobre 360

- **Resuelto por el tracking**: identidades de jugador y velocidades (en 360 estaban bloqueadas), y con ello el "gate de receptores" (¿el receptor real está entre las opciones?) **ahora es computable**.
- **Reaparece de otra forma**: las opciones lejanas. En 360 desaparecían; aquí existen pero con posición extrapolada (sección 4.2).
- **Escala**: 20 partidos frente a los 3.512 de StatsBomb. Una V(s) propia entrenada desde cero tiene poca muestra: de ahí la variante "destilar el EPV de SkillCorner" (paso 4).
- **Se pierde el argumento** "lo hago con 360, que es lo que tienen los clubes". El titular es el resultado.

## 3. Dónde está cada cosa

| Qué | Ruta |
|---|---|
| Código del proyecto (futuro repo de GitHub) | `<REPO>` |
| Datos de SkillCorner (no modificar) | `<OPENDATA_REPO>` |
| Body pose (2 partidos), PDFs de especificación, derivados grandes | `<POSE_ROOT>\` |
| **Documentación del proyecto original** (plan, datos, Gate 1, análisis de Ferreira, Burriel & Buldú y Rahimian, lecturas, artículos en PDF) | `<PREVIOUS_PROJECT>\Documentation` (en catalán; empezar por `00-HANDOFF.md` y `01-Pla.html`). Usar esta copia, no la de `REPOS\propis` |
| Scripts del Gate 1 sobre 360 (referencia de diseño, no se reutilizan los datos) | `<PREVIOUS_PROJECT>\gate1` |
| **Inventario de datos y validaciones** (qué hay en los datos, qué está medido, qué no se sabe) | `football-project/docs/data_inventory.md` |
| Notas de detalle | `football-project/docs/notes/01_pdf_specs.md` (especificación de eventos y fases), `02_repo_tutorials_code.md` (código y tutoriales del repo de SkillCorner), `03_huggingface_bodypose.md` y `06_pose_independent_check.md` (pose), `04_rules_and_past_entries.md` (normas y entradas anteriores), `05_skillcorner_method_research.md` (qué publica SkillCorner sobre su tracking; 10 preguntas), `07_literature_ideas.md`, `08_novelty_four_ideas.md`, `09_less_typical_areas.md` (bibliografía y novedad) |
| Código existente | `football-project/src/analytics_cup/` (`config.py`, `loaders.py`), `football-project/scripts/` (validaciones), `football-project/outputs/` (CSV de resultados) |
| Python | `football-project\.venv\Scripts\python.exe` (3.11; versiones en `requirements.txt`). Decidido en el paso 0 |

## 4. Datos: lo imprescindible (detalle en el inventario)

### 4.1 Volumen [MEDIDO, 20 partidos]

| Qué | Cuántos |
|---|---|
| Posesiones de jugador | 18.710 |
| ... que acaban en pase | 16.072 (13.449 completados, 2.561 fallados, 62 fuera de juego) |
| Opciones de pase de SkillCorner (`passing_option`) | 48.308 (≈3 por pase; solo las de `passing_option_score` > 0,6 o el receptor real) |
| Jugadores con ≥50 pases | 111 (de 267) |
| EPV disponible en posesiones | 96,7% (`pass_epv_total`: 80,1%) |
| Portador nunca detectado durante su posesión | 1,48% |

### 4.2 La limitación principal

Opciones de pase cuyo receptor no se detecta en ningún momento del evento, por distancia al portador [MEDIDO]: **2,1%** (0–10 m), 8,6% (10–20), 24,5% (20–30), 48,4% (30–45), **75,5%** (más de 45 m). Es el mismo gradiente del Gate 1 con 360 (1,37% a 65,37%), pero aquí la opción existe con **posición extrapolada de error desconocido**. Un estudio independiente con tres proveedores anónimos (Crang et al., arXiv 2508.19477) sugiere errores de varios metros en jugadores no detectados; no es atribuible a SkillCorner.

### 4.3 Trampas conocidas (no olvidar)

- **Coordenadas**: el tracking es crudo (los equipos cambian de campo en el descanso; dirección en `match.json` → `home_team_side`). Los eventos de posesión, opciones y carreras están en el marco "el equipo con posesión ataca hacia +x". Los `on_ball_engagement` están en el marco **del defensor** (verificado en los 20 partidos; el PDF dice lo contrario).
- La longitud del campo varía (104, 105 o 106 m).
- ~26% de los frames están vacíos (casi todos fuera de juego); 5 partidos tienen ~11–13 mil frames finales con `period` nulo: filtrar a periodos 1 y 2.
- Suavizar velocidades **por tramos continuos** (el README de SkillCorner lo recomienda; no hay código para ello en su repo).
- Abrir `match.json` con `encoding="utf-8"` (falla en Windows si no).
- `xloss_*` y `xshot_*` son 100% nulas en posesiones (solo tienen valores en `on_ball_engagement`).
- Unir equipos por `team_id`, no por nombre.

## 5. Recursos

Lista oficial de la competición: <https://pysport.org/analytics-cup/editions/analytics-cup2/resources>. Columna "Uso" = opinión sobre su utilidad para este proyecto.

| Recurso | Tipo | URL | Uso |
|---|---|---|---|
| Datos de fútbol (A-League 2024/25) | Datos | <https://github.com/SkillCorner/opendata> | Base (ya descargados) |
| Presentaciones de finalistas 2026 | Vídeo | <https://pysport.org/analytics-cup/videos> | Ver antes de preparar el vídeo de 1 minuto |
| Entregas de la edición 1.0 | Colección | <https://pysport.org/analytics-cup/submissions> | Ver cómo presentaron README y vídeo |
| kloppy | Librería | <https://kloppy.pysport.org/> | Carga y estandarización (opcional; ya hay loaders propios) |
| databallpy | Librería | <https://databallpy.readthedocs.io/en/latest/> | Velocidades, sincronización; el ganador de 2026 acabó como módulo aquí |
| floodlight | Librería | <https://floodlight.readthedocs.io/en/latest/> | Análisis general de datos deportivos |
| unravelsports | Librería | <https://unravelsports.readthedocs.io/en/latest/> | Redes de grafos sobre tracking: candidato para el modelo de opciones o V(s) |
| ML-KULeuven | Código de investigación | <https://github.com/ML-KULeuven/> | Grupo de un-xPass, VAEP y socceraction: base de la bibliografía de valor de acciones |
| Hyunsung Kim | Código de investigación | <https://github.com/hyunsungkim-ds/> | Trayectorias y tracking; posiblemente relacionado con DEFCON [NO VERIFICADO] |
| Soccer Analytics Handbook | Tutorial | <https://github.com/devinpleuler/analytics-handbook> | Introducciones (pitch control, etc.) |
| Visual Exploratory Behaviour (U.S. Soccer) | Código de investigación | <https://github.com/USSoccerFederation/ssac26_visual_exploratory_behavior> | Escaneo con orientación de la cabeza: referencia para el capítulo de body pose (paso 9) |
| skillcornerviz | Librería | <https://github.com/SkillCorner/skillcornerviz> | Visualizaciones al estilo SkillCorner |
| mplsoccer | Librería | <https://mplsoccer.readthedocs.io/en/latest/> | Campos y gráficos (usar `pitch_type="skillcorner"` con la longitud real) |
| tldrlegal | Referencia | <https://www.tldrlegal.com/> | Licencias (la competición exige licencia de código abierto) |

Bibliografía clave (detalle y estado de verificación en `01-Pla.html` §07–08 y en las notas 07 y 08): Power et al. (KDD 2017); Fernández, Bornn & Cervone (Machine Learning 2021, arXiv 2011.09426); Dick, Link & Brefeld (DMKD 2022); Kang & Narasimhan, MCPS (arXiv 2606.11120); Kim et al., DEFCON (arXiv 2512.10355); Lee, Jo, Hong, Bauer & Ko, *Valuing La Pausa* (Sloan 2026); Burriel & Buldú (StatsBomb 2021); Rahimian, Van Haaren & Toka (IJSSC 2024); Cervone et al. (JASA 2016); Overmeer, Janssen & Nuijten (icSPORTS 2025, benchmark de EPV).

## 6. Plan paso a paso

### 6.0 Formato del informe al final de cada paso

1. Qué se ha hecho (scripts y salidas).
2. Números clave, con etiqueta [MEDIDO].
3. ¿Se cumplen los criterios de "va bien"? ¿Saltó alguna alarma?
4. Decisiones que tiene que tomar el usuario, con una recomendación y sus motivos.
5. Qué se ha actualizado en este plan o en el inventario.

### Paso 0. Preparación

- **Objetivo**: entorno y repositorio listos; el contexto leído.
- **Hacer**: `git init` local en `football-project` (sin subir a GitHub hasta que el usuario lo diga); decidir el entorno de Python; estructura de carpetas; leer este plan, el inventario, `00-HANDOFF.md` y `01-Pla.html`.
- **Decidir**: entorno (reutilizar el `.venv` de `opendata` o uno propio); licencia (MIT, como el resto del concurso, salvo que el usuario diga otra cosa).
- **Va bien si**: los loaders cargan los 20 partidos; los scripts de validación existentes se ejecutan.
- **Estado (09-10-2026): cerrado.** Decidido por el usuario: `.venv` propio en `football-project` (Python 3.11, versiones fijadas en `requirements.txt`, con `scikit-learn`, `statsmodels` y `pyarrow`) y licencia MIT. Se borra `main.py` (plantilla de PyCharm) y se reescribe el README (provisional, en inglés). El test de humo da lo mismo con el entorno nuevo.
  - `git init` local (rama `main`, sin commits ni remoto). `.gitignore`: se añaden `.idea/` y `!outputs/*.md`.
  - Nuevo `pipeline/step0_load_check.py` → `outputs/step0_load_check.csv`: los cuatro loaders cargan los 20 partidos; frames contiguos desde 0; 22 jugadores en todo frame no vacío de los periodos 1–2; el 100% de los `frame_start` de eventos existe en el tracking **[MEDIDO]**. Los volúmenes de §4.1 se reproducen exactos (18.710 / 16.072 / 13.449 / 2.561 / 62 / 48.308; EPV 96,7% y 80,1%; 1,48%; 111 de 267) **[MEDIDO]**.
  - `validate_data.py`, `checks_20_matches.py` y `extrapolation_quality.py --no-pose` se ejecutan y regeneran sus CSV **idénticos byte a byte** a los anteriores **[MEDIDO]**.
  - **No ejecutables ahora**: `validate_pose.py`, `pose_extract.py` y la parte de pose de `extrapolation_quality.py`, porque `E:` no está montado. No bloquea nada hasta que se use la pose.
  - Los ficheros de `opendata/data` coinciden con el commit `4340d27` de su repo (87 de 87 por hash). El índice git de `opendata` está vacío (todo aparece borrado y sin seguimiento); no afecta a los datos y no se ha tocado.

### Paso 1. Conjunto de datos de decisiones

- **Objetivo**: una tabla con un registro por pase en su momento de decisión: los 22 jugadores (posición, velocidad suavizada, `is_detected`, tiempo desde la última detección), balón, contexto (fase, marcador, minuto) y resultado.
- **Hacer**: identificar el frame del pase (por ejemplo `frame_end` de la posesión que acaba en pase; comprobar contra el tracking); normalizar la dirección de ataque; calcular velocidades por tramos continuos; marcar y excluir balón parado.
- **Analizar**: cuántos pases quedan tras cada filtro; distribución de velocidades (picos imposibles); cobertura de detección del pasador, del receptor real y de los defensores cercanos.
- **Decidir**: qué frame representa la decisión; método y ventana de suavizado; cómo se identifica el balón parado (por ejemplo `start_type`, `game_interruption_before` o fases `set_play`); definición de posesión (la del plan original, adoptada de Rahimian et al., o la de SkillCorner).
- **Va bien si**: quedan del orden de 12–15 mil pases de juego abierto; velocidades plausibles (comparar con el percentil 99,9 de ~8 m/s medido en el inventario).
- **Va mal si**: el frame del pase no cuadra con la posición del balón en el tracking en una parte apreciable de los casos.
- **Criterios concretados antes de mirar (09-10-2026)**. Los umbrales son **[REGLA]**; se publicará la distribución completa para que ningún umbral sostenga una conclusión por sí solo.
  - *Cuadre del frame*: en el frame de decisión elegido, distancia balón–pasador ≤ 2 m en **≥ 90%** de los pases con balón y pasador detectados. **Va mal** si < 80%.
  - *Volumen*: 12.000–15.000 pases de juego abierto tras los filtros.
  - *Velocidades suavizadas*: percentil 99,9 ≤ 9 m/s y < 0,01% de valores > 12 m/s.
  - *Cobertura de detección* (pasador, receptor real, defensores cercanos): sin umbral; se describe.
- **Decidido por el usuario (09-10-2026)**: (1) frame de decisión = `frame_end` (`−1` como sensibilidad en el paso 7); (2) velocidades con Savitzky-Golay de 7 frames y grado 2, por tramos continuos, sin cortar en los cambios detectado/extrapolado; los saltos > 12 m/s se marcan, no se recortan; (3) balón parado: se excluyen la fase `set_play`, los lanzadores (`start_type = unknown` con interrupción previa) y los fueras de juego → **15.573 pases**; las recepciones de saque se quedan con la marca `after_restart` (variante estricta de 14.351 para el paso 7); (4) la definición de posesión se aplaza al paso 4, que es donde se usa.
- **Estado (09-10-2026): cerrado.** Scripts `step1_pass_frame.py` y `step1_decision_dataset.py`; módulo `src/analytics_cup/tracking.py`; tabla en `outputs/cache/step1_passes.parquet` (un pase por fila) y `step1_players.parquet` (22 jugadores por pase).
  - *Frame del pase*: `frame_end` de la posesión es el último toque. El balón sale entre `frame_end` y `+1` (velocidad mediana 5,3 → 8,4 → 11,4 m/s), y la opción "targeted" de SkillCorner acaba en ese mismo frame en el 100% de los casos **[MEDIDO]**.
  - *Cuadre*: distancia balón–pasador ≤ 2 m en el **86,9%** con `frame_end` (87,6% con `−1`); mediana 1,24 m **[MEDIDO]**. **No cumple el ≥ 90% fijado; tampoco cae en "va mal" (< 80%).** Los casos lejanos se concentran en pases al primer toque (26,7% a > 2 m) y cabezazos (47,6%); con posesiones de más de 0,5 s, el 7–9% **[MEDIDO]**. Lectura: a 10 fps el balón recorre ~1,5 m entre frames, así que es resolución temporal, no un frame mal elegido (la distancia mínima está en `−1/0` y crece desde `+1`). No se cambia el criterio a posteriori.
  - *Volumen* **[MEDIDO]**: 16.072 → sin fase `set_play` 15.747 → sin tomadores de saque 15.636 → sin fuera de juego 15.578 → con pasador presente en el tracking **15.573**. Variante estricta (sin ninguna posesión que empiece tras una interrupción): **14.351**. La base supera en 573 el rango orientativo de 12–15 mil.
  - *Velocidades* (Savitzky-Golay, 7 frames, grado 2, por tramos continuos) **[MEDIDO]**: p99,9 por partido mediana 8,17 m/s (máximo entre partidos 8,66); > 12 m/s en 0,0022% (detectados) y 0,0035% (extrapolados). En los frames de decisión: p99,9 7,82 m/s, 6 valores > 12 de 353.408. Cumple. Cortar también en los cambios detectado/extrapolado no cambia nada apreciable.
  - *Cobertura en el frame del pase (base)* **[MEDIDO]**: pasador detectado 97,1%; balón 98,1%; receptor real presente 99,98% y detectado 81,6% (97,3% a 0–10 m, 86,5% a 10–20, 67,8% a 20–30, 38,5% a 30–45, 15,9% a > 45); los 3 rivales más cercanos detectados en el 91,5%.

### Paso 2. Conjunto de opciones y gate de receptores

- **Objetivo**: para cada pase, las opciones candidatas (todos los compañeros; opcionalmente puntos de espacio).
- **Hacer**: construir las opciones; aplicar el filtro de fuera de juego (la ley, como en el plan original); cruzar con las opciones de SkillCorner.
- **Analizar**:
  - **Gate de receptores** (no computable en 360, ahora sí): % de pases cuyo receptor real está en nuestro conjunto de opciones.
  - % de pases cuyo receptor real está entre las opciones de SkillCorner (umbral 0,6).
  - Por banda de distancia, % de opciones con posición extrapolada.
- **Decidir**: solo compañeros, o también espacio (el plan original lo dejaba como trabajo futuro; con velocidades es posible); bandas de distancia definitivas para el percentil (partiendo de 0–10, 10–20, 20–30, 30–45, 45+ m).
- **Va bien si**: el receptor real está en el conjunto casi siempre (fallos explicables: fuera de juego mal calculado, receptor no identificado).
- **Va mal si**: una parte apreciable de receptores reales queda fuera.
- **Criterios concretados antes de mirar (09-10-2026)**, umbrales **[REGLA]**:
  - *Gate de receptores*: receptor real dentro de nuestro conjunto (compañeros en el campo, tras el filtro de fuera de juego) en **≥ 98%** de los pases con receptor identificado. **Va mal** si < 95%.
  - *Filtro de fuera de juego*: entre los pases **completados**, receptor marcado en fuera de juego por nuestra regla en **≤ 2%** (en 360 se midió 0,64–2,17%). **Va mal** si > 5%.
  - *Extrapolación por banda* y opciones de SkillCorner: sin umbral; se describen.
- **Forma de trabajo**: la implementación la hace un subagente; las cifras clave se verifican contra los ficheros antes de darlas por buenas.
- **Decidido por el usuario (09-10-2026)**:
  - *Fuera de juego*: la ley tal cual, sin margen (márgenes de 0,5 y 1 m solo como sensibilidad en el paso 7). La etiqueta `offside` de SkillCorner no se usa (inventario §12bis).
  - *Opciones*: solo compañeros, pero en el paso 3 cada uno se valora tanto al pie como en el punto al que llegaría con su carrera (pase al espacio); hay que validar ambos con el tracking. Puntos de espacio sin receptor: trabajo futuro.
  - *Sin bandas de distancia*: el percentil compara la opción elegida con las demás **ponderadas por similitud de distancia** (núcleo continuo; anchura [REGLA], probada con varios valores en el paso 7). Las bandas solo se usan para resumir en tablas. Coste aceptado: no se puede afirmar "tenías que haber jugado largo en vez de corto".
  - *Alarma del ángulo*: se marca y no se corrige ahora. Cada opción lleva `is_detected` y `time_since_detection`. En el paso 7 se mide si las conclusiones cambian (solo detectadas frente a todas; Monte Carlo moviendo las extrapoladas 1, 3 y 6 m). Cuando SkillCorner responda, se decide cómo tratarla.
- **Estado (09-10-2026): cerrado.** Script `pipeline/step2_option_set.py` (subagente); salidas `outputs/step2_*.csv` y `outputs/cache/step2_options.parquet`. Las cuatro cifras principales, **reproducidas con código independiente**:
  - *Gate de receptores*: **98,86%** (15.392 de 15.570 pases con receptor identificado) **[MEDIDO]**. Cumple. Los 178 fallos son todos receptores eliminados por nuestro filtro de fuera de juego; ninguno falta del tracking. Completados 99,33%, fallados 96,31%.
  - *Falsos positivos de fuera de juego entre completados*: **0,67%** (88 de 13.130) **[MEDIDO]**. Cumple. No dependen de si los defensores de la línea están detectados (0,62 / 0,73 / 0,75% con 0 / 1 / 2 detectados); el 74% está a menos de 1 m de la línea (ruido de 10 fps y de posición).
  - *Opciones de SkillCorner* (`passing_option_score` ≥ 0,6, que coincide al 100% con `predicted_passing_option`): receptor real entre ellas en el **85,91%** de los pases; 2,62 opciones por pase frente a 9,66 nuestras **[MEDIDO]**.
  - *Extrapolación por banda* (opciones no detectadas en el frame del pase) **[MEDIDO]**: 3,5% (0–10 m), 14,2% (10–20), 37,5% (20–30), 57,5% (30–45), 76,2% (> 45). Completación de la opción elegida: 86,5 / 89,7 / 80,7 / 57,2 / 46,3%.
  - **Hallazgo que afecta a §2.2 (percentil por bandas)**: dentro de cada banda la extrapolación **no es uniforme**; depende sobre todo del ángulo. Las opciones hacia atrás están más a menudo sin detectar (+28,6 pp a 10–20 m, +43,1 pp a 20–30 m frente a las de hacia delante) y las laterales menos (−38,1 pp a 30–45 m) **[MEDIDO]**, regresión logística por banda con errores agrupados por partido, `step2_missingness_regression.csv`. El supuesto heredado de 360 ("dentro de la banda el sesgo pasa a ser varianza") no se cumple aquí tal cual.
  - *Desplazamiento del receptor* entre el frame del pase y la recepción (completados) **[MEDIDO]**: mediana 2,62 m, p90 7,41 m; > 5 m en el 20,8% (57% a 30–45 m, 78% a > 45 m).

### Paso 3. P(éxito) por opción

- **Objetivo**: probabilidad de que el pase a cada opción llegue, con modelo **propio**.
- **Hacer**: modelo físico de intercepción (vuelo del balón, tiempo de llegada de cada jugador según posición y velocidad; en la línea de Dick et al. y del pitch control de Spearman); calibrar sus parámetros con los pases ejecutados.
- **Analizar**: calibración (diagrama de fiabilidad), Brier y AUC sobre pases ejecutados, por partido (validación cruzada dejando un partido fuera); comparación con `xpass_completion` de SkillCorner; rendimiento por banda de distancia y según el receptor esté detectado o extrapolado.
- **Decidir**: modelo físico puro, físico calibrado, o un modelo aprendido (por ejemplo una red de grafos) si el físico falla. Si se entrena un modelo con resultados, **declarar la censura** en el README.
- **Va bien si**: calibración razonable fuera de muestra y ordenación de opciones comparable a la de SkillCorner.
- **Atención**: validar con pases ejecutados solo cubre la mitad fácil; las opciones no elegidas no tienen verdad de terreno. Decirlo.
- **Criterios concretados antes de mirar (09-10-2026)**, umbrales **[REGLA]**, siempre fuera de muestra (validación cruzada dejando un partido fuera):
  - *Calibración*: error de calibración esperado (ECE, 10 bins) ≤ 0,03 y pendiente de calibración entre 0,8 y 1,2.
  - *Ordenación*: AUC en pases ejecutados no más de 0,05 por debajo del `xpass_completion` de SkillCorner sobre los mismos pases. **Va mal** si queda más de 0,10 por debajo o si el AUC es < 0,70.
  - *Al pie frente al espacio*: se informa de ambas variantes; se elige la que mejor valide, sin umbral fijo.
  - Se describen sin umbral: rendimiento por distancia, con receptor detectado o extrapolado, y en pases altos (`high_pass`).
- **Decidido por el usuario (11-10-2026)**: la v1 (abajo) se guarda como referencia y se **rehace el paso 3** con un modelo único: para cada compañero se busca el mejor destino a lo largo de su carrera (al pie y al espacio en el mismo modelo), con trayectoria rasa o elevada (física del pase elevado ajustada con la altura real del balón en los pases ejecutados; la altura no entra como variable de entrada), y factores de fútbol que modulan la física (presión sobre el pasador y otros pocos, interpretables). Sin constantes fijadas en silencio. Validación con 5 grupos de 4 partidos, si no pierde rendimiento frente a 20. El modelo aprendido queda solo como comparación.
- **Estado v1 (10-10-2026)**. Script `archive/step3_pass_success.py` (subagente; corregido un error que sobrescribía la coordenada y; ejecutado con 1 proceso por memoria, 3,5 h, `STEP3_WORKERS`). Salidas `outputs/step3_*.csv`, `step3_reliability.png`, `outputs/cache/step3_option_psuccess.parquet`. AUC y ECE **reproducidos con código independiente**.
  - *Modelo*: física de intercepción (tiempo de vuelo del balón T(d) = 0,48 s + d / 17,3 m/s ajustado con las recepciones; tiempo de llegada de Spearman con reacción y velocidad máxima; control con tasas en competencia), parámetros por máxima verosimilitud en los pases ejecutados con validación cruzada dejando un partido fuera, y calibración de Platt dentro de cada pliegue. **Reintroduce parte de la censura** (se ajusta con pases ejecutados): declararlo.
  - *Física pura con parámetros de la literatura*: AUC 0,858 pero **mal calibrada** (ECE 0,082, pendiente 0,54; predice 0,76 de media frente a 0,84 real) **[MEDIDO]**. No cumple.
  - *Física ajustada y calibrada, al espacio*, sobre los 14.729 pases con valor de SkillCorner **[MEDIDO]**: AUC **0,874** frente a **0,905** de SkillCorner (−0,031); ECE 0,025; pendiente 1,02. **Cumple los criterios.** En los 15.570 pases: AUC 0,862, ECE 0,023.
  - *Al pie frente al espacio*: métricas casi iguales (AUC 0,873 frente a 0,874). Pero al espacio el destino queda a 1,25 m de la recepción real frente a 2,62 m, y sus parámetros son plausibles (reacción 0,73 s, velocidad efectiva 3,4 m/s, los defensores controlan con la mitad de tasa que el receptor). **Al pie, la velocidad máxima ajustada cae en el límite inferior (2,0 m/s) en los 21 ajustes, con reacción 0: físicamente implausible** **[MEDIDO]**.
  - *Puntos débiles* **[MEDIDO]**: pases cortos de 0–10 m (AUC 0,746 frente a 0,846 de SkillCorner) y pases de más de 30 m (ECE 0,112, igual de mal que SkillCorner, 0,117). Con receptor extrapolado, AUC 0,895 frente a 0,902.
  - *Comparador aprendido* (gradient boosting con distancia, ángulo, defensores cerca de la línea y la P física): AUC 0,888, mejor que la física, pero entrenado con resultados (censura) y con una pequeña fuga en la variante que usa la P física.
  - *Concordancia con SkillCorner en opciones no elegidas*: Spearman 0,70 (al espacio) y 0,73 (al pie) sobre 26.719 opciones.
- **Estado v2 (11-10-2026)**. Script `pipeline/step3v2_pass_success.py` (subagente; 2,6 h con 2 procesos, ~0,4 GB cada uno). Constantes en `src/analytics_cup/params.py` etiquetadas LEARNED / REGLA / GEOMETRY / NUMERIC / TABLE_ONLY (`outputs/step3v2_constants.csv`). Salidas `outputs/step3v2_*.csv`, `step3v2_reliability.png`, `outputs/cache/step3v2_option_psuccess.parquet`. AUC, ECE y pendiente del modelo final **reproducidos con código independiente**.
  - *Modelo*: destinos cada 1 m a lo largo de la carrera del receptor; trayectoria rasa o elevada (corte 0,92 m por mezcla gaussiana sobre la altura máxima real del balón); vuelo rasa 0,44 s + d/16,4 m/s, elevada 0,68 s + d/20,5 m/s; frenado del raso 0,29/s; parábola del elevado ajustada (ápice 1,00 frente a 1,23 de la gravedad pura). Llegada de Spearman y tasas de control en competencia; los factores de fútbol modulan la tasa de fallo de control del receptor. P(opción) = máximo sobre destinos y trayectorias. Máxima verosimilitud, 5 grupos de 4 partidos, Platt dentro del pliegue **[MEDIDO]**.
  - *Ablación* en los 14.729 pases con valor de SkillCorner, fuera de muestra **[MEDIDO]**: física rasa AUC 0,876 / ECE 0,023; + elevado 0,881 / 0,017; **+ factores (final) 0,886 / 0,0105 / pendiente 1,02**; SkillCorner 0,905 / 0,009. v1 era 0,874 / 0,025. **Cumple los criterios** (−0,019 de AUC). El comparador aprendido da 0,887.
  - *Factores* (β sobre el fallo de control; IC 95% remuestreando partidos, con la física fija, por tanto **demasiado estrechos**) **[MEDIDO]**: elevado 4,0 [3,6; 4,6]; cabeza 2,7 [2,3; 3,2]; primer toque 1,2 [0,9; 1,6]; log distancia al rival más cercano −0,21 [−0,40; −0,01]; velocidad de cierre del rival −0,21 [−0,40; −0,05] (signo contraintuitivo); velocidad del pasador 0,08 [−0,06; 0,20]; receptor hacia el balón −0,23 [−0,46; 0,02]; receptor en perpendicular 0,47 [0,36; 0,66]. Los factores se ajustan con resultados: **reintroducen censura**.
  - *Mal especificado* **[MEDIDO]**: la incertidumbre de la carrera σ_run queda en su límite superior (5) en el ajuste final, en 3 de 5 pliegues de C, en B y en 4 de 5 pliegues de A; la altura alcanzable h_reach en 0,12 m, casi en su límite inferior y con verosimilitud plana (no identificada; la altura real de contacto en elevados tiene mediana 0,77 m). La física rasa sola repite la firma de la v1 al pie (reacción 0,08 s, velocidad 2,2 m/s).
  - *Puntos débiles* **[MEDIDO]**: 0–10 m AUC 0,803 (v1 0,746, SkillCorner 0,846); más de 30 m ECE 0,080, pendiente 0,72; pases elevados observados AUC 0,683, ECE 0,125, pendiente 0,49 (malo); el modelo elige trayectoria elevada solo en el 32% de los elevados reales. Receptor extrapolado: AUC 0,897 frente a 0,902.
  - *Destino*: mediana 1,54 m de la recepción real (al pie 2,62 m; v1 al espacio 1,25 m); el 40% de los completados eligen t = 0 (al pie).
  - *5 frente a 20 pliegues* (sobre la v1): AUC 0,8744 frente a 0,8737, ECE 0,026 frente a 0,025. Sin pérdida.
  - *Pendiente*: los pliegues arrancan desde el ajuste completo (fuga leve, igual que la v1); el paso 2 importa ahora los tercios por partido (cambia `x_zone` en 291 de 155.730 filas) pero **no se ha vuelto a ejecutar**; no se hizo la comprobación con `speed_difference`; queda fijo el pasillo de 3 m del comparador aprendido.

- **Decidido por el usuario (11-10-2026)**: no hay prisa; se arregla todo lo arreglable. Se lanza la v3 para diagnosticar y corregir los cinco problemas de la v2.
- **Estado v3 (12-10-2026)**. Script `pipeline/step3v3_pass_success.py` (subagente; 5,5 h de ajuste con 2 procesos). Diagnósticos escritos antes de ajustar en `outputs/step3v3_diagnostics.md`; trazas, tabla por pliegue, diagnóstico por pase (`outputs/cache/step3v3_pass_diag.parquet`), 50 peores casos y comparación v2/v3 por segmento. AUC, ECE y pendiente **reproducidos con código independiente**.
  - *Final* (14.729 pases, fuera de muestra) **[MEDIDO]**: AUC **0,892**, ECE 0,0107, pendiente 1,00; SkillCorner 0,905 (−0,014). **Cumple.** v2 0,886; comparador aprendido 0,881.
  - *σ_run*: la extrapolación a velocidad constante **sí** es buena (falla 1,05 m de mediana frente a 2,55 m si el receptor estuviera quieto); el problema era que la rama de carrera ponía al receptor siempre a tiempo. Eliminada: el receptor llega con el mismo tiempo de Spearman que el resto, sobre una rejilla alrededor de su carrera con radio aprendido. Ningún parámetro físico en el límite ni sin identificar en los 18 ajustes; reacción 0,22–0,32 s, velocidad 4,0–4,4 m/s **[MEDIDO]**.
  - *Altura de alcance*: medida con el tracking (contacto en elevados: mediana 0,87 m, p90 2,40 m); jugabilidad w(z) aprendida y fija en el ajuste.
  - *Elevados*: probabilidad a priori de que el pase vaya elevado, aprendida (AUC 0,898 fuera de muestra); P = mezcla de raso y elevado. Segmento elevado: AUC 0,683 → 0,691, ECE 0,125 → 0,112, pendiente 0,49 → 0,51. **Sigue mal**; el coeficiente de fallo en elevados queda en su límite (+5) en los 12 ajustes: mal especificado.
  - *Velocidad de cierre*: no era colinealidad (VIF ≤ 1,25); la definición de la v2 medía presión sobre el pasador. Sustituida por la ventaja de tiempo del receptor en el destino: −0,78 [−0,95; −0,61], signo coherente en todos los pliegues.
  - *Intervalos*: conjuntos para física y factores, por sándwich agrupado por partido y por 30 remuestreos completos (solo 5 de 30 convergieron dentro del tope de iteraciones).
  - *Paso 2 repetido*: solo cambia `x_zone` en 291 filas; el paso 3 no lo usa. *`speed_difference`*: correlación 0,80 con la nuestra (rival menos pasador) y 0,93 en velocidad del receptor.
  - *Empeora* **[MEDIDO]**: el destino elegido queda a 2,92 m de la recepción real (v2 1,54 m; al pie 2,62 m), porque el máximo sobre la rejilla elige el punto más seguro, no el previsto; pendiente en 0–10 m 0,963 → 0,865; cabezazos del pasador ECE 0,047 → 0,073.

- **Estado v4 (15-10-2026)**. Script `pipeline/step3v4_pass_success.py`. El subagente se paró por presupuesto de uso (`outputs/step3v4_RESUME.md`) y el usuario completó el ajuste fuera de la conversación (3,6 h). AUC y ECE **reproducidos con código independiente**. Ningún parámetro en el límite ni sin identificar en los ajustes finales.
  - *Cambios*: P = esperanza sobre un destino previsto aprendido (no el punto más seguro); los factores actúan sobre el log-odds de la P física; duelo aéreo y modelo de elección de pase aprendido (`outputs/step3v4_D*`, `outputs/cache/step3v4_avail.parquet`).
  - *Final* (14.729 pases) **[MEDIDO]**: AUC 0,884, ECE 0,0146, pendiente 0,99. **Cumple.** Por debajo de la v3 (0,892). Variante con máximo sobre la rejilla de la v3 y reajuste: 0,887 / 0,011.
  - *Objetivos fijados antes de mirar* **[MEDIDO]**: destino 1,08 m de la recepción real (objetivo ≤ 1,54; v3 2,92) **cumple**; pendiente en 0–10 m 0,805 (objetivo 0,9–1,1) **no cumple**, y la hipótesis de que la causaba el máximo queda descartada; parámetro de elevados fuera del límite **cumple**; segmento elevado AUC 0,693 / ECE 0,128 / pendiente 0,48 **no mejora**; cabezazos del pasador ECE 0,083 **no cumple**.
  - *Empeora frente a la v3*: ECE en 20–30 m de 0,021 a 0,037; receptor extrapolado de 0,023 a 0,035.
  - *Elevados por tipo, nuestro AUC frente al de SkillCorner* **[MEDIDO]**: centros al área 0,53 / 0,64; balón largo desde campo propio 0,67 / 0,64; cambio de orientación 0,64 / 0,69; saque del portero 0,76 / 0,75; prolongación de cabeza 0,70 / 0,76; resto 0,71 / 0,74. SkillCorner también es débil aquí.

- **Estado v5 (16-10-2026)**. Se encontró una fuga: `frame_end` cae ~0,2 s después del contacto real en el 78% de los pases y las velocidades usaban un filtro centrado. Corregido: instante de decisión = contacto pasador-balón (tolerancia de empate aprendida del ruido, 0,083 m), velocidades causales (ventana elegida por error de predicción a un paso), balón entrante estrictamente previo al contacto. La fuga medida era pequeña (AUC 0,881 → 0,879 con la v4 congelada; ventaja de la opción elegida sin cambio; los rivales sí reaccionaban: 1,22 → 1,03 m/s hacia el receptor) **[MEDIDO]**. Umbrales restantes sustituidos por valores aprendidos o comprobados numéricamente (`outputs/step3v5_READY.md` §11). Pruebas previas con criterios fijados antes: entra la media intermedia del destino; no entran altura del balón, clase de cabezazo, presión × distancia, tres clases de trayectoria ni el error de ejecución (redundante en la verosimilitud). Entrenado por el usuario fuera de la conversación (~10 h).
  - *Final v5* (14.730 pases con SkillCorner) **[MEDIDO, reproducido]**: AUC 0,884, ECE 0,012, pendiente 1,00. **Cumple.** Los 24 ajustes convergen, ninguno en el límite ni sin identificar. Frente a la v4 (con fuga): mismo AUC, mejor calibración (ECE global 0,017 → 0,013). Media intermedia: τ ≈ 1,4 estable entre pliegues, ECE 0,011.
  - *Siguen sin resolver* **[MEDIDO]**: pendiente en 0–10 m 0,80; ECE en 20–30 m 0,033; elevados pendiente 0,49; centros al área AUC 0,51; cabezazos ECE 0,061 (0,074 con la media intermedia).

- **Estado v6 (17-10-2026)**. Diagnóstico frente a SkillCorner (`outputs/step3v5_resdiag.md`) y selección niada (`outputs/step3v5_nested.md`): la ventaja de SkillCorner se reproduce con el tracking. v6 = v5 + temperatura según la distancia y el pase elevado (positiva), forma del equipo rival (defensas por detrás de la opción y del pasador) y dificultad de ejecución (núcleo de presión con anchura aprendida, altura del balón antes del contacto, velocidad del pasador a lo largo del pase). C6x añade tiempo-margen, caída del balón y línea del pase. Entrenada por el usuario (7,4 h).
  - *C6* (14.730 pases con SkillCorner) **[MEDIDO, reproducido]**: AUC **0,903**, ECE 0,010, pendiente 1,00; SkillCorner 0,905. Por segmento (todos los ejecutados): 0–10 m pendiente 0,80 → 0,98; 20–30 m ECE 0,033 → 0,022; prolongaciones/cabezazos ECE 0,067 → 0,033; elevados ECE 0,128 → 0,095, pendiente 0,49 → 0,54; centros sin cambio (AUC 0,52).
  - *C6x frente a C6*: −0,0020 de log-loss [−0,0040; −0,0001], pasa el paso 1 de la regla; el paso 2 (cada grupo por separado) está pendiente.
  - *Mal especificado* **[MEDIDO]**: la anchura del núcleo de presión queda en su límite superior (30 m) en los 6 ajustes de C6; el perfil mejora de forma monótona con la anchura (570 de log-verosimilitud entre 0,5 y 30 m). A esa anchura el núcleo ya no mide presión local, sino la cercanía global del bloque rival. Además, la física se desplaza mucho al añadir factores (κ_def 0,40 → 3,1; reacción 0,53 → 0,37 s): revisar.

- **Estado v7 (18-10-2026)**. Diagnóstico de la v6 (`outputs/step3v6_diag.md`): a C6 le faltaba un intercepto; el núcleo de presión a 30 m hacía de constante escondida y κ_def se confundía con ella. v7 = C6 − núcleo + intercepto aprendido + verosimilitud conjunta con despejes disputados (comparte la física de movimiento, κ propio). Tres pruebas para hacer κ_def físico fallan (`step3v7_kappa2_check.md`, `step3v7_factor_check.md`, `step3v7_ft_label.md`): κ por trayectoria sale invertido respecto a la medida directa (rasos 6,7 frente a 0,11); el modelo factorizado predice peor (+0,010) por el ruido de la etiqueta de primer toque (6,6% inconsistente); la etiqueta del tracking es peor (18%) porque el centroide del jugador está a ~0,9 m del balón incluso al tocarlo. **Decidido por el usuario**: κ_def es un parámetro **efectivo** (absorbe fallos posteriores al primer toque), libre; declararlo en el README.
  - *C7* (14.730 pases con SkillCorner) **[MEDIDO, reproducido]**: AUC **0,905**, ECE 0,0085; SkillCorner 0,905 / 0,009. Todos los ejecutados: AUC 0,901, ECE 0,008, pendiente 0,99; frente a C6 −0,0025 de log-loss [−0,0038; −0,0014]. 24 ajustes convergen, ninguno en el límite; C7x marca `is_header` sin identificar en 4 pliegues.
  - *Física (efectiva)*: κ_def 9,7 [6,7; 13,8], λ_att 0,78, reacción 0,33 s, v_max 3,2 m/s.
  - *Opciones no elegidas frente a SkillCorner*: Spearman 0,72 (v5) → 0,81 (v6) → 0,82 (v7); la mejor opción cambia frente a la v6 en el 14% de los pases.
  - *C7x frente a C7*: −0,0009 [−0,0017; −0,0001]; los tres grupos uno a uno quedan pendientes (+10–11 h).
  - *Sin resolver*: elevados (pendiente 0,54, ECE 0,09) y centros (techo de los datos).

  - *Grupos uno a uno (18-10-2026)* **[MEDIDO]**: tiempo-margen −0,0002 [−0,0007; +0,0004], caída del balón −0,00002 [−0,0003; +0,0003], línea del pase −0,0002 [−0,0008; +0,0004]. Ninguno se queda: **modelo final del paso 3 = C7**.
  - *Centros y cambios de orientación* (`outputs/step3v7_cross_diag.md`): ningún arreglo pasa; en centros la etiqueta mide sobre todo "lo toca un atacante" y la potencia con 180 pases solo detectaría efectos mayores que toda la ventaja de SkillCorner. *Elevados* (`outputs/step3v8_landing_pretest.md`): ε vuelve a salir 0; la dispersión de la caída medida sin sesgo de resultado no confirma la hipótesis, pero la prueba aproximada no es concluyente. Pendiente para una v8 final: aprender la dispersión de la caída dentro de la verosimilitud.

- **Estado v9 (22-10-2026): tiempo de giro** (`outputs/step5_gate.md` v9.0, v9.1 y v12.0; `outputs/step3v9_*`). El pasador que tiene que girarse suelta el balón más tarde; el tiempo de giro T(a) se aprende de la pose (2 partidos) y entra como física en C7, sin coeficientes nuevos. Criterio 1 **PASA** (`outputs/step3v9_crit1.csv`): Δ log-loss −0,00081 [−0,00185; 0,00045], ΔAUC +0,00066 [−0,00040; 0,00160], ΔECE +0,00003 [−0,00237; 0,00238]. La orientación estimada no domina el efecto (`outputs/step3v9_crit2.csv`). **Decidido por el usuario (v12.0)**: P(éxito) final = C7 con tiempo de giro (p_turn). C7 sin giro queda como referencia (superado para el producto).

### Paso 4. V(s)

- **Objetivo**: una función de valor de estado V(s) = P(marcar) − P(encajar) que se pueda consultar en estados **hipotéticos** (el balón en otra opción).
- **Hacer**: dos variantes y quedarse con la que valide mejor:
  - **A**: entrenada sobre resultados (gol a favor o en contra al final de la posesión o en una ventana).
  - **B**: entrenada para reproducir el EPV de SkillCorner a partir del estado ("destilación"), aprovechando sus 18.710 posesiones.
- **Analizar**: ordenación de estados fuera de muestra; concordancia con el EPV de SkillCorner; comportamiento en estados hipotéticos (¿valores plausibles fuera del soporte de entrenamiento?); si se puede, comparación con el benchmark de Overmeer et al.
- **Decidir**: variante A o B; qué variables de estado (posición del balón, presión, defensores cercanos, fase); horizonte de la recompensa.
- **Va bien si**: V ordena bien los estados reales y no da valores absurdos en los hipotéticos.
- **Va mal si**: con 20 partidos la variante A no supera a una línea base por zonas; entonces B pasa a ser la opción por defecto.

- **Decidido por el usuario (18-10-2026)**: variante B (destilar el EPV de SkillCorner a partir de posiciones y velocidades) como principal y A2 (tiro a favor o en contra en una ventana) como comprobación; estado hipotético (ii) con los jugadores avanzados hasta la llegada del balón; valor de la pérdida con el mismo modelo desde el punto de vista del rival. Criterios de validación con umbrales fijados antes de mirar (ordenación de estados reales fuera de muestra, superar una línea base por zonas, valores plausibles y estables en estados hipotéticos).
- **Datos [MEDIDO]**: 66 goles, 526 tiros, 7,6% de posesiones con `lead_to_shot`; EPV de posesión en el 96,7%.
- **Estado (22-10-2026): cerrado.** V(s) final = v3 (decidido 20-10). Valor alternativo con tiros en ventana (ALT, v6): no validado. Pérdida en el punto de intercepción (v10.1): L1 y L2 fallan otra vez (`outputs/step4v10_L1.csv`, `outputs/step4v10_L2.csv`); la pérdida se sigue valorando en el destino.

### Paso 5. EV y gate de fracaso

- **Objetivo**: comprobar **pronto** el criterio de fracaso, con una versión mínima de las tres salidas.
- **Hacer**: EV = p·V(éxito) + (1−p)·V(pérdida en el punto de intercepción); percentil de la elegida por bandas; ejecución; una primera versión de apoyo.
- **Analizar**: ¿la descomposición separa jugadores que el EPV (`pass_epv_total`, `possession_epv_*`) o el xPass de SkillCorner no separan? Correlación entre nuestras salidas y esas métricas; cambios de orden entre jugadores; casos concretos revisados con animación.
- **Decidir**: continuar, reorientar o parar. **Fijar los umbrales antes de mirar** (por ejemplo, que la puntuación de decisión no sea prácticamente colineal con el EPV y tenga varianza entre jugadores distinguible del ruido).
- **Va bien si**: la descomposición aporta información distinta y los casos revisados tienen sentido futbolístico.
- **Va mal si**: las salidas reproducen el EPV, o los casos revisados no se sostienen. Entonces se para y se consulta.

- **Estado (19-10-2026)**: `pipeline/step5_gate.py`, `outputs/step5_gate.md`. Gate con criterios fijados antes de mirar **[MEDIDO]**: G1 (no colineal con SkillCorner) pasa; G2 (fiabilidad entre mitades) pasa en decisión (0,89) y apoyo (0,985), **falla en ejecución** (−0,21); G3 (orden distinto) falla porque el EPV añadido de SkillCorner apenas se repite entre mitades (0,18) y la prueba no puede separarlo; G4 (vídeo) pendiente del usuario (`outputs/step5_cases_for_video.csv`). **Veredicto por la regla: reorientar**, igual con (ii), (iii), (i) y la zona. Problemas: la decisión es en gran parte un estilo de riesgo (correlación −0,83 con el xPass medio; solo el 12,5% de las opciones elegidas son la de mayor EV); el apoyo refleja sobre todo la posición en el dibujo del equipo (la referencia solo condiciona por la zona del balón); la ejecución no tiene señal por jugador con 20 partidos; la anchura del núcleo de distancia que maximiza la fiabilidad es infinita (la regla premia el estilo). Según el plan: se para y se consulta.

- **Estado (20-10-2026)**: v2–v6 del gate en `outputs/step5_gate.md`. v4 (f relativa) → CONTINUAR pero D dominada por la ejecutabilidad relativa; v5 (P_exec real) → REORIENTAR (D ≈ gusto por el riesgo, G1a falla); v6 (valor alternativo de tiros en ventana) → REORIENTAR, V_alt no validado. Revisiones del usuario con animaciones: `outputs/step5_review_v3/`, `outputs/step5_review_v4/`, `outputs/step5_review_v5/` (esta última sin revisar). Traspaso: `docs/handoff_2026-10-20.md` (superado por el de 22-10).

- **Estado (22-10-2026): paso 5 cerrado, método congelado (v12.0)** (`outputs/step5_gate.md` v7.0–v12.0; traspaso `docs/handoff_2026-10-22.md`).
  - v7 (puntuaciones alternativas O1–O5) y revisión a ciegas v7.7: ninguna sustituye a D por las reglas; O5 es menos sesgada al riesgo pero falla V2 (ii) y la revisión no la confirma (11 / 6 votos, p = 0,166).
  - v8 (percepción, 2 partidos con pose): efecto pequeño y exploratorio; no entra en la puntuación.
  - v9 (tiempo de giro): P no empeora (criterio 1 pasa) y el sesgo de riesgo de D no cambia (0,0016 [−0,080; 0,084]).
  - v10 (pérdida en el punto de intercepción): D_loss reduce el sesgo (0,127 [0,046; 0,258], P = 0,997) pero L1 y L2 fallan; no se adopta.
  - v11 (¿el riesgo paga?): NO CONCLOENT en todas las configuraciones; prueba EPV sin potencia (τ_model ≈ 0,0007 frente a MDE80 ≈ 0,0013) y placebo que excluye 0. La prima de riesgo real queda indeterminada.
  - **v12.0, decidido por el usuario**: la puntuación final es **D con P(éxito) con tiempo de giro**; O5 como sensibilidad "neutral al riesgo"; el apetito de riesgo se presenta al lado. Abierto: la prima de riesgo; la revisión con vídeo puede reabrir la elección.

### Paso 6. Las tres salidas completas

- **Objetivo**: decisión, ejecución y apoyo definitivos.
- **Hacer**: completar el apoyo (agregación del conjunto de opciones en un veredicto atribuible a los jugadores sin balón, distinguiendo **ahogado** y **yermo**; ver `03-Ferreira.html` §06 y la objeción "¿por qué no es solo el mínimo de la disponibilidad?" en `01-Pla.html` §03).
- **Analizar**: distribución de los veredictos; atribución por jugador sin balón; ejemplos.
- **Decidir**: umbral o forma del veredicto de apoyo; cómo repartir la responsabilidad entre compañeros.
- **Va bien si**: el apoyo no es un simple estadístico de orden de la probabilidad de éxito (combina probabilidad y valor sobre el conjunto entero).

### Paso 7. Validación y robustez

- **Objetivo**: base científica de los resultados.
- **Hacer**:
  - **Fiabilidad**: ¿la puntuación de un jugador se mantiene entre partidos distintos (mitades de partidos)?
  - **Validez predictiva**: ¿predice valor futuro fuera de muestra?
  - **Sensibilidad**: bandas, umbrales, suavizado. Pendientes acumulados del paso 3: tolerancia del contacto (0 / 0,083 / 0,10 m), nivel del filtro de recepciones imposibles (0,995 / 0,999 / 0,9999), z = 1,96 de la tolerancia, conjunto estricto de balón parado (14.351 pases), márgenes de fuera de juego 0,5 y 1 m, estado hipotético (i) frente a (ii) del paso 4.
  - **Robustez frente a la extrapolación**: solo opciones detectadas frente a todas; Monte Carlo moviendo las posiciones extrapoladas según escenarios de error (por ejemplo 1, 3 y 6 m); cuando llegue, la cifra de SkillCorner.
- **Analizar**: qué conclusiones aguantan cada escenario y cuáles no.
- **Decidir**: qué resultados se presentan como sólidos y cuáles con advertencia.

### Lectura de posicionamiento (antes de escribir el README)

Leer **MCPS** (¿hace apoyo? ¿sobre qué conjunto calcula el percentil?), **DEFCON** (cómo convierte el conjunto de opciones en un número atribuible), **PAUSA** y **Dick et al.**; comprobar *Blame is easier than praise* (arXiv 2606.19931). Escribir el párrafo de posicionamiento: qué es de otros y qué es nuestro.

### Paso 8. Resultados

- **Objetivo**: los resultados que se presentan: perfiles de decisión, ejecución y apoyo por jugador y por equipo; casos ilustrativos.
- **Visualizaciones**: "el pase que no hiciste" animado; perfiles por jugador; mapas de incertidumbre.
- **Decidir**: las 2 figuras o tablas del README.

### Paso 9. Capítulos opcionales (solo si el calendario lo permite)

| Capítulo | Pregunta | Criterio para incluirlo |
|---|---|---|
| **Percepción y elección con body pose** (2 partidos, prueba de concepto). **El usuario lo valora como el capítulo más interesante (09-10-2026)**; ver detalle debajo | ¿El pasador **vio** la mejor opción? Separa el error de decisión en **percepción** (no la vio) y **elección** (la vio y eligió otra) | Que el paso 5 haya ido bien; que la orientación de la cabeza sea estable en los frames previos al pase; que los ficheros de pose de `E:` estén accesibles (en el paso 0 `E:` no estaba montado) |
| Fatiga y decisión | ¿Se decide o ejecuta peor tras acumular carga física? (modelo mixto dentro del jugador) | Que el paso 5 haya ido bien; la literatura apunta a un efecto casi nulo: un nulo bien estimado también vale |
| Apetito de riesgo según el marcador | ¿Cambia el riesgo del pase según el resultado? (logit condicional sobre las opciones) | Que haya minutos suficientes en cada estado de marcador |
| Nivel 3: simulación aprendida | ¿Un modelo aprendido predice mejor las posiciones a 1–2 s que la física simple? | **Criterio de abandono fijado antes**: si no supera a velocidad constante o al modelo físico, se descarta y se documenta como resultado negativo |

#### Capítulo de body pose: detalle

Motivo: la pose es el dato nuevo de esta edición (publicada en Hugging Face el 08-09-2026) y casi nadie la ha usado; puede interesar al jurado. Solo hay 2 partidos (1925299 y 1996435), así que es una **prueba de concepto**, no una base para perfiles de jugadores.

| Pieza | Qué es | Estado |
|---|---|---|
| **a. ¿Vio la opción?** (principal) | Con la orientación de la cabeza (y del torso) del pasador en los frames previos al pase, ¿estaba la mejor opción en su campo de visión? Clasificar cada decisión mala como error de **percepción** o de **elección** | Incluir si se cumplen los criterios |
| **b. Orientación del receptor** | Cuerpo abierto o cerrado al recibir; probar como variable de V(s) o de P(éxito) en los 2 partidos | Buena opción; incluir si aporta |
| **c. Engaño del pasador** | Cuerpo orientado hacia una opción y pase hacia otra; ¿engaña a los defensores? | Añadido potencial, solo si sobra tiempo |

Datos y comprobaciones ya hechas (notas `03_huggingface_bodypose.md` y `06_pose_independent_check.md`):

- ~1.790 pases en los 2 partidos [MEDIDO]; el pasador casi siempre está detectado y los jugadores detectados tienen articulaciones en ~98% de los casos [MEDIDO]. Los no detectados prácticamente no tienen pose (2,2%).
- Orientación: la **línea de orejas** y la **línea de ojos** son utilizables y equivalentes; la definición "nariz menos ojos" es mala y no se usa [MEDIDO, comprobación independiente]. Las orientaciones de la cabeza apuntan al balón con 16,7–19,8° de diferencia mediana, frente a ~90° al azar.
- **No hay verdad de terreno de hacia dónde mira la cabeza**: solo coherencia. Declararlo.
- Frames: `pose_frame = 2,5 × tracking_frame`; usar la posición del tracking para situar al jugador y la pose solo para ángulos (la posición de la pose difiere del tracking en ~17–20 cm de mediana).
- Ficheros: `<POSE_DIR>\<id>.jsonl.zip` (sin descomprimir: leer en streaming) y el volcado `<POSE_DERIVED_DIR>\pose_<id>.npz`; scripts `scripts/pose_*.py`.
- Precedentes: escaneo con pose ya lo hace otra entrada de 2.0 (`DaniLopez23/skillcorner-analytics-cup-2027`); Arbués-Sangüesa et al. (arXiv 2004.07209) usan la orientación corporal para la viabilidad del pase; Jordet et al. (escaneo). Lo nuestro es distinto porque va ligado a **la decisión de pase concreta** y a la descomposición; comprobarlo en la lectura de posicionamiento.
- Decidir al empezar el capítulo: ángulo del campo de visión (por ejemplo, ±60° como [REGLA], con análisis de sensibilidad), ventana temporal previa al pase y qué definición de orientación usar.

### Paso 10. Entrega

- README de **≤1.000 palabras y ≤2 figuras o tablas**, en inglés; vídeo de **1 minuto**; licencia de código abierto; el código tiene que **funcionar tal cual** (incluir instrucciones o un script para obtener los datos).
- Dudas de formato abiertas en el Discord (si un GIF cuenta como figura, qué cuenta en las 1.000 palabras, formato del vídeo, *fork* o repo nuevo): comprobar los hilos antes de entregar.
- Fecha límite: **18-12-2026** (zona horaria sin confirmar).

## 7. Calendario orientativo (propuesta, a revisar)

| Semanas (desde el 12-10-2026) | Pasos |
|---|---|
| 1–2 | 0, 1, 2 |
| 3–4 | 3, 4 |
| 5 (hacia el 13-11) | **5: gate de fracaso** |
| 6–7 | 6, 7, lectura de posicionamiento |
| 8 | 8 (y 9 si hay margen) |
| 9–10 (hasta el 18-12) | 10 |

*La tabla de arriba queda superada (el gate del paso 5 se alargó hasta la v12, 22-10-2026). Plan vigente:*

### 7.1 Plan hasta la entrega (22-10-2026 → 18-12-2026)

Orden de trabajo. Las fechas son orientativas; la de entrega no.

| # | Bloque | Qué | Depende de |
|---|---|---|---|
| 1 | **Producto: perfiles** | D final (con tiempo de giro) por jugador con IC, apetito de riesgo al lado, O5 como sensibilidad; apoyo como contexto (paso 6) | v12.0 congelado |
| 2 | **Revisión con vídeo** | Casos nuevos, con animación del tracking y vídeo; separar decisión y ejecución (lección v7.7); regla pre-registrada antes de mirar. Puede reabrir la elección de v12.0 | 1 (casos sacados de los perfiles) |
| 3 | **Mejoras pequeñas (opcionales)** | (a) marcar centros y pases elevados como menos fiables en las salidas (calibración peor, paso 3); (b) calidad del pase recibido como contexto de la decisión | solo si 1–2 van a tiempo |
| 4 | **Producto: README y vídeo** | README ≤1.000 palabras y ≤2 figuras (borrador `docs/README_draft.md`); vídeo de 1 minuto | 1, 2 |
| 5 | **Preparación del repositorio** | Código que funciona tal cual, instrucciones o script de datos, licencia MIT, limpieza de salidas y scripts | 4 |
| 6 | **Confirmar las bases del concurso** | Tema "Defensive Positioning" (¿encaja o es obligatorio?), si se puede usar vídeo de retransmisión, formato del vídeo y del README (hilos del Discord) | hacerlo **pronto**: puede cambiar 1–4 |
| — | Entrega | **18-12-2026** (zona horaria sin confirmar) | todo |

## 8. Decisiones abiertas

| Decisión | Paso | Opciones |
|---|---|---|
| ~~Entorno de Python~~ | 0 | **Decidido (09-10-2026)**: `.venv` propio; licencia MIT |
| ~~Frame de la decisión~~ | 1 | **Decidido (09-10)**: `frame_end`. **Revisado (15-10, evidencia nueva: fuga de ~0,2 s)**: contacto pasador-balón, tolerancia de empate aprendida 0,083 m (paso 3 v5) |
| ~~Suavizado de velocidades~~ | 1 | **Decidido**: Savitzky-Golay 7 frames, grado 2. **Revisado (15-10)**: en el instante de decisión, filtro causal (solo frames pasados), ventana elegida por error de predicción a un paso (5 frames, grado 2) |
| ~~Balón parado~~ | 1 | **Decidido**: fuera la fase `set_play`, los lanzadores y los fueras de juego; marca `after_restart` |
| Definición de posesión | 4 | La del plan original (Rahimian et al.) o la de SkillCorner; aplazada al paso 4 |
| ~~Opciones: solo compañeros o también espacio~~ | 2 | **Decidido**: compañeros, valorados al pie y al espacio (paso 3) |
| ~~Bandas de distancia del percentil~~ | 2 | **Decidido**: sin bandas; ponderación continua por distancia (anchura a fijar en el paso 5, sensibilidad en el 7) |
| ~~Modelo de P(éxito)~~ | 3 | **Decidido (18-10)**: C7 = física de intercepción + factores aprendidos + temperatura + intercepto; κ_def efectivo (no físico). AUC 0,905 = SkillCorner. Pendiente opcional: v8 con la dispersión de la caída de los elevados aprendida |
| ~~Variante de V(s)~~ | 4 | **Decidido (18-10)**: B (destilar el EPV de SkillCorner desde el estado) como principal; A2 (tiros en una ventana) como comprobación. Goles: solo 66 en 20 partidos **[MEDIDO]** |
| ~~Estado hipotético para V(s)~~ | 4 | **Decidido (18-10)**: jugadores avanzados hasta la llegada del balón con la física del paso 3 (ii); posiciones en el instante del pase (i) como sensibilidad |
| ~~Valor de la pérdida~~ | 4 | **Decidido (18-10)**: V del rival en el mismo estado, signo cambiado y campo girado; un solo modelo (§2.2) |
| ~~Umbrales del gate de fracaso~~ | 5 | **Decidido**: reglas con IC (BCa) fijadas antes de mirar (G1 no colineal, G2 fiabilidad, G3 orden distinto, G4 revisión). **Enmienda aprobada (20-10)**: G3 frente al EPV añadido de SkillCorner = "no evaluable (sin potencia)" (su fiabilidad entre mitades es 0,18); G3 se juzga frente al xPass |
| ~~Opciones en fuera de juego~~ | 5 | **Decidido (19-10)**: no son opciones (la ley); se quitan de todas las salidas. En la v2 del paso 5 el mejor pase era un fuera de juego en el 11,8% de los pases |
| ~~V(s) final~~ | 4 | **Decidido (20-10)**: v3 (variables centradas en el receptor, estados por movimiento medio), elegida por la regla PT.0 con la **enmienda B4** (B4a = validez de construcción en pases ejecutados, para seleccionar; B4b = indicador de base real por opción, diagnóstico). v4 (Monte Carlo) y v4j (donantes conjuntos) fallan B4a. B3 antiguo = artefacto de la prueba (`outputs/step4_value.md` PT, OS, BA) |
| ~~Pérdida del pase no ejecutable~~ | 4–5 | **Decidido (19-10)**: valorada junto al pasador (V_feas). La pérdida por intercepción se mantiene en el destino (la valoración en el punto de intercepción no mejoró: L1/L2 fallan) |
| ~~Ejecutabilidad f~~ | 5 | **Decidido por el usuario (20-10)**: debe ser una **probabilidad real**, no relativa. v5: P_exec calibrada con pérdidas en el instante del toque (≈0,99). Límite: la inviabilidad de pases que nadie intenta no se puede aprender de resultados |
| ~~Orientación del cuerpo~~ | 5 | **Medido (20-10)**: se infiere del tracking (pose como verdad; error mediano 17° en el pasador, dispersión calibrada para pasadores) pero no predice fallos de ejecución; los pases de espaldas intentados salen el 64–73%. No entra en P(éxito) |
| ~~Filtro "sin base" de ejecución~~ | 5 | **Medido (20-10)**: marca el 19% de opciones y el 21,5% de los pases de espaldas reales; de los 10 casos marcados por el usuario solo capta 1 (los otros tienen 53–464 pases parecidos). No se usa en el principal; solo sensibilidad |
| ~~Titular del proyecto~~ | 5–6 | **Decidido por el usuario (20-10)**: la prioridad es **si el jugador con balón elige bien**; el apoyo (opciones de pase) es contexto. Pendiente: una puntuación de decisión que no premie el riesgo por construcción (con datos honestos, D se parece al gusto por el riesgo: corr −0,45 a −0,59 con el xPass medio; ni el valor alternativo ALT lo arregla). **Pendiente resuelto en v12.0 (22-10), ver abajo** |
| ~~Puntuaciones alternativas O1–O5~~ | 5 | **Decidido por las reglas (v7.4–v7.5, 20/22-10)**: ninguna sustituye a D. O1 = D por construcción; O2 excluida antes de calcular; O3 y O4 no ganan; O5 menos sesgada al riesgo (D − O5 0,479 [0,120; 0,880]) pero falla V2 (ii). `outputs/step5_gate.md` v7.4, v7.5 |
| ~~Revisión a ciegas D frente a O5~~ | 5 | **Decidido (22-10, regla v7.6)**: D se queda (11 / 6 votos para O5, p = 0,166; potencia 0,23 a θ = 0,65). El material no separaba decisión y ejecución. `outputs/step5_gate.md` v7.7 |
| ~~Percepción (opción escaneada)~~ | 5 / 9 | **Medido (22-10)**: efecto pequeño en 2 partidos con pose; exploratorio, no entra en la puntuación (material del capítulo de pose). `outputs/step5_gate.md` v8.1 |
| ~~Pérdida en el punto de intercepción (D_loss)~~ | 4–5 | **Decidido por el usuario (22-10)**: no se adopta. Reduce el sesgo de riesgo (0,127 [0,046; 0,258], P = 0,997) pero L1 y L2 fallan. `outputs/step5_gate.md` v10.1, v10.2 |
| ~~¿El riesgo paga? (prima de riesgo real)~~ | 5 | **Medido (22-10)**: NO CONCLOENT en todas las configuraciones; EPV sin potencia, placebo excluye 0. La prima queda **indeterminada** y se dice así en el README. `outputs/step5_gate.md` v11.2 |
| ~~Tiempo de giro en P(éxito)~~ | 3 | **Decidido por el usuario (22-10)**: entra en la P final (criterio 1 pasa; la orientación estimada no domina). No arregla el sesgo de riesgo. `outputs/step5_gate.md` v12.0; `outputs/step3v9_crit1.csv` |
| ~~Puntuación final de decisión~~ | 5–6 | **Decidido por el usuario y congelado (22-10, v12.0)**: **D con P(éxito) con tiempo de giro** (`D_ev` de `outputs/cache/step5v9_pass_outputs.parquet`); O5 como sensibilidad "neutral al riesgo"; apetito de riesgo al lado. Se puede reabrir solo con la revisión con vídeo o una prueba nueva pre-registrada. `outputs/step5_gate.md` v12.0 |
| Revisión con vídeo | 6–8 | Casos nuevos; separar decisión y ejecución; regla pre-registrada. Puede reabrir v12.0 |
| Mejoras pequeñas opcionales | 6–7 | Marcar centros y elevados como menos fiables; calidad del pase recibido |
| Bases del concurso | 10 | Confirmar tema "Defensive Positioning", uso de vídeo de retransmisión y formato |
| ~~Destinos en todo el campo (versión directa)~~ | 3 | **Medido (20-10)**: falla (pérdida valorada en el destino, calibración de un solo punto, zonas sin control). Spec corregida en `outputs/step3v8_surface.md`; pendiente |
| ~~Destinos de pase~~ | 3–5 | **Decidido por el usuario (19-10-2026)**: el espacio es una opción. Se evalúa **todo el campo** (cada punto: P de que llegue y lo controle un compañero, con interceptación a lo largo del recorrido, y su V); cada punto se asigna al compañero que lo recibiría y cada compañero toma su mejor zona; mapa del campo por jugada como diagnóstico. Antes: destinos solo alrededor de la carrera de cada compañero |
| ~~Interceptación~~ | 3 | **Corregido (20-10-2026)**: C7 **ya** integra la interceptación a lo largo del recorrido (`simulate4`: el 41% de la masa de control defensiva ocurre en vuelo). La afirmación de la revisión era errónea. Prueba `outputs/step3v8_pretest.md`: un multiplicador aprendido del riesgo en vuelo no cambia nada (Δ +0,00001); la cola baja de la física está calibrada en pases ejecutados (física ≤ 0,05: éxito real 37,9%, predicho 0,361); no hay señal de inflación por selección (γ < 0 en los 5 pliegues). Se mantiene C7 |
| ~~Revisión de casos~~ | 5 | **Decidido (19-10-2026)**: siempre con animación del tracking, no solo imagen fija |
| Forma del veredicto de apoyo | 6 | – |
| Escenarios de error de extrapolación | 7 | Dependen de la respuesta de SkillCorner |
| Capítulos opcionales | 9 | Según calendario; el de body pose es el preferido por el usuario |
| Capítulo de pose: campo de visión, ventana temporal, definición de orientación | 9 | Ver detalle del capítulo |

## 9. Riesgos

| Riesgo | Mitigación |
|---|---|
| La descomposición no aporta nada nuevo frente al EPV | Gate de fracaso en el paso 5 |
| Poca muestra (20 partidos) para V(s) y para perfiles por jugador | Variante B de V(s); encogimiento hacia la media (Bayes empírico); declarar la incertidumbre |
| Posiciones extrapoladas de las opciones lejanas | Percentil por bandas; análisis de sensibilidad (paso 7) |
| Validación de P(éxito) solo en pases ejecutados (censura) | Vía física; declararlo |
| V(s) fuera del soporte en estados hipotéticos | Comprobar plausibilidad (paso 4) |
| Solapamiento con MCPS, DEFCON o entradas de 2.0 | Lectura de posicionamiento antes de escribir |
| Calendario | Capítulos opcionales solo si el paso 5 va bien |

## 10. Próximos pasos (revisión del 26-10-2026)

**Estado.** v1.0 congelada (tag `v1.0`). El 26-10-2026 se decidió **pausar** el proyecto y presentar otro tema a la Analytics Cup 2.0 (solo se admite una entrada de fútbol). Esta sección deja escrito qué haríamos si se retoma.

### 10.1 Posicionamiento frente a otras entradas

- En la edición 1 hubo cinco entradas sobre calidad de decisión de pase y ninguna llegó a la final: Buchy (dashboard con `xthreat`/`xpass` de SkillCorner), PADI (Carbinatto; rangos con pesos por fase, r = 0,24 con SofaScore), D-xT (Abiyev), Ben Mrad, Nirvik. Todas usan los valores precalculados de SkillCorner o heurísticas, un solo evento y una opción por jugador.
- En la edición 2.0 (26-10-2026) no se ha encontrado ninguna entrada pública sobre decisión de pase.
- Diferencia a comunicar desde la primera frase: modelos propios (P física con tiempo de giro aprendido de pose, V(s), viabilidad), línea base de "jugador típico", validación fuera de muestra con gate pre-registrado. Citar PAUSA (Sloan 2026) y MCPS (CVSports 2026).

### 10.2 Correcciones pendientes (calidad y "funciona tal cual")

| Problema | Dónde | Corrección |
|---|---|---|
| `run_all.py` no corre desde cero: `step4_value.py` y `step3v9_turn.py` necesitan `outputs/cache/step3v8_v7slim.pkl`, que solo crea `pipeline/lib/step3v8_pretest.py --stage slim`, fuera de `STAGES` | `run_all.py` | Añadir la etapa `slim` a `STAGES` y probar la cadena completa en una carpeta vacía |
| Descarga de datos manual | `data/README.md` | Script de descarga (opendata en el commit 4340d27 y pose de Hugging Face) |
| Sin camino rápido (cadena completa ~25-30 h) | — | Modo `--fast` con 1-2 partidos y la muestra de pose, documentado en el README |
| Sin tests | — | Tests de humo por etapa y tests unitarios de `simulate4`, `q_centre` y la orientación de campo por periodo |
| Definición de D en el README ("la opción que elegiría un jugador típico") | `README.md` | Hecho (commit 05f01e6): EV esperado ponderado por π |
| `football/` sin ignorar (~12 GB) | `.gitignore` | Hecho (commit 05f01e6) |
| `pd.read_parquet` parcheado globalmente en el mundo de sensibilidad | `step5_v9_turn.py:25-27,134-144` | Pasar la ruta explícitamente; quitar el monkeypatch |
| Clases que redirigen rutas de caché en silencio | `src/analytics_cup/frames.py` | Rutas explícitas y un registro de qué fichero se lee |
| Scripts versionados muy grandes (v2-v9; `step4_value.py` ~5,6k líneas) | `pipeline/` | Extraer el núcleo final (C7 + v9, V(s), EV) a `src/` como paquete; dejar las versiones en `archive/` |
| P(éxito) de centros y pases altos casi al azar (AUC 0,52) | paso 3 | Modelo aéreo propio (trayectoria 3D con `ball_z`) antes de cualquier extensión a pases largos |
| Posiciones extrapoladas usadas tal cual; sensibilidad prevista no ejecutada | paso 7 | Ejecutar la sensibilidad: solo detectados frente a todos, y Monte Carlo con un modelo de error aprendido del salto al re-detectar |
| ≥ 89 pases con fallos del track del balón sin filtrar ni marcar | paso 1 | Detectarlos y marcarlos; informar del efecto |
| Poca discriminación entre jugadores (12/100 excluyen la media; el intervalo de rango mediano cubre el 76 % de la tabla) | perfiles | Bayes empírico y presentar niveles, no rankings; el valor está en los casos concretos |

### 10.3 Extensiones decididas (no implementadas)

1. **Dónde (localización).** Las opciones pasan a ser pares (receptor, punto de destino). Para el receptor elegido, **pérdida por colocación** = EV del mejor punto alcanzable − EV del punto realmente jugado. Reutilizar `lattice()` (`step3v3`) y `build_R`. El punto debe ser alcanzable por el receptor antes que defensas y portero (física ya existente). En pases fallados solo se conoce la dirección inicial: declararlo.
2. **Cuándo (todos los frames de la posesión).** Evaluar la EV de las opciones en cada frame mientras el pasador tiene el balón (p. ej. a 2 Hz), solo en frames donde **puede** pasar: control del balón, orientación y tiempo de giro (modelo v9), y viabilidad del pase durante todo el vuelo. Sin un N fijo de frames: la persistencia de la ventana sale de la viabilidad física. No se reclama novedad del *timing* (PAUSA); la novedad es la combinación.
3. **Habilidad del pasador.** Efecto por jugador con encogimiento en la viabilidad f (primer toque, distancia, pases difíciles), para no confundir "no lo intentó" con "no sabe hacerlo".
4. **Salida "apoyo".** Destacarla: nadie publica un veredicto por pase de "no había buena opción" atribuido a los compañeros.
5. **Comunicación.** Un caso estrella con animación y la "pasada fantasma" (dónde y cuándo), y una interfaz reutilizable tipo `evaluate_possession(frames)`.

### 10.4 Orden de trabajo del v2 (decidido el 26-10-2026)

Cada paso tiene su criterio de aceptación escrito **antes** de ejecutar. Los subagentes escriben código y pruebas baratas; los ajustes largos los ejecuta Gerard; se verifica leyendo los ficheros.

| # | Paso | Qué cambia | Criterio de aceptación |
|---|---|---|---|
| 0 | Funciona desde cero | Etapa `slim` en `run_all.py`; script de descarga de datos; modo `--fast` (1-2 partidos); quitar el monkeypatch de `read_parquet` y las redirecciones silenciosas de `frames.py` | La cadena completa corre en una carpeta vacía; el modo rápido tarda < 15 min; los números del v1.0 salen idénticos |
| 1 | Fuga del tracking | El tracking de SkillCorner está suavizado de forma no causal (±300-400 ms, medido el 26-10-2026): la velocidad del receptor en el contacto ya "sabe" que le llega el balón. Recalcular velocidades con frames ≤ t−0,4 s y medir el sesgo con los 2 partidos de pose | Se informa del cambio en P y D (elegida frente al resto); si el sesgo es relevante, el v2 usa velocidades retrasadas |
| 2 | Modelo aéreo | Trayectoria 3D (`ball_z`), tiempo de vuelo, salto o llegada de receptor y defensas | AUC y calibración de los pases altos fuera de muestra claramente por encima de 0,52, o se declara el límite |
| 3 | Calidad de datos | Marcar los ≥ 89 fallos del track del balón; sensibilidad de extrapolados (solo detectados frente a todos; Monte Carlo con error aprendido) | Efecto en D y perfiles informado |
| 4 | Dónde (pérdida por colocación) | Opciones = (receptor, punto) con `lattice()`/`build_R`; solo puntos alcanzables antes que los rivales | Pre-registro: fiable por jugador (mitades) y con información que D no da; revisión a ciegas con animaciones |
| 5 | Cuándo (ventanas perdidas) | Frames de la posesión a 2 Hz donde el pasador puede pasar (control, orientación, giro v9) y el pase es viable todo el vuelo | Pre-registro: no es ruido (placebo con frames barajados); casos claros en animación |
| 6 | Habilidad del pasador | Efecto por jugador con encogimiento en f | Mejora la log-loss de f fuera de muestra, o se omite |
| 7 | Recalcular y cerrar v2 | D, colocación, ventanas y apoyo; gate v13; perfiles por niveles | Gate cumplido; lo que no pase queda fuera del README |
| 7b | Revisión completa del flujo y mejoras | Auditoría metodológica de punta a punta (datos → P → V → EV → D, colocación, ventanas, apoyo); revisores independientes sin el contexto del autor; revisión a ciegas de casos nuevos con animación; búsqueda de mejoras y comparación con los criterios del jurado | Hallazgos resueltos o aceptados conscientemente antes de empaquetar |
| 8 | Paquete | Núcleo final a `src/` (`evaluate_possession`), versiones v2-v8 a `archive/`, tests | Tests en verde; API usable en un notebook |
| 9 | Comunicación y entrega | Caso estrella con la pasada fantasma, 2 figuras, README, vídeo con voz, repo público, prueba desde cero | ≤ 1000 palabras, 2 figuras, vídeo 60 s, funciona en un entorno limpio |
