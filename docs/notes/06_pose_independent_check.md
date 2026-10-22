# 06 - Verificacion independiente de la nota 03 (pose corporal)

Alcance: se re-comprobaron desde cero (codigo propio, sin importar ni copiar `pose_analyze.py`) tres bloques de `03_huggingface_bodypose.md` y de `extrapolation_quality.md`. Solo despues se compararon las cifras.
Convencion: cada cifra lleva entre corchetes el script que la produce (en `scripts/`) y el CSV/log en `outputs/`. Todo se reejecuta con `python -I scripts/pose_check_X.py` (venv de `opendata`). Helpers comunes: `archive/pose_check_common.py`.
Datos: `<POSE_DERIVED_DIR>\pose_<id>.npz` (hecho por `pose_extract.py`) + tracking jsonl. Para no fiarnos del volcado, `pose_check_A_coverage.py` re-parsea las primeras 10 000 lineas del zip crudo y las compara con el npz: 0 diferencias en filas, `is_detected`, presencia de joints; diferencia maxima de x,y 2e-6 m (ambos partidos) [pose_check_A_coverage.py, `pose_check_A.log`]. `pose_check_C_quality.py` repite ademas los calculos de C directamente sobre el zip crudo (1 de cada 25 frames): mismas cifras.
Muestra de A: frames de pose con `frame % 5 == 0`, frame de tracking = `frame*2//5` (par), todos los jugadores de ese frame.

---------------------------------------------------------------------------

## A. Cobertura de pose: la contradiccion es aparente, los dos numeros son correctos

### A.1 Tabla cruzada (jugadores en pitch = los 22 que tienen fila en el tracking de ese frame)

Se comprobo que el 100.0% de esas filas cae dentro del `playing_time` de match.json (0 fuera) [pose_check_A_coverage.py, `pose_check_A.log`], asi que "22 del tracking" = "en pitch segun match.json". Poligono = `image_corners_projection` (4 esquinas, test punto-en-poligono con la posicion de tracking). `no_polygon` = frames con esquinas nulas.

Ambos partidos juntos (n = filas jugador-frame; `% joints` = con joints) [pose_check_A_crosstab_{1925299,1996435}.csv]:

| tracking is_detected | zona | n | con joints | % joints |
|---|---|---|---|---|
| True | dentro | 607 476 | 599 209 | **98.64%** |
| True | fuera | 11 804 | 10 156 | **86.04%** |
| True | sin poligono | 997 | 248 | 24.9% |
| False (extrapolado) | dentro | 16 575 | 7 109 | **42.9%** |
| False (extrapolado) | fuera | 254 639 | 1 288 | 0.51% |
| False (extrapolado) | sin poligono | 114 745 | 12 | 0.01% |
| **True, total** | | 620 277 | 609 613 | **98.28%** |
| **False, total** | | 385 959 | 8 409 | **2.18%** |

Por partido (extrapolados con joints / extrapolados): 1925299 5 956 / 222 111 = 2.68%; 1996435 2 453 / 163 848 = 1.50%. Dentro del poligono, extrapolados: 47.6% (m1) y 34.5% (m2) tienen joints; fuera: 0.59% y 0.37%. Detectados dentro: 98.48% / 98.79%; fuera: 85.4% / 86.8%.

### A.2 Por que parecian contradecirse

1. **Las dos afirmaciones miden cosas distintas y las dos son ciertas.** Afirmacion 2 (98.6-99% dentro, 86% fuera) condiciona a *detectados*. Afirmacion 1 (98.3% vs 1.06%) compara detectados con todo lo no detectado. Los detectados fuera del poligono son solo 11 804 de 620 277 (1.9%), por eso el 86% apenas mueve el 98.3% global.
2. **El 98.3% se reproduce exacto**: 620 277 filas detectadas, 98.28% con joints (la tabla de arriba y `pose_anchor_coverage.csv` coinciden en n y en %).
3. **El denominador "1.06% (12.5k de 800k)" tambien se reproduce, pero el "12.5k" del texto de `extrapolation_quality.md` esta mal escrito**: el CSV tiene n = 799 801 y 1.0581% -> 8 463 filas, no 12.5k. Yo obtengo exactamente 799 801 y 8 463 (=5 956+2 453+54) cuando reproduzco lo que hacia `extrapolation_quality.py::pose_anchor` (todas las entradas de `player_data` del fichero de pose, ~32 por frame, en frames donde el tracking tiene jugadores) [pose_check_A_coverage.py, `pose_check_A_status_framespresent_*.csv`].
4. **Ese 800k es una mezcla**: 385 959 filas son jugadores en pitch con posicion extrapolada, y ~414 000 (239 690 + 174 152) son jugadores de la plantilla que *no estan en el tracking de ese frame* (banquillo/fuera, sin fila de tracking; la rejilla de `extrapolation_quality.py` los marcaba `trk_det=False`). Esas ~414 k casi no tienen joints (54 filas). Por tanto el 1.06% subestima la cobertura de los *extrapolados reales*: **2.18% (pooled), 2.68% / 1.50% por partido**.
5. **Fuente principal de joints en no detectados: estar dentro del poligono**. 7 109 de 8 409 (84.5%) estan dentro. El 69% (m1) / 61% (m2) de los extrapolados estan fuera del poligono, 26% / 35% en frames sin poligono: ahi casi no hay joints. Es decir: el flag `is_detected` falso y "fuera de camara" estan fuertemente asociados.
6. **Diferencias menores respecto a la nota 03**: dentro del poligono la nota daba 99.0% (muestra 1 Hz); yo obtengo 98.64% pooled en 5 Hz (98.42% / 98.72% en 1 Hz por partido) [pose_check_A.log]. Fuera: 86% coincide (86.04%). No se reproduce 99.0% exacto (0.3-0.4 puntos), probablemente por definicion de la muestra; no cambia la conclusion.
7. **Poligono**: las esquinas superiores estan recortadas en y=39 en el 77% (m1) / 87% (m2) de los frames con poligono (>34 m del eje, fuera del campo), asi que el borde lejano del poligono no es un limite real de vision; la zona "fuera" son sobre todo los lados/cerca. Si el test se hace con la posicion x,y del fichero de pose en lugar de la de tracking, "detectado fuera" baja a 77-78% (menos filas dentro del poligono con xy de tracking) y "extrapolado dentro" sube a 51% / 38% [variant `pose_xy_polygon` en `pose_check_A.log`]. Para extrapolados la posicion de tracking es justo la poco fiable (ver C.2), asi que "dentro/fuera" no es una frontera nitida para ellos.
8. **Bandera `is_detected` del propio fichero de pose**: coincide con joints casi siempre (99.2% de detectados la llevan a True), pero para detectados fuera del poligono es True en 97.6% mientras que solo 85.4% tienen joints: ahi el flag de pose dice "detectado" sin joints (tabla en `pose_check_A_crosstab_*.csv`, columna `pct_pose_flag_det`).

### A.3 Respuesta directa: ¿cuanta pose existe para jugadores con posicion extrapolada?

- En pitch y con `is_detected=False`: **2.2%** de las filas (8 409 de 385 959; 2.7% m1, 1.5% m2) tienen joints; **0.5%** si estan fuera del poligono, **~43%** si estan dentro, **~0%** en frames sin poligono [pose_check_A_coverage.py].
- Cuando existe, esa pose no coincide con la posicion extrapolada: distancia mediana pose x,y vs tracking x,y **3.2 m (m1) / 3.3 m (m2)**, p90 14-16 m, 77% > 1 m (n = 5 956 / 2 453) [pose_check_C_quality.py, `pose_check_C2_xy_distance_*.csv`]. Los extrapolados en general (con o sin joints) tienen mediana 46 cm / 33 cm y 25% / 13% por encima de 1 m.
- Conclusion: para jugadores extrapolados **practicamente no hay informacion corporal** (97.8% sin joints). La pose no puede sustituir el tracking faltante; solo sirve en el ~2% donde existe, y en esas filas discrepa con la posicion extrapolada (lo que sugiere error de la extrapolacion, o de identidad, o del flag; no lo hemos podido distinguir).

---------------------------------------------------------------------------

## B. Yaw de cabeza: ¿los keypoints de ojos/nariz/orejas son inutilizables?

Datos: 1 540 715 (m1) y 1 571 830 (m2) filas con joints. Convencion de angulo como en la nota 03 (0 = +x, antihorario, linea izquierda->derecha rotada +90 grados). Salidas: `pose_check_B*_*.csv`, `pose_check_B.log` [pose_check_B_head.py].

### B.1 Separaciones frente al error predicho `p90_mae_cm` (m1; m2 identico a +-0.1 cm) [pose_check_B1_distances_*.csv]

| par | horizontal mediana (p10-p90) cm | vertical mediana cm | mediana p90_mae de los joints |
|---|---|---|---|
| nariz - punto medio ojos | **2.55** (1.7-3.2) | 4.3 | 6.9 |
| nariz - punto medio orejas | 12.8 (11.2-14.0) | 6.7 | 7.0 |
| punto medio ojos - punto medio orejas | 10.3 (9.4-11.1) | 2.3 | 6.9 |
| lEye - rEye | 6.6 (6.0-7.1) | 0.5 | 6.9 |
| lEar - rEar | 17.5 (16.4-18.6) | 1.2 | 6.8 |
| lShoulder - rShoulder (ref.) | 37.0 | 2.0 | 5.7 |
| lHip - rHip (ref.) | 21.6 | 1.0 | 7.3 |

Mediana de `p90_mae_cm` por joint (cm, m1): nariz 7.28, ojos 6.87/6.84, orejas 6.75/6.71, hombros 5.73/5.74, caderas 7.27/7.22 [pose_check_B1_distances_*.csv].
Lectura: la separacion nariz-ojos (2.6 cm) y ojo-ojo (6.6 cm) es menor que el error predicho (~7 cm); nariz-orejas (12.8) y oreja-oreja (17.5) son 2-3 veces mayores. Pero `p90_mae_cm` es un error *predicho* por joint, no una medida de la precision del angulo y no se puede comparar directamente (las componentes de error de los joints de una misma cabeza pueden estar muy correlacionadas, ver B.3).

**Jitter real fotograma a fotograma** (sigma robusta por componente de la segunda diferencia a 25 fps; incluye movimiento real, es cota superior) [pose_check_B1b_jitter_*.csv]: vector nariz-ojos 2.55 cm de longitud con sigma 0.15 cm; nariz-orejas 12.8 / 0.36; ojo-ojo 6.6 / 0.24; oreja-oreja 17.5 / 0.42; hombros 37 / 0.67. Es decir, las posiciones de ojos/orejas/nariz son temporalmente muy estables (cociente longitud/sigma 17-41); el error de ~7 cm del campo `p90_mae_cm` no se manifiesta como ruido de alta frecuencia. Esto contradice el razonamiento de la nota 03 ("offset 0.13 m vs error 7 cm: ruidoso") si por ruido se entiende variabilidad entre frames. Lo que *no* podemos medir es un sesgo sistematico (error fijo igual en todos los frames).

### B.2 Yaw por definicion vs movimiento y vs balon (ambos partidos; mediana |dif| grados / % < 30 grados) [pose_check_B2_vs_motion_ball_*.csv]

Movimiento: direccion de la velocidad de tracking (tf+-2, 0.4 s) a velocidad > 3 m/s, solo detectados en tf-2, tf, tf+2 (n = 81 541 m1, 91 437 m2). Balon: jugador lento (< 1.5 m/s), balon a < 25 m, direccion jugador->balon con el balon del fichero de pose (n = 75 446 m1, 71 821 m2). Control con barajado = ~90 grados (aleatorio).

| definicion | vs movimiento m1 / m2 | vs balon m1 / m2 |
|---|---|---|
| linea de hombros (referencia torso) | 15.9 / 15.2 (78% / 79%) | 27.5 / 25.5 (53% / 56%) |
| linea de caderas (referencia) | 11.9 / 12.5 (85% / 86%) | 28.6 / 27.0 |
| linea de orejas rotada 90 | 28.8 / 29.4 (52% / 51%) | 19.7 / 17.4 (65% / 68%) |
| linea de ojos rotada 90 | 28.8 / 29.5 (52% / 51%) | 19.8 / 17.4 (65% / 68%) |
| nariz menos medio de orejas | 31.3 / 31.9 (48% / 47%) | 19.1 / 16.7 (66% / 69%) |
| nariz menos medio de ojos | **38.4 / 38.2 (40%)** | 19.7 / 17.4 (65% / 68%) |
| control: barajado (todas las definiciones) | 88.7-90.4 | 88.9-90.2 |
| referencia: movimiento vs balon (v>3, <25 m) | 50.4 / 46.9 | |

Con puerta `p90_mae <= 10 cm` en los 5 joints de la cabeza el resultado cambia <1 grado (en `pose_check_B2_*.csv`, `gate`). Sesgo con signo vs movimiento (|dif|<90): hombros -1.2 / -2.4 grados, orejas -1.1 / -3.4, nariz-orejas -1.0 / -3.3: la convencion de signo y la etiqueta izq/der son correctas.

**Que prueba y que no**: (a) el control barajado (~90 grados) frente a 17-20 grados vs balon descarta que la concordancia sea casualidad: hay senal real de "cabeza hacia balon" en todas las definiciones. (b) La cabeza no tiene por que mirar hacia donde corre; el 29-38 grados vs movimiento es esperable aunque los keypoints fueran perfectos (un jugador que corre y mira el balon), por eso este test no sirve para separar definiciones sino para ver que no es aleatorio. (c) El test vs balon es una consistencia, no verdad-terreno: el balon explica parte del yaw real, no todo. (d) La diferencia entre definiciones frente al movimiento (29 vs 31 vs 38 grados) es medible y consistente en los dos partidos, y la mas mala es **nariz menos medio de ojos**; pero frente al balon todas valen igual (17-20), asi que el balon no discrimina entre ellas.

**Test pareado, independiente del torso** [pose_check_B2b_head_vs_torso_toward_ball_*.csv]: con jugador lento y balon < 25 m, la desviacion cabeza-menos-torso se correlaciona con la desviacion balon-menos-torso: r = 0.47 (ear_line, eye_line), 0.47 (nariz-orejas), 0.46 (nariz-ojos); control barajado r = -0.006..0.006; la cabeza queda mas cerca del balon que los hombros en 59-65% de los casos. Es decir, la parte del yaw de cabeza que difiere del torso se orienta hacia el balon, tambien con las definiciones basadas en ojos.

### B.3 Concordancia entre definiciones (todas las filas, |dif| circular mediana grados / % < 30) [pose_check_B3_agreement_*.csv, pose_check_B3b_corr_*.csv]

- linea orejas vs linea ojos: **1.2 grados**, 99.7% < 30 grados.
- linea orejas vs nariz-orejas: 2.3 grados; linea ojos vs nariz-orejas 2.5.
- nariz-ojos vs nariz-orejas: 6.1-6.6 grados; nariz-ojos vs linea orejas 8.0-8.7.
- cabeza vs hombros: 15.1-17.0 grados (ear_line, eye_line, nariz-orejas), 22.3 (nariz-ojos). Hombros vs caderas 10.8-11.1.
- Correlacion de la desviacion cabeza-menos-torso (recortada a +-90 grados): orejas-ojos 0.98, orejas-nariz/orejas 0.96, orejas-nariz/ojos 0.84-0.86.

Importante: que ojos y orejas coincidan a 1.2 grados **no es una validacion independiente** (con ruido de ~7 cm por joint independiente no coincidirian asi); apunta a que los joints de la cabeza son casi rigidamente solidarios (una sola estimacion de orientacion de cabeza reparte nariz/ojos/orejas). Ear_line y eye_line contienen practicamente la misma informacion.

### B.4 Test adicional sin movimiento ni balon: simetria geometrica respecto al torso [pose_check_B4_symmetry_*.csv]

Marco de referencia del torso = direccion de hombros (joints distintos de los de la cabeza). Filas con ancho de hombros 0.15-0.6 m (1 538 422 m1; 1 570 490 m2):

| prueba | m1 | m2 |
|---|---|---|
| lEye mas a la izquierda que rEye | 99.94% | 99.96% |
| lEar mas a la izquierda que rEar | 99.97% | 99.98% |
| nariz por delante del punto medio de orejas | 99.77% | 99.84% |
| nariz por delante del punto medio de ojos | **98.49%** | 98.75% |
| punto medio de ojos por delante del de orejas | 99.86% | 99.90% |
| nariz por delante de orejas por mas de 3 cm | 99.55% | 99.65% |
| CONTROL (lEye izq. de rEye con marco de torso barajado) | 50.25% | 50.12% |

Cabeza menos torso (grados, mediana |dif|, % > 120 grados) [pose_check_B4b_*.csv]: orejas 15.1 (0.0%), ojos 15.2 (0.0%), nariz-orejas 17.0 (0.2%), nariz-ojos 22.3 (0.9%). Es decir, la cabeza casi nunca aparece "al reves" respecto al torso.

Consistencia temporal: saltos de 40 ms > 150 grados (indicador de volteos de 180 grados) en filas continuas: hombros 0.04%, orejas 0.04%, ojos 0.05%, nariz-orejas 0.07%, **nariz-ojos 0.18%**; paso mediano 2.7-3.0 grados (nariz-ojos 5.0), p99 20.6 (hombros), 29.3 (orejas), 34.5 (nariz-orejas), **69.2 (nariz-ojos)** [pose_check_B5_temporal_*.csv, m1; m2 similar].

### B.5 Veredicto sobre "los ojos son inutilizables"

- **Cierto para el vector nariz menos punto medio de ojos** (2.6 cm de longitud): es la definicion con peor acuerdo con movimiento (38 grados vs 29-31), con el torso (22 grados), con las demas (6-9 grados) y la menos estable en el tiempo (5.0 grados/paso mediano, p99 69; 0.18% de volteos).
- **No cierto para la linea ojo-ojo** (6.6 cm): da el mismo yaw que la linea de orejas (1.2 grados), las mismas metricas vs movimiento/balon y el 99.94% de simetria izq/der correcta. Pero no anade informacion independiente a las orejas.
- La justificacion de la nota 03 (offset 2.6 cm vs error 7 cm) coincide numericamente con la mia (2.55 cm vs 6.9 cm), pero extender "7 cm de error" al yaw de otras definiciones (nariz-orejas "ruidoso") no se sostiene por el jitter medido ni por la simetria; las diferencias vs movimiento 29-31 grados no se pueden atribuir a ruido de joints porque la cabeza no tiene por que mirar al frente.
- Recomendacion (solo derivada de lo medido): linea de orejas o nariz-orejas como yaw de cabeza; descartar nariz-ojos; el yaw de cabeza difiere del torso por 15-17 grados de mediana. No hay verdad-terreno de yaw: no sabemos el error absoluto en grados.

---------------------------------------------------------------------------

## C. Otras dos cifras de la nota 03 (match 1925299)

### C.1 Mediana de `p90_mae_cm` por joint [pose_check_C_quality.py, `pose_check_C1_joint_error_1925299.csv`]

npz (todos los frames) y zip crudo (1 de cada 25 frames, 61 353 filas) dan lo mismo a 0.01 cm:

| grupo | mi cifra (m1) | nota 03 | acuerdo |
|---|---|---|---|
| hombros (l/r) | 5.73 / 5.74 | 5.6 | difiere 0.1 cm |
| caderas | 7.27 / 7.22 | 7.1-7.4 | si |
| tobillos | 12.70 / 12.70 | 12.6 | difiere 0.1 cm |
| nariz | 7.28 | 7.4 | difiere 0.1 cm |

Acuerdo en lo esencial (diferencias <= 0.12 cm; la nota quiza usaba el histograma agrupado en bins de 0.25 cm). Observacion propia: casi todos los medianas son identicas entre partidos (nariz 7.28 y tobillos 12.70 en ambos; solo hombros cambian 5.73 vs 5.63), lo que encaja con un valor casi constante por joint, no un error medido por frame.

### C.2 Distancia x,y de pose vs tracking en frames exactos, jugadores detectados en tracking [`pose_check_C2_xy_distance_*.csv`]

| partido | n | mediana | p90 | % > 1 m | max |
|---|---|---|---|---|---|
| 1925299 (npz, %5) | 305 207 | **19.8 cm** | 53.2 cm | 2.8% | 55.7 m |
| 1925299 (zip crudo, %25) | 61 162 | 19.8 cm | 53.0 cm | 2.8% | 55.6 m |
| 1996435 (npz) | 315 070 | **17.0 cm** | 40.7 cm | 1.4% | 51.7 m |
| 1996435 (zip crudo) | 63 030 | 17.0 cm | 40.8 cm | 1.4% | 51.6 m |

Con joints solamente: mediana 19.6 / 16.8 cm, p90 51 / 40 cm, > 1 m 2.0% / 1.0%. Nota 03 decia 20 / 17 cm, p90 ~53 / ~40, 2.8% / 1.4%: **coincide**. El maximo que daba la nota (36-52 m) solo se reproduce a medias: m2 51.7 m (coincide), m1 31.5 m con joints / 55.7 m sin filtrar (no 36 m); es un detalle de cola sin importancia.

---------------------------------------------------------------------------

## Resumen de acuerdo con las notas anteriores

| afirmacion previa | resultado |
|---|---|
| 98.3% de detectados con joints | reproducido (98.28%) |
| 1.06% de no detectados, "12.5k de 800k" | % y n=799 801 reproducidos; el "12.5k" es erroneo (8 463); y el 800k incluye ~414 k filas fuera de pitch: cobertura real de extrapolados en pitch 2.18% |
| detectados dentro del poligono 99.0% / fuera 86% | 98.64% / 86.04% (el 99.0 no se reproduce exacto; diferencia 0.4 puntos) |
| nariz-ojos inutilizable (2.6 cm vs 7 cm) | confirmado para ese vector; linea ojo-ojo si es utilizable (= orejas) |
| nariz-orejas 31/32 grados, orejas 29/29, nariz-ojos 38 vs movimiento | reproducido (31.3/31.9, 28.8/29.4, 38.4/38.2) |
| cabeza vs balon 18.8 / 16.2 grados | 19.1 / 16.7 (sin puerta de error; ok) |
| p90_mae por joint | reproducido +-0.12 cm |
| distancia pose-tracking 20 / 17 cm | reproducido (19.8 / 17.0) |

## Limitaciones de esta verificacion

- Las comprobaciones de yaw y de A se hacen sobre el npz, validado contra el zip crudo solo en 10 000 lineas (A) y 1 de cada 25 lineas (C). No se re-streameo el zip completo.
- No hay verdad-terreno de yaw; B solo mide consistencia (con movimiento, balon, torso, entre definiciones, simetria, estabilidad temporal).
- La posicion de tracking de un extrapolado es la que menos se puede confiar para ubicarlo dentro/fuera del poligono.
- No se investigo por que existen joints en 2% de extrapolados (disincronia de flags segun la documentacion, ID erroneo, o posicion extrapolada mala); solo se midio que difieren por ~3 m.
- Solo dos partidos de una liga.
