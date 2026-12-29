# Techos teóricos — NemoChonk-Nano-95B-A7B GSQ-RCO IQ3_XXS (2026-12-28)

## Anchos de banda (de ~/llm-bench/qwen4-heretic/THEORY.md)
- RAM DDR4: **44 GB/s** medidos (lectura con 12 hilos). 3080: 760 GB/s de ficha (no medido). RX 6600: 224 GB/s de ficha
  (no medido). PCIe 4 x16 a la 3080: ~25 GB/s útiles (no medido aquí).

## Bytes por token (MiB del GGUF, tools/gguf_map.py)
- Resto de bloques (atención/SSM, router, experto compartido, normas, hc): 2108 MiB en total; cabeza 408; embedding 1 fila.
- Expertos enrutados: 31 224 MiB × 10/512 = **610 MiB por token** (≈21 MiB por capa MoE).
- No incluye KV (8 capas de atención, 1 cabeza; despreciable a contexto corto) ni el estado recurrente (54 MiB, en la GPU).

## Techo de decodificación sin borrador: t = Σ bytes_dispositivo / BW_dispositivo
Reparto A (mejor medido): RX = capas 32-39 completas + cabeza; 3080 = resto de capas 0-31 + expertos estáticos de 3-7 +
caché MoE; host = expertos de 8-31 (21 600 MiB). h = fracción de los bytes de expertos de host que acierta en la caché
de la 3080 (no medida: el motor no imprime estadísticas al parar). Host leído por la CPU a 44 GB/s (cálculo de la parte CPU).

| Reparto | 3080 MiB/tok | RX MiB/tok | host MiB/tok | ms | Techo tok/s |
|---|---|---|---|---|---|
| A, h = 0 | 1666 (2,30 ms) | 1038 (4,86 ms) | 422 (10,05 ms) | 17,2 | **58** |
| A, h = 0,3 | 1792 (2,47 ms) | 1038 (4,86 ms) | 295 (7,04 ms) | 14,4 | 70 |
| A, h = 0,5 | 1877 | 1038 | 211 | 12,5 | 80 |
| A con la cabeza en la 3080, h = 0,3 | 2200 | 630 | 295 | 13,0 | 77 |
| RX 34-39 (rx6), h = 0,3 | 1914 | 887 | 325 | 14,5 | 69 |
| RX 36-39 (rx4), h = 0,3 | 2009 | 778 | 339 | 14,5 | 69 |
| Solo 3080 + RAM, h = 0 | 2595 | 0 | 531 | 16,2 | 62 (si la RAM lo contuviera: no cabe, ver abajo) |

Lectura:
- La RX no gana por ancho de banda (224 GB/s frente a 44 de la RAM sí, pero carga con 521 MiB de resto + 408 de cabeza que en
  la 3080 costarían 3,4 veces menos). Su valor real es de **capacidad**: con ella los expertos de host (21,1 GiB + 1,5 de
  embedding) caben en la página caché; sin ella (28 GiB) no caben y la decodificación lee del NVMe (C: 35,9 frente a 42,2).
- Con share 0 los fallos no los calcula la CPU: se suben por PCIe (~25 GB/s, y desde memoria paginable), peor que 44 GB/s.
  Por eso --moe-cache-cpu-share gana aquí.
- El techo no incluye los dos saltos CUDA↔Vulkan por token, el despacho de Vulkan con lotes de 1 (en Qwen4: ~0,8 ms por
  capa en la RX frente a 0,52 en 3080+RAM) ni la búsqueda de la caché en el host (mmap: no hay ruta dentro del grafo).

## % alcanzado (Ronda 1)
| Config | tok/s | % del techo h = 0 (58) | % del techo h = 0,3 (70) |
|---|---|---|---|
| R1-A-rx8-pc (share 0, mmap) | 42,2 | 73 % | 60 % |
| R1-B-rx8-cs8-t10 (share 0,8, mmap) | 49,7 | 86 % | 71 % |
| R1-B-rx8-cs8-t10-pin (share 0,8, memoria fijada) | 55,5 | 96 % | 79 % |
| R1-C-3080-cs6 (solo 3080; techo propio 62 a h = 0 si cupiera en RAM) | 41,5 | 67 % de 62 | — |
h no está medido; con 2 GiB de caché sobre 21,1 GiB de expertos de host (9 % de las ranuras) un h de 0,2-0,4 es plausible.
Con share 0,8 el 20 % de los fallos sigue subiendo por PCIe, así que el techo real de esa configuración está algo por debajo.

## Actualización 2026-12-28 (tarde): 3080 medida, reparto ideal y techo de prefill

### Medidas (cuBLAS + cudaMemcpy, GPU en reposo, programa suelto; no hay medida de la RX)
- VRAM de la 3080: **688 GB/s** (copia dispositivo-dispositivo de 2 GiB, lectura + escritura; ficha 760).
- PCIe a la 3080: **25,6 GB/s** desde memoria fijada, **15,0 GB/s** desde memoria paginable.
- GEMM en la 3080: **119 TFLOPS** FP16 (8192³; 101 a 4096³), 22,3 TFLOPS FP32.
- RX 6600: 224 GB/s y 8,9 TFLOPS FP32 **de ficha**. RAM: 44 GB/s medidos (12 hilos).

### Decodificación con la 3080 medida (sin borrador, contexto corto)
| Caso | 3080 ms | RX ms | RAM ms | Techo tok/s |
|---|---|---|---|---|
| Reparto A (el actual), h = 0 | 2,54 | 4,86 | 10,06 | **57** |
| Reparto A, h = 0,3 | 2,73 | 4,86 | 7,03 | 68 |
| Reparto A, h = 0,5 | 2,86 | 4,86 | 5,03 | 78 |
| Reparto ideal, enrutado uniforme | 4,01 | 0,59 | 8,77 | **75** |
| Reparto ideal, h = 0,5 | 4,29 | 0,59 | 4,38 | 108 |
| Todo en la 3080 (no cabe: 34 GiB) | 4,76 | 0 | 0 | 210 |

Reparto ideal = todo lo que se lee entero en cada token (resto 2108 + cabeza 408 MiB) en la 3080, y los expertos repartidos
por capacidad: 5880 MiB en la 3080, 6500 en la RX, 18 844 en RAM. Exige que la RX tenga solo expertos de capas intercaladas
(un salto de dispositivo por capa MoE), cosa que en Qwen4 perdió; el techo no cuenta los saltos.
h = fracción de las lecturas de expertos de RAM que acaban servidas desde VRAM (caché o expertos más usados fijos). No medida.
La RAM es el 60-65 % del tiempo por token en todos los repartos realistas.
MTP no sube el techo aquí: la verificación lee la unión de expertos de k+1 tokens, casi todos de RAM, y la aceptación
medida (47,5 % con 2 borradores) no lo compensa.

### Prefill
Parámetros activos por token (formas del GGUF): no expertos 3386 M + expertos enrutados 28 × 10 × 2 × 768 × 4096 = 1762 M
(+ cabeza 805 M, solo en el último token) → 10,3 GFLOP por token; atención ≤ 0,27 GFLOP (8 capas, 4096 de ancho, el
indexador la limita a 2048 posiciones).
- Cómputo, reparto A (práctico = 50 % del pico): 3080 8,4 GFLOP → 0,141 ms; RX 2,17 GFLOP → 0,487 ms. En serie:
  **~1590 tok/s**, y el 78 % del tiempo es de la RX. La 3080 sola daría ~5600 tok/s si el modelo cupiera.
- Transferencia: el motor sube por PCIe, una vez por ubatch, los expertos de RAM que usa ese ubatch. 21 600 MiB × u a
  25,6 GB/s = 0,885 s × u por ubatch (u = fracción de expertos de RAM que toca el ubatch; con 512 tokens × 10 sobre 512
  expertos y enrutado uniforme u ≈ 1). No depende del tamaño del ubatch: el techo sube con `-ub`.

| ubatch | u = 1, subida + cómputo | u = 1, subida solapada | u = 0,75, subida + cómputo |
|---|---|---|---|
| 512 (el actual) | **424** | 579 | 520 |
| 1024 | 670 | 1157 | 784 |
| 2048 | 943 | 1593 | 1051 |
| 4096 | 1185 | 1593 | 1266 |
| 8192 | 1359 | 1593 | 1411 |

Medido con ubatch 512 y memoria fijada: 495 (pp.sh, corpus variado) y 669 (bench, prompt de chat de 2771 tokens: 0,69 s
por ubatch, lo que implica u ≤ 0,75 en ese prompt). Con mmap la subida va a 15 GB/s: 1,51 s por ubatch → ≤ 339 tok/s con
u = 1 (medido 333-354). Calcular los expertos de RAM en la CPU en vez de subirlos no gana: 2,39 GFLOP por token contra
~0,9 TFLOPS prácticos de la CPU (1,7 de pico AVX2, estimado, no medido) = ~360 tok/s, y menos con IQ2/IQ3.
u no está medido; el modelo de prefill está ajustado a dos puntos, no validado con un barrido de `-ub`.

## Actualización 2026-12-30: techos con IQ2_S y la config R17-PF9 (perfil de hoy)

### Decodificación (contexto corto). Perfil medido: 10,61 ms por token (94 tok/s)
GPU 10,12 ms (cómputo ~9,2 + espera a subidas 0,73 + espera a CPU/RX 0,20), host 0,79, huecos 0,48, salida 0,05.
Caché de expertos: 280 búsquedas por token, acierto 60-84 % según el texto (~67 % de media); fallos 90-200 MiB por
token (≈35 MiB suben por PCIe, ≈130 los calculan RX/CPU).
- Bytes por token (gguf_map de IQ2_S): resto 1988 + cabeza 408 = 2396 MiB; expertos 28 524 × 10/512 = 557 MiB.
- Suelo por ancho de banda de la 3080 (688 GB/s): denso 3,65 ms + expertos acertados (67 %) 0,57 ms = 4,2 ms.
  Los fallos (RX/CPU) pueden solaparse por completo con ese cómputo. Techo teórico ≈ 4,5 ms → **~220 tok/s**.
  Con todo en la 3080 (no cabe): 4,5 ms también (los expertos son poca parte): el límite no es dónde están los
  expertos sino que el cómputo de la 3080 va a 2,2× su suelo (kernels diminutos, IQ en GPU, lanzamientos).
- Techo práctico estimado (no medido): esperas 0,93 → 0,3; host y huecos 1,27 → 0,6; cómputo 9,2 → ~8,2 con las
  piezas identificadas: ≈ 9,1 ms → **~110 tok/s**. Estamos al ~85 % del práctico y al ~43 % del teórico.

### Prefill (ubatch 2048). Medido: 1,41 s por ubatch sin solape (≈1450) → 1511-1694 tok/s en gate
En el grafo 0,857 s por ubatch; subidas fuera del grafo ~0,56 s (9,6 GiB fijados a 25,6 GB/s = 0,40 s; 0,55 GiB
no fijados a 1,8 GB/s = 0,30 s, en parte solapados); RX 27,7 ms por capa × 28 = 0,78 s en paralelo.
- Subidas totalmente solapadas con el cómputo actual: 2048 / 0,857 = **~2400 tok/s** (techo práctico).
- Límite del enlace si el cómputo fuera gratis: 0,70 s de subidas por ubatch → ~2900 tok/s. RX: 0,78 s → ~2640.
- Estamos al ~67 % del práctico. La vía es el solape de subidas (PF8 dio +3 % cuando la RX tardaba 35 ms por capa;
  ahora tarda 27,7) y la lectura adelantada de lo no fijado.

### Con contexto largo (61K): 12,0-12,3 ms; +1,27 ms de atención e indexador; con atención dispersa −0,55 ms.
