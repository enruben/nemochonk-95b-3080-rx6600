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
