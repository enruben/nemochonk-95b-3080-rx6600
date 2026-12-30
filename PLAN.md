# Registro de experimentos — NemoChonk-Nano-95B-A7B GSQ-RCO IQ3_XXS

Máquina: Ryzen 9 5900X, 31 GiB DDR4 (~4,5-5 GiB del escritorio), RTX 3080 10 GB (CUDA0, PCIe 4 x16), RX 6600 8 GB (Vulkan0,
detrás del chipset, mueve el escritorio, ~0,9 GB ocupados), NVMe WD SN-series 1 TB. Motor: ~/src/llama.cpp-nemo (rama
nemochonk-opt = be178c4 de qwen4-opt, sin cambios). Método y lecciones previas: ~/llm-bench/qwen4-heretic/PLAN.md.

## Ronda 1 — viabilidad y línea base con las dos GPU (sin parches de motor)

### Modelo (leído del GGUF con tools/gguf_map.py)
- 40 bloques; atención en 3, 7, 12, 17, 22, 27, 32, 36 (1 cabeza KV); FFN densa en 0, 1, 38, 39; MoE (512 expertos, 10 + 1
  compartido) en 3-5, 7-10, 12-15, 17-20, 22-25, 27-30, 32-34, 36-37 (28 capas).
- Expertos enrutados: 31 224 MiB (840-1320 MiB por capa; IQ2_XXS/IQ2_XS/IQ2_S/IQ3_XXS/IQ3_S según tensor). Resto de los
  bloques: 2108 MiB. token_embd BF16 1536 MiB (CPU). output IQ4_XS 408 MiB.
- Por token se leen ~610 MiB de expertos enrutados (10/512) + 2108 MiB de resto + 408 de cabeza.
- La plantilla siempre razona ([THINK]); `reasoning_effort` low/high/max (no hay "off"; `--reasoning off` no lo quita).
  El arnés mide tokens generados totales (razonamiento incluido).

### Arnés (adaptado de Qwen4)
- start.sh: modelo nuevo, motor ~/src/llama.cpp-nemo, exporta GGML_VK_AMD_PSTATE=peak y arranca tools/memwatch.sh (para el
  servidor si MemAvailable < 1200 MiB o el swap crece > 1500 MiB; no saltó en ninguna corrida).
- **Página caché** (hallazgo de la ronda): el fichero (34,5 GiB) no cabe en la página caché (~26 GiB disponibles). Al cargar,
  los tensores de GPU pasan por mmap y echan expertos de host; la decodificación los recupera a fallos de página:
  la primera petición de 512 tokens tras arrancar iba a **5,7 tok/s** (R1-A-rx8, y la mediana del bench 34,2 con repeticiones
  de 17 → 38). tools/pcache.py (lanzado por tools/warm.py tras /health) suelta de la caché los rangos de tensores de GPU
  (POSIX_FADV_DONTNEED) y lee secuencialmente los de host (22,6 GiB en ~10 s en frío, ~6 s si ya están): la primera petición
  pasa a 35-42 tok/s. No es un parche del motor; para uso real conviene lanzarlo tras cada arranque.
- runq.sh: lanza el servidor desde tools/warm.py (startup, pcache, 2 peticiones de calentamiento de 512 tokens fuera del panel)
  y después bench.py contra el servidor ya arrancado (startup_s del ledger queda vacío: ver "startup" en logs/run-*.log).
- pp.py usa un corpus fijo del árbol del motor (docs/build.md, docs/moe-cache.md, tools/server/README.md) en vez de PLAN.md.
- tools/smoke.sh: 5 preguntas fijas (4 de sentido común + 1 de código), reasoning_effort low, uso y relojes de las dos GPU.

### Reparto
`-ts` en capas con `--device CUDA0,Vulkan0`: la RX recibe las últimas `ts_rx - 1` capas **completas** más la cabeza de
salida (-ts 31,9 → capas 32-39; 33,7 → 34-39; 35,5 → 36-39). En la 3080: capas 0-31 densas, expertos de las capas 3-7
estáticos (4032 MiB) y caché MoE dinámica (`--moe-cache-mib`); expertos del resto de capas de la 3080 en CPU con
`-ot ...=CPU` (mmap, página caché). `-fit off` para que nada cambie el reparto. Solo 2 saltos de dispositivo por token.
Máximo en la RX: capas 32-39 (5 capas MoE, 5592 MiB de expertos; búfer de modelo Vulkan0 6521 MiB, RX con 7858 MiB usados de
8192 incluido el escritorio). La previsión de "~6 capas MoE" no cabe: 5 es el máximo con la cabeza en la RX.

### Arranque y salida
- Carga en 10-26 s (mmap). Sin swap: el swap no se movió (1,1-1,4 GiB de antes), MemAvailable mínimo 25,6 GiB (la página
  caché cuenta como disponible).
- smoke (logs/smoke-A8s5.txt, reparto A): plumas/hierro, manzanas (7), tren (17:15) y Canberra correctos y sin bucles;
  en la primera versión del smoke (200 tokens) Canberra y Fibonacci se quedaban en el razonamiento.
- RX calculando: gpu_busy 25-31 % en decodificación, sclk 2,55-2,75 GHz (pstate peak), mclk 875 MHz; unión 91-97 °C.

### Línea base (bench de la skill: c1 mediana de 6 prompts, temp 0, sin borrador; prefill ≈4K = 2785 tokens reales)
Común a todas: `--jinja --reasoning off -c 16384 -np 1 -ngl 99 -fit off --cache-ram 0`, GGML_VK_AMD_PSTATE=peak. "3080 st 3-7" =
expertos de las capas 3-7 estáticos en la 3080. Host = expertos en CPU (mmap salvo "pin"). Configs en configs/R1-*.json.

| Config | Reparto | Caché MiB | share | -t | c1 mediana (6 prompts) | Prefill ≈4K bench | Veredicto |
|---|---|---|---|---|---|---|---|
| R1-A-rx8 | RX 32-39, 3080 st 3-7, host 8-31 (21,1 GiB) | 2000 | 0 | 8 | 34,16 (17,1 … 38,3) | 273 | **inválida**: sin pcache, página caché fría |
| R1-A-rx8-pc | igual + pcache (todas las siguientes llevan pcache) | 2000 | 0 | 8 | 42,17 (39,8-45,2) | 516 | línea base A |
| R1-A-rx8-ctl2 | control de A | 2000 | 0 | 8 | 42,24 (38,7-45,1) | 498 | reproduce |
| R1-B-rx6 | RX 34-39, host 8-33 (23,2 GiB) | 2000 | 0 | 8 | 42,02 | 501 | = A |
| R1-B-rx4 | RX 36-39, host 8-35 (24,2 GiB) | 2000 | 0 | 8 | 41,81 | 501 | = A con share 0 |
| R1-C-3080 | solo 3080: st 3-7, host 8-37 (26,6 GiB + 1,5 emb > página caché) | 1000 | 0 | 8 | 35,88 (29,2 … 38,1) | 514 | −15 % frente a A; lee del NVMe |
| R1-B-rx8-cs4 | A | 2000 | 0,4 | 8 | 45,92 | 546 | |
| R1-B-rx8-cs6 | A | 2000 | 0,6 | 8 | 47,45 | 545 | +12 % |
| R1-B-rx8-cs6-ctl | A | 2000 | 0,6 | 8 | 47,30 | 543 | reproduce |
| R1-B-rx8-cs8 | A | 2000 | 0,8 | 8 | 48,03 | 544 | |
| R1-B-rx8-cs8-ctl | A | 2000 | 0,8 | 8 | 48,20 | 544 | reproduce (ruido ±0,2) |
| R1-B-rx8-cs95 | A | 2000 | 0,95 | 8 | 46,59 | 547 | pasa del óptimo |
| R1-B-rx4-cs6 | RX 36-39 | 2000 | 0,6 | 8 | 44,30 (35,6 … 46,0) | 280 | −7 % frente a rx8-cs6; repeticiones frías: la página caché ya no da |
| R1-C-3080-cs6 | solo 3080 | 1000 | 0,6 | 8 | 41,47 (31,8 … 43,9) | 283 | −13 % frente a rx8-cs6 |
| R1-B-rx8-outcuda | cabeza en la 3080 (-ot output.weight=CUDA0) | 1600 | 0 | 8 | 31,88 | 247 | **inválida**: warm.py no veía los patrones con coma (pcache vació la caché); corregido |
| R1-B-rx8-outcuda-cs6 | cabeza en la 3080 | 1600 | 0,6 | 8 | 44,39 | 447 | RECHAZADA: −6 % frente a rx8-cs6 (un salto más y 400 MiB menos de caché) |
| **R1-B-rx8-cs8-t10** | A | 2000 | 0,8 | 10 | **49,66** (47,9-51,6) | 544 | **mejor con mmap** (+3 % sobre t8, cada prompt sube 1,2-1,5) |
| R1-D-ctl-c900 | A, caché pequeña | 900 | 0,8 | 10 | 42,78 | 488 | la caché vale: −1100 MiB = −14 % |
| **R1-B-rx8-cs8-t10-pin** | A con `-lm none` (expertos de host en memoria fijada: ruta dentro del grafo) | 2000 | 0,8 | 10 | **55,53** (53,8-57,1) | 669 | **más rápida**, pero deja MemAvailable 2,4 GiB y el swap creció 441 MiB (ver memoria) |
| R1-D-mtp2 | A + cabeza MTP (-md, draft-mtp, n-max 2, borrador en CUDA0, expertos del borrador en CPU, -ub del borrador 128) | 500 | 0,8 | 10 | 36,79 | 425 | RECHAZADA: aceptación 47,5 %; la VRAM del borrador sale de la caché |

Prefill con tools/pp.sh (corpus fijo, 2 repeticiones, tokens exactos):
| Config | 1024 | 4096 |
|---|---|---|
| R1-B-rx8-cs8-t10 (mmap) | 185 / 354 | 259 / 333 |
| R1-B-rx8-cs8-t10-pin | 453 / 491 | 495 / 496 |
Con mmap la primera repetición paga fallos de página (la página caché está al límite); con memoria fijada es estable.

### Negativos y problemas
- Primer intento de MTP con `-ub` del borrador por defecto: el borrador pide 937 MiB de búfer de cómputo en CUDA0 → OOM al crear
  el contexto MTP (el servidor sale; warm.py esperaba /health 15 min: ahora detecta el servidor muerto).
- runq.sh imprimía la última línea del ledger aunque la corrida fallase (salió una línea "R1-D-mtp2 55,53" que era la de pin):
  corregido, ahora dice FAILED.
- La cabeza de salida en la RX cuesta ~1,9 ms/token por ancho de banda, pero llevarla a la 3080 pierde (−6 %).
- Número de capas en la RX con share 0: 4 / 6 / 8 capas dan lo mismo (41,8-42,2): con share 0 los fallos suben por PCIe y la
  RX no es el cuello. Con share 0,6 sí importa (rx4 −7 %): la CPU lee los expertos de host y estos ya no caben en la caché.

### Salida y RX
- Comparación greedy (tools/check.sh, 4 prompts × 320 tokens, R1-B-rx8-cs8-t10 frente a solo 3080 con share 0,8):
  A contra C |Δlogprob| medio 0,0004-0,009 y la divergencia solo en empates (top-2 a <0,1 nats); es el mismo orden que
  A contra A y C contra C (el share hace la ejecución no determinista). La RX no daña la salida (con pstate peak).
- RX: gpu_busy 23-38 % en decodificación (espera la mayor parte), unión 91-97 °C (corte térmico a 100 °C nunca saltó).

### Mapa de memoria (reparto A con caché 2000; búferes del log -lv 4 de smoke-A8s5, picos del muestreo de runq)
| Dispositivo | Contenido | MiB | Libre |
|---|---|---|---|
| 3080 | modelo 5620 (resto de capas 0-31 1587 + expertos 3-7 4032) + caché MoE 1990 + cómputo 1280 + KV 140 + RS 46 + contexto CUDA | pico 9405 (mmap) / 9455 (pin) de 10240 | ~785-835 según nvidia-smi |
| RX 6600 | modelo 6521 (capas 32-39 completas + cabeza) + cómputo 186 + KV 20 + RS 8 + escritorio ~1,1 GiB | pico 7858 de 8192 | ~334 |
| RAM | expertos 8-31 21 600 + token_embd 1536 = 23 136 MiB | mmap: en página caché, MemAvailable ≥ 25,4 GiB, swap sin cambios | pin: fijados; MemAvailable mín. 2469 MiB, swap +441 MiB, ráfagas de swap-in al terminar |

### Mejor reparto (línea de comando)
```
GGML_VK_AMD_PSTATE=peak llama-server -m NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_XXS.gguf --jinja -c 16384 -np 1 \
  --device CUDA0,Vulkan0 -ngl 99 -ts 31,9 -fit off \
  -ot 'blk\.([89]|[12][0-9]|3[01])\.ffn_(up|down)_exps=CPU' --moe-cache-mib 2000 --moe-cache-cpu-share 0.8 -t 10 -tb 10 [-lm none]
# después de /health, sin -lm none: python3 -I tools/pcache.py <gguf> 'blk\.([89]|[12][0-9]|3[01])\.ffn_(up|down)_exps'
```

## STATUS 2026-12-28 (Ronda 1)
- Carga y genera bien con las dos GPU. Mejor seguro (mmap + pcache): **49,7 tok/s**, prefill 4K ~330-544. Más rápido
  (`-lm none`): **55,5 tok/s**, prefill ~495, pero con 2,4 GiB de margen de RAM y algo de swap: no recomendable con el
  escritorio cargado sin liberar antes RAM.
- La RX aporta: +10-18 % frente a solo 3080 (41,5 → 47,5 con share 0,6; 35,9 → 42,2 con share 0), sobre todo por capacidad:
  sin ella los expertos de host no caben en la página caché.
- Techo por ancho de banda 58 tok/s (sin aciertos de caché) a 70 (30 % de aciertos): 86 % / 96 % del primero (THEORY.md).

Palancas siguientes por valor esperado:
1. Más caché en la 3080 (900→2000 MiB valió +16 %): bajar el búfer de cómputo de 1280 MiB (`-ub 256`/`-ub 128`, cuesta
   prefill) y pasar lo liberado a `--moe-cache-mib`. Solo configuración.
2. Hacer viable la memoria fijada (+12 %): liberar ~1,5 GiB de RAM: token_embd BF16 (1536 MiB) mmap'd en vez de fijado, o
   recuantizado a Q8_0 (768 MiB); o fijar solo los expertos y dejar el resto en mmap. Requiere parche o re-cuantizar.
3. Con pin: barrer share (0,6-0,95) y -t 10/11; con mmap, -t 11.
4. Estadísticas de aciertos de la caché MoE (para fijar h del techo) y perfil por ciclo (cuánto cuestan los 2 saltos a la RX).
5. MTP solo si sobra VRAM: hoy pierde (−26 %); la cabeza del borrador (salida Q8_0 de 816 MiB) se come la caché.
6. Sin verificar: contexto largo (16K lleno), estabilidad térmica de la RX en sesiones largas, anchos de banda medidos.

## 2026-12-28 (tarde) — techos con la 3080 medida (sin corridas del modelo)
- Medido en la 3080: VRAM 688 GB/s, PCIe 25,6 GB/s fijada / 15,0 paginable, GEMM FP16 119 TFLOPS. Detalle y tablas en THEORY.md.
- Decodificación: techo del reparto actual 57 (h = 0) a 78 (h = 0,5); reparto ideal 75 con enrutado uniforme. 55,5 medido.
- Prefill: lo limita la subida de expertos de RAM por PCIe una vez por ubatch (~0,9 s), no el cómputo. Techo ~420-580 con
  ubatch 512 (medido 495-669), ~940-1590 con 2048, asíntota de cómputo ~1590 (la RX es el 78 %).
- Palanca nueva que sale de aquí: barrer `-ub` 1024/2048 con pin (sube el prefill; el búfer de cómputo crece y quita caché
  MoE, así que hay que medir también la decodificación). Va en sentido contrario a la palanca 1 del STATUS.

## Ronda 2 (2026-12-28, noche) — traza de enrutado y dirección
- tools/trace.sh (traza LLAMA_MOE_CACHE_TRACE con capas 3-31 en host), tools/tracesim.py y tools/cfgsim.py (análisis sin GPU).
  traces/train (5 prompts × 384; memwatch cortó la corrida por swap +1,6 GiB) y traces/bench (6 × 512).
- Aciertos en bytes sobre la traza del bench, capas 3-30 (25,6 GiB): conjunto estático por perfil 28 / 55 / 72 % con
  2 / 6 / 10 GiB; LRU ideal 57 / 82 / 92 %. El enrutado es local en el tiempo, no globalmente sesgado.
- Simulación de repartos (fallos en MiB/token de 501): actual (3-7 estáticas + LRU 2000) 131; 3-4 estáticas + LRU 4000: 99;
  todo en LRU 6000: 85; actual con caché 900: 208.
- Prefill: fracción de bytes de expertos tocada por ventana: 128 tok 0,41; 512: 0,59; 1024: 0,72; 2048: 0,85.

| Config | Reparto | c1 mediana | Prefill 4K | Veredicto |
|---|---|---|---|---|
| R2-A-3080-allcache-c5400 | solo 3080, todos los expertos en host (mmap), caché 5400, share 0,8, -t 10 | 22,25 (17,8-27,0) | 119 | RECHAZADA así: 31,2 GiB de host no caben en la página caché (swap-in continuo, NVMe). Hace falta resolver la capacidad en el motor |

Dirección y estrategia de pruebas por niveles (T0-T3): STATE.md.

### Perfil del token (agente de perfil; motor aa978fa: LLAMA_MOE_CACHE_STATS, LLAMA_TOKEN_PROF, GGML_CUDA_HPROF=2; tools/ab.sh)
Reparto A con pin, 19,0 ms/token: 3080 cómputo 7,9 (≈1660 lanzamientos; suelo por ancho de banda ~3,3) + espera a CPU 2,2 +
PCIe 0,26; saltos y envío Vulkan ~0,5; RX 7,7 (cabeza 2,0, matvec densos 3,4, expertos 1,0, 217 operaciones diminutas 1,5);
muestreo y servidor ~0,6. Caché real 127 MiB/token de fallos (simulador 131), aciertos 69 %; capas 8-9 solo 26-33 %.
Ruido entre brazos idénticos de tools/ab.sh con pin: ~0,9-1,1 ms. mmap inservible para T1 (24-30 fallos de página por token).

### Pista "3080 como único cómputo" (rama nemochonk-tier, a4680c3)
T0 (tools/tiersim.py, trazas de las 28 capas MoE con tools/trace-all.sh; caché VRAM 5400 MiB):
| Política | RAM fijada | Fallos de VRAM/token | Lecturas frías (NVMe)/token |
|---|---|---|---|
| hogares estáticos por frecuencia (implementada) | 21 000 MiB + 3000 de página caché | 46,9 (100 MiB) | 2,19 |
| LRU dinámica, VRAM inclusiva | 21 000 | 57-59 | 3,58 |
| LRU dinámica, VRAM exclusiva | 21 000 | 61 | 0,67 |
| hogares RAM + almacén estático en la RX de 6,5 GiB | 21 000 | 51 | 22,8 lecturas de la RX: inservible |
Hardware medido: NVMe 1,75 ms por experto (2,25 MiB, O_DIRECT, QD1); lectura de vuelta RX → host 0,78 ms (3,3 GB/s);
fijar el mmap en sitio no es posible con el driver 620 (cudaHostRegisterReadOnly no soportado).

T1 (tools/ab.sh, 2 × 256 tokens, con perfil; un brazo por fila):
| Brazo | ms/token | Espera CPU / subidas | Aciertos VRAM | MemAvailable mín. | Veredicto |
|---|---|---|---|---|---|
| C1 / C2: reparto A pin | 20,15 / 19,07 | 3,15 / 0,22 | 64,6 % | 1425 / 3692 MiB | control |
| R=20 GiB, sin calentar / calentado | 45,9 / 30,4 | — | 70 % | 6,4 GiB | negativo: la cola fría entra por fallos de página de 4 KiB |
| R=20 + LLAMA_MOE_COLD_WILLNEED, share 0,5 | 18,09 | 4,25 / 1,3 | 70,3 % | 6,4 GiB | mejor que C |
| igual con share 0,2 | 18,74 | 3,65 / 2,2 | 71,6 % | 6,4 GiB | ruido: se queda 0,5 |
| **R=21 + WILLNEED, share 0,5** | **16,79** | 3,35 / 1,3 | 72,5 % | 5,4 GiB | mejor |
| R=22 | 17,80 | 3,69 / 1,4 | 72,2 % | 4,9 GiB | peor: la página caché ya no da para la cola fría |
Prefill 4K con R=20: **166 tok/s** (regresión: cada ubatch sube expertos fríos desde mmap/NVMe). Greedy equivalente (divergencias
solo en empates, igual que A contra A). VRAM pico de la 3080 9775 MiB.

### T2 de la 3080 sola (runq, mediana de 6 × 512, C A C; Chrome y la otra sesión cerrados antes)
| Config | c1 mediana (rango) | Prefill 4K | MemAvailable mín. | RX | Veredicto |
|---|---|---|---|---|---|
| R2-V-C1-pin (reparto A, pin) | 54,67 (52,1-58,3) | 661 | 2840 MiB | 96 °C, 101 W | control |
| R2-V-T-R21 (3080 sola, R=21 GiB fijados, WILLNEED, share 0,5, caché 5400) | 57,28 (52,2-61,4) | 332 | 5363 MiB (swap +760 MiB) | 67 °C, 18 W | +4 % sobre los dos controles, pero prefill −50 %: **no pasa a ser la mejor**; queda como alternativa |
| R2-V-C2-pin | 55,28 (53,2-57,6) | 668 | 2998 MiB | 96 °C | control |
El T1 de un brazo (16,79 ms) sobrestimó: en la tanda completa son 17,5 ms frente a 18,2. La ganancia de quitar la RX se la comen
las esperas a la CPU y las lecturas frías; el cómputo de la 3080 (~11 ms con las 40 capas) es ahora lo que más pesa.

### Bibliografía consultada (2026-12-29) y T0 de políticas de caché (tools/polsim.py)
- ik_llama.cpp (#164, wiki): los i-quants de libro de códigos son los más lentos en CPU; K-quants 2-3× más rápidos a bpw parecido;
  kernels iqk 1,2-1,6× sobre mainline en generación y 3-4× en lotes (Zen 3 AVX2). Pasado al agente de CPU.
- AdaOffload (2611.10219): espera activa en las colas de hilos de CPU; fracción de subidas adaptativa (q fijo bajo pierde hasta 49 %).
  Apex (2610.23006): reparto CPU/PCIe por capa minimizando el máximo de los dos caminos. Pasado al agente de CPU.
- MoE-CORE (2610.01950): prefetch exacto con el router de la capa siguiente sobre el estado actual (aciertos 89,05 → 92,43 %).
  SpecPrefetch (2607.24787): adaptador de bajo rango, recall@8 85,6 %; el prefetch ingenuo (expertos del token anterior) no gana.
- Con pérdida: PSR (2610.34721) y CECAR (2611.20119), enrutado sesgado hacia expertos residentes (1,25-2,3× en montajes limitados por
  copia; −0,5 puntos de media, hasta −3,3 en código). HOBBIT: réplica de baja precisión en el fallo. No aplicado: decisión del usuario.
- T0 de políticas (28 capas, 5400 MiB, segunda mitad de la traza; bench / train): LRU 78,1 / 78,2 %; admisión al 2.º fallo 76,8 / 76,0;
  SLRU 79,2 / 78,7; **Belady (oráculo) 89,5 / 89,3 %** (fallos 133 → 64 MiB/token). Las políticas sin predicción no dan nada;
  el margen de una política con predicción es como mucho la mitad de los fallos. La caché real va al 72,5 % porque los fallos
  servidos por CPU no entran en la caché.

### ROWWARP sobre la 3080 sola (binario de integración nemochonk-int, runq C A C)
| Config | c1 mediana (por prompt) | Prefill 4K | Veredicto |
|---|---|---|---|
| R2-I-T-off1 (3080 sola, R=21) | 54,87 (53,1 53,8 63,0 63,9 52,7 56,0) | 337 | control |
| R2-I-T-rw (+ GGML_CUDA_MMVQ_ROWWARP=4, _R=2) | 56,09 (54,5 54,4 63,5 67,5 53,8 57,7) | 330 | **ACEPTADO**: +2,5 %, gana a los dos controles en los 6 prompts; bit a bit idéntico |
| R2-I-T-off2 | 54,50 (51,5 54,0 61,5 62,3 49,1 55,0) | 330 | control |
En el reparto A el mismo kernel quedó en el ruido (55,2 / 54,7 / 56,0). Los controles de la 3080 sola dan aquí 54,5-54,9 frente a
57,3 de la tanda anterior: hay deriva entre tandas (otros agentes compilando y midiendo entre brazos); comparar solo dentro de la tanda.

## 2026-12-29 01:00 — Camino rápido de serve() en CPU: ACEPTADO (+8,7 %)

- Motor `nemochonk-opt` 1b877a5. `LLAMA_MOE_SERVE_FAST=1` (apagado por defecto): equipo propio de hilos con espera
  activa, un trabajo por llamada sin OpenMP, cadena elemental solo en las filas de expertos. Bit a bit idéntico
  (check.sh 4×320 iguales, |Δlogprob| = 0; memcmp de 8192 llamadas sin diferencias).
- Perfil previo: 55-75 µs fijos por llamada + 85-105 µs por experto, ~19 llamadas por token. El coste fijo era la
  cadena relu_clamp (7 nodos con barrera OpenMP, tanhf sobre filas vacías). Microbench: 4,5-5 GB/s por núcleo,
  35 GB/s a 10 hilos; el cuello es cómputo, no RAM (datos en caché: +2-5 %). 12 hilos el óptimo, SMT empeora.
- T2 (reparto A, runq C A B C A): control R2-F-rowwarp-pin 57,22 / 56,73; R2-C-fast-cs65-pin 62,18 / 61,83;
  solo share 0,65 sin FAST 57,77. Prefill 4K sin cambio (681-686). MemAvailable mín. 1,9 GiB.
- Rechazados (ruido): SHARE_ROUND, FAST_THREADS 8/12, afinidad por núcleo físico, SERVE_THREADS=12.
- No hecho: kernels AVX2 estilo ik_llama.cpp (estimado −0,3 a −0,5 ms), reparto adaptativo por capa (−0,2 a −0,4).
- Nueva mejor config del reparto A: `configs/R2-C-fast-cs65-pin.json` (62,0 tok/s).

## 2026-12-29 01:45 — RX como segundo fondo de expertos (sobre 3080 sola): PROMETE, pendiente de repetir

- Motor `nemochonk-rx` (commit rx-0001). `LLAMA_MOE_RX_LIST=traces/rx-cold-6144.txt`: 6 GiB de los expertos fríos más
  usados residen en la RX, que calcula esos fallos en vez de la CPU.
- Suelo del salto medido: Vulkan directo 43-61 µs; camino ggml asíncrono 77 µs (K=1) a 103 µs (K=3); cómputo
  ~12 µs por experto. Equilibrio en ~250 µs. La API síncrona (258-300 µs) y la lectura por BAR (306 µs) no valen.
- T0 (tools/rxsim.py): frío estático 6 GiB N=1 predice +1,9 ms/token; LRU dinámica +2,15 (no implementada).
  Variantes exclusivas (RX con los más calientes) pierden.
- T1: A 17,08-17,32 ms/token frente a C 18,03-20,87 (C muy variable por la página caché).
- T2: R3-RX-C1 53,95 / R3-RX-A6 59,75 / R3-RX-C2 54,31 tok/s. OJO: dispersión por muestra 47-63 en los tres
  brazos (los máximos de los controles superan a los del candidato); la mediana gana pero hay que repetir en
  máquina tranquila. Prefill igual (runq 327-334; pp.sh 182-184). Greedy equivalente (solo empates).
- RX a 94 °C y 97 W (espera activa). Sin ROWWARP ni SERVE_FAST: falta la combinación.

## 2026-12-29 02:10 — Enrutado sesgado hacia la caché (CON PÉRDIDA, apagado por defecto)

- Motor `nemochonk-route` (route-0001). `LLAMA_ROUTE_BIAS=A` (bono a la puntuación de selección de los expertos
  residentes, estilo PSR), `LLAMA_ROUTE_TAU=T` (corte por rango, estilo CECAR), `LLAMA_ROUTE_KNOBS`. Apagado: bit a
  bit idéntico (check.sh, dos veces).
- T0 (tools/routesim.py, bucle cerrado): 3080 sola exacto 78,3 % / 132 MiB por token; λ0,1 88,4 % / 71; λ0,2
  91,9 % / 50. Reparto A: 69,4 % / 129 → λ0,1 79,4 % / 87.
- Calidad (llama-perplexity --kl-divergence, ubatch 4, 17×1024 tokens; ruido del motor entre historias de caché:
  PPL +0,10 %, KL 0,0026, top-1 98,4 %): bias 0,0268 PPL +0,20 % KL 0,0088 top-1 96,9 %; bias 0,0537 +0,81 %
  0,0143 96,3 %; τ6 +1,10 % 0,0263 94,9 %; bias 0,1073 +1,67 % 0,0288 94,8 %. Tareas 21/22 + 4/4 en todos (no
  discrimina).
- T2 (3080 sola, runq C A C): apagado 56,83 / bias 0,0537 65,97 / apagado 56,98 tok/s (+16 %). Prefill igual.
- Reparto A: sin ganancia en muro (17,96 / 17,72 apagado vs 18,16 ms).
- Sin verificar: velocidad de bias 0,0268 y τ8 por la vía ligera; T3; tareas que discriminen.
- Veredicto: opción con pérdida etiquetada, NO entra en la mejor config sin pérdida. Queda disponible como modo.

## 2026-12-29 02:35 — Inserción en segundo plano de los fallos de CPU: RECHAZADA en T0

- tools/bgsim.py reproduce la política real (ClassLRU con CRF, presupuesto por grupo, share con acarreo, lista host).
  Contraste con el servidor: 67,3 % / 138 MiB por token simulado frente a 63-69 % / 128-151 real.
- Insertar en diferido los fallos de CPU: reparto A s0,65 −6,7 % de fallos con 40 MiB/token de DMA extra, −10,6 % sin
  límite (80 MiB/token de DMA); 3080 sola −4,5 a −7,3 %. Estimado 0,1-0,2 ms/token: dentro del ruido. SLRU/LRU ±1 punto.
- El "78 %" de polsim era otra configuración (LRU global sin lista host ni share).
- HALLAZGO: en la 3080 sola la brecha es la cola fría: los expertos de cold-R21000.txt cuestan 84 MiB/token en bench
  y solo 27 en train. La lista está sobreajustada a train. Palanca: lista con trazas más amplias, o fondo RX.

## 2026-12-29 02:45 — T2 del binario integrado (nemochonk-int 90ef859), modelo actual

- 3080 sola + ROWWARP + SERVE_FAST, share 0,5 (R4-M3-S0): 58,81 / 57,80. Con fondo RX 6 GiB (R4-M3-S1): 62,45 /
  62,37 / 63,25 → fondo RX ACEPTADO (+7 %, C A C A, gana en 5 de 6 prompts en cada repetición). Prefill 330-334.
- Share con RX: 0,65 → 59,3; 0,35 → 60,8; 0,5 el óptimo.
- Reparto A integrado (R4-M3-A): 62,08 / 61,96; binario nemo (R2-C-fast-cs65-pin): 62,37. Prefill 667-670 (la primera
  corrida de la sesión dio 519: artefacto de arranque, no del binario).
- Hecho con la descarga de IQ2_S en marcha (script que vacía su página caché cada 20 s): el control repite 62,0 →
  sin interferencia. La descarga fue a 5 MiB/s durante las medidas.
- Mejor sin pérdida: empate 3080 sola + RX (62,4-63,3; prefill 333) y reparto A (62,0-62,4; prefill 668).

## 2026-12-29 04:45 — Reordenar el grafo: rutas MoE antes del bloque de atención (LLAMA_NEMO_MOE_FIRST=2): ACEPTADO

- Motor `nemochonk-gpu` 08cddd6, fusionado en nemochonk-int. Solo grafos de 1 token. Bit a bit idéntico (check.sh).
- Perfil de R4-M3-S1 (16,14 ms): cómputo 3080 9,60 (2104 lanzamientos; elementales 2,00, expertos 1,95, proyecciones
  de atención/SSM 1,90, compartido 0,72, cabeza 0,60 = ya al ancho de banda, FFN densa 0,48, attn_output 0,45, caché
  0,43, hc 0,36); espera a la CPU 3,73; espera a subidas 1,63; host ~1,18. La CPU trabaja 7,2 ms/token.
- Las rutas de expertos solo leen la salida de la capa anterior: se adelantan enrutado + llamada al host + expertos
  en caché, y el bloque de atención/SSM se calcula mientras la CPU resuelve los fallos.
- T1 en caliente (un servidor, knob): 15,5 → 13,0-13,3 ms (call-wait 3,3 → 1,5; fill-wait 1,55 → 0,9).
- T2 (C A C): R4-M3-S1 61,3 / R5-G-MF2 66,87 / R4-M3-S1 57,7; gana en los 6 prompts. Prefill igual (332).
- Rechazados: MOE_FIRST=1, ROWWARP_PASSES=4, share 0,65 / 0,35 encima de MF2.
- Queda (muro ~13,0): expertos en GPU 1,95 vs ~0,7 de techo; proyecciones 1,90 vs ~1,3; esperas ~2,4.

## 2026-12-29 — INCIDENTE: OOM global, cayó la sesión de escritorio del usuario

- 02:54-03:58: 7 episodios de OOM del kernel causados por servidores del agente de prefill (worktree nemo-pf2,
  21,5 GiB anónimos fijados + búferes de prefill). El kernel mató quickshell, pipewire, gnome-keyring y otros: la
  sesión de Hyprland cayó al greeter. memwatch abortó a 419 MiB libres pero el proceso quedó 9 min sin liberar.
- Remedio: start.sh lanza el servidor en un cgroup propio (systemd-run --user --scope, MemoryMax 28G,
  MemorySwapMax 2G) con oom_score_adj 1000: si se pasa, muere solo el servidor. Agente avisado y con reglas nuevas.

## 2026-12-29 05:20 — T2 de MOE_FIRST=2 integrado y A/B del modelo IQ2_S (GSQ-RCO, 34,05 GB)

Binario nemochonk-int con MOE_FIRST. R4 = sin MF2, R5 = con MF2. M3 = IQ3_XXS (actual), M2 = IQ2_S.
S1 = 3080 sola + fondo RX; S0 = sin RX; A = reparto A.

| Config | tok/s (orden de la sesión) | Prefill 4K (runq) |
|---|---|---|
| R4-M3-S1 | 61,11 / 63,01 | 332 |
| R5-M3-S1 | 66,81 / 66,97 / 66,86 | 312 / 280 / 334 |
| R4-M3-A | 60,86 | (165, sesión perturbada) |
| R5-M3-A | 64,34 / 65,37 | (143) / 685 |
| R5-M2-S1 | 77,86 / 78,06 / 78,80 | 436 / 434 / 211 |
| R5-M2-S0 | 77,72 | 265 |
| R5-M2-A | 66,52 | 683 |

- MF2 confirmado: +6-9 % en 3080 sola (C A C A), +5 % en reparto A.
- IQ2_S en 3080 sola: 78 tok/s frente a 66,9 (+17 %), intercalado M2 / M3 / M2. El fondo RX casi no aporta con
  IQ2_S (77,7 sin él): con R=21 GiB fijados la cola fría usada es mínima (expertos 27,9 GiB frente a 30,5).
  En reparto A solo +2 %.
- El prefill de runq sale errático en esta sesión (143-685 en A, 211-436 en M2-S1): hubo otros trabajos entre
  corridas. Repetir en limpio antes de concluir nada de prefill.
- Listas de IQ2_S: tools/quantlists.py (reusa las trazas de IQ3_XXS con los tamaños de IQ2_S).
- Prefill con la RX (`LLAMA_PREFILL_RX=1`, rama nemochonk-pf2 3735a1e, agente): 3080 sola 183 → 400 tok/s con
  pp.py (C 183/183, A 399-402), sin T2 ni check.sh todavía. Cuello del prefill = cola fría leída del NVMe.

## 2026-12-29 05:50 — Calidad de IQ2_S frente a IQ3_XXS (medida propia) y DECISIÓN

- llama-perplexity --kl-divergence, base = IQ3_XXS exacto, corpus de la pista de enrutado (parte generada por el
  propio IQ3_XXS: lo favorece): PPL +4,2 %, KL media 0,086 (mediana 0,0115, p99 1,17), mismo top-1 91,0 %.
  Referencias: ruido del motor +0,10 % / 0,0026 / 98,4 %; enrutado sesgado 0,0537: +0,8 % / 0,0143 / 96,3 %.
- Texto neutro (26 × 1024 tokens: documentación, C++, texto técnico en español; ninguno generado por el modelo):
  PPL IQ3_XXS 4,0755, IQ2_S 4,1339 → +1,43 %. Cuadra con la ficha de ISTA (media de tareas 85,69 → 84,77; DeepSWE
  69,0 → 68,1).
- DECISIÓN (delegada por el usuario): IQ2_S pasa a ser el modelo del perfil de velocidad (+17 % en 3080 sola: 78
  frente a 67 tok/s) como cambio CON PÉRDIDA etiquetado: −0,9 puntos de tareas publicado, +1,4 % de PPL medido.
  IQ3_XXS se conserva como perfil de calidad (mismo motor, mismos interruptores, `NEMO_QUANT`).

## 2026-12-29 06:00 — IQ2_S, tanda limpia (binario nemochonk-int con prefill RX): NUEVA MEJOR CONFIG

| Config (IQ2_S, 3080 sola, MF2 + ROWWARP + SERVE_FAST, R=21 GiB) | tok/s | Prefill 4K | MemAvail mín. |
|---|---|---|---|
| R6-M2-S0 (sin RX) | 77,66 / 78,15 | 283 / 254 | 5,8 / 4,0 GiB |
| R6-M2-S0-R23 (23 GiB fijados) | 78,65 | 243 | 3,7 GiB |
| R6-M2-S1 (fondo RX) | 81,94 | 261 | 5,8 GiB |
| **R6-M2-S1-PF (fondo RX + LLAMA_PREFILL_RX=1)** | **83,62 / 82,09** | **514 / 517** | 5,7-5,8 GiB |

- Orden de la sesión: S0, PF, R23, S0, PF, S1 → PF gana a los dos S0 vecinos en decodificación (+6 %) y dobla el
  prefill. Fijar 23 GiB no aporta. El fondo RX sí aporta con IQ2_S (+5 %), al contrario de lo que dio la sesión
  anterior con el binario previo (77,9-78,8).
- check.sh (IQ2_S): S1 contra sí mismo |Δlogprob| máx. 0,11, media 0,011-0,016; S1 contra PF máx. 0,10-0,27, media
  0,015-0,037; divergen en empates. PREFILL_RX NO es bit a bit (la RX calcula esas filas con kernels Vulkan): algo por
  encima del ruido, equivalente a efectos prácticos. Etiquetado como "numéricamente distinto".
- Mejor config: `configs/R6-M2-S1-PF.json` → best-config.json.

## 2026-12-29 06:06 — Enrutado sesgado encima de la mejor config (IQ2_S + RX + MF2): RECHAZADO

- R6-M2-S1-PF 80,94 / bias 0,0268 79,21 / bias 0,0537 79,72 / R6-M2-S1-PF 79,50. Sin ganancia: con MF2, el fondo RX
  y la cola fría casi vacía, los fallos ya no están en el camino crítico. Se queda apagado; no vale la pérdida.

## 2026-12-29 06:50 — Kernels mmvq IQ de expertos (rama nemochonk-k, sin fusionar): RECHAZADO

- Microbench (10 expertos por llamada): Q8_0 y Q4_0 llegan al ancho de banda (655 / 610 GB/s); los IQ tardan por
  fila, no por byte (~2,7 µs por experto en cualquier tipo, 270-390 GB/s). Quitando toda la decodificación (prueba
  con resultado erróneo a propósito) solo baja de 33-38 a 28 µs: decodificar mejor da como mucho 0,2 ms/token.
- Variantes: STAGE (filas a memoria compartida) igual o peor; TAB (tabla grid en memoria compartida) −12-15 % en
  down IQ3, nada en IQ2 ni en up; TAB_SIGN y TAB_PF nada. T1 en servidor (IQ2_S, knob en caliente): 11,55-11,77
  frente a 11,41-11,77 ms → ruido.
- Queda en piezas de 0,1-0,3 ms: fundir RELU+SQR con la cuantización de entrada del down (~0,1), menos llamadas
  por capa (~0,3 de techo por los ~3 µs fijos × 112 llamadas).
- Segunda oleada de OOM (06:15-06:39, 4 episodios, agente de prefill con -ub 1024): la valla funcionó (murió solo
  llama-server) pero son OOM globales: memoria fuera del cgroup (probable GTT de la RX). memwatch endurecido:
  umbral 2000 MiB, muestreo 0,25 s, kill -9 por debajo de 900 MiB.

## 2026-12-29 07:40 — Prefill ronda 2 (rama nemochonk-pf3, fusionada) y PUERTAS T3: NUEVA MEJOR CONFIG R7-BEST

- CAUSA REAL de los OOM globales: al abortar (casi siempre por falta de VRAM en la 3080), ggml lanza gdb para la
  traza y gdb sobre un proceso con 21 GiB fijados come ~5 GiB de RAM en segundos. start.sh exporta ahora
  `GGML_NO_BACKTRACE=1`; desde entonces ningún aborto baja de 5,7 GiB libres. No había desbordamiento a GTT.
  memwatch ya no llama a stop.sh (podía borrar el srv.pid del servidor siguiente): para por su propio PID.
- R6-M2-S1-PF (caché 5400) era FRÁGIL de VRAM: 9891 de 10240 MiB tras un prefill; moría con 1K → 4K o con dos 4K
  seguidos. Sustituida.
- `-ub 1024` + `--moe-cache-mib 5000` + `LLAMA_PREFILL_RX=1024` + `LLAMA_PREFILL_RX_DEFER=1` (la 3080 espera a la RX
  justo antes de sumar sus filas en vez de bloquear la copia). T2 (C A C): prefill_4096 498 / 574 / 500;
  decodificación 78,5 / 77,4 / 78,2 (−1,2 %). pp.py 4K: 516-522 → 634-670. check.sh: equivalente (máx. 0,05-0,24
  frente a 0,04-0,13 de ruido). ub 1024 con caché 5400: descartada (OOM de VRAM).
- Presupuesto por ubatch de 1024 (1,5-1,6 s): copias y esperas 1,04-1,10 s, cómputo 3080 0,45 s. La RX tarda 36 ms
  por capa: techo ~1000 tok/s mientras no se acelere.
- PUERTAS T3 (tools/gate.sh R7-BEST, binario nemochonk-int): agujas al 50 % y al 97 % ENCONTRADAS en documentos
  de 1K, 4K, 4K, 8K y 15,3K tokens (contexto 16384 lleno); prefill 678-688 tok/s de 4K a 15K (289 a 1K); sesión de
  10 × 512 tokens sin deriva (78,9 → 80,8); VRAM 3080 máx. 9783 MiB, RX 6481 MiB sin GTT, MemAvailable mín. 5,75 GiB;
  RX a 96 °C, 3080 a 86 °C. Tras un prefill grande la decodificación arranca a 49-65 tok/s y se recupera.
- Nota: el modelo razona aunque el servidor lleve `--reasoning off` (la respuesta sale tras ~100 tokens de
  reasoning_content); las cifras de decodificación incluyen esos tokens.
- Mejor config: `configs/R7-BEST.json` → best-config.json.

## 2026-12-29 09:05 — Especulación sin modelo (n-gramas): RECHAZADA (rama nemochonk-spec, sin fusionar)

- Coste de verificar k tokens en una pasada (aceptación sintética del 100 %, R7-BEST): t(1) 10,8 ms; t(2) 15,0;
  t(3) 16,8; t(4) 19,9; t(6) 25,1; t(8) 29,0 ms (3,6 ms/token). El salto de 1 a 2 (+4,2 ms) es perder MOE_FIRST y
  SERVE_FAST, que solo actúan con 1 token.
- La especulación de serie guarda un checkpoint completo del estado recurrente antes de cada verificación (~5,9 ms).
  `LLAMA_SPEC_NGRAM_RS=1` (spec-0001, apagado) usa instantáneas del estado recurrente: k=2 89 → 123 tok/s, k=4 141 →
  172-180 al 100 %. Con k=8 empeora (208 → 120): la reproducción GDN de 8 tokens pendientes dobla el coste; causa
  sin averiguar.
- Aceptación real (greedy; control 78,5 en panel de ediciones, 76,7 en runq): mejor modo (n=3, m=3, RS) 78,3 en
  ediciones (aceptación 63 %) y 66,8 en runq (24 %). El resto pierde un 7-24 %. Un borrador rechazado de 3 tokens
  cuesta ~20 ms en vez de 11,5 y en texto nuevo solo se acepta el 20-25 %. Sin T2: cayó en el filtro de paneles.
- No barridos: ngram-map-k, ngram-mod, ngram-cache (borradores de 48-64 tokens, ruta de más de 8, más cara).
- Hallazgo: dos sesiones de control sin especulación no dan la misma salida greedy (0 de 6 en runq). La igualdad
  greedy solo vale dentro de una misma sesión (check.sh), no entre sesiones.
- Para retomarla haría falta: MOE_FIRST y SERVE_FAST con lotes de 2 a 8, arreglar la reproducción GDN, y dejar de
  proponer cuando la aceptación es baja. La MTP: t(4)/t(1) = 1,84 acompaña, pero pide VRAM que sale de la caché.
- ERROR DEL ARNÉS corregido: `tools/warm.py` y `tools/check.sh` pasaban a pcache.py el fichero IQ3_XXS aunque se
  sirviera IQ2_S: en cada arranque se leían ~31 GiB del fichero equivocado a la caché de páginas (arranque más
  lento y posible desalojo de páginas no fijadas del modelo servido). Ahora usan `NEMO_QUANT` de la config. Las
  medidas de IQ2_S anteriores a esta entrada llevan ese lastre: repetir el control antes de comparar.
- Control repetido tras el arreglo (R7-BEST ×2, binario nemochonk-int, 09:10): decodificación 76,3 / 76,1 tok/s,
  prefill_4096 582 / 567, arranque 32 s. Igual que antes dentro del ruido (77,4 y 574): el fichero equivocado no
  lastraba las cifras de régimen. La RX llegó a 98 °C de unión (el corte térmico del arnés está en 100 °C).

## 2026-12-29 10:20 — Ronda 8: arranque frío tras prefill RECHAZADO; RX matriz-matriz en prefill ACEPTADO: R8-BEST

- Decodificación tras el prefill (tools/coldd.sh, coldd.py): frío 15-21 ms/token en los primeros 64 tokens frente a
  12-13 templado. La caché explica ≤1,5 ms/token durante ~100 tokens (aciertos 52-57 % frente a 57-64 %); la primera
  ventana tras el prefill acierta como en régimen. Sembrar la caché ahorraría 0,1-0,15 s por petición: NO implementado.
- Sin resolver: algunos servidores (4 de ~12) decodifican a 17-75 ms/token durante minutos con aciertos normales,
  casi siempre tras prefill + 20 s de inactividad; no reproducible de forma fiable. Leer pp_dpm_sclk de la RX
  durante una medida la contamina (12 → 20 ms/token).
- `LLAMA_PREFILL_RX_MM=1` + `LLAMA_PREFILL_RX_CHUNK=4096` (warm-0001, fusionado en nemochonk-int): cada fila va a la
  RX como un token con un experto, y ggml-vulkan usa el kernel matriz-matriz en vez de un matriz-vector por fila:
  36 → 16,4 ms por capa. Solo gana con el trozo grande (con 256, nada). `LLAMA_PREFILL_RX_SORT`: rechazado.
- T2 del agente (binario warm, C A C): prefill_4096 565 / 716 / 569; decodificación 77,1 / 78,1 / 75,9.
- T2 mío (binario int, R7-BEST / R8-BEST / R7-BEST): prefill_4096 574 / 681 / 575; decodificación 77,0 / 78,0 / 74,3.
- Calidad: check.sh se desvía del control ~3 veces el ruido (máx. |Δlogprob| 0,10-0,28 frente a 0,02-0,08), en
  casi-empates. PPL en texto neutro (IQ2_S, -c 1024 -ub 1024): sin RX 4,1349; RX 4,1371; RX_MM 4,1383 (±0,088).
  +0,03 % frente a R7: aceptado.
- Puertas T3 (tools/gate.sh R8-BEST 10, binario int): GATE_OK; agujas halladas a 1K, 4K, 4K, 8K y 15,3K; prefill
  291 / 960 / 1046 / 1094 / 1087 tok/s; sesión 10 × 512 de 81,5 a 84,3; VRAM 3080 máx. 9783 MiB, RX 6571 MiB,
  GTT 60 MiB, RX 93 °C; MemAvailable mín. 5576 MiB.
- Mejor config: `configs/R8-BEST.json` → best-config.json.
- Siguientes (agentes en marcha): servidores lentos intermitentes; camino crítico del prefill tras RX_MM.

## 2026-12-29 12:10 — Servidores lentos intermitentes: CAUSA HALLADA; `LLAMA_MOE_WILLNEED_SKIP_RX=1` (candidata R9-SKIPRX)

- Causa: el bucle de `LLAMA_MOE_COLD_WILLNEED` en serve() hacía mincore + madvise(WILLNEED) también de los expertos
  que calcula la RX desde su copia en VRAM. Sus páginas de fichero no se tocan nunca, el kernel las desaloja, y cada
  fallo relee ~2 MiB del NVMe (madvise síncrono, ~0,6 ms) que desalojan los expertos fríos de la CPU: vaivén de la
  caché de páginas de hasta 1,2 GB/s y decodificación a 20-90 ms/token. Depende de la caché de páginas libre
  (~6,8 GiB), por eso era intermitente (4 de 6 servidores con prefill grande + pausa repetidos).
- Arreglo (slow-0001, fusionado en nemochonk-int, apagado por defecto): saltar esos expertos. C A C del agente
  (12 decodificaciones tras prefills de 4K/15K): 21,6-28,3 / 10,9-12,0 / 12,3-19,5 ms/token; disco 702 / 8 / 173 MiB/s.
- T2 mío (R8-BEST / R9-SKIPRX / R8-BEST, binario int): decodificación 79,95 / 87,63 / 79,3 tok/s (+10 %, y las seis
  muestras entre 85,5 y 88,7); TTFT 197 / 166 / 203 ms. PERO prefill_4096 de runq 742 / 643 / 748 (−13 %).
- Puertas T3 (tools/gate.sh R9-SKIPRX 10): GATE_OK; prefill 481 / 1051 / 1066 / 1102 / 1107 (igual o mejor que R8);
  decodificación tras prefill 74-88 tok/s; sesión 10 × 512: 90,9 → 90,7 tok/s; VRAM 3080 máx. 9783 MiB; RX 86 °C;
  MemAvailable mín. 5651 MiB.
- Sin resolver: la bajada de prefill en runq (2785 tokens = 1024 + 1024 + 737). Hipótesis SIN comprobar: el último
  ubatch queda por debajo del umbral `LLAMA_PREFILL_RX=1024`, la 3080 sube entonces también los expertos de la RX
  desde páginas de fichero que ahora ya no están en caché. Probar `LLAMA_PREFILL_RX=256/512`
  (configs/R9-SKIPRX-P256.json, R9-SKIPRX-P512.json, creadas y sin medir). check.sh no pasado (el cambio no toca
  el cálculo). best-config.json sigue en R8-BEST hasta aclarar el prefill.
- PAUSA: el usuario reinicia para revisar la RAM en la BIOS.

## 2026-12-29 12:25 — Prefill 4 (rama nemochonk-pf4, SIN fusionar, cerrado a medias por la pausa)

- Presupuesto por ubatch de 1024 en régimen (R8-BEST): muro 1,06-1,13 s = ~38-40 ms por capa MoE. Subida PCIe a la
  3080 ~21 ms/capa (55 %; ~11,9 GiB fijada + 0,53 no fijada + 3,9 GiB de copias desde la caché, ~21 GB/s); cómputo
  de la 3080 ~16,5 ms/capa; RX 16-18 ms en paralelo, la 3080 solo la espera 0,3-0,9 ms/capa: YA NO es crítica.
  Subida y cómputo van en serie en el mismo stream. Techo si se solapan: ~0,6 s por ubatch, ~1700 tok/s; exige
  búferes compactos de expertos (~522 MiB por tensor no caben con 9783 de 10240 MiB).
- `LLAMA_PREFILL_CPU=R` (pf4-0001, apagado): la CPU calcula los expertos con ≤R filas que no están en RX ni caché.
  T1 de una sola corrida (pp.py 4K, 2.ª pasada; control 800 tok/s): R=4 927; R=8 842 (8 hilos) / 889 (12 hilos);
  R=16 721 (la CPU no llega). SIN VALIDAR: sin C A C, sin runq, sin check.sh (cambia la numérica), sin gate.
- Siguiente: C A C de R=4 y R=6 con 12 hilos tras fusionar nemochonk-int (WILLNEED_SKIP_RX); coste de las ~5000
  copias de ceros por ubatch; búferes compactos para solapar subida y cómputo.

## 2026-12-29 12:10 — Cambios de hardware y BIOS (hechos por el usuario): CAMBIA LA REFERENCIA

- Limpieza interior del PC y recolocación de ventiladores para dar flujo a la RX. Control tras la limpieza y antes
  de tocar la BIOS (R8-BEST, 11:51): 81,59 tok/s, prefill_4096 751, TTFT 155 ms.
- BIOS (MSI B550 Tomahawk, E7C91AMS.A81 de 07/2021): RAM sin cambios: A-XMP 1, 2 × 16 GB Corsair CMK32GX4M2D3600C18,
  3600 MHz 18-22-22-42, 1,36 V, tRFC 991 (550 ns), Gear Down activado, subtiempos en Auto. No estaba rebajada.
- Activado: CSM desactivado (UEFI puro), Above 4G y Re-Size BAR (BAR de la 3080 256 MiB → 16 GiB; RX 256 MiB → 8 GiB).
- Activado: PBO Advanced, Curve Optimizer todos los núcleos, negativo, magnitud 10; límites PBO en Auto. Si aparecen
  reinicios o errores de cálculo, bajar la magnitud.
- Los dos cambios se miden juntos (decisión del usuario). Controles válidos: los posteriores a esta entrada.

## 2026-12-29 12:35 — Referencia con la máquina nueva; R9-SKIPRX pasa a MEJOR CONFIG; umbral PREFILL_RX rechazado

- Tanda (ReBAR + Curve Optimizer −10): R8-BEST 80,17 / R9-SKIPRX-P256 70,24 / R9-SKIPRX-P512 84,88 / R9-SKIPRX 84,78
  / R8-BEST 80,70 tok/s. prefill_4096: 961 / 257 / 634 / 727 / 759. TTFT 172 / 138 / 146 / 142 / 149 ms.
- R9-SKIPRX frente a sus controles: decodificación +5 % aquí (+10 % en la tanda de las 10:40), muestras mucho más
  regulares. Con las puertas T3 ya pasadas (10:50) → best-config.json = R9-SKIPRX.
- Umbral `LLAMA_PREFILL_RX` 256 y 512: RECHAZADO (prefill 257 y 634; con 256 también cae la decodificación y la RX
  usa 412-549 MiB de GTT). La hipótesis del último ubatch era falsa.
- prefill_4096 de runq es ruidoso: el mismo R8-BEST da 961 y 759 en la misma tanda. La "bajada" de R9 (727 frente a
  742-748) no es distinguible; en gate R9 dio 1051-1107 frente a 960-1094 de R8.
- Efecto de BIOS/limpieza: decodificación de R8-BEST 79,3-80,0 (antes) → 81,6 (limpieza) → 80,2-80,7 (ReBAR + CO):
  sin cambio apreciable. La carga de la RX al arrancar sigue en 15,8 s (ReBAR no la acelera). CPU 74-79 °C (antes
  83-84); RX 92-96 °C (antes 94-98).

## 2026-12-29 13:20 — Ronda DEC: perfil del token y `-bs` ACEPTADO → MEJOR CONFIG R10-DEC-BS

- Perfil (R9-SKIPRX, IQ2_S): muro 11,4-12,1 ms/token; tramo de la 3080 10,8-10,9 (espera CPU 0,19-0,30, espera
  subidas 0,85-0,93, cómputo ~9,7); host de decode() 0,6-0,7; salida (muestreo y servidor) 0,38-0,43.
  2085 lanzamientos de kernel por token.
- Cómputo por partida (ms/token): proyecciones atención/SSM y FFN densa 3,04; expertos 2,54; 1344 kernels
  diminutos 2,06 (1,53 µs cada uno); compartido 0,77; cabeza 0,60; latent 0,32; router 0,32; núcleo SSM y
  atención 0,36. Holgura de todos los matvec densos frente al ancho de banda pleno: 2,2 ms, muy repartida
  (0,45 en q/k/v/gate del SSM, 0,22 compartido, 0,17 attn_output).
- `-bs` (`--backend-sampling`, de serie): T1 en un servidor 11,62-11,66 → 11,25-11,37 ms; texto greedy idéntico en
  6 pares. T2 C A C A C (binario int): 84,31 / 86,19 / 85,91 / 89,54 / 85,40 tok/s (+3,2 %); prefill sin cambio.
  gate R10-DEC-BS: GATE_OK, prefill 341 / 971 / 1030 / 1052 / 1051, sesión 88,3 → 87,9, VRAM 9757 MiB, RX 97 °C.
  Sin verificar: temperatura > 0 (la cadena reparte entre GPU y CPU); con gramática o n_probs se desactiva solo.
- RECHAZADOS: `GGML_CUDA_MMVQ_ROWWARP_PASSES=4` (peor), `GGML_CUDA_MMVQ_SMALLK_IQ3=1` (ruido).
- Queda con techo real en decodificación: un kernel propio por capa SSM que sustituya ~15 lanzamientos diminutos
  en 32 capas (~0,4-0,5 ms, trabajo grande, riesgo para la igualdad bit a bit). El resto son piezas de ≤0,15 ms.
- Incidencia: un servidor con KEEP=1 esperando el lock se bloqueó con coldd.sh de otro agente (esperaba el puerto
  8089). Regla: un servidor solo dentro del lock.

## 2026-12-29 14:40 — Fusión de la decodificación SSM (ssm-0001, fusionada en nemochonk-int) ACEPTADA → R11-SSMF

- Cadena diminuta por capa SSM: ~14 lanzamientos (2 CONCAT, 2 L2, 3 PAD, SOFTPLUS+MUL, SIGMOID, CONT, SILU+MUL,
  RMS_NORM, MUL): 448 por token, ~0,65 ms netos. `GGML_CUDA_SSM_FUSE` por bits: 1 = prólogo dentro del kernel GDN
  (−7 lanzamientos por capa, modo hh_r), 2 = kernel de cola (4 → 1). Solo con 1 token, F32, sin replay.
- T1 en un servidor: mando 0 11,30-11,37 ms; mando 1 11,01-11,17; mando 3 10,91-11,07. 56 respuestas greedy idénticas.
- T2 del agente (binario ssm, C A C A C): 86,11 / 91,15 / 86,41 / 89,62 / 89,31.
- T2 mío (binario int): 87,48 / 91,34 / 86,70 / 90,82 / 86,70 tok/s (+4,6 %); prefill sin cambio (703-792, ruidoso).
- gate R11-SSMF (binario ssm): GATE_OK; prefill 380 / 911 / 1023 / 1060 / 1062; sesión 85,6-94,6; VRAM 9757 MiB.
- Sin fundir: 2 CONCAT por capa (~0,06 ms) y la cadena de hc/normas por bloque (existe `GGML_CUDA_FUSE_HC`,
  rechazado antes). La operación nueva no tiene camino en CPU (solo vale con las capas SSM en CUDA).
- La RX tocó 99 °C de unión en una pasada (corte del arnés a 100 °C).

## 2026-12-29 15:10 — Ideas externas: Atomic-Chat / atomic-engine y borrador DFlash2 (estudio en papel): NO SE PORTA

- Atomic-Chat es una app (fork de Jan); su motor atomic-engine (fork de PolyStrata) tiene ruta CUDA para NemoChonk
  Nano. Cifras suyas (IQ2_M, sin borrador): 3090 24 GB 87 tok/s y prefill 1295; 4090 107 / 2742; 3070 8 GB 30,6 / 645.
  Nosotros: 91 / ~1000 con 10 + 8 GB. Su ruta no usa grafos CUDA.
- DFlash2 (TensorFold/NemoChonk-Nano-95B-A7B-DFlash2, 1,84 GB BF16, ~443 MB en Q4_0): 5 capas tipo Qwen3 que leen
  tomas tras los bloques 0/10/19/29/39 y proponen por difusión; en su código CUDA, máx. 4 propuestas por ronda.
  Publican tokens por ronda: prosa 2,0; razonamiento 2,63; código 2,98; herramientas 3,66; media 2,57. Para Nano en
  CUDA no lo midieron; sus notas dicen que ninguna tarjeta ha demostrado que gane siempre.
- Modelo de coste con nuestros t(k) (estimación): para +10 % hacen falta 2,7-2,8 tokens por ronda con 4 propuestas
  (aceptación ~0,75 por puesto). Con sus cifras: +5-7 % en mezcla y pérdida en prosa, antes del efecto de IQ2_S.
  Portarlo: 1500-2500 líneas, riesgo alto. RECHAZADO sin medir; si se retoma, primero medir la aceptación fuera de
  línea (descarga de 1,84 GB) y abaratar t(2) (MOE_FIRST y SERVE_FAST solo actúan con 1 token: +4,2 ms).
- Idea pendiente de valorar: teselas INT8 con núcleos tensoriales para IQ2_S en el prefill de la 3080
  (atomic-engine/engine/src/poly/nemochonk_iq2s.cuh). Admisión por frecuencia en la caché: ya simulada (polsim).
- Módulo gpu-unlock (10:30): irrelevante para kernels de enteros; riesgo con dos GPU. No instalado.

## 2026-12-29 15:40 — Prefill con CPU (pf4, fusionado en nemochonk-int d38d093) ACEPTADO → MEJOR CONFIG R12-PFCPU

- `LLAMA_PREFILL_CPU=6` + `LLAMA_PREFILL_CPU_THREADS=12`: la CPU calcula en el prefill los expertos con ≤6 filas que
  no están en la RX ni en la caché (en vez de subirlos por PCIe). `LLAMA_PREFILL_NOZERO=1`: sin copias de ceros a las
  ranuras de la RX/CPU; host_add sustituye las filas. En fallo de la espera o ticket 0 las filas quedan a cero
  (probado forzando el fallo con `GGML_CUDA_HOST_ADD_FAIL`: 0 valores no finitos, servidor vivo).
- T1 del agente (binario pf4 sobre R8-BEST, mediana de 4 prompts de 4K y 2 de 15K): control 808-817 / 851-863;
  R=4 838 / 905; R=6 853-861 / 900-917; R=8 851 / 910; R=6 + NOZERO 873-877 / 920-926 (+7-8 %).
- check.sh: control frente a R6/NZ máx. |Δlogprob| 0,187 frente a 0,131 de ruido dentro de sesión; R6 y NZ idénticos
  bit a bit. PPL texto neutro (binario int): RX_MM 4,1382; con CPU6 + NOZERO 4,1323 (±0,088). Sin daño.
- T2 mío (binario int, R11-SSMF / R12-PFCPU / R11-SSMF / R12-PFCPU): decodificación 90,53 / 91,50 / 88,32 / 89,42;
  prefill_4096 709 / 782 / 923 / 928.
- Puertas, misma sesión y binario: R11-SSMF prefill 1059 / 1074 / 1059 / 1052, sesión 91,1 → 91,0;
  R12-PFCPU 1100 / 1119 / 1101 / 1088 (+3,5 %), sesión 90,1 → 91,0. Ambas GATE_OK, VRAM 3080 máx. 9757 MiB.
  MemAvailable mín. 4389 / 4255 MiB (antes ~5,4 GiB; vigilar). RX: 96 °C / 100 °C de unión.
- Ganancia real sobre la mejor config menor que en el T1 del agente (+3,5 % frente a +7-8 %), pero sin regresiones.

## 2026-12-29 15:35 — Ventilador de la RX fijado al 78 % por el usuario (pwm1=199, 3172 rpm): tema térmico cerrado

- La curva de fábrica de la RX dejaba el ventilador al 28 % con la unión a 84-100 °C. Con el 78 % fijo:
  R12-PFCPU ×2 en runq 90,55 / 93,86 tok/s, prefill_4096 1009 / 987; RX 81-84 °C (antes 94-99). gate: GATE_OK,
  15,3K a 1115 tok/s, sesión 91,1 → 91,7; RX máx. 90 °C (antes 100); VRAM 3080 9755 MiB; MemAvailable mín. 4797 MiB.
- El ajuste se pierde al reiniciar (volver a ejecutar o instalar LACT con curva propia).
- Aclaración: `profile_peak` en la RX lo pone el motor (`GGML_VK_AMD_PSTATE=peak`) mientras hay servidor; no es de BIOS.

## 2026-12-29 17:00 — Ronda DEC2: espera a las subidas RECHAZADA; hyper-connections fundidas ACEPTADO → R13-DEC2

- Espera a las subidas (0,82-0,96 ms/token): por token fallan 156-170 MiB; ~32 expertos (60-63 MiB) se copian a la
  caché con `cache_fill` (kernel que lee la RAM fijada por cero-copia, 2 bloques × 3 flujos) y los calcula la 3080;
  50-54 expertos (~100 MiB) los calcula el host. El flujo principal espera esa copia antes de la pasada de fallos.
  Barridos en caliente: bloques del fill 1/2/4/8/16 → espera 1,07/0,90/0,70/0,44/0,04 pero el tramo de GPU
  11,13/10,8/11,00/11,12/12,00 (la lectura ocupa los SM): 2 es el óptimo. UNROLL sin efecto. Share 700 empate,
  1000 12,61 ms (CPU saturada), 0 12,3-12,45. Inserción diferida: techo ~0,1 ms confirmado en servidor real
  (acierto +1-2 puntos, fallos −5 %). RECHAZADO; no repetir.
- Hyper-connections: ~420 lanzamientos por token (245 matvec f32 hc, 68 ADD, 129 RMS_NORM+MUL). El antiguo
  `GGML_CUDA_FUSE_HC=1` solo casaba 39 de 72 uniones. `LLAMA_NEMO_HC_ORDER=1` (reordena con 1 token) +
  `GGML_CUDA_FUSE_HC=2` (patrón de 7 nodos con mix): 1765 → 1507 lanzamientos. Texto greedy idéntico en 24 pares.
- T1 en un servidor: 10,97-10,99 → 10,72-10,84 ms/token. T2 del agente (C A C A C): 91,73 / 90,94 / 89,36 / 91,86 /
  91,22 (ruido). T2 mío (A C A C A C, binario dec2): 92,62 / 90,59 / 92,80 / 89,73 / 93,74 / 89,36 (+3,5 %, claro).
- gate R13-DEC2 (binario dec2): GATE_OK; prefill 574 / 1116 / 1134 / 1091 / 1112; sesión 85-96,9; VRAM 9757 MiB.
- Fusionado en nemochonk-int. Sin verificar: `LLAMA_NEMO_HC_ORDER=1` solo, bit a bit frente a sin él.
- Quedan sin fundir 28 hc_ffn_mix de capas MoE y la segunda lectura: ≤0,1 ms.

## 2026-12-29 18:10 — Prefill 5 (pf5-0001, fusionado en nemochonk-int) ACEPTADO → MEJOR CONFIG R14-PF5

- Perfil de cómputo de la 3080 por ubatch de 1024 (~450 ms de ~1,1 s; subidas PCIe ~500 ms): expertos MUL_MAT_ID
  144 ms (MMQ entero con mma int8, 22-26 TOPS); up IQ1_M de una capa 20 ms (iba por cuBLAS tras descuantizar);
  núcleo SSM 63; proyecciones ~57; elementales ~87 (RELU² 15 sobre los 10240 huecos); hc 20; atención 17;
  compartido 17; espera a RX/CPU 71 ms.
- La RX estaba en el camino crítico: su trabajo por capa (~20 ms) solo se solapaba con ~17 ms de la 3080.
  `LLAMA_PREFILL_MOE_FIRST=1`: con más de 8 tokens, router + subidas + matmuls de expertos antes del bloque de
  atención/SSM; la suma con las filas de la RX, el compartido y la suma final, después. Mismas operaciones.
  `LLAMA_PREFILL_SKIP3080=1`: la 3080 no multiplica los huecos de RX/CPU (18-24 % de las filas).
  `GGML_CUDA_MMQ_IQ1M=1`: IQ1_M por MMQ (test-backend-ops 57/57).
- T1 del agente (sobre R12): controles 917-940; MOE_FIRST + SKIP + IQ1M 1000-1006 a 4K y 1025-1031 a 15K.
- Mi validación (binario int, sobre R13-DEC2): PPL 4,1329 → 4,1348 (±0,088). runq C A C A: decodificación 92,47 /
  94,06 / 93,16 / 92,92; prefill_4096 976 / 1080 / 995 / 1075 (+9 %). gate, misma sesión: R13-DEC2 prefill 1121 /
  1138 / 1087 / 1118, VRAM 9757 MiB; R14-PF5 1242 / 1258 / 1259 / 1226 (+11,6 %), VRAM 9569 MiB; sesiones 91,8 →
  94,9 y 92,7 → 93,8; ambas GATE_OK; RX 89-90 °C; MemAvailable mín. 4106 / 4628 MiB.
- Sin medir: cada interruptor por separado en T2. Siguiente con techo: kernel de expertos tipo "descuantizar a
  registros + mma" (~144 ms frente a ~50 de suelo, ~9 % del ubatch), ahora que la RX no absorbe el ahorro; usar
  los 188 MiB de VRAM liberados para la caché de expertos.

## 2026-12-29 19:40 — Caché de expertos mayor con la VRAM liberada: RECHAZADO (se queda en 5000 MiB)

- ERROR MÍO corregido: la primera tanda de R15-C5150/5300/5450 no cambiaba el tamaño (un sed que no casaba con el
  JSON): eran ocho pasadas de la MISMA config que R14-PF5 y dieron 90,2-94,4 tok/s. Ruido real de runq entre
  pasadas idénticas: ±2 tok/s. Una pareja suelta con <3 % de diferencia no decide nada.
- Tanda buena (R14-PF5 / 5150 / 5300 / 5450 / R14-PF5): 90,03 / 91,02 / 91,70 / 91,22 / 90,22 tok/s.
  gate: 5150 GATE_OK, VRAM máx. 9721 MiB; 5300 GATE_OK pero 9881 MiB (zona frágil); 5450 GATE_FAIL (muere en
  prefill; en runq prefill_4096 = None).
- Ganancia ≤1-1,7 %, dentro del ruido, a cambio de perder margen de VRAM. Se mantiene la caché en 5000 MiB; el
  margen (671 MiB) queda para el intento de ubatch de 2048.
- Curva de ventilador de la RX (LACT, por el canal del servicio, sin root): 45 °C 20 %, 55 30 %, 65 45 %, 75 60 %,
  82 70 %, 88 100 % (temperatura de borde). Con ella la RX llega a 93 °C de unión en las puertas. Persistente.

## 2026-12-29 20:30 — Prefill 6 (pf6-0001, fusionado en nemochonk-int) ACEPTADO → MEJOR CONFIG R15-PF6

- Los expertos en la 3080 son IQ2_S solo en 18 de 56 tensores (IQ3_XXS 15, IQ2_XS 10, IQ2_XXS 7, IQ3_S 5, IQ1_M 1);
  up K=768 → 4096, down K=4096 → 768. Por ubatch de 1024: 403 expertos tocados por capa, 25,4 columnas de media,
  muy sesgado (34 % con 0-7, cola de más de 96). El kernel de referencia (≤8 columnas) no encaja: no portado.
- `GGML_CUDA_MMQ_IDS_BUCKETS=1` (+ `_STREAMS=2`, `_WAVES=8`): teselas que empiezan en cada experto y se agrupan por
  ancho (8…128) en un MMQ por ancho; para todos los tipos IQ; salida idéntica bit a bit (test-backend-ops
  1798/1798). Microbanco: up IQ2_S 3,418 → 2,654 ms (−22 %), down 3,552 → 2,964 (−17 %). J fijo distinto: sin ganancia.
- T1 del agente (C A C A C): 4K 982 / 1025 / 1006 / 1033 / 994; 15K 1018 / 1047 / 1033 / 1052 / 1019 (+3,5 / +2,5 %).
- Mi validación (binario pf6): gate R14-PF5 1239 / 1251 / 1263 / 1235 frente a R15-PF6 1271 / 1293 / 1294 / 1263
  (+2,7 %), ambas GATE_OK, VRAM 9569 / 9573 MiB. runq C A C A: prefill_4096 1067 / 1100 / 1046 / 1109;
  decodificación 90,48 / 91,28 / 90,72 / 93,53. RX 93-96 °C con la curva silenciosa.
- MemAvailable mínima 3883 MiB en la puerta (va bajando: 5,4 → 4,3 → 3,9 GiB a lo largo del día; suelo 3 GiB).
- Siguiente en esa partida: descuantizar una vez por experto y fila y reutilizarlo en todas sus columnas; RELU² 15 ms.

## 2026-12-29 22:15 — Prefill 7 (pf7-0001, fusionado en nemochonk-int 396d524): ubatch de 2048 ACEPTADO → R16-UB2K

- Presupuesto de VRAM de la 3080 (ub 1024, caché 5000): pesos 2396 MiB; caché MoE 4987; KV + estado 214; búfer de
  cómputo 1308 → 1546; resto ~428; pico 9571. La caché ya toma prestado el búfer de cómputo durante la decodificación.
- El ubatch de 2048 no cabía por FRAGMENTACIÓN: las copias de tensores de expertos del planificador miden 396, 444
  o 660 MiB según la capa y el asignador best-fit ponía la de 660 al final. `GGML_ALLOC_PAD_EXPS_MIB=660` hace que
  todas ocupen 660 MiB y reutilicen el hueco: −364 MiB de pico. Activaciones a 2048: up 320, down 60, máscara 59 MiB.
- T1 del agente (sobre R14-PF5, caché 5050): 4K 1250 frente a 972-1009; 15K 1251 frente a 1022-1028 (+22-26 %).
  Sin relleno y con caché 4700 (solo config, R15-PF7-U2K): +21-22 %, decodificación −0,8 %.
- Mi validación (binario int, R16-UB2K = R15-PF6 + ub 2048 + relleno, caché 5000). gate, misma tanda: R15-PF6
  654 / 1286 / 1312 / 1312 / 1283, VRAM 9573; R16-UB2K 674 / 1350 / 1478 / 1497 / 1404 (+10 %), VRAM 9643; ambas
  GATE_OK; sesiones 93,8 → 93,1 y 92,9 → 94,0. Segunda puerta de R16: 1K a 692 (sin la regresión de 582 que vio el
  agente). runq C A C A: decodificación 90,21 / 91,62 / 94,05 / 90,91 (ruido); prefill_4096 1104 / 1070 / 1049 / 1177.
- Numérica: logprobs del primer token tras prompts de 3K-15K (scratchpad lpc.py): control frente a control idénticos
  bit a bit; control frente a ub 2048 máx. |Δlogprob| 0,11-0,45 (0,85 en un token de cola), un top-1 distinto en un
  casi-empate (−1,719 frente a −1,747). Cambia qué expertos tienen ≤6 filas y los calcula la CPU. PPL (texto neutro,
  -c 2048, caché 3000 para que quepan los logits): ub 1024 4,1275; ub 2048 4,1268 (±0,088). Sin daño.
- llama-perplexity con -c 2048 y caché 5000 aborta por VRAM (logits de 1024 posiciones × 262 144 = 1 GiB): es de la
  herramienta, el servidor solo saca los logits del último token.
- Sin probar: -ub 4096; `LLAMA_PREFILL_CPU` reajustado para 2048 (6 filas se eligió con 1024); relleno con ub 1024.

## 2026-12-29 22:50 — Barridos de config sobre R16-UB2K: todo en el ruido o no cabe (RECHAZADOS)

- gate de 4 sesiones, prefill a 4K / 4K / 8K / 15,3K: R16-UB2K 1362 / 1490 / 1497 / 1413 y 1366 / 1475 / 1484 / 1402;
  `LLAMA_PREFILL_CPU=3` 1316 / 1424 / 1425 / 1398 (peor); =10 1355 / 1488 / 1449 / 1430; =14 1276 / 1503 / 1463 / 1446.
  6 se queda. Todas GATE_OK, VRAM 9643 MiB. MemAvailable mín. 3719-4194 MiB (suelo 3 GiB: no fijar más RAM).
- `-ub 4096` sin `-b 4096` no cambia nada (el lote lógico sigue en 2048). Con `-b 4096`: no arranca, el búfer de
  cómputo pide 2404 MiB (cudaMalloc out of memory, fallo limpio). Exigiría bajar la caché: rechazado.

## 2026-12-30 00:10 — Prefill 8: solapar subidas y cómputo (rama nemochonk-pf8, SIN fusionar): NO ADOPTADO (+3 %)

- Presupuesto por capa MoE a ub 2048 (muro ~50 ms; 1,41 s por ubatch): por ubatch se usan 21,8 GiB de expertos:
  7,4 los calcula la RX, 4,1 salen de la caché, 9,6 suben fijados y 0,55 sin fijar (el lector de lo no fijado va a
  1,8 GB/s: ~300 ms por 0,55 GiB). Cómputo 3080: expertos up 2,0 + down 2,5 ms; bloque de atención/SSM y resto
  ~18,7 ms; espera a filas de RX/CPU 6,6 ms. RX 33-39 ms por capa; CPU 11-12 ms. El enlace PCIe está ocioso ~55 %
  del ubatch y la GPU espera datos 600-830 ms por ubatch.
- `LLAMA_PF8_STAGE=3` + `LLAMA_PF8_STAGE_MIB=160`: segundo stream + búfer compacto; prepara el down de la capa L
  durante el up y el up de la capa siguiente durante el bloque. lpc.py: 0,0000 frente al control (idéntico).
- gate C A C A (4K / 4K / 8K / 15,3K): R16 1354 / 1464 / 1435 / 1426 y 1357 / 1486 / 1486 / 1401; PF8 1391 / 1513 /
  1550 / 1448 y 1386 / 1505 / 1525 / 1436: +3,0 %. VRAM 9643 → 9803 MiB (con 192 MiB de búfer, 9861). Aguja de 1K
  704 / 662 frente a 727 / 735; decodificación en la sesión ~−1 % (sin medir bien).
- Veredicto: no compensa (+3 % por 160 MiB de VRAM y posible −1 % de decodificación). La ganancia en papel era
  ~20 %; no sale porque la RX (35 ms por capa, en serie de capa a capa) vuelve a ser el camino crítico con 2048.
- Siguiente: aligerar la RX en el prefill (repartir sus filas con la 3080/CPU o partir su trabajo) y el lector de
  lo no fijado (300 ms por ubatch para 0,55 GiB).

## 2026-12-30 00:50 — Prueba tipo agente a 65K de contexto (tools/agent.sh, config R16-C65K): AGENT_OK

- Hasta ahora todo se medía con `-c 16384` (fijo en start.sh) y `cache_prompt` apagado. R16-C65K = R16-UB2K +
  `-c 65536` + caché de expertos 4500 (el KV pasa de ~160 a ~640 MiB).
- Conversación única con cache_prompt, turnos de ~4,3K tokens hasta 61K: la reutilización del contexto funciona
  (cada turno solo procesa lo nuevo). Prefill de lo nuevo 1293 (13K) → 1165 (43K) → 1076 tok/s (61K). Decodificación
  91 (9K-17K) → 88 (30K) → 85,6 (48K) → 82,5 (61K); respuesta de 512 tokens a 61K: 77,5. 14/14 códigos y 3/3 de
  recuerdo (principio, medio, final). Llamada a herramienta a 61K: correcta.
- Relectura completa de 61K (editar el historial, compactar, o cambiar la lista de herramientas): 48-49 s a
  1284 tok/s. Añadir `tools` a una petición invalida toda la caché: el agente debe mandarlas siempre igual.
- Picos: 3080 9777 MiB; RX 99 °C (curva silenciosa); MemAvailable mín. 3427 MiB (suelo 3 GiB: muy justo).
- Sin probar: caché 4700-4800 a 65K, sesión de horas, varias conversaciones alternadas (un solo slot).

## 2026-12-30 01:20 — Lanzador `pi-nemochonk` y curva de la RX

- `pi-nemochonk` (en el repo, enlazado desde ~/.local/bin): toma el lock de medidas (NEMO_WAIT=1 espera), arranca
  configs/R16-C65K con start.sh (valla de memoria, memwatch), abre pi con el proveedor `nemochonk` (añadido a
  ~/.pi/agent/models.json: puerto 8089, contexto 65536) y para el servidor al salir (NEMO_KEEP=1 lo deja).
  Mientras pi está abierto las medidas esperan. Prueba real (leer y editar un fichero con herramientas): correcta;
  prompt de sistema de pi 3750 tokens (4,4 s en frío), turnos siguientes 0,5-0,7 s, 82-88 tok/s.
  En modo -p hay que cerrar stdin (< /dev/null) o pi se queda esperando.
- Curva de la RX en LACT (el borde va ~19 °C por debajo de la unión): 45:20 %, 55:30 %, 65:45 %, 72:60 %, 78:75 %,
  84:90 %, 88:100 %. Antes 75:60 %, 82:70 %. Sin medir aún la temperatura bajo carga con la nueva.

## 2026-12-30 02:40 — Prefill 9 (pf9-0001, fusionado en nemochonk-int): LLAMA_PREFILL_RX_XFER ACEPTADO → R17-PF9

- Diagnóstico: la RX tardaba 35 ms por capa (preparar 3,8 / subir 7,6 / calcular 16,0 / bajar 7,4): más de la mitad
  era mover datos. La RX cuelga del chipset (PCIe 3.0 x4, ~3,5 GB/s) y las filas iban de memoria paginable a staging.
  XFER: la entrada del ubatch sube una vez por trabajo desde un búfer fijado (18 MiB) a un tensor persistente en la
  RX, `get_rows` en la RX y bajada sin staging: 27,7 ms por capa; espera de la 3080 a la RX 3,95 → 0,73 ms por capa.
- Mi validación (binario int). lpc.py control frente a candidata: 0,0000 en los 6 prompts. gate 10: R16-UB2K 680 /
  1358 / 1475 / 1493 / 1410; R17-PF9 702 / 1511 / 1658 / 1694 / 1587 (+11-13 %); ambas GATE_OK, VRAM 9643 MiB,
  sesiones 94,1 → 94,2 y 94,6 → 94,0. runq C A C A C A: decodificación 90,74 / 92,19 / 92,63 / 91,01 / 91,54 / 91,50
  (medias 91,64 y 91,57: sin cambio); prefill_4096 1109 / 1380 / 1146 / 1383 / 1191 / 1381 (+20 %).
- Agente a 65K (tools/agent.sh): R16-C65K y R17-C65K AGENT_OK; prefill de lo nuevo a 13K / 30K / 48K / 61K:
  1295 / 1212 / 1119 / 1076 → 1434 / 1333 / 1221 / 1157; relectura de 61K 48,0 → 43,5 s; decodificación igual
  (respuesta larga a 61K 76,2 y 76,6). VRAM 9777 MiB; MemAvailable mín. 3,56-3,58 GiB.
- Arranques: ninguno de los míos (12) murió por memwatch; los 2 fallos del agente no se han reproducido.
- RX: 98-99 °C en la prueba de agente también con la curva nueva (75 % a 78 °C de borde); 90-93 °C en gate.
- Rechazado por el agente: `LLAMA_PREFILL_RX_CHUNK=8192` (misma velocidad, cambia la numérica); pasar residentes de
  la RX a la 3080/CPU (no están fijados: habría que leerlos del NVMe); expertos no fijados de ≤16 filas a la CPU
  (sin ganancia). PF8 con búfer de 96 MiB NO es idéntico (0,12-0,84): posible bug en la rama pf8, sin fusionar.
- Lo no fijado: 7,35 GiB de expertos por direct I/O (8 hilos, trozos de 2 MiB) desde un NVMe PCIe 3.0 x4 bajo LUKS:
  1,8 GB/s, el descifrado compite con los 12 hilos del prefill. Coste ~300 ms por ubatch en serie, en buena parte
  solapado sin los perfiladores. Pendiente: leer por adelantado los down en la llamada de up.

## 2026-12-30 03:40 — `pi-nemochonk` con oppi y subcomandos (modelo de `pi-qwen4` del portátil)

- oppi: huggingface/oppi en el commit 7d7bc51 (el del portátil), clonado en ~/.pi/agent/oppi; revisado: sin llamadas
  de red, define bash, read, edit y write. Se carga con `-e .../extension/oppi.ts -xt codemode`.
- Subcomandos start / stop / status / log. El servidor hereda el lock de medidas mientras vive. Al salir de pi se
  para (NEMO_KEEP=1 lo deja); un solo slot de 65536 (un segundo slot pide ~640 MiB de VRAM que no hay). maxTokens 16384.
- Prueba real (leer, editar, compilar con gcc, ejecutar y dar el código de salida): correcta en 4 turnos; prompt
  de sistema de oppi 1392 tokens (pi sin oppi: 3750), 81-88 tok/s.

## 2026-12-30 (22:38:53 de reloj del sistema, 29-12) — La 3080 se cae del bus (Xid 79)

- `NVRM: Xid (PCI:0000:2b:00): 79, GPU has fallen off the bus`, durante el tercer brazo (control R17-C65K, binario int de
  producción, sin cambios del agente) de un C A C A de tools/agent.sh: en plena relectura de 61K (prefill a 1427
  tok/s), 3080 a 86 °C y 9777 MiB. (Corregido: no fue al parar el servidor ni con el binario del agente.) nvidia-smi: "Unable to determine the device handle"; lspci aún
  la ve. No vuelve sin reiniciar. Medidas paradas.
- Antes de la caída: 3080 a 87,8-88,4 °C de núcleo en las dos últimas pruebas de agente (lo más alto del día; en
  gate 83-86), 9777 MiB, ~10 h de carga casi continua limitada por memoria (la GDDR6X no tiene sensor visible en
  nvidia-smi). RX 97-99 °C. Sin errores AER de PCIe en el registro.
- Causas posibles, sin confirmar: temperatura de la memoria de la 3080, transitorio de alimentación al soltar la
  carga, o contacto/cable. No es un fallo del motor (un error de software da Xid 13/31/43, no 79).

## 2026-12-30 — Decodificación a 48-61K (rama nemochonk-kv, SIN fusionar): candidata a medias por la caída de la 3080

- Desglose de la pérdida a 56K frente a contexto corto (HPROF, caché 4500): +1,27 ms de GPU por token: atención de
  las 8 capas +0,68 (0,14 → 0,83), indexador +0,28, TOP_K +0,12, TOP_K_MASK +0,06, q/proj/norma +0,12; expertos sin
  cambio. La caché 4500 frente a 5000 cuesta < 0,3 ms (estimado). El modelo es atención dispersa (QSA, top_k 2048)
  pero el motor aplicaba el top-k como máscara densa y leía el KV entero (f16, ~488 MiB por token a 61K).
- `LLAMA_ATTN_TOPK_SPARSE=1`: en decodificación usa el kernel MMA disperso sobre las 2048 celdas: atención a 56K
  0,825 → 0,233 ms. agent.sh a 48K / 52K / 57K / 61K: control 85,1 / 83,2 / 82,7 / 83,1; candidata 87,6 / 88,1 /
  87,6 / 86,6 (+4 tok/s); AGENT_OK. Un solo brazo A. Numérica (50K de texto natural, 40 tokens): greedy igual,
  top-1 ≤ 0,036, tokens probables ≤ 0,22. MemAvailable mín. 3243 MiB (¡cerca del suelo de 3 GiB!).
- Pendiente al volver la GPU: segundo brazo, lpc.py, KV q8_0 (~300 MiB para la caché), indexador y TOP_K (~0,4 ms).

## 2026-12-30 — Tras reiniciar: la 3080 vuelve; límite de potencia por LACT (medida cortada por apagado)

- LACT controla la 3080 (id 10DE:2216-196E:138B-0000:2b:00.0): `power_cap` (100-350 W) y expone punto caliente y
  temperatura de los chips de VRAM. Script: scratch hot.py (copia en ~/.cache/nemochonk-scratch).
- gate R17-PF9 6: 260 W: prefill 1353 / 1533 / 1669 / 1501, sesión 93,3 → 94,7, GATE_OK, potencia media 196 W.
  320 W: 1331 / 1551 / 1682 / 1598, sesión 78,2 → 66,8 (GATE_FAIL por deriva −14,6 %, GTT de la RX 548 MiB: sin
  explicar, repetir), media 211 W. runq a 260 W: 91,75. 290 W no medido (apagado del usuario).
- Queda puesto 290 W en LACT. Pendiente: repetir 320 frente a 260/290 con máximos de VRAM y decidir.

## 2026-12-30 — `pi-nemochonk` no arrancaba tras reiniciar: memwatch (corregido)

- Tras un arranque en frío el swap empieza en ~0 y al fijar el modelo ~1,5-2 GiB del escritorio pasan a zram (el
  valor normal de régimen es ~2,0-2,1 GiB). memwatch abortaba por "swap +1500 MiB". Ahora exige además que el swap
  pase de SWAPOK (2800 MiB). Era también la causa de los 2 arranques muertos del agente de prefill 9.

## 2026-12-30 00:40 — Atención dispersa (kv-0001, fusionada en nemochonk-int) ACEPTADA para 65K → R18-C65K(-R20)

- agent.sh C A C A a 290 W, decodificación a 48K / 52K / 57K / 61K: R17-C65K 85,6 / 85,6 / 82,8 / 84,7 y 85,1 /
  84,4 / 82,8 / 82,7; R18-C65K (`LLAMA_ATTN_TOPK_SPARSE=1`) 89,1 / 86,6 / 87,4 / 87,6 y 88,0 / 87,3 / — (+3 tok/s).
  AGENT_OK en las tres completas. lpc.py (16K, prompts ≤ 15,6K): 0,0000. runq a 16K: R17-PF9 91,16 / 94,05,
  R18-SPARSE 90,16 / 91,88 (¿−1,7 %?, dentro del ruido pero las dos parejas a la baja): NO se activa en la config de
  16K; best-config.json sigue siendo R17-PF9.
- El cuarto brazo murió por memwatch: MemAvailable 3326 → 3799 → 2373 → 1701 MiB a lo largo de la tanda (el
  escritorio pesa ~1 GiB más que ayer: Chrome, otra sesión de Claude, Folio). R=20 GiB fijados
  (traces/*-IQ2_S-R20.txt, `quantlists.py 20000 6144 IQ2_S-R20 traces/all-train.trace`): MemAvailable mín. 5,3-5,4
  frente a 4,5 GiB en la misma tanda; decodificación igual (88,0-88,7 a 48-61K); prefill de lo nuevo −4-5 % (1155-1160
  frente a 1210 a 48K). `pi-nemochonk` pasa a R18-C65K-R20 (margen de RAM antes que 4 % de prefill).
- Temperatura de la 3080 en agent.sh (LACT): 290 W y ventilador automático: núcleo 87, punto caliente 104, VRAM
  102 °C. 260 W + curva (45:35 %, 60:55 %, 70:75 %, 78:90 %, 84:100 %; 3340 rpm máx.): 80 / 95 / 93 °C, misma
  velocidad. Queda puesto 260 W + curva. La RX sigue en 97-98 °C en esta prueba.

## 2026-12-30 01:05 — KV en q8_0 (`-ctk q8_0 -ctv q8_0`) a 65K: RECHAZADO (sin ganancia)

- agent.sh, decodificación a 48K / 52K / 57K / 61K: R19-KVQ8 (caché 4500) 87,8 / 87,2 / 85,2 / 86,8; R19-KVQ8-C4800
  89,1 / 88,5 / 88,4 / 88,5 y 87,5 / 87,3 / 86,9 / 86,3; control R18-C65K-R20 87,3 / 87,9 / 87,2 / 87,6. Todo AGENT_OK.
- Libera 290 MiB de VRAM (9515 frente a 9805 MiB) pero 300 MiB más de caché no mueven la decodificación (ruido), y con
  la atención dispersa ya no se lee el KV entero. Cambia la numérica sin dar nada: no se adopta. (Queda como
  reserva de 290 MiB de VRAM si algún día hacen falta.)
- De paso: el control R18-C65K-R20 da ahora 1212-1215 tok/s de prefill de lo nuevo a 48K, igual que R=21 (1210):
  el "−4-5 %" de R=20 de la tanda anterior era calentamiento de la primera corrida, no coste de R=20.

## 2026-12-30 02:15 — Prefill 10 (preparación de subidas + lectura adelantada) ACEPTADO a 16K → R19-PF10

- Rama nemochonk-pf10 (6ae5892), fusionada en nemochonk-int. Dos piezas, apagadas por defecto:
  `LLAMA_PF8_STAGE=3 LLAMA_PF8_STAGE_MIB=64` (porte de pf8: las subidas fijadas del siguiente tensor se preparan en
  un búfer aparte mientras la GPU calcula) y `LLAMA_PF10_PREFETCH=16` (nueva: al acabar el down de una capa, hilos
  propios leen con O_DIRECT los expertos no fijados de la capa siguiente, prediciendo con los que usó el ubatch
  anterior; acierto ~80 %; usa 16 de las 32 ranuras fijadas que ya había, no fija RAM nueva).
- El fallo de pf8 con búfer corto NO se reproduce (pf10 con 96 y 16 MiB y el binario pf8 antiguo: lpc 0,0000;
  `LLAMA_PF8_CHECK=1` revisó 1128 consumos sin un byte distinto). Lo de ayer fue probablemente el montaje de la prueba.
- gate C A C A (4K / 4K / 8K / 15,3K): C 1487-1506 / 1652 / 1684-1693 / 1590; A 1573 / 1724-1731 / 1769-1774 /
  1666-1670 → +4,9 %. runq C A C A: decodificación 90,0 / 90,47 / 91,98 / 90,74 (ruido), prefill4k 1387 / 1437 /
  1399 / 1440 (+3,3 %). gate 10: GATE_OK, VRAM 9735 MiB (límite 9750), MemAvailable mín. 4712. Con el binario
  integrado: lpc 0,0000 en los 6 prompts frente a R17-PF9 y gate 4 GATE_OK (1717 / 1758 / 1660).
- A 65K NO se adopta: `R19-PF10-C65K` (búfer 48 MiB) da AGENT_OK pero pico de 9853 MiB (límite 9830) y ninguna
  ganancia (relectura de 61K 1432 frente a 1424 tok/s; turnos de 4K a 48-61K iguales). `pi-nemochonk` sigue en
  R18-C65K-R20.
- Presupuesto por ubatch de 2048 (15,6K): cómputo 1510 ms; callback de copias 420 ms, de ellos ~300 esperando
  lecturas de lo no fijado (0,58 GiB por ubatch; el NVMe da 2,25 GiB/s con O_DIRECT y no escala con más hilos);
  ~80 ms de host entre ubatches (el grafo de prefill no se reutiliza). Solo preparación con 96 MiB: +2,4 % y 9767
  MiB (rechazada). Descartado en papel: adelantar los down durante el up (el disco ya va al techo).
- Sin probar: `LLAMA_PREFILL_PIPE=1`; reordenar el grafo (enrutado → bloque → expertos) para esconder todas las
  lecturas exactas (invasivo).

## 2026-12-30 04:00 — Atención dispersa en prefill + indexador rápido (kv2) ACEPTADO para 65K → R20-C65K-KV2

- Rama nemochonk-kv2 (6744203), fusionada en nemochonk-int. Config = R18-C65K-R20 con `LLAMA_ATTN_TOPK_SPARSE=2`
  (ya existía, sin validar: kernel MMA disperso ancho en prefill), `GGML_CUDA_FA_SPARSE_WIDE_MIN=8192` (nuevo: el
  disperso entra desde 8192 celdas en vez de 32768) y `GGML_CUDA_LI_FAST=1` (nuevo: indexador en float por teselas;
  `GGML_CUDA_LI_CHECK=1` dio 0 puntuaciones distintas).
- Perfil previo, ms por 4096 tokens nuevos a 10-14K → 52-56K: FLASH_ATTN 97 → 481, indexador 43 → 186, TOP_K
  19 → 75, máscara en host 17 → 41; total GPU 1691 → 2297. Con el disperso la atención a 52-56K baja a 63 ms.
- agent.sh C A C A: turnos a 48-61K 1113-1162 → 1287-1311 tok/s (+11-16 %); relectura de 61K 1368-1370 →
  1488-1490 (+8,7 %); decodificación igual (87,5-89,6); VRAM 9805 MiB en ambas; AGENT_OK las cuatro. Con el
  binario integrado: 1291 / 1308 / 1294 / 1286, relectura 1482 (41,7 s), AGENT_OK.
- No es bit a bit idéntico (otros bloques de suma, acumulación f16): top-10 a 12-56K, top-1 igual, máx |Δlogprob|
  0,26-0,43; control vs control 0,0000. Comprobación de sesgo (scratch tf.py: texto real de 8K a 60K en pasos de 512
  con cache_prompt, logprob del token verdadero, 102 puntos): control vs control 0,0000; candidata vs control top-1
  igual 101/102, token verdadero en top-10 87 = 87, top-1 = verdadero 67 = 67, Δlogprob del token verdadero
  +0,0036 ± 0,0044 (sd 0,041). Sin sesgo → aceptada. Con todo apagado el binario da 0,0000.
- Sin explicar: `LLAMA_ATTN_TOPK_SPARSE=2` con `GGML_CUDA_FA_SPARSE=0` (denso forzado) da 0,2739 a 56K frente al
  control (probablemente n_kv_max cambia de kernel denso); esa combinación no se usa.
- En la config de 16K (R20-PF10-KV2 = R19-PF10 + los tres mandos), gate 4 C A C A: 4K 1568 / 1577 / 1579 / 1582,
  8K 1757 / 1769 / 1759 / 1776, 15,3K 1653 / 1678 / 1663 / 1683 → +0,5-1,3 %. NO se adopta a 16K: gana ~1 % y
  pierde la igualdad bit a bit. best-config.json sigue siendo R19-PF10.
- `pi-nemochonk` pasa a R20-C65K-KV2. Queda a contexto largo: TOP_K (~55 ms/4096), indexador restante, máscara en host.

## 2026-12-30 04:14 — Lectura adelantada sola a 65K (R21-C65K-PFP = R20-C65K-KV2 + `LLAMA_PF10_PREFETCH=16`): NO ADOPTADA

- agent.sh A C A. Turnos 11-14: A 1335 / 1361 / 1332 / 1333 y 1329 / 1360 / 1336 / 1331; C 1384 / 1383 / 1366 / 1368
  (A −3 %). Relectura de 61K: A 1535 y 1538, C 1556. Turnos 2-3: A 1285 / 1249 y 1287 / 1317, C 1171 / 1180. Turno 1
  (caché fría): A 1215 y 1265, C 586 (pero el control ha dado 414-1246 en otras tandas: muy variable). Suma de prefill
  de los turnos 2-14: 42,1 s en ambas. Empate → no se adopta. VRAM 9805 en todas, AGENT_OK.
- Nota: este control dio 1366-1384 a 48-61K, más que en la tanda de validación (1286-1311): la deriva entre tandas
  es de ±5 %; comparar solo dentro de la misma tanda.

## 2026-12-30 05:45 — Tabla de embeddings leída al arrancar (`LLAMA_EMBD_POPULATE=1`) ACEPTADA → R22-EMBD / R22-C65K-EMBD

- Rama nemochonk-dec (3ef5207), fusionada en nemochonk-int. Perfil del hueco entre grafos (`LLAMA_GAP_PROF=1`): el
  único tramo de CPU del grafo de decodificación es el GET_ROWS de `token_embd` (BF16, 1536 MiB, mmap); la primera
  vez que sale cada token desde el arranque hay un fallo de página mayor de 4-16 ms (3-17 % de los tokens; el 100 %
  de las filas no residentes eran de tokens no vistos: `LLAMA_EMBD_PROBE=1`). La variable lee la tabla entera con
  MADV_POPULATE_READ en un hilo durante el calentamiento (0,3-0,8 s). No fija memoria ni cambia el cálculo.
- Hueco en la GPU: 0,365-0,474 → 0,130-0,137 ms por token. runq C A C A: 91,47 / 94,79 / 92,72 / 94,06 (+2,5 %;
  −0,38 y −0,15 ms). lpc 0,0000 en los 6; 4 respuestas de ~200 tokens a temperatura 0 idénticas. gate 10 GATE_OK,
  VRAM 9735 MiB. Con el binario integrado: gate 4 GATE_OK (1586 / 1739 / 1712 / 1699; sesión 91,5-97,6).
- Es ganancia de servidor recién arrancado (el fallo es del primer uso de cada token) y la caché de páginas
  sobrevive entre procesos: en agent.sh a 65K, C y A seguidas, sin diferencia (decodificación media 87,5 y 86,7;
  AGENT_OK, 9805 MiB). Se adopta en las dos configs porque es exacta y gratis.
- Corrección del perfil del 30-12: el host dentro de decode() (0,64-1,2 ms) se solapa con la GPU; en el camino
  crítico solo queda el hueco (~0,13 ms, de los que se podrían sacar ~0,05). Rechazado: `LLAMA_DEC_CPU_THREADS=1`.
- Lo siguiente en decodificación: espera a subidas de fallos (0,78-0,81 ms) y el cómputo (10,5 ms de tramo de grafo).

## 2026-12-30 06:30 — Espera a subidas de expertos en decodificación: SIN CANDIDATA (negativo; queda una vía abierta)

- Perfil (R22-EMBD, 10,66 ms por token): espera a subidas 0,68-0,83 ms en 28 esperas (una por capa MoE); suben
  21-33 expertos (40-63 MiB) por token; acierto 67-83 %. La espera se concentra en L3, L4, L5, L8, L9 (0,51 de 0,87
  ms): grupos de una capa con 78 huecos y acierto 40-55 %, 4-4,5 MiB por token cada una, que al bus (23-24 GB/s)
  son ≈0,18 ms frente a ~0,1 ms de solape disponible (`LLAMA_NEMO_MOE_FIRST=2`).
- Las subidas por kernel frenan el cómputo que corre a la vez. `GGML_CUDA_CACHE_FILL_BLOCKS` 1 / 2 (actual) / 4 / 8:
  tramo de GPU 10,79 / 10,70 / 10,77 / 11,19 ms, espera 1,02 / 0,82 / 0,67 / 0,39 ms. Prioridad alta a los streams
  de subida: espera 0,365 pero token 11,11 ms. RECHAZADOS.
- Microbanco: `cudaMemcpyAsync` (motor de copia) sube a 24-25 GB/s casi sin frenar el cómputo (256 MiB: +0; el
  kernel con 8 bloques: +6,2 ms sobre 32). Techo estimado −0,3 a −0,4 ms por token. Programado como
  `GGML_CUDA_CACHE_FILL_DMA=1` (kernel publica la lista en un anillo, hilo de host lanza las copias, kernel espera
  una bandera) pero SE CUELGA en el primer token: el stream de copia no termina. Sospecha sin verificar: las filas
  (1,2-2,4 MiB) cruzan dos de los 5242 tramos de `cudaHostRegister` y la copia falla sin avisar. Parche y
  microbancos en `~/.cache/nemochonk-scratch/up/` (fill-dma-prio.patch, mb/).
- Simulador (tools/bgsim.py): presupuesto por grupo 70,9 % frente a global 69,6 %; crf 68,5 % frente a LRU 68,0 %:
  sin ganancia. Cambiar aciertos/fallos (share o tamaño por capa, precarga predictiva) cambiaría la salida porque
  CPU/RX y 3080 no dan el mismo número (deducido, no medido). Precarga a búfer aparte: no hay VRAM (15 MiB libres).

## 2026-12-30 06:50 — Subidas de fallos por el motor de copia (`GGML_CUDA_CACHE_FILL_DMA`): RECHAZADO (más lento)

- El cuelgue no era por filas que cruzan tramos de registro (0 de 272 782 filas partidas; una copia que cruza dos
  `cudaHostRegister` devuelve error 1 al instante, no cuelga). Con `CUDA_DEVICE_MAX_CONNECTIONS=32` el mismo binario
  funciona (258 000 listas); con las 8 colas por defecto se cuelga en el primer token (interbloqueo probable entre
  el kernel que espera la bandera y la copia de la bandera en la misma cola; mecanismo no observado).
- T1 en un servidor, mando en caliente, ms por token / espera a subidas / cómputo: control 10,72 / 0,70 / 9,94 y
  10,79 / 0,69 / 10,04; DMA=1 10,94 / 1,29 / 9,83; DMA=2 (bandera por cuStreamWriteValue64) 10,82 / 0,94 / 9,82.
  El cómputo baja ~0,15 ms sin las subidas por kernel, pero la vuelta GPU → host → motor de copia → bandera añade
  ~9 µs a cada una de las 28 esperas (+0,25 ms). Techo aun con latencia cero: ~0,15 ms. Para ganar habría que
  conocer los fallos en el host antes (calcularlos en CPU a partir de los ids): rediseño, no hecho.
- Parche (apagado por defecto, no fusionado): `~/.cache/nemochonk-scratch/up/fill-dma-fixed.patch`.

## 2026-12-30 07:00 — Host entre ubatches de prefill: NEGATIVO (no eran 80 ms de GPU parada)

- Instrumentación `LLAMA_PF11_PROF` (rama nemochonk-pf11, no fusionada). Por ubatch de 2048 (16K / 12-56K / 52-56K):
  build_graph 0,8 ms; split 1,0; gallocr_reserve 0,7-0,8; set_inputs 6,0 / 10,1 / 15-19; y `sync_all` dentro de alloc
  33 / 44 / 51 ms, que es el host esperando a que la 3080 acabe la cola del ubatch anterior (la GPU trabaja). GPU
  realmente parada por el host: 7 ms (0,55 %) a 16K, 11 ms (0,7 %), ~20 ms (1,2 %) a 52-56K. El "since_last 39 ms"
  de PF10 es coste por petición, no por ubatch. Techo <2 %: sin candidata. `LLAMA_PREFILL_PIPE=1` sigue sin probar
  (taparía ese 0,5-1,2 %).
- Sin verificar: si durante esos ~45 ms de cola la 3080 calcula o espera a la RX.

## STATUS 2026-12-30 07:00 — meseta (tres palancas seguidas sin candidata)

| Métrica | Línea base (29-12 noche) | Ahora | Techo práctico | Cómo se mide |
|---|---|---|---|---|
| Decodificación 16K | 91-93 tok/s | 94-95 (recién arrancado), 92 en caliente | ~110 | runq, mediana de 6, C A C A |
| Prefill 4K-15K | 1511-1694 tok/s | 1586-1739 | ~2400 | gate 4 |
| Prefill de turnos a 48-61K | 1113-1162 tok/s | 1282-1321 | sin calcular | agent.sh |
| Relectura de 61K | ~44 s | 41,4 s | | agent.sh |
| Decodificación a 48-61K | 87-89 tok/s | 87-89 | | agent.sh |

- Qué limita: en decodificación, el cómputo de la 3080 (≈9,9 de 10,7 ms: muchos kernels pequeños); la espera a
  subidas (0,7 ms) no baja sin frenar el cómputo. En prefill, el cómputo del grafo (~1,25-1,65 s por ubatch) y el
  NVMe (2,25 GiB/s) para lo no fijado; el host ya no pinta nada.
- Palancas que quedan, por coste: (1) `LLAMA_PREFILL_PIPE=1`, barata, ≤1 %; (2) TOP_K e indexador a contexto largo,
  ~55 + ~100 ms por 4096 tokens a 56K (≤5 % a 65K); (3) fallos de caché calculados en host antes de la GPU (rediseño,
  ≤0,3 ms por token); (4) cómputo de decodificación en la 3080: fusionar o ensanchar kernels (lo más caro, el mayor
  margen: 9,9 ms frente a un suelo de 4,2); (5) reordenar el grafo de prefill para leer lo no fijado con antelación
  exacta (invasivo).

## 2026-12-30 07:25 — `LLAMA_PREFILL_PIPE=1` (R23-PIPE = R22-EMBD + la variable): NO ADOPTADA (dentro del ruido)

- lpc 0,0000 en los 6. gate 4 C A C A, prefill 4K / 4K / 8K / 15,3K: C 1576 / 1731 / 1770 / 1660 y 1580 / 1732 /
  1774 / 1666; A 1577 / 1727 / 1773 / 1675 y 1586 / 1740 / 1772 / 1670 (+0,0-0,6 %). GATE_OK las cuatro, 9735 MiB.
  Es exacta y no hace daño, pero no se mide ganancia: no entra. best-config.json sigue siendo R22-EMBD.

## 2026-12-30 10:25-11:40 — Decodificación 3 (rama nemochonk-dec3, fusionada en nemochonk-int 3596a9e): ACEPTADA → R24-DEC3

Tras reiniciar (ppfeaturemask de la RX) y con la RX a −50 mV (fijado en LACT). Meta de la ronda −1 ms: NO alcanzada.

- Perfil del cómputo de la 3080 (R22-EMBD; HPROF=3, que añade +0,8 ms y ~1 µs por kernel diminuto; suma de nodos 9,54 ms
  en 1266 lanzamientos; suelos = bytes reales del GGUF a 688 GB/s). Tiempo / suelo en ms: expertos en caché 1,95 / ~0,69
  (pasada de aciertos 1,40, pasada de subidos 0,55); proyecciones q,k,v,gate 1,97 / 1,29; kernels pequeños ~1,6 en ~630
  lanzamientos (reales 0,4-0,6: quitar uno ahorra 0,4-1 µs); experto compartido 0,83 / 0,465; attn_output 0,48 / 0,26;
  latente q8_0 0,37 / 0,20; alpha/beta 0,19 / 0,03; `ffn_moe_slots` 0,34 (real ~0,1); ARGMAX 0,11; router 0,32 / 0,26;
  cabeza iq4_xs 0,60 / 0,62 y FFN densa q8_0 0,49 / 0,47 (ya en el suelo).
- CAUSA del exceso principal (microbanco con formas de decodificación, `~/.cache/nemochonk-scratch/dec3/mb.sh`): q8_0 e
  iq4_xs llegan al ancho de banda (636-670 y 541-670 GB/s); iq2_s / iq2_xxs / iq3_xxs se quedan en 327-380 e iq1_m en
  ~245. El up de expertos cuesta ~2,9 µs por experto con cualquier paralelismo (1 / 2 / 8 / 10 expertos: 6,3 / 9,0 /
  29,5 / 36 µs). Con pesos servidos de caché iq3_xxs solo baja 29,7 → 25,3 µs (iq4_xs 25,4 → 14,9): no lo limita la
  memoria. Deducido, no medido (sin `ncu`: RmProfilingAdminOnly=1): cadenas de latencia por warp en las lecturas a la
  tabla del libro de códigos. Ninguna fusión lo arregla; pide reestructurar el kernel IQ2/IQ3 (TAB/STAGE ya rechazados).
- ACEPTADAS (exactas: comprobación bit a bit en el mismo grafo con `*_CHECK`, 49 152 y 4096 comparaciones, 0 diferencias):
  `GGML_CUDA_MMVQ_EPI=1` (SCALE → TANH → SCALE → RELU → SQR dentro del store del mat-vec de 1 token: up de expertos de
  las dos pasadas y experto compartido; −176 lanzamientos) y `GGML_CUDA_ARGMAX_FAST=1` (argmax de 262 144 logits en dos
  lanzamientos multibloque, mismo desempate; 0,114 → 0,014 ms).
  - T1 (mismo servidor): C 10,733 / 10,791 / 10,861 ms; A 10,588 / 10,523 / 10,626 (−0,22 ms).
  - T2 runq (D3-C / D3-EPI, mismo binario): C 94,5 / 91,84; A 95,89 / 95,52 tok/s (+2,7 % en medianas).
  - gate 20 (R22-EMBD binario int contra D3-EPI): sesión media 96,2 → 97,8; prefill 4K / 4K / 8K / 15,3K C 1302 / 1566 /
    1682 / 1669, A 1263 / 1458 / 1691 / 1643. gate 4 C A C A (D3-C / D3-EPI): sesión 96,0 / 98,0 / 95,5 / 97,7 (+2,2 %);
    prefill 4K (2.º) 1427 / 1424 / 1537 / 1503; 8K 1702 / 1704 / 1724 / 1709; 15,3K 1613 / 1604 / 1613 / 1582 (empate).
    Todas GATE_OK; VRAM 9731-9735 MiB; MemAvailable mín. 5187-5382 MiB; RX 81-91 °C.
  - agent.sh R24-C65K-DEC3 (= R22-C65K-EMBD + las dos variables): AGENT_OK; decodificación a 48-61K 90,3-90,8 (anoche
    88,0-89,2); turnos nuevos 1345-1400 (anoche 1282-1315; los cambios no tocan el prefill: diferencia de sesión);
    relectura de 61K 39,7 s (41,4); VRAM 9803 MiB; RX 95 °C (anoche 96); MemAvailable mín. 5840 MiB.
- No promovida: `GGML_CUDA_GROUP_CONCAT=1` (q,k,v escritos en la salida del segundo CONCAT, −52 lanzamientos, exacta):
  T1 ~−0,05 ms, dentro del ruido.
- HALLAZGO: con esta config dos generaciones greedy iguales dentro de UNA sesión divergen hacia el token 45 en 3 de 4
  prompts (base contra base). tools/check.sh ya no vale como prueba de exactitud: usar las comprobaciones `*_CHECK`.
- SIN EXPLICAR: el prefill a 4K del gate sale hoy en 1424-1566 en control y candidata, frente a 1727-1740 de anoche con
  la misma config (8K y 15K casi iguales; a 65K hoy sale más rápido). Cambiaron el reinicio y los −50 mV de la RX; falta
  un gate con la RX a 0 mV para separarlo.
- Queda con margen (deducido): pasada de subidos con ~4600 bloques enmascarados por lanzamiento (0,55 frente a 0,09):
  ~0,15-0,2 ms recorriendo solo los canales ocupados. No vale: `ffn_moe_slots`, unir alpha/beta (0,03-0,06), pasar
  tensores densos IQ a iq4_xs (×1,4-1,7 de bytes, sin VRAM).
- RX: `amdgpu.ppfeaturemask=0xfff7ffff` en /etc/modprobe.d/99-amdgpu-overdrive.conf + `sudo omarchy-boot-rebuild`
  (systemd-boot; `mkinitcpio -P` no vale aquí); `voltage_offset: -50` en /etc/lact/config.yaml. Sin errores de amdgpu.

## 2026-12-30 12:10-12:50 — Decodificación 4: kernel mat-vec IQ2/IQ3 con ncu (rama nemochonk-dec4 5e70e3d, SIN fusionar): NEGATIVO

Perfilador habilitado: `nsight-compute` + `options nvidia NVreg_RestrictProfilingToAdminUsers=0` en
/etc/modprobe.d/nvidia-profiling.conf + `sudo omarchy-boot-rebuild` + reinicio (`RmProfilingAdminOnly: 0`).

- ncu (`--set full` sobre test-backend-ops perf, reloj sin fijar; densas con `GGML_CUDA_DISABLE_FUSION=1`): q8_0 e
  iq4_xs van con la DRAM al 82-95 % (limitados por ancho de banda). iq2_s / iq3_xxs: DRAM 47-63 %, issue 34-59 %, ALU
  36-57 %, L1 94-97 % de aciertos: ninguna unidad saturada. En el kernel por defecto el 25-29 % de las muestras están
  paradas en la barrera de reducción del bloque, ~20 % en el primer uso de los pesos (DRAM), 4-5 % en imc miss; el
  gather al libro de códigos es ~2 % (la deducción de dec3 era FALSA). Con K=3072 cada warp hace una sola iteración.
- Suelos por kernel (uso de la unidad × tiempo), ALU / DRAM / actual en µs: iq2_s denso 9216 11,2 / 14,7 / 23,4;
  iq3_xxs denso 9216 14,0 / 17,1 / 28,5; up rowwarp iq2_s 15,0 / 13,4 / 26,3; up rowwarp iq3_xxs 15,6 / 15,5 / 27,6.
  El suelo de cómputo (signos y libro de códigos en el pipe de enteros) es del orden del de memoria: los ~650 GB/s
  exigirían doblar la emisión con el ALU al 100 %. CORRECCIÓN A THEORY.md: el suelo de 4,2 ms por ancho de banda no es
  alcanzable con pesos IQ2/IQ3 en esta GPU; el suelo real de esos kernels está en ~0,6× su tiempo actual.
- "Activación a int8 + dp4a" ya es lo que hace mmvq (q8_1 + dp4a): sin ganancia.
- `GGML_CUDA_MMVQ_STREAM` (warps persistentes sin barrera; =1 pesos por cp.async a memoria compartida, =2 prefetch a
  L2): exacto (STREAM_CHECK: 0 discrepancias en 53 × 4096; test-backend-ops pasa), pero MÁS LENTO en el microbanco
  (base / STREAM, µs): up iq2_s 28,5 / 36,4; up iq3_xxs 30,0 / 38,9; down iq2_s 22,6 / 29,0; densa iq2_s 9216 24,1 /
  28,5; densa iq3_s 9216 32,9 / 33,0. Solo ganan grupos ×8 (33,1 → 28,9; 14,2 → 11,8), y en el modelo los grupos son de
  1-4: techo ~0,1 ms. La memoria compartida le quita L1 a la tabla; el prefetch no llega a tiempo. Sin T1.
- Sale de aquí la ronda dec5: recodificar sin pérdida las densas iq3_s (645 MB; valores {1,3,…,15} × escala 1+2·sc) a
  nibbles tipo iq4_xs (proxy medido 33,0 → 25,7 µs; +~200 MB de VRAM; −0,4 ms estimados). Datos y scripts en
  `~/.cache/nemochonk-scratch/dec4/`.

## 2026-12-30 tarde — Decodificación 6 (kernel mat-vec IQ, rama nemochonk-dec6 a20d8fb, fusionada en nemochonk-int): ACEPTADA → R25-DEC6

Diseños salidos de leer el kernel con los informes ncu (`~/.cache/nemochonk-scratch/dec6/DESIGNS.md`). Lección de la
ronda: en este kernel solo gana QUITAR instrucciones por peso; tocar cargas, ocupación o prefetch no (equilibrio
emisión/latencia: cada instrucción extra se paga).

- ACEPTADAS (bit a bit: `*_CHECK` en el grafo real, FIT 102k + grupo 65k + SIGNS 94k comparaciones, 0 diferencias):
  - `GGML_CUDA_MMVQ_SIGNS=1`: signos por multiplicación (máscara 4 bits → 4 bytes) y Σ s·g·u = dp4a(g^m,u) − dp4a(m,u), para
    iq2_xxs / iq2_xs / iq2_s / iq3_xxs / iq3_s. Microbanco: up −8 a −12,5 %, down −2 a −7 %, densas −5 a −14 %.
  - `GGML_CUDA_MMVQ_PACK=1`: up de expertos K=768, 4 filas × 24 lanes en 3 pasadas de 32 (antes 4 de 24): −3 a −7 % sola.
  - `GGML_CUDA_MMVQ_FIT=1`: nwarps a la medida de K, selectivo (2 warps en K=1536; 3 en K=3072 solo sin small_k): −7 a −19 %
    en attn_output, −5 a −8 % en grupos iq3; en iq2_s 9216×3072 no gana (25,04 → 25,22 µs).
  - T1 (mismo servidor, base R24-DEC3): C 10,681 / 10,706 ms; las tres 10,317 / 10,341 (−0,36 ms); sin PACK 10,432.
  - T2 runq (D6-C / D6-SFP): C 95,29 / 95,22 / 94,53; A 99,31 / 98,88 / 97,92 / 98,95 (+3,8 %); prefill igual (1421-1463).
  - gate 4 C A C A (R24-DEC3 / R25-DEC6, binario int): sesión 96,7 / 99,8 / 96,2 / 101,5 (+4,4 %); prefill 4K (2.º) 1739 /
    1718 / 1724 / 1740; 8K 1703 / 1753 / 1760 / 1762; 15,3K 1698 / 1656 / 1652 / 1661. Todas GATE_OK; VRAM 9703 MiB;
    MemAvailable mín. 4051-4299 MiB; RX 83-90 °C. (El prefill a 4K vuelve a 1720-1740: la caída de esta mañana tras
    el reinicio era transitoria, no el −50 mV de la RX.)
  - agent.sh R25-C65K-DEC6: AGENT_OK; decodificación a 56-61K 92,0-93,1 (R24: 90,5-90,8); relectura de 61K 41,4 s; VRAM
    9775 MiB; RX 95 °C; MemAvailable mín. 4688 MiB.
- RECHAZADOS en microbanco (todos bit a bit): bloque de 3 warps en iq2_s denso (el warp ocioso en la barrera no consume
  emisión; con 3 warps suben long_scoreboard 1,67 → 2,13 y lg_throttle 0,49 → 0,90); cargas alineadas a 4 (lsu 38 → 29 %
  pero +14 % de instrucciones: +3 a +8 % de tiempo); anillo de prefetch en registros (120-152 registros, ocupación 28 %:
  down 22,65 → 23,06, densa 24,19 → 25,45 µs). Desglose SASS iq3_xxs up tras SIGNS v1 (~155 instrucciones por 32 pesos):
  signos ~60, dirección de rejilla ~28, cargas 24, escala/float ~12, DP4A 8.

## 2026-12-30 tarde — Decodificación 5: recodificar densas iq3_s a nibbles (rama nemochonk-dec5, SIN fusionar): RECHAZADA

- `LLAMA_RECODE_IQ3S4=attn_`: exacta (CPU 130 tensores y CUDA n=1, 2, 4, 64, 512: 0 diferencias). Microbanco agrupado
  −10 a −34 % (9216×3072: 27,49 → 22,67 µs), pero T2: 100,4 / 99,0 frente a 98,95 / 99,31 / 98,88 / 97,92 (+0,7 %, ruido)
  por +118 MiB de VRAM. HPROF: el lanzamiento fundido q/k/v/gate no cambia (46,2 → 46,4 µs): mueve 24 MB a ~528 GB/s, ya
  cerca del ancho de banda, y el formato nuevo lleva 23 % más bytes. Solo gana attn_output (0,451 → 0,427 ms).
  LECCIÓN: el microbanco de lanzamientos sueltos sobrestima (van limitados por latencia); las densas agrupadas ya no
  tienen margen.
- iq2 → formato aritmético de 3 bits: rechazado sin prototipo por cota superior medida. Expertos (8 de 32, con
  SIGNS+FIT+PACK), µs up / down: iq2_xxs 22,4 / 19,0; iq2_s 25,3 / 22,8; iq4_xs 24,9 / 24,0; q4_0 27,5 / 25,0. Con
  descodificación trivial no van más rápido: los kernels de expertos no están limitados por descodificar.
- T0: quitar 200 MiB a la caché de expertos: +5,2 MiB/token de fallos (cfgsim), ≈0,05-0,1 ms (~1,1 µs/MiB).
- Margen que queda (medido): expertos MoE, pasada 1 + pasada 2 ≈ 1,9 ms por token frente a ~0,67 de suelo por bytes;
  es latencia de lanzamientos pequeños (8 expertos, 4096 filas), no formato ni ancho de banda. Siguiente: dec7,
  ejecutar ramas independientes a la vez (enrutados ∥ compartido).

## 2026-12-30 tarde — Decodificación 7: ramas independientes a la vez: NEGATIVO (cota ≤ 0,25 ms, sin implementar)

- Microbanco con kernels reales (`~/.cache/nemochonk-scratch/dec7/pairbench.cpp`), serie / concurrente en dos streams, µs:
  up enrutados ∥ up compartido 41,2-43,3 / 37,6-39,4; down ∥ down 39,5-40,8 / 34,2-37,0; pasada 1 ∥ bloque q,k,v,gate
  101-109 / 95-105. Ahorro ~4 µs por par: cada kernel ya llena todas las SM; el límite es latencia y emisión por SM con
  ocupación llena, no SM ni ancho de banda ociosos. Cota por token 0,13-0,23 ms, menos lo que se coma la espera a subidas.
- El mecanismo existe (grafo CUDA con ramas por captura multi-stream; `GGML_CUDA_GRAPH_OPT=1` ya lo usa en la bifurcación
  de attn_norm). Dependencias reales: la pasada 1 de la capa L solo lee streams de L−1.

## 2026-12-30 tarde — Decodificación 8: reparto de fallos subida / cálculo en host → R26-S70 (ACEPTADA, ganancia pequeña)

- Perfil R25-DEC6: esperas de la 3080 1,22-1,30 ms por token: subidas 0,96-1,00, host 0,21-0,33; concentradas en L3-L10
  (0,75 ms) y L25 (0,11), capas con acierto 38-48 % (media 70 %). Por token: 280 búsquedas, ~31 subidos (59 MiB), ~52
  calculados en RX/CPU (~100 MiB). serve-fn de CPU 3,1-3,4 ms.
- Barrido en caliente de `GGML_CUDA_MOE_SHARE_PM` (ms/token; base 10,17-10,34): 300 ‰ 10,715; 600 10,121; 650 10,080
  (esperas iguales 0,51 / 0,53); **700 9,904-10,061** (subidas 0,32-0,35, host 0,60-0,72; acierto igual 69,6 %); 750
  10,085; 850 10,340. Por capa (mandos nuevos `GGML_CUDA_MOE_SHARE_PM_L<n>`, `GGML_CUDA_MOE_UP_MAX(_L<n>)`, rama
  nemochonk-dec8 cbe259a, sin fusionar): sin ganancia sobre 700 global. UP_MAX=2 10,064.
- T2 runq, 3 pares (R25-DEC6 / D8-S70, binario int sin cambios): C 99,05 / 96,89 / 99,55; A 99,48 / 99,50 / 100,39
  (+1,3 %, dentro de la dispersión de C; A más estable). Prefill igual.
- gate 4 C A C A (R25-DEC6 / R26-S70): sesión 99,6 / 102,0 / 100,9 / 100,3 (empate a 16K); prefill sin cambio; GATE_OK;
  VRAM 9703 MiB; MemAvailable mín. 4039-4148 MiB. agent.sh R26-C65K-S70: AGENT_OK; decodificación a 48-61K 94,1-94,3
  (R25: 91,9-93,7), respuesta larga a 61K 89,7 (86,8); relectura 41,6 s; RX 95 °C.
- Numérica (200 puntos de forzado de tokens sobre texto real): C contra C mismo top-1 198/200, Δlogprob +0,0023 ±
  0,0042; C contra A 198/200, −0,0063 ± 0,0049 (1,4 σ): dentro del ruido que ya pone el estado de la caché.
- Ruta de host: hilos 6 / 8 / 12 / 16 → 10,991 / 10,399 / 10,108 / 10,137 (10 actual: 10,13-10,19); afinidad 10,256;
  reparto 800 ‰ 10,350. `LLAMA_MOE_RX_PROF`: la CPU tarda 130-200 µs por llamada y espera a la RX 1-5 µs: la CPU es la
  ruta crítica; la RX se lleva 0,5-1,4 de ~2,8 expertos de host por llamada.
- AVISO: el forzado de tokens con cache_prompt guarda un checkpoint SSM de 54 MiB por petición (~32 retenidos):
  MemAvailable bajó a 1999 MiB y memwatch paró el servidor. Usar `--ctx-checkpoints` bajo en esas herramientas.

## 2026-12-30 tarde — Decodificación 9: más expertos de L3-L10 en la RX: NEGATIVO en T0 (≤ 0,1 ms)

- Simulador `~/.cache/nemochonk-scratch/dec9/t0.py` (cuadra con el servidor: acierto 67,8 / 69,6 %, espera de host
  predicha 0,612 frente a 0,616 ms). Espera de host por token: lista actual 0,612; +250 MiB de fijados de L3-L10 0,578;
  +500 0,550; +1000 0,508; misma capacidad elegida por valor 0,705 (saca fríos y la CPU los lee de mmap). La RX tiene
  ~850 MiB libres con el escritorio. Listas generadas en ese directorio (rx-add500.txt), sin probar en servidor.

## 2026-12-30 noche — Especulación con MTP, segunda vuelta (spec2 medida, spec3 paso (a), rama nemochonk-spec3 29ddecc SIN fusionar): CERRADA

Razón para reabrirla: motor 2× más rápido que el 28-12, IQ2_S, caché 5000. Solo medir y un paso con puerta.

- Aceptación MTP (objetivo IQ2_S, greedy, 12 prompts de 384 tokens, casi todo texto de razonamiento), rondas con ≥1 / ≥2
  / ≥3 borradores aceptados: código 0,655 / 0,412 / 0,257; prosa 0,598 / 0,293 / 0,126; llamadas a herramientas ~0,75 /
  ~0,57 / ~0,42 (muestra pequeña: 3 llamadas de 76-99 tokens). Tokens por ronda con d = 1 / 2 / 3: código 1,66 / 2,07 /
  2,32; prosa 1,60 / 1,89 / 2,02; herramientas 1,77 / 2,36 / 2,82. (El 28-12 con IQ3_XXS: 47,5 %.)
- Cabeza: `output.weight` del fichero MTP es la misma matriz que la del modelo (coseno 0,997 frente a nuestro iq4_xs):
  se puede compartir (−816 MiB). Tal como carga hoy: 901 MiB de pesos + 846 MiB de búfer (-ub 128); con caché 3800 muere
  por memoria, con 2800 cabe (9091 MiB). Borrador hoy 2,7-5,4 ms por token (expertos MXFP4 en CPU) + 3-7 ms de puesta al
  día por ciclo. Bucle real hoy: 20-39 tok/s frente a ~100. El `speculative.n_max` por petición se ignora (solo CLI).
- Coste de verificación (caché 5000, sin borrador cargado, ngram-simple con aceptación forzada, medianas de 4-5 ventanas):
  t(1) 10,1 ms; sin cambios t(2) ~17,5, t(3) ~21 (esperas a k=2 ~4,4 ms). Con `LLAMA_NEMO_MOE_FIRST_N=3` (MOE_FIRST para
  ubatches de 2-3 tokens) t(2) ~15,8, t(3) ~19,0 (esperas ~3,0); con reparto 400 ‰ para n>1 t(2) ~15,5 (esperas ~2,3):
  t(2)/t(1) = 1,53, t(3)/t(1) = 1,88. Cómputo neto de GPU: 8,84 / 11,17 / 13,00 ms a k = 1 / 2 / 3 (suelo solo-GPU 1,26
  y 1,47). serve-fn 5,3-8,7 ms a n=2 (4,0-4,6 a n=1): dos tokens casi no comparten fallos; solo ~40 % del tiempo de GPU
  de cada capa puede cubrir la llamada de host. PUERTA (esperas ≤ 1,5 ms a n=2): NO cumplida (2,3-3,0).
- Cuenta con t(k) medidos y borrador ideal (1,35 ms por token, 0,3 de puesta al día, 0,22 de VRAM), sin contar el
  checkpoint recurrente del bucle (5,5-6,7 ms por ciclo): d=1 código 0,96, prosa 0,93, herramientas 1,03; d=2 0,94 / 0,86
  / 1,07. Con el paso (b) (caminos rápidos de 1 token a n ≤ 3 y sin reconstrucción del grafo: t(2) ~12,5, estimado) y
  d=1: código +17 %, prosa +12 %, herramientas +24 % sobre el papel; con borrador a 2,5 ms por token: +8 % / +4 %.
  Quedarían por construir (b), instantáneas recurrentes por puesto (c), borrador con cabeza compartida y búfer pequeño
  (d) y bucle adaptativo (e). Especulación por n-gramas: pierde incluso en el caso ideal.
- INCIDENCIAS de RAM: borrador entero en CPU (`-devd none`) → MemAvailable 2552 MiB, memwatch paró el servidor. Las
  sesiones de medida usan ahora `MINAVAIL=3072`.
- Exactitud de MOE_FIRST_N: con el interruptor apagado el camino es el de antes; con N=3, `LLAMA_MOE_SERVE_FAST=2`
  comprobó 10 240 llamadas (incluidas n = 2-3) con 0 diferencias.
