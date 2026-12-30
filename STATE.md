# Estado para arrancar una ronda (léelo en vez de PLAN.md entero)

Actualizado: 2026-12-28, inicio de la Ronda 2. PLAN.md es el registro completo; THEORY.md, los techos y medidas de hardware.

## Resumen de la noche del 29 al 30-12 (para la mañana)

| Palanca | Veredicto | Efecto |
|---|---|---|
| Prefill 10: preparación de subidas + lectura adelantada | ACEPTADA a 16K (`R19-PF10` = best-config) | prefill +4,9 % (1573-1774 tok/s), bit a bit idéntico |
| Atención dispersa en prefill + indexador rápido (kv2) | ACEPTADA a 65K (`R20-C65K-KV2`, la de `pi-nemochonk`) | turnos a 48-61K +11-16 % (1290-1310), relectura de 61K 41,7 s; no bit a bit, sin sesgo |
| KV en q8_0 | rechazada | libera 290 MiB, no da velocidad |
| Prefill 10 a 65K (con búfer) | rechazada | sin ganancia y 9853 MiB (límite 9830) |
| Lectura adelantada sola a 65K | no adoptada | empate |
| kv2 en la config de 16K | no adoptada | +1 % y pierde la igualdad |
| Tabla de embeddings leída al arrancar | ACEPTADA (`R22-EMBD` = best-config; `R22-C65K-EMBD` para `pi-nemochonk`) | decodificación +2,5 % en servidor recién arrancado (94 tok/s), bit a bit idéntico |
| Espera a subidas de expertos en decodificación | negativo | subir más deprisa frena el cómputo |
| Subidas por el motor de copia (DMA) | rechazada | +0,1-0,2 ms por token (más lento) |
| Host entre ubatches de prefill | negativo | la GPU solo para 0,5-1,2 %; no había 80 ms |

| Decodificación 3: cola del up de expertos fundida + argmax rápido | ACEPTADA (`R24-DEC3` = best-config; `R24-C65K-DEC3` para `pi-nemochonk`) | decodificación −0,22 ms por token (+2,2-2,7 %), bit a bit idéntico; a 48-61K 90,3-90,8 tok/s |

| Decodificación 6: signos por multiplicación, lanes llenos en el up, nwarps a medida | ACEPTADA (`R25-DEC6` = best-config; `R25-C65K-DEC6` para `pi-nemochonk`) | decodificación −0,36 ms por token (+3,8-4,4 %), bit a bit; runq 98-99 tok/s; a 56-61K 92-93 |
| Kernel STREAM, 3 warps en iq2_s, cargas alineadas, anillo en registros, iq3_s → nibbles, iq2 → 3 bits | rechazadas | más lentas o en el ruido: ver PLAN.md, entradas dec4, dec5 y dec6 |

| Reparto de fallos 0,7 a host (`--moe-cache-cpu-share 0.7`) | ACEPTADA (`R26-S70` = best-config; `R26-C65K-S70` para `pi-nemochonk`) | runq +1,3 % (ruido a 16K); a 48-61K 94,1-94,3 tok/s; sin sesgo numérico |
| Ramas a la vez (dec7), más expertos de L3-L10 en la RX (dec9) | rechazadas por cota | ≤ 0,25 y ≤ 0,1 ms |

| Especulación con MTP, segunda vuelta | cerrada por puerta | t(2)/t(1) = 1,53 con MOE_FIRST a n=2; aceptación 60-75 % al primer puesto; con borrador ideal 0,93-1,03×. Con caminos rápidos a n ≤ 3 saldría +12-24 % sobre el papel (4 pasos por construir): ver PLAN.md |

Segunda meseta (30-12 noche): tras dec3-dec9 y spec2-3 lo que queda dentro de motor + formato + hardware son piezas
≤ 0,25 ms. Pendiente de decidir con el usuario: apostar por la especulación completa, probar otro motor/formato
(STQ 2,5 bits en NInfer) o dejarlo aquí.

Meseta declarada a las 07:00 (tres seguidas sin candidata): ver "STATUS 2026-12-30" al final de PLAN.md para las
palancas que quedan y su coste.

Motor: rama `nemochonk-int` en a20d8fb (pf10, kv2, dec, dec3 y dec6 fusionadas). Commits solo en local (sin push). 3080 a 260 W +
curva de ventilador (LACT), puesta para la noche: pendiente de decidir contigo. La RX va a −50 mV (LACT) y sigue en 95 °C en agent.sh.

## Dónde estamos
- NemoChonk-Nano-95B-A7B IQ3_XXS (34,5 GiB; 28 capas MoE × 512 expertos, 10 por token, ~2,2 MiB por experto; expertos 31,2 GiB).
- Máquina: 3080 10 GB (CUDA0, 688 GB/s, PCIe 25,6 GB/s fijada / 15 paginable), RX 6600 8 GB (Vulkan0, mueve el escritorio),
  31 GiB DDR4 (44 GB/s, ~6 GiB del escritorio), NVMe. Motor: ~/src/llama.cpp-nemo, rama nemochonk-opt.
- Mejor config (reparto A): RX = capas 32-39 completas + cabeza; 3080 = resto de 0-31 + expertos de 3-7 estáticos (4032 MiB)
  + caché MoE 2000 MiB; RAM = expertos de 8-31 (21,6 GiB). Línea de comando al final de la Ronda 1 de PLAN.md.
  - mmap + pcache: **49,7 tok/s** (20,1 ms/token), prefill 4K ~330-544. Configs/R1-B-rx8-cs8-t10.
  - `-lm none` (fijada, ruta dentro del grafo): **55,5 tok/s** (18,0 ms), prefill ~495-669; deja 2,4 GiB de RAM libre: frágil.

## Hallazgos de la Ronda 2 (traza de enrutado, tools/tracesim.py y tools/cfgsim.py)
- El enrutado tiene mucha localidad temporal: una LRU ideal acierta mucho más que cualquier conjunto estático
  (6 GiB sobre capas 3-30: LRU 82 % frente a 55 % estático). No hay que fijar expertos "calientes" por perfil.
- Fallos de la config actual según el simulador: ~131 MiB/token de 501 (capas 3-30). Con todo 3-30 en caché de 6 GiB: ~85.
  Coste medido de un fallo (mmap, share 0,8): ~0,042 ms/MiB (caché 900 → 2000 MiB: −77 MiB/token y −3,2 ms).
  => los fallos son ~5 ms de los 18-20 ms del token. El resto (¿RX, saltos, despacho?) no está perfilado: prioridad 1.
- 3080 sola con todos los expertos en host por mmap (R2-A): 22 tok/s. Los 31,2 GiB no caben en la página caché y lee del NVMe.
  La capacidad de RAM es la restricción que obliga a usar la RX en serie.
- Prefill: una ventana de 512 tokens toca el 59 % de los bytes de expertos (128: 41 %; 1024: 72 %; 2048: 85 %).

## Perfil del token (pin, 19,0 ms; Ronda 2, agente de perfil)
| Tramo | ms |
|---|---|
| 3080: cómputo de capas 0-31 (~1660 lanzamientos de kernel; suelo por ancho de banda ~3,3 ms) | 7,9 |
| 3080: espera a la CPU que calcula fallos (la CPU trabaja 4,8 ms) | 2,2 |
| 3080: espera a subidas PCIe de fallos (26 MiB/token) | 0,26 |
| Saltos + envío del grafo Vulkan | ~0,5 |
| RX: capas 32-39 + cabeza (cabeza 2,0; matvec densos 3,4; expertos 1,0; 217 operaciones diminutas 1,5) | 7,7 |
| Muestreo + servidor + host | ~0,6 |
- Por capa en la 3080: sin MoE ~0,10 ms (32 lanzamientos, ~3 µs cada uno); MoE estática ~0,24; MoE en caché ~0,30 + esperas.
- La caché real cuadra con el simulador (127 frente a 131 MiB/token de fallos; 69 % de aciertos). Las capas 8-9 aciertan solo 26-33 %.
- Ruido entre brazos idénticos (tools/ab.sh, pin): ~0,9 ms de muro. El tramo de GPU del perfil (GGML_CUDA_HPROF) es más estable: úsalo.
- mmap hoy no vale para T1 (24-30 fallos de página mayores por token). pin va al límite: memwatch cortó 2 de 6 corridas.

## Resultados de la Ronda 2 hasta ahora
- **Fusión de kernels: rechazada** (grafos CUDA ya activos; un kernel diminuto cuesta 0,4-1 µs). Lo que sí vale: kernel mmvq
  de una fila por warp (`GGML_CUDA_MMVQ_ROWWARP=4 GGML_CUDA_MMVQ_ROWWARP_R=2`): −1,0 ms de cómputo de la 3080, bit a bit idéntico.
  En muro no aflora: la 3080 termina antes y espera a la CPU que calcula fallos. **El camino crítico es el cálculo de fallos.**
- **3080 sola** (rama nemochonk-tier: fijado parcial R=21 GiB + cola fría por mmap con WILLNEED; `configs/R2-V-T-R21.json`):
  T2 57,3 tok/s frente a 54,7-55,3 del reparto A; prefill 4K 332 frente a 661-668; MemAvailable mín. 5,4 GiB frente a 2,8.
  No aceptada como mejor por el prefill. Lecturas frías del NVMe ~2/token a 1,75 ms cada una.
- **Prefill** (rama nemochonk-prefill): `LLAMA_PREFILL_PIPE=1` +21 % a 4K en T1 (reparto A). El reparto A a 16K va con la RX a
  54 MiB del desbordamiento: con cualquier ventana de más, el prefill cae a 80 tok/s.
- Ramas: nemochonk-opt (~/src/llama.cpp-nemo), -tier, -prefill, e **integración nemochonk-int** (~/src/llama.cpp-nemo-int).

## Ronda 4 (2026-12-29 06:00): estado

Binario integrado: `~/src/llama.cpp-nemo-int/build/bin/llama-server` (rama nemochonk-int): ROWWARP, fijado parcial,
camino rápido de CPU, fondo RX, MOE_FIRST, prefill con RX, enrutado sesgado (apagado).

- **Modelo del perfil de velocidad: IQ2_S** (`NEMO_QUANT=IQ2_S` en start.sh; decisión del 29-12: +17 % de velocidad
  por +1,4 % de PPL y −0,9 puntos de tareas). IQ3_XXS queda como perfil de calidad. Listas de IQ2_S:
  `traces/cold-IQ2_S-R21.txt`, `traces/rx-IQ2_S-R21.txt` (tools/quantlists.py, con trazas de IQ3_XXS).
- **MEJOR desde el 30-12 noche: `configs/R26-S70.json`** (= best-config.json; GATE_OK) = R25-DEC6 con
  `--moe-cache-cpu-share 0.7`; con 65K `configs/R26-C65K-S70.json` (AGENT_OK; la de `pi-nemochonk`). Control: R25-DEC6.
  Esperas de la 3080 ahora: subidas 0,32-0,35 y host 0,60-0,72 ms; en la ruta de host la CPU es la crítica.
- Anterior desde el 30-12 tarde: `configs/R25-DEC6.json` (= best-config.json; GATE_OK) = R24-DEC3 +
  `GGML_CUDA_MMVQ_SIGNS=1 GGML_CUDA_MMVQ_FIT=1 GGML_CUDA_MMVQ_PACK=1`: sesión de gate 99,8-101,5 frente a 96,2-96,7;
  runq 97,9-99,3 frente a 94,5-95,3. Con 65K: `configs/R25-C65K-DEC6.json` (AGENT_OK; la de `pi-nemochonk`).
  Control: R24-DEC3. Hay perfilador: `ncu` funciona sin root. Qué limita ahora: los expertos MoE (pasadas 1 y 2,
  ~1,9 ms frente a ~0,67 de suelo) por latencia de lanzamientos pequeños; las densas agrupadas ya van a ~528 GB/s.
  En el kernel mat-vec IQ solo gana quitar instrucciones por peso. No fiarse del microbanco de lanzamientos sueltos.
- Anterior desde el 30-12 11:40: `configs/R24-DEC3.json` (= best-config.json; GATE_OK) = R22-EMBD +
  `GGML_CUDA_MMVQ_EPI=1 GGML_CUDA_ARGMAX_FAST=1`: sesión de gate 97,7-98,0 frente a 95,5-96,2; runq 95,5-95,9 frente a
  91,8-94,5. Con 65K: `configs/R24-C65K-DEC3.json` (AGENT_OK; la que usa `pi-nemochonk`). Control: D3-C o R22-EMBD.
  Lo que queda está en el kernel mat-vec IQ2/IQ3 (327-380 GB/s frente a ~650 de q8_0): ver PLAN.md, entrada dec3.
  OJO: la igualdad greedy ya no se cumple ni dentro de una sesión (base contra base diverge): no uses check.sh como
  prueba de exactitud, usa las comprobaciones `*_CHECK` del motor. Prefill a 4K hoy 1424-1566 (anoche 1727-1740) en
  control y candidata, sin explicar (reinicio o RX a −50 mV).
- Anterior desde el 30-12 05:45: `configs/R22-EMBD.json` (GATE_OK) = R19-PF10 + `LLAMA_EMBD_POPULATE=1`
  (decodificación 94 tok/s recién arrancado). Con 65K: `configs/R22-C65K-EMBD.json` (= R20-C65K-KV2 + lo mismo).
- Anterior desde el 30-12 02:15: `configs/R19-PF10.json` (GATE_OK) = R17-PF9 +
  `LLAMA_PF8_STAGE=3 LLAMA_PF8_STAGE_MIB=64 LLAMA_PF10_PREFETCH=16`: prefill 1573-1774 en gate (+4,9 %),
  decodificación sin cambio, bit a bit idéntico, VRAM 9735 MiB. A 65K no se usa (sin ganancia y 9853 MiB).
  Con 65K de contexto (la que usa `pi-nemochonk` desde el 30-12 04:00): `configs/R20-C65K-KV2.json` = R18-C65K-R20 +
  atención dispersa en prefill e indexador rápido: turnos a 48-61K 1290-1310 tok/s (antes 1113-1162), relectura de
  61K 1482-1490; no bit a bit, sin sesgo (PLAN.md 30-12 04:00).
- Anterior desde el 30-12 02:40: `configs/R17-PF9.json` (GATE_OK) = R16-UB2K +
  `LLAMA_PREFILL_RX_XFER=1`: prefill 1511-1694 en gate, decodificación sin cambio, bit a bit idéntico. Con 65K de
  contexto: `configs/R18-C65K-R20.json` (la que usa `pi-nemochonk`; AGENT_OK): atención dispersa (+3 tok/s a
  48-61K) y 20 GiB fijados en vez de 21 (margen de RAM). 3080 a 260 W + curva de ventilador por LACT. Control: R16-UB2K.
- Anterior: `configs/R16-UB2K.json` (GATE_OK) = R15-PF6 + `-ub 2048` +
  `LLAMA_PREFILL_RX=2048` + `GGML_ALLOC_PAD_EXPS_MIB=660` (660 = mayor tensor de expertos de IQ2_S; recalcular con
  otra cuantización): prefill 1350-1497 en gate, decodificación 91-94, VRAM 3080 máx. 9643 MiB. Control: R15-PF6.
  Ahora SÍ se puede `-ub 2048`, pero solo con el relleno; caché en 5000.
- Para agentes con 65K de contexto: `configs/R16-C65K.json` (caché 4500, `-c 65536`), `tools/agent.sh R16-C65K`:
  AGENT_OK a 61K; decodificación 91 → 82 tok/s con la profundidad; MemAvailable mín. 3,4 GiB y RX 99 °C.
- Anterior: `configs/R15-PF6.json` (GATE_OK) = R14-PF5 +
  `GGML_CUDA_MMQ_IDS_BUCKETS=1 GGML_CUDA_MMQ_IDS_STREAMS=2 GGML_CUDA_MMQ_IDS_WAVES=8` (teselas de expertos por ancho,
  bit a bit idéntico): prefill 1263-1294 en gate, 1100-1109 en runq. Control: R14-PF5 (1235-1263 / 1046-1067).
  Ruido de runq entre pasadas idénticas: ±2 tok/s; no decidir con una pareja suelta. Caché >5000 MiB: rechazada.
- Anterior: `configs/R14-PF5.json` (GATE_OK) = R13-DEC2 +
  `LLAMA_PREFILL_MOE_FIRST=1 LLAMA_PREFILL_SKIP3080=1 GGML_CUDA_MMQ_IQ1M=1`: prefill 1226-1259 en gate (1075-1080 en
  runq), decodificación 93-94, VRAM 3080 máx. 9569 MiB (188 MiB libres nuevos). Control: R13-DEC2.
- Anterior: `configs/R13-DEC2.json` (GATE_OK) = R12-PFCPU +
  `LLAMA_NEMO_HC_ORDER=1 GGML_CUDA_FUSE_HC=2` (unión de hyper-connections fundida): 92,6-93,7 tok/s en runq.
  Control: R12-PFCPU (89,4-90,6).
- Anterior: `configs/R12-PFCPU.json` (GATE_OK) = R11-SSMF +
  `LLAMA_PREFILL_CPU=6 LLAMA_PREFILL_CPU_THREADS=12 LLAMA_PREFILL_NOZERO=1`: 89-91,5 tok/s en runq, sesión larga 91,
  prefill 1090-1120 en gate. Control: R11-SSMF. OJO: la RX llegó a 100 °C de unión en la puerta.
- Anterior: `configs/R11-SSMF.json` (GATE_OK) = R10-DEC-BS +
  `GGML_CUDA_SSM_FUSE=3` (prólogo y cola de la decodificación SSM fundidos): 91 tok/s en runq. Control: R10-DEC-BS (87).
- Anterior: `configs/R10-DEC-BS.json` (GATE_OK) = R9-SKIPRX + `-bs`
  (muestreo en la GPU, opción de serie): 86-90 tok/s en runq. Control: R9-SKIPRX (84-86).
- Anterior: `configs/R9-SKIPRX.json` (GATE_OK) = R8-BEST +
  `LLAMA_MOE_WILLNEED_SKIP_RX=1`: 85-88 tok/s en runq, sesión larga 91, prefill como R8. Control: R8-BEST (80-81).
- Anterior: `configs/R8-BEST.json` (pasó las puertas T3 con tools/gate.sh): R7-BEST +
  `LLAMA_PREFILL_RX_MM=1` + `LLAMA_PREFILL_RX_CHUNK=4096` (la RX usa su kernel matriz-matriz en el prefill).
  ~76-78 tok/s en runq (sesión larga 82-85), prefill 4K 681-716 en runq y 960-1090 en gate. VRAM 3080 máx. 9783 MiB:
  (obsoleto: ver R16-UB2K). Control anterior: `configs/R7-BEST.json` (prefill 574 / 680).
  Control sin RX: `configs/R6-M2-S0.json` 78 tok/s, prefill 254-283. R6-M2-S1-PF es FRÁGIL de VRAM: no la uses.
- Rechazado en la ronda 8: especulación por n-gramas (aceptación 20-25 % en texto nuevo), sembrar la caché tras el
  prefill (≤1,5 ms/token durante ~100 tokens), ordenar filas en la RX. La salida greedy NO coincide entre dos
  sesiones de servidor: la igualdad greedy solo vale dentro de una sesión (check.sh).
- Con IQ3_XXS: 3080 sola + RX + MF2 66,9 (`R5-M3-S1`); reparto A + MF2 64,3-65,4, prefill 685 (`R5-M3-A`).
- Perfil del token (IQ3_XXS, antes de MF2, 16,1 ms): cómputo 3080 9,6 (elementales 2,0; expertos 1,95 con techo
  0,7; proyecciones atención/SSM 1,9 con techo 1,3; compartido 0,72; cabeza 0,60 ya en el techo), espera CPU 3,7,
  espera subidas 1,6, host 1,2. MF2 bajó las esperas a ~2,4. Ahora el camino crítico es el cómputo de la 3080.
- La dispersión por muestra de runq es diferencia entre prompts: compara medianas y prompt a prompt.
- El prefill de runq es sensible a lo que corriera justo antes: repite antes de creer un valor raro.
- Rechazado: inserción diferida en caché (T0), share ≠ 0,5 en 3080 sola, R=23 GiB, MOE_FIRST=1, fusión de kernels.
- SEGURIDAD DE MEMORIA (hubo un OOM que tiró el escritorio del usuario): arranca servidores SOLO con ./start.sh
  (cgroup con límite de 28G, sin volcados). Nada que deje menos de 3 GiB de MemAvailable. No fijes más RAM.

## Estrategia de pruebas (de más barata a más cara; no saltar niveles)
- **T0, simulador (segundos, sin GPU):** `python3 -I tools/cfgsim.py traces/bench.trace "ESTATICAS:CACHE_MIB" ...` y tools/tracesim.py.
  Cualquier idea de reparto o política de caché pasa primero por aquí. Las políticas se ajustan con traces/train.trace y se
  evalúan con traces/bench.trace. Trazas nuevas: tools/trace.sh.
- **T1, filtro rápido (2-4 min):** C A C con la herramienta de ms/token (una carga del servidor por brazo, o un solo servidor si el
  cambio se conmuta en caliente). Métrica: ms/token y desglose por fases + estadísticas de la caché, no tok/s de un panel.
  Si el efecto no supera con claridad el ruido de las dos C, se RECHAZA y se sigue.
- **T2, tanda completa (solo lo que pasó T1):** `./runq.sh NOMBRE` (mediana de 6 × 512) en C A C, `tools/pp.sh` (prefill),
  `tools/check.sh` (igualdad greedy) y memoria (MemAvailable mínimo y swap de logs/mem-*.log).
- **T3, puertas (solo el mejor final):** contexto de 16K lleno con agujas, sesión larga (térmica de la RX), margen de RAM.

## Reglas fijas
- Una tarea de GPU a la vez: todo lo que arranque el servidor o **compile** va bajo `flock /tmp/inference-hillclimb.lock`
  (las herramientas de tools/ ya lo toman). Parar servidores por PID con ./stop.sh, nunca pkill -f.
- tools/memwatch.sh para el servidor si MemAvailable < 1200 MiB o el swap crece > 1500 MiB. No lo desactives.
- Cada cambio del motor con interruptor (variable de entorno o argumento), apagado por defecto hasta que se acepte.
- Compila incremental: `PATH=~/.local/opt/llama-toolchain/root/opt/cuda/bin:$PATH make -C build -j22 llama-server` (ver BUILD.md).
- Sin ruta absoluta del home en nada versionable. No tocar ~/.local, ~/.claude, ~/src/llama.cpp, ~/src/llama.cpp-opt ni
  ~/llm-bench/qwen4-heretic (otro proyecto). Los commits los hace el orquestador; tú deja el árbol compilando y dilo.
- `GGML_VK_AMD_PSTATE=peak` obligatorio si la RX calcula (start.sh lo pone).
- Descartado en Qwen4 y no repetir sin razón nueva: prefetch de expertos por predicción, RX con expertos intercalados,
  hilos/afinidad de serve(), omitir fallos de peso bajo. MTP aquí: rechazado (aceptación 47,5 %, se come la caché).

## DÓNDE LO DEJAMOS (29-12, 12:30; pausa para revisar la RAM en la BIOS)

Nada en marcha: sin servidores, GPU libre, ramas del motor limpias. Retomar por este orden:

1. **Si cambió algo de la RAM en la BIOS:** repetir el control (`./runq.sh R8-BEST R8-BEST`) antes de comparar nada;
   las cifras anteriores dejan de ser referencia. Anotar los tiempos nuevos en PLAN.md.
2. HECHO: R9-SKIPRX es la mejor config. Bajar el umbral `LLAMA_PREFILL_RX` a 256/512 EMPEORA (rechazado).
   prefill_4096 de runq es ruidoso (mismo R8-BEST: 961 y 759 en la misma tanda): para prefill fiarse de
   tools/gate.sh o tools/pp.py con repeticiones, no de una muestra de runq.
3. HECHO: prefill con CPU validado y fusionado (R12-PFCPU).
4. Vía grande de prefill: solapar subida PCIe y cómputo de la 3080 con búferes compactos de expertos (techo ~1700).
5. Rechazado, no repetir: especulación por n-gramas, sembrar la caché tras el prefill, orden de filas en la RX,
   módulo gpu-unlock (solo acelera FP16; nuestra carga usa kernels de enteros; riesgo con dos GPU).

Binario integrado `~/src/llama.cpp-nemo-int` (rama nemochonk-int, 928ae80) incluye todo salvo spec y k.
Scripts temporales de la sesión (ppl3.sh, neutral.txt, scripts de agentes): copia en `~/.cache/nemochonk-scratch`.
`~/.cache/nemochonk-route/base.kld` (4,5 GB) se puede borrar.
