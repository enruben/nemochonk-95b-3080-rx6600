# Estado para arrancar una ronda (léelo en vez de PLAN.md entero)

Actualizado: 2026-12-28, inicio de la Ronda 2. PLAN.md es el registro completo; THEORY.md, los techos y medidas de hardware.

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

## Ronda 3 (2026-12-29): resultados y dirección

Binario integrado: `~/src/llama.cpp-nemo-int/build/bin/llama-server` (rama nemochonk-int, 90ef859): ROWWARP + fijado
parcial + PREFILL_PIPE + camino rápido de CPU + fondo RX + enrutado sesgado. Todo con interruptor, apagado por defecto.

- Reparto A (mejor medida sin pérdida): `configs/R2-C-fast-cs65-pin.json` = 62,0 tok/s, prefill 4K 683 (runq).
  `LLAMA_MOE_SERVE_FAST=1` + share 0,65 + ROWWARP 4/2. Controles 57,0.
- 3080 sola (`configs/R2-V-T-R21.json`, ~57 tok/s, prefill 4K 332 en runq): encima, medido por separado y aún SIN
  combinar: fondo RX de 6 GiB (`LLAMA_MOE_RX_LIST=traces/rx-cold-6144.txt`) 59,75 vs 54,1 (ruidoso, repetir);
  ROWWARP +2,5 %; enrutado sesgado `LLAMA_ROUTE_BIAS=0.0537` 65,97 vs 56,9 (CON PÉRDIDA: PPL +0,8 %).
- Caché real 70-72 % de aciertos frente a 78 % de una LRU que insertara todo: los fallos que calcula la CPU no se
  insertan. Tras el camino rápido quedan ~0,65 ms de espera a CPU y ~1,0 ms de espera a subidas por token.
- Coste de CPU: 4,5-5 GB/s por núcleo, 35 GB/s a 10 hilos; cuello = cómputo. En servidor cada experto cuesta un
  40 % más que en microbench (hipótesis: DMA de subidas y CPU leyendo la misma RAM).
- T2 con el binario integrado (02:45, C A C A): 3080 sola + ROWWARP + SERVE_FAST = 58,8 / 57,8 (`configs/R4-M3-S0.json`);
  con fondo RX de 6 GiB = 62,45 / 62,37 / 63,25 (`configs/R4-M3-S1.json`, MEJOR 3080 sola sin pérdida; share 0,5 es el
  óptimo: 0,65 da 59,3 y 0,35 da 60,8). Reparto A integrado = 62,0-62,4, prefill 667-670 (`configs/R4-M3-A.json`).
  La dispersión por muestra de runq (55-71) es diferencia entre prompts, estable entre corridas, no ruido.
- La primera corrida tras compilar o cambiar de modelo da el prefill bajo (519 en vez de 670): repite antes de creerla.
- Rechazado en T0: inserción diferida en la caché de los fallos de CPU (0,1-0,2 ms). La lista fría cold-R21000 está
  sobreajustada a train (84 MiB/token de lecturas frías en bench frente a 27 en train).
- Hay una descarga en curso (IQ2_S, hasta ~04:00). Comprobado que NO interfiere con las medidas: se puede medir.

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
