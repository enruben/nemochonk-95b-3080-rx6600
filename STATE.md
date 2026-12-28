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

## Dirección (la palanca ambiciosa)
3080 como único dispositivo de cómputo con un almacén de expertos por niveles sin duplicar: caché LRU en VRAM (~5,8 GiB,
todas las capas MoE) → RAM fijada (lo que quepa con margen) → cola fría (mmap/NVMe o la VRAM de la RX como almacén).
Depende de dos cosas que se están midiendo: cuánto cuesta el tramo de la RX por token y cuánta RAM fijada cabe de verdad.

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
