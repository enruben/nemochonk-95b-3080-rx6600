# NemoChonk-Nano-95B-A7B-Preview GSQ-RCO IQ3_XXS en RTX 3080 + RX 6600 (llama.cpp)

Proyecto separado del de Qwen4 (~/llm-bench/qwen4-heretic). Registro de experimentos en PLAN.md, techos en THEORY.md.

- Motor: ~/src/llama.cpp-nemo (worktree, rama nemochonk-opt). Compilar: BUILD.md.
- Modelo: ~/models/nemochonk-nano-95b-a7b/ (34,5 GiB + cabeza MTP 3,3 GiB).
- Arnés: `python3 mk.py NAME args...` → configs/NAME.json; `./runq.sh NAME...` (bench de la skill, mediana de 6, bloqueo
  /tmp/inference-hillclimb.lock compartido con todo el equipo); `tools/pp.sh NAME -- args` (prefill 1K-8K);
  `tools/check.sh` + `tools/greedy.py` (salida greedy y comparación); `tools/prof.sh`.
- start.sh exporta GGML_VK_AMD_PSTATE=peak (sin él la RX corrompe la salida) y arranca tools/memwatch.sh, que para el
  servidor si MemAvailable < 1200 MiB o el swap crece > 1500 MiB.
- Nada versionable lleva la ruta absoluta del home (hook tools/pre-commit).

## Reproducir

Los cambios al motor están en `patches/` (aplicar sobre llama.cpp `fd36a77`, ver patches/README.md).
Configuración ganadora en `best-config.json`; registro completo de rondas en PLAN.md.
