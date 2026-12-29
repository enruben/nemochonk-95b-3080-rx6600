# Parches del motor (llama.cpp)

Exportados con `git format-patch` desde la rama `nemochonk-opt` (worktree `~/src/llama.cpp-nemo`).
Base upstream: ggml-org/llama.cpp `fd36a77cf9f29abaabf0ab43dbd0667110077e15`.

- 0001-0004: base compartida con el trabajo de Qwen4 (rama `qwen4-opt`: caché de expertos MoE, MTP, perfiles de host).
- 0005-0007: propios de NemoChonk (instrumentación, mmvq de una fila por warp para IQ2/IQ3/IQ4_XS, camino rápido de serve()).

Las opciones experimentales vienen apagadas por defecto; cada commit dice qué variable las enciende.

Aplicar:

```sh
git clone https://github.com/ggml-org/llama.cpp && cd llama.cpp
git checkout fd36a77cf9f29abaabf0ab43dbd0667110077e15
git am /ruta/a/este/repo/patches/0*.patch
```

Compilación y flags: ver ../BUILD.md.
