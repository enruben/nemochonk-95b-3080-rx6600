# Engine patches (llama.cpp)

Upstream base: ggml-org/llama.cpp `fd36a77cf9f29abaabf0ab43dbd0667110077e15`.

| File | What it is |
|---|---|
| `nemochonk-int-3596a9e-full.diff` | **The engine used by `best-config.json`.** One squashed diff of the integration branch (40 commits, ~10600 lines) against the base. |
| `0001`–`0007` `*.patch` | The first rounds only, exported with `git format-patch`. Kept for history; they do **not** reproduce the current numbers. |

Every experimental feature is off by default and is switched on by an environment variable; `best-config.json` lists the ones in use.

```sh
git clone https://github.com/ggml-org/llama.cpp && cd llama.cpp
git checkout fd36a77cf9f29abaabf0ab43dbd0667110077e15
git apply /path/to/this/repo/patches/nemochonk-int-3596a9e-full.diff
```

Build flags: see `../BUILD.md` (CUDA + Vulkan in the same binary).
