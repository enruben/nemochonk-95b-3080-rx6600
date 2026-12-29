<div align="center">

# 🐡 NemoChonk on a budget

**A 95-billion-parameter model, a 10 GB graphics card, and a lot of stubbornness.**

`NemoChonk-Nano-95B-A7B` · `RTX 3080 10 GB` + `RX 6600 8 GB` · `32 GB DDR4` · patched `llama.cpp`

</div>

---

## ⚡ The numbers

| | Speed |
|---|---|
| 🗣️ **Generation** (short context) | **91–94 tok/s** |
| 🗣️ Generation at 61K tokens of context | 82–87 tok/s |
| 📖 **Reading a prompt** (4K–15K tokens) | **1,511–1,694 tok/s** |
| 📖 Reading a short prompt (1K tokens) | ~700 tok/s |
| 🧠 Context | 65,536 tokens, single user |

The model file is 34 GB. The main card has 10 GB of memory. The model does not fit — that is the whole fun.

### 📈 How we got here

```
Generation (tok/s)                        Prompt reading (tok/s)

first working config  ██████░░░░░░  42    first rounds     ██░░░░░░░░░░   330
end of round 1        ███████░░░░░  55    RX joins in      █████░░░░░░░   680
IQ3_XXS → IQ2_S       ██████████░░  78    CPU + new order  █████████░░░  1250
today                 ████████████  94    today            ████████████  1600
```

Everything was measured, not guessed: medians of six runs, controls on both sides of every candidate, and a gate with
needle-in-a-haystack retrieval up to 15K tokens before anything is called "best".

---

## 🧩 How it works

NemoChonk is a mixture-of-experts model: 28 layers with 512 experts each, and only 10 experts are used per token.
So nobody needs the whole model at once — just the right pieces, fast.

| Who | Job |
|---|---|
| 🟢 **RTX 3080** | Runs the whole dense part of the model and keeps a 5 GB cache of the most-used experts. |
| 🔴 **RX 6600** | Keeps ~6 GB of other experts and computes the 3080's cache misses over Vulkan. |
| 🔵 **Ryzen 9 5900X** | Computes the small leftovers from 21 GB of weights pinned in RAM. |
| 💾 **NVMe** | Holds the rarely used tail that does not fit anywhere else. |

Both GPUs live in the **same llama.cpp process**: CUDA and Vulkan side by side.

---

## 🙋 The honest part

- **It is IQ2_S, not IQ3_XXS.** We started on IQ3_XXS and dropped it for speed: its file (34.5 GiB) does not fit in
  32 GB of RAM, so cold experts kept being read back from disk. IQ2_S fits, and was 17 % faster on the same engine.
- **That trade costs quality.** Measured perplexity is 1.4 % worse (4.13 vs 4.08 on neutral text), and the published
  task average of the quantization drops from 85.69 to 84.77. It is a labelled lossy change, not a free lunch.
  IQ3_XXS still works on the same engine (one variable), but its speed has not been re-measured with the latest changes.
- **Speeds are single-user medians**, with reasoning switched off and greedy or default sampling. Prompt-reading
  speed depends on prompt length; decode speed drops with very long context.
- **Memory is tight.** Peak VRAM is 9.6–9.8 GB of 10, and free RAM bottoms out around 3.5 GB with the desktop running.
- **It runs hot.** After ten hours of back-to-back benchmarks the 3080 dropped off the bus (Xid 79). Its memory chips
  reach 97 °C at the stock 320 W limit even though the core reads a calm 83 °C. A 260 W cap costs no measurable speed
  and runs 6 °C cooler; the RX 6600, sitting right under the 3080, reaches 93–99 °C. Tune your fans before you copy this.
- **Not at the ceiling yet.** Our own estimate of the practical ceiling on this hardware is ~110 tok/s for generation
  and ~2,400 tok/s for prompt reading (`THEORY.md`). Those are estimates, not measurements.
- **Speculative decoding (MTP) did not help here**: 47.5 % acceptance, and the draft's memory comes out of the expert cache.

---

## 🚀 Try it

1. Build the engine: apply [`patches/`](patches/README.md) to llama.cpp and follow [`BUILD.md`](BUILD.md).
2. Put the IQ2_S GGUF of NemoChonk-Nano-95B-A7B-Preview (GSQ-RCO) where `start.sh` expects it.
3. Launch the winning configuration:

```bash
./runq.sh R17-PF9          # benchmark the current best (16K context)
./pi-nemochonk             # start the 65K-context server and open the pi coding agent on it
```

The exact launch line, with every switch, is in [`best-config.json`](best-config.json).
These settings are tuned for this exact pair of cards; other hardware will need its own lists and cache sizes.

---

## 🗺️ What's in the box

| Path | What |
|---|---|
| `best-config.json` | The current winner (`R17-PF9`) |
| `configs/` | One JSON per experiment, winners and losers alike |
| `PLAN.md` | The full lab notebook: every experiment, with numbers, verdict and reason (in Spanish) |
| `THEORY.md` | Theoretical ceilings and hardware measurements (in Spanish) |
| `STATE.md` | Short current-state summary (in Spanish) |
| `patches/` | The engine changes on top of llama.cpp |
| `tools/` | Benchmarks, gates, profilers and the memory watchdog |
| `pi-nemochonk` | Launcher: model server + pi agent in one command |

---

<div align="center">

Built with [llama.cpp](https://github.com/ggml-org/llama.cpp) 🦙 and many, many controlled experiments.

*Negative results are kept on purpose — they are the most reusable part.*

</div>
