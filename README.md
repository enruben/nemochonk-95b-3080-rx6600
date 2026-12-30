<div align="center">

# NemoChonk 95B on an RTX 3080 + RX 6600

Running `NemoChonk-Nano-95B-A7B` (34 GB, IQ2_S) on a 10 GB card with a patched llama.cpp.

`RTX 3080 10 GB` · `RX 6600 8 GB` · `Ryzen 9 5900X` · `32 GB DDR4`

</div>

---

## Results

| | Speed |
|---|---|
| **Generation**, short context | **92–95 tok/s** |
| Generation at 48K–61K tokens of context | 87–89 tok/s |
| **Prompt processing**, 4K–15K tokens | **1,576–1,774 tok/s** |
| Prompt processing, new turns at 48K–61K of context | 1,282–1,321 tok/s |
| Re-reading a full 61K-token context | 41 s |
| Context | 65,536 tokens, one user |

Each figure is the median of six runs. A configuration only becomes the reference after it beats the previous one
with controls on both sides and passes a retrieval test on documents of up to 15K tokens.

### Progress

```
Generation (tok/s)                        Prompt processing (tok/s)

first working config  ██████░░░░░░  42    first rounds     ██░░░░░░░░░░   330
end of round 1        ███████░░░░░  55    RX 6600 added    █████░░░░░░░   680
IQ3_XXS → IQ2_S       ██████████░░  78    CPU + reordering █████████░░░  1250
now                   ████████████  94    now              ████████████  1700
```

---

## How it works

NemoChonk is a mixture-of-experts model: 28 layers of 512 experts, of which 10 are used per token. The model does
not fit in the 3080, so the work is split by what each device can hold:

| Device | Role |
|---|---|
| **RTX 3080** | Runs the dense part of the model and holds a 5 GB cache of the most-used experts. |
| **RX 6600** | Holds about 6 GB of other experts and computes the 3080's cache misses, over Vulkan. |
| **CPU** | Computes the remaining misses from 21 GB of weights pinned in RAM. |
| **NVMe** | Holds the rarely used experts that fit nowhere else. |

Both GPUs run in the same llama.cpp process, with the CUDA and Vulkan backends side by side.

---

## Caveats

- **Quantization.** The project started on IQ3_XXS and moved to IQ2_S. The IQ3_XXS file (34.5 GiB) does not fit in
  32 GB of RAM, so rarely used experts were read back from disk during generation. IQ2_S fits and was 17 % faster on
  the same engine. The cost is quality: perplexity on neutral text is 1.4 % worse (4.13 vs 4.08), and the published
  task average of the quantization goes from 85.69 to 84.77. IQ3_XXS still runs on the same engine, but its speed has
  not been measured again since the switch.
- **Measurement conditions.** One user, reasoning off. Prompt processing speed depends on prompt length, and
  generation slows down with very long context. Generation is 94–95 tok/s on a freshly started server and about
  92 once it has been running for a while.
- **Exactness.** The 65K-context configuration uses sparse attention during prompt processing, so its output is
  not bit-identical to the unpatched engine: on 102 positions of a real text it picks the same token in 101, with
  no bias in the probability of the correct one. The 16K reference configuration is bit-identical.
- **Memory.** VRAM peaks at 9.6–9.8 GB of 10. Free RAM goes down to about 3.5 GB with a desktop session running.
- **Temperature.** After ten hours of continuous benchmarking the 3080 dropped off the bus (Xid 79). At the stock
  320 W limit its memory reaches 97 °C while the core reads 83 °C. Capping it at 260 W had no measurable effect on
  speed and lowered that by 6 °C. The RX 6600 sits under the 3080 and reaches 93–100 °C.
- **Ceiling.** We estimate the practical ceiling on this hardware at about 110 tok/s for generation and 2,400 tok/s
  for prompt processing (`THEORY.md`). These are estimates, not measurements.
- **Speculative decoding.** The model's MTP head was tested and rejected: 47.5 % acceptance, and the draft's memory
  comes out of the expert cache.

---

## Running it

1. Build the engine: apply [`patches/`](patches/README.md) to llama.cpp and follow [`BUILD.md`](BUILD.md).
2. Place the IQ2_S GGUF of NemoChonk-Nano-95B-A7B-Preview (GSQ-RCO) where `start.sh` expects it.
3. Start the reference configuration:

```bash
./runq.sh R24-DEC3         # benchmark the reference configuration (16K context)
./pi-nemochonk             # start the 65K-context server and open the pi coding agent on it
```

The full launch line is in [`best-config.json`](best-config.json). The settings are tuned for this pair of cards;
other hardware needs its own expert lists and cache sizes.

---

## Repository layout

| Path | Contents |
|---|---|
| `best-config.json` | The reference configuration (`R24-DEC3`) |
| `configs/` | One JSON per experiment, accepted or not |
| `PLAN.md` | Log of every experiment with numbers, verdict and reason (Spanish) |
| `THEORY.md` | Theoretical ceilings and hardware measurements (Spanish) |
| `STATE.md` | Short summary of the current state (Spanish) |
| `patches/` | Engine changes on top of llama.cpp |
| `tools/` | Benchmarks, gates, profilers and the memory watchdog |
| `pi-nemochonk` | Launcher for the model server and the pi agent |

Rejected experiments are kept in the log with their numbers.
