# exl3-metal-quant

**Bit-exact Apple Silicon Metal port of the ExLlamaV3 (EXL3) Viterbi trellis quantizer (`exl3-fast-quant`) + standalone Swift/Metal CLI.**

Zero Python, zero PyTorch, zero CUDA required — compiles in ~2 seconds with Xcode Command Line Tools and runs natively on any Apple Silicon Mac (from a base **16 GB M4 Mac mini** up to 512 GB Mac Studios).

Every Metal kernel (`K = 1..8`, `mcg` & `mul1`) is verified **100% bit-exact** (`idx_diff == 0`, `max_w_diff == 0.0`, `80/80` test cases) against an independent CPU `Float16` EXL3 Viterbi reference.

---

## Verified Benchmarks (4,608 Tiles — Matching `exl3-fast-quant` Gate 1)

| Bitwidth / Codebook | Memory Path | Apple M3 (10-core) | 16 GB Mac mini M4 (10-core) | GPU Scratch |
| :--- | :--- | ---: | ---: | ---: |
| **`K=2` `mcg`** | `device` (L2-hot) | `949.94 ms` (**4,851 tiles/s**) | **`639.50 ms` (7,206 tiles/s)** | `136.0 MiB` |
| **`K=3` `mcg`** | `device` (L2-hot) | `897.94 ms` (**5,132 tiles/s**) | **`639.99 ms` (7,200 tiles/s)** | `264.0 MiB` |
| **`K=4` `mcg`** | `threadgroup` (`≤16 KB`) | `903.43 ms` (**5,101 tiles/s**) | **`650.81 ms` (7,080 tiles/s)** | `128.0 MiB` |
| **`K=2` `mul1`** | `device` (L2-hot) | `1,499.18 ms` (3,074 tiles/s) | `1,038.97 ms` (4,435 tiles/s) | `136.0 MiB` |
| **`K=3` `mul1`** | `device` (L2-hot) | `1,381.06 ms` (3,337 tiles/s) | `979.81 ms` (4,703 tiles/s) | `264.0 MiB` |
| **`K=4` `mul1`** | `threadgroup` (`≤16 KB`) | `1,483.43 ms` (3,106 tiles/s) | `1,050.15 ms` (4,388 tiles/s) | `128.0 MiB` |

Raw logs are committed in [`proof/m3_gate1_gate2.txt`](proof/m3_gate1_gate2.txt) and [`proof/m4_mini_16gb_gate1_gate2.txt`](proof/m4_mini_16gb_gate1_gate2.txt).

At **~7,200 tiles/s** (`1.84M weights/s`) on a base **16 GB M4 Mac mini**, trellis quantization takes **~4 min for 0.6B**, **~13 min for 1.7B**, and **~33 min for 4B** models (scaling with GPU core count on Pro/Max/Ultra chips).

---

## How the Metal Port Works

- **Threadgroup vs. L2-cached `device` memory:** Apple Silicon caps `threadgroup` memory at `32 KB` per threadgroup. For `K = 4..8`, `2 × (65536 >> K) × 2 B ≤ 16 KB`, so `temp_costs` and `temp_costs_inc` live 100% in `threadgroup` memory. For `K = 1..3` (`32–128 KB`), they fall back to `device` memory — staying hot in Apple GPU L2/SLC cache.
- **Bit-packed `temp_edges` (`uchar*`):** 2 bits/edge for `K <= 2`, 4 bits/edge for `K <= 4`, 8 bits/edge for `K >= 5` — cutting memory bandwidth by 4×–8×.
- **4-wide `half2` branchless `select()`** + **skip dead pass-1 `temp_edges` writes** + **parallel `backward()` decode** + **`argmin_cost()` off-by-1 fix**.
- **Strict IEEE-754 fp16 parity:** Compiled with `MTLCompileOptions.mathMode = .safe` so `half + half` in `mcg` never silently promotes to `float32`.
- **Standard ExLlamaV3 output:** Uses exact ExLlamaV3 `tensor_core_perm`, 128-wide orthogonal Walsh-Hadamard transform, `g_scale` search, closed-form per-column `svh` refitting, and exact 16-span MSB-first + `SWAP16` `pack_trellis` into standard `.safetensors` (`trellis`, `suh`, `svh`, `mcg`/`mul1`).
- **End-to-end checkpoint verification (`Qwen2.5-0.5B` → 4-bit EXL3 `mcg`):**
  - **16 GB M4 Mac mini:** 168 layers (`1,397,760` tiles) quantized in **`281.9 s`** (`2.70 GiB` max RSS / `3.61 GiB` peak footprint, `0` swaps, `432 MB` output vs `942 MB` BF16).
  - **Apple M3:** **`375.1 s`**, identical results across M3 and M4.
  - **Independent `LinearEXL3.forward(x)` verifier (`exl3-verify-checkpoint`):** **`168/168` layers passed** (`mean cos = 0.997662`, `min cos = 0.996707`, `max relL2 = 0.08111`, `0` pack/unpack diffs).
  - **Upstream `turboderp-org/exllamav3` v1.7.0 (NVIDIA L4 CUDA) inference test:** Loaded the Metal-quantized `Qwen2.5-0.5B` checkpoint directly in `exllamav3` v1.7.0 (`6.25 s`) and generated coherent English and Python code on the first run — confirming 100% binary compatibility with upstream ExLlamaV3.
- **Hessian-calibrated `block_ldl` + `ldlq` + `post_ldlq_sv` (`--hessian-dir`):** Full Apple Accelerate (`LAPACK` `spotrf_`/`strtri_` + `cblas_sgemm`) block-LDL factorization and reverse 16-row LDLQ error feedback + Hessian-weighted `svh` refit. On correlated activation Hessians (`--self-test-ldlq`), **2-bit LDLQ (`proxy_err = 0.00468`) matches data-free 4-bit (`0.00455`)**:
  - `K=2` (`mcg`): `0.06855` → **`0.00468`** (**-93.2% error**, `0` bit diffs)
  - `K=3` (`mcg`): `0.01708` → **`0.00106`** (**-93.8% error**, `0` bit diffs)
  - `K=4` (`mcg`): `0.00455` → **`0.00028`** (**-93.9% error**, `0` bit diffs)
- **Python `ctypes` / C ABI bridge (`build/libexl3_metal.dylib` + `python/exl3_metal.py`):** Zero-dependency shared library exposing `exl3_metal_init` and `exl3_metal_quantize_tiles` so Python/PyTorch-MPS pipelines (such as `exllamav3/quantize.py`) can call the bit-exact Metal Viterbi kernel directly on macOS.

---

## Build & Run

```bash
# Build both verifier/benchmark and standalone CLI
make all

# Run Gate 1 (80/80 bit-exactness) + Gate 2 (4,608-tile throughput benchmark)
make bench

# Run end-to-end synthetic safetensors quantize + pack/unpack round-trip self-test
./build/exl3-metal-quant --self-test --bpw 4 --codebook mcg

# Run Hessian-calibrated block_ldl + LDLQ self-test (K=2, 3, 4)
./build/exl3-metal-quant --self-test-ldlq

# Smoke-test the Python ctypes Metal bridge (build/libexl3_metal.dylib)
python3 python/exl3_metal.py

# Quantize a Hugging Face safetensors model directory to standard EXL3
# (pass --hessian-dir <dir> with <prefix>.H F32 [in,in] tensors for calibrated LDLQ)
./build/exl3-metal-quant \
  --input /path/to/hf-model \
  --output /path/to/output-exl3 \
  --bpw 4 \
  --codebook mcg \
  --verify
```

---

## Credits & License

- Built on the EXL3 trellis quantization format by [turboderp-org/exllamav3](https://github.com/turboderp-org/exllamav3) and inspired by the CUDA optimizations in [MiaAI-Lab/exl3-fast-quant](https://github.com/MiaAI-Lab/exl3-fast-quant).
- Part of the [runbare](https://runbare.dev) bare-metal Apple Silicon / Linux inference ecosystem.
- Licensed under the **MIT License** (see [`LICENSE`](LICENSE)).
