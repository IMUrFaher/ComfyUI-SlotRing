# ComfyUI-SlotRing

[English](README.md) | [简体中文](README_CN.md)

**Slot-ring streaming weight manager and AMD Radeon AI PRO R9700 (`gfx1201`, Windows + ROCm) optimization suite for ComfyUI — delivered as a drop-in custom node with zero ComfyUI core edits.**

Keep large video diffusion models (e.g. 19.5 GB MiniMax-H3 DiT) inside a **1.5–2.0 GB** GPU slot ring instead of pinning the full model in VRAM, overlap H2D weight transfers with GPU compute, and unlock 2MP / 15s generation on a 32 GB R9700.

> Pairs natively with **[ComfyUI-SparkH3-ROCm](https://github.com/IMUrFaher/ComfyUI-SparkH3-ROCm)** for fused chunked sparse attention on MiniMax-H3.

---

## Motivation & Design Philosophy

### Universal DiT Scope & Performance Condition
**`ComfyUI-SlotRing` is designed to work on ALL block-based DiT / diffusion models in ComfyUI** (not limited to MiniMax-H3 — any model using ComfyUI's dynamic VBAR / `prefetch_queue` can attach `SlotRingEnable` to drastically reduce weight VRAM).

- **When SlotRing shines most (`T_compute > T_transfer`)**: SlotRing overlaps block `k+1` H2D weight transfer with block `k` GPU compute. As long as **per-block compute time > per-block weight transfer time**, weight transfer is completely hidden behind compute—giving you both massive VRAM savings and full GPU throughput.
- **When `T_transfer > T_compute` (transfer-bound)**: On very small resolutions, short sequences, or slow PCIe / cold disk reads where transferring a block takes longer than computing it, SlotRing still saves VRAM, but the GPU has to wait for weights. SlotRing automatically detects this at runtime and prints a rate-limited `[ring-perf]` warning (at most once per 120 s by default, configurable via `COMFY_RING_XFER_WARN_SEC`, zero log spam).

### Origin Story: 2MP / 15s on a Single 32 GB R9700
This project—together with **[ComfyUI-SparkH3-ROCm](https://github.com/IMUrFaher/ComfyUI-SparkH3-ROCm)** and **[ComfyUI-H3TEBoost](https://github.com/IMUrFaher/ComfyUI-H3TEBoost)**—started from a single urgent goal: **generating 2MP / 15s MiniMax-H3 video directly on a single 32 GB AMD Radeon AI PRO R9700 (`gfx1201`) under Windows + ROCm.**

At 2MP / 15s (~220k+ tokens), running stock ComfyUI hits two walls at once:
1. **Weight wall**: The 19.5 GB DiT model alone eats nearly two-thirds of the 32 GB card, leaving almost no room for activations and triggering severe Windows ROCm driver stalls.
2. **Activation wall**: Full-sequence `Q / K / V`, dense MLP intermediates, and the `FinalLayer` fp32 tail spike push peak VRAM far past 32 GB.

The two repositories split this problem cleanly into two cooperating layers:
- **`ComfyUI-SlotRing` (this repo — memory & activation engine)**:
  - Streams DiT weights through a fixed **1.5–2.0 GB** GPU slot ring overlapped with compute, freeing ~18 GB of VRAM before sampling even starts.
  - Provides tiered **activation peak reduction** (`act_reduce`):
    - **Lossless (`mlp`)**: Chunks the MLP and `FinalLayer` with bit-equivalent math to cut multi-GB activation spikes at zero quality cost.
    - **Slight precision trade-off for much lower VRAM + faster dense steps (`attn` / `max`)**: Streams INT8 quantized dense attention (`stream_sage`) without materializing full bf16 `Q/K/V`, and optionally host-stages `Q/X` (`max`), bringing **2MP / 15s total VRAM down to ~20 GB** on the R9700.
- **[`ComfyUI-SparkH3-ROCm`](https://github.com/IMUrFaher/ComfyUI-SparkH3-ROCm) (sparse attention engine)**:
  - Replaces dense attention on sparse steps with fused chunked-producer HIP kernels (`int8_summary` / `prev_stats`), eliminating full `Q/K/V` allocation while delivering **1.6–1.9×** faster attention at ~70.5 dB PSNR relative to unfused Spark.

---

## Highlights & Measured R9700 (`gfx1201`) Gains

| Workload (AMD Radeon AI PRO R9700 32 GB, Windows + ROCm) | Full-Resident Baseline | **With ComfyUI-SlotRing** | Improvement |
|---|---|---|---|
| **MiniMax-H3 1MP / 10s** — Cold end-to-end | 273.2 s | **171.4 s** | **−37%** |
| **MiniMax-H3 1MP / 10s** — Steady end-to-end | 245.4 s | **134.2 s** | **−45%** |
| **MiniMax-H3 1MP / 10s** — Peak VRAM (cold / steady) | 27.1 / 22.9 GB | **16.2 / 7.3 GB** | **−40% / −68%** |
| **MiniMax-H3 1MP / 10s** — Output fidelity | Baseline | **PSNR = ∞** | **Bit-exact** |
| **NVMe Weight Read (`aimdo_rocm.dll`)** | 391 MB/s (112.1 s) | **3,754 MB/s (9.4 s)** | **9.6× faster** |
| **MiniMax-H3 2MP / 15s (227k tokens)** + SparkH3-ROCm | OOM / >28 GB | **~13.2 GB active VRAM** | Fits comfortably |

### Built-in R9700 (`gfx1201`) Optimizations

1. **Slot-Ring Streaming Weight Pipeline (`1.5–2.0 GB` ring)**
   - Replaces per-block synchronous fault/copy with a fixed-size multi-slot ring buffer (e.g. 3–4 slots × 475 MB), multi-shard H2D worker threads, and fail-closed per-slot WAR (write-after-read) CUDA/HIP event gates.
   - Zero VMM churn in steady state; avoids Windows ROCm driver stalls under VRAM pressure.
2. **Automatic `gfx1201` INT8 GEMM Workaround (Zero `.venv` Edits)**
   - On RDNA4 (`gfx1201`) under Windows ROCm, `comfy_kitchen.backends.hip._use_tiled_int8` dispatches large-`M` layers to `int8_gemm_a_tiled128`, which triggers intermittent non-deterministic corruption / severe latency stalls under concurrent H2D.
   - `_slotring_boot.py` automatically detects `gfx1201` at runtime and disables `_use_tiled_int8` in-process (routing to `_C.int8_gemm`). Set `COMFY_CK_NO_TILED=0` to opt out.
3. **Async Overlapped NVMe Loader (`overlay/comfy_aimdo/aimdo_rocm.dll`)**
   - Python/safetensors opens files with `FO_SYNCHRONOUS_IO`, forcing the Windows I/O stack to serialize multi-threaded reads to queue depth 1.
   - The bundled `aimdo_rocm.dll` transparently re-opens handles via `ReOpenFile(..., FILE_FLAG_OVERLAPPED | FILE_FLAG_SEQUENTIAL_SCAN)` (lock-free 64-entry cache; `AIMDO_NO_REOPEN=1` to disable) and gates sequential prefetch before VBAR faults.
4. **MiniMax-H3 Activation Reduction & Cross-Node Hooks**
   - One-click `act_reduce` dropdown (`env` / `off` / `mlp` / `attn` / `max`) controlling chunked MLP, streaming INT8 dense attention (`sage_quant_kernel.py`), and chunked `FinalLayer` (eliminating an ~8.8 GiB fp32 tail spike at 2MP/15s).
   - Native zero-copy streaming hook for [ComfyUI-SparkH3-ROCm](https://github.com/IMUrFaher/ComfyUI-SparkH3-ROCm) fused chunked producer (`spark_attn_chunked`).

---

## Verified Compatibility

| Component | Tested Version | Notes |
|---|---|---|
| **ComfyUI** | `v0.48.2` | Windows + ROCm |
| **PyTorch (ROCm)** | `2.15.0a0+rocm10.2` | AMD Radeon AI PRO R9700 (`gfx1201`) |
| **comfy-aimdo** | `0.6.2` | Overlaid with patched `aimdo_rocm.dll` |
| **comfy-kitchen** | `0.2.43` | Automatic `gfx1201` `_use_tiled_int8` guard included |

---

## Installation

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/IMUrFaher/ComfyUI-SlotRing.git
```

No edits to ComfyUI core files, `.venv/Lib/site-packages`, or startup flags are required. Restart ComfyUI to load the nodes.
To uninstall, simply delete the `ComfyUI-SlotRing` folder.

---

## Usage

1. Insert the **Slot Ring** (`SlotRingEnable`) node after your diffusion model loader (before samplers / attention patches):
   - `enable`: `True`
   - `ring_gb`: `1.5` to `2.0` recommended (minimum 2 slots ≈ `0.93 GB`; smaller rings minimize worker lag).
   - `act_reduce`:
     - `env` (default): follows `COMFY_H3_*` environment variables and defaults
     - `off`: disable activation chunking (upstream behavior)
     - `mlp`: streaming block branch + chunked MLP (8192 rows / 1.5 GB)
     - `attn`: `mlp` + chunked streaming dense INT8 attention
     - `max`: `attn` + disable bf16 V residency & host-stage Q/X (lowest VRAM peak)
2. Workflows **without** `SlotRingEnable` connected remain on ComfyUI's stock execution path.
3. On ring startup, ComfyUI logs a concise summary line:
   ```text
   [ring] 开环：blocks=50 总权重=18.04GB 环=1.39GB（槽 475MB × 3 槽 ≈ 3 块在环）| 常驻缓冲，稳态零 VMM
   ```
4. **Live Status & Runtime Tuning**:
   - Add the **Slot-Ring Status** node, or open `http://127.0.0.1:8188/slotring/status`.
   - Switch activation policy at runtime: `curl "http://127.0.0.1:8188/slotring/tune?act=attn"`.
   - Enable verbose diagnostic logs only when needed: `COMFY_INSTR_LOG=on`.

---

## How It Works

Because ComfyUI imports `comfy.*` before custom nodes load, `_slotring_boot.py` performs an **incremental AST in-place overlay**:

- Compares top-level AST nodes of each overlay module against the live upstream file and executes **only** added or modified statements—preserving post-import bindings created by `main.py` (such as `CoreModelPatcher = ModelPatcherDynamic`) and module-level container identities.
- Installs a `sys.meta_path` finder for not-yet-imported modules, sweeps stale `from X import Y` references inside `comfy*` / `nodes` / `comfy_api*` / `comfy_aimdo*` / `comfy_kitchen*`, and re-bases subclasses whose parent class was updated.
- Never touches `main.py` or `comfy.cli_args`.
- Full environment variable reference (95+ switches, all with sensible defaults) is documented in [README_CN.md](README_CN.md#4-环境变量总表) and [`overlay/comfy/slotring_config.py`](overlay/comfy/slotring_config.py).

---

## Upgrading ComfyUI

Because `ComfyUI-SlotRing` overlays 28 modules (`comfy` core + `comfy_aimdo` + `comfy_kitchen.tensor.base`), upgrading ComfyUI across major versions may introduce upstream changes in overlaid files. Use the included read-only audit script to inspect upstream diffs:

```bash
python tools/upstream_diff.py
```

---

## License & Credits

Licensed under **GNU General Public License v3.0** (see [LICENSE](LICENSE) and [NOTICE](NOTICE)), matching upstream ComfyUI.

Built on top of [ComfyUI](https://github.com/comfyanonymous/ComfyUI), [comfy-aimdo](https://github.com/Comfy-Org/comfy-aimdo), and [comfy-kitchen](https://github.com/Comfy-Org/comfy-kitchen).
