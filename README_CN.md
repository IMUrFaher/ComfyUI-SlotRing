# ComfyUI-SlotRing

[English](README.md) | [简体中文](README_CN.md)

槽环（slot-ring）流式权重管理与 AMD Radeon AI PRO R9700（`gfx1201`，Windows + ROCm）专项优化插件，以 ComfyUI 自定义节点形式交付。

- **安装**：`git clone https://github.com/IMUrFaher/ComfyUI-SlotRing.git` 放入 `ComfyUI/custom_nodes/`；无需修改 ComfyUI 源码、`.venv` 或启动脚本。
- **卸载**：删除本目录即可。
- **自动 `gfx1201` INT8 绕过**：`_slotring_boot.py` 在检测到 AMD `gfx1201`（R9700 / RX 9070 系列）时，自动在进程内禁用 `comfy_kitchen.backends.hip._use_tiled_int8` 并改走 `_C.int8_gemm`（零 `.venv` 修改；如需关闭设 `COMFY_CK_NO_TILED=0`）。
- **配套稀疏注意力节点**：配合 **[ComfyUI-SparkH3-ROCm](https://github.com/IMUrFaher/ComfyUI-SparkH3-ROCm)** 可在 MiniMax-H3 2MP/15s 上启用融合分块稀疏注意力。

---

## 设计思路与理念

### 面向所有 DiT 模型的通用定位与性能前提
**`ComfyUI-SlotRing` 的目标并不是只服务 MiniMax-H3，而是希望能够套用到所有基于块状（DiT）结构的扩散模型上**——只要模型走 ComfyUI 的动态 VBAR / `prefetch_queue` 路径，串联 `SlotRingEnable` 就能把整模型权重常驻显存压到 1.5–2.0 GB 的小槽环里，显著节省显存。

- **发挥最大效能的核心前提（单块计算时间 > 单块搬运时间）**：槽环用「算第 $k$ 块的同时后台搬第 $k+1$ 块」来隐藏搬运延迟。只要 **单块计算耗时 > 单块 H2D 搬运耗时**，搬运开销就能被计算完全掩盖，既省显存又不掉速。
- **搬运瓶颈自动提示（不刷屏）**：如果分辨率很小、序列很短或处于冷盘/慢速总线导致 **单块搬运耗时 > 单块计算耗时**，槽环依然能省显存，但 GPU 会出现等搬运的空转。插件内置了零额外同步开销的检测：一旦发现中位搬运耗时大于单块纯计算耗时，会在控制台打印 `[ring-perf]` `WARNING` 提示，并默认每 `120s` 最多打印一次（`COMFY_RING_XFER_WARN_SEC` 可调，设为 `0` 关闭），不会刷屏。

### 最初动因：单卡 32 GB R9700 跑通 2MP / 15s
本项目与 **[ComfyUI-SparkH3-ROCm](https://github.com/IMUrFaher/ComfyUI-SparkH3-ROCm)**、**[ComfyUI-H3TEBoost](https://github.com/IMUrFaher/ComfyUI-H3TEBoost)** 最初的出发点非常明确：**在单张 32 GB 的 AMD Radeon AI PRO R9700（`gfx1201`，Windows + ROCm）上直接跑通 2MP / 15s 的 MiniMax-H3 视频。**

在 2MP / 15s（约 22 万+ tokens）下，直接跑上游默认路径会同时撞上两堵显存墙：
1. **权重墙**：19.5 GB 的 DiT 权重常驻显存，留给激活的空间所剩无几，在 Windows ROCm 下极易触发驱动卡顿或 OOM。
2. **激活峰值墙**：整张 bf16 `Q / K / V`、MLP 宽中间张量以及末尾 `FinalLayer` 的 fp32 尖峰会把峰值显存直接顶穿 32 GB。

因此两个仓库按职责解耦协作，用极小的精度代价换取显存与速度的双向突破：
- **`ComfyUI-SlotRing`（本仓库：权重流式调度 + 激活峰值削减）**
  - 把 DiT 权重收进固定 **1.5–2.0 GB** 的多槽环形显存缓冲，多线程 H2D 搬运与 GPU 计算重叠，先腾出 ~18 GB 显存空间。
  - 提供分档的 **激活削减策略（`act_reduce`）**：
    - **无损档（`mlp`）**：MLP 与 `FinalLayer` 分块计算，数值与上游一致，零画质损失削掉数 GB 激活尖峰；
    - **轻微有损 + 提速降显存档（`attn` / `max`）**：引入 INT8 流式稠密注意力（`stream_sage`）跳过整张 `Q / K / V` 分配，并在 `max` 档进一步将 `Q / X` 走宿主暂存，最终把 **2MP / 15s 的整机显存占用压到最低 ~20 GB 左右**，在 R9700 上稳定跑通。
- **[`ComfyUI-SparkH3-ROCm`](https://github.com/IMUrFaher/ComfyUI-SparkH3-ROCm)（稀疏注意力计算加速）**
  - 在采样稀疏步接管注意力计算，通过自编译的融合分块产流 HIP 核（`int8_summary` / `prev_stats`）在继续削减激活峰值的同时带来 **1.6–1.9×** 的计算加速（相对非融合基线 PSNR ~70.5 dB）。

---

## R9700（`gfx1201`）实测收益

| 测试项（Radeon AI PRO R9700 32 GB，Windows + ROCm） | 全驻留基线 | **启用 ComfyUI-SlotRing** | 变化 |
|---|---|---|---|
| MiniMax-H3 1MP / 10s 冷轮端到端 | `273.2 s` | **`171.4 s`** | **−37%** |
| MiniMax-H3 1MP / 10s 稳轮端到端 | `245.4 s` | **`134.2 s`** | **−45%** |
| MiniMax-H3 1MP / 10s 显存峰值（冷 / 稳） | `27.1 / 22.9 GB` | **`16.2 / 7.3 GB`** | **−40% / −68%** |
| MiniMax-H3 1MP / 10s 数值一致性 | 基线 | **PSNR = ∞** | 逐字节一致 |
| QLC NVMe 读盘吞吐（`aimdo_rocm.dll`） | `391 MB/s`（`112.1 s`） | **`3,754 MB/s`（`9.4 s`）** | **9.6× 提速** |
| MiniMax-H3 2MP / 15s（227k tokens）+ SparkH3-ROCm | 爆显存 / >28 GB | **总活跃显存 ≈ 13.2 GB** | 稳定运行 |

---

## 1. 用法

在工作流里将 **Slot Ring（槽环开关）** 节点串到模型后（`enable=True`，`ring_gb` 建议 `1.5~2.0`）。环仅对串联该节点的模型生效；未串联的工作流走上游默认路径。

开环时默认日志会保留开环摘要行：

```text
[ring] 开环：blocks=50 总权重=18.04GB 环=1.39GB（槽 475MB × 3 槽 ≈ 3 块在环）| 常驻缓冲，稳态零 VMM
```

- 默认仅保留开环摘要行与 ERROR 告警；需要完整插桩日志时设 `COMFY_INSTR_LOG=on`。
- 状态查看：添加 **Slot-Ring Status** 节点，或访问 `http://127.0.0.1:8188/slotring/status`。

### 激活削减开关（`act_reduce`，`enable=True` 时生效）

节点上的 `act_reduce` 下拉框统一控制 H3 激活削减策略（`comfy/slotring_h3.py:apply_activation_policy`）：

| 值 | 作用 | 说明 |
|---|---|---|
| `env`（默认） | 跟随 `COMFY_H3_*` 环境变量与默认值 | 默认入口 |
| `off` | 关闭激活削减（MLP 密集、注意力 stock） | 与上游一致 |
| `mlp` | 流式块分支 + MLP 分块（8192 行 / 1.5 GB）+ 注意力 stock | 数值与上游一致 |
| `attn` | 在 `mlp` 基础上启用稠密 INT8 注意力分块产流 | 显著降低 QKV 峰值 |
| `max` | 在 `attn` 基础上禁用 V 常驻 bf16，Q/X 走宿主暂存 | 最低激活峰值 |

运行时切换：`curl "http://127.0.0.1:8188/slotring/tune?act=attn"`。

---

## 2. 工作原理与覆盖范围

ComfyUI 在 `main.py` 启动阶段已导入大部分 `comfy.*` 模块，因此自定义节点加载时通过 `_slotring_boot.py` 做两件事：

1. **增量 AST 原地覆盖**：对比 overlay 与上游模块顶层 AST，仅执行新增或有差异的顶层语句，保留运行期已经建立的绑定（例如 `main.py` 对 `CoreModelPatcher = ModelPatcherDynamic` 的赋值）及模块级容器身份；
2. **补齐引用与延迟加载**：为尚未导入的模块挂载 `sys.meta_path` finder，替换 `comfy*` / `nodes` / `comfy_api*` / `comfy_aimdo*` / `comfy_kitchen*` 命名空间内的旧引用，并重建已继承旧基类的子类。

### 覆盖的模块（28 个）

| 来源 | 数量 | 模块 |
|---|---|---|
| ComfyUI 核心 | 21 | `instr_log` `ldm.minimax.model` `memory_management` `model_management` `model_patcher` `model_prefetch` `ops` `pinned_memory` `sd1_clip` `seq_prefetch` `storage` `utils` + 9 个 `slotring_*` 模块（`cache/config/core/evict/fastread/guard/h3/hostpin/vram`） |
| comfy-aimdo | 6 | `control` `host_buffer` `model_vbar` `torch` `vram_buffer` `_lock` |
| comfy_kitchen | 1 | `tensor.base` |

- `model_management` / `model_patcher` / `pinned_memory` / `utils` / `sd1_clip` 在节点加载期即挂载（bootstrap），其余模块在 `SlotRingEnable` 执行时挂载。
- `comfy.cli_args` 与 `main.py` 不做覆盖。
- `comfy_aimdo.control` 通过改写 `__file__` 指向插件目录，随包加载同目录的 `aimdo_rocm.dll`（内含 Windows `ReOpenFile(..., FILE_FLAG_OVERLAPPED | FILE_FLAG_SEQUENTIAL_SCAN)` 异步句柄补丁，设 `AIMDO_NO_REOPEN=1` 可关闭）。

### 关键稳定性与正确性机制

- **槽位 WAR fail-closed**：退役最老槽前必须持有且同步 `done[i]` 计算完成事件，凭据缺失或异常时拒绝退役并重试，超阈值报错而不静默覆写。
- **多片搬运流串联**：`pin_modules` 并发分片时取首个非空搬运流并串联全部其余非空流，避免 shard 0 驻留（返回 `None`）时漏等其余分片的 H2D 完成。
- **工人流按设备复用**：`_RING_WORK_STREAMS` 按设备缓存工人 CUDA/HIP 流，消除每前向建流造成的线程与句柄泄漏。
- **环图隔离 `malloc_graph`**：环图执行期间默认关闭 `comfy_aimdo.malloc_graph`（`COMFY_RING_MALLOC_GRAPH=1` 可显式打开），并在环缓冲分配与 `empty_cache` 处包裹 `pause_malloc_graph`。
- **定时栈转储默认关闭**：`COMFY_DUMP_EVERY` 默认为 `0`，避免 CPython 3.12 下 `faulthandler.dump_traceback_later` 无 GIL 扫栈触发 `0xC0000005`；仅排查死锁时显式设置秒数。

---

## 3. 运行环境与依赖

当前验证通过的环境：

| 组件 | 版本 | 说明 |
|---|---|---|
| ComfyUI | `v0.48.2` | Windows + ROCm |
| PyTorch | `2.15.0a0+rocm10.2` | AMD Radeon AI PRO R9700 (`gfx1201`) |
| comfy-aimdo | `0.6.2` | 提供 VBAR / 物理页池 / host_buffer 基础能力 |
| comfy-kitchen | `0.2.43` | 自动在 `gfx1201` 上绕过 `_use_tiled_int8` |

> **`gfx1201` INT8 内核说明**：在 `gfx1201` 上，`_C.int8_gemm_a_tiled128`（`gemm_int8_dual_m_tiled_kernel`）在高 `M` 并发 H2D 下存在偶发非确定竞争与显著性能退化。本插件在 `_slotring_boot.py` 中已自动于进程内关闭 `_use_tiled_int8` 并改走 `_C.int8_gemm`，无需修改 `.venv` 内的 `comfy_kitchen`；如需恢复上游默认路径可设环境变量 `COMFY_CK_NO_TILED=0`。

---

## 4. 环境变量总表

所有插件内变量统一在 [`overlay/comfy/slotring_config.py`](overlay/comfy/slotring_config.py) 的 `KNOWN` 表登记，并通过 `slotring_config.env(name, default)` 读取（进程内缓存一次）。正常使用无需在启动脚本里配置任何变量。

### 环核心

| 变量 | 默认 | 作用 |
|---|---|---|
| `COMFY_RING_ACT_GB` | `0` | 环内活动集预算（实验） |
| `COMFY_RING_ALL` | `0` | 对所有模型强制开环（调试） |
| `COMFY_RING_CACHE_FLOOR_GB` | `4` | requant 宿主缓存下限 GB（低于则 LRU 驱逐） |
| `COMFY_RING_CACHE_TARGET_GB` | `floor+4` | requant 宿主缓存目标 GB |
| `COMFY_RING_COPYBACK` | `0` | 槽切片二次拷贝到固定池缓冲（调试） |
| `COMFY_RING_DIAG` | `0` | 缓存/键诊断日志 |
| `COMFY_RING_DIRECT_H2D` | `0` | 直连 H2D（绕过中转） |
| `COMFY_RING_EVICT_MODE` | `unpinonly` | 退役方式：`unpinonly` / `full` |
| `COMFY_RING_EVICT_SYNC` | `0` | 退役前附加整设备同步（调试） |
| `COMFY_RING_EV_RESET` | `0` | 前向起点清空事件表（调试） |
| `COMFY_RING_FIT` | `1.15` | 槽容量估算安全系数 |
| `COMFY_RING_FREE_FLOOR_GB` | `6` | 装载前保留的可用显存下限 GB |
| `COMFY_RING_FWD_FLUSH` | `0` | 前向起点强制冲刷尾块模式（0=关，调试） |
| `COMFY_RING_GB` | `0` | 环总字节上限 GB（节点的 `ring_gb` 参数会覆盖它） |
| `COMFY_RING_KEEP_RING_MODELS` | `1` | 跨轮保留环模型登记 |
| `COMFY_RING_KEYLOG` | `0` | 缓存键命中日志 |
| `COMFY_RING_LEAD_LOG` | `0` | 工人前瞻进度日志 |
| `COMFY_RING_MALLOC_GRAPH` | `0` | 环图下是否启用 `malloc_graph`（0=禁用） |
| `COMFY_RING_MEMSNAP` | `1` | 步末显存快照记账 |
| `COMFY_RING_MIN_GB` | `0` | 模型权重小于此值不开环 |
| `COMFY_RING_NOEV` | `0` | 关闭逐块计时事件探针（不影响 `done[]` 退役凭据） |
| `COMFY_RING_NO_REUSE` | `0` | 禁用跨步环缓冲复用（调试） |
| `COMFY_RING_NO_STREAM` | `0` | 工人流退回当前流（调试） |
| `COMFY_RING_NO_SUPPRESS` | `0` | 禁用块内抑制 `wait_copy_stream`（调试） |
| `COMFY_RING_PACER` | `0` | 环模式下是否启用节流器（默认关） |
| `COMFY_RING_PIN` | `1` | 权重源钉入 pinned 宿主缓冲 |
| `COMFY_RING_PIN_SRC` | `1` | 环 pin 源预转换开关 |
| `COMFY_RING_PREWAIT` | `1` | 搬运前挂载槽位 WAR 预等待事件 |
| `COMFY_RING_RAM_FLOOR_GB` | `8` | 保留他阶段权重的宿主内存下限 GB |
| `COMFY_RING_REQUANT_MATCH` | `1` | 启用一次性 LoRA/lowvram requant 宿主缓存 |
| `COMFY_RING_RESOLVE_CACHE` | `0` | 按目标切片指针缓存模块解析结果（实验） |
| `COMFY_RING_SENTINEL` | `0` | 同步式槽首尾 CRC 哨兵（破坏流水，仅调试） |
| `COMFY_RING_SHARDS` | `2` | 工人分片搬运线程数（设为 `1` 则单分片执行） |
| `COMFY_RING_SLACK_TRIM_GB` | `6` | 步首分配器空闲段回收阈值 GB |
| `COMFY_RING_SLOTS` | `0` | 强制指定槽数（0=按预算自动计算） |
| `COMFY_RING_SLOW_SYNC` | `0` | 慢路前整设备同步（调试） |
| `COMFY_RING_SOLO_SLOTS` | `0` | 独立槽张量分配模式（实验） |
| `COMFY_RING_SRC_LOG` | `0` | 搬运源诊断日志 |
| `COMFY_RING_SYNC_POP` | `0` | 快路 pop 后整设备同步（调试） |
| `COMFY_RING_VBAR_FREE` | `1` | 环下空闲时释放 VBAR 页 |
| `COMFY_RING_VBAR_RESET` | `1` | 非环模型装载时重置 VBAR 水位 |
| `COMFY_RING_VERIFY_SLOT` | `0` | 零同步 GPU 槽权重算前/算后指纹校验（仅调试） |
| `COMFY_RING_WARM_WAIT` | `0` | 首块前等待预填满环（调试） |
| `COMFY_RING_XFER_WARN_SEC` | `120` | `[ring-perf]` 搬运大于计算告警的限流冷却秒数（`0`=关闭） |

### 预取 / 流水线 / 驻留与驱逐

| 变量 | 默认 | 作用 |
|---|---|---|
| `COMFY_BATCH_FAULT` | `1` | 批量 fault 签名优化 |
| `COMFY_CAST_CACHE` | `0` | 小权重稳定地址缓存（实验） |
| `COMFY_CAST_SLOTS` | `0` | 非环 cast 缓冲槽数（0=自动） |
| `COMFY_DEFER_UNCAST_UNPIN` | `1` | uncast 的 unpin 延后到空闲 |
| `COMFY_FREE_SYNC` | `0` | 释放锁页缓冲前整卡同步 |
| `COMFY_KEEP_PINNED` | `0` | 解 pin 不拆页（全驻留旧模式，与环互斥） |
| `COMFY_LOOKAHEAD` | `1` | 非环预取前瞻块数 |
| `COMFY_MEM_FIX` | `1` | 装载预算修正与 requant 缓存收尾释放 |
| `COMFY_NO_RESIDENT` | `0` | 关闭驻留判决（调试） |
| `COMFY_NO_STEAL` | `0` | 禁止抢占他模型 pin 页 |
| `COMFY_NO_WAR` | `0` | 禁用非环槽流 WAR 边（调试，不建议） |
| `COMFY_PAR` | `1` | 4–8 模块块并行分片 cast（环与非环均适用） |
| `COMFY_PAR_SERIAL` | `0` | 并行分片强制串行（对照） |
| `COMFY_PHASE_EXCLUSIVE` | `1` | 装载当前阶段前驱逐他阶段权重 |
| `COMFY_PIN_PARAMS` | `1` | 参数张量走 pin 流水 |
| `COMFY_PIN_PY_READ` | `0` | pin 填充走 Python readinto（0=走 C 读取器） |
| `COMFY_PIN_STORE_SIG` | `1` | pin 后保存页签名供驻留判决 |
| `COMFY_PIPE_DEPTH` | `2` | 非环流水节流深度 |
| `COMFY_PIPE_PACER` | `1` | 非环流水节流开关 |
| `COMFY_POOL_DRAIN` | `1` | 空闲时归还 aimdo 物理页池 |
| `COMFY_POOL_PREFILL` | `0` | 启动时预填页池 |
| `COMFY_PRELOAD_QUEUE` | `0` | 整队列预搬（与环互斥） |
| `COMFY_PRESSURE_FLOOR_GB` | `2` | 显存压力驱逐下限 GB |
| `COMFY_RESIDENT_TRUTH` | `0` | 改用页表位判驻留（默认 0 按签名判） |
| `COMFY_SIG_CLEAR_FREE_GB` | `0.0` | free 低于该值清签名（0=不清） |
| `COMFY_TE_RESIDENT` | `1` | 环图内 TE 优先常驻 |
| `COMFY_TE_FULL_PRECISION_MM` | `0` | TE 强制全精度矩阵乘 |
| `COMFY_TRIM_AT_POP` | `0` | pop 后裁剪多余槽 |
| `COMFY_UNPIN_M` | `0` | 延迟 unpin 窗口大小（0=自动） |
| `COMFY_UNPIN_WM_KEEP` | `1` | unpin 保持 VBAR 水位线 |
| `COMFY_VBAR_RESET_ALL` | `1` | 非环模型重置 VBAR 水位 |
| `COMFY_WIN_KEEP_BLOCKS` | `4` | 滑动窗口保留块数 |
| `COMFY_WIN_RELEASE` | `0` | 每块释放已退役块 |
| `COMFY_WM_RESTORE` | `1` | 恢复被压低的 VBAR 水位线 |

### H3 流式与读盘加速

| 变量 | 默认 | 作用 |
|---|---|---|
| `COMFY_H3_ATTN_CHUNK` / `_QB` / `_SUB` | `8192` / `16384` / `2048` | H3 注意力分块参数 |
| `COMFY_H3_ATTN_STREAM` / `_STREAM_DENSE` | `1` / `0` | H3 注意力分块产流 / 稠密 INT8 产流 |
| `COMFY_H3_ATTN_Q_HOST` / `_V_HOLD` / `_X_HOST` | `0` / `1` / `0` | Q/V/X 激活宿主暂存策略 |
| `COMFY_H3_MLP_CHUNK` / `_BUDGET_GB` | `8192` / `1.5` | H3 MLP 分块 token 数与触发显存门槛 |
| `COMFY_H3_MLP_HOST` / `_PIN` / `_DEBUG` | `0` / `0` / `0` | MLP 中间量宿主暂存与调试 |
| `COMFY_H3_EMPTY_CACHE` / `_EMPTY_EVERY` / `_GC_FREE_GB` / `_TRIM_STEP` | `0` / `0` / `6` / `0` | 分配器空闲段回收策略 |
| `COMFY_H3_QKV_CHUNK` / `_STREAM_FOLLOW_RING` / `_PHASE` / `_ATTN_DEBUG` | `0` / `0` / `0` / `1` | QKV 分块与诊断开关 |
| `COMFY_FAST_LOAD` / `_CHUNK_MB` / `_MAX_GB` | `1` / `64` / `8` | 顺序大块读开关、块大小与文件上限 |
| `COMFY_FAST_READ` / `_THREADS` | `1` / `8` | C 读取器多线程快读开关与线程数 |
| `COMFY_SEQ_PREFETCH` / `_THREADS` | `1` / `2` | 顺序预热开关与线程数 |

### 日志与诊断（默认均静默或关闭）

| 变量 | 默认 | 作用 |
|---|---|---|
| `COMFY_INSTR_LOG` | `off` | `off` 只留开环行 + ERROR；`on` 全放行；`silent` 全静音 |
| `AIMDO_C_LOG` | `error` | aimdo C 层日志级别；`auto` 交回 `--verbose` |
| `COMFY_DUMP_EVERY` | `0` | 定时全线程栈转储周期（秒；`0`=关闭，仅查死锁时开启） |
| `COMFY_BLK_TRACE` / `_N` / `COMFY_PROF_AT` | `0` / `10` / `-1` | 块内 CUDA 事件 trace / 单块 profile |
| `COMFY_CK_NO_TILED` | 自动（`gfx1201` 启用） | 设为 `0` 可恢复上游 `comfy_kitchen._use_tiled_int8` |
| `AIMDO_NO_REOPEN` | `0` | 设为 `1` 可关闭 `aimdo_rocm.dll` 的 `ReOpenFile(OVERLAPPED)` |
| `COMFY_CAST_DIAG` / `COMFY_CREAD_TRACE` / `COMFY_DB` / `COMFY_GIL_PROBE` / `COMFY_TRACE` / `COMFY_TRACE_EVERY` / `COMFY_VHASH` / `COMFY_VHASH_DIR` / `COMFY_SWITCH_INTERVAL` / `COMFY_WPTR_OVL` | 均为关 | 排查期细粒度诊断开关 |

---

## 5. H3 扩展与跨节点集成协议

### 5.1 Spark-H3 融合分块产流接入（`overlay/comfy/slotring_h3.py`）
- `_override_attention_bthd` 检测到 [ComfyUI-SparkH3-ROCm](https://github.com/IMUrFaher/ComfyUI-SparkH3-ROCm) 挂入的 `spark_patch.run_chunked` 且 `chunk_mode != "off"` 时，以 64-对齐分块流式调用融合分块核，全程不分配整张 Q/K/V；`qkv_proj / out_proj` 通过 `_prepared` 块外提升，输出分块原地加回 `x`。
- `_stream_attention_plan` 将 Spark 热身稠密步与 `dense_blocks` 路由到 `stream_sage`。
- `_sage_kernel()` 向上遍历 1–5 级目录加载节点根目录的 `sage_quant_kernel.py`（实测 2MP/15s Step 1 稠密步由 720s 降至 639s）。
- `overlay/comfy/ldm/minimax/model.py` 已将 `FinalLayer.forward` 改为分块计算（消除 2MP/15s 末尾 ~8.8 GiB fp32 尖峰），并在 `stream_sage` 分支前初始化 `_tr`。
- `_hoist_linear` 带有 `"forward" in mod.__dict__` 保护，防止对模块实例覆写 `forward` 的外部补丁被权重提升静默绕过。

---

## 6. 已知限制

- **随 ComfyUI 升级同步**：覆盖模块在升级 ComfyUI 或 `comfy-aimdo` 后可能与上游产生差异，可使用 `python tools/upstream_diff.py` 对照更新。
- **编辑生效位置**：安装本节点后，被覆盖的 28 个模块从本目录 `overlay/` 加载，直接修改 ComfyUI 核心目录里的同名文件不会生效。
- **启动时机约束**：覆盖依赖 ComfyUI 默认加载顺序（在 `comfy.*` 导入后、首个任务执行前完成替换）。
- **`main.py` 与 `comfy.cli_args` 不可覆盖**：两者分别属于 `__main__` 和启动参数解析期，不在 overlay 范围内。

---

## 7. 开源许可

本项目采用 **GNU General Public License v3.0**（见 [LICENSE](LICENSE) 与 [NOTICE](NOTICE)），与上游 ComfyUI 保持一致。
