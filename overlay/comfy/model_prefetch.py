import logging
import os
import queue
import threading
import concurrent.futures
import warnings
import weakref

import comfy_kitchen as ck
import torch

import comfy_aimdo.host_buffer
import comfy_aimdo.malloc_graph
import comfy_aimdo.model_vbar
import comfy_aimdo.torch
from comfy.cli_args import args
import comfy.memory_management
import comfy.model_management
import comfy.ops
from comfy.quant_ops import QuantizedTensor

# 日志闸门：本项目的插桩日志默认全部静音，日志里只剩上游 ComfyUI 自己的输出；
# 顺带把 C 层（aimdo DLL）的级别按 AIMDO_C_LOG 设好（默认 error）。两个开关的
# 取值与理由见 comfy/instr_log.py 的模块注释。COMFY_INSTR_LOG=on 可全放行。
import comfy.instr_log
import comfy.slotring_config as slotring_config

# 环状态机/工人/DB/预算/延迟 unpin 全部住在 comfy.slotring_core.py；这里
# re-export 维持既有引用面（留居钩子、mm/ops、slotring_guard、节点状态路由）。
# 运行期重绑定名【不】re-export（from-import 拿到的是旧值）：
#   RING_ON/RING_GB/_RING_BUDGET/PRELOAD_QUEUE（节点 arm() 写 comfy.slotring_core.X）、
#   _RING_PIN_POOL/_VHASH（搬移侧函数重建，无外部读取者）。
from comfy.slotring_core import (  # noqa: F401
    CAST_SLOTS,
    KEEP_PINNED,
    LOOKAHEAD,
    NO_WAR,
    PIPE_DEPTH,
    PIPE_PACER,
    POOL_PREFILL,
    QUEUE_DEPTH_EVENTS,
    TRIM_AT_POP,
    UNPIN_M,
    WIN_KEEP_BLOCKS,
    WIN_RELEASE,
    WM_RESTORE,
    _BLK_BUDGET,
    _PENDING_UNPIN,
    _QUEUE_DB,
    _RING_ALL,
    _RING_DB,
    _RING_DECISION_SEEN,
    _RING_LOCK,
    _RING_MIN_BYTES,
    _RING_MODELS,
    _RING_MODELS_LOCK,
    _RING_PAGE,
    _RING_PIN_POOL_LOCK,
    _RING_PIN_SRC_ON,
    _RING_SHARD_STREAMS,
    _RING_ST,
    _RingQueue,
    _SLOT_STREAMS,
    _SLOT_STREAM_EV,
    _VHASH_ON,
    _WIN_SPANS,
    _WIN_ST,
    _budget_emit,
    _budget_tail,
    _db_collect,
    _db_issue_next,
    _force_land_pending_unpins,
    _land_pending_unpins,
    _prefill_page_pool,
    _preload_queue,
    _proc_counts,
    _purge_pending_unpin_for,
    _queue_state,
    _record_depth_event,
    _ring_block_info,
    _ring_claim,
    _ring_decision,
    _ring_evict_oldest,
    _ring_evict_ready,
    _ring_failed,
    _ring_finish,
    _ring_mod_bytes,
    _ring_model_refresh,
    _ring_model_register,
    _ring_models_live,
    _ring_pin_copy,
    _ring_pin_now,
    _ring_pin_pool,
    _ring_pin_sources,
    _ring_pop,
    _ring_war_miss,
    _ring_worker,
    _setattr_flag,
    _slotring_chained,
    _slotring_pop_impl,
    _slotring_queue_owned,
    _unpin_now,
    _vhash_dump,
    _win_log_if_due,
    _win_note_block,
    _win_release,
    defer_module_unpin,
    ring_accounting,
    ring_finalize,
    ring_is_active,
    ring_models_summary,
)

PREFETCH_QUEUES = []
GRAPH_WARMED_MODULES = weakref.WeakSet()
GRAPH_CAPTURE_STREAMS = {}
MALLOC_GRAPHS = {}
MALLOC_GRAPH_BREAKS = 0
MALLOC_GRAPH_ROGUES = 0
MALLOC_GRAPH_USED = False

# ---- 非 opt-in 队列必须走上游实现（节点语义的边界） ------------------------
# 环只接管被节点标记过的模型：make_prefetch_queue 把 transformer_options 里的
# "slotring" 记在队列上。没标记的队列（文本编码器、没串节点的 DiT 等）必须保持
# 上游语义——本文件重写过的 prefetch_queue_pop 在非环路径上没有走上游那套 block
# 做法：把上游源码 exec 进一个私有命名空间（路径由 _slotring_boot 在改写前记在
# _slotring_up_path），委托时用上游自己的 pin/cleanup；图/队列状态别名回活模块，
# 保证 malloc graph 与队列登记一致。
_SLOTRING_UP = None
try:
    _up_path = globals().get("_slotring_up_path")
    if _up_path and os.path.isfile(_up_path) and os.path.abspath(_up_path) != os.path.abspath(__file__):
        _up_src = open(_up_path, encoding="utf-8").read()
        if "def prefetch_queue_pop" in _up_src and "def pin_modules" in _up_src:
            import types as _types_up
            _up_mod = _types_up.ModuleType("_slotring_upstream_prefetch")
            _up_mod.__file__ = _up_path
            exec(compile(_up_src, _up_path, "exec"), _up_mod.__dict__)
            _up_mod.GRAPH_WARMED_MODULES = GRAPH_WARMED_MODULES
            _up_mod.GRAPH_CAPTURE_STREAMS = GRAPH_CAPTURE_STREAMS
            _up_mod.MALLOC_GRAPHS = MALLOC_GRAPHS
            _up_mod.PREFETCH_QUEUES = PREFETCH_QUEUES
            _SLOTRING_UP = _up_mod
except Exception as _e_up:
    logging.warning("[slotring] upstream prefetch fallback unavailable: %r", _e_up)

def _malloc_graph_break():
    global MALLOC_GRAPH_BREAKS
    MALLOC_GRAPH_BREAKS += 1
    logging.debug("Comfy model compiler graph break")

def malloc_graph_enabled(device):
    if slotring_config.env("COMFY_RING_MALLOC_GRAPH", "0") != "1":
        try:
            from comfy import slotring_guard as _sg
            if _sg.ring_prompt():
                return False
        except Exception:
            pass
    return not args.disable_comfy_compiler and comfy.memory_management.aimdo_enabled and comfy.model_management.is_device_cuda(device)

class _PauseMallocGraph:
    def __init__(self, sync=False):
        self.sync = sync

    def __enter__(self):
        graph = MALLOC_GRAPHS.get(threading.get_ident())
        if graph is not None and graph._comfy_active:
            graph.pause(sync=self.sync)

    def __exit__(self, *args):
        graph = MALLOC_GRAPHS.get(threading.get_ident())
        if graph is not None and graph._comfy_active:
            graph.resume(sync=self.sync)

def pause_malloc_graph(sync=False):
    return _PauseMallocGraph(sync)

class _MallocGraphScope:
    def __init__(self, device):
        self.device = device

    def __enter__(self):
        malloc_graph_begin(self.device)

    def __exit__(self, exc_type, *args):
        if exc_type is None:
            malloc_graph_end()
        else:
            cleanup_malloc_graph()

def malloc_graph_scope(device):
    return _MallocGraphScope(device)

def malloc_graph_recording():
    return threading.get_ident() in MALLOC_GRAPHS

def malloc_graph_begin(device):
    global MALLOC_GRAPH_USED
    if not malloc_graph_enabled(device):
        return
    thread_id = threading.get_ident()
    graph = MALLOC_GRAPHS.get(thread_id)
    if graph is None:
        graph = comfy_aimdo.malloc_graph.record(
            comfy.model_management.current_stream(device), args.assert_graph_breaks
        )
        graph._comfy_cuda_graph_modules = weakref.WeakSet()
        MALLOC_GRAPHS[thread_id] = graph
    else:
        graph.push()
    if hasattr(ck, "set_allocation_context"):
        ck.set_allocation_context(pause_malloc_graph())
    graph._comfy_active = True
    MALLOC_GRAPH_USED = True

def malloc_graph_end():
    thread_id = threading.get_ident()
    graph = MALLOC_GRAPHS.get(thread_id)
    if graph is not None and graph._comfy_active:
        if graph.pop():
            _malloc_graph_break()
        graph._comfy_active = False

def cleanup_malloc_graph():
    global MALLOC_GRAPH_ROGUES

    graph = MALLOC_GRAPHS.pop(threading.get_ident(), None)
    if graph is not None:
        if graph._comfy_active:
            graph.abort()
            graph._comfy_active = False
        for module in graph._comfy_cuda_graph_modules:
            _drop_graph(module)
        MALLOC_GRAPH_ROGUES += graph.rogue_count
        del graph

def pin_modules(comfy_modules, device, dtype=None, sync=True, defer=False, cast_slot=0, issue_stream=None, prewait=None):
    # 若环模块的权重源已被一次性 requant 缓存替换，先等异步 D2H 落地。
    try:
        if getattr(comfy.ops, "_RING_REQ_MATCH", False) and any(
                hasattr(_s, "_ring_match_cache") for _s in comfy_modules):
            comfy.ops._ring_requant_wait_d2h("pin_modules")
    except Exception:
        pass
    # 反双读竞争闸门：预热与 fault 同时读同一文件会把 QLC 打成散读；
    # fault 开始前等预热收尾（无预热时零开销）。
    try:
        import comfy.seq_prefetch as _sp
        _sp.wait_all()
    except Exception:
        pass
    registerable_size = 0
    for s in comfy_modules:
        registerable_size += comfy.memory_management.vram_aligned_size([s.weight, s.bias])
        for param_key in ("weight", "bias"):
            lowvram_fn = getattr(s, param_key + "_lowvram_function", None)
            if lowvram_fn is not None:
                registerable_size += lowvram_fn.memory_required()

    try:
        _first_v = next((s._v[0] for s in comfy_modules if getattr(s, "_v", None)), None)
        comfy.model_management.set_active_vbar(_first_v)
        # C 层 vbars_free_for_vbar 用 `i->watermark--` 单向压低受害 vbar 的水位线
        # （腾页给请求者），水位线之上【永不恢复】⇒ 那些页永久不可 fault ⇒
        # 模块每次都走 cast 路径重搬。这里把水位线抬回 max_size——
        # vbar_set_watermark 只在【降低】时驱逐+停世界，抬高是纯赋值、零代价。
        if _first_v is not None and WM_RESTORE:
            try:
                _first_v.set_watermark(_first_v.max_size)
            except Exception:
                pass
    except Exception:
        pass
    import time as _t
    try:
        _sig_thr = float(slotring_config.env("COMFY_SIG_CLEAR_FREE_GB", "0.0"))
    except Exception:
        _sig_thr = 0.0
    try:
        _free_gb = torch.cuda.mem_get_info(device)[0] / (1 << 30)
    except Exception:
        _free_gb = 99.0
    if _free_gb < _sig_thr:
        _n_cleared = 0
        for s in comfy_modules:
            if getattr(s, "_v_signature", None) is not None:
                s._v_signature = None
                _n_cleared += 1
        if _n_cleared:
            globals()["_SIG_CLEAR_N"] = globals().get("_SIG_CLEAR_N", 0) + 1
            globals()["_SIG_CLEAR_SIG"] = globals().get("_SIG_CLEAR_SIG", 0) + _n_cleared
            _sc = globals()["_SIG_CLEAR_N"]
            if _sc <= 3 or _sc % 10 == 0:
                logging.warning("[sig-clear] 第%d次清签名 n=%d free=%.2fGB < thr=%.2fGB "
                                "⇒ 这些模块下次走重 fault（会重新读盘）",
                                _sc, _n_cleared, _free_gb, _sig_thr)
    _t0 = _t.perf_counter()
    # 驱逐路径持同一把页表锁 + 驱逐循环加锁 + fault 失败回滚，
    # 「H2D 写未映射 VA（result=1）」的竞态窗口已关闭。默认开启。
    _rs_slot = None
    try:
        _rs_slot = comfy.ops._ring_slot()
    except Exception:
        pass
    _par_ok = (slotring_config.env("COMFY_PAR", "1") == "1" and 4 <= len(comfy_modules) <= 8)
    if _par_ok and _rs_slot is not None:
        try:
            if int(slotring_config.env("COMFY_RING_SHARDS", "2")) <= 1:
                _par_ok = False
        except Exception:
            pass
    if _par_ok:
        # 发单并行化：模块级分片多线程。每线程独立 cast（各自 offload/拷贝流
        # 与 cast 槽 → C 层按流分环无锁并发）。模块间无共享（各自的 _v/
        # _prefetch/文件偏移），LARGEST 记账竞争无害。
        import threading
        if _rs_slot is not None:
            _nsh = max(2, int(slotring_config.env("COMFY_RING_SHARDS", "2")))
            _nsh = max(2, min(_nsh, len(comfy_modules)))
            _n = len(comfy_modules)
            shards = [comfy_modules[i * _n // _nsh:(i + 1) * _n // _nsh]
                      for i in range(_nsh)]
        else:
            _nsh = 2
            half = len(comfy_modules) // 2
            shards = [comfy_modules[:half], comfy_modules[half:]]
        results = {}
        # 槽环下各分片必须使用互不重叠的子区间（偏移按 ring_fit_bytes 累加），
        # 避免分片间 cast_buffer_offset 从 0 开始写入同一区域。
        _ring_slot_val = None
        try:
            if _rs_slot is not None:
                _acc = []
                _prev = 0
                for _i in range(len(shards) - 1):
                    _prev += (comfy.ops.ring_fit_bytes(shards[_i]) + 4095) & ~4095
                    _acc.append(_prev)
                _acc.append(_rs_slot.numel())
                _subs = []
                _p0 = 0
                for _o in _acc:
                    if slotring_config.env("COMFY_RING_SOLO_SLOTS", "0") == "1":
                        _subs.append(torch.empty(_o - _p0, dtype=torch.uint8, device=_rs_slot.device))
                    else:
                        _subs.append(_rs_slot[_p0:_o])
                    _p0 = _o
                if len(_subs) == len(shards) and all(s.numel() > (1 << 20) for s in _subs):
                    _ring_slot_val = _subs
                    if not globals().get("_RING_PART_LOGGED"):
                        globals()["_RING_PART_LOGGED"] = True
                        logging.info(
                            "[ring-分区] 槽=%.1fMB | 片数=%d | 各片模块数=%s | "
                            "各片估算=%s | 各片实得=%s",
                            _rs_slot.numel() / 1048576.0, len(shards),
                            [len(s) for s in shards],
                            [round(comfy.ops.ring_fit_bytes(s) / 1048576.0, 1) for s in shards],
                            [round(s.numel() / 1048576.0, 1) for s in _subs])
                else:
                    logging.warning("[ring] 子区间切分失败（片数=%d，槽=%.0fMB）⇒ 退回整槽",
                                    len(shards), _rs_slot.numel() / (1 << 20))
        except Exception as _rse:
            logging.warning("[ring] 子区间切分异常: %r", _rse)
            _ring_slot_val = None

        _shard_streams = []
        if issue_stream is None and _ring_slot_val is not None:
            try:
                _skey = (str(device), len(shards))
                _streams = _RING_SHARD_STREAMS.get(_skey)
                if _streams is None:
                    _streams = [torch.cuda.Stream(device=device) for _ in range(len(shards))]
                    _RING_SHARD_STREAMS[_skey] = _streams
                    logging.info("[ring-stream] 新建分片流 %d 条并缓存（每设备/片数复用）", len(_streams))
                _shard_streams = _streams
                global _RING_STREAM_LOGGED
                if not _RING_STREAM_LOGGED:
                    _RING_STREAM_LOGGED = True
                    logging.info("[ring-stream] 复用分片独立流 %d 条（NUM_STREAMS=%s）",
                                 len(_shard_streams),
                                 getattr(comfy.model_management, "NUM_STREAMS", "?"))
            except Exception as _sse:
                _shard_streams = []
                logging.warning("[ring-stream] 分片流创建失败（%r）⇒ 退回默认流", _sse)

        def _shard(idx, mods):
            try:
                if _ring_slot_val is not None:
                    comfy.ops.set_ring_slot(_ring_slot_val[idx])
            except Exception:
                pass
            _os = _shard_streams[idx] if idx < len(_shard_streams) else issue_stream
            if _os is not None:
                try:
                    torch.cuda.set_stream(_os)
                except Exception:
                    pass
            try:
                _s0 = globals().setdefault("_SHARD_START", {})
                _ts = _s0.pop(idx, None)
                if _ts is not None:
                    globals().setdefault("_SHARD_LAG", []).append(round((_t.perf_counter() - _ts) * 1000))
            except Exception:
                pass
            try:
                results[idx] = comfy.ops.cast_modules_with_vbar(
                    mods, None, device, None, True, return_faulted=True,
                    cast_slot=cast_slot * 8 + idx, offload_stream=_os,
                    prewait=prewait)
            except Exception as e:
                results[idx] = ("ERR", e)

        # 二分定位用：COMFY_PAR_SERIAL=1 让两分片串行执行（诊断开关，不改变逻辑）
        if slotring_config.env("COMFY_PAR_SERIAL", "0") == "1":
            for i, m in enumerate(shards):
                _shard(i, m)
        else:
            # 复用固定线程池，避免每块频繁创建/销毁线程导致线程资源耗尽。
            try:
                _pool = _ring_pin_pool(len(shards))
                _futs = []
                for i, m in enumerate(shards):
                    globals().setdefault("_SHARD_START", {})[i] = _t.perf_counter()
                    _futs.append(_pool.submit(_shard, i, m))
                _tj0 = _t.perf_counter()
                for _f in _futs:
                    _f.result()
                globals().setdefault("_SHARD_JOIN", []).append(
                    round((_t.perf_counter() - _tj0) * 1000))
            except Exception as _tse:
                raise RuntimeError(
                    "ring shard pool failed (%r)" % (_tse,)
                ) from _tse
        rs = [results.get(i) for i in range(len(shards))]
        for _r in rs:
            if isinstance(_r, tuple) and len(_r) == 2 and isinstance(_r[1], Exception):
                raise _r[1]
        # 取首个非空搬运流并串联其余全部非空流：当 shard 0 全驻留返回 None 而
        # 其余分片仍在搬运时，若直接取 rs[0][0] 会漏等其余分片的 H2D 完成。
        _streams = [_r[0] for _r in rs if _r is not None and _r[0] is not None]
        offload_stream = _streams[0] if _streams else None
        for _st_i in _streams[1:]:
            if _st_i is not offload_stream:
                offload_stream.wait_stream(_st_i)
        fully_faulted = bool(rs) and all(_r is not None and bool(_r[1]) for _r in rs)
    else:
        offload_stream, fully_faulted = comfy.ops.cast_modules_with_vbar(comfy_modules, None, device, None, True, return_faulted=True, cast_slot=cast_slot, offload_stream=issue_stream, prewait=prewait)
    _t1 = _t.perf_counter()
    _epr_ms = 0.0
    if not (comfy_modules and comfy_modules[0]._pin_state["fast_disk"]):
        _te0 = _t.perf_counter()
        comfy.model_management.ensure_pin_registerable(registerable_size)
        _epr_ms = (_t.perf_counter() - _te0) * 1000.0
        if _epr_ms > 100.0:
            try:
                import logging as _lg
                _lg.warning("[epr-brk2] ensure_pin_registerable=%.0fms size=%dMB total_pinned=%s max=%s",
                            _epr_ms, registerable_size >> 20,
                            getattr(comfy.model_management, "TOTAL_PINNED_MEMORY", "?"),
                            getattr(comfy.model_management, "MAX_PINNED_MEMORY", "?"))
            except Exception:
                pass
    # 屏障保留（上游语义）：resolve_cast/dequantize 在计算流上读本块刚搬运的数据，
    # 必须等搬运流。搬运快于计算时这条边在 GPU 执行到它之前早已满足（拷贝流修复
    # 后传输由 CPU 立即发起、在上一块计算期间完成），不会制造波谷。
    if defer and offload_stream is not None:
        if issue_stream is None:
            # 双缓冲（COMFY_DB，旧路径）：发单(k+1)的拷贝在 GPU 上必须排在计算(k)
            # 之后执行（cast buffer 区域跨块复用），但 CPU 发单与计算(k)完全重叠。
            try:
                offload_stream.wait_stream(comfy.model_management.current_stream(device))
            except Exception:
                pass
        else:
            # 槽流路径：WAR 已由发单侧 wait_event(槽上一位块的完成事件)
            # 精确保护；此处把拷贝完成链进槽流——fin 的 sync_stream(槽流) 即覆盖
            # 拷贝，消费侧不再需要 wait_copy_stream(全设备)。
            try:
                _cs = comfy_aimdo.host_buffer.slot_copy_stream(device, issue_stream)
                issue_stream.wait_stream(_cs)
            except Exception:
                pass
    if sync and not defer:
        comfy.model_management.sync_stream(device, offload_stream)
        # 拷贝在专用拷贝流上——计算流同样要等它（跨块流水后 offload 链不再覆盖）
        try:
            comfy_aimdo.host_buffer.wait_copy_stream(device)
        except Exception:
            pass
    _t2 = _t.perf_counter()
    _resolved = 0
    if (not defer) and fully_faulted and dtype is not None:
        for comfy_module in comfy_modules:
            comfy.ops.resolve_cast_module_with_vbar(comfy_module, dtype, device, dtype, None, False, return_weights=False)
            _resolved += 1
    # A miss whose modules all have VBAR slots and no runtime weight functions is resolved
    # here rather than in the forward, so the block is combined and relaid out on its first
    # residency and the eager warm pass runs the kernels the graph captures on the next hit.
    elif (not defer) and dtype is not None and all(s._prefetch["signature"] is not None and not getattr(s, param_key + "_function", []) for s in comfy_modules for param_key in ("weight", "bias")):
        for comfy_module in comfy_modules:
            comfy.ops.resolve_cast_module_with_vbar(comfy_module, dtype, device, dtype, None, False, return_weights=False)
            _resolved += 1
    elif not defer:
        return offload_stream, fully_faulted
    relayout = []
    for s in comfy_modules:
        if s._v_relayout:
            continue
        s._v_relayout = True
        group = s._combined_linear
        if group is not None and s is group.linears[0]:
            group.prepare(device)
            relayout.append(group)
        relayout.append(s)
    for s in relayout:
        # FIXME: Make this non_gemv_specific.
        if isinstance(s, (comfy.ops.MixedPrecisionOp, comfy.ops.CombinedLinear)) and s.comfy_gemv_optimized and isinstance(s._v_weight, QuantizedTensor) and not s._full_precision_mm:
            s._v_weight = s._v_weight.optimize_for_gemv(comfy_aimdo.torch.aimdo_to_tensor(s._v, device))
    _t3 = _t.perf_counter()
    try:
        globals().setdefault("_PIN_BRK", []).append(
            (round((_t1 - _t0) * 1000), round((_t2 - _t1) * 1000), round((_t3 - _t2) * 1000), _resolved))
        _brk = globals()["_PIN_BRK"]
        if len(_brk) >= 50:
            casts = [b[0] for b in _brk]; syncs = [b[1] for b in _brk]; res = [b[2] for b in _brk]
            import logging as _lg
            _lg.info("[pin-brk2] n=%d cast: total=%.1fs avg=%.0fms max=%.0fms | sync: total=%.2fs avg=%.1fms | resolve: total=%.2fs avg=%.0fms n=%d",
                     len(_brk), sum(casts)/1000, sum(casts)/len(_brk), max(casts),
                     sum(syncs)/1000, sum(syncs)/len(_brk), sum(res)/1000, sum(res)/max(1,len(res)), sum(b[3] for b in _brk))
            globals()["_PIN_BRK"] = []
            _lag = globals().get("_SHARD_LAG") or []
            _jw = globals().get("_SHARD_JOIN") or []
            if _lag or _jw:
                _lg.info("[shard-lag] n=%d start_lag: avg=%.0fms max=%.0fms | join_wait: avg=%.0fms max=%.0fms",
                         len(_lag), sum(_lag) / max(1, len(_lag)), max(_lag or [0]),
                         sum(_jw) / max(1, len(_jw)), max(_jw or [0]))
                globals()["_SHARD_LAG"] = []
                globals()["_SHARD_JOIN"] = []
    except Exception:
        pass
    return offload_stream, fully_faulted

def cleanup_prefetched_modules(module, comfy_modules, ev=None):
    # vbar_unpin 延迟到事件完成后按消费序落地（k-m 窗口）。等价性：事件在 core()
    # 之后记录于计算流，query() 为真 ⇔ 本块全部 kernel 完成，与原内联
    # current_stream().synchronize() 同界，但不再排空整条流水。
    # 本设计有界（UNPIN_M 背压）+ 严格消费序。
    unpins = []
    for s in comfy_modules:
        # 缓存释放必须在 `prefetch is None` 判断之前，否则没有 _prefetch 的模块永不释放。
        try:
            _fm = comfy.ops._cache_drop_module(s)
            if _fm:
                logging.info("[ring-requant-cache] 卸载释放 mod=%s %.2fGB",
                             type(s).__name__, _fm / (1 << 30))
        except Exception as _fe:
            logging.warning("[ring-requant-cache] 卸载释放失败（保留缓存）: %r", _fe)
        prefetch = getattr(s, "_prefetch", None)
        if prefetch is None:
            continue
        try:
            for param_key in ("weight", "bias"):
                lowvram_fn = getattr(s, param_key + "_lowvram_function", None)
                if lowvram_fn is not None:
                    lowvram_fn.clear_prepared()
        except Exception as _lpe:
            # A stale _prefetch marker must never survive: cast would skip the fresh cast.
            logging.warning("[cleanup] clear_prepared 失败: %r", _lpe)
        # 它有 55-90MB/模块、只在当前模型的这次加载里有效；模型卸载时不释放的话，
        # ⇒ 主机换页 ⇒ 环搬运要等的页从换页里捞 ⇒ 块时间 2.0s → 3.7s）。
        # 循环开头已释放过一次，这里兜底。
        try:
            comfy.ops._cache_drop_module(s)
        except Exception:
            pass
        if prefetch["signature"] is not None:
            unpins.append(s._v)
        delattr(s, "_prefetch")
    vblock = None
    if getattr(module, "_v_block_faulted", False):
        vblock = module._v_block
        del module._v_block_faulted
    for _vb in getattr(module, "_v_blocks_faulted", ()):
        unpins.append(_vb)
    if hasattr(module, "_v_blocks_faulted"):
        del module._v_blocks_faulted
    if KEEP_PINNED:
        # resident 快路径（零搬运）。目的：检验「23GB/轮的搬运是否本可避免」。
        # 风险：显存不足时 fault 会走到 VBAR_FAULT_ERROR（异常）——用日志判定。
        globals()["_KEEP_PINNED_N"] = globals().get("_KEEP_PINNED_N", 0) + 1
        return
    if ev is not None and UNPIN_M > 0:
        _PENDING_UNPIN.append((ev, unpins, vblock))
        if len(_PENDING_UNPIN) > UNPIN_M:
            try:
                _PENDING_UNPIN[0][0].synchronize()
            except Exception:
                pass
        _land_pending_unpins()
        return
    try:
        torch.cuda.current_stream().synchronize()
    except Exception:
        pass
    _unpin_now(unpins, vblock)

def _drop_graph(module):
    graph = getattr(module, "_comfy_graph", None)
    if graph is None:
        return
    # reset() through the bound method surfaces the allocator's benign
    # "uncaptured free of a captured allocation" as catchable Python warnings;
    # a plain del frees from the C++ dealloc path and spams stderr instead
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        graph["graph"].reset()
    del module._comfy_graph

def cleanup_prefetch_queues():
    global PREFETCH_QUEUES
    global MALLOC_GRAPH_BREAKS
    global MALLOC_GRAPH_ROGUES
    global MALLOC_GRAPH_USED

    queues = PREFETCH_QUEUES
    # Reset before walking so a failing entry can't leave stale queues behind for every later node.
    PREFETCH_QUEUES = []
    first_error = None
    try:
        cleanup_malloc_graph()
    except Exception as e:
        first_error = e
    # 槽环收尾：停工人 + 退役环里剩下的块（正常在最后一块 pop 就做完了，
    # 这里是异常/中断路径的兜底——否则线程会带着 pin 一直挂着）
    for _rkey, _rst in list(_RING_DB.items()):
        try:
            _rst["stop"] = True
            _rth = _rst.get("thread")
            if _rth is not None and _rth.is_alive():
                _rth.join(timeout=30)
            while _ring_evict_oldest(_rst, _rst.get("device"), force=True):
                pass
        except Exception:
            pass
        _RING_DB.pop(_rkey, None)
    # k-m 窗口终结冲洗：等最老事件后按序落地（生成结束时一次性收口）
    while _PENDING_UNPIN:
        try:
            _PENDING_UNPIN[0][0].synchronize()
        except Exception:
            pass
        _land_pending_unpins()
        if _PENDING_UNPIN:
            _unpin_now(*_PENDING_UNPIN.pop(0)[1:])
    # 双缓冲状态的终结冲洗：pending（未 finalize 的发单）与 launched（未清理的
    # transport pin）都不在队列条目里（条目保持原始模块对象），必须在此显式收尾
    for qid, st in list(_QUEUE_DB.items()):
        try:
            pend = st.get("pending")
            if pend is not None:
                st["pending"] = None
            # pending 是 FIFO（pendq）。未消费的发单在卸载/收尾路径直接丢弃
            # （其 pin 随 vbar 释放一起回收），但要显式清空，否则残留条目会挡住
            # 下一次复用该队列 id 时的索引对齐。
            _pq = st.get("pendq")
            if _pq:
                n_pq = len(_pq)
                _pq.clear()
                if n_pq:
                    logging.info("[db-la] teardown: dropped %d pending transports", n_pq)
            laun = st.get("launched")
            if laun is not None:
                cleanup_prefetched_modules(laun[0], laun[1], laun[2] if len(laun) > 2 else None)
                st["launched"] = None
                # 收尾路径 ev 落不进 _PENDING_UNPIN（上面已冲洗）——直接同步落地
                while _PENDING_UNPIN:
                    try:
                        _PENDING_UNPIN[0][0].synchronize()
                    except Exception:
                        pass
                    _land_pending_unpins()
                    if _PENDING_UNPIN:
                        _unpin_now(*_PENDING_UNPIN.pop(0)[1:])
        except Exception:
            pass
        _QUEUE_DB.pop(qid, None)
    for queue in queues:
        # Only the head can have been pinned, as (offload_stream, (module, comfy_modules)). Later
        # entries, and a head that was not reached yet, still hold the raw module or module group.
        head = queue[0] if queue else None
        if not isinstance(head, tuple) or len(head) != 2 or not isinstance(head[1], tuple):
            continue
        prefetched_module, comfy_modules = head[1]
        try:
            cleanup_prefetched_modules(prefetched_module, comfy_modules)
        except Exception as e:
            # Keep unpinning the other queues; report the first failure once they are done.
            if first_error is None:
                first_error = e
    try:
        comfy.model_management.cleanup_vbar_casts()
    except Exception as e:
        if first_error is None:
            first_error = e
    QUEUE_DEPTH_EVENTS.clear()
    _WIN_SPANS.clear()
    GRAPH_WARMED_MODULES.clear()
    if MALLOC_GRAPH_USED:
        logging.info("Comfy model compiler graph breaks: %d, rogues: %d", MALLOC_GRAPH_BREAKS, MALLOC_GRAPH_ROGUES)
    MALLOC_GRAPH_BREAKS = 0
    MALLOC_GRAPH_ROGUES = 0
    MALLOC_GRAPH_USED = False
    if first_error is not None:
        raise first_error

_RING_STREAM_LOGGED = False


def prefetch_queue_pop(queue, device, module, dtype=None, core=None, enable_graph=False, generator=None, malloc_scope=None):
    # 非节点标记的队列（TE、没串联的模型）走上游实现——节点对它们零影响。
    if _SLOTRING_UP is not None and not _slotring_queue_owned(queue):
        return _SLOTRING_UP.prefetch_queue_pop(
            queue, device, module, dtype=dtype, core=core,
            enable_graph=enable_graph, generator=generator, malloc_scope=malloc_scope)
    # 环路径：告知 ops/memory_management 当前处于环上下文（未标记模型永远不会到这里）。
    with comfy.instr_log.ring_scope():
        return _slotring_pop_impl(queue, device, module, dtype=dtype, core=core,
                                  enable_graph=enable_graph, generator=generator,
                                  malloc_scope=malloc_scope)


def make_prefetch_queue(queue, device, transformer_options):
    if (not transformer_options.get("prefetch_dynamic_vbars", False)
        or comfy.model_management.NUM_STREAMS == 0
        or comfy.model_management.is_device_cpu(device)
        or not comfy.model_management.device_supports_non_blocking(device)):
        if transformer_options.get("slotring"):
            _ring_decision(logging.WARNING, "RING-DECISION: 无队列 prefetch_dynamic_vbars=%r streams=%r cpu=%r nonblocking=%r",
                            transformer_options.get("prefetch_dynamic_vbars"),
                            comfy.model_management.NUM_STREAMS,
                            comfy.model_management.is_device_cpu(device),
                            comfy.model_management.device_supports_non_blocking(device))
        return None

    q = _RingQueue([None] + list(queue) + [None])
    # 认领标记：节点写进 model_options["transformer_options"]["slotring"]。
    # 没有这个键 ⇒ 没被节点管过 ⇒ None ⇒ 交给 _ring_claim 的全局回退规则。
    q.ring_optin = transformer_options.get("slotring", None)

    # 未启用 COMFY_RING_REQUANT_MATCH 时，若模型挂载了 lowvram patch（如 LoRA），
    # 拒绝开环并回退常规路径；启用后首次 cast 会把打过补丁且重量化后的权重缓存到
    # pinned 宿主缓冲并复用，因此可安全放行开环。
    _lv_ok = slotring_config.env("COMFY_RING_REQUANT_MATCH", "1") == "1"
    if q.ring_optin is not False and not _lv_ok:
        try:
            _lv = 0
            for _root in queue:
                if _root is None:
                    continue
                for _s in _db_collect(_root):
                    for _pk in ("weight", "bias"):
                        if getattr(_s, _pk + "_lowvram_function", None) is not None:
                            _lv += 1
            if _lv:
                q.ring_optin = False
                _ring_decision(logging.WARNING, "RING-DECISION: 不开环 reason=权重带 %d 个 lowvram 补丁（LoRA）且"
                                "未开 COMFY_RING_REQUANT_MATCH；环的槽还原路径对补丁不可靠，退回上游路径", _lv)
        except Exception as _e:
            q.ring_optin = False
            _ring_decision(logging.WARNING, "RING-DECISION: 不开环 reason=补丁检查异常 %r", _e)

    PREFETCH_QUEUES.append(q)
    return q
