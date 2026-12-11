# -*- coding: utf-8 -*-
"""slotring_core —— 槽环状态机的单一实现。

这里住的是环本体：预算/槽位/分区（RING_*）、双发 DB（_QUEUE_DB/_RING_DB）、
工人线程（_ring_worker/_ring_pin_now）、退役闸门（_ring_evict_*）、pop 影子
（_slotring_pop_impl）、延迟 unpin（_PENDING_UNPIN 家族）、流水线节流器
（PIPE_PACER/PIPE_DEPTH）与 win 窗口（_WIN_*）。

规矩（新调用点必须遵守）：
1. 上游符号（pin_modules / prefetch_queue_pop / malloc graph 状态 /
   cleanup_* / make_prefetch_queue）留在 comfy.model_prefetch——本模块引用
   它们一律走函数内 `import comfy.model_prefetch as _mpf` 属性式访问
   （顶层互 import 会成环：model_prefetch 顶部 re-export 本模块）。
2. 运行期重绑定的控制面（RING_ON / RING_GB / _RING_BUDGET / PRELOAD_QUEUE）
   住在本模块；节点 arm() 与状态路由读写 `comfy.slotring_core.X`，
   不得 from-import（会拿到旧值）。
"""

import logging
import os
import threading
import concurrent.futures
import weakref
import torch
import comfy_aimdo.host_buffer
import comfy_aimdo.model_vbar
import comfy_aimdo.torch
from comfy.cli_args import args
import comfy.memory_management
import comfy.model_management
import comfy.ops
import comfy.instr_log
import comfy.slotring_config as slotring_config

# 分配历史在进程初始化就开启：晚于分配开启的记录拿不到调用栈，普查里会变成
# 匿名块（COMFY_RING_MEMSNAP=0 关闭）。
try:
    if slotring_config.env("COMFY_RING_MEMSNAP", "1") == "1":
        torch.cuda.memory._record_memory_history(max_entries=4096)
except Exception:
    pass
# 流水线节流器（深度=2）：拷贝流修复后读调用不再阻塞 CPU，CPU 会跑到显存预算前面，
# 最多领先 GPU 两个块：等 2 块前的计算完成再继续。屏障本身保持上游原样——
# 搬运快于计算时屏障边在 GPU 执行到它之前早已满足，不构成波谷。
PIPE_PACER = slotring_config.env("COMFY_PIPE_PACER", "1") == "1"
# pacer 深度可调（默认 2）。深流水的安全界：前瞻 ≤ SLOTS
# （castbuf WAR 边只在 lookahead ≤ SLOTS 时存在）。
PIPE_DEPTH = int(slotring_config.env("COMFY_PIPE_DEPTH", "2"))

QUEUE_DEPTH_EVENTS = {}   # id(queue) -> [torch.Event]：每块计算入队后记录，深度边界等最旧的完成
UNPIN_M = int(slotring_config.env("COMFY_UNPIN_M", "0"))
KEEP_PINNED = slotring_config.env("COMFY_KEEP_PINNED", "0") == "1"
NO_WAR = slotring_config.env("COMFY_NO_WAR", "0") == "1"
WM_RESTORE = slotring_config.env("COMFY_WM_RESTORE", "1") == "1"
_PENDING_UNPIN = []       # [(ev, [vbar...], vbar_block_or_None)]，FIFO 严格消费序
_BLK_BUDGET = []          # [(period_ms, ev0, ev1)]，每块预算闭合仪表
# COMFY_CAST_SLOTS>=2 时发单走私有槽流（绕开公共池 acquire 时刻的
# wait_stream(计算流) 锁步边），运输(k+1) 只等「它的槽上一位块」的计算完成事件；
# =0/未设 = 逐块同步（对照用）。
CAST_SLOTS = int(slotring_config.env("COMFY_CAST_SLOTS", "0"))
# 现状是「运输(k+1) 只在本 pop 尾部发行」⇒ 消费侧的 fin 必须等它整段跑完
# （read 0.5-1.0s + copy 0.77-1.1s），而计算只有 0.3-0.4s ⇒ 结构上必然「算一块等一块」。
# LOOKAHEAD=1 = 原行为；>1 时在每次 pop 尾部把后续 D-1 个块的运输一并发行
# （各占一个槽、各受自己的槽 WAR 边保护），让多块运输彼此重叠并与计算重叠。
# 约束：PIPE_DEPTH >= LOOKAHEAD+1、CAST_SLOTS >= LOOKAHEAD+1（槽 WAR 边才有意义）。
LOOKAHEAD = max(1, int(slotring_config.env("COMFY_LOOKAHEAD", "1")))
TRIM_AT_POP = int(slotring_config.env("COMFY_TRIM_AT_POP", "0"))
# 池预置（COMFY_POOL_PREFILL）的触发条件是 cuda_budget_deficit 的
# 「extra_vram_headroom − (free−256MB) − pool」：池空时容易落在触发区。
# 把池预置满后：(a) fault 走池 = 只 cuMemMap+cuMemSetAccess，无 cuMemCreate；
# (b) page_pool_bytes() 直接抵扣赤字 ⇒ 不再触发驱逐。一页 32MB。
POOL_PREFILL = int(slotring_config.env("COMFY_POOL_PREFILL", "0"))
# k+n 侧（预取/双缓冲/槽流）已实现，k-m 侧此前没有落地——UNPIN_M 只把 pin_count
# 归零、页仍驻留 ⇒ 新 fault 只能靠【需求驱动驱逐】拿页，而驱逐从水位线顶部
# （最新、在飞）下手 ⇒ 单次 cuMemUnmap 会让驱动停顿到秒级。
# 本改动：在【已持有消费完成事件】的延迟落地路径里，把「窗口地板以下的整页」真正
# 释放（vbar_release_pages，C 层原语早已存在，契约正是"调用方先证明 GPU 已越过"）。
# 窗口地板 = 最近 WIN_KEEP_BLOCKS 个已 pop 块在 vbar 内的最小起始地址。页号 =
# 模型顺序 = 块顺序（ModelVBAR.alloc 是单调 bump 指针）⇒ 地板以下只可能属于更早
# 退役的块，其消费事件在落地前已被 query/等过 ⇒ 释放永不等 GPU、不需停世界。
# 失败模式是安全的：若某页竟被再访问，residency 签名不匹配 ⇒ 重新 fault + 搬运
# （正确性不变，代价只是多一次 32MB 运输）——所以这条路线最坏是"没提速"，不会坏。
WIN_RELEASE = slotring_config.env("COMFY_WIN_RELEASE", "0") == "1"
WIN_KEEP_BLOCKS = max(2, int(slotring_config.env("COMFY_WIN_KEEP_BLOCKS", "4")))
# 全部 block 的权重一次性搬进显存并 pin 住，之后采样期间零搬运。
# 目的：测「纯计算步时」（无搬运上界），回答"权重全驻留在显存里跑一遍要多久"。
# 这是【测量配置】：串行 sync 搬运（cast buffer 无并发覆写，正确性安全），
# 默认关；COMFY_PRELOAD_QUEUE=1 开。要求配套：COMFY_UNPIN_WM_KEEP=1（解 pin 不拆页）、
# headroom 0（无赤字驱逐）、expandable_segments（torch 别囤 12GB）。
PRELOAD_QUEUE = slotring_config.env("COMFY_PRELOAD_QUEUE", "0") == "1"
_WIN_SPANS = {}   # id(vbar) -> [(lo_alloc, hi_alloc), ...]，最近 N 个已 pop 块的地址 span
_WIN_ST = {"blocks": 0, "pages": 0, "gb": 0.0}


def _prefill_page_pool(device, pages):
    """预置 C 层页池：建临时 vbar → 逐页 fault（cuMemCreate 新页）→ release
    （unmap + 池化）。返回池化的页数。异常一律吞掉（纯优化，不影响正确性）。"""
    try:
        from comfy_aimdo import model_vbar as _mv
        PAGE = 32 << 20
        di = device.index if getattr(device, "index", None) is not None else torch.cuda.current_device()
        vb = _mv.ModelVBAR(PAGE * pages, di)
        ok = 0
        for i in range(pages):
            try:
                if vb.fault(vb.base_addr + i * PAGE, PAGE) is not None:
                    ok += 1
            except Exception:
                pass
        pooled = 0
        for i in range(pages):
            try:
                pooled += int(vb.release_pages(vb.base_addr + i * PAGE, PAGE) or 0)
            except Exception:
                pass
        # 不能在这里手工 vbar_free：ModelVBAR.__del__ 会再调一次同一个 ptr
        # 只把引用丢掉、交给 __del__ 释放一次即可（池里的句柄与 VA 无关，安全）。
        del vb
        logging.info("[pool-prefill] pages=%d fault_ok=%d pooled_bytes=%dMB", pages, ok, pooled >> 20)
    except Exception as e:
        logging.warning("[pool-prefill] failed: %r", e)
_SLOT_STREAMS = {}        # (device_index, slot) -> torch.cuda.Stream
_SLOT_STREAM_EV = {}      # (device_index, slot) -> 该槽上一位块的计算完成事件
# vhash：消费时刻逐模块 vbar 求和（GPU 侧、零同步），跨次运行 diff 定位坏模块
_VHASH_ON = slotring_config.env("COMFY_VHASH", "0") == "1"
_VHASH = []


def _vhash_dump():
    """把窗口内逐模块的权重和落盘（按消费序位置对齐），用于定位搬运错误的块。"""
    global _VHASH
    if not _VHASH:
        return
    try:
        import json as _json, time as _t, os as _os2
        rows = []
        for blk, nm, val in _VHASH:
            try:
                rows.append([int(blk), str(nm), float(val.item() if hasattr(val, "item") else val)])
            except Exception:
                rows.append([int(blk), str(nm), None])
        _dir = _os2.environ.get("COMFY_VHASH_DIR") or _os2.path.join(__import__("tempfile").gettempdir(), "slotring_vhash")
        _os2.makedirs(_dir, exist_ok=True)
        _fp = _os2.path.join(_dir, "vhash_%s.json" % _t.strftime("%m%d_%H%M%S"))
        with open(_fp, "w", encoding="utf-8") as _f:
            _json.dump({"n": len(rows), "rows": rows}, _f)
        logging.info("[vhash] dumped %d rows -> %s", len(rows), _fp)
    except Exception as _e:
        logging.warning("[vhash] dump failed: %r", _e)
    _VHASH = []
def _preload_queue(queue, device, dtype):
    """把整个队列（= 一步的全部 block）一次性搬进显存并 pin 住 —— 之后采样期间零搬运。
    先排空物理页池 + vbars_trim 腾掉上一阶段残留（只拆未 pin 的老页），再逐块串行
    sync 搬运（串行 = cast buffer 无并发覆写，正确性安全）。COMFY_PRELOAD_QUEUE=1 开。"""
    import time as _t
    import comfy.model_prefetch as _mpf
    _t0 = _t.perf_counter()
    _trim = 0
    _pool = 0
    try:
        import comfy_aimdo.model_vbar as _mv
        # 页池排空：TE/VAE 卸载时拆下来的页会落进池里（cuMemCreate 的物理显存不
        # 还给驱动，最多 128 页 = 4GB）。不排空就是"DiT 阶段里躺着别人的页"。
        # COMFY_POOL_DRAIN=0 关掉做对照。
        if slotring_config.env("COMFY_POOL_DRAIN", "1") == "1":
            _pool = int(_mv.page_pool_drain(device) or 0)
        _trim = int(_mv.vbars_trim(4 << 30) or 0)
    except Exception as _e:
        logging.warning("[preload] pool drain/trim 失败: %r", _e)
    n_blk = n_mod = n_resolved = 0
    for entry in list(queue):
        if entry is None:
            continue
        try:
            mods = _db_collect(entry)
        except Exception:
            mods = []
        if not mods:
            continue
        try:
            _mpf.pin_modules(mods, device, dtype, sync=True)
            n_blk += 1
            n_mod += len(mods)
            # 预搬之后必须把每个模块"解析"一次：pin 路径只做 fault+pin（页进显存）
            # 并把 _prefetch 准备好，真正把 _v_weight/_v_bias 解析出来的是消费者路径
            # resolve_cast_module_with_vbar。不解析的话，采样时消费者拿不到张量，
            # 只能再 cast 一次 ⇒ 整张 DiT 又被搬一遍（这就是"页在显存里但搬运没清零"）。
            # 解析一次之后，采样期每个模块走 resident 分支、零搬运。
            n_res = 0
            for s in mods:
                try:
                    comfy.ops.resolve_cast_module_with_vbar(s, dtype, device, None, None, False)
                    n_res += 1
                except Exception as _re:
                    if n_res == 0:
                        logging.warning("[preload] resolve 失败: %r", _re)
            n_resolved += n_res
        except Exception as e:
            logging.warning("[preload] block failed: %r", e)
    logging.info("[preload] blocks=%d mods=%d resolved=%d 排空页池=%.2fGB trim=%.2fGB t=%.1fs",
                 n_blk, n_mod, n_resolved, _pool / (1 << 30), _trim / (1 << 30),
                 _t.perf_counter() - _t0)


def _win_note_block(mods):
    """记录一个【刚成为当前块】的块在 vbar 里的地址 span（= 它的页号区间）。
    块顺序 = 地址顺序（bump 分配器），所以最近 N 块的 min 起点就是窗口地板。"""
    if not WIN_RELEASE or not mods:
        return
    vb = None
    lo = hi = None
    for s in mods:
        v = getattr(s, "_v", None)
        if not v:
            continue
        try:
            vb = v[0]
            a, sz = int(v[1]), int(v[2])
        except Exception:
            continue
        lo = a if lo is None else min(lo, a)
        hi = (a + sz) if hi is None else max(hi, a + sz)
    if vb is None or lo is None:
        return
    lst = _WIN_SPANS.setdefault(id(vb), [])
    lst.append((lo, hi))
    if len(lst) > WIN_KEEP_BLOCKS:
        del lst[:-WIN_KEEP_BLOCKS]
    _WIN_ST["blocks"] += 1


def _win_release(vbar):
    """把窗口地板以下（= 更早退役的块）的整页 unmap 回物理页池。
    契约：调用点已等过消费完成事件（延迟 unpin 落地路径）⇒ 不需要同步。
    返回释放的页数。地板以上（在飞窗口）一律不碰。"""
    if not WIN_RELEASE:
        return 0
    lst = _WIN_SPANS.get(id(vbar))
    if not lst or getattr(vbar, "_ptr", None) is None:
        return 0
    floor = min(l[0] for l in lst)
    page = 32 << 20
    try:
        n = (floor - int(vbar.base_addr)) // page
    except Exception:
        return 0
    if n <= 0:
        return 0
    try:
        freed = int(vbar.release_pages(int(vbar.base_addr), n * page) or 0) // page
    except Exception:
        return 0
    if freed:
        _WIN_ST["pages"] += freed
        _WIN_ST["gb"] += freed * page / (1 << 30)
    return freed


def _win_log_if_due(vbs):
    """每 25 块打一行：[win-rel]（释放量）+ resident（= 窗口真实驻留）+ free。"""
    _b = _WIN_ST["blocks"]
    if not _b or _b % 25 != 0 or _WIN_ST.get("_logged") == _b:
        return
    _WIN_ST["_logged"] = _b
    try:
        import comfy.slotring_vram as _vram
        _res = sum(float(vb.loaded_size()) for vb in vbs) / (1 << 30)
        _free = _vram.available() / (1 << 30)
        logging.info("[win-rel] blocks=%d released=%d pages (%.2fGB cum) | resident=%.2fGB free=%.2fGB",
                     _b, _WIN_ST["pages"], _WIN_ST["gb"], _res, _free)
    except Exception:
        pass


def _unpin_now(unpins, vblock, ordered=False):
    # Phase B：ordered=True 走事件有序版（无 cuCtxSynchronize 停世界）——
    # 仅限已用计算完成事件证明顺序的延迟落地/终结冲洗路径。
    # Phase C：_ptr 为空 = vbar 已被 teardown 释放——跳过（UAF 根修，落地前守卫）。
    _mv = comfy_aimdo.model_vbar
    fn = getattr(_mv, "vbar_unpin_ordered", None) if ordered else None
    if fn is None:
        fn = _mv.vbar_unpin
    # mod1(mv, p, do_free = p >= mv->watermark, false)——**水位线之上的页在 unpin 时
    # 会被顺手拆掉**。而水位线会被 vbars_free / vbars_free_for_vbar 的单向下压改小
    # （一次失败的分配就会让它降一格），于是"解 pin"变成"拆页"，常驻集永远长不起来
    # 水位线抬回 max_size（纯赋值、无驱逐、无同步）。COMFY_UNPIN_WM_KEEP=1 开启。
    if slotring_config.env("COMFY_UNPIN_WM_KEEP", "1") == "1":
        try:
            _vb = unpins[0][0] if unpins else (vblock[0] if vblock is not None else None)
            if _vb is not None and getattr(_vb, "_ptr", None) is not None:
                _vb.set_watermark(_vb.max_size)
        except Exception:
            pass
    for v in unpins:
        try:
            if v is not None and getattr(v[0], "_ptr", None) is not None:
                fn(v)
        except Exception:
            pass
    if vblock is not None:
        try:
            if getattr(vblock[0], "_ptr", None) is not None:
                fn(vblock)
        except Exception:
            pass
    if ordered:
        try:
            _vbs = []
            for _v in list(unpins) + ([vblock] if vblock is not None else []):
                if _v is None:
                    continue
                _vb = _v[0]
                if _vb is not None and all(_vb is not _x for _x in _vbs):
                    _vbs.append(_vb)
            for _vb in _vbs:
                _win_release(_vb)
            _win_log_if_due(_vbs)
        except Exception:
            pass


def defer_module_unpin(vbar_alloc, device):
    """uncast 路径（cast_bias_weight / uncast_bias_weight 成对）的解 pin。

    而此刻本模块的 kernel 只是【入队】、GPU 可能还没读这些页。prefetch 线程并发的
    fault 会触发 C 层驱逐（deficit 路径），它只看 pin_count——pin 已归零 ⇒ 把
    仍在被读的页拆掉 ⇒ 噪声型损坏 / launch failure。这正是间歇性劣化的来源。
    修法：把解 pin 绑到「当前计算流的一个事件」上（该事件在已入队 kernel 之后触发），
    交给 _PENDING_UNPIN 按序落地。KEEP_PINNED（采样窗口常驻）时直接跳过。
    """
    if vbar_alloc is None:
        return
    if KEEP_PINNED:
        # 常驻模式：整个采样窗口不释放这些页（页对 GPU 永远有效，零回收等待）
        globals()["_DEFER_UNPIN_KEPT"] = globals().get("_DEFER_UNPIN_KEPT", 0) + 1
        return
    if slotring_config.env("COMFY_DEFER_UNCAST_UNPIN", "1") != "1":
        _unpin_now([vbar_alloc], None)
        return
    try:
        import torch as _torch
        _dev = device if isinstance(device, _torch.device) else None
        ev = _torch.cuda.Event()
        ev.record(comfy.model_management.current_stream(_dev) if _dev is not None
                  else comfy.model_management.current_stream())
    except Exception:
        _unpin_now([vbar_alloc], None)
        return
    _PENDING_UNPIN.append((ev, [vbar_alloc], None))
    globals()["_DEFER_UNPIN_N"] = globals().get("_DEFER_UNPIN_N", 0) + 1
    if len(_PENDING_UNPIN) > max(8, UNPIN_M * 8):
        # 软上限：只在队列异常长时才强制落地（模块级解 pin 每块 ~5 条，
        # 正常由 pop/issue 路径的 _land_pending_unpins 顺带排空）
        _force_land_pending_unpins()
    else:
        _land_pending_unpins()


def _purge_pending_unpin_for(vbar):
    """vbar teardown 钩子：清除引用该 vbar 的 pending 条目（不再落地，防 UAF）。
    条目的计算早已完成（事件机制），不 unpin 只是少一次簿记回收，teardown 会一并释放。
    注意钩子在 _ptr 置空【前】回调——必须按实例身份过滤，不能看 _ptr。"""
    _WIN_SPANS.pop(id(vbar), None)   # 窗口 span 记账随 vbar 一起清（防 id 复用）
    if not _PENDING_UNPIN:
        return
    kept = []
    for ev, unpins, vblock in _PENDING_UNPIN:
        up = [u for u in unpins if u is None or u[0] is not vbar]
        vb = None if (vblock is not None and vblock[0] is vbar) else vblock
        if up or vb is not None:
            kept.append((ev, up, vb))
    _PENDING_UNPIN[:] = kept


def _force_land_pending_unpins():
    """fault-OOM 钩子：强制落地全部延迟 unpin（等事件→unpin），把页还给池。
    拷贝写未映射 VA → 噪点型损坏。OOM 时此钩子还页，随后 fault 重试。"""
    import time as _t
    _h0 = _t.perf_counter()
    _n0 = len(_PENDING_UNPIN)
    _waits = []
    while _PENDING_UNPIN:
        _w0 = _t.perf_counter()
        try:
            _PENDING_UNPIN[0][0].synchronize()
        except Exception:
            pass
        _waits.append(round((_t.perf_counter() - _w0) * 1000))
        _land_pending_unpins()
        if _PENDING_UNPIN:
            try:
                _unpin_now(*_PENDING_UNPIN.pop(0)[1:], ordered=True)
            except Exception:
                pass
    _dt = (_t.perf_counter() - _h0) * 1000
    _hb = globals().setdefault("_HOOK_BRK", [])
    _hb.append(round(_dt))
    if len(_hb) >= 50:
        _lg = logging
        _lg.warning("[hook-brk] n=%d total=%.1fs avg=%.0fms max=%.0fms | last: pending=%d waits=%s",
                    len(_hb), sum(_hb) / 1000, sum(_hb) / len(_hb), max(_hb), _n0, _waits[:6])
        globals()["_HOOK_BRK"] = []


try:
    comfy_aimdo.model_vbar.on_free(_purge_pending_unpin_for)
    comfy_aimdo.model_vbar.set_oom_hook(_force_land_pending_unpins)
except Exception:
    pass

# 抢——若另有线程长时间持 GIL（不释放 GIL 的 C 调用/ctypes 回调），本探针的 sleep
# 超时量即等于持有时长。用于判定「fault 的 1.5s 到底在等什么」。
if slotring_config.env("COMFY_GIL_PROBE", "0") == "1":
    def _gil_probe():
        import time as _t
        import logging as _lg
        _n = 0
        _mx = 0.0
        while True:
            t0 = _t.perf_counter()
            _t.sleep(0.002)
            dt = _t.perf_counter() - t0
            if dt > 0.05:
                _n += 1
                if dt > _mx:
                    _mx = dt
                if _n <= 40 or _n % 100 == 0:
                    _lg.warning("[gil-probe] #%d sleep overshoot=%.0fms max=%.0fms", _n, dt * 1000, _mx * 1000)
    try:
        import threading as _thr
        _thr.Thread(target=_gil_probe, name="gil-probe", daemon=True).start()
    except Exception:
        pass


def _land_pending_unpins():
    """按消费序落地已完成的延迟 unpin；遇到第一个未完成事件即停（保序）。
    顺序已由事件证明 → 用有序版（免每块两次全设备停世界）。"""
    while _PENDING_UNPIN:
        ev, unpins, vblock = _PENDING_UNPIN[0]
        try:
            if not ev.query():
                break
        except Exception:
            pass
        _PENDING_UNPIN.pop(0)
        _unpin_now(unpins, vblock, ordered=True)


_QUEUE_DB = {}

def _queue_state(queue):
    """队列状态（唯一入口）。st 持 queue 强引用 ⇒ id(queue) 在 st 存活期间不会
    被下一个队列复用。只按 id 索引的 `_QUEUE_DB.setdefault(id(queue), {})` 不行：
    队列被 GC 后 id 会被复用 ⇒ `[preload] preloaded` 标记会串到下一个队列。
    """
    key = id(queue)
    st = _QUEUE_DB.get(key)
    if st is None or st.get("_q") is not queue:
        st = {"_q": queue}
        _QUEUE_DB[key] = st
    return st

def _ring_excluded(sm):
    """可写权重不进环：它是跨步保留的运行期缓冲（前缀 K/V 缓存等），
    环的 H2D 源是文件切片、槽又会被下一块覆写，写进去的内容既回不到
    搬运源也留不到下一步 ⇒ 必须走普通 vbar pin（fault 后常驻）。"""
    try:
        return isinstance(sm, comfy.ops.WritableWeight)
    except Exception:
        return False


def _db_collect(entry):
    mods = []
    for root in (entry if isinstance(entry, (list, tuple)) else (entry,)):
        for sm in root.modules():
            if hasattr(sm, "_v") and not _ring_excluded(sm):
                mods.append(sm)
    return mods

def _db_issue_next(queue, device, dtype):
    import comfy.model_prefetch as _mpf
    try:
        _qn = getattr(_db_issue_next, "_n", 0) + 1
        _db_issue_next._n = _qn
        if _qn <= 6 or _qn % 50 == 0:
            logging.info("[db-q] call#%d len=%d types=%s", _qn, len(queue),
                         [type(e).__name__ if e is not None else "None" for e in queue[:3]])
        st = _queue_state(queue)
        # pending 是 FIFO 队列（深度 = LOOKAHEAD）。
        # pendq[i] 恒对应 queue[i]（已发行未消费），故「下一个待发行」= queue[len(pendq)]。
        pendq = st.setdefault("pendq", [])
        if LOOKAHEAD <= 1:
            # 单槽 pending（向后兼容，可选）
            pendq = pendq[:1]
            st["pendq"] = pendq
        _n_issue = LOOKAHEAD - len(pendq)
        if _n_issue <= 0:
            return
        _la_first = len(pendq) == 0
        for _li in range(_n_issue):
            _rel = len(pendq)
            if _rel >= len(queue):
                break
            nxt = queue[_rel]
            if nxt is None:
                break
            mods = _db_collect(nxt)
            if not mods:
                # 保持 pendq 与 queue 的索引对齐：占位（消费侧会跳过同步）
                pendq.append((None, [], False, False))
                continue
            if _qn <= 6:
                logging.info("[db-q] call#%d rel=%d nxt=%s mods=%d", _qn, _rel, type(nxt).__name__, len(mods))
            import time as _t
            s_prev = st.get("slot", -1)
            slot = (s_prev + 1) % max(2, CAST_SLOTS if CAST_SLOTS > 0 else 2)
            st["slot"] = slot
            _slot_stream = None
            if CAST_SLOTS > 0:
                try:
                    if isinstance(device, torch.device) and device.index is not None:
                        di = device.index
                    else:
                        di = torch.cuda.current_device()
                    # castbuf(slot s_k) 的最末读者 = resolve(k)（本 pop 头 fin 里入队）——
                    # bud_ev0 恰在 fin 之后记录，正好覆盖它。登记到 s_k（= s_prev），
                    # 该槽的下一次使用者（k+SLOTS）等这个事件再写。
                    # 早在此前各 pop 里登记过了）。
                    if _li == 0:
                        _pev = st.get("bud_ev0")
                        if _pev is not None and s_prev >= 0:
                            _SLOT_STREAM_EV[(di, s_prev)] = _pev
                    # 深流水下先落地已完成的延迟 unpin（还页给 fault，治驱逐 churn）
                    _land_pending_unpins()
                    _slot_stream = _SLOT_STREAMS.get((di, slot))
                    if _slot_stream is None:
                        _slot_stream = torch.cuda.Stream(device=device, priority=0)
                        _SLOT_STREAMS[(di, slot)] = _slot_stream
                    war_ev = _SLOT_STREAM_EV.get((di, slot))
                    if war_ev is not None and not NO_WAR:
                        # 槽感知 WAR 边（必须在拷贝入队前入队）：运输只等它的
                        # cast 槽上一位块（相对本块 -SLOTS）的 resolve 完成事件。
                        try:
                            _war0 = torch.cuda.Event(enable_timing=True)
                            _war0.record(_slot_stream)
                            st["bud_war0"] = _war0
                        except Exception:
                            st["bud_war0"] = None
                        _slot_stream.wait_event(war_ev)
                except Exception:
                    _slot_stream = None
            _t0i = _t.perf_counter()
            if _li == 0:
                _cs0 = _cs1 = None
                _rd0 = _rd1 = None
                _cstream = None
                if _slot_stream is not None:
                    try:
                        _cs0 = torch.cuda.Event(enable_timing=True)
                        _cs0.record(_slot_stream)
                    except Exception:
                        _cs0 = None
                    try:
                        # 拷贝流 = read_file_to_device 实际发读的流，键与它一致
                        # （(device_index, 槽流句柄)）。注意 slot_copy_stream(torch.device,..)
                        # 内部 int(device) 会抛 TypeError，这里直接用 _copy_stream。
                        _cstream = comfy_aimdo.host_buffer._copy_stream(di, int(_slot_stream.cuda_stream))
                        _rd0 = torch.cuda.Event(enable_timing=True)
                        _rd0.record(_cstream)
                    except Exception:
                        _cstream = None
                        _rd0 = None
            o_stream, ff = _mpf.pin_modules(mods, device, dtype, sync=False, defer=True, cast_slot=slot, issue_stream=_slot_stream)
            if _li == 0:
                if _slot_stream is not None and _cs0 is not None:
                    try:
                        _cs1 = torch.cuda.Event(enable_timing=True)
                        _cs1.record(_slot_stream)
                    except Exception:
                        _cs1 = None
                if _rd0 is not None and _cstream is not None:
                    try:
                        _rd1 = torch.cuda.Event(enable_timing=True)
                        _rd1.record(_cstream)
                    except Exception:
                        _rd1 = None
                st["bud_copy"] = ((_cs0, _cs1) if (_cs0 is not None and _cs1 is not None) else None)
                st["bud_read"] = ((_rd0, _rd1) if (_rd0 is not None and _rd1 is not None) else None)
            pendq.append((o_stream, mods, ff, _slot_stream is not None))
            globals().setdefault("_BLK_T", []).append(("iss", round((_t.perf_counter() - _t0i) * 1000)))
        if LOOKAHEAD > 1:
            st["issued"] = st.get("issued", 0) + 1
            if _qn % 25 == 0:
                logging.info("[db-la] call#%d pendq=%d lookahead=%d depth=%d",
                             _qn, len(pendq), LOOKAHEAD, len(queue))
        try:
            if _qn <= 5 or _qn % 25 == 0:
                import comfy_aimdo.model_vbar as _mv
                _c = _mv._VF_CUM
                _c2 = globals().setdefault("_VF_CUM_SNAP", [0, 0.0, 0, 0.0, 0.0, 0.0])
                _dn = _c["n"] - _c2[0]
                _dt = _c["t"] - _c2[1]
                _ds = _c["slow50"] - _c2[2]
                _dsw = _c["sw"] - _c2[3]
                _df1 = _c["f1"] - _c2[4]
                _dhk = _c["hk"] - _c2[5]
                _dcpu = _c.get("cpu", 0.0) - (_c2[6] if len(_c2) > 6 else 0.0)
                _c2[0], _c2[1], _c2[2] = _c["n"], _c["t"], _c["slow50"]
                _c2[3], _c2[4], _c2[5] = _c["sw"], _c["f1"], _c["hk"]
                if len(_c2) > 6:
                    _c2[6] = _c.get("cpu", 0.0)
                else:
                    _c2.append(_c.get("cpu", 0.0))
                _iss = [v for k, v in globals().get("_BLK_T", []) if k == "iss"]
                import comfy.slotring_vram as _vram
                _freegb = _vram.available(device) / (1 << 30)
                logging.info("[db-iss] call#%d free=%.2fGB fault_n=%d fault_t=%.2fs cpu=%.2fs slow>50ms=%d | sw=%.2fs f1=%.2fs hook=%.2fs"
                             " | hist <1ms=%d <10=%d <50=%d <200=%d big=%d | iss_sum=%.2fs n=%d",
                             _qn, _freegb, _dn, _dt, _dcpu, _ds, _dsw, _df1, _dhk,
                             _c["b_1ms"], _c["b_10ms"], _c["b_50ms"], _c["b_200ms"], _c["b_big"],
                             sum(_iss) / 1000.0, len(_iss))
        except Exception:
            pass
    except Exception as e:
        logging.warning("[db] issue_next failed: %s", e)


# =====================================================================
# 槽环（COMFY_RING_GB>0）：用 N GB 的环替代整张 UNet 的全驻留
# ---------------------------------------------------------------------
# 目标：DiT 驻留 ≤ 环容量、无纯搬运段、端到端不劣化。
# 结构（三件事，缺一不可）：
#   ① 工人线程（独占一条流 S_w）按块序把权重搬进环：pin_modules(sync=True) 走
#      既有的 fault+拷贝路径，搬完 resolve 一次（把 _v_weight 解析出来，消费者
#      才走得到 resident 快路径）。窗口 = RING_BUDGET 字节 ⇒ 环内的块数自动 = 4GB/390MB。
#   ② 消费者（采样线程）在 pop(k) 处只做两件事：记录「块 k-1 计算已入队」的事件
#      （= 工人退役它的凭据），等「块 k 就绪」的事件（工人跑在前面时该事件早已触发）。
#      消费者【不再自己 pin】——这就是把「算一块等一块」拆成流水线的落点。
#   ③ 工人用 Ev_done 触发退役：unpin + release_pages 把该块的页真正还给页池
#      （只还【不被环内其它块占用】的页——块边界共享页留给邻居）。
#      页进池可复用 ⇒ 环的 128 页是固定的物理集，不会每块 cuMemCreate。
# =====================================================================
try:
    _si = float(slotring_config.env("COMFY_SWITCH_INTERVAL", "0"))
    if _si > 0:
        import sys as _sys_si
        _sys_si.setswitchinterval(_si)
        logging.warning("[ring] python switchinterval=%.5f", _si)
except Exception:
    pass
_SOLO_CACHE = {}


def _solo_slots(device, slot, nslot):
    """按 (device, slot, nslot) 缓存独立分配的槽张量列表（实验开关）。"""
    key = (str(device), int(slot), int(nslot))
    ent = _SOLO_CACHE.get(key)
    if ent is not None:
        try:
            logging.info("[ring-solo] 复用独立槽 n=%d slot=%.0fMB buf=0x%x",
                         len(ent), slot / float(1 << 20), ent[0].data_ptr())
        except Exception:
            pass
        return ent
    lst = [torch.empty(int(slot), dtype=torch.uint8, device=device) for _ in range(int(nslot))]
    _SOLO_CACHE[key] = lst
    logging.info("[ring-solo] 新建独立槽 n=%d slot=%.0fMB", len(lst), slot / float(1 << 20))
    return lst


_SOLO_KEEP = []


def _solo_new(device, slot, nslot):
    """每步新建独立槽张量，保留最近两代防止异步 GPU 内核未完成即释放。"""
    lst = [torch.empty(int(slot), dtype=torch.uint8, device=device) for _ in range(int(nslot))]
    try:
        _SOLO_KEEP.append(lst)
        while len(_SOLO_KEEP) > 2:
            _SOLO_KEEP.pop(0)
        logging.info("[ring-solo] 新建 %d 槽 slot=%.0fMB 保留代=%d",
                     len(lst), slot / float(1 << 20), len(_SOLO_KEEP))
    except Exception:
        pass
    return lst


RING_GB = float(slotring_config.env("COMFY_RING_GB", "0"))
RING_ON = RING_GB > 0
_RING_BUDGET = int(RING_GB * (1 << 30))
_RING_PAGE = 32 << 20
if RING_ON and PRELOAD_QUEUE:
    logging.warning("[ring] COMFY_RING_GB 与 COMFY_PRELOAD_QUEUE 互斥"
                    "（前者=环，后者=整张全驻留）⇒ 关掉 PRELOAD_QUEUE")
    PRELOAD_QUEUE = False
# 环只对「整段权重明显大于环」的块队列生效（TE/VAE 的小队列不受影响）
_RING_MIN_BYTES = int(float(slotring_config.env("COMFY_RING_MIN_GB", "0")) * (1 << 30))
# 认领信息走 transformer_options["slotring"]（ComfyUI 的逐模型通道），在
# make_prefetch_queue 里落到队列对象上，_ring_claim 按它决定。
# 没串联节点的模型一律不开环 —— 显存交回 aimdo 自己的按需管理。
# COMFY_RING_ALL=1 回到旧行为（所有模型都按启动脚本的 COMFY_RING_GB 决定），
# 基准脚本 ring_run.py 用它。
_RING_ALL = slotring_config.env("COMFY_RING_ALL", "0") == "1"


class _RingQueue(list):
    """块队列 + 一个「本队列的模型有没有认领环」的标记。

    list 子类对索引/迭代完全透明，所以下游（_ring_pop / _ring_worker /
    _db_issue_next）不需要改。标记挂在对象上而不是 id(queue) 字典里，是为了
    避开 id 复用问题。
    """

    __slots__ = ("ring_optin",)
_RING_DB = {}       # id(queue) -> st（st 持 queue 强引用 ⇒ id 在 st 存活期间不会被复用）
_RING_PREV = [None]  # weakref(ref) 到上一个环缓冲，仅用于「谁还引用着它」的诊断
_RING_REUSE = {}      # device -> (nbytes, tensor)：跨步复用同一个环缓冲，绝不允许两个并存
_RING_WORK_STREAMS = {}  # str(device) -> torch.cuda.Stream：按设备复用工人流，避免每 forward 泄漏流/句柄
_RING_VERIFY_BASE = {}   # (id(mod), n8) -> (s_all, s_head, s_tail)
_RING_LOCK = threading.Lock()
_SRC_BASE = {}  # 块号 -> 源 CRC 基线（COMFY_RING_SENTINEL=1 时用）
_MOD_BASE = {}  # 块号 -> 各模块槽内落点 CRC 基线（模块级哨兵）
_RING_ST = {"rings": 0, "blocks": 0, "evict": 0, "rel_gb": 0.0, "late": 0}
# 分片 CUDA 流与分片线程池按需复用，避免每块重复建流与建线程耗尽句柄/线程资源。
_RING_SHARD_STREAMS = {}
_RING_PIN_POOL = None
_RING_PIN_POOL_LOCK = threading.Lock()

# ===== 装载期记账：环模型注册表（零硬编码）=====
# 键 = id(vbar)。vbar 挂在 torch 模型的 dynamic_vbars[device] 上，同一模型跨步、
# 跨 patcher（clone 共享 torch 模型）都是同一个对象 ⇒ 归属判定就是身份比对，
# 不需要类名白名单，也不需要扫模块树。装载期（load_models_gpu）据此把
_RING_MODELS = {}
_RING_MODELS_LOCK = threading.Lock()


def _ring_model_register(st):
    ""
    vbar = st.get("vbar")
    if vbar is None:
        return
    try:
        loaded = int(vbar.loaded_size() or 0)
    except Exception:
        loaded = 0
    with _RING_MODELS_LOCK:
        _old = _RING_MODELS.get(id(vbar)) or {}
        _RING_MODELS[id(vbar)] = {
            "ref": weakref.ref(vbar),
            "ring_bytes": int(st["nslot"]) * int(st["slot"]),
            "vbar_bytes": loaded,
            # 峰值按本步重置基线（判增量而非跨 prompt 绝对值），避免历史非环常驻误报。
            "vbar_base": loaded,
            "vbar_peak": loaded,
            "ts": __import__("time").time(),
            "name": _old.get("name"),
        }


def _ring_model_refresh(st):
    """环收尾时刷新 vbar 驻留与【峰值】。

    步末驻留 = 环管理下该阶段的稳态占用；跨步取 max = 该阶段采样期的实际胃口，
    装载期驱逐用它判定「当前阶段是否装得下」。阶段实需按峰值算，其余阶段就该让位。
    """
    vbar = st.get("vbar")
    if vbar is None:
        return
    try:
        loaded = int(vbar.loaded_size() or 0)
    except Exception:
        return
    with _RING_MODELS_LOCK:
        e = _RING_MODELS.get(id(vbar))
        if e is not None:
            e["vbar_bytes"] = loaded
            e["vbar_peak"] = max(int(e.get("vbar_peak") or 0), loaded)
            e["ts"] = __import__("time").time()
            # 本步相对登记时的增量：判「权重是不是在走全量驻留」要看增量，
            # 不能看绝对值——环开前它可能已经被上一轮（环关）整块驻留了。
            _growth = int(loaded) - int(e.get("vbar_base") or 0)
            # ★ 环被绕过守卫：环开时该模型自己的 vbar 驻留应是
            # 滑动窗口（与环同量级）。**本步新增**超过环预算 3 倍
            # ⇒ 权重在走全量驻留路，不是环在流式——这必须是 ERROR，
            # 不是可接受的「大胃口」。（注意 [ring-mem] 的 vbar= 是全进程
            # 口径含其他模型；这里判的是本模型自己的 vbar。）
            # 判增量而不是绝对值：环开前模型可能已被上一轮整块驻留（环关那轮），
            # 拿绝对值判会给每一步刷一条假 ERROR，而环其实在流式。
            try:
                _ring_b = int(e.get("ring_bytes") or 0)
                if _ring_b > 0 and _growth > 3 * _ring_b:
                    logging.error(
                        "[ring] 环被绕过：本步 vbar 驻留新增 %.2fGB > 3×环预算 %.2fGB"
                        "——权重走了全量驻留路，环没有在流式（查 pin 路径/释放路径）",
                        _growth / (1 << 30), _ring_b / (1 << 30))
            except Exception:
                pass


def _ring_models_live():
    """清掉死引用后的 [(vbar, entry)]。"""
    out = []
    with _RING_MODELS_LOCK:
        for k in list(_RING_MODELS.keys()):
            e = _RING_MODELS[k]
            vbar = e["ref"]()
            if vbar is None:
                del _RING_MODELS[k]
                continue
            out.append((vbar, e))
    return out


def _slotring_chained(patcher):
    """是否被 SlotRingEnable 串联过：节点在串联时写进 transformer_options 的记录
    （model_options 会被下游节点 clone 深拷贝传播，patcher 自定义属性不会）。
    这是首次装载（forward 还没跑、环还没建）时唯一的凭据。"""
    try:
        mo = getattr(patcher, "model_options", None) or {}
        return bool((mo.get("transformer_options") or {}).get("slotring", False))
    except Exception:
        return False


def ring_accounting(patcher):
    """某个 patcher 是否归槽环管理 + 装载期记账用的环/vbar 字节。

    返回 dict：
    - managed: 是否归环管（source 非空即 True）
    - source: "ring"（它的 vbar 上建过环）· "chained"（被节点串联，首次装载凭据）· ""（不归环管）
    - ring_bytes: 实际环预算。建过环用该模型自己的 nslot*slot；
      还没建过用全局预算 _RING_BUDGET（环要分配的上限）。
    - vbar_bytes: 该模型的 vbar 驻留（没测过为 0，调用方按通用公式兜底）。
    - vbar_peak: 该模型采样期 vbar 驻留【峰值】（没测过为 0）——
      阶段实需 = min(model_size, ring + peak)；未测过按全模型兜底。
    """
    ring_bytes = 0
    vbar_bytes = 0
    vbar_peak = 0
    source = ""
    base = getattr(patcher, "model", None)
    vbars = getattr(base, "dynamic_vbars", None) or {}
    try:
        for vbar, e in _ring_models_live():
            if any(v is vbar for v in vbars.values()):
                source = "ring"
                ring_bytes = int(e.get("ring_bytes") or 0)
                vbar_bytes = int(e.get("vbar_bytes") or 0)
                vbar_peak = int(e.get("vbar_peak") or 0)
                if not e.get("name"):
                    e["name"] = getattr(base, "__class__",
                                         type(base)).__name__
                break
    except Exception:
        source = ""
        ring_bytes = 0
        vbar_bytes = 0
        vbar_peak = 0
    if not source and _slotring_chained(patcher):
        source = "chained"
    if source:
        if ring_bytes <= 0 and RING_ON:
            ring_bytes = int(_RING_BUDGET or 0)
        return {"managed": True, "source": source, "ring_bytes": ring_bytes,
                "vbar_bytes": vbar_bytes, "vbar_peak": vbar_peak}
    return {"managed": False, "source": "", "ring_bytes": 0,
            "vbar_bytes": 0, "vbar_peak": 0}


def ring_models_summary():
    ""
    out = []
    for vbar, e in _ring_models_live():
        try:
            loaded = int(vbar.loaded_size() or 0)
        except Exception:
            loaded = 0
        out.append({"name": e.get("name"), "ring_gb": round(e["ring_bytes"] / (1 << 30), 2),
                    "vbar_measured_gb": round(loaded / (1 << 30), 2),
                    "vbar_peak_gb": round(e.get("vbar_peak", 0) / (1 << 30), 2)})
    return out


def _ring_pin_pool(n):
    global _RING_PIN_POOL
    with _RING_PIN_POOL_LOCK:
        if _RING_PIN_POOL is None or getattr(_RING_PIN_POOL, "_max_workers", 0) < n:
            _RING_PIN_POOL = concurrent.futures.ThreadPoolExecutor(
                max_workers=max(2, n), thread_name_prefix="ring-pin"
            )
        return _RING_PIN_POOL


def _ring_pin_pool_clear_slots(n=8):
    """让常驻分片池的每条线程清掉自己的环槽视图（线程局部）。

    池是跨步复用的：线程的 `_RING_TLS.buf` 是上一步环缓冲的切片，不清就会
    把上一个环钉在显存里 —— 实测下一步开环时环块出现两份（3.90GB×2）。
    投进去的是空任务，线程空闲时立刻执行；不等结果，避免拖慢收尾。"""
    pool = _RING_PIN_POOL
    if pool is None:
        return
    try:
        nw = int(getattr(pool, "_max_workers", 0) or 0)
    except Exception:
        nw = 0
    futs = []
    for _ in range(max(nw, n)):
        try:
            futs.append(pool.submit(lambda: comfy.ops.set_ring_slot(None)))
        except Exception:
            break
    for _f in futs:
        try:
            _f.result(timeout=2.0)
        except Exception:
            pass


def _proc_counts():
    """(OS threads, handles) —— 只用于每 pass 诊断，不参与任何判决。"""
    try:
        import psutil
        p = psutil.Process()
        handles = int(p.num_handles()) if hasattr(p, "num_handles") else -1
        return int(p.num_threads()), handles
    except Exception:
        pass
    try:
        import ctypes
        from ctypes import wintypes
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        cnt = wintypes.DWORD()
        k32.GetProcessHandleCount(k32.GetCurrentProcess(), ctypes.byref(cnt))
        return int(threading.active_count()), int(cnt.value)
    except Exception:
        return int(threading.active_count()), -1


def _ring_block_info(mods):
    """(vbar, [(lo_page, hi_page), ...], distinct_pages, span_bytes) —— 仅用于
    开环时的【布局诊断】与总量核算，不再用于释放（环是常驻缓冲）。

    ⚠ 不能用「块的 min..max 整段 span」：同一块内的模块在 vbar VA 上相距 5-13GB
    （vbar 按 pin 子集存了多份副本），整段 span 会把整块地址空间都算成本块权重，
    窗口节流会彻底失效。
    """
    vbar = None
    ranges = []
    seen = set()
    for s in mods:
        v = getattr(s, "_v", None)
        if not v:
            continue
        try:
            vb, a, sz = v[0], int(v[1]), int(v[2])
        except Exception:
            continue
        if vbar is None:
            vbar = vb
        elif vb is not vbar:
            continue          # 跨 vbar 的模块：本环只认第一个 vbar
        try:
            base = int(vb.base_addr)
        except Exception:
            continue
        plo = (a - base) // _RING_PAGE
        phi = (a - base + sz + _RING_PAGE - 1) // _RING_PAGE
        if phi <= plo:
            phi = plo + 1
        try:
            np = int(vb.get_nr_pages())
            if phi > np:
                phi = np
        except Exception:
            pass
        if phi <= plo:
            continue
        ranges.append((plo, phi))
        seen.update(range(plo, phi))
    return vbar, ranges, len(seen), len(seen) * _RING_PAGE


def _ring_mod_bytes(mods):
    """本块要拷进环的字节数。
    ⚠ 必须与 cast_modules_with_vbar 里的 dest_size 同口径
    按 `_v[2]` 分配槽后 `溢出=150`（250 次 cast 里 150 次装不下），环只用了不到一半。"""
    n = 0
    for s in mods:
        try:
            n += int(comfy.memory_management.vram_aligned_size([s.weight, s.bias]))
        except Exception:
            try:
                n += int(s._v[2])
            except Exception:
                pass
    return n


# 背景（MOSS 生图，50 步 / CFG 两 pass）：每 pass 搬 8.86GB，计算只有 0.62s；
# 做法：环认领时把每个块的 weight/bias 拷进**真正 pinned** 的宿主缓冲，并把模块的
# Parameter 换成缓冲上的视图；之后环的 H2D 源就是 pinned，不再走 comfy.pinned_memory，
# 也不再做 D2H 回填。原 mmap 张量的引用随之释放，块权重的文件页不再被触碰，
# OS 可回收；非块张量（embedding/final 等）仍指向同一文件，所以映射本身还在。
# 只处理普通浮点 CPU 张量；量化/非连续/已在显存的模块跳过，走原路径。
# 开关：COMFY_RING_PIN_SRC=0 关闭（默认开）。
_RING_PIN_SRC_ON = slotring_config.env("COMFY_RING_PIN_SRC", "1") == "1"
def _setattr_flag(obj, name, val):
    try:
        object.__setattr__(obj, name, val)
    except Exception:
        try:
            obj.__dict__[name] = val
        except Exception:
            pass


def _ring_pin_copy(dst, src):
    """把 src 的原始字节拷进 dst。量化张量按内部张量逐个拷，避免 copy_ 走量化语义。"""
    if getattr(src, "_qdata", None) is not None:
        di, _ = dst.__tensor_flatten__()
        si, _ = src.__tensor_flatten__()
        for a, b in zip(di, si):
            getattr(dst, a).copy_(getattr(src, b))
    else:
        dst.copy_(src)


def _ring_pin_sources(mods_l):
    """把环接管的块权重搬进 pinned 宿主缓冲，并替换 Parameter 的 storage。
    任何异常只跳过该模块，不影响原有路径。返回 (成功模块数, 字节数)。"""
    import time as _t
    if not _RING_PIN_SRC_ON:
        return 0, 0
    try:
        import comfy.system_memory as _sm
        _avail = int(_sm.virtual_memory_available())
    except Exception:
        _avail = 1 << 62
    _t0 = _t.perf_counter()
    _n = 0
    _b = 0
    _skip = 0
    _why = {}

    def _skip_one(reason):
        nonlocal _skip
        _skip += 1
        _why[reason] = _why.get(reason, 0) + 1

    for mods in mods_l:
        for s in mods:
            try:
                if getattr(s, "_ring_source_pinned", False):
                    continue
                w = getattr(s, "weight", None)
                b = getattr(s, "bias", None)
                if w is None or w.device.type != "cpu":
                    _skip_one("非CPU(dev=%s)" % (None if w is None else w.device.type))
                    continue
                # 量化权重（video int8 / moss int8）暂不转换：它的内部张量布局与
                # 反量化路径绑定，换 storage 风险大于收益；视频档的环本来就
                if getattr(w, "_qdata", None) is not None:
                    _skip_one("量化")
                    continue
                if not w.is_floating_point() or not w.is_contiguous():
                    _skip_one("非浮点/非连续")
                    continue
                if b is not None and (b.device.type != "cpu" or not b.is_contiguous()
                                      or not b.is_floating_point()):
                    _skip_one("bias")
                    continue
                try:
                    if w.is_pinned() and (b is None or b.is_pinned()):
                        _setattr_flag(s, "_ring_source_pinned", True)
                        continue
                except Exception:
                    pass
                need = int(comfy.memory_management.vram_aligned_size([w, b]))
                if need <= 0:
                    continue
                if _avail < need + (2 << 30):
                    logging.warning("[ring-pin-src] 跳过：可用内存 %.2fGB < 需要 %.2fGB + 2GB",
                                    _avail / (1 << 30), need / (1 << 30))
                    _skip_one("内存不足")
                    continue
                try:
                    buf = torch.empty(need, dtype=torch.uint8, pin_memory=True)
                    if not buf.is_pinned():
                        raise RuntimeError("torch pin_memory 返回的不是 pinned 缓冲")
                except Exception as _pe:
                    logging.warning("[ring-pin-src] torch pinned 分配失败（%r）⇒ 本块走原路径", _pe)
                    _skip_one("pinned分配失败")
                    continue
                views = comfy.memory_management.interpret_gathered_like([w, b], buf)
                with torch.no_grad():
                    for _old, _new in zip([w, b], views):
                        if _old is None or _new is None:
                            continue
                        _ring_pin_copy(_new, _old)
                for _name, _new, _old in (("weight", views[0], w), ("bias", views[1], b)):
                    if _new is None:
                        continue
                    _req = bool(getattr(_old, "requires_grad", False))
                    if isinstance(_old, torch.nn.Parameter):
                        _new = torch.nn.Parameter(_new, requires_grad=_req)
                    # _model_dtype 是 patch 阶段设的【计算 dtype】（可能 ≠ 存储 dtype）；
                    # 必须带到新 tensor，否则 tensors_to_geometries 会退回存储 dtype。
                    if hasattr(_old, "_model_dtype"):
                        try:
                            _new._model_dtype = _old._model_dtype
                        except Exception:
                            pass
                    setattr(s, _name, _new)
                try:
                    object.__setattr__(s, "_ring_pin_buf", buf)
                except Exception:
                    try:
                        s.__dict__["_ring_pin_buf"] = buf
                    except Exception:
                        pass
                _setattr_flag(s, "_ring_source_pinned", True)
                _avail -= need
                _n += 1
                _b += need
            except Exception as e:
                _skip_one("异常")
                logging.warning("[ring-pin-src] 模块 %s 转换失败（保持原路径）: %r",
                                type(s).__name__, e)
    if _n:
        logging.warning("[ring-pin-src] %d 个模块 / %.2fGB 权重改为 pinned 宿主缓冲"
                        "（替换 mmap 视图，用时 %.2fs，跳过 %d %s）",
                        _n, _b / (1 << 30), _t.perf_counter() - _t0, _skip, _why or "")
    elif _skip:
        logging.warning("[ring-pin-src] 本轮没有可转换的模块（跳过 %d，原因 %s）", _skip, _why)
    return _n, _b


_RING_DECISION_SEEN = set()


def _ring_decision(level, msg, *args):
    """RING-DECISION 去重：同一决策只打一次（_ring_claim 每个 pop 都会走到）。"""
    try:
        text = msg % args if args else msg
    except Exception:
        text = msg
    if text in _RING_DECISION_SEEN:
        return
    _RING_DECISION_SEEN.add(text)
    logging.log(level, text)


def _ring_claim(queue, device, dtype):
    """首次 pop 时建环 + 起工人线程；同一步内后续 pop 复用同一个 st。
    id(queue) 会被复用（`[preload]` 的 preloaded 标记会串到下个队列）——
    这里 st 持 queue 强引用，id 在 st 存活期间不可能被复用。

    ★ 环 = 一整块常驻显存缓冲（`torch.empty`），槽 = 它的切片。
    消费者（`未就绪=50`、环内恒 6 块）。常驻缓冲下稳态零 VMM 操作、零 cuCtxSynchronize，
    工人只剩 H2D 拷贝本身。"""
    import time as _tq
    _t_claim0 = _tq.perf_counter()
    key = id(queue)
    st = _RING_DB.get(key)
    if st is not None and st.get("queue") is queue:
        return st
    blocks = [e for e in queue if e is not None]
    if not blocks:
        return None
    # ★ 逐模型认领：只有串联了 SlotRingEnable 节点的模型才开环。
    # 没认领（None）时按 COMFY_RING_ALL 回退 —— 默认严格（不开）。
    _optin = getattr(queue, "ring_optin", None)
    if _optin is None:
        _optin = RING_ON and _RING_ALL
    if not _optin:
        if _optin is False:
            # 显式拒绝（make_prefetch_queue 判定过：带 lowvram 补丁 / 节点关闭）：
            # 已经报过一次，不再逐 pop 扫描与刷日志。
            return None
        try:
            _gb = sum(_ring_mod_bytes(_db_collect(r)) for r in blocks[:1]) / (1 << 30)
        except Exception:
            _gb = float("nan")
        _ring_decision(logging.WARNING, "RING-DECISION: 不开环 reason=未串联 blocks=%d 首块=%.2fGB "
                        "ring_optin=%r RING_ON=%s RING_ALL=%s",
                        len(blocks), _gb, getattr(queue, "ring_optin", None), RING_ON, _RING_ALL)
        logging.info("[ring] 不开环：该模型未串联 SlotRing 节点（blocks=%d 首块权重=%.2fGB）",
                     len(blocks), _gb)
        return None
    mods_l = []
    pages_l = []
    bytes_l = []
    vbar0 = None
    total = 0
    for root in blocks:
        try:
            mods = _db_collect(root)
        except Exception:
            mods = []
        vb, pg, _np, nb = _ring_block_info(mods)
        mods_l.append(mods)
        pages_l.append(pg)
        bytes_l.append(nb)
        total += _ring_mod_bytes(mods)
        if vbar0 is None and vb is not None:
            vbar0 = vb
    if vbar0 is None or total <= _RING_BUDGET or total < _RING_MIN_BYTES:
        # ERROR：默认日志闸门只放 ERROR，警告级让这条拒开环记录完全隐身，
        # 节点看起来就是"什么都没干"。
        _ring_decision(logging.WARNING, "RING-DECISION: 不开环 reason=%s blocks=%d total=%.2fGB "
                      "budget=%.2fGB min=%.2fGB vbar0=%s",
                      ("没有 VBar（权重未走 vbar 分配）" if vbar0 is None
                       else "总权重 ≤ 环预算" if total <= _RING_BUDGET
                       else "总权重 < 环下限"),
                      len(blocks), total / (1 << 30), _RING_BUDGET / (1 << 30),
                      _RING_MIN_BYTES / (1 << 30), vbar0 is not None)
        logging.info("[ring] 不开环：blocks=%d 总权重=%.2fGB 预算=%.2fGB",
                     len(blocks), total / (1 << 30), _RING_BUDGET / (1 << 30))
        return None
    # 布局自检（诊断用）
    try:
        _own = [set() for _ in blocks]
        for _i, _rg in enumerate(pages_l):
            for (_a, _b) in (_rg or ()):
                _own[_i].update(range(_a, _b))
        _dupe = 0
        _all = set()
        for _s in _own:
            _dupe += len(_s & _all)
            _all |= _s
        logging.info("[ring] 布局诊断：块内页数 %s | 去重总页数=%d (%.2fGB) | 块间共享页=%d",
                     sorted(set(len(s) for s in _own)), len(_all),
                     len(_all) * _RING_PAGE / (1 << 30), _dupe)
    except Exception:
        pass
    # 先落实 META 参数再估算槽字节：META 张量 numel*element_size 为 0，不落实会低估
    # 槽容量导致分片溢出。
    for _m in mods_l:
        for _s in _m:
            try:
                comfy.ops.materialize_meta_param(_s, ["weight", "bias"])
            except Exception:
                pass
    try:
        _ring_pin_sources(mods_l)
    except Exception as _ps:
        logging.warning("[ring-pin-src] 整体失败（保持原路径）: %r", _ps)
    # 槽尺寸与 pin_modules 分片分区共用 ring_fit_bytes 口径。
    _mx = max(1, max(comfy.ops.ring_fit_bytes(m) for m in mods_l))
    _mx_v = max(1, max(sum(int(getattr(s, "_v", (0, 0, 0))[2] or 0) for s in m)
                       for m in mods_l))
    _fit = getattr(comfy.ops, "RING_FIT", 1.15)
    slot = ((int(_mx) + (1 << 20) - 1) // (1 << 20)) * (1 << 20) + (8 << 20)
    # 硬守卫：按 pin_modules 同样分片规则复算分区总和，超过槽容量则拒绝开环回退非环路径。
    try:
        _blk0 = mods_l[0] if mods_l else []
        _nsh0 = max(2, min(int(slotring_config.env("COMFY_RING_SHARDS", "2")), len(_blk0)))
        if _nsh0 >= 2 and _blk0:
            _sh0 = [_blk0[i * len(_blk0) // _nsh0:(i + 1) * len(_blk0) // _nsh0]
                    for i in range(_nsh0)]
            _sum0 = sum(comfy.ops.ring_fit_bytes(s) for s in _sh0)
            if _sum0 > slot:
                logging.error("[ring] 拒绝开环：分片估算总和 %.1fMB > 槽 %.1fMB"
                              "（FIT=%.2f，各片 %s）⇒ 退回非环路径",
                              _sum0 / 1048576.0, slot / 1048576.0, _fit,
                              [round(comfy.ops.ring_fit_bytes(s) / 1048576.0, 1)
                               for s in _sh0])
                return None
    except Exception as _g:
        logging.warning("[ring] 分区守卫异常（按放行处理）: %r", _g)
    nslot = max(2, _RING_BUDGET // slot)
    _ov = int(__import__('os').environ.get('COMFY_RING_SLOTS', '0') or 0)
    if _ov >= 2:
        nslot = _ov
    logging.info("[ring] 字节口径：精确最大块=%.0fMB（旧 _v[2] 口径 %.0fMB，旧 ×1.5 口径 %.0fMB）"
                 "| FIT=%.2f ⇒ 槽 %.0fMB × %d 槽 = %.2fGB",
                 _mx / (1 << 20), _mx_v / (1 << 20), _mx * 1.5 / (1 << 20), _fit,
                 slot / (1 << 20), nslot, nslot * slot / (1 << 30))
    # 开环前若分配器空闲段超过阈值则归还给驱动，避免大块环缓冲因碎片退落到系统内存（GTT）。
    try:
        _prv = _RING_PREV[0]
        _prv_t = _prv() if _prv is not None else None
        if _prv_t is not None:
            import gc as _gc
            _who = []
            for _o in _gc.get_referrers(_prv_t)[:24]:
                if isinstance(_o, dict):
                    _ks = [str(_k) for _k, _v in list(_o.items())[:600] if _v is _prv_t]
                    _who.append("dict(%s)" % ",".join(_ks[:3]))
                elif isinstance(_o, (list, tuple)):
                    _who.append("%s(len=%d)" % (type(_o).__name__, len(_o)))
                else:
                    _who.append(type(_o).__name__)
            logging.warning("[ring] 上一个环仍存活 %.2fGB，持有者: %s",
                            _prv_t.numel() / (1 << 30), "; ".join(_who[:8]))
    except Exception:
        pass
    try:
        import comfy.model_prefetch as _mpf
        _slack0 = torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device)
        if _slack0 > (1 << 30):
            _tc1 = __import__("time").perf_counter()
            with _mpf.pause_malloc_graph(sync=False):
                torch.cuda.empty_cache()
            logging.info("[ring] 开环前归还空段 %.2fGB（%.0fms）| reserved=%.2fGB alloc=%.2fGB",
                         _slack0 / (1 << 30),
                         (__import__("time").perf_counter() - _tc1) * 1000.0,
                         torch.cuda.memory_reserved(device) / (1 << 30),
                         torch.cuda.memory_allocated(device) / (1 << 30))
    except Exception:
        pass
    try:
        import comfy.model_prefetch as _mpf
        _need_b = int(nslot * slot)
        _ck = str(device)
        _cached = _RING_REUSE.get(_ck)
        if __import__('os').environ.get('COMFY_RING_NO_REUSE', '0') == '1':
            _cached = None
        if _cached is not None and int(_cached[0]) == _need_b:
            ring = _cached[1]
            logging.info("[ring-reuse] 复用上一步的环缓冲 addr=0x%x size=%.0fMB",
                         ring.data_ptr(), ring.numel() / float(1 << 20))
        else:
            _RING_REUSE.pop(_ck, None)
            with _mpf.pause_malloc_graph(sync=False):
                ring = torch.empty(_need_b, dtype=torch.uint8, device=device)
            _RING_REUSE[_ck] = (_need_b, ring)
    except Exception as e:
        logging.error("[ring] 环缓冲分配失败（%.2fGB）: %r", nslot * slot / (1 << 30), e)
        return None
    try:
        import weakref as _wr
        _RING_PREV[0] = _wr.ref(ring)
    except Exception:
        pass
    # 环缓冲每步现分配，地址/驻留状态决定这一步的权重从哪块内存被读。
    try:
        logging.info("[ring-buf] addr=0x%x size=%.0fMB reserved=%.2fGB alloc=%.2fGB",
                     ring.data_ptr(), ring.numel() / float(1 << 20),
                     torch.cuda.memory_reserved(device) / float(1 << 30),
                     torch.cuda.memory_allocated(device) / float(1 << 30))
    except Exception:
        pass
    try:
        if slotring_config.env("COMFY_RING_NO_STREAM", "0") == "1":
            s_w = torch.cuda.current_stream(device)
        else:
            _wk = str(device)
            s_w = _RING_WORK_STREAMS.get(_wk)
            if s_w is None:
                s_w = torch.cuda.Stream(device=device)
                _RING_WORK_STREAMS[_wk] = s_w
    except Exception as e:
        logging.warning("[ring] 建流失败: %r", e)
        return None
    # 按槽预建事件：工人写完槽 s 后 record ev_slot[s] 并更新 slot_gen[s] = j，
    # 消费者仅在 slot_gen[s] == k（精确相等）时走纯 GPU 侧 wait_event 快路；
    # 避免对未 record 事件执行 no-op wait_event。
    _ev_slot = []
    try:
        for _ in range(nslot):
            _ev_slot.append(torch.cuda.Event())
    except Exception as e:
        logging.warning("[ring] 建槽事件失败: %r", e)
        _ev_slot = []
    st = {
        "queue": queue, "key": key, "blocks": blocks,
        "mods": mods_l, "pages": pages_l, "bytes": bytes_l,
        "vbar": vbar0, "stream": s_w, "device": device,
        "ring": ring, "slot": slot, "nslot": nslot,
        "ring_slots": (_solo_new(device, slot, nslot)
                       if slotring_config.env("COMFY_RING_SOLO_SLOTS", "0") == "1" else None),
        "ev": {}, "done": {}, "pins": [], "win_bytes": 0,
        "ev_sig": {j: threading.Event() for j in range(len(blocks))},
        # 按槽预建事件 + 槽代次（见上面注释）：快路 = 纯 GPU 侧等待
        "ev_slot": _ev_slot, "slot_gen": [-1] * nslot,
        "fast": 0, "slow": 0,
        # pin 失败的分类计数（thread/pinned/other/fallback）+ 首个异常。
        # failed 一旦非空，消费者必须拒绝消费（fail-closed），不能拿旧槽计算。
        "pin_fail": {}, "failed": None,
        "pops": 0, "stop": False, "wdone": False, "finished": False,
        "t_in": __import__("time").perf_counter(),
        "fill_t": None, "ovl": [], "late": 0, "evict": 0,
        "t_unpin": 0.0, "t_rel": 0.0, "n_unpin": 0, "rel_bytes": 0,
        # 工人侧节奏：w_cyc = 相邻两次「pin 完成」的墙钟间隔；w_wait = 等退役的累计
        # 时间；w_miss = 退役时凭据未就绪（done 未触发）的次数。三者一起回答
        # 「工人到底被谁卡住」。
        "w_cyc": [], "w_wait": 0.0, "w_miss": 0,
        "pinlock": threading.Lock(),
    }
    _RING_DB[key] = st
    _RING_ST["rings"] += 1
    try:
        import comfy.slotring_guard as _guard_mark
        _guard_mark.mark_ring_used()
    except Exception:
        pass
    _ring_model_register(st)
    try:
        torch.cuda.reset_peak_memory_stats(device)
    except Exception:
        pass
    # 开环边界把池空段还给驱动：该构建不支持 expandable_segments，释放的
    # 页只能靠 empty_cache 归还；每步一次，不进块内循环。
    try:
        _gap_open = torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device)
        if _gap_open > 4.0 * (1 << 30):
            comfy.model_management.soft_empty_cache()
    except Exception:
        pass
    try:
        comfy.ops.__dict__["_RING_USE"] = {"max": 0, "cap": slot}
    except Exception:
        pass
    th = threading.Thread(target=_ring_worker, args=(st, device, dtype),
                          daemon=True, name="ring-fill")
    st["thread"] = th
    _ring_decision(logging.WARNING, "RING-DECISION: 开环 blocks=%d total=%.2fGB ring=%.2fGB slots=%d x%.0fMB",
                    len(blocks), total / (1 << 30), nslot * slot / (1 << 30),
                    nslot, slot / (1 << 20))
    logging.info("[ring] 开环：blocks=%d 总权重=%.2fGB 环=%.2fGB（槽 %.0fMB × %d 槽"
                 " ≈ %d 块在环）| 常驻缓冲，稳态零 VMM",
                 len(blocks), total / (1 << 30), nslot * slot / (1 << 30),
                 slot / (1 << 20), nslot, nslot)
    th.start()
    try:
        comfy.model_management.set_ring_no_stream_sync(True)
    except Exception:
        pass
    try:
        st["claim_ms"] = (_tq.perf_counter() - _t_claim0) * 1000.0
    except Exception:
        pass
    return st


def _ring_worker(st, device, dtype):
    """工人线程：按块序填环，窗口满了就退役最老块。"""
    import time as _t
    import comfy.model_prefetch as _mpf
    # 本线程只在环里工作：让 ops/memory_management 走环路径。
    comfy.instr_log._TAG_TLS.ring = True
    try:
        torch.cuda.set_stream(st["stream"])
    except Exception:
        pass
    # ★ 跨步常驻：上一步最后一块的完成事件。清空 pins 之前必须先等它，
    # 否则会覆写「上一步还在算」的槽（WAR）。计算流是顺序的 ⇒ 最后一块完成
    # 即代表上一步所有块都完成。
    _pe = st.get("prev_end_ev")
    if _pe is not None:
        try:
            _pe.synchronize()
        except Exception:
            pass
        st["prev_end_ev"] = None
    n_blk = len(st["blocks"])
    j = 0
    _c_prev = None
    while j < n_blk and not st["stop"]:
        mods = st["mods"][j]
        # 窗口 = 槽数（环是固定槽环，一块占一个槽）
        _blk_wait0 = _t.perf_counter()
        _evict_miss = 0
        while not st["stop"]:
            with _RING_LOCK:
                full = len(st["pins"]) >= st["nslot"]
            if not full:
                break
            # CPU 阻塞等 done[]（对照 GPU 侧 pre-wait 版）
            if slotring_config.env("COMFY_RING_PREWAIT", "1") == "1":
                if not _ring_evict_ready(st, device):
                    _evict_miss += 1
                    _t.sleep(0.0005)
            else:
                if not _ring_evict_oldest(st, device):
                    _ev = None
                    with _RING_LOCK:
                        if st["pins"]:
                            _ev = st["done"].get(st["pins"][0])
                    if _ev is not None:
                        try:
                            _ev.synchronize()
                            continue
                        except Exception:
                            pass
                    _evict_miss += 1
                    _t.sleep(0.001)
        _blk_wait = _t.perf_counter() - _blk_wait0
        st["w_wait"] = st.get("w_wait", 0.0) + _blk_wait
        st["w_miss"] = st.get("w_miss", 0) + _evict_miss
        if st["stop"]:
            break
        # 整个「pin + 记事件 + 记窗口」都在 pinlock 里：消费者兜底路径可能 pin
        # 0xC0000005），而且事件必须和 pin 原子地登记，否则消费者会
        # 「没看到事件 ⇒ 再 pin 一次」。
        with st["pinlock"]:
            if j in st["ev"]:
                ev = st["ev"][j]           # 消费者已经就地补过这块
                _already = True
            else:
                _already = False
                ev = None
                if mods:
                    try:
                        # ★ 本块的目的缓冲 = 环的第 (j % nslot) 个槽（常驻显存切片）。
                        # 稳态零 VMM：不 fault、不 unpin、不 release_pages。
                        _sl = st.get("ring_slots")
                        comfy.ops.set_ring_slot(
                            _sl[j % st["nslot"]] if _sl is not None else
                            st["ring"][(j % st["nslot"]) * st["slot"]:
                                       (j % st["nslot"] + 1) * st["slot"]])
                        # 每块拆解：cast_to_gathered 的 file/copy 字节 + 文件读线程累计
                        # ——判定「直连 mmap」到底有没有生效（file_n 应为 0）。
                        # `_ring_evict_ready` 里用 done[pins[0]].synchronize() 付过了
                        # （拷贝流上挂未满足依赖会让直连拷贝掉到零头）。所以这里通常
                        # 【不再挂】——挂上去只会把已付过的等待再搬进驱动的暂存路径里。
                        # 只在极端情况下（闸门没走过、done[j-N] 竟未完成）才兜底挂一条。
                        _prev = j - st["nslot"] if slotring_config.env("COMFY_RING_PREWAIT", "1") == "1" else -1
                        _pw = None
                        if _prev >= 0:
                            with _RING_LOCK:
                                _pw = st["done"].get(_prev)
                            if _pw is not None:
                                try:
                                    if bool(_pw.query()):
                                        _pw = None
                                except Exception:
                                    pass
                                if _pw is None:
                                    st["w_pw_skip"] = st.get("w_pw_skip", 0) + 1
                                else:
                                    st["w_pw"] = st.get("w_pw", 0) + 1
                        _cg0 = dict(comfy.model_management._CG)
                        _hb_stats0 = getattr(comfy_aimdo.host_buffer, "_STATS", None)
                        _hb0 = (tuple(_hb_stats0.get("hostbuf_file_reader_read", [0, 0, 0.0]))
                                if _hb_stats0 else (0, 0, 0.0))
                        _w0 = _t.perf_counter()
                        # ★ 正确性：sync 必须保持 True。
                        # 改成 sync=False（异步）时丢掉了 pin_modules 尾部的
                        # `wait_copy_stream(device)`——它覆盖的是【落在专用拷贝流上】
                        # 的那些拷贝（QuantizedTensor 的 `_params.copy_from` 就是这种），
                        # 而消费者侧的 `resolve_cast_module_with_vbar` 里的同款等待
                        # 被 `set_copy_wait_suppressed(True)` 关掉了 ⇒ 没人等 ⇒
                        # 消费者偶尔读到还没搬完的量化 scale ⇒ **间歇性小数值漂移**。
                        # 同步版只多等一次 DMA，而工人的节拍本来就由闸门（等 GPU 算完）
                        # 决定 ⇒ 不损失吞吐。
                        _offs, _ = _mpf.pin_modules(mods, device, dtype, sync=True,
                                               prewait=_pw)
                        _w1 = _t.perf_counter()
                        # 每块的 pin 墙钟全量留存（不只采样的那几块）：判「pin 到底
                        # 是常数开销还是被 GPU 时间线拖住」要靠分布，不能只看少量采样。
                        st.setdefault("w_pin", []).append(_w1 - _w0)
                        _cg1 = comfy.model_management._CG
                        _hb_stats1 = getattr(comfy_aimdo.host_buffer, "_STATS", None)
                        _hb1 = (tuple(_hb_stats1.get("hostbuf_file_reader_read", [0, 0, 0.0]))
                                if _hb_stats1 else (0, 0, 0.0))
                        # 每块都写日志会把 GIL 攥住（消费者线程排不到 ⇒ GPU 队列排空），
                        # 所以只在前几块和每 10 块采一次。
                        if j < 3 or j % 10 == 0:
                            logging.info(
                                "[ring-h2d] blk=%d 墙钟=%.3fs | cast_to_gathered "
                                "file=%d次/%.1fMB copy=%d次/%.1fMB | 文件读线程 +%d次/+%.1fMB/%.3fs",
                                j, _w1 - _w0,
                                _cg1["file_n"] - _cg0["file_n"],
                                (_cg1["file_b"] - _cg0["file_b"]) / 1048576.0,
                                _cg1["copy_n"] - _cg0["copy_n"],
                                (_cg1["copy_b"] - _cg0["copy_b"]) / 1048576.0,
                                _hb1[0] - _hb0[0], _hb1[1] - _hb0[1],
                                _hb1[2] - _hb0[2])
                    except Exception as e:
                        _msg = str(e).lower()
                        if "can't start new thread" in _msg or "can't start new thread" in str(e):
                            _kind = "thread"
                        elif "pin" in _msg or "hostbuf" in _msg or isinstance(e, MemoryError):
                            _kind = "pinned"
                        else:
                            _kind = "other"
                        with _RING_LOCK:
                            st["failed"] = e
                            st["pin_fail"][_kind] = st.get("pin_fail", {}).get(_kind, 0) + 1
                            st["ev"].pop(j, None)
                            _sig = st.get("ev_sig", {}).get(j)
                            st["stop"] = True
                        if _sig is not None:
                            _sig.set()
                        logging.error(
                            "[ring] 块 %d pin 失败（kind=%s，fail-closed，停止本 pass）: %r",
                            j, _kind, e,
                        )
                        break
                    finally:
                        try:
                            comfy.ops.set_ring_slot(None)
                            comfy.ops.set_ring_prewait(None)
                        except Exception:
                            pass
                try:
                    # sync=True 时工人自己的流不重要（CPU 已经等到拷贝完成），
                    # 但 sync=False（异步）后拷贝在搬运流上还在飞，而
                    # `torch.cuda.current_stream(device)` 拿到的是工人自己的流
                    # ⇒ 记在它上面的事件根本不覆盖拷贝 ⇒ 消费者 cs.wait_event
                    # 变成空等 ⇒ 读到没搬完的槽（静默损坏）。
                    # 搬运流由 pin_modules 返回（已把各分片的流 wait_stream 链进来）。
                    _sw = _offs if _offs is not None else torch.cuda.current_stream(device)
                    if _offs is None:
                        # ★ 拿不到搬运流时不能假装事件覆盖了搬运：`pin_modules` 在分片/
                        # 无 offload 流时会返回 None，此时拷贝可能落在分片流上，而事件记在
                        # 工人线程自己的流上 ⇒ 消费者 `cs.wait_event` 是**空等** ⇒ 读到半写
                        # 的槽（静默损坏，症状=某一步出现极端值/1px 彩点）。
                        # 这条路径少见，直接等设备完成，正确性优先；计数供判据。
                        try:
                            torch.cuda.synchronize(device)
                            st["sync_fallback"] = st.get("sync_fallback", 0) + 1
                        except Exception:
                            pass
                    # ① 按槽事件：消费者快路直接 cs.wait_event(ev_slot[s])。
                    #    必须先 record、后写 slot_gen —— 消费者见到 slot_gen[s]==k
                    #    就认定 ev_slot[s] 里已是块 k 的那次 record。
                    _s = j % st["nslot"]
                    _evs = st.get("ev_slot")
                    if _evs:
                        _evs[_s].record(_sw)
                    # ② 逐块事件：兜底路径 + _ring_pin_now 用
                    ev = torch.cuda.Event()
                    ev.record(_sw)
                    if _evs:
                        st["slot_gen"][_s] = j
                except Exception:
                    ev = None
                with _RING_LOCK:
                    st["ev"][j] = ev
                # 就绪事件的墙上时刻：消费者侧算「工人领先多少」用
                st.setdefault("ev_wall", {})[j] = _t.perf_counter()
                if slotring_config.env("COMFY_RING_SRC_LOG", "0") == "1":
                    try:
                        _pinned = sum(1 for _m in st["mods"][j] if getattr(_m, "_ring_source_pinned", False))
                        logging.warning("[ring-src] blk=%d mods=%d pinned=%d slot=%d off=%d",
                                        j, len(st["mods"][j]), _pinned, j % st["nslot"],
                                        int(st["bytes"][j]))
                    except Exception:
                        pass
                # ★ 模块级哨兵（COMFY_RING_SENTINEL=1）：对**每个模块**在槽里的落点
                # （`_prefetch["xfer_dest"]` 的首 4KB）取 CRC，与该块第一次出现时的基线比。
                # 之前的版本只抽「槽首/尾各 4KB」，一块 4 个模块时中间两个模块完全没被校验；
                # 这里逐模块覆盖，能直接点名「哪一块的第几个模块内容变了」。
                try:
                    if slotring_config.env("COMFY_RING_SENTINEL", "0") == "1":
                        import zlib as _z
                        _crcs = []
                        for _mi, _sm in enumerate(mods or []):
                            _pfm2 = getattr(_sm, "_prefetch", None)
                            _dst2 = _pfm2.get("xfer_dest") if isinstance(_pfm2, dict) else None
                            if _dst2 is None:
                                _crcs.append(None)
                                continue
                            try:
                                _bb2 = _dst2.reshape(-1).view(torch.uint8)[:4096]
                                _crcs.append(_z.crc32(_bb2.cpu().numpy().tobytes()))
                            except Exception:
                                _crcs.append(None)
                        _crcs = tuple(_crcs)
                        st.setdefault("mod_crc", {})[j] = _crcs
                        _base3 = _MOD_BASE.get(j)
                        if _base3 is None:
                            _MOD_BASE[j] = _crcs
                        elif _base3 != _crcs:
                            _bad = [i for i, (a, b) in enumerate(zip(_base3, _crcs))
                                    if a is not None and b is not None and a != b]
                            st["mod_bad"] = st.get("mod_bad", 0) + 1
                            logging.error("[ring-mod] ★ blk=%d 模块内容跨步变了: 模块=%s 基线=%s 本步=%s",
                                          j, _bad, _base3, _crcs)
                except Exception:
                    pass
                _sg = st.get("ev_sig", {}).get(j)
                if _sg is not None:
                    _sg.set()
        if _already:
            j += 1
            continue
        with _RING_LOCK:
            st["pins"].append(j)
            if slotring_config.env("COMFY_RING_LEAD_LOG", "0") == "1" and j % 5 == 0:
                try:
                    __import__("logging").warning("[ring-lead] fill=%d pops=%d pins=%d", j, st.get("pops", -1), len(st["pins"]))
                except Exception:
                    pass
            st["win_bytes"] += st["bytes"][j]
            _win = len(st["pins"])
        st["last_j"] = j
        if _c_prev is not None:
            st["w_cyc"].append(_t.perf_counter() - _c_prev)
        _c_prev = _t.perf_counter()
        if _win >= st["nslot"] and st["fill_t"] is None:
            st["fill_t"] = _t.perf_counter() - st["t_in"]
            logging.info("[ring-fill] 环满 %d 槽用时 %.2fs", _win, st["fill_t"])
        j += 1
    if st["fill_t"] is None and j >= n_blk:
        st["fill_t"] = _t.perf_counter() - st["t_in"]
        logging.info("[ring-fill] 全部进环 %d 块用时 %.2fs（环比模型大，无流式）",
                     j, st["fill_t"])
    st["wdone"] = True


def _ring_war_miss(st, i, why):
    """槽位 WAR 闸门的 fail-closed 记账。

    正常路径上一次都不会走到这里：`pops > i+1` 保证 `done[i]` 已登记，
    `synchronize()` 也不该抛。所以一旦走到，就是记账或驱动出了问题——
    此时**必须拒绝退役**（调用方已 return False），因为放行 = 覆写正在被计算的槽。

    行为：同一块连续失败 → 第 1 次和每 50 次响亮记一条；连续到阈值 → 抛错。
    抛错而不是死等，是因为"永久拿不到凭据"意味着不变量已经破了，
    这时候挂住比崩掉更难查（消费者那边要等 600s 才超时）。
    """
    _m = st.setdefault("war_miss", {"i": None, "n": 0, "total": 0})
    if _m["i"] != i:
        _m["i"] = i
        _m["n"] = 0
    _m["n"] += 1
    _m["total"] += 1
    if _m["n"] == 1 or _m["n"] % 50 == 0:
        logging.error(
            "[ring-war] 槽位 WAR 凭据不可用（块 %d：%s）连续 %d 次，已拒绝退役"
            "（fail-closed，不再静默覆写）。pins=%d nslot=%d pops=%d done键尾=%s",
            i, why, _m["n"], len(st["pins"]), st["nslot"], st["pops"],
            sorted(st["done"].keys())[-8:])
    if _m["n"] >= 400:
        raise RuntimeError(
            "[ring-war] 槽位 WAR 凭据连续 %d 次不可用（块 %d：%s）。"
            "拒绝继续搬运——再走下去会静默覆写正在被计算的槽。"
            "pins=%d nslot=%d pops=%d" % (
                _m["n"], i, why, len(st["pins"]), st["nslot"], st["pops"]))


def _ring_evict_ready(st, device):
    """★ 退役最老块 i：等「消费者已过 pop(i+1)」（元数据安全）**且「GPU 已算完块 i」**
    （槽位显存 WAR 安全），然后清 _prefetch/张量视图。

    原因：可分页 H2D 的驱动暂存与流的在飞工作耦合——流上压着未满足的依赖，
    暂存就被拖住。而 `dest.copy_(源)` 的 CPU 侧耗时正是环里 [ring-h2d2] 量的口径
    挡在闸门上则相反：等（evd.synchronize，阻塞在驱动里、不攥 GIL、唤醒无轮询粒度）
    GPU 队列里还有 N-1 块活 ⇒ 搬运与计算真正重叠。
    """
    with _RING_LOCK:
        if not st["pins"]:
            return False
        i = st["pins"][0]
        if st["pops"] <= i + 1:
            return False
        evd = st["done"].get(i)
        # 不变量：pin 数不得超过槽数（「前瞻 ≤ 槽数」）。工人只能填自己退役出来的
        # 槽，而退役要求 pops > i+1，所以这条恒成立；一旦不成立就是记账坏了。
        if len(st["pins"]) > st["nslot"]:
            logging.error(
                "[ring-war] 前瞻越界：pins=%d > nslot=%d（块 i=%d pops=%d）——"
                "这条不变量本不该被打破，请连同下面几行一起报上来。",
                len(st["pins"]), st["nslot"], i, st["pops"])
    # ★ 槽位 WAR 的闸门：等 GPU 真把块 i 算完（done[i] 在 pop(i+1) 时记在计算流上）。
    # 阻塞在驱动里 ⇒ 不攥 GIL、唤醒无轮询粒度；等完再放行拷贝 ⇒ 拷贝满速。
    #
    # 凭据拿不到 / 等待失败时，旧代码是 `if evd is not None` + `except: pass`
    # ——即【静默跳过等待，照常退役】。那等于把正在被计算的槽直接交给下一块覆写，
    # 产出的是"看着正常但内容不对"的视频，且不报错、不留日志。
    # 现在改成：拒绝退役、返回 False 让工人重试（worker 侧就是 sleep 后重来）。
    # 代价为零——正常路径上 pops > i+1 已保证 done[i] 存在，这条分支一次都不会走。
    if evd is None:
        _ring_war_miss(st, i, "凭据缺失（done[%d] 未登记）" % i)
        return False
    try:
        evd.synchronize()
        if slotring_config.env("COMFY_RING_EVICT_SYNC", "0") == "1":
            __import__("torch").cuda.synchronize()
    except Exception as _e:
        _ring_war_miss(st, i, "等待失败（%s: %s）" % (type(_e).__name__, _e))
        return False
    with _RING_LOCK:
        if not st["pins"] or st["pins"][0] != i:
            return False
        st["pins"].pop(0)
        st["win_bytes"] = max(0, st["win_bytes"] - st["bytes"][i])
    mods = st["mods"][i] or []
    for s in mods:
        for k in ("_v_weight", "_v_bias"):
            if hasattr(s, k):
                try:
                    delattr(s, k)
                except Exception:
                    pass
        if hasattr(s, "_prefetch"):
            try:
                delattr(s, "_prefetch")
            except Exception:
                pass
    st["evict"] = st.get("evict", 0) + 1
    return True


def _ring_evict_oldest(st, device, force=False):
    """退役环里最老的块：清掉模块上的 _prefetch/张量视图，让槽可以被下一块复用。
    凭据 = 「该块计算已入队」的事件（force=True 时同步等它）。
    返回是否退役了一个块。"""
    with _RING_LOCK:
        if not st["pins"]:
            return False
        i = st["pins"][0]
        evd = st["done"].get(i)
    if evd is None:
        if not force:
            return False
        logging.warning("[ring-war] 收尾退役时 done[%d] 缺失（force 路径，照常清槽）", i)
    elif force:
        try:
            evd.synchronize()
        except Exception as _e:
            # 同上：收尾路径，计算已结束，放行是安全的；但失败要可见。
            logging.warning("[ring-war] 收尾退役时 done[%d].synchronize 失败（%s: %s）"
                            "——force 路径照常清槽", i, type(_e).__name__, _e)
    else:
        try:
            if not evd.query():
                return False
        except Exception:
            return False
    with _RING_LOCK:
        if not st["pins"] or st["pins"][0] != i:
            return False
        st["pins"].pop(0)
        st["win_bytes"] = max(0, st["win_bytes"] - st["bytes"][i])
    mods = st["mods"][i] or []
    for s in mods:
        # 槽即将被下一块覆写：清掉指向它的凭据，杜绝「拿陈旧视图当驻留」
        for k in ("_v_weight", "_v_bias"):
            if hasattr(s, k):
                try:
                    delattr(s, k)
                except Exception:
                    pass
        if hasattr(s, "_prefetch"):
            try:
                delattr(s, "_prefetch")
            except Exception:
                pass
    st["evict"] = st.get("evict", 0) + 1
    return True


def _ring_failed(st):
    e = st.get("failed")
    if e is not None:
        raise RuntimeError(
            "[ring] 工人 pin 失败（fail-closed），拒绝消费未填好的槽: %r" % (e,)
        )


def _ring_pin_now(st, k, device, dtype):
    """兜底：工人明确放弃块 k（pin 失败）或等待超时时就地补一次——正确性不依赖
    工人进度，最坏退化回「算一块等一块」。cast_slot 用 4 与工人（0/1）分开，
    避免两条线程落到同一个 cast buffer 上互相覆写。"""
    mods = st["mods"][k] if k < len(st["mods"]) else []
    import comfy.model_prefetch as _mpf
    try:
        with st["pinlock"]:
            if st["ev"].get(k) is None:
                if mods:
                    try:
                        comfy.ops.set_ring_slot(
                            st["ring"][(k % st["nslot"]) * st["slot"]:
                                       (k % st["nslot"] + 1) * st["slot"]])
                        # 兜底路径同样要带槽位 WAR 边（工人路径改成显式传参后，
                        # 模块级 prewait 已不再被工人写入 ⇒ 这里必须自己取）。
                        _pw2 = None
                        if k >= st["nslot"]:
                            with _RING_LOCK:
                                _pw2 = st["done"].get(k - st["nslot"])
                        _mpf.pin_modules(mods, device, dtype, sync=True, cast_slot=4,
                                    prewait=_pw2)
                    finally:
                        try:
                            comfy.ops.set_ring_slot(None)
                        except Exception:
                            pass
                _ev = torch.cuda.Event()
                try:
                    _ev.record(comfy.model_management.current_stream(device))
                except Exception:
                    _ev = None
                with _RING_LOCK:
                    st["ev"][k] = _ev
                    if k not in st["pins"]:
                        st["pins"].append(k)
                        st["pins"].sort()
                        st["win_bytes"] += st["bytes"][k]
    except Exception as e:
        _msg = str(e).lower()
        if "can't start new thread" in _msg:
            _kind = "thread"
        elif "pin" in _msg or "hostbuf" in _msg or isinstance(e, MemoryError):
            _kind = "pinned"
        else:
            _kind = "other"
        with _RING_LOCK:
            st["failed"] = e
            st["pin_fail"][_kind] = st.get("pin_fail", {}).get(_kind, 0) + 1
            st["ev"].setdefault(k, None)
            _sig = st.get("ev_sig", {}).get(k)
        if _sig is not None:
            _sig.set()
        logging.error("[ring] 就地 pin 块 %d 失败（kind=%s，fail-closed）: %r", k, _kind, e)
        raise RuntimeError(
            "[ring] 就地 pin 块 %d 失败（fail-closed）: %r" % (k, e)
        ) from e


def _ring_finish(st, device):
    """一步收尾：停工人 → 把环里剩下的块全部退役（还页）→ 摘掉环状态。
    必须在最后一块的 Ev_done 已记录之后调用（否则 force 会等不到凭据）。"""
    import time as _tf
    _t_fin0 = _tf.perf_counter()
    if st.get("finished"):
        return
    st["finished"] = True
    st["stop"] = True
    # 环退出：把「搬运流不等计算流」这条放宽收回去（非环路径仍需要那条 WAR 边）。
    try:
        comfy.model_management.set_ring_no_stream_sync(False)
    except Exception:
        pass
    th = st.get("thread")
    if th is not None and th.is_alive():
        th.join(timeout=180)
    import time as _t
    _t0 = _t.perf_counter()
    n = 0
    while _ring_evict_oldest(st, device, force=True):
        n += 1
        if n > len(st["blocks"]) + 4:
            break
    _dt = _t.perf_counter() - _t0
    # 块模块上的 prefetch 字典持有 xfer_dest = 本环的槽视图。不清掉，这些视图
    # 就把环缓冲留到下一块（跨步即两个环并存，实测 2×2.78GB）。步末所有拷贝
    # 已随退役完成，摘掉视图是安全的。
    try:
        for _mm in st.get("mods") or []:
            for _s in _mm:
                _pf = getattr(_s, "_prefetch", None)
                if isinstance(_pf, dict):
                    # xfer_dest 与 cast_dest 都可能是本环的槽视图（cast 路径里
                    # 二者指向同一段）。任何一个留着都把整个环缓冲钉住。
                    _pf.pop("xfer_dest", None)
                    _pf.pop("cast_dest", None)
    except Exception:
        pass
    # [ring-overlap]：计算流等搬运的累计时长（GPU 侧精确值，单位 ms）
    _ovl = 0.0
    for pair in st["ovl"]:
        try:
            _ovl += pair[0].elapsed_time(pair[1])
        except Exception:
            pass
    # 块循环的 GPU 墙钟（逐块跨度求和）+ 分项耗时
    _gpu_ms = 0.0
    for pair in st.get("gspan", []):
        try:
            _gpu_ms += pair[0].elapsed_time(pair[1])
        except Exception:
            pass
    try:
        _fr = torch.cuda.mem_get_info(device)[0] / (1 << 30)
    except Exception:
        _fr = -1.0
    _RING_ST["blocks"] += st["pops"]
    _RING_ST["evict"] += st["evict"]
    _RING_ST["rel_gb"] += st["rel_bytes"] / (1 << 30)
    _RING_ST["late"] += st["late"]
    _n = max(1, st["pops"])
    try:
        _use = comfy.ops.__dict__.get("_RING_USE") or {}
        _umax = _use.get("max", 0)
        _ucap = _use.get("cap", st["slot"])
    except Exception:
        _umax, _ucap = 0, st["slot"]
    logging.info("[ring-overlap] 步内 pops=%d | GPU块循环墙钟=%.2fs（%.0fms/块）| "
                 "等搬运闸门=%.3fs | CPU等就绪=%.2fs | 未就绪=%d | 快路=%d 慢路=%d | "
                 "★整设备同步兜底=%d",
                 st["pops"], _gpu_ms / 1000.0, _gpu_ms / _n, _ovl / 1000.0,
                 st.get("t_cpu_wait", 0.0), st["late"],
                 st.get("fast", 0), st.get("slow", 0),
                 st.get("sync_fallback", 0))
    # ★ 不受 COMFY_INSTR_LOG 闸门影响的步级诊断：搬运已修好后，判断剩余时间
    # 在「消费者等就绪」还是「GPU 等搬运」还是「纯计算」。
    try:
        import comfy_aimdo.model_vbar as _mv
        _vbres = _mv.vbars_analyze(0) / (1 << 30)
    except Exception:
        _vbres = -1.0
    try:
        _mm_ta = torch.cuda.memory_allocated(device) / (1 << 30)
        _mm_tr = torch.cuda.memory_reserved(device) / (1 << 30)
        _mm_pa = torch.cuda.max_memory_allocated(device) / (1 << 30)
        _mm_pr = torch.cuda.max_memory_reserved(device) / (1 << 30)
        _mm_tf = torch.cuda.mem_get_info(device)[0] / (1 << 30)
    except Exception:
        _mm_ta = _mm_tr = _mm_pa = _mm_pr = _mm_tf = -1.0
    # 步末把池里的空段还给驱动：这些页是驻留物理页，攥着不放会占掉下一阶段
    # 需要的空间（TE 全驻留需要 ~26GB）。只在相位边界做一次，空段大到值得付
    # 一次 empty_cache 的 CPU 停顿才做。
    try:
        if _mm_tr - _mm_ta > 4.0:
            comfy.model_management.soft_empty_cache()
            _mm_tr = torch.cuda.memory_reserved(device) / (1 << 30)
            _mm_tf = torch.cuda.mem_get_info(device)[0] / (1 << 30)
    except Exception:
        pass
    try:
        _mm_rec = {
            "peak_alloc_gb": round(_mm_pa, 2), "peak_reserved_gb": round(_mm_pr, 2),
            "end_alloc_gb": round(_mm_ta, 2), "end_reserved_gb": round(_mm_tr, 2),
            "weights_vbar_gb": round(_vbres, 2),
            "ring_gb": round(st["nslot"] * st["slot"] / (1 << 30), 2),
            "free_gb": round(_mm_tf, 2),
            "card_used_gb": round(torch.cuda.get_device_properties(device).total_memory / (1 << 30) - _mm_tf, 2)
            if _mm_tf >= 0 else None,
            "pops": st["pops"], "blocks": len(st["blocks"]),
            "blk_ms": round(_gpu_ms / max(1, st["pops"]), 1),
            "wait_transfer_s": round(_ovl / 1000.0, 3),
        }
        _RING_ST["last"] = _mm_rec
        # 逐步序列：判断哪一步慢（dense/稀疏）、峰值怎么变。
        try:
            _seq = _RING_ST.setdefault("steps", [])
            _seq.append({"t": __import__("time").strftime("%H:%M:%S"),
                         "blk_ms": _mm_rec.get("blk_ms"),
                         "peak": _mm_rec.get("peak_alloc_gb"),
                         "end": _mm_rec.get("end_alloc_gb"),
                         "hit": _RING_REQ_ST.get("hit", 0) if "_RING_REQ_ST" in globals() else None})
            if len(_seq) > 24:
                del _seq[:-24]
        except Exception:
            pass
        # 分配点普查：按首个调用栈帧聚合当前活跃块，点名"步末还活着的是谁"。
        try:
            if slotring_config.env("COMFY_RING_MEMSNAP", "1") == "1":
                _agg = {}
                for _seg in torch.cuda.memory_snapshot():
                    for _b in _seg.get("blocks", []):
                        _sz = _b.get("size") or 0
                        if not _sz:
                            continue
                        _fr0 = (_b.get("frames") or [{}])[0]
                        _k = "%s:%s" % ((_fr0.get("filename") or "?").replace("\\", "/").rsplit("/", 1)[-1],
                                        _fr0.get("line") or "?")
                        _e = _agg.setdefault(_k, [0, 0])
                        _e[0] += _sz
                        _e[1] += 1
                _mm_rec["alloc_top"] = [
                    {"where": _k, "gb": round(_v[0] / (1 << 30), 2), "n": _v[1]}
                    for _k, _v in sorted(_agg.items(), key=lambda kv: -kv[1][0])[:10]]
        except Exception:
            pass
        try:
            import os as _os2, json as _json2, sys as _sys2
            _root = _os2.path.dirname(_os2.path.dirname(_sys2.modules["comfy"].__path__[0]))
            _p2 = _os2.path.join(_root, "user", "slotring_last_step.json")
            _os2.makedirs(_os2.path.dirname(_p2), exist_ok=True)
            with open(_p2, "w", encoding="utf-8") as _f2:
                _json2.dump(_mm_rec, _f2, ensure_ascii=False, indent=1)
        except Exception:
            pass
    except Exception:
        pass
    logging.warning("[ring-mem] 激活峰值(alloc)=%.2f (reserved)=%.2f | 步末 alloc=%.2f "
                    "reserved=%.2f | 权重 vbar=%.2f 环=%.2f | free=%.2f 整卡已用=%.2f",
                    _mm_pa, _mm_pr, _mm_ta, _mm_tr, _vbres,
                    st["nslot"] * st["slot"] / (1 << 30), _mm_tf,
                    (torch.cuda.get_device_properties(device).total_memory / (1 << 30) - _mm_tf)
                    if _mm_tf >= 0 else -1.0)
    logging.warning("RING-STEP: pops=%d wall=%.2fs gpu=%.2fs(%.0fms/blk) "
                    "等搬运=%.3fs CPU等就绪=%.2fs 未就绪=%d 快=%d 慢=%d",
                    st["pops"], _dt, _gpu_ms / 1000.0, _gpu_ms / _n,
                    _ovl / 1000.0, st.get("t_cpu_wait", 0.0), st["late"],
                    st.get("fast", 0), st.get("slow", 0))
    if st.get("mod_crc"):
        logging.warning("[ring-mod] 本步校验 %d 块，模块内容跨步变化 %d 次",
                        len(st["mod_crc"]), st.get("mod_bad", 0))
    # 工人节奏：pin 循环的真实周期 vs 等退役 vs 退役凭据未就绪次数
    _wc = sorted(st.get("w_cyc", []))
    if _wc:
        _pth, _phd = _proc_counts()
        logging.info("[ring-worker] pin 周期 n=%d 中位=%.0fms p90=%.0fms max=%.0fms | "
                     "等退役累计=%.2fs（%.0fms/块）| 凭据未就绪=%d 次 | 兜底挂 prewait=%d 闸门已付=%d | "
                     "★WAR拒绝退役=%d 次 凭据登记失败=%d 次 | pin_fail=%s threads=%d handles=%d",
                     len(_wc), _wc[len(_wc) // 2] * 1000.0,
                     _wc[int(len(_wc) * 0.9)] * 1000.0, _wc[-1] * 1000.0,
                     st.get("w_wait", 0.0), st.get("w_wait", 0.0) / _n * 1000.0,
                     st.get("w_miss", 0), st.get("w_pw", 0), st.get("w_pw_skip", 0),
                     st.get("war_miss", {}).get("total", 0), st.get("war_rec_fail", 0),
                     dict(st.get("pin_fail", {})), _pth, _phd)
        # ★ 这两个数必须都是 0。非 0 说明槽位 WAR 凭据出过问题——
        # 工人会拒绝退役（fail-closed，不会静默覆写），但仍要查根因。
        if st.get("war_miss", {}).get("total", 0) or st.get("war_rec_fail", 0):
            logging.error("[ring-war] ★ 本轮出现过槽位 WAR 凭据问题：拒绝退役=%d 次、"
                          "凭据登记失败=%d 次。搬运本身没有越界（fail-closed 挡住了），"
                          "但这是记账/驱动的 bug，必须查。",
                          st.get("war_miss", {}).get("total", 0), st.get("war_rec_fail", 0))
    _wp = sorted(st.get("w_pin", []))
    if _wp:
        logging.warning("[ring-pin-time] pin 墙钟 n=%d 中位=%.0fms p90=%.0fms max=%.0fms | "
                     "快(<0.4s)=%d 慢(>=1s)=%d",
                     len(_wp), _wp[len(_wp) // 2] * 1000.0,
                     _wp[int(len(_wp) * 0.9)] * 1000.0, _wp[-1] * 1000.0,
                     sum(1 for v in _wp if v < 0.4),
                     sum(1 for v in _wp if v >= 1.0))
    try:
        _wa = 0.0
        _ke = 0.0
        _nn = 0
        for _k, _pair in enumerate(st.get("gspan", [])):
            _a, _b = _pair
            _r = st.get("g_rdy", {}).get(_k)
            if _r is None:
                continue
            try:
                _wa += _a.elapsed_time(_r) / 1000.0
                _ke += _r.elapsed_time(_b) / 1000.0
                _nn += 1
            except Exception:
                pass
        if _nn:
            logging.info("[ring-wait] 块内 GPU 等待搬运=%.2fs（%.0fms/块）| "
                         "纯内核=%.2fs（%.0fms/块）| n=%d  ← 若「等待」≈0 且总时长不变，"
                         "说明 H2D 是【抢 GPU 执行资源】而非被串行化",
                         _wa, _wa / _nn * 1000.0, _ke, _ke / _nn * 1000.0, _nn)
        # 搬运-计算平衡检测：只有当单块计算耗时 > 单块搬运耗时，槽环才能完全隐藏搬运开销。
        # 当中位搬运耗时超过单块纯计算耗时时，打印一次性限流 WARNING（默认 120s 冷却，不刷屏）。
        _cd_s = float(slotring_config.env("COMFY_RING_XFER_WARN_SEC", "120"))
        if _cd_s > 0.0 and _wp and len(_wp) >= 4 and st.get("pops", 0) >= 4:
            _xfer_ms = _wp[len(_wp) // 2] * 1000.0
            _comp_ms = (_ke / _nn * 1000.0) if _nn >= 4 else (
                max(0.0, (_gpu_ms - _ovl) / _n) if _gpu_ms > 0.0 else 0.0
            )
            if _comp_ms > 0.0 and _xfer_ms > _comp_ms:
                _wst = globals().setdefault("_RING_XFER_WARN_ST", {"last": 0.0, "sup": 0})
                _now = _tf.monotonic()
                if _wst["last"] == 0.0 or (_now - _wst["last"]) >= _cd_s:
                    _sup = _wst["sup"]
                    _wst["last"] = _now
                    _wst["sup"] = 0
                    logging.warning(
                        "[ring-perf] 搬运耗时大于单块计算（中位搬运 %.0fms/块 > 单块计算 %.0fms/块，等搬运=%.2fs%s）："
                        "当前处于搬运瓶颈，槽环仍可省显存但无法完全隐藏搬运开销（同类提示 %.0fs 内仅打印一次）",
                        _xfer_ms, _comp_ms, _ovl / 1000.0,
                        ("，已折叠 %d 步" % _sup) if _sup else "",
                        _cd_s,
                    )
                else:
                    _wst["sup"] += 1
    except Exception:
        pass
    _fc = sorted(st.get("fwd_cpu", []))
    if _fc:
        logging.info("[ring-cpu] 消费者 forward 纯 CPU：n=%d 中位=%.0fms p90=%.0fms "
                     "累计=%.2fs（占块循环 %.0f%%）| 判据：若中位≈块周期 ⇒ CPU 是瓶颈，"
                     "加环/改搬运都没用",
                     len(_fc), _fc[len(_fc) // 2] * 1000.0,
                     _fc[int(len(_fc) * 0.9)] * 1000.0, sum(_fc),
                     100.0 * sum(_fc) / max(1e-9, _gpu_ms / 1000.0))
    _ge = st.get("gpu_empty", 0)
    logging.info("[ring-starve] pop 时计算流已排空 %d/%d 次（%.0f%%）| "
                 ">50%% ⇒ GPU 在饿，瓶颈是「发单跟不上」；≈0 ⇒ GPU 队列够深，"
                 "块循环就是 GPU 自身速率",
                 _ge, st["pops"], 100.0 * _ge / max(1, st["pops"]))
    logging.info("[ring-cost] 槽=%d×%.0fMB（环 %.2fGB）| 槽内最大用量=%.0fMB / 槽 %.0fMB "
                 "（占槽 %.0f%%）| 片预算=%.0fMB | 真实峰值需求=%.0fMB | 溢出=%d | 退役=%d | 收尾=%.2fs free=%.2fGB",
                 st["nslot"], st["slot"] / (1 << 20),
                 st["nslot"] * st["slot"] / (1 << 30),
                 _umax / (1 << 20), st["slot"] / (1 << 20),
                 100.0 * _umax / max(1, st["slot"]), _ucap / (1 << 20),
                 (_use.get("need", 0) if _use else 0) / (1 << 20),
                 _use.get("ovf", 0) if _use else 0,
                 st["evict"], _dt, _fr)
    logging.info("[ring-phase] 建环->首个 pop %.0fms | 收尾总 %.0fms（退役循环 %.0fms）| "
                 "环缓冲=%.0fMB 槽=%.0fMB",
                 st.get("claim_ms", -1.0), (_tf.perf_counter() - _t_fin0) * 1000.0,
                 _dt * 1000.0, st["nslot"] * st["slot"] / (1 << 20), st["slot"] / (1 << 20))
    _ring_verify_report(st)
    _ring_model_refresh(st)
    _RING_DB.pop(st["key"], None)
    # 环缓冲必须在这里断干净：线程局部的槽张量是本环的视图，留着它
    # 环张量就活到下一次建环之后 ⇒ 两个环并存（实测 2×1.86GB）。
    try:
        comfy.ops.set_ring_slot(None)
    except Exception:
        pass
    # 常驻分片池的线程各自持有一份槽视图，必须逐个清掉，否则本环活到下一步
    # （实测下一步开环时出现两份环块 3.90GB×2 ⇒ peak 高 1.95GB）。
    _ring_pin_pool_clear_slots()
    # 环缓冲本体留在 _RING_REUSE 里复用；这里断掉 st 对它的引用，
    # 让 stall 的 st 不把缓冲单独钉住（缓冲由 _RING_REUSE 单点持有）。
    try:
        st["ring"] = None
    except Exception:
        pass
    # 步末把空段还给驱动：环每步现分配/释放 + 注意力工作区，caching allocator
    # 会把释放的段留在池里（本机 expandable_segments 不可用）。实测 reserved
    # 每步 +3.3GB 不回落，第三步就到 19.4GB（alloc 只有 9.4GB）⇒ 峰值被空段顶高。
    # 只在空闲量超过阈值时做一次，且计时落日志，便于确认不是慢路径。
    try:
        import comfy.model_prefetch as _mpf
        _slack = torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device)
        if _slack > (2 << 30):
            _tc0 = __import__("time").perf_counter()
            with _mpf.pause_malloc_graph(sync=False):
                torch.cuda.empty_cache()
            logging.info("[ring] 步末归还空段 %.2fGB（%.0fms）| reserved=%.2fGB alloc=%.2fGB",
                         _slack / (1 << 30),
                         (__import__("time").perf_counter() - _tc0) * 1000.0,
                         torch.cuda.memory_reserved(device) / (1 << 30),
                         torch.cuda.memory_allocated(device) / (1 << 30))
    except Exception:
        pass


def ring_is_active(queue=None):
    """环当前是否有活着的 st（步与步之间为 False；一整趟 sample 内按 step 开收）。

    queue 给定时只查该队列；不给则看是否有任一未 finish 的环。
    """
    if queue is not None:
        st = _RING_DB.get(id(queue))
        return bool(st is not None and st.get("queue") is queue
                    and not st.get("finished"))
    return any(not st.get("finished") for st in list(_RING_DB.values()))


def ring_finalize(device=None):
    """显式收环（编排节点在段间调用）：停工人、退役全部块、摘掉环状态。

    空闲时是 no-op。返回收掉的环数。只允许在 forward / sample 返回后调用；
    在 forward 中途调用会丢弃在飞状态。
    """
    n = 0
    for st in list(_RING_DB.values()):
        try:
            _ring_finish(st, device if device is not None else st.get("device"))
            n += 1
        except Exception as e:
            logging.warning("[ring] finalize 失败: %r", e)
    try:
        comfy_aimdo.host_buffer.set_copy_wait_suppressed(False)
    except Exception:
        pass
    return n


def _ring_sentinel_check(st, k, device):
    """消费前校验：槽里还是不是「工人搬完那一刻」的内容。

    COMFY_RING_SENTINEL=1 时启用。工人写完记一份 CRC（首/尾各 4KB），消费者在
    wait 之后、返回之前再算一次；不一致 ⇒ 槽在「写完 → 被读」之间被改了
    （WAR 违规 / 槽复用 / 覆写），直接打出块号与步内序号。
    插桩会强制同步，会破坏流水线——只用于定位，别在正常出图时开。
    """
    if slotring_config.env("COMFY_RING_SENTINEL", "0") != "1":
        return
    try:
        import zlib as _z
        want = st.get("crc_w", {}).get(k)
        if want is None:
            return
        _b0 = (k % st["nslot"]) * st["slot"]
        torch.cuda.synchronize(device)
        _g0 = st["ring"][_b0:_b0 + 4096].cpu().numpy().tobytes()
        _g1 = st["ring"][_b0 + st["slot"] - 4096:_b0 + st["slot"]].cpu().numpy().tobytes()
        got = (_z.crc32(_g0), _z.crc32(_g1))
        st["sent_n"] = st.get("sent_n", 0) + 1
        if got != tuple(want):
            st["sent_bad"] = st.get("sent_bad", 0) + 1
            logging.error("[ring-sentinel] ★ 槽内容在读之前被改：blk=%d pops=%d slot=%d "
                          "搬运后=%s 消费前=%s", k, st.get("pops"), k % st["nslot"],
                          tuple(want), got)
    except Exception:
        pass


def _ring_verify_record(st, k, phase, cs):
    """零同步 GPU 槽权重校验（COMFY_RING_VERIFY_SLOT=1）：在计算流 cs 上对本块
    每个模块的实际 GPU 槽张量 xfer_dest 求 (全量/首4KB/尾4KB) int64 和，
    步末在 _ring_verify_report 与源数据及前后对比。不插入任何 CPU 同步。"""
    if slotring_config.env("COMFY_RING_VERIFY_SLOT", "0") != "1":
        return
    try:
        mods_l = st.get("mods")
        if not mods_l or k < 0 or k >= len(mods_l):
            return
        out = st.setdefault("vfy_" + phase, [])
        with torch.cuda.stream(cs):
            for mi, m in enumerate(mods_l[k]):
                pf = getattr(m, "_prefetch", None)
                dst = pf.get("xfer_dest") if isinstance(pf, dict) else None
                if dst is None:
                    continue
                u = dst.reshape(-1).view(torch.uint8)
                n8 = (u.numel() // 8) * 8
                if n8 < 8:
                    continue
                v = u[:n8].view(torch.int64)
                k_edge = min(512, v.numel())
                fp = torch.stack((
                    v.sum(dtype=torch.int64),
                    v[:k_edge].sum(dtype=torch.int64),
                    v[-k_edge:].sum(dtype=torch.int64),
                ))
                out.append((k, mi, m, n8, int(dst.data_ptr()), fp))
    except Exception as _ve:
        logging.warning("[ring-verify] record failed k=%s phase=%s: %r", k, phase, _ve)


def _ring_verify_report(st):
    if slotring_config.env("COMFY_RING_VERIFY_SLOT", "0") != "1":
        return
    try:
        bef = st.get("vfy_before") or []
        aft = st.get("vfy_after") or []
        if not bef and not aft:
            return
        ring_n = _RING_ST.get("rings", 0)
        bef_map = {}
        bad_b = 0
        bad_a = 0
        diff_ba = 0

        def _want(m, n8):
            key = (id(m), n8)
            w = _RING_VERIFY_BASE.get(key)
            if w is not None:
                return w
            src = getattr(m, "_ring_pin_obj", None)
            if src is not None:
                u = src.reshape(-1).view(torch.uint8)
                if u.numel() >= n8:
                    v = u[:n8].view(torch.int64)
                    k_edge = min(512, v.numel())
                    w = (
                        int(v.sum(dtype=torch.int64).item()),
                        int(v[:k_edge].sum(dtype=torch.int64).item()),
                        int(v[-k_edge:].sum(dtype=torch.int64).item()),
                    )
                    _RING_VERIFY_BASE[key] = w
                    return w
            return None

        for k, mi, m, n8, ptr, fp in bef:
            got = tuple(int(x) for x in fp.cpu().tolist())
            bef_map[(k, mi)] = (got, ptr)
            want = _want(m, n8)
            if want is None:
                _RING_VERIFY_BASE[(id(m), n8)] = got
            elif got != want:
                bad_b += 1
                if bad_b <= 12:
                    logging.error(
                        "[ring-verify] ★ BEFORE_COMPUTE MISMATCH ring=%d blk=%d mod=%d ptr=0x%x n8=%d got=%s want=%s",
                        ring_n, k, mi, ptr, n8, got, want)
        for k, mi, m, n8, ptr, fp in aft:
            got = tuple(int(x) for x in fp.cpu().tolist())
            want = _want(m, n8)
            if want is not None and got != want:
                bad_a += 1
                if bad_a <= 12:
                    logging.error(
                        "[ring-verify] ★ AFTER_COMPUTE MISMATCH ring=%d blk=%d mod=%d ptr=0x%x n8=%d got=%s want=%s",
                        ring_n, k, mi, ptr, n8, got, want)
            b_rec = bef_map.get((k, mi))
            if b_rec is not None and b_rec[0] != got:
                diff_ba += 1
                if diff_ba <= 12:
                    logging.error(
                        "[ring-verify] ★ CORRUPTED_DURING_COMPUTE ring=%d blk=%d mod=%d ptr=0x%x before=%s after=%s",
                        ring_n, k, mi, ptr, b_rec[0], got)
        if bad_b or bad_a or diff_ba or ring_n <= 3 or ring_n % 50 == 0:
            logging.warning(
                "[ring-verify] ring=%d checked_before=%d checked_after=%d bad_before=%d bad_after=%d diff_ba=%d",
                ring_n, len(bef), len(aft), bad_b, bad_a, diff_ba)
    except Exception as _ve:
        logging.warning("[ring-verify] report failed: %r", _ve)


def _ring_pop(st, queue, device, module, dtype):
    """槽环下的 pop：不自己 pin，只做「记凭据 + 等就绪」。"""
    _ring_failed(st)
    # 每步第一块前回收一次分配器空段：该构建不支持 expandable_segments，
    # 装载期产生的空段会整步驻留；empty_cache 在本栈上是秒级操作，只放这里。
    try:
        if st.get("pops", 0) <= 1:
            _slack_cap = float(slotring_config.env("COMFY_RING_SLACK_TRIM_GB", "6")) * (1 << 30)
            if _slack_cap > 0:
                _gap_pop = torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device)
                if _gap_pop > _slack_cap:
                    import comfy.model_prefetch as _mpf
                    with _mpf.pause_malloc_graph(sync=False):
                        torch.cuda.empty_cache()
    except Exception:
        pass
    import comfy_aimdo.host_buffer as _hb
    # 上一块 forward 期间挂着的「不等拷贝流」开关复位（见本函数尾部说明）
    try:
        _hb.set_copy_wait_suppressed(False)
    except Exception:
        pass
    # 节流器的目的是「CPU 最多领先 GPU PIPE_DEPTH 块」——因为旧路径里 CPU 自己在
    # 做 fault/copy，跑太快会把显存预算和 castbuf WAR 边跑崩。环模式下这些全由
    # 工人线程负责（且被环窗口限速），消费者的 CPU 只做「等事件 + 发内核」。
    # DiT 段 Compute 占空比只有 17%、每块 0.78s（基准纯计算 0.516s/块）。
    # 关掉后 CPU 可以跑在前面把内核排满，GIL 争用不再变成 GPU 空转。
    if PIPE_PACER and not slotring_config.env("COMFY_RING_PACER", "0") == "1":
        depth_events = QUEUE_DEPTH_EVENTS.get(id(queue))
        if depth_events and len(depth_events) > max(1, PIPE_DEPTH - 1):
            depth_events.pop(0).synchronize()
    try:
        consumed = queue.pop(0)
    except Exception:
        consumed = None
    k = st["pops"]
    cs = comfy.model_management.current_stream(device)
    # ① 上一块的计算已入队 ⇒ 工人可以退役它（这是槽环唯一的顺序凭据）
    # ⚠ 必须在 `st["pops"] = k + 1` **之前**登记：工人拿 `pops > i+1` 当
    # `done[i]` 存在的凭据（见 _ring_evict_ready 的守卫）。先自增、后登记会留下
    # 一个窗口——工人正好卡在里面 ⇒ 凭据缺失 ⇒ fail-closed 拒绝退役一次再重试。
    # 但打了一条 ERROR 噪声。登记与自增换个顺序，这条路径就回到"一次都不走"。
    # ⚠ done[] 是工人的退役凭据，**不能**被 COMFY_RING_NOEV 关掉（关了工人永远等不到）。
    # ⚠ 这里失败必须响亮：登记不上 ⇒ 工人那边 `done[i]` 缺失 ⇒ 槽位 WAR 凭据没了。
    # 工人侧已改成 fail-closed（拒绝退役、重试、到阈值抛错），这里补一条日志让根因可见。
    if k >= 1:
        _ring_verify_record(st, k - 1, "after", cs)
        try:
            _de = torch.cuda.Event()
            _de.record(cs)
            st["done"][k - 1] = _de
        except Exception as _e:
            logging.error(
                "[ring-war] 登记退役凭据 done[%d] 失败（%s: %s）——槽位 WAR 凭据缺失，"
                "工人将拒绝退役该槽（fail-closed）。",
                k - 1, type(_e).__name__, _e)
            st["war_rec_fail"] = st.get("war_rec_fail", 0) + 1
    if k == 0 and slotring_config.env("COMFY_RING_EV_RESET", "0") == "1":
        try:
            with _RING_LOCK:
                _n0 = len(st["ev"])
                st["ev"].clear()
            if slotring_config.env("COMFY_RING_LEAD_LOG", "0") == "1":
                __import__("logging").warning("[ring-evreset] cleared ev n=%d", _n0)
        except Exception:
            pass
    _ff_mode = slotring_config.env("COMFY_RING_FWD_FLUSH", "0")
    if k == 0 and _ff_mode != "0":
        try:
            import time as _tf
            _f0 = _tf.perf_counter()
            _nf = 0
            while _tf.perf_counter() - _f0 < 2.0:
                with _RING_LOCK:
                    _empty = not st["pins"]
                if _empty:
                    break
                if _ring_evict_oldest(st, device, force=True):
                    _nf += 1
                else:
                    _tf.sleep(0.001)
            with _RING_LOCK:
                st["pops"] = 0
            if _ff_mode == "2":
                try:
                    __import__("torch").cuda.synchronize()
                except Exception:
                    pass
            elif _ff_mode == "4":
                try:
                    import time as _tj
                    _j0 = _tj.perf_counter()
                    while _tj.perf_counter() - _j0 < 3.0:
                        with _RING_LOCK:
                            _done = bool(st.get("wdone")) or not st["pins"]
                        if _done:
                            break
                        _tj.sleep(0.002)
                    with _RING_LOCK:
                        st["slot_gen"][:] = [-1] * st["nslot"]
                        st["ev"].clear()
                except Exception:
                    pass
            elif _ff_mode == "3":
                try:
                    with _RING_LOCK:
                        st["slot_gen"][:] = [-1] * st["nslot"]
                        st["ev"].clear()
                except Exception:
                    pass
            if slotring_config.env("COMFY_RING_LEAD_LOG", "0") == "1":
                __import__("logging").warning("[ring-fwdflush] mode=%s tail retired %d took %.3fs", _ff_mode, _nf, _tf.perf_counter() - _f0)
        except Exception:
            pass
    st["pops"] = k + 1
    if (k == 0 and slotring_config.env("COMFY_RING_WARM_WAIT", "0") == "1") :
        try:
            import time as _tw
            _t0w = _tw.perf_counter()
            _need = min(int(st["nslot"]), len(st["blocks"]))
            while _tw.perf_counter() - _t0w < 3.0:
                with _RING_LOCK:
                    _np = len(st["pins"])
                if _np >= _need:
                    break
                _tw.sleep(0.002)
            if slotring_config.env("COMFY_RING_LEAD_LOG", "0") == "1":
                __import__("logging").warning("[ring-warm] 预热结束 need=%d pins=%d 用时=%.3fs",
                    _need, _np, _tw.perf_counter() - _t0w)
        except Exception:
            pass
    import time as _t2
    _now = _t2.perf_counter()
    _prev = st.get("pop_done_wall")
    if _prev is not None:
        st.setdefault("fwd_cpu", []).append(_now - _prev)
    # COMFY_RING_NOEV=1：关掉本函数的逐块事件探针（gspan/ovl/starve）。
    # 用途：确认「每块建 6 个 CUDA 事件」本身有没有污染测量。
    _noev = slotring_config.env("COMFY_RING_NOEV", "0") == "1"
    try:
        if cs.query():
            st["gpu_empty"] = st.get("gpu_empty", 0) + 1
    except Exception:
        pass
    tail = module is None
    # GPU 侧逐块跨度：pop(k) 记 g0[k]、pop(k+1) 记 g1[k]，跨度 = 该块在计算流上
    # 真实占用的时间（含等搬运的闸门）。总和 = 块循环的 GPU 墙钟——这是判断
    # 「GPU 到底是慢还是被拖住」的决定性数字，不依赖 PDH 计数器。
    if k >= 1 and not _noev:
        try:
            _g1 = torch.cuda.Event(enable_timing=True)
            _g1.record(cs)
            _g0p = st.setdefault("g0", {}).pop(k - 1, None)
            if _g0p is not None:
                st.setdefault("gspan", []).append((_g0p, _g1))
        except Exception:
            pass
    if not _noev:
        try:
            _g0 = torch.cuda.Event(enable_timing=True)
            _g0.record(cs)
            st.setdefault("g0", {})[k] = _g0
        except Exception:
            pass
    # ② 等本块就绪
    import time as _t
    _cpu_t0 = _t.perf_counter()
    _fast = False
    if not tail and k < len(st["blocks"]):
        # ★★ 快路：槽 s 里装的正是块 k ⇒ 直接 cs.wait_event(ev_slot[s])，
        # 把「消费者必须先拿到工人发布的 ev 对象」这条 CPU 往返从每块临界路径里拿掉。
        # 守卫是**精确相等**：slot_gen[s] == k。用 >= 不行——若槽里是更老的块，
        # ev_slot[s] 已经 complete，cs.wait_event 变成 no-op ⇒ 静默损坏。
        try:
            _s = k % st["nslot"]
            _evs = st.get("ev_slot")
            if _evs and st["slot_gen"][_s] == k:
                _e0 = _e1 = None
                if not _noev:
                    try:
                        _e0 = torch.cuda.Event(enable_timing=True)
                        _e0.record(cs)
                        _e1 = torch.cuda.Event(enable_timing=True)
                    except Exception:
                        _e0 = _e1 = None
                cs.wait_event(_evs[_s])
                if _e1 is not None:
                    try:
                        _e1.record(cs)
                        st["ovl"].append((_e0, _e1))
                    except Exception:
                        pass
                if slotring_config.env("COMFY_RING_SYNC_POP", "0") == "1":
                    try:
                        __import__("torch").cuda.synchronize()
                    except Exception:
                        pass
                _ring_sentinel_check(st, k, device)
                st["fast"] = st.get("fast", 0) + 1
                _fast = True
        except Exception:
            _fast = False
    if not tail and k < len(st["blocks"]) and not _fast:
        st["slow"] = st.get("slow", 0) + 1
        if slotring_config.env("COMFY_RING_SLOW_SYNC", "0") == "1":
            try:
                __import__("torch").cuda.synchronize()
            except Exception:
                pass
        ev = st["ev"].get(k)
        if k not in st["ev"]:
            _sig = st.get("ev_sig", {}).get(k)
            if _sig is not None:
                _sig.wait(600.0)
            else:
                _wt0 = _t.perf_counter()
                while k not in st["ev"] and not st["stop"]:
                    _t.sleep(0.0005)
                    if _t.perf_counter() - _wt0 > 600.0:
                        logging.warning("[ring] 等块 %d 就绪超时 600s（wdone=%s）",
                                        k, st.get("wdone"))
                        break
            _ring_failed(st)
            ev = st["ev"].get(k)
        st["t_cpu_wait"] = st.get("t_cpu_wait", 0.0) + (_t.perf_counter() - _cpu_t0)
        if ev is None:
            # 工人明确放弃（pin 失败）或超时 ⇒ 就地补一次，正确性不依赖工人；
            # 但如果工人已经 fail-closed，必须先拒绝消费。
            _ring_failed(st)
            _ring_pin_now(st, k, device, dtype)
            ev = st["ev"].get(k)
        if ev is None:
            # 兜底：无可用就绪事件时回退为整设备同步（fail-closed），防止读到未写完的槽。
            try:
                logging.warning("[ring] 块 %d 无就绪事件，回退为设备同步", k)
                _st2 = st if isinstance(st, dict) else {}
                _st2["synced"] = _st2.get("synced", 0) + 1
                __import__("torch").cuda.synchronize()
            except Exception:
                pass
        if ev is not None:
            try:
                _ready = ev.query()
            except Exception:
                _ready = False
            _e0 = _e1 = None
            if not _noev:
                try:
                    _e0 = torch.cuda.Event(enable_timing=True)
                    _e0.record(cs)
                    _e1 = torch.cuda.Event(enable_timing=True)
                except Exception:
                    _e0 = _e1 = None
            cs.wait_event(ev)
            if _e1 is not None:
                try:
                    _e1.record(cs)
                    st["ovl"].append((_e0, _e1))
                except Exception:
                    pass
            _ring_sentinel_check(st, k, device)
            if not _ready:
                st["late"] += 1
            if k % 10 == 0:
                with _RING_LOCK:
                    _in = len(st["pins"])
                    _wb = st["win_bytes"]
                    _j = st.get("last_j")
                _lead = -1.0
                try:
                    _ew = st.get("ev_wall", {}).get(k)
                    if _ew is not None:
                        _lead = (_t.perf_counter() - _ew) * 1000.0
                except Exception:
                    pass
                logging.info("[ring-state] blk %d/%d 环内=%d 工人已在块%d 下一块已进环=%s "
                             "本块就绪=%s 就绪领先=%.0fms 窗口=%.2fGB 退役=%d",
                             k, len(st["blocks"]), _in, -1 if _j is None else _j,
                             (k + 1) in st["ev"], _ready, _lead,
                             _wb / (1 << 30), st["evict"])
    # ③ 收尾（最后一块的凭据已记）
    # 是抢了 GPU 执行资源还是纯粹被串行化」的唯一直接证据（B 段 = 等待+内核）。
    if not _noev:
        try:
            _rd = torch.cuda.Event(enable_timing=True)
            _rd.record(cs)
            st.setdefault("g_rdy", {})[k] = _rd
        except Exception:
            pass
    if not tail and k < len(st["blocks"]):
        _ring_verify_record(st, k, "before", cs)
    if tail or k >= len(st["blocks"]):
        try:
            _ring_finish(st, device)
        except Exception as e:
            logging.warning("[ring] finish 失败: %r", e)
        try:
            _hb.set_copy_wait_suppressed(False)
        except Exception:
            pass
    else:
        # ④ 本块 forward 期间关闭「等整条拷贝流」：顺序边已由 Ev_ready[k] 精确给出
        # （工人记事件前已 wait_stream(拷贝流)），再等整条拷贝流只会被 k+n 的在飞
        try:
            if slotring_config.env("COMFY_RING_NO_SUPPRESS", "0") != "1":
                _hb.set_copy_wait_suppressed(True)
        except Exception:
            pass
    if PIPE_PACER and slotring_config.env("COMFY_RING_PACER", "0") == "1":
        _record_depth_event(queue, device)
    st["pop_done_wall"] = _t2.perf_counter()


def _slotring_queue_owned(queue):
    """这条队列是否由环接管：节点标记过 + 环开启。没接管 ⇒ 走上游实现。"""
    if not RING_ON or queue is None:
        return False
    optin = getattr(queue, "ring_optin", None)
    if optin is None:
        optin = _RING_ALL
    return bool(optin)


def _slotring_pop_impl(queue, device, module, dtype=None, core=None, enable_graph=False, generator=None, malloc_scope=None):
    import comfy.model_prefetch as _mpf
    malloc_graph = _mpf.MALLOC_GRAPHS.get(threading.get_ident())
    if malloc_graph is not None and not malloc_graph._comfy_active:
        malloc_graph = None
    enable_graph = enable_graph and malloc_graph is not None and not args.disable_cuda_graphs and comfy.model_management.is_device_cuda(device) and getattr(module, "_v_block", None) is not None
    if queue is not None and RING_ON:
        _st = _ring_claim(queue, device, dtype)
        if _st is not None:
            _ring_pop(_st, queue, device, module, dtype)
            return
    if queue is None:
        if malloc_graph is not None and malloc_scope is not None:
            if malloc_graph.iterate(malloc_scope if module is not None else None):
                _mpf._malloc_graph_break()
        if core is not None:
            core()
        return

    if PIPE_PACER:
        # 流水线深度边界：CPU 最多领先 GPU PIPE_DEPTH 个块（默认 2 = 原行为）。
        # 没有这个限速，CPU 会一路把 fault/搬运/计算排到显存预算前面，且前瞻
        depth_events = QUEUE_DEPTH_EVENTS.get(id(queue))
        if depth_events and len(depth_events) > max(1, PIPE_DEPTH - 1):
            depth_events.pop(0).synchronize()

    # 块边界同步检查激活压力（free < 水位时借 aimdo 的驱逐引擎清出 k-m/k/k+n
    # 选择性解 pin：只解当前块地址之前的页（k-m 侧），在飞窗口的 pin 保留。
    _vb = getattr(module, "_v_block", None)
    _av = _av_addr = None
    if _vb is not None:
        try:
            _av, _av_addr = _vb[0], int(_vb[1])
        except Exception:
            _av = None
    try:
        _ctx_n = getattr(_mpf.prefetch_queue_pop, "_ctx_n", 0) + 1
        _mpf.prefetch_queue_pop._ctx_n = _ctx_n
        if _ctx_n % 25 == 1:
            logging.info("[pe-ctx] call#%d module=%s has_vblock=%s vblock_shape=%s addr=%s active=%s",
                         _ctx_n, type(module).__name__, _vb is not None,
                         (list(map(type, _vb)) if isinstance(_vb, tuple) else None),
                         (hex(int(_av_addr)) if _av_addr else None),
                         (_av is not None))
    except Exception:
        pass
    comfy.model_management.pressure_evict(device, active_vbar=_av, active_addr=_av_addr)

    capture_stream = None
    if enable_graph:
        capture_stream = _mpf.GRAPH_CAPTURE_STREAMS.get(device)
        if capture_stream is None:
            capture_stream = torch.cuda.Stream(device=device)
            # Keep PyTorch's persistent BLAS workspaces outside the allocation graph.
            malloc_graph.pause()
            with torch.cuda.stream(capture_stream):
                torch.cuda.current_blas_handle()
                one = torch.empty((2, 2), device=device)
                torch.addmm(one[0], one, one)
            malloc_graph.resume()
            _mpf.GRAPH_CAPTURE_STREAMS[device] = capture_stream

    signature = None
    graph_hit = False
    graph = getattr(module, "_comfy_graph", None) if enable_graph else None
    if graph is not None:
        signature = comfy_aimdo.model_vbar.vbar_fault(module._v_block)
        if signature is not None:
            module._v_block_faulted = True
            graph_hit = comfy_aimdo.model_vbar.vbar_signature_compare(signature, graph["signature"])

    # 队列边界分配器护栏：malloc-graph 重放（pass 2 复用 pass 1
    # 的激活物理块；C 侧无任何 cuStreamWaitEvent）此前仅靠 pop 头内联同步保护；
    # 延迟 unpin 去掉同步后，pass 2 首 pop 的 iterate 会在 pass 1 kernel 仍在
    # 队列时重放分配（没有屏障时这种重放会损坏激活）。让计算流等上一队列的终结事件。
    _boundary_ev = globals().get("_QUEUE_TAIL_EV")
    if _boundary_ev is not None and malloc_graph is not None:
        globals()["_QUEUE_TAIL_EV"] = None
        try:
            comfy.model_management.current_stream(device).wait_event(_boundary_ev)
        except Exception:
            pass

    if malloc_graph is not None and malloc_scope is not None:
        if malloc_graph.iterate(malloc_scope if module is not None and not graph_hit else None):
            _mpf._malloc_graph_break()

    consumed = queue.pop(0)
    if len(queue) == 0:
        try:
            _tev = torch.cuda.Event()
            _tev.record(comfy.model_management.current_stream(device))
            globals()["_QUEUE_TAIL_EV"] = _tev
        except Exception:
            pass
        # 本队列（= 一整个 DiT 阶段）的搬运归因：resident 命中率 + 读盘/拷贝增量。
        # 「全驻留」的判据就是 resident 命中率 → 100% 且 reads/copypath 增量 → 0。
        # （_budget_emit 里也有同样的行，但它只在 DB 分支被调用，legacy 路径到不了。）
        try:
            _rs = comfy.ops._RES_ST
            _cg = comfy.model_management._CG
            _snap = globals().setdefault("_PASS_SNAP", {})
            _dh = _rs["hit"] - _snap.get("hit", 0)
            _dm = _rs["miss"] - _snap.get("miss", 0)
            _dfb = _cg["file_b"] - _snap.get("file_b", 0)
            _dcb = _cg["copy_b"] - _snap.get("copy_b", 0)
            _snap.update(hit=_rs["hit"], miss=_rs["miss"],
                         file_b=_cg["file_b"], copy_b=_cg["copy_b"])
            logging.info("[pass-xfer] 本轮 res hit=%d miss=%d (%.1f%% hit) | reads=%.2fGB copypath=%.2fGB "
                         "| 累计 res hit=%d miss=%d",
                         _dh, _dm, 100.0 * _dh / max(1, _dh + _dm),
                         _dfb / (1 << 30), _dcb / (1 << 30), _rs["hit"], _rs["miss"])
        except Exception as _e:
            logging.warning("[pass-xfer] 失败: %r", _e)
    # 残余竞态不在 staging 环，在别处（VBAR 页写/清理时序），尚未定位。
    # 默认 legacy。发单并行化（COMFY_PAR）独立于本开关，在 legacy 路径同样生效。
    _DB = slotring_config.env("COMFY_DB", "0") == "1"

    _db_state_pre = _queue_state(queue)
    if PRELOAD_QUEUE and not _db_state_pre.get("preloaded"):
        _db_state_pre["preloaded"] = True
        try:
            _preload_queue(queue, device, dtype)
        except Exception as _ple:
            logging.warning("[preload] failed: %r", _ple)

    if not _DB:
        if consumed is not None:
            offload_stream, prefetch_state = consumed
            if offload_stream is not None:
                offload_stream.wait_stream(comfy.model_management.current_stream(device))
            prefetched_module, comfy_modules = prefetch_state
            if comfy_modules is not None:
                _mpf.cleanup_prefetched_modules(prefetched_module, comfy_modules)

        if graph_hit:
            queue[0] = (None, (module, []))
            graph["graph"].replay()
            _record_depth_event(queue, device)
            return

        fully_faulted = False
        prefetch = queue[0]
        _st = globals().get("_BLK_T")
        if prefetch is None and _st and len(_st) >= 20:
            import logging as _lg
            pins = [v for k, v in _st if k == "pin"]
            cores = [v for k, v in _st if k == "core"]
            _lg.info("[blk-timing] n=%d pin: total=%.1fs avg=%.0fms max=%.0fms | core: total=%.1fs avg=%.0fms max=%.0fms",
                     len(_st), sum(pins) / 1000, sum(pins) / max(1, len(pins)), max(pins or [0]),
                     sum(cores) / 1000, sum(cores) / max(1, len(cores)), max(cores or [0]))
            globals()["_BLK_T"] = []
        if prefetch is not None:
            comfy_modules = []
            prefetch_modules = prefetch if isinstance(prefetch, (list, tuple)) else (prefetch,)
            for root in prefetch_modules:
                for s in root.modules():
                    if hasattr(s, "_v"):
                        comfy_modules.append(s)

            import time as _t
            _bf_t0 = _t.perf_counter()
            # Keep partially pinned groups reachable if pinning raises (upstream 0.6.0).
            queue[0] = (None, (module, comfy_modules))
            offload_stream, fully_faulted = _mpf.pin_modules(comfy_modules, device, dtype)
            _bf_pin = _t.perf_counter() - _bf_t0
            queue[0] = (offload_stream, (module, comfy_modules))
            globals().setdefault("_BLK_T", []).append(("pin", round(_bf_pin * 1000)))
    else:
        # ===== 双缓冲（COMFY_DB=1）：发单(k+1) 提前到本 pop 尾部（core 发射后），
        # 等待+resolve(k) 挪到本 pop 头部 —— 运输与计算真正重叠。
        # 队列纪律不变：每次弹一个原始条目；条目永不被覆写。
        _db_state = _queue_state(queue)
        if POOL_PREFILL > 0 and not _db_state.get("prefilled"):
            _db_state["prefilled"] = True
            _prefill_page_pool(device, POOL_PREFILL)
        # 整队列预搬（可选，默认关）——第一次 pop 就把全部 block 的权重搬进
        # 显存并 pin，之后的采样在"零搬运"下跑。
        if PRELOAD_QUEUE and not _db_state.get("preloaded"):
            _db_state["preloaded"] = True
            try:
                _preload_queue(queue, device, dtype)
            except Exception as _ple:
                logging.warning("[preload] failed: %r", _ple)
        _pendq = _db_state.setdefault("pendq", [])
        pending = _pendq.pop(0) if _pendq else None
        _launched = _db_state.get("launched")
        _db_state["launched"] = None
        import time as _t
        _db_state["bud_blk"] = _db_state.get("bud_blk_n", 0)
        _db_state["bud_blk_n"] = _db_state.get("bud_blk_n", 0) + 1
        _bud_t0 = _t.perf_counter()
        _bud_prev = _db_state.get("bud_t0")
        _db_state["bud_period"] = (_bud_t0 - _bud_prev) * 1000.0 if _bud_prev is not None else None
        _db_state["bud_t0"] = _bud_t0
        # MiniMax 走 core=None（model.py 直接跑块前向，不传 core）——
        # capture/graph 分支是死代码、_evk 恒 None（_budget_tail 因此不执行）。
        # 改为【弹头事件】：
        # (a) 与上一弹头事件配对 = 每块 GPU 跨度（含块前向+issue+fin 的 GPU 时间线）；
        # (b) 覆盖 block(k-1) 前向（其入队在上一 pop 返回后），可作延迟 unpin 的
        #     等待对象——与内联同步同一时刻同一覆盖，语义严格等价。
        try:
            _hev = torch.cuda.Event(enable_timing=True)
            _hev.record(comfy.model_management.current_stream(device))
            _hev_prev = _db_state.pop("bud_head_ev", None)
            _bev0_prev = _db_state.pop("bud_bev0", None)
            _copy_prev = _db_state.pop("bud_copy", None)
            _read_prev = _db_state.pop("bud_read", None)
            if _hev_prev is not None:
                # 行 = (period, hev(k), hev(k+1), bev0(k), copy_ev(k), read_ev(k))
                _BLK_BUDGET.append((_db_state.get("bud_period"), _hev_prev, _hev, _bev0_prev, _copy_prev, _read_prev))
            _db_state["bud_head_ev"] = _hev
        except Exception:
            _hev = None
        if _launched is not None:
            _uev = _launched[2] if (len(_launched) > 2 and _launched[2] is not None) else _hev
            _mpf.cleanup_prefetched_modules(_launched[0], _launched[1], _uev)

        fully_faulted = False
        _my_mods = None
        if pending is not None:
            p_stream, p_mods, p_ff = pending[0], pending[1], pending[2]
            _slot_scoped = len(pending) > 3 and pending[3]
            _t0f = _t.perf_counter()
            if p_stream is not None:
                # pending 可能提前很多块发行（LOOKAHEAD>1）——这里等的是
                # 「本块自己的运输」，它早就在槽流上排队，通常已跑完（fin≈0）。
                comfy.model_management.sync_stream(device, p_stream)
            if p_ff and dtype is not None and p_mods:
                if _slot_scoped:
                    # 槽流发单的块——resolve 只等本块槽的拷贝流
                    # （其它槽在飞的运输不再被消费侧等待）
                    try:
                        comfy_aimdo.host_buffer.set_consumer_stream(p_stream)
                    except Exception:
                        pass
                try:
                    for _cm in p_mods:
                        comfy.ops.resolve_cast_module_with_vbar(_cm, dtype, device, dtype, None, False, return_weights=False)
                        # vhash：消费时刻对该模块 vbar 全区做 GPU 侧求和（零同步，
                        # 不掩盖竞态），循环尾统一落盘——跨干净/损坏轮按序号 diff 定位坏模块
                        if _VHASH_ON:
                            try:
                                _VHASH.append((_db_state.get("bud_blk", -1), type(_cm).__name__,
                                               comfy_aimdo.torch.aimdo_to_tensor(_cm._v, device).float().sum()))
                            except Exception:
                                pass
                finally:
                    if _slot_scoped:
                        try:
                            comfy_aimdo.host_buffer.set_consumer_stream(None)
                        except Exception:
                            pass
            globals().setdefault("_BLK_T", []).append(("fin", round((_t.perf_counter() - _t0f) * 1000)))
            fully_faulted = p_ff
            _my_mods = p_mods
            # 把本块（刚成为当前块）的 vbar 地址 span 记入窗口——地板随之推进
            _win_note_block(p_mods)
            if TRIM_AT_POP > 0:
                try:
                    _fb, _ = torch.cuda.mem_get_info(device)
                    if _fb < (TRIM_AT_POP << 30):
                        import comfy_aimdo.model_vbar as _mv
                        _tt0 = _t.perf_counter()
                        _got = int(_mv.vbars_trim(TRIM_AT_POP << 30) or 0)
                        _ts = globals().setdefault("_TRIM_ST", [0, 0.0, 0.0])
                        _ts[0] += 1
                        _ts[1] += _got / (1 << 30)
                        _ts[2] += _t.perf_counter() - _tt0
                        if _ts[0] % 10 == 1:
                            logging.info("[trim-pop] n=%d cum=%.1fGB t=%.1fs (free=%.2fGB got=%.2fGB)",
                                         _ts[0], _ts[1], _ts[2], _fb / (1 << 30), _got / (1 << 30))
                except Exception:
                    pass
        elif queue[0] is not None:
            _my_mods = _db_collect(queue[0])
            _win_note_block(_my_mods)
            _st2 = _db_state
            _slot = _st2.get("slot", 0) ^ 1
            _st2["slot"] = _slot
            _t0f = _t.perf_counter()
            _oss, fully_faulted = _mpf.pin_modules(_my_mods, device, dtype, cast_slot=_slot)
            globals().setdefault("_BLK_T", []).append(("fin", round((_t.perf_counter() - _t0f) * 1000)))

        _st = globals().get("_BLK_T")
        if queue[0] is None and _st and len(_st) >= 20:
            import logging as _lg
            fins = [v for k, v in _st if k == "fin"]
            iss = [v for k, v in _st if k == "iss"]
            cores = [v for k, v in _st if k == "core"]
            _lg.info("[blk-timing-db] n=%d fin: total=%.1fs avg=%.0fms max=%.0fms | iss: total=%.1fs avg=%.0fms max=%.0fms | core: total=%.1fs avg=%.0fms max=%.0fms",
                     len(_st), sum(fins) / 1000, sum(fins) / max(1, len(fins)), max(fins or [0]),
                     sum(iss) / 1000, sum(iss) / max(1, len(iss)), max(iss or [0]),
                     sum(cores) / 1000, sum(cores) / max(1, len(cores)), max(cores or [0]))
            globals()["_BLK_T"] = []
            _budget_emit()
            if _VHASH_ON:
                _vhash_dump()
            try:
                comfy.ops.trace_drain()
            except Exception:
                pass

        # 预算闭合：fin 之后、core 之前记录计算流锚点（ev0）
        try:
            _bev0 = torch.cuda.Event(enable_timing=True)
            _bev0.record(comfy.model_management.current_stream(device))
            _db_state["bud_ev0"] = _bev0
            _db_state["bud_bev0"] = _bev0
        except Exception as _be:
            _db_state["bud_ev0"] = None
            if not globals().get("_BUD_E0_WARNED"):
                globals()["_BUD_E0_WARNED"] = True
                logging.warning("[blk-budget] ev0 记录失败: %r", _be)

        if graph_hit:
            graph["graph"].replay()
            _evk = _record_depth_event(queue, device)
            _budget_tail(_db_state, device)
            if _my_mods is not None:
                _db_state["launched"] = (module, _my_mods, _evk)
            _db_issue_next(queue, device, dtype)
            return

        if core is not None:
            if enable_graph and fully_faulted and module in _mpf.GRAPH_WARMED_MODULES:
                if signature is None:
                    signature = comfy_aimdo.model_vbar.vbar_fault(module._v_block)
                    if signature is not None:
                        module._v_block_faulted = True
                if signature is not None:
                    _mpf._drop_graph(module)
                    malloc_graph.pause()
                    graph = torch.cuda.CUDAGraph()
                    if generator is not None:
                        graph.register_generator_state(generator)
                    malloc_graph.resume()
                    comfy.model_management.synchronize()
                    capture_stream.wait_stream(comfy.model_management.current_stream(device))
                    malloc_graph.pause(sync=True)
                    with malloc_graph.use_stream(capture_stream):
                        with torch.cuda.graph(graph, stream=capture_stream, capture_error_mode="thread_local"):
                            malloc_graph.resume()
                            core()
                            malloc_graph.pause()
                    malloc_graph.resume(sync=True)
                    comfy.model_management.current_stream(device).wait_stream(capture_stream)
                    graph.replay()
                    module._comfy_graph = {"graph": graph, "signature": signature}
                    malloc_graph._comfy_cuda_graph_modules.add(module)
                    _evk = _record_depth_event(queue, device)
                    _budget_tail(_db_state, device)
                    if _my_mods is not None:
                        _db_state["launched"] = (module, _my_mods, _evk)
                    _db_issue_next(queue, device, dtype)
                    return
            if capture_stream is None:
                _t0c = __import__("time").perf_counter()
                core()
                globals().setdefault("_BLK_T", []).append(("core", round((__import__("time").perf_counter() - _t0c) * 1000)))
            else:
                capture_stream.wait_stream(comfy.model_management.current_stream(device))
                _t0c = __import__("time").perf_counter()
                with torch.cuda.stream(capture_stream), malloc_graph.use_stream(capture_stream):
                    core()
                globals().setdefault("_BLK_T", []).append(("core", round((__import__("time").perf_counter() - _t0c) * 1000)))
                comfy.model_management.current_stream(device).wait_stream(capture_stream)
                _mpf.GRAPH_WARMED_MODULES.add(module)
            _evk = _record_depth_event(queue, device)
            _budget_tail(_db_state, device)
        if _my_mods is not None:
            _db_state["launched"] = (module, _my_mods, _evk if core is not None else None)
        _db_issue_next(queue, device, dtype)
        _record_depth_event(queue, device)

def _record_depth_event(queue, device):
    """记录「本块计算已入队」的事件，返回它：深度边界与延迟 unpin（k-m）都等它完成。"""
    ev = None
    try:
        ev = torch.cuda.Event()
        ev.record(comfy.model_management.current_stream(device))
        if PIPE_PACER:
            QUEUE_DEPTH_EVENTS.setdefault(id(queue), []).append(ev)
    except Exception:
        return None
    return ev


def _budget_tail(db_state, device):
    """pop 尾：记录计算结束事件，与头部的 ev0 配对成该块的 GPU 计算跨度。"""
    bev0 = db_state.pop("bud_ev0", None)
    if bev0 is None:
        return
    try:
        bev1 = torch.cuda.Event(enable_timing=True)
        bev1.record(comfy.model_management.current_stream(device))
        _BLK_BUDGET.append((db_state.get("bud_period"), bev0, bev1))
        if len(_BLK_BUDGET) > 240:
            del _BLK_BUDGET[:120]
    except Exception:
        pass


def _budget_emit():
    import logging as _lg
    if not _BLK_BUDGET:
        if not globals().get("_BUD_EMPTY_WARNED"):
            globals()["_BUD_EMPTY_WARNED"] = True
            _lg.warning("[blk-budget] emit 时空表：_budget_tail 从未追加（ev0 恒 None 或调用未达）")
        return
    rows = []
    n_q_skip = 0
    segs = {"fin": [], "compute": [], "copy": [], "read": []}
    for row in _BLK_BUDGET:
        period, bev0, bev1 = row[0], row[1], row[2]
        bev0p = row[3] if len(row) > 3 else None
        copy_ev = row[4] if len(row) > 4 else None
        read_ev = row[5] if len(row) > 5 else None
        try:
            if not bev1.query():
                n_q_skip += 1
                continue
            rows.append((period, bev0.elapsed_time(bev1)))
            # GPU 时间线分段（全部同流内 elapsed，只对已完成事件求值）
            if bev0p is not None and bev0p.query():
                segs["fin"].append(bev0.elapsed_time(bev0p))          # 头 → fin 后
                segs["compute"].append(bev0p.elapsed_time(bev1))      # fin 后 → 下一头（=块前向）
            if copy_ev is not None and copy_ev[0].query() and copy_ev[1].query():
                segs["copy"].append(copy_ev[0].elapsed_time(copy_ev[1]))
            if read_ev is not None and read_ev[0].query() and read_ev[1].query():
                segs["read"].append(read_ev[0].elapsed_time(read_ev[1]))
        except Exception as _e:
            n_q_skip += 1
            if not globals().get("_BUD_ROW_WARNED"):
                globals()["_BUD_ROW_WARNED"] = True
                _lg.warning("[blk-budget] 行读取异常: %r", _e)
            continue
    if not rows:
        if not globals().get("_BUD_NOROW_WARNED"):
            globals()["_BUD_NOROW_WARNED"] = True
            _lg.warning("[blk-budget] %d 行全部未完成/失败（query 跳过 %d）", len(_BLK_BUDGET), n_q_skip)
        return
    periods = [p for p, _ in rows if p is not None]
    comps = [c for _, c in rows]
    idle = [p - c for p, c in rows if p is not None]
    _lg.info("[blk-budget] n=%d period: total=%.1fs avg=%.0fms max=%.0fms | gpu_compute: total=%.1fs avg=%.0fms | idle_avg=%.0fms",
             len(rows), sum(periods) / 1000, sum(periods) / max(1, len(periods)), max(periods or [0]),
             sum(comps) / 1000, sum(comps) / max(1, len(comps)),
             sum(idle) / max(1, len(idle)))
    _lg.info("[blk-gpu] n=%d fin_seg: avg=%.0fms max=%.0fms | fwd_seg: avg=%.0fms max=%.0fms | copy_seg(槽流): avg=%.0fms max=%.0fms n=%d | read_seg(拷贝流): avg=%.0fms max=%.0fms n=%d",
             len(rows),
             (sum(segs["fin"]) / max(1, len(segs["fin"]))), max(segs["fin"] or [0]),
             (sum(segs["compute"]) / max(1, len(segs["compute"]))), max(segs["compute"] or [0]),
             (sum(segs["copy"]) / max(1, len(segs["copy"]))), max(segs["copy"] or [0]), len(segs["copy"]),
             (sum(segs["read"]) / max(1, len(segs["read"]))), max(segs["read"] or [0]), len(segs["read"]))
    try:
        _cg = comfy.model_management._CG
        _lg.info("[cg-brk] filepath: %d calls %.1f GB | copypath: %d calls %.1f GB | by-caller: %s",
                 _cg["file_n"], _cg["file_b"] / (1 << 30), _cg["copy_n"], _cg["copy_b"] / (1 << 30),
                 dict(sorted(_cg.get("callers", {}).items(), key=lambda kv: -kv[1])[:6]))
    except Exception:
        pass
    try:
        _rs = comfy.ops._RES_ST
        _lg.info("[res-brk] resident hit: %d | miss: %d (其中 OOM/None: %d)",
                 _rs["hit"], _rs["miss"], _rs.get("miss_nx", 0))
    except Exception:
        pass
    try:
        _cg2 = comfy.model_management._CG
        _rs2 = comfy.ops._RES_ST
        _snap = globals().setdefault("_PASS_SNAP", {})
        _dfb = _cg2["file_b"] - _snap.get("file_b", 0)
        _dcopy = _cg2["copy_b"] - _snap.get("copy_b", 0)
        _dh = _rs2["hit"] - _snap.get("hit", 0)
        _dm = _rs2["miss"] - _snap.get("miss", 0)
        _snap.update(file_b=_cg2["file_b"], copy_b=_cg2["copy_b"], hit=_rs2["hit"], miss=_rs2["miss"])
        _lg.info("[pass-xfer] reads=%.2fGB copypath=%.2fGB | res hit=%d miss=%d (%.1f%% hit)",
                 _dfb / (1 << 30), _dcopy / (1 << 30), _dh, _dm, 100.0 * _dh / max(1, _dh + _dm))
    except Exception:
        pass
    try:
        import comfy.pinned_memory as _pm2
        _pc = _pm2.PIN_CHURN
        _ps = globals().setdefault("_PC_SNAP", {})
        _pr = _pc["reg"] - _ps.get("reg", 0)
        _pu = _pc["unreg"] - _ps.get("unreg", 0)
        _prb = _pc["reg_mb"] - _ps.get("reg_mb", 0.0)
        _pub = _pc["unreg_mb"] - _ps.get("unreg_mb", 0.0)
        _ps.update(reg=_pc["reg"], unreg=_pc["unreg"],
                   reg_mb=_pc["reg_mb"], unreg_mb=_pc["unreg_mb"])
        _lg.info("[pinchurn] Δreg=%d (%.1fMB) Δunreg=%d (%.1fMB) | 累计 reg=%d unreg=%d",
                 _pr, _prb, _pu, _pub, _pc["reg"], _pc["unreg"])
    except Exception:
        pass
    try:
        import torch as _th
        _lg.info("[act-peak] torch allocated=%.2fGB reserved=%.2fGB max_allocated=%.2fGB | driver free=%.2fGB",
                 _th.cuda.memory_allocated() / (1 << 30), _th.cuda.memory_reserved() / (1 << 30),
                 _th.cuda.max_memory_allocated() / (1 << 30), _th.cuda.mem_get_info()[0] / (1 << 30))
    except Exception:
        pass
    # 驻留诊断：每个注册 vbar 的驻留量 + 空闲显存。
    # 判据：resident ≈ 模型体积 ⇒ 权重确实全在显存里；配合 [db-iss] fault_n≈0
    # 与 [xfer-f2d] moved 的增量，就能直接证明"采样期间是否还在搬运"。
    try:
        import comfy.model_management as _mm2
        _rws = []
        for _e in list(getattr(_mm2, "_PRESSURE_VBARS", [])):
            _v2 = None
            try:
                _v2 = _e[0]() if isinstance(_e, (list, tuple)) and _e else None
            except Exception:
                _v2 = None
            if _v2 is not None:
                try:
                    _rws.append("%.2f" % (_v2.loaded_size() / (1 << 30)))
                except Exception:
                    pass
        _lg.info("[vbar-res] resident=[%s]GB free=%.2fGB", ",".join(_rws),
                 __import__("torch").cuda.mem_get_info()[0] / (1 << 30))
    except Exception:
        pass
    _BLK_BUDGET.clear()
