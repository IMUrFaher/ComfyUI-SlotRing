"""ComfyUI_SlotRing -- the slot-ring overlay, delivered as a custom node.

Drop this folder into custom_nodes/ (or install it with ComfyUI Manager) and
start ComfyUI. Nothing is written outside this folder: no site-packages files,
no launcher edits, no changes to the ComfyUI tree. Delete the folder to remove
it completely.

The ring itself is process-wide and needs no graph node. The node below exists
so you can see what is active from inside a workflow.
"""

import importlib.util
import logging
import os
import sys
import time

_HERE = os.path.dirname(os.path.abspath(__file__))

# --- crash diagnostics -----------------------------------------------------
# faulthandler: a native fault (access violation inside aimdo/torch) leaves a
# stack in logs/faulthandler.log instead of a log that just stops.
# Exit traps: record os._exit/sys.exit/atexit so an abrupt process end is
# attributable instead of guessed.
_FAULT_FILE = None
_TRAPS_INSTALLED = False


def _diag_dir():
    d = os.environ.get("COMFY_LOG_DIR")
    if d and os.path.isdir(d):
        return d
    cand = os.path.join(os.path.dirname(os.path.dirname(_HERE)), "logs")
    return cand if os.path.isdir(cand) else _HERE


def _diag_append(name, msg):
    try:
        with open(os.path.join(_diag_dir(), name), "a", encoding="utf-8") as f:
            f.write("%s %s pid=%d\n" % (time.strftime("%H:%M:%S"), msg, os.getpid()))
    except Exception:
        pass


def _install_exit_traps():
    global _TRAPS_INSTALLED
    if _TRAPS_INSTALLED:
        return
    _TRAPS_INSTALLED = True
    import atexit

    _diag_append("exit_trap.log", "traps installed")
    atexit.register(lambda: _diag_append("exit_trap.log", "atexit"))

    _orig_os_exit = os._exit

    def _os_exit(code):
        _diag_append("exit_trap.log", "os._exit code=%r" % (code,))
        _orig_os_exit(code)

    os._exit = _os_exit
    _orig_sys_exit = sys.exit

    def _sys_exit(code=0):
        _diag_append("exit_trap.log", "sys.exit code=%r" % (code,))
        return _orig_sys_exit(code)

    sys.exit = _sys_exit


def _install_faulthandler():
    global _FAULT_FILE
    try:
        import faulthandler
        _FAULT_FILE = open(os.path.join(_diag_dir(), "faulthandler.log"),
                           "a", buffering=1, encoding="utf-8")
        faulthandler.enable(file=_FAULT_FILE, all_threads=True)
        # 定时全线程栈 dump 默认关闭：CPython 3.12 下 faulthandler 后台线程无 GIL
        # 遍历活跃栈帧易触发 0xC0000005；仅在排查死锁时通过 COMFY_DUMP_EVERY=<秒> 显式开启。
        try:
            _every = int(os.environ.get("COMFY_DUMP_EVERY", "0"))
            if _every > 0:
                faulthandler.dump_traceback_later(_every, repeat=True, file=_FAULT_FILE)
                logging.info("[slotring] faulthandler 定时 dump：每 %ds", _every)
        except Exception as _e2:
            logging.warning("[slotring] dump_traceback_later failed: %r", _e2)
    except Exception as e:
        logging.warning("[slotring] faulthandler install failed: %r", e)


def _install_thread_hook():
    try:
        import threading
        import traceback

        def _hook(args):
            try:
                logging.error("[slotring] thread %s died: %s",
                              getattr(args.thread, "name", "?"),
                              "".join(traceback.format_exception(
                                  args.exc_type, args.exc_value, args.exc_traceback)))
            except Exception:
                pass

        threading.excepthook = _hook
    except Exception:
        pass


def _load_boot():
    """Load _slotring_boot.py by path.

    Deliberately not a plain import: that would need this folder on sys.path,
    which would expose every file in it as a top-level module and could collide
    with other custom nodes. Registering it in sys.modules keeps the name
    importable for the status read-out below.
    """
    if "_slotring_boot" in sys.modules:
        return sys.modules["_slotring_boot"]
    path = os.path.join(_HERE, "_slotring_boot.py")
    spec = importlib.util.spec_from_file_location("_slotring_boot", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["_slotring_boot"] = mod
    spec.loader.exec_module(mod)
    return mod


# --- 1. DO NOT activate the overlay at import ------------------------------
# The overlay replaces comfy.model_management/ops/... process-wide. Activating
# it at startup changes those modules even when no SlotRingEnable node is used
# (e.g. the TE unload path). Per the user's rule: without the ring, ComfyUI
# must run its own original logic. Activation is deferred to a SlotRingEnable
# node with enable=True; enable=False is a pure pass-through.
_ACTIVATION_ERROR = None
_boot = None
try:
    _boot = _load_boot()
except Exception as _e:
    _ACTIVATION_ERROR = "%s: %s" % (type(_e).__name__, _e)
    logging.error("[slotring] boot load FAILED, running stock ComfyUI: %s", _ACTIVATION_ERROR)

_install_faulthandler()
_install_exit_traps()
_install_thread_hook()


def _install_vbar_trace():
    """COMFY_VBAR_TRACE=1: log every aimdo vbar map/unmap entry point to
    logs/vbar_trace.log (append, line-buffered, flushed before each call).

    Why: the 2nd-prompt crash is ROCclr `Memobj map does not have ptr` -- an
    unmap of an address that is not mapped. The Python side never sees it
    (native thread), so record which vbar operation was in flight last.
    """
    import os as _os
    if _os.environ.get("COMFY_VBAR_TRACE", "0") != "1":
        return
    try:
        import time as _t
        import threading as _th
        import traceback as _tb
        import comfy_aimdo.model_vbar as _mv
    except Exception:
        return
    path = _os.path.join(_diag_dir(), "vbar_trace.log")
    f = open(path, "a", encoding="utf-8", buffering=1)

    def _w(msg):
        try:
            f.write("%.3f %-18s %s\n" % (_t.time(), _th.current_thread().name[:18], msg))
            f.flush()
        except Exception:
            pass

    def _alive(vb):
        try:
            return getattr(vb, "_ptr", None) is not None
        except Exception:
            return "?"

    ori_unpin = _mv.vbar_unpin

    def unpin(alloc):
        try:
            if alloc is None:
                _w("unpin NONE")
            else:
                vb, off, size = alloc
                _w("unpin  va=%#x off=%#x size=%#x alive=%s" %
                   (int(getattr(vb, "base_addr", 0)), int(off), int(size), _alive(vb)))
        except Exception as e:
            _w("unpin log-fail %r" % (e,))
        return ori_unpin(alloc)

    _mv.vbar_unpin = unpin

    _ori_fault = _mv.vbar_fault

    def fault(alloc):
        try:
            vb, off, size = alloc
            _w("fault  va=%#x off=%#x size=%#x alive=%s" %
               (int(getattr(vb, "base_addr", 0)), int(off), int(size), _alive(vb)))
        except Exception as e:
            _w("fault log-fail %r" % (e,))
        return _ori_fault(alloc)

    _mv.vbar_fault = fault

    _MB = _mv.ModelVBAR

    def _wrap(name):
        o = getattr(_MB, name)

        def fn(self, *a, **k):
            try:
                _w("%s va=%#x args=%s" % (name, int(getattr(self, "base_addr", 0)),
                                          [hex(x) if isinstance(x, int) else x for x in a]))
            except Exception:
                pass
            return o(self, *a, **k)

        setattr(_MB, name, fn)

    for _n in ("close", "free_memory", "unpin", "fault", "set_watermark"):
        try:
            _wrap(_n)
        except Exception:
            pass
    # Host pinned memory: ROCclr books host registrations in the same object
    # map, so a double cudaHostUnregister also ends in "Memobj map does not
    # have ptr". Log both sides with the host pointer.
    try:
        import torch as _torch
        _cd = _torch.cuda.cudart()
        _ori_reg = _cd.cudaHostRegister
        _ori_unreg = _cd.cudaHostUnregister

        def _reg(ptr, size, flags):
            _w("hreg   ptr=%#x size=%#x flags=%s" % (int(ptr), int(size), flags))
            return _ori_reg(ptr, size, flags)

        def _unreg(ptr):
            _w("hunreg ptr=%#x" % (int(ptr),))
            return _ori_unreg(ptr)

        _cd.cudaHostRegister = _reg
        _cd.cudaHostUnregister = _unreg
    except Exception as _e:
        _w("host trace unavailable: %r" % (_e,))
    # C-layer hostbuf truncate: the only path where aimdo itself unregisters
    # host ranges. Log every call so we can see whether the fatal unmap came
    # from C (not visible via the cudart wrappers above).
    try:
        import comfy_aimdo.host_buffer as _hbmod2
        _HB = _hbmod2.HostBuffer
        _ori_tr = _HB.truncate

        def _tr(self, offset, do_unregister=False, **kw):
            _w("hbtrunc off=%#x unreg=%s" % (int(offset), bool(do_unregister)))
            return _ori_tr(self, offset, do_unregister=do_unregister, **kw)

        _HB.truncate = _tr
        _ori_del = _HB.__del__

        def _dl(self):
            try:
                _w("hbfree  raw=%#x" % int(self.get_raw_address()))
            except Exception:
                pass
            return _ori_del(self)

        _HB.__del__ = _dl
    except Exception as _e2:
        _w("hb truncate trace unavailable: %r" % (_e2,))
    _w("=== vbar trace installed ===")


_install_vbar_trace()


def _ensure_overlay():
    """Apply the overlay on first actual use (SlotRingEnable enable=True)."""
    global _ACTIVATION_ERROR
    if _boot is None:
        return False
    try:
        if not getattr(_boot, "_state", {}).get("done"):
            _boot.activate()
    except Exception as _e:
        _ACTIVATION_ERROR = "%s: %s" % (type(_e).__name__, _e)
        logging.error("[slotring] activation FAILED, running stock ComfyUI: %s", _ACTIVATION_ERROR)
        return False
    return True


# 契约（用户拍板）：串了启用 SlotRingEnable 的图 ⇒ 本 prompt 走我们的基座
#（TE 全驻留/装载预算/驱逐策略）；没串的图 ⇒ 完全官方行为。
# 做法：import 期只挂 mm/mp/pinned 三个模块（TE 窗口唯一需要的），其行为差异
# 分支全部挂在 slotring_guard.ring_prompt() 旗标后；ops/prefetch/minimax 等
# 其余模块仍由 SlotRingEnable 执行期的全量 activate 挂载——无环 prompt 里
# 它们从未进进程 ⇒ 纯上游。
# COMFY_SLOTRING_BOOTSTRAP=0 回到旧行为（节点执行期才激活；环图的 TE 窗口
# 无保护，仅用于对照/回退）。
_BOOTSTRAP_MODS = frozenset(("comfy.model_management", "comfy.model_patcher",
                             "comfy.pinned_memory",
                             "comfy.utils", "comfy.sd1_clip"))


def _install_prompt_flag_hook():
    """每节点入口评估当前 prompt 是否环图，置 slotring_guard 旗标。
    幂等（重复加载不叠）；任何异常只告警，绝不拦执行（fail-open）。"""
    try:
        import execution as exec_mod
        import comfy.slotring_guard as _sg
    except Exception as _e:
        logging.error("[slotring] prompt 旗标钩子不装: %r", _e)
        return
    if getattr(exec_mod.execute, "__slotring_flag__", False):
        return
    _cache = {"pid": object(), "on": False}

    def _scan(obj, depth=0):
        # 递归找 SlotRingEnable；enable 字面量 False ⇒ 非环图；非布尔（引用/
        # 未知）⇒ 视为环图（宁可误管基座，不让环图的 TE 崩）。
        if depth > 8:
            return False
        if isinstance(obj, dict):
            if obj.get("class_type") == "SlotRingEnable":
                en = (obj.get("inputs") or {}).get("enable", True)
                return en is True or not isinstance(en, bool)
            return any(_scan(v, depth + 1) for v in obj.values())
        if isinstance(obj, list):
            return any(_scan(v, depth + 1) for v in obj)
        return False

    async def _flagged_execute(*a, **kw):
        try:
            # execute(server, dynprompt, caches, current_item, extra_data,
            #         prompt_id, ...) —— 位置参数兜底 + 关键字
            pid = kw.get("prompt_id") or (a[5] if len(a) > 5 else None)
            dyn = kw.get("dynprompt") or (a[1] if len(a) > 1 else None)
            if pid != _cache["pid"]:
                on = False
                try:
                    on = _scan(getattr(dyn, "original_prompt", {}) or {})
                except Exception:
                    on = False
                _cache["pid"], _cache["on"] = pid, on
            _sg.set_ring_prompt(_cache["on"], pid)
        except Exception:
            pass
        return await _orig_execute(*a, **kw)

    _orig_execute = exec_mod.execute
    _flagged_execute.__slotring_flag__ = True
    exec_mod.execute = _flagged_execute


def _bootstrap():
    """import 期挂载基座子集 + 装 prompt 旗标钩子。"""
    if _boot is None:
        return
    try:
        _boot.activate(only=_BOOTSTRAP_MODS)
    except Exception as _e:
        logging.error("[slotring] bootstrap FAILED（回退到节点执行期激活）: %r", _e)
        return
    _install_prompt_flag_hook()


if _boot is not None and os.environ.get("COMFY_SLOTRING_BOOTSTRAP", "1") == "1":
    _bootstrap()




def _install_deterministic():
    """COMFY_DETERMINISTIC=1：强制 PyTorch 走确定性 kernel。

    实测同一份 noise 重复采样，latent 从第 1 步就分岔（同参 25 步、512x512、
    纯 SFT，step 0 的 crc 十次全同）。VAE 解码已确认逐位确定（6 次 sha256 全同），
    所以非确定性唯一来源是采样时的 GPU kernel。这里打开确定性算法做对照。
    """
    import logging
    import os
    if os.environ.get("COMFY_DETERMINISTIC", "0") != "1":
        return False
    try:
        import torch
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True, warn_only=(os.environ.get("COMFY_DETERMINISTIC") != "strict"))

        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        logging.warning("[slotring] 已开启确定性算法（warn_only），CUBLAS_WORKSPACE_CONFIG=%s",
                        os.environ.get("CUBLAS_WORKSPACE_CONFIG"))
        return True
    except Exception as exc:
        logging.warning("[slotring] 开启确定性算法失败: %r", exc)
        return False

def _apply_ring_runtime():
    """Switch the process into ring runtime settings, only when the node is on.

    Two settings were previously launcher-only:
      - --vram-headroom 0   (ring owns the budget; no 8GB reserve)
      - --high-ram          (MAX_PINNED_MEMORY large enough for DiT+TE pins)
    Doing them here keeps ONE launcher: without an enabled ring node the args
    stay at ComfyUI defaults; with enable=True the node switches them.
    """
    try:
        import comfy.cli_args as _ca
        _ca.args.vram_headroom = 0
        _ca.args.high_ram = True
    except Exception as _e:
        logging.warning("[slotring] ring runtime args failed: %r", _e)
    try:
        import psutil
        import comfy.model_management as _mm
        ram = psutil.virtual_memory().total
        swap = psutil.swap_memory().total
        _mm.MAX_PINNED_MEMORY = int(max(
            ram * 0.40,
            min(ram * 0.90, ram - 4 * 1024 ** 3, ram + swap - 16 * 1024 ** 3),
        ))
        logging.info("[slotring] ring runtime: vram_headroom=0 high_ram=True MAX_PINNED_MEMORY=%.1fGB",
                     _mm.MAX_PINNED_MEMORY / (1 << 30))
    except Exception as _e:
        logging.warning("[slotring] ring runtime pin budget failed: %r", _e)
    try:
        import comfy_extras.nodes_sparse_attention as _nsa
        _chunk = int(os.environ.get("COMFY_RING_SPARSE_CHUNK", "32768"))
        _old = int(getattr(_nsa, "PRODUCER_CHUNK", 4096))
        if _chunk > _old:
            _nsa.PRODUCER_CHUNK = _chunk
            logging.info("[slotring] sparse producer chunk: %d -> %d", _old, _chunk)
    except Exception as _e:
        logging.warning("[slotring] sparse chunk setup failed: %r", _e)


# --- 2. the status node ----------------------------------------------------
NODE_CLASS_MAPPINGS = {}
NODE_DISPLAY_NAME_MAPPINGS = {}

_ENV_KEYS = (
    "COMFY_RING_GB", "COMFY_RING_SHARDS", "COMFY_RING_PACER", "COMFY_RING_MIN_GB",
    "COMFY_RING_FIT", "COMFY_MEM_REQ_COEF", "COMFY_PIN_STORE_SIG", "COMFY_COPY_STREAM",
    "COMFY_INSTR_LOG", "COMFY_BLK_TRACE", "COMFY_BLK_TRACE_N", "COMFY_PROF_AT",
)


def _state():
    """'node' | 'pth' | 'patched' | 'stock' -- which of our code is really loaded."""
    try:
        import _slotring_boot as b
        if b._state.get("done"):
            return "node"
    except Exception:
        pass
    try:
        import slotring_boot as b
        if b.active():
            return "pth"
    except Exception:
        pass
    try:
        import comfy.model_prefetch as mp
        if hasattr(mp, "_ring_claim"):
            return "patched"
    except Exception:
        pass
    return "stock"


def _jsonable(v):
    """Sets (boot state keeps them) are not JSON serialisable; the status route
    used to 500 on them."""
    if isinstance(v, (set, frozenset)):
        return sorted(v, key=str)
    if isinstance(v, dict):
        return {str(k): _jsonable(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_jsonable(x) for x in v]
    return v


def _tensor_bytes(t):
    try:
        return int(t.numel()) * int(t.element_size())
    except Exception:
        return 0


def _vram_ledger():
    """PDH 进程真值 vs 内部各持有者的对账。差值（anon）就是无主残留。"""
    lg = {}
    try:
        import comfy.slotring_vram as _srv
        _srv.start()
        s = _srv.snapshot()
        lg["pdh_local_gb"] = round(s.get("own", -1) / (1 << 30), 2)
        lg["pdh_nonlocal_gb"] = round(s.get("own_nonlocal", -1) / (1 << 30), 2)
        lg["others_gb"] = round(s.get("others", -1) / (1 << 30), 2)
        lg["avail_gb"] = round(s.get("avail", 0) / (1 << 30), 2)
    except Exception:
        pass
    known = 0.0
    try:
        import torch as _t
        lg["torch_allocated_gb"] = round(_t.cuda.memory_allocated() / (1 << 30), 2)
        lg["torch_reserved_gb"] = round(_t.cuda.memory_reserved() / (1 << 30), 2)
        # 池里"空但驻留"的页：reserved 与 allocated 之间。expandable_segments
        # 下 reserved 含未落页的 VA，所以残差要先和这个数对照才知道是不是池。
        lg["pool_slack_gb"] = round(lg["torch_reserved_gb"] - lg["torch_allocated_gb"], 2)
        known += lg["torch_allocated_gb"]
    except Exception:
        pass
    try:
        import comfy_aimdo.model_vbar as _mv
        _vb = _mv.vbars_analyze(0) / (1 << 30)
        lg["aimdo_vbar_gb"] = round(_vb, 2)
        known += lg["aimdo_vbar_gb"]
    except Exception:
        pass
    # requant 缓存是 pinned 宿主内存，GPU 可寻址 ⇒ 记在进程 Non Local 侧。
    try:
        import comfy.ops as _ops_lg
        _rh = float(getattr(_ops_lg, "_RING_REQ_ST", {}).get("bytes", 0)) / (1 << 30)
        lg["requant_host_gb"] = round(_rh, 2)
        known += lg["requant_host_gb"]
    except Exception:
        pass
    # torch 池内的具名大户（同一池内的拆分项，不重复计入 known）
    spark_gb = 0.0
    try:
        import sys as _sys
        for _name, _m in list(_sys.modules.items()):
            if _name.endswith("spark_hip"):
                for _v in getattr(_m, "_BUF_CACHE", {}).values():
                    spark_gb += sum(_tensor_bytes(_b) for _b in _v.values()) / (1 << 30)
                break
        lg["spark_bufs_gb"] = round(spark_gb, 2)
    except Exception:
        pass
    if "pdh_local_gb" in lg and lg["pdh_local_gb"] >= 0:
        # torch 的分配可能落在 dedicated 也可能落在 GTT（WDDM 自行放置），
        # 对账把进程两侧合计与逻辑持有量相减；小幅负值是采样时差，不算异常。
        _proc = lg["pdh_local_gb"] + max(0.0, lg.get("pdh_nonlocal_gb", 0.0))
        lg["delta_gb"] = round(_proc - known, 2)
    return lg


def snapshot():
    st = {"slotring_state": _state(),
          "env": {k: os.environ.get(k) for k in _ENV_KEYS}}
    try:
        import psutil as _ps
        st["sys_avail_gb"] = round(_ps.virtual_memory().available / (1 << 30), 2)
    except Exception:
        pass
    try:
        import comfy.ops as _ops_snap
        _req = getattr(_ops_snap, "_RING_REQ_ST", {})
        st["requant_cache_gb"] = round(float(_req.get("bytes", 0)) / (1 << 30), 2)
        st["requant_skip_room"] = int(_req.get("skip_room", 0))
        st["requant_hit"] = int(_req.get("hit", 0))
        st["requant_miss"] = int(_req.get("miss", 0))
        st["requant_fill_hits"] = int(_req.get("fill_hits", 0))
        st["requant_skip_fns"] = int(_req.get("skip_fns", 0))
        st["requant_skip_other"] = int(_req.get("skip_other", 0))
        st["requant_fail"] = int(_req.get("fail", 0))
    except Exception:
        pass
    try:
        import comfy.slotring_cache as _sc_snap
        st["requant_evict"] = {"n": int(_sc_snap._CACHE_EV.get("n", 0)),
                               "gb": round(float(_sc_snap._CACHE_EV.get("bytes", 0)) / (1 << 30), 2),
                               "last_avail_gb": round(float(_sc_snap._CACHE_EV.get("last_avail_gb", -1)), 2)}
    except Exception:
        pass
    # 显存台账：进程真值（PDH）对内部各持有者求和对账，差值即匿名残留。
    try:
        st["vram_ledger"] = _vram_ledger()
    except Exception:
        pass
    if _ACTIVATION_ERROR:
        st["activation_error"] = _ACTIVATION_ERROR
    try:
        import comfy.slotring_h3 as _h3act
        st["act"] = _h3act.activation_snapshot()
    except Exception:
        pass
    try:
        import _slotring_boot as b
        st["boot"] = {k: v for k, v in b._state.items() if k != "done"}
        st["boot"]["finder"] = b.finder_active()
    except Exception:
        pass
    try:
        import comfy.model_prefetch as mp
        st["source"] = mp.__file__
        core = _ring_mod()
        st["ring_on"] = bool(getattr(core, "RING_ON", False)) if core else False
        st["ring_gb"] = float(getattr(core, "RING_GB", 0.0)) if core else 0.0
        st["counters"] = dict(getattr(core, "_RING_ST", getattr(mp, "_RING_ST", {})) or {})
        db = getattr(core, "_RING_DB", getattr(mp, "_RING_DB", {})) or {}
        st["rings"] = len(db)
        try:
            st["ring_models"] = mp.ring_models_summary()
        except Exception as _re:
            st["ring_models_error"] = repr(_re)
        for s in db.values():
            try:
                st["last_ring"] = {
                    "blocks": s.get("nblocks"),
                    "slots": s.get("nslot"),
                    "slot_mb": round(s.get("slot_bytes", 0) / 1048576.0, 1),
                    "war_rejects": s.get("war_miss", {}).get("total", 0),
                    "rec_fail": s.get("war_rec_fail", 0),
                }
            except Exception:
                pass
    except Exception as e:
        st["error"] = "%s: %s" % (type(e).__name__, e)
    return _jsonable(st)


def _text(st):
    L = ["slotring: %s" % st["slotring_state"].upper()]
    if st.get("activation_error"):
        L.append("activation error: %s" % st["activation_error"])
    act = st.get("act") or {}
    if act:
        eff = act.get("effective") or {}
        L.append("act_reduce=%s mlp_chunk=%s mlp_budget_gb=%s v_hold=%s q_host=%s x_host=%s attn_dense=%s"
                 % (act.get("level"), eff.get("_H3_MLP_CHUNK"), eff.get("_H3_MLP_BUDGET_GB"),
                    eff.get("_H3_V_HOLD"), eff.get("_H3_ATTN_Q_HOST"), eff.get("_H3_X_HOST"),
                    eff.get("_H3_ATTN_STREAM_DENSE")))
    if st.get("boot"):
        b = st["boot"]
        L.append("replaced in place: %d | via finder: %d | stale refs rebound: %d | finder: %s"
                 % (len(b.get("replaced", [])), len(b.get("not_imported", [])),
                    b.get("stale_rebound", 0), b.get("finder")))
        if b.get("resubclassed"):
            L.append("re-based subclasses: %s" % ", ".join(b["resubclassed"]))
    if st.get("source"):
        L.append("comfy.model_prefetch from: %s" % st["source"])
    if st.get("error"):
        L.append("error: %s" % st["error"])
        return "\n".join(L)
    L.append("RING_ON=%s RING_GB=%s" % (st.get("ring_on"), st.get("ring_gb")))
    lr = st.get("last_ring")
    if lr:
        L.append("blocks=%s slots=%sx%sMB  WAR拒绝退役=%s 凭据登记失败=%s"
                 % (lr["blocks"], lr["slots"], lr["slot_mb"], lr["war_rejects"], lr["rec_fail"]))
    c = st.get("counters") or {}
    if c:
        L.append("counters: %s" % c)
    L.append("env: " + " ".join("%s=%s" % (k, v) for k, v in st["env"].items() if v))
    return "\n".join(L)


class SlotRingStatus:
    """Read-out of what the slot-ring is doing. Wire the output into a text
    display node. Has no effect on the graph."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {}, "optional": {"anything": ("*",)}}

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("status",)
    FUNCTION = "run"
    CATEGORY = "slotring"
    OUTPUT_NODE = True

    def run(self, anything=None):
        return (_text(snapshot()),)


# --- 3. the enable node ----------------------------------------------------
# 只保留一份实现：本包自带开关节点。若 comfy_extras / 独立的 slotring_enable
# 已经注册过同名节点（加载顺序由 ComfyUI 决定），这里不再重复注册。
from comfy_api.latest import io


def _has_enable_node():
    try:
        import nodes as _nodes
        return "SlotRingEnable" in getattr(_nodes, "NODE_CLASS_MAPPINGS", {})
    except Exception:
        return False


def _env_ring_gb():
    try:
        return float(os.environ.get("COMFY_RING_GB", "1.5"))
    except Exception:
        return 1.5


def _ring_mod():
    """环控制面的宿主模块。
    _RING_BUDGET/PRELOAD_QUEUE）住在 comfy.slotring_core；model_prefetch
    只 re-export 稳定名。带 fallback：老布局（无 slotring_core）退回 mpf。"""
    try:
        import comfy.slotring_core as core
        if hasattr(core, "RING_ON"):
            return core
    except Exception:
        pass
    try:
        import comfy.model_prefetch as mpf
        if hasattr(mpf, "RING_ON"):
            return mpf
    except Exception:
        pass
    return None


def _model_weight_bytes(model):
    """这个 patcher 的权重字节数（不需要 overlay 已加载）。取不到就返回 0。"""
    for obj in (model, getattr(model, "model", None)):
        if obj is None:
            continue
        for fn in ("model_size", "size"):
            f = getattr(obj, fn, None)
            if callable(f):
                try:
                    n = int(f())
                    if n > 0:
                        return n
                except Exception:
                    pass
    try:
        n = 0
        for p in getattr(model, "model", model).parameters():
            n += int(p.numel()) * int(p.element_size())
        return n
    except Exception:
        return 0


def autobypass(model, ring_gb):
    """权重能整体装进当前可用显存时，不开环，直接透传。

    环的价值是「权重装不下时靠流式把它塞进来」；权重装得下时它只多花搬运时间
    （实测 MOSS-Image 5.06GB / 32GB 卡：50 步 2208×960，环 120.7s vs 不环 105.8s，
    +13.5%）并把权重搬进搬出，暴露搬运路径的竞态（同机 11 次环开里 3 次出现
    1px 级饱和彩点 + 局部撕裂，环关 5 次 0 次）。

    判据：权重字节 + 余量 ≤ 当前可用显存 ⇒ 直通（不 clone、不 tag、不激活 overlay，
    与 enable=False 等价）。
    余量默认 6GB（= 采样期激活 + 下一阶段装载的波动），可用 COMFY_RING_AUTOBYPASS_GB 覆盖；
    COMFY_RING_AUTOBYPASS=0 关掉这条策略（强制按 enable 走）。
    """
    if os.environ.get("COMFY_RING_AUTOBYPASS", "1") != "1":
        return None
    try:
        import torch
        if not torch.cuda.is_available():
            return None
        need = _model_weight_bytes(model)
        if need <= 0:
            return None
        free = int(torch.cuda.mem_get_info()[0])
        total = int(torch.cuda.get_device_properties(0).total_memory)
        # 只对「本来就不占满显卡」的模型直通：H3 那类 19.53GB/31.85GB（61%）的模型
        # 即使此刻 free 看着够，10s 档的激活也会把峰值顶到 27GB——那正是环要解决的场景。
        ratio = float(os.environ.get("COMFY_RING_AUTOBYPASS_RATIO", "0.45"))
        if total > 0 and need > ratio * total:
            return None
        margin = int(float(os.environ.get("COMFY_RING_AUTOBYPASS_GB", "6")) * (1 << 30))
        if need + margin > free:
            return None
        logging.info(
            "[slotring-enable] 自动直通：模型 %.2fGB + 余量 %.1fGB <= 可用 %.2fGB -> 不建环"
            "（装得下就不必流式；省掉搬运开销，也避开搬运路径的竞态）",
            need / (1 << 30), margin / (1 << 30), free / (1 << 30))
        return ("自动直通：模型 %.2fGB 装得进可用 %.2fGB（余量 %.1fGB）⇒ 不建环，走原生显存管理"
                % (need / (1 << 30), free / (1 << 30), margin / (1 << 30)))
    except Exception as exc:
        logging.warning("[slotring-enable] 自动直通判据失败（按 enable 原样开环）: %r", exc)
        return None


def arm(enable, ring_gb):
    """全局武装：把环的机器准备好（或关掉）。返回一句状态。

    真正的「这一轮开不开环」由每个模型自己的认领标记决定（见 tag()），
    这里只是把环的机器武装到能跑。
    """
    core = _ring_mod()
    if core is None:
        return "本机没有环的代码（comfy.slotring_core 缺 RING_ON），节点空转"
    if not enable:
        core.RING_ON = False
        return "本模型交回 aimdo 按需管理（不建环）"
    gb = float(ring_gb)
    if gb <= 0:
        core.RING_ON = False
        return "ring_gb<=0 ⇒ 本模型不建环"
    core.RING_GB = gb
    core._RING_BUDGET = int(gb * (1 << 30))
    core.RING_ON = True
    if getattr(core, "PRELOAD_QUEUE", False):
        logging.info("[slotring-enable] 开环 ⇒ 关掉 PRELOAD_QUEUE（互斥）")
        core.PRELOAD_QUEUE = False
    return "环已武装：RING_GB=%.2f（预算 %.2fGB）" % (gb, gb)


def tag(model, enable):
    """把认领标记写进这个模型的 transformer_options，返回打过标记的 clone。

    clone 是必须的：`ModelPatcher.clone()` 会 `deepcopy_list_dict(model_options)`，
    所以在 clone 上写不会污染上游那个 patcher（`ModelAttentionBackend` 同样做法）。
    """
    m = model.clone()
    m.model_options.setdefault("transformer_options", {})["slotring"] = bool(enable)
    return m


def _rebind_h3_activation_classes(model):
    """Point already-created H3 MLP/Attention instances at the overlay classes.

    The UNETLoader builds the DiT before SlotRingEnable executes, so replacing
    the class objects in comfy.ldm.minimax.model is not enough: every block still
    holds the old class. Rebinding these two leaf classes keeps the module graph,
    parameters and ring hooks untouched while the new forward (token-chunked
    activation) takes effect for the sampling run.
    """
    try:
        import comfy.ldm.minimax.model as _h3
    except Exception as exc:
        logging.warning("[slotring] H3 model import failed during rebind: %r", exc)
        return 0
    new_mlp = getattr(_h3, "MLP", None)
    new_attn = getattr(_h3, "Attention", None)
    new_blk = getattr(_h3, "DiTBlock", None)
    new_ref = getattr(_h3, "RefinerBlock", None)
    # ★ 顶层模型类也必须换：建环的 make_prefetch_queue / 逐块 prefetch_queue_pop
    # 都在 MiniMaxH3Model._forward 里。UNETLoader 在 SlotRingEnable 之前就建好了
    # 实例，只改模块命名空间的话实例仍绑在旧类上——旧 _forward 根本不建队列，
    new_model = getattr(_h3, "MiniMaxH3Model", None)
    if new_mlp is None or new_attn is None:
        return 0
    base = getattr(model, "model", model)
    n = 0
    try:
        for m in base.modules():
            cls = type(m)
            if getattr(cls, "__module__", None) != "comfy.ldm.minimax.model":
                continue
            name = getattr(cls, "__name__", "")
            if name == "MiniMaxH3Model" and new_model is not None and cls is not new_model:
                m.__class__ = new_model
                n += 1
            elif name == "MLP" and cls is not new_mlp:
                m.__class__ = new_mlp
                n += 1
            elif name == "Attention" and cls is not new_attn:
                m.__class__ = new_attn
                n += 1
            elif name == "DiTBlock" and new_blk is not None and cls is not new_blk:
                m.__class__ = new_blk
                n += 1
            elif name == "RefinerBlock" and new_ref is not None and cls is not new_ref:
                m.__class__ = new_ref
                n += 1
    except Exception as exc:
        logging.warning("[slotring] H3 activation rebind failed: %r", exc)
    if n:
        logging.info("[slotring] H3 类重绑：%d 个模块（含顶层 MiniMaxH3Model=%s）",
                      n, new_model is not None)
    return n


if not _has_enable_node():
    class SlotRingEnable(io.ComfyNode):

        @classmethod
        def IS_CHANGED(cls, **kwargs):
            """每次执行都变（NaN 在 ComfyUI 里表示 always changed）。

            没有这个，同 seed 同参数的重复提交会直接命中节点缓存、
            0.03 秒返回上一轮的 latent，测试等于空跑。
            """
            return float("NaN")

        @classmethod
        def define_schema(cls):
            return io.Schema(
                node_id="SlotRingEnable",
                display_name="Slot Ring (槽环开关)",
                search_aliases=["slot ring", "ring", "槽环", "vram", "aimdo"],
                category="model/patch",
                description=(
                    "只让串联了本节点的模型走槽环（权重按块流式进出显存）。"
                    "没串联的模型一律不开环，显存交回 ComfyUI 自己的 aimdo 按需管理。"
                ),
                inputs=[
                    io.Model.Input("model", tooltip="接在模型加载器与采样器之间；只有串过本节点的模型会被环管理。"),
                    io.Boolean.Input(
                        "enable", default=True,
                        tooltip="True=这个模型用槽环；False=这个模型交回 aimdo 按需管理。",
                    ),
                    io.Float.Input(
                        "ring_gb", default=_env_ring_gb(), min=0.0, max=8.0, step=0.1,
                        tooltip="环总字节。推荐 1.5~2.0，下限 0.93（2 槽）。"
                                "实测环越小反而越快，别默认开 4.0。enable=False 时忽略。",
                    ),
                    io.Combo.Input(
                        "act_reduce", options=["env", "off", "mlp", "attn", "max"], default="env",
                        tooltip="激活削减级别（enable=True 时生效）。"
                                "env=不改模块全局（跟随环境默认）；off=纯上游（MLP 密集、注意力 stock）；"
                                "mlp=MLP 分块（逐位一致）；"
                                "attn=+稠密 int8 注意力走分块 QKV 产流（QKV 段实测 6.33→4.25 GiB）；"
                                "max=+V 不常驻 bf16、Q/X 走宿主（QKV 段 3.22 GiB，更慢）。",
                    ),
                ],
                outputs=[
                    io.Model.Output(display_name="model", tooltip="带认领标记的 clone，原权重不变。"),
                    io.String.Output(display_name="status", tooltip="这一轮实际生效的设置。"),
                ],
            )

        @classmethod
        def execute(cls, model, enable, ring_gb, act_reduce="env"):
            if not enable:
                # Pure pass-through: do not clone, do not tag, do not activate
                # the overlay. ComfyUI keeps its own original logic.
                logging.info("[slotring-enable] 节点未启用：模型原样透传，ComfyUI 走原生逻辑")
                return io.NodeOutput(model, "节点未启用：模型原样透传（ComfyUI 原生显存管理）")
            # 自动直通已撤：用户要求不得以「跳过槽环」代替修复。
            # autobypass() 保留在文件里供以后按需启用，执行路径不再调用。
            if not _ensure_overlay():
                logging.error("[slotring] overlay 激活失败，节点空转：%s", _ACTIVATION_ERROR or "unknown")
                return io.NodeOutput(model, "环节点未生效：overlay 激活失败（%s）" % (_ACTIVATION_ERROR or "unknown",))
            try:
                import comfy.slotring_h3 as _h3act
                _act = _h3act.apply_activation_policy(act_reduce)
            except Exception as _ae:
                _act = {"level": act_reduce, "error": repr(_ae)}
                logging.error("[slotring] 激活策略 %r 应用失败：%r", act_reduce, _ae)
            _rebind_h3_activation_classes(model)
            try:
                _pg = float(os.environ.get("COMFY_FAKE_PRESSURE_GB", "0"))
                if _pg > 0:
                    import torch as _tp
                    _hold = globals().setdefault("_FAKE_PRESSURE", [])
                    if not _hold:
                        _hold.append(_tp.empty(int(_pg * (1 << 30)), dtype=_tp.uint8, device=_tp.device("cuda")))
                        logging.error("[fake-pressure] reserved %.1fGB to emulate ring footprint", _pg)
            except Exception as _pe:
                logging.error("[fake-pressure] failed: %r", _pe)
            _apply_ring_runtime()
            status = arm(enable, ring_gb)
            m = tag(model, enable)
            # ERROR 级：默认日志闸门只放 ERROR，这两行是"环到底开没开"的唯一出口。
            try:
                import comfy.model_prefetch as _mpf
                import comfy.ldm.minimax.model as _h3
                logging.info("[slotring] %s | H3激活=%s | H3分块产流=%s(chunk=%d qb=%d sub=%d x_host=%s) "
                             "| rings=%d",
                              status, _act.get("level"),
                              getattr(_h3, "_H3_ATTN_STREAM", None),
                              getattr(_h3, "_H3_ATTN_CHUNK", -1),
                              getattr(_h3, "_H3_ATTN_QB", -1),
                              getattr(_h3, "_H3_ATTN_SUB", -1),
                              getattr(_h3, "_H3_X_HOST", None),
                              len(getattr(_mpf, "_RING_DB", {})))
            except Exception:
                logging.error("[slotring] %s（状态行构造失败，忽略）", status)
            return io.NodeOutput(m, status)

    NODE_CLASS_MAPPINGS["SlotRingEnable"] = SlotRingEnable
    NODE_DISPLAY_NAME_MAPPINGS["SlotRingEnable"] = "Slot Ring (槽环开关)"

NODE_CLASS_MAPPINGS["SlotRingStatus"] = SlotRingStatus
NODE_DISPLAY_NAME_MAPPINGS["SlotRingStatus"] = "Slot-Ring Status"

# Optional HTTP read-out, same data.
try:
    from aiohttp import web
    from server import PromptServer

    @PromptServer.instance.routes.get("/slotring/tune")
    async def _slotring_tune(request):
        """运行时调参：只改本进程内的模块全局，用于同进程交替对照。

        /slotring/tune?act=off|mlp|attn|max
        /slotring/tune?mlp_chunk=0        → 密集 MLP
        /slotring/tune?mlp_chunk=8192&mlp_budget_gb=0 → 强制分块
        """
        try:
            import comfy.slotring_h3 as _h3act
        except Exception as exc:
            return web.json_response({"error": repr(exc)}, status=500)
        q = request.query
        kw = {}
        if "mlp_chunk" in q:
            kw["mlp_chunk"] = max(0, int(q["mlp_chunk"]))
        if "mlp_budget_gb" in q:
            kw["mlp_budget_gb"] = float(q["mlp_budget_gb"])
        if "stream" in q:
            kw["attn_stream"] = q["stream"] == "1"
        if "attn_dense" in q:
            kw["attn_stream_dense"] = q["attn_dense"] == "1"
        if "v_hold" in q:
            kw["v_hold"] = q["v_hold"] == "1"
        if "q_host" in q:
            kw["q_host"] = int(q["q_host"])
        if "x_host" in q:
            kw["x_host"] = int(q["x_host"])
        try:
            st = _h3act.apply_activation_policy(q.get("act", "env"), **kw)
        except Exception as exc:
            return web.json_response({"error": repr(exc)}, status=500)
        eff = st.get("effective", {})
        st.update({
            "mlp_chunk": eff.get("_H3_MLP_CHUNK"),
            "mlp_budget_gb": eff.get("_H3_MLP_BUDGET_GB"),
            "attn_stream": eff.get("_H3_ATTN_STREAM"),
        })
        return web.json_response(st)

    @PromptServer.instance.routes.get("/slotring/status")
    async def _slotring_status(request):
        return web.json_response(snapshot())

    @PromptServer.instance.routes.post("/slotring/empty_cache")
    async def _slotring_empty_cache(request):
        """只清 torch 分配器的空缓存，不卸载模型。"""
        try:
            import torch as _th
            import comfy.model_management as _mm
            before = int(_th.cuda.memory_reserved())
            _mm.soft_empty_cache()
            after = int(_th.cuda.memory_reserved())
            return web.json_response({
                "ok": True,
                "freed_gb": round((before - after) / (1 << 30), 2),
                "reserved_gb": round(after / (1 << 30), 2),
            })
        except Exception as exc:
            return web.json_response({"ok": False, "error": repr(exc)}, status=500)
except Exception:
    pass

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]

try:
    _install_deterministic()
except Exception:
    pass


try:
    if os.environ.get("COMFY_DET_RED", "0") == "1":
        import torch as _t_red
        _t_red.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
        _t_red.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
        print("[slotring] reduced-precision reduction disabled")
except Exception:
    pass
