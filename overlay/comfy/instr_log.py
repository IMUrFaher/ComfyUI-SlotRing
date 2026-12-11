"""插桩日志闸门 —— 本项目自加日志的总开关。

上游 ComfyUI 的日志原样放行；我们为了测环 / 搬运 / 预取 / 显存审计插进去的那些
日志默认全部静音，日志里只剩上游那条干净的输出。

    COMFY_INSTR_LOG = off（默认）  丢弃插桩里的 DEBUG/INFO/WARNING
                    = silent      连 ERROR 也丢

**为什么默认保留 ERROR**：`_ring_evict_ready` 的 fail-closed 拒绝退役、
`_ring_pop` 的凭据登记失败都是 ERROR 级 —— 它们是防止槽位 WAR 违规覆写的
关键告警，不能静音。

C 层（aimdo DLL）是另一套，开关是 AIMDO_C_LOG：

    error（默认）  C 层只留 ERROR/CRITICAL
    none          什么都不打
    critical / warning / info / debug / verbose / vverbose / all   按此级别
    auto          不接管，交回 ComfyUI 的 --verbose（上游原样行为）

★ C 层为什么必须「接管」而不是「设一次」：ComfyUI 自己在 main.py:302-317 按
`--verbose` 调一遍 `comfy_aimdo.control.set_log_*`，而那一段在我们的 hook 之后
INFO ⇒ `vbars_analyze` 的逐页 `VBAR …: Resident page N is ABOVE watermark W` 与
`Page N pin_count=P` 照旧刷屏。
`main.py` 在节点形态下覆盖不了（`__main__`），所以这里把 control 的那几个
setter 换成我们自己的 —— 上游调它的，我们说了算。
"""

import logging
import os
import re

# 本项目的插桩标签。全部出现在消息开头，且已逐条核对与上游 ComfyUI 的 *.py
# 零重合（`[BypassHook]` / `[BypassLoRA]` / `[BypassManager]` 是上游的，不在此列）。
TAGS = frozenset((
    "act-peak", "aimdo-lock", "aimdo-lock-final", "attn-trace", "attn-who",
    "audio-dbg", "bf-diag", "blk-budget", "blk-gpu", "blk-timing",
    "blk-timing-db", "blk-trace", "buf-small", "cast-brk", "cast-diag",
    "cast-ph", "cg-brk", "cp-split", "db", "db-iss",
    "db-la", "db-q", "epr-brk", "fault-brk2", "faultdump",
    "full-unload", "fwd-brk", "fwd-hash", "gil-probe", "gpu-blk",
    "gpu-split", "h2d-probe", "hook-brk", "load-budget", "mem-req",
    "oom-cls", "pass-xfer", "pe-ctx", "pe-hygiene", "pe-reg",
    "pin-brk", "pin-detail", "pinchurn", "pool-prefill", "preload",
    "pressure-evict", "prof", "res-brk", "ring", "ring-cost",
    "ring-cpu", "ring-fill", "ring-h2d", "ring-h2d2", "ring-overlap",
    "ring-starve", "ring-state", "ring-wait", "ring-war", "ring-worker",
    "ring-分区", "shard-lag", "sig-clear", "slotring", "tracer", "trim-pop",
    "unload-unused", "vbar-res", "vf-brk", "vhash", "vram-audit",
    "win-rel", "wtrace", "xfer-f2d", "xfer-hb", "zz-hist",
    "ring-cast", "ring-phase", "ring-pin-src", "ring-pin-time",
    "ring-stream", "pin-brk2", "epr-brk2", "slotring-enable",
    "ring-key", "ring-lowvram", "ring-mod", "ring-nokey", "ring-pin-fail",
    "ring-resolve", "unload-ram", "kv-stream", "act-stream", "tiny-tiled",
    "h3-mlp", "ring-requant-cache",
    "blk-prof", "cleanup", "free-sync", "free-vram", "unload-drop",
    "slotring-config", "slotring-guard", "ring-load", "ring-mem",
    "h3-adapt", "h3-attn", "h3-hoist", "h3-mem", "h3-phase", "h3-sage",
    "h3-spark", "h3-xhost", "h3-pack",
    "c-read", "hbf-ph", "cread-tr", "own-guard", "late-refiner",
    "ring-buf", "ring-perf",
))

# 少数插桩没有方括号标签，用前缀认（都在 100% 属于我们的新文件 / 新分支里）。
PREFIXES = (
    "seq-prefetch:",                # comfy/seq_prefetch.py:79
    "seq_prefetch worker failed",   # :44
    "seq_prefetch.wait_all:",       # :101
    "seq prefetch start failed",    # comfy/storage.py:116
    # 无方括号的大写诊断（RING-*）
    "RING-STEP:", "RING-PIN:", "RING-DECISION:", "RING-PIN-CACHE:",
    "Comfy model compiler graph breaks:",
    "load-bulk", "load-fast-read", "TE 全驻留",
)

_MODE = (os.environ.get("COMFY_INSTR_LOG") or "off").strip().lower()
_PASS_ALL = _MODE in ("1", "on", "all", "yes", "true")
_DROP_ALL = _MODE in ("silent", "none", "nothing")

# C 层在我们接管之前还会漏一两条：`control.init()` 在 main.py:85，而本模块到
# main.py:273（`import nodes` → comfy.sd → comfy.model_prefetch）才被 import，
# 所以那条 `aimdo: src/control.c:295:INFO:comfy-aimdo inited for GPU: …` 已经打出来了。
# AIMDO_C_LOG 没被显式设置时，把 `aimdo: ` 开头、低于 ERROR 的记录一并丢掉兜住它。
# 显式设了（比如 =info）就照用户要的来。
_DROP_AIMDO = os.environ.get("AIMDO_C_LOG") is None

# 只认消息开头那一个方括号 —— [vram-audit] 消息体里还有 `[miss 拆解: …]` 之类的
# 中段方括号，锚定开头就不会把它们误当标签。
_TAG = re.compile(r"\[([^\]\s\"']{1,24})\]")


def _is_instr(msg):
    m = _TAG.match(msg)
    if m is not None:
        return m.group(1) in TAGS
    return msg.startswith(PREFIXES)


# 其余插桩（含决策行）全部静音；ERROR 仍全放（fail-closed 预警）。
# 需要看全量时设 COMFY_INSTR_LOG=on。
_ALWAYS_MSG = ("[ring] 开环", "[ring-perf]")


def _is_always(msg):
    return msg.startswith(_ALWAYS_MSG)


class _InstrFilter(logging.Filter):
    def filter(self, record):
        if _PASS_ALL:
            return True
        msg = record.msg
        # f-string 在这里已经是成品字符串；`logging.info("[ring] %s", x)` 的模板
        # 也以标签开头。用 msg 而不是 getMessage()，省掉一次 % 格式化。
        if type(msg) is not str:
            return True
        if _DROP_AIMDO and record.levelno < logging.ERROR and msg.startswith("aimdo: "):
            return False
        if not _is_instr(msg):
            return True
        if _DROP_ALL:
            return False
        # 决策行按原级别打印（INFO/WARNING），不借 ERROR 当扩音器。
        if _is_always(msg):
            return True
        return record.levelno >= logging.ERROR


_FILTER = _InstrFilter()


def _is_ours(f):
    # 按类名判而非 isinstance：避免模块重载后出现两套类对象导致旧过滤器无法移除。
    return type(f).__name__ == "_InstrFilter"


def _rearm(holder):
    """让 holder（logger 或 handler）上只剩我们这一份过滤器。"""
    for f in list(holder.filters):
        if _is_ours(f) and f is not _FILTER:
            holder.removeFilter(f)
    if not any(f is _FILTER for f in holder.filters):
        holder.addFilter(_FILTER)


def install():
    """幂等。挂到 root 及其已有的每个 handler 上，并把 Logger.addHandler 包一层。

    包 addHandler 是为了不依赖 import 顺序：ComfyUI 在 main.py:24 才装配 handler，
    而本模块可能在它之前或之后被 import。后加的 handler 也会自动带上过滤器。
    """
    root = logging.getLogger()
    _rearm(root)
    for h in list(root.handlers):
        _rearm(h)

    cls = logging.Logger
    if not getattr(cls.addHandler, "_instr_wrapped", False):
        orig = cls.addHandler

        def addHandler(self, hdlr, _orig=orig):
            addHandler._instr_rearm(hdlr)
            return _orig(self, hdlr)

        addHandler._instr_wrapped = True
        cls.addHandler = addHandler
    # 重载时把钩子指向最新那份 _rearm（闭包里的 _FILTER 也跟着更新）。
    cls.addHandler._instr_rearm = _rearm


# C 层级别名 -> DLL 导出函数。注意 DLL 的级别号越小越严重（CRITICAL=1 … VVERBOSE=7），
# 且默认值是 0 = ALL，也就是「什么都打」。
_AIMDO_LEVELS = {
    "none": "set_log_level_none",
    "all": "set_log_level_vverbose",
    "critical": "set_log_level_critical",
    "error": "set_log_level_error",
    "warning": "set_log_level_warning",
    "info": "set_log_level_info",
    "debug": "set_log_level_debug",
    "verbose": "set_log_level_verbose",
    "vverbose": "set_log_level_vverbose",
}

# comfy_aimdo.control 里那几个包装的名字（与 DLL 导出名不同：没有 level_ 那一段）。
_PY_SETTERS = (
    "set_log_none", "set_log_critical", "set_log_error", "set_log_warning",
    "set_log_info", "set_log_debug", "set_log_verbose", "set_log_vverbose",
    "set_log_detail",
)


def _wanted_c_fn():
    """AIMDO_C_LOG 想要的 DLL 函数名；`auto`（不接管）返回 None。"""
    name = (os.environ.get("AIMDO_C_LOG") or "error").strip().lower()
    if name == "auto":
        return None
    fn = _AIMDO_LEVELS.get(name)
    if fn is None:
        logging.getLogger(__name__).warning(
            "AIMDO_C_LOG=%r 不认得，按 error 处理（可选：auto / %s）",
            name, " / ".join(sorted(_AIMDO_LEVELS)))
        fn = "set_log_level_error"
    return fn


def apply_c_level():
    """把 aimdo DLL 的日志级别按 AIMDO_C_LOG 设好（默认 error）。lib 没加载就 False。"""
    fn = _wanted_c_fn()
    if fn is None:
        return False
    try:
        import comfy_aimdo.control as _c
    except Exception:
        return False
    lib = getattr(_c, "lib", None)
    if lib is None:
        return False
    try:
        getattr(lib, fn)()
    except Exception:
        return False
    return True


def _take_over_c_level():
    """把 comfy_aimdo.control 的 set_log_* 换成「按 AIMDO_C_LOG 重设」。

    ComfyUI 在 main.py:302-317 按 `--verbose` 自己设一遍（`--verbose INFO` ⇒
    set_log_info ⇒ C 层停在 INFO ⇒ 所有 WARNING 直通）。那一段在我们的 hook 之后，
    只能这样顶回去。`AIMDO_C_LOG=auto` 时不接管，交回上游。

    注意 Python 侧的包装名与 DLL 导出名不同名：control.py 是 `set_log_none` /
    `set_log_debug`，DLL 是 `set_log_level_none` / `set_log_level_debug`。
    """
    if _wanted_c_fn() is None:
        return False
    try:
        import comfy_aimdo.control as _c
    except Exception:
        return False

    def _pinned():
        apply_c_level()

    # control.py 里的包装名（`set_log_detail` 是 0.4.9 协议里的，有就一起换）
    for name in _PY_SETTERS:
        cur = getattr(_c, name, None)
        if cur is None or getattr(cur, "_instr_pinned", False):
            continue
        setattr(_c, name, _pinned)
    _pinned._instr_pinned = True
    return True


# ---- 按模型分流的基础设施（节点只影响串联了槽环节点的模型） ----------------
# 标记写在 ModelPatcher.model_options["transformer_options"]["slotring"]。
# 没有标记的模型/工作流必须走上游实现，节点不得改变其行为。
import contextlib as _contextlib_tag
import threading as _threading_tag

_TAG_TLS = _threading_tag.local()


def is_tagged(patcher):
    """这个 patcher 是否被槽环节点标记过。"""
    try:
        mo = getattr(patcher, "model_options", None)
        if not mo:
            mo = getattr(getattr(patcher, "model", None), "model_options", None)
        return bool(((mo or {}).get("transformer_options") or {}).get("slotring", False))
    except Exception:
        return False


@_contextlib_tag.contextmanager
def tagged_scope(flag):
    prev = getattr(_TAG_TLS, "tagged", False)
    _TAG_TLS.tagged = prev or bool(flag)
    try:
        yield
    finally:
        _TAG_TLS.tagged = prev


def tagged_active():
    return getattr(_TAG_TLS, "tagged", False)


@_contextlib_tag.contextmanager
def ring_scope(flag=True):
    prev = getattr(_TAG_TLS, "ring", False)
    _TAG_TLS.ring = bool(flag)
    try:
        yield
    finally:
        _TAG_TLS.ring = prev


def ring_active():
    return getattr(_TAG_TLS, "ring", False)


install()
apply_c_level()
_take_over_c_level()
