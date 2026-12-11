# -*- coding: utf-8 -*-
"""slotring_config —— 环境变量单点读取。

规矩：
- 调用点写 `slotring_config.env("COMFY_XXX", 默认值)`，默认值留在调用点
  （自文档、零漂移）；本模块只做缓存 + 类型助手 + 已知名登记。
- `KNOWN` 表由 tools/upstream_diff.py 的产物机械生成（90 个，跨文件默认值
  零冲突），用于 /slotring/status 展示与拼写检查——读一个不在表里的名字
  会在日志里留一条 WARNING（只一次）。
- 环境变量在进程内视为常量：读一次即缓存（与现状语义一致——所有调用点都
  假定运行期不变）。
"""
import logging
import os

_MISS = object()
_CACHE = {}


def env(name, default=None):
    """os.environ.get 的缓存版，语义逐字一致（返回 str 或 default）。"""
    v = _CACHE.get(name, _MISS)
    if v is _MISS:
        v = os.environ.get(name)
        _CACHE[name] = v
        if name not in KNOWN:
            logging.warning("[slotring-config] 未登记的环境变量 %s（默认 %r）——"
                            "请把它加进 slotring_config.KNOWN", name, default)
    return default if v is None else v


def flag(name, default="0"):
    """`env(name, default) == "1"` 的布尔版（现状调用点的惯用式）。"""
    return env(name, default) == "1"


def gb(name, default_gb):
    """GB 浮点 → 字节：int(float(env(...)) * (1 << 30))。"""
    return int(float(env(name, str(default_gb))) * (1 << 30))


def snapshot():
    """当前生效值（含默认回填），供 /slotring/status 与阶段文档引用。"""
    out = {}
    for k in sorted(KNOWN):
        v = _CACHE.get(k, _MISS)
        out[k] = KNOWN[k] if v in (None, _MISS) else v
    return out


KNOWN = {
    'AIMDO_C_LOG': '?',
    'COMFY_BATCH_FAULT': '"1"',
    'COMFY_BLK_TRACE': '"0"',
    'COMFY_BLK_TRACE_N': '"10"',
    'COMFY_CAST_CACHE': '"0"',
    'COMFY_CAST_DIAG': '"0"',
    'COMFY_CAST_SLOTS': '"0"',
    'COMFY_CREAD_TRACE': '"0"',
    'COMFY_DB': '"0"',
    'COMFY_DEFER_UNCAST_UNPIN': '"1"',
    'COMFY_FREE_SYNC': '"0"',
    'COMFY_FAST_LOAD': '"1"',
    'COMFY_FAST_LOAD_CHUNK_MB': '"64"',
    'COMFY_FAST_LOAD_MAX_GB': '"8"',
    'COMFY_FAST_READ': '"1"',
    'COMFY_FAST_READ_THREADS': '"8"',
    'COMFY_GIL_PROBE': '"0"',
    'COMFY_H3_ATTN_CHUNK': '"8192"',
    'COMFY_H3_ATTN_DEBUG': '"1"',
    'COMFY_H3_ATTN_QB': '"16384"',
    'COMFY_H3_ATTN_Q_HOST': '"0"',
    'COMFY_H3_ATTN_STREAM': '"1"',
    'COMFY_H3_ATTN_STREAM_DENSE': '"0"',
    'COMFY_H3_ATTN_SUB': '"2048"',
    'COMFY_H3_EMPTY_CACHE': '"0"',
    'COMFY_H3_EMPTY_EVERY': '"0"',
    'COMFY_H3_GC_FREE_GB': '"6"',
    'COMFY_H3_MLP_BUDGET_GB': '"1.5"',
    'COMFY_H3_MLP_CHUNK': '"8192"',
    'COMFY_H3_MLP_DEBUG': '"0"',
    'COMFY_H3_MLP_HOST': '"0"',
    'COMFY_H3_MLP_PIN': '"0"',
    'COMFY_H3_PHASE': '"0"',
    'COMFY_H3_QKV_CHUNK': '"0"',
    'COMFY_H3_STREAM_FOLLOW_RING': '"0"',
    'COMFY_H3_TRIM_STEP': '"0"',
    'COMFY_H3_V_HOLD': '"1"',
    'COMFY_H3_X_HOST': '"0"',
    'COMFY_INSTR_LOG': '?',
    'COMFY_KEEP_PINNED': '"0"',
    'COMFY_LOOKAHEAD': '"1"',
    'COMFY_MEM_FIX': '"1"',
    'COMFY_NO_RESIDENT': '"0"',
    'COMFY_NO_STEAL': '"0"',
    'COMFY_NO_WAR': '"0"',
    'COMFY_PAR': '"1"',
    'COMFY_PAR_SERIAL': '"0"',
    'COMFY_PHASE_EXCLUSIVE': '"1"',
    'COMFY_PIN_PARAMS': '"1"',
    'COMFY_PIN_PY_READ': '"0"',
    'COMFY_PIN_STORE_SIG': '"1"',
    'COMFY_PIPE_DEPTH': '"2"',
    'COMFY_PIPE_PACER': '"1"',
    'COMFY_POOL_DRAIN': '"1"',
    'COMFY_POOL_PREFILL': '"0"',
    'COMFY_PRELOAD_QUEUE': '"0"',
    'COMFY_PRESSURE_FLOOR_GB': '"2"',
    'COMFY_PROF_AT': '"-1"',
    'COMFY_RESIDENT_TRUTH': '"0"',
    'COMFY_RING_ACT_GB': '"0"',
    'COMFY_RING_ALL': '"0"',
    'COMFY_RING_CACHE_FLOOR_GB': '"4"',
    'COMFY_RING_CACHE_TARGET_GB': '"%g"',
    'COMFY_RING_COPYBACK': '"0"',
    'COMFY_RING_DIAG': '"0"',
    'COMFY_RING_DIRECT_H2D': '"0"',
    'COMFY_RING_EVICT_MODE': '"unpinonly"',
    'COMFY_RING_EVICT_SYNC': '"0"',
    'COMFY_RING_EV_RESET': '"0"',
    'COMFY_RING_FIT': '"1.15"',
    'COMFY_RING_FREE_FLOOR_GB': '"6"',
    'COMFY_RING_FWD_FLUSH': '"0"',
    'COMFY_RING_GB': '"0"',
    'COMFY_RING_KEEP_RING_MODELS': '"1"',
    'COMFY_RING_KEYLOG': '"0"',
    'COMFY_RING_LEAD_LOG': '"0"',
    'COMFY_RING_MALLOC_GRAPH': '"0"',
    'COMFY_RING_MEMSNAP': '"1"',
    'COMFY_RING_MIN_GB': '"0"',
    'COMFY_RING_NOEV': '"0"',
    'COMFY_RING_NO_REUSE': '"0"',
    'COMFY_RING_NO_STREAM': '"0"',
    'COMFY_RING_NO_SUPPRESS': '"0"',
    'COMFY_RING_PACER': '"0"',
    'COMFY_RING_PIN': '"1"',
    'COMFY_RING_PIN_SRC': '"1"',
    'COMFY_RING_PREWAIT': '"1"',
    'COMFY_RING_RAM_FLOOR_GB': '"8"',
    'COMFY_RING_REQUANT_MATCH': '"1"',
    'COMFY_RING_RESOLVE_CACHE': '"0"',
    'COMFY_RING_SENTINEL': '"0"',
    'COMFY_RING_SHARDS': '"2"',
    'COMFY_RING_SLACK_TRIM_GB': '"6"',
    'COMFY_RING_SLOTS': '"0"',
    'COMFY_RING_SLOW_SYNC': '"0"',
    'COMFY_RING_SOLO_SLOTS': '"0"',
    'COMFY_RING_SRC_LOG': '"0"',
    'COMFY_RING_SYNC_POP': '"0"',
    'COMFY_RING_VBAR_FREE': '"1"',
    'COMFY_RING_VBAR_RESET': '"1"',
    'COMFY_RING_VERIFY_SLOT': '"0"',
    'COMFY_RING_WARM_WAIT': '"0"',
    'COMFY_RING_XFER_WARN_SEC': '"120"',
    'COMFY_SEQ_PREFETCH': '"1"',
    'COMFY_SEQ_THREADS': '"2"',
    'COMFY_SIG_CLEAR_FREE_GB': '"0.0"',
    'COMFY_SWITCH_INTERVAL': '"0"',
    'COMFY_TE_RESIDENT': '"1"',
    'COMFY_TE_FULL_PRECISION_MM': '"0"',
    'COMFY_TRACE': '"0"',
    'COMFY_TRACE_EVERY': '"7"',
    'COMFY_TRIM_AT_POP': '"0"',
    'COMFY_UNPIN_M': '"0"',
    'COMFY_UNPIN_WM_KEEP': '"1"',
    'COMFY_VBAR_RESET_ALL': '"1"',
    'COMFY_VHASH': '"0"',
    'COMFY_VHASH_DIR': '?',
    'COMFY_WIN_KEEP_BLOCKS': '"4"',
    'COMFY_WIN_RELEASE': '"0"',
    'COMFY_WM_RESTORE': '"1"',
    'COMFY_WPTR_OVL': '"0"',
}
