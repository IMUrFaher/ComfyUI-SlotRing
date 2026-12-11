# -*- coding: utf-8 -*-
"""slotring_guard —— 散落守卫逻辑的单一实现。

每个守卫只有一个实现；新调用点一律 import 本模块。

明确不在本模块（语义不同，勿混）：
- 无条件裸 `torch.cuda.synchronize()`（测量点，语义就是无条件）。
"""
import logging

import torch

import comfy.slotring_config as slotring_config

_SEEN = set()

# 我们的基座（TE 全驻留/装载预算/驱逐策略）；没串的图 ⇒ 完全官方行为。
# 由节点 __init__ 的 execution.execute 钩子按图内容置位（每节点入口评估，
# prompt_id 缓存）。mm/mp overlay 的行为差异分支读本旗标决定是否生效。
_RING_PROMPT = {"on": False, "pid": None}


def set_ring_prompt(on, prompt_id=None):
    _RING_PROMPT["on"] = bool(on)
    _RING_PROMPT["pid"] = prompt_id


def ring_prompt():
    """当前 prompt 是否环图（含启用状态的 SlotRingEnable）。"""
    return _RING_PROMPT["on"]


def log_once(key, fmt, *args):
    """进程级去重日志：同一 key 只打一次（warning 级）。"""
    if key in _SEEN:
        return
    _SEEN.add(key)
    logging.warning(fmt, *args)


def ring_managed(patcher):
    """该 patcher 是否环管（SlotRingEnable 认领）。

    取代 5 处 `try: ring_accounting(...).get("managed") except: False` 拷贝。
    model_prefetch 后置 import（它 import ops，ops 又 import 本模块的同族，
    顶层互 import 会成环）。
    """
    try:
        import comfy.model_prefetch as _mpf
        return bool(_mpf.ring_accounting(patcher).get("managed"))
    except Exception:
        return False


def vbar_unpin_safe(alloc):
    """守卫式 vbar 解 pin：alloc 为 None / vbar 已 close（_ptr 空）时静默跳过，
    失败不抛（调用方原语义就是 best-effort）。返回是否真的提交了 unpin。"""
    if alloc is None:
        return False
    try:
        import comfy_aimdo.model_vbar as _mv
        vb = alloc[0]
        if getattr(vb, "_ptr", None) is None:
            return False
        _mv.vbar_unpin(alloc)
        return True
    except Exception as _e:
        log_once("vbar-unpin-fail:%s" % type(_e).__name__,
                 "[slotring-guard] vbar_unpin 失败（已吞掉，best-effort 语义）: %r", _e)
        return False


def hostbuf_truncate_safe(hostbuf, offset):
    """回卷 hostbuf：先按账本整段对账注销（作废悬空 pin），再 truncate。
    C 层一律 do_unregister=False——C 侧注销不认 Python 账本，会产生
    （收尾路径不能因一次 truncate 报错废掉整个 prompt）。返回是否成功。"""
    import comfy.slotring_hostpin as _hp
    try:
        _hp.hostbuf_release_span(hostbuf, offset)
    except Exception as _e:
        log_once("hb-release-span-fail", "[slotring-guard] hostbuf_release_span 失败: %r", _e)
    try:
        hostbuf.truncate(offset, do_unregister=False)
        return True
    except Exception as _e:
        logging.warning("[slotring-guard] truncate 跳过 offset=%s: %r", offset, _e)
        return False


def sync_before_free():
    """释放锁页/回卷前的整卡同步（COMFY_FREE_SYNC 门控，默认关）。

    语义：offload 流之外的流（环工人/回收路径）可能还持有同一宿主缓冲的
    在飞拷贝；开启后让整卡空转再释放。默认关 = 维持既有行为。"""
    if slotring_config.env("COMFY_FREE_SYNC", "0") == "1":
        try:
            torch.cuda.synchronize()
            return True
        except Exception as _e:
            log_once("free-sync-fail", "[slotring-guard] 释放前同步失败: %r", _e)
    return False


_EVER_RING = [False]


def mark_ring_used():
    """标记本进程跑过环工作流；装载边界的归还路径据此决定是否执行。"""
    _EVER_RING[0] = True


def ever_ring():
    return _EVER_RING[0]
