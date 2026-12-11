# -*- coding: utf-8 -*-
"""slotring_hostpin —— 锁页宿主内存注册的唯一账本（单一事实来源）。


- cudaHostUnregister 只接受「注册时的基址」。宿主缓冲回卷后 VA 重叠，
  指针盲注销 ⇒ ROCclr RemoveMemObj 找不到对象 ⇒ __fastfail 杀进程
- C 层 truncate(do_unregister=True) / hostbuf_free 也会清驱动侧对象、但只有这本
  账知道 ⇒ 注销只走账本；缓冲已死/已回卷的条目作废，绝不向驱动提交。

规矩（新调用点必须遵守）：
1. Python 侧一切 cudaHostRegister 走 host_register（带 module_pin + hostbuf）；
2. 一切 cudaHostUnregister 走 host_unregister / hostbuf_release_span；
3. hostbuf 截断一律 do_unregister=False，注销由 hostbuf_release_span 先做；
4. HostBuffer.__del__ 前 hostbuf_forget_span。
"""
import weakref

import torch

import comfy_aimdo.torch

_HOST_REGS = {}   # base_ptr(int) -> [size, module_pin or None, hostbuf weakref or None]


def host_register(ptr, size, flags=1, module_pin=None, hostbuf=None):
    rc = int(torch.cuda.cudart().cudaHostRegister(int(ptr), int(size), int(flags)))
    if rc == 0:
        _hb_w = None
        if hostbuf is not None:
            try:
                _hb_w = weakref.ref(hostbuf)
            except TypeError:
                _hb_w = None
        _HOST_REGS[int(ptr)] = [int(size), module_pin, _hb_w]
    return rc


def _host_reg_stale(p, ent):
    """条目是否已经不可能在驱动里：宿主缓冲对象已死（hostbuf_free 释放了 VA，
    驱动会丢掉上面的注册对象），或缓冲已 truncate 回卷到本条目之下。两种都只
    能作废条目——向驱动提交注销就是 ROCclr __fastfail。"""
    hb_w = ent[2] if len(ent) > 2 else None
    if hb_w is None:
        return False
    hb = hb_w()
    if hb is None:
        return True
    try:
        base = int(hb.get_raw_address())
        top = base + int(getattr(hb, "size", 0))
        if base <= 0 or not (base <= p < top):
            return True
    except Exception:
        return False
    return False


def host_unregister(ptr):
    """只注销登记过、且宿主缓冲仍覆盖的基址。返回 rc；条目不存在或已陈旧 ⇒
    返回 None（作废条目，不碰驱动）。"""
    p = int(ptr)
    ent = _HOST_REGS.get(p)
    if ent is None:
        return None
    if _host_reg_stale(p, ent):
        _HOST_REGS.pop(p, None)
        return None
    rc = int(torch.cuda.cudart().cudaHostUnregister(p))
    if rc == 0:
        _HOST_REGS.pop(p, None)
        if ent[1] is not None:
            try:
                ent[1]["registered"] = False
            except Exception:
                pass
    return rc


def host_unregister_span(lo, hi):
    """截断/释放一段宿主缓冲前，把账上落在 [lo, hi) 内的注册按基址注销。"""
    n = 0
    for p in [p for p in _HOST_REGS if lo <= p < hi]:
        if host_unregister(p) == 0:
            n += 1
        else:
            _HOST_REGS.pop(p, None)
    return n


def host_recover_already_registered(ptr, size):
    """cudaHostRegister==712 的安全恢复：按账上基址注销与 [ptr, ptr+size)
    重叠的注册。返回是否腾出了地方（可以重试注册）。"""
    lo, hi = int(ptr), int(ptr) + int(size)
    hit = [p for p, e in _HOST_REGS.items() if p < hi and p + e[0] > lo]
    if not hit:
        return False
    ok = 0
    for p in hit:
        if host_unregister(p) == 0:
            ok += 1
    return ok > 0


def hostbuf_release_span(hostbuf, new_size):
    """hostbuf 回卷到 new_size 前/后的对账：把账上落在 [hb_base+new_size, 旧顶)
    的注册全部按基址注销掉，并把属主模块的 pin 引用作废（truncate 会把这段 VA
    还给系统，module_pin["pin"] 留着就是悬空指针——get_pin 会照发不误，后续
    解码会崩（音频全 NaN / avcodec 报错）。C 层 truncate 的 do_unregister=True 也会清
    驱动里的注册对象、但账本看不见 ⇒ 双重注销 ⇒ ROCclr __fastfail；所以注销
    只由账本做，C 层一律 do_unregister=False。"""
    try:
        _t = comfy_aimdo.torch.hostbuf_to_tensor(hostbuf)
        _base = int(_t.data_ptr())
        _top = _base + _t.numel() * _t.element_size()
    except Exception:
        return 0
    lo = _base + int(new_size)
    n = 0
    for p in [p for p, e in _HOST_REGS.items() if lo <= p < _top]:
        ent = _HOST_REGS.get(p)
        if ent is None:
            continue
        _hb_w = ent[2] if len(ent) > 2 else None
        _owner = _hb_w() if _hb_w is not None else None
        if _owner is not None and _owner is not hostbuf:
            continue
        _HOST_REGS.pop(p, None)
        if not (_owner is None and _hb_w is not None):
            # 宿主缓冲还活着（或本就无缓冲归属）⇒ 按基址注销；
            # 缓冲已死 ⇒ 驱动对象随 free 消失，只遗忘、不提交注销。
            try:
                int(torch.cuda.cudart().cudaHostUnregister(p))
                n += 1
            except Exception:
                pass
        if ent[1] is not None:
            try:
                ent[1]["registered"] = False
                ent[1].pop("pin", None)   # ★ 悬空 pin 必须作废
            except Exception:
                pass
    return n


def hostbuf_forget_span(hostbuf):
    """hostbuf 对象即将被 C 层 free：驱动侧对象会随 free 消失，账本必须遗忘
    这段跨度里的条目（只遗忘、不再向驱动提交注销——避免对已消失对象二次注销）。
    取地址用 get_raw_address()+size（hostbuf_to_tensor 在 GC 路径上取不到
    """
    try:
        _base = int(hostbuf.get_raw_address())
        _top = _base + int(getattr(hostbuf, "size", 0))
    except Exception:
        return 0
    if _base <= 0:
        return 0
    n = 0
    for p in [p for p in _HOST_REGS if _base <= p < _top]:
        _HOST_REGS.pop(p, None)
        n += 1
    return n
