import bisect
import threading

import comfy.model_management
import comfy.memory_management
import comfy.utils
import comfy_aimdo.host_buffer
import comfy_aimdo.torch
import torch
import comfy.slotring_config as slotring_config

def flush_pin(module, module_pin):
    if module_pin.get("dirty", False):
        value = comfy.memory_management.interpret_gathered_like([module.weight], module_pin["pin"])[0]
        comfy.memory_management.write_tensor_file_slice(module.weight, value)
        module_pin["dirty"] = False

# offset=hostbuf.size -> extend -> (注册失败) truncate(offset) 不是原子序列：
# PAR 两个发单线程同时对同一 pin_state 操作时，A 的 truncate(offset_A) 会把
# B 刚 pin 的区域（offset_B > offset_A）截掉 -> B 后续拷贝读越界 host 内存 ->
# cuMemcpyHtoDAsync 报 result=1（设备侧完好，INVALID_VALUE）。
PIN_HOSTBUF_LOCK = threading.RLock()

PIN_CHURN = {"reg": 0, "unreg": 0, "reg_mb": 0.0, "unreg_mb": 0.0}


# （唯一事实来源）。此处保留 re-export，
# 兼容既有调用方（model_management / model_patcher / ops / host_buffer.__del__）。
from comfy.slotring_hostpin import (  # noqa: F401
    _HOST_REGS,
    host_register,
    host_unregister,
    host_unregister_span,
    host_recover_already_registered,
    hostbuf_release_span,
    hostbuf_forget_span,
)


def _add_to_bucket(module, module_pin, buckets, size, priority):
    bucket = buckets.setdefault(size, [])
    entry = [-priority, 0, module]
    entry[1] = id(entry)
    bisect.insort(bucket, entry)
    module_pin["balancer_entry"] = entry

def _steal_pin(module, stack, buckets, size, priority, subset):
    import os as _os
    if slotring_config.env("COMFY_NO_STEAL", "0") == "1":
        return False
    if module._pin_state["writable"]:
        return False
    # PAR 两个发单线程并发改同一 pin_state 的 buckets/stack —— 必须串行，
    # 否则记账错乱会让模块拿到别尺寸的 pin（gathered 与源尺寸不符）。
    with PIN_HOSTBUF_LOCK:
        bucket = buckets.get(size)
        if bucket is None:
            return False

        while bucket and bucket[-1][-1] is None:
            bucket.pop()
        if not bucket:
            del buckets[size]
            return False

        if priority <= -bucket[-1][0]:
            return False

        # The victim's pin may still be the source of a queued copy, and the caller overwrites it next.
        comfy.model_management.sync_all_offload_streams()
        *_, victim = bucket.pop()
        module_pin = module._pins[subset]
        victim_pin = victim._pins[subset]
        module_pin["pin"] = victim_pin["pin"]
        module_pin["registered"] = victim_pin["registered"]
        module_pin["stack_index"] = victim_pin["stack_index"]
        stack_index = module_pin["stack_index"]
        stack[stack_index] = (module, stack[stack_index][1])

        victim_pin["registered"] = False
        del victim_pin["pin"]
        del victim_pin["stack_index"]
        del victim_pin["balancer_entry"]

        _add_to_bucket(module, module_pin, buckets, size, priority)
        return True

def get_pin(module, subset="weights"):
    pins = module.__dict__.get("_pins")
    module_pin = None if pins is None else pins.get(subset)
    pin = None if module_pin is None else module_pin.get("pin")
    # 只弹栈上模块，未弹的模块 pin 变悬空）。发出前校验：不在缓冲当前范围内 ⇒
    # 作废，走 pin_memory 重新分配。否则 copy 从已释放 VA 读 ⇒ 设备侧 fault。
    if pin is not None:
        try:
            _st = getattr(module, "_pin_state", None)
            _hb = _st[subset][0] if _st else None
            if _hb is not None:
                _base = int(_hb.get_raw_address())
                _top = _base + int(getattr(_hb, "size", 0))
                if _base <= 0 or not (_base <= pin.data_ptr() < _top):
                    module_pin.pop("pin", None)
                    module_pin["registered"] = False
                    return None
        except Exception:
            pass
    if pin is None or module_pin["registered"] or comfy.model_management.DISABLE_PINNED_MEMORY:
        return pin

    with PIN_HOSTBUF_LOCK:
        _hb0, _, stack_split, pinned_size, *_ = module._pin_state[subset]
        size = pin.nbytes
        comfy.model_management.ensure_pin_registerable(size)

        if host_register(pin.data_ptr(), size, 1, module_pin, hostbuf=_hb0) != 0:
            comfy.model_management.discard_cuda_async_error()
            return pin

    PIN_CHURN["reg"] += 1
    PIN_CHURN["reg_mb"] += size / (1024 * 1024)
    module_pin["registered"] = True
    stack_split[0] = max(stack_split[0], module_pin["stack_index"])
    comfy.model_management.TOTAL_PINNED_MEMORY += size
    pinned_size[0] += size
    return pin

def pin_memory(module, subset="weights", size=None):
    pin_state = module._pin_state
    if comfy.model_management.DISABLE_PINNED_MEMORY:
        return

    pin = get_pin(module, subset)
    if pin is not None:
        return

    pins = module.__dict__.setdefault("_pins", {})
    module_pin = pins.setdefault(subset, {})
    hostbuf, stack, stack_split, pinned_size, counter, buckets = pin_state[subset]
    if size is None:
        size = comfy.memory_management.vram_aligned_size([ module.weight, module.bias ])
    if size == 0:
        return
    registerable_size = size
    loaded = subset.endswith("-loaded")
    fast = subset.endswith("-fast")
    priority = module_pin.get("balancer_priority")

    if priority is None:
        priority = comfy.utils.bit_reverse_range(counter[0], 16)
        counter[0] += 1
        module_pin["balancer_priority"] = priority

    comfy.memory_management.extra_ram_release(comfy.memory_management.RAM_CACHE_HEADROOM)
    # 预算检查/驱逐/steal 也必须在锁内：PAR 两线程并发改 TOTAL_PINNED_MEMORY 与
    # buckets 会丢更新/错配（驱逐到在途 pin 会让另一分片的拷贝读到未注册 host 内存）。
    with PIN_HOSTBUF_LOCK:
        if (not comfy.model_management.ensure_pin_budget(size, loaded=loaded) or
            not comfy.model_management.ensure_pin_registerable(registerable_size, evict_active=not fast)):
            return _steal_pin(module, stack, buckets, size, priority, subset)

    # offset 必须用 C 层真实 size：Python 的 self.size 会被 read_file_slice 的
    # max() 抬高而与 C 分叉，用分叉值算 offset 会让切片越出真实区间被静默截断
    # （want 与实际 pin 到的字节数不符）。
    # 再各自 extend，两个 pin 区域重叠，文件读/拷贝互相覆盖（无异常、尺寸正常、
    # 只在真并发出现、GIL 串行时消失）。offset 读取必须与 extend 同锁。
    extended = False
    with PIN_HOSTBUF_LOCK:
        offset = hostbuf.get_size() if hasattr(hostbuf, "get_size") else hostbuf.size
        try:
            hostbuf.extend(size=size, register=False)
            extended = True
            pin = comfy_aimdo.torch.hostbuf_to_tensor(hostbuf)[offset:offset + size]
            if pin.numel() * pin.element_size() < size:
                # 切片会静默截断——坏 pin 交给拷贝会写越界（Buffer too small /
                # read_file_slice failed）。这里检测并回退：截断即不 pin。
                del pin
                hostbuf.truncate(offset, do_unregister=False)
                return _steal_pin(module, stack, buckets, size, priority, subset)
            pin.untyped_storage()._comfy_hostbuf = hostbuf
            if host_register(pin.data_ptr(), size, 1, module_pin, hostbuf=hostbuf) != 0:
                comfy.model_management.discard_cuda_async_error()
                comfy.model_management.free_registrations(size, evict_active=not fast)
                if host_register(pin.data_ptr(), size, 1, module_pin, hostbuf=hostbuf) != 0:
                    comfy.model_management.discard_cuda_async_error()
                    del pin
                    hostbuf.truncate(offset, do_unregister=False)
                    return _steal_pin(module, stack, buckets, size, priority, subset)
        except RuntimeError:
            if extended:
                hostbuf.truncate(offset, do_unregister=False)
            return _steal_pin(module, stack, buckets, size, priority, subset)

        # 提交必须在同一把锁内：offset 分配与入栈之间若放锁，PAR 两个分片会
        # 出现「后分配的 offset 先入栈」，`partially_unload_ram` 按栈顶 truncate
        # 时 0.5.6 直接判失败（HostBuffer.truncate failed）。
        module_pin["pin"] = pin
        if pin_state["writable"]:
            module._pin_subset = subset
        stack.append((module, offset))
        module_pin["registered"] = True
        module_pin["stack_index"] = len(stack) - 1
        stack_split[0] = max(stack_split[0], module_pin["stack_index"])
        comfy.model_management.TOTAL_PINNED_MEMORY += size
        pinned_size[0] += size
        _add_to_bucket(module, module_pin, buckets, size, priority)
    return True
