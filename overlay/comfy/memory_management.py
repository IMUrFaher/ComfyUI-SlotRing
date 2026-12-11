import math
import ctypes
import dataclasses
import os
import threading as _threading
import torch
from typing import NamedTuple

import comfy_aimdo.host_buffer
import comfy.instr_log
from comfy.quant_ops import QuantizedTensor, ck

# ===== 槽环：击穿 mmap/暂存，直接注册 DMA =====
# 走 QuantizedTensor 分支 → tensor._qdata 的 storage 带 _comfy_tensor_file_slice
# cudaHostRegister 过的宿主内存（comfy/pinned_memory.py:148）——从它直接
# 本开关只在【源是 pin】时打开（pin 内容由首次 pin_memory+read_file_slice 填好，
# 之后一直有效）；置位时 read_tensor_file_slice_into 直接返回 False，让
# cast_to_gathered 落到 `dest_view.copy_(pin)` 这条单次注册 DMA 上。
_DIRECT_TL = _threading.local()


def set_ring_direct_h2d(flag):
    """仅本线程生效；只在「源 = 已注册的 pin」这一支上打开。"""
    _DIRECT_TL.on = bool(flag)


def ring_direct_h2d():
    return getattr(_DIRECT_TL, "on", False)


# ★ C 读取器（hostbuf_file_reader_read）**不支持并发**：同一时刻两次调用
# `xfer-file.c: worker failed` / `hostbuf_file_reader_read: file read failed`；
# 换独立文件句柄也一样）。所以所有 read_file_to_device 必须串行化。
_C_READ_LOCK = _threading.Lock()


class TensorFileSlice(NamedTuple):
    file_ref: object
    lock: object
    offset: int
    size: int


def write_tensor_file_slice(tensor, source, stream=None):
    """Write one complete tensor; missing or incompatible file backing is an error."""
    info = getattr(tensor.untyped_storage(), "_comfy_tensor_file_slice", None)
    size = source.numel() * source.element_size()
    if (info is None or tensor.storage_offset() != 0 or not tensor.is_contiguous()
            or tensor.numel() * tensor.element_size() != info.size or not source.is_contiguous()
            or size != info.size):
        raise ValueError("Writable tensors require an exact file descriptor and a complete contiguous source")

    with info.lock:
        if source.device.type == "cuda":
            stream = torch.cuda.current_stream(source.device) if stream is None else stream
            comfy_aimdo.host_buffer.write_device_to_file(info.file_ref, info.offset, size,
                                                        stream.cuda_stream, source.data_ptr(), source.device.index)
        elif source.device.type == "cpu":
            comfy_aimdo.host_buffer.write_host_to_file(info.file_ref, info.offset, size, source.data_ptr())
        else:
            raise ValueError("Tensor file writes require a CPU or CUDA source")

# QuantizedTensor._params 的张量字段直接指向 safetensors 的 mmap（可换页内存）。
# 从这里 copy_ 到显存是同步的 pageable H2D：CPU 会一直阻塞到流上排队的
# 参数总量很小（整棵模型 ~0.2GB），所以第一次用到时把字段读进 pinned 内存，
# 之后每次都是真异步 H2D。
_PIN_PARAMS = os.environ.get("COMFY_PIN_PARAMS", "1") == "1"


def _staged_params(params):
    # 只对槽环标记过的模型做「参数预钉」；未串联模型保持上游的 mmap 参数字段。
    if not (comfy.instr_log.tagged_active() or comfy.instr_log.ring_active()):
        return params
    if not _PIN_PARAMS or params is None:
        return params
    staged = getattr(params, "_comfy_pinned_staged", None)
    if staged is not None:
        return staged
    changed = False
    kwargs = {}
    for field in dataclasses.fields(params):
        value = getattr(params, field.name)
        if (field.name in params._tensor_fields() and isinstance(value, torch.Tensor)
                and value.device.type == "cpu" and not value.is_pinned()):
            pinned = torch.empty(value.shape, dtype=value.dtype, pin_memory=True)
            pinned.copy_(value)
            kwargs[field.name] = pinned
            changed = True
        else:
            kwargs[field.name] = value
    if not changed:
        return params
    staged = dataclasses.replace(params, **kwargs)
    try:
        object.__setattr__(params, "_comfy_pinned_staged", staged)
    except Exception:
        pass
    return staged


def read_tensor_file_slice_into(tensor, destination, stream=None, destination2=None):

    if ring_direct_h2d():
        return False

    if isinstance(tensor, QuantizedTensor):
        if not read_tensor_file_slice_into(tensor._qdata,
                                           destination._qdata if destination is not None else None, stream=stream,
                                           destination2=(destination2._qdata if destination2 is not None else None)):
            return False

        if destination is not None:
            dst_orig_dtype = destination._params.orig_dtype
            destination._params.copy_from(_staged_params(tensor._params), non_blocking=False)
            destination._params = dataclasses.replace(destination._params, orig_dtype=dst_orig_dtype)
        if destination2 is not None:
            dst_orig_dtype = destination2._params.orig_dtype
            source_params = _staged_params(destination._params if destination is not None else tensor._params)
            destination2._params.copy_from(source_params, non_blocking=True)
            destination2._params = dataclasses.replace(destination2._params, orig_dtype=dst_orig_dtype)
        return True

    info = getattr(tensor.untyped_storage(), "_comfy_tensor_file_slice", None)
    if info is None:
        return False

    if destination is not None and destination.device.type != "cpu" and destination2 is None:
        destination2 = destination
        destination = None

    file_obj = info.file_ref
    if (file_obj is None
            or (destination is None and destination2 is None)
            or (destination is not None and (destination.device.type != "cpu" or destination.numel() * destination.element_size() < info.size))
            or (destination2 is not None and (destination2.device.type == "cpu" or destination2.numel() * destination2.element_size() < info.size))
            or tensor.numel() * tensor.element_size() != info.size
            or tensor.storage_offset() != 0
            or not tensor.is_contiguous()):
        return False

    if info.size == 0:
        return True

    if destination is None:
        stream_ptr = getattr(stream, "cuda_stream", 0) if stream is not None else 0
        _chunk = 32 << 20
        _ptr = destination2.data_ptr()
        _dev = destination2.device.index
        _t_rd = __import__("time").perf_counter()
        if os.environ.get("COMFY_CREAD_TRACE", "0") == "1":
            _TR = globals().setdefault("_CREAD_TR", {"n": 0})
            if _TR["n"] < 24:
                _TR["n"] += 1
                import traceback as _tb, logging as _lg
                _st = _tb.extract_stack(limit=8)
                _chain = " <- ".join("%s:%d" % (f.name, f.lineno) for f in _st[:-1][-5:])
                _lg.info("[cread-tr] #%d off=%.1fMB size=%.1fMB dst=cuda %s",
                         _TR["n"], info.offset / 1e6, info.size / 1e6, _chain)
        with _C_READ_LOCK:
            _done = 0
            while _done < info.size:
                _n = min(_chunk, info.size - _done)
                comfy_aimdo.host_buffer.read_file_to_device(file_obj, info.offset + _done, _n,
                                                            stream_ptr, _ptr + _done, _dev,
                                                            mark_cold=False)
                _done += _n
        try:
            _st = globals().setdefault("_RD_STATS", {"n": 0, "b": 0, "t": 0.0, "last_log": 0})
            _st["n"] += 1
            _st["b"] += info.size
            _st["t"] += __import__("time").perf_counter() - _t_rd
            if _st["b"] - _st["last_log"] >= (4 << 30):
                _st["last_log"] = _st["b"]
                import logging as _lg
                _lg.info("[c-read] n=%d 累计=%.2fGB 用时=%.2fs ⇒ %.0f MB/s（均 %.1fMB/次）",
                         _st["n"], _st["b"] / (1 << 30), _st["t"],
                         _st["b"] / max(1e-9, _st["t"]) / 1e6,
                         _st["b"] / max(1, _st["n"]) / 1e6)
        except Exception:
            pass
        return True

    hostbuf = getattr(destination.untyped_storage(), "_comfy_hostbuf", None)
    if hostbuf is not None:
        if (os.environ.get("COMFY_PIN_PY_READ", "0") == "1"
                and hasattr(file_obj, "seek") and hasattr(file_obj, "readinto")):
            buf_type = ctypes.c_ubyte * info.size
            view = memoryview(buf_type.from_address(destination.data_ptr()))
            try:
                with info.lock:
                    file_obj.seek(info.offset)
                    done = 0
                    while done < info.size:
                        n = file_obj.readinto(view[done:])
                        if not n:
                            break
                        done += n
            except OSError:
                return False
            if done != info.size:
                return False
            if destination2 is not None:
                destination2.copy_(destination, non_blocking=True)
            return True
        stream_ptr = getattr(stream, "cuda_stream", 0) if stream is not None else 0
        device_ptr = destination2.data_ptr() if destination2 is not None else 0
        with info.lock, _C_READ_LOCK:
            hostbuf.read_file_slice(file_obj, info.offset, info.size,
                                    offset=destination.data_ptr() - hostbuf.get_raw_address(),
                                    stream=stream_ptr,
                                    device_ptr=device_ptr,
                                    device=None if destination2 is None else destination2.device.index)
        return True

    if not hasattr(file_obj, "seek") or not hasattr(file_obj, "readinto"):
        return False

    buf_type = ctypes.c_ubyte * info.size
    view = memoryview(buf_type.from_address(destination.data_ptr()))

    try:
        with info.lock:
            file_obj.seek(info.offset)
            done = 0
            while done < info.size:
                try:
                    n = file_obj.readinto(view[done:])
                except OSError:
                    return False
                if n <= 0:
                    return False
                done += n
        return True
    finally:
        view.release()

class TensorGeometry(NamedTuple):
    shape: any
    dtype: torch.dtype

    def element_size(self):
        info = torch.finfo(self.dtype) if self.dtype.is_floating_point else torch.iinfo(self.dtype)
        return info.bits // 8

    def numel(self):
        return math.prod(self.shape)

def tensors_to_geometries(tensors, dtype=None):
    geometries = []
    for t in tensors:
        if t is None or isinstance(t, QuantizedTensor):
            geometries.append(t)
            continue
        tdtype = t.dtype
        if hasattr(t, "_model_dtype"):
            tdtype = t._model_dtype
        if dtype is not None:
            tdtype = dtype
        geometries.append(TensorGeometry(shape=t.shape, dtype=tdtype))
    return geometries

def vram_aligned_size(tensor):
    if isinstance(tensor, list):
        return sum([vram_aligned_size(t) for t in tensor])

    if isinstance(tensor, QuantizedTensor):
        inner_tensors, _ = tensor.__tensor_flatten__()
        return vram_aligned_size([ getattr(tensor, attr) for attr in inner_tensors ])

    if tensor is None:
        return 0

    size = tensor.numel() * tensor.element_size()
    aligment_req = 1024
    return (size + aligment_req - 1) // aligment_req * aligment_req

def interpret_gathered_like(tensors, gathered):
    offset = 0
    dest_views = []

    if gathered.dim() != 1 or gathered.element_size() != 1:
        raise ValueError(f"Buffer must be 1D and single-byte (got {gathered.dim()}D {gathered.dtype})")

    for tensor in tensors:

        if tensor is None:
            dest_views.append(None)
            continue

        if isinstance(tensor, QuantizedTensor):
            inner_tensors, qt_ctx = tensor.__tensor_flatten__()
            templates = { attr: getattr(tensor, attr) for attr in inner_tensors }
        else:
            templates = { "data": tensor }

        actuals = {}
        for attr, template in templates.items():
            size = template.numel() * template.element_size()
            if offset + size > gathered.numel():
                import logging as _lg
                _lg.error("[buf-small] tensors=%s gathered=%d offset=%d",
                          [(type(t).__name__,
                            tuple(getattr(t, "shape", ())), str(getattr(t, "dtype", "?")),
                            (t.numel() * t.element_size()) if hasattr(t, "numel") else -1,
                            (list(getattr(t, "__tensor_flatten__", lambda: ([], None))()[0])
                             if isinstance(t, QuantizedTensor) else None))
                           for t in tensors], gathered.numel(), offset)
                raise ValueError(f"Buffer too small: needs {offset + size} bytes, but only has {gathered.numel()}. ")
            actuals[attr] = gathered[offset:offset+size].view(dtype=template.dtype).view(template.shape)
            offset += vram_aligned_size(template)

        if isinstance(tensor, QuantizedTensor):
            dest_views.append(QuantizedTensor.__tensor_unflatten__(actuals, qt_ctx, 0, 0))
        else:
            dest_views.append(actuals["data"])

    return dest_views

def cat_gathered(tensors, gathered):
    """Concatenate quantized tensors laid out in order in gathered into one, in place.

    Per-row fields are concatenated; every other field and parameter must match and is
    shared. The codes are moved down over the earlier tensors' metadata, which is saved
    first and rewritten after the last codes, so the result is laid out exactly like
    interpret_gathered_like would lay out one tensor of the summed rows. Returns None
    when the tensors cannot be concatenated."""
    inner_tensors, ctx = tensors[0].__tensor_flatten__()
    rows = [t._params.orig_shape[0] for t in tensors]
    orig_shape = (sum(rows), *tensors[0]._params.orig_shape[1:])
    for t in tensors[1:]:
        other_inner, other_ctx = t.__tensor_flatten__()
        other_ctx["non_tensor_fields"]["orig_shape"] = (rows[0], *t._params.orig_shape[1:])
        if (other_inner != inner_tensors or other_ctx["layout_cls"] != ctx["layout_cls"]
                or other_ctx["non_tensor_fields"] != ctx["non_tensor_fields"]):
            return None
    fields = {}
    for attr in inner_tensors[1:]:
        values = [getattr(t, attr) for t in tensors]
        if all(v.ndim > 0 and v.shape[0] == n and v.shape[1:] == values[0].shape[1:] and v.dtype == values[0].dtype for v, n in zip(values, rows)):
            fields[attr] = torch.cat(values)
        elif all(torch.equal(v, values[0]) for v in values[1:]):
            fields[attr] = values[0].clone()
        else:
            return None

    offset = 0
    for t in tensors:
        qdata = t._qdata
        if qdata.data_ptr() < gathered.data_ptr() + offset:
            raise RuntimeError("Tensors must sit in order within gathered")
        ck.memmove(gathered[offset:offset + qdata.nbytes], qdata.view(torch.uint8).view(-1))
        offset += qdata.nbytes
    qdata = tensors[0]._qdata
    actuals = {"_qdata": gathered[:offset].view(qdata.dtype).view(orig_shape[0], *qdata.shape[1:])}
    offset = vram_aligned_size(actuals["_qdata"])
    for attr, value in fields.items():
        actuals[attr] = gathered[offset:offset + value.nbytes].view(value.dtype).view(value.shape)
        actuals[attr].copy_(value)
        offset += vram_aligned_size(value)
    ctx["non_tensor_fields"]["orig_shape"] = orig_shape
    return QuantizedTensor.__tensor_unflatten__(actuals, ctx, 0, 0)

aimdo_enabled = False

extra_ram_release_callback = None
RAM_CACHE_HEADROOM = 0

def set_ram_cache_release_state(callback, headroom):
    global extra_ram_release_callback
    global RAM_CACHE_HEADROOM
    extra_ram_release_callback = callback
    RAM_CACHE_HEADROOM = max(0, int(headroom))

def extra_ram_release(target, free_active=False):
    if extra_ram_release_callback is None:
        return 0
    return extra_ram_release_callback(target, free_active=free_active)
