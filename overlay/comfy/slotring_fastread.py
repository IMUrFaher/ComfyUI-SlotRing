"""无缓冲多线程顺序读（Windows）。

为什么要这个：
    普通 ReadFile 读进来的数据会进系统页缓存。模型装载时内存已经被权重和
    FILE_FLAG_NO_BUFFERING 让数据直接进目标缓冲，不经过页缓存，也不产生
    第二份内存副本 —— fastsafetensors 的 nogds 后端在 POSIX 上用 O_DIRECT
    做的是同一件事。

用法：
    read_into(path, dst_ptr, size) -> 已读字节数
    dst_ptr 必须页对齐；不足一个扇区的尾巴用普通读补上。
"""

import ctypes
import os
import time as _time
import threading
from ctypes import wintypes

_k32 = ctypes.WinDLL("kernel32", use_last_error=True)

GENERIC_READ = 0x80000000
FILE_SHARE_READ = 0x00000001
FILE_SHARE_WRITE = 0x00000002
OPEN_EXISTING = 3
FILE_FLAG_NO_BUFFERING = 0x20000000
FILE_FLAG_OVERLAPPED = 0x40000000
FILE_FLAG_SEQUENTIAL_SCAN = 0x08000000
ERROR_IO_PENDING = 997
INVALID_HANDLE_VALUE = ctypes.c_void_p(-1).value

_k32.CreateFileW.restype = wintypes.HANDLE
_k32.CreateFileW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD,
                             ctypes.c_void_p, wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE]
_k32.ReadFile.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD,
                          ctypes.POINTER(wintypes.DWORD), ctypes.c_void_p]
_k32.ReadFile.restype = wintypes.BOOL
_k32.GetOverlappedResult.argtypes = [wintypes.HANDLE, ctypes.c_void_p,
                                     ctypes.POINTER(wintypes.DWORD), wintypes.BOOL]
_k32.GetOverlappedResult.restype = wintypes.BOOL
_k32.CloseHandle.argtypes = [wintypes.HANDLE]


class _OVERLAPPED(ctypes.Structure):
    _fields_ = [("Internal", ctypes.c_size_t),
                ("InternalHigh", ctypes.c_size_t),
                ("Offset", wintypes.DWORD),
                ("OffsetHigh", wintypes.DWORD),
                ("hEvent", wintypes.HANDLE)]


_ALIGN = 4096


def _open(path, unbuffered):
    flags = FILE_FLAG_OVERLAPPED | FILE_FLAG_SEQUENTIAL_SCAN
    if unbuffered:
        flags |= FILE_FLAG_NO_BUFFERING
    h = _k32.CreateFileW(path, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE,
                         None, OPEN_EXISTING, flags, None)
    if not h or h == INVALID_HANDLE_VALUE:
        raise OSError(ctypes.get_last_error(), "CreateFileW failed: %s" % path)
    return h


def _read_at(h, ptr, size, offset):
    """同步语义的异步 ReadFile：返回实际读到的字节数。"""
    ov = _OVERLAPPED()
    ov.Offset = offset & 0xFFFFFFFF
    ov.OffsetHigh = offset >> 32
    n = wintypes.DWORD(0)
    if not _k32.ReadFile(h, ptr, size, ctypes.byref(n), ctypes.byref(ov)):
        err = ctypes.get_last_error()
        if err != ERROR_IO_PENDING:
            raise OSError(err, "ReadFile failed at %d" % offset)
        if not _k32.GetOverlappedResult(h, ctypes.byref(ov), ctypes.byref(n), True):
            raise OSError(ctypes.get_last_error(), "GetOverlappedResult failed at %d" % offset)
    return n.value


def read_into(path, dst_ptr, size, threads=8, chunk=None, progress=None):
    """把 path 的前 size 字节读进 dst_ptr（页对齐）并返回读到的字节数。

    NO_BUFFERING 要求偏移与长度都是扇区整数倍、目标地址页对齐，所以主体按
    4KB 对齐分块并发读；不足一个扇区的尾巴用普通句柄补读。
    """
    size = int(size)
    if size <= 0:
        return 0
    if chunk is None:
        chunk = int(os.environ.get("COMFY_FAST_READ_CHUNK_MB", "16")) << 20
    chunk = max(_ALIGN, chunk // _ALIGN * _ALIGN)
    threads = max(1, int(threads))

    aligned = size // _ALIGN * _ALIGN
    chunks = []
    off = 0
    while off < aligned:
        n = min(chunk, aligned - off)
        chunks.append((off, n))
        off += n
    idx = [0]
    lock = threading.Lock()
    errs = []
    done = [0]
    stats = []
    t_start = _time.perf_counter()

    def worker():
        try:
            h = _open(path, True)
        except Exception as e:
            with lock:
                errs.append(e)
            return
        try:
            while True:
                with lock:
                    i = idx[0]
                    idx[0] += 1
                if i >= len(chunks):
                    return
                o, n = chunks[i]
                got = _read_at(h, dst_ptr + o, n, o)
                if got != n:
                    raise OSError(0, "short read: got %d want %d at %d" % (got, n, o))
                with lock:
                    done[0] += got
                    stats.append((threading.get_ident() % 10000, got))
                if progress is not None:
                    progress(got)
        except Exception as e:
            with lock:
                errs.append(e)
        finally:
            _k32.CloseHandle(h)

    ts = [threading.Thread(target=worker, daemon=True)
          for _ in range(max(1, min(threads, len(chunks))))]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    if errs:
        raise errs[0]
    got = done[0]
    _el = _time.perf_counter() - t_start
    _rate = got / 2**20 / max(_el, 1e-9)
    if _rate < 400 or os.environ.get("COMFY_FAST_READ_VERBOSE", "0") == "1":
        import logging as _lg
        _per = {}
        for _tid, _b in stats:
            _per[_tid] = _per.get(_tid, 0) + _b
        _lg.warning("fast-read 慢: %.2fGB %.2fs %.0fMB/s 线程=%d 每线程=%s",
                    got / 2**30, _el, _rate, len(_per),
                    sorted((round(v / 2**20) for v in _per.values()), reverse=True)[:10])

    if aligned < size:
        hb = _open(path, False)
        try:
            tail = size - aligned
            got += _read_at(hb, dst_ptr + aligned, tail, aligned)
        finally:
            _k32.CloseHandle(hb)
    return got


# ---------------------------------------------------------------------------
# 绕过文件系统数据路径：查询文件 extent，直接按 LBA 读卷
# NTFS 只用来查一次物理分布（元数据），数据本身从 \.\X: 走 NO_BUFFERING。
# ---------------------------------------------------------------------------

FSCTL_GET_RETRIEVAL_POINTERS = 0x00090073
FILE_SHARE_ALL = 0x00000007


class _LARGE_INTEGER(ctypes.Structure):
    _fields_ = [("QuadPart", ctypes.c_int64)]


class _EXTENT(ctypes.Structure):
    _fields_ = [("NextVcn", _LARGE_INTEGER), ("Lcn", _LARGE_INTEGER)]


def _get_extents(path):
    """返回 [(file_offset, length, lba)]，单位字节；LCN==-1（稀疏）会被跳过。"""
    h = _k32.CreateFileW(path, GENERIC_READ, FILE_SHARE_ALL, None, OPEN_EXISTING, 0, None)
    if not h or h == INVALID_HANDLE_VALUE:
        raise OSError(ctypes.get_last_error(), "open for extents failed")
    try:
        k32 = _k32
        k32.DeviceIoControl.argtypes = [wintypes.HANDLE, wintypes.DWORD, ctypes.c_void_p,
                                        wintypes.DWORD, ctypes.c_void_p, wintypes.DWORD,
                                        ctypes.POINTER(wintypes.DWORD), ctypes.c_void_p]
        k32.DeviceIoControl.restype = wintypes.BOOL
        # 簇大小
        spc = wintypes.DWORD(0); bps = wintypes.DWORD(0)
        k32.GetDiskFreeSpaceW.argtypes = [wintypes.LPCWSTR, ctypes.POINTER(wintypes.DWORD),
                                          ctypes.POINTER(wintypes.DWORD), ctypes.POINTER(wintypes.DWORD),
                                          ctypes.POINTER(wintypes.DWORD)]
        drive = os.path.splitdrive(os.path.abspath(path))[0] + "\\"
        k32.GetDiskFreeSpaceW(drive, ctypes.byref(spc), ctypes.byref(bps), None, None)
        cluster = max(1, spc.value) * max(1, bps.value)
        out = []
        start = _LARGE_INTEGER(0)
        done_vcn = 0
        while True:
            buf = ctypes.create_string_buffer(64 * 1024)
            ret = wintypes.DWORD(0)
            ok = k32.DeviceIoControl(h, FSCTL_GET_RETRIEVAL_POINTERS,
                                     ctypes.byref(start), ctypes.sizeof(start),
                                     buf, ctypes.sizeof(buf), ctypes.byref(ret), None)
            if not ok:
                err = ctypes.get_last_error()
                if err == 38:      # ERROR_HANDLE_EOF: 没有更多 extent
                    break
                raise OSError(err, "FSCTL_GET_RETRIEVAL_POINTERS failed")
            cnt = ctypes.cast(buf, ctypes.POINTER(ctypes.c_uint32))[0]
            base = ctypes.addressof(buf)
            pos = base + 16                   # ExtentCount(4)+pad(4)+StartingVcn(8) 之后才是 Extents[0]
            exts = []
            for i in range(cnt):
                nv = ctypes.c_int64.from_address(pos).value
                lc = ctypes.c_int64.from_address(pos + 8).value
                exts.append((nv, lc))
                pos += 16
            for i, (nv, lc) in enumerate(exts):
                if lc >= 0:
                    fo = done_vcn * cluster
                    ln = (nv - done_vcn) * cluster
                    out.append((fo, ln, lc * cluster))
                done_vcn = nv
            if cnt == 0:
                break
            last = exts[-1][0] if exts else done_vcn
            if last <= done_vcn and cnt > 0:
                break
            start = _LARGE_INTEGER(done_vcn)
        return out, cluster
    finally:
        _k32.CloseHandle(h)


def read_into_raw(path, dst_ptr, threads=4):
    """对卷做 NO_BUFFERING 直读，返回读到字节数；需要管理员权限（卷句柄）。"""
    size = os.path.getsize(path)
    limit = size - (size % _ALIGN)      # NO_BUFFERING 要求长度对齐，尾巴走缓冲读
    exts, cluster = _get_extents(path)
    if not exts:
        raise OSError(0, "no extents")
    drive = os.path.splitdrive(os.path.abspath(path))[0]
    vol = chr(92) * 2 + "." + chr(92) + drive
    hv = _open(vol, True)
    try:
        todo = []
        for fo, ln, lba in exts:
            if fo >= limit:
                break
            ln = min(ln, limit - fo)
            if ln > 0:
                todo.append((fo, ln, lba))
        idx = [0]
        lock = threading.Lock()
        done = [0]
        errs = []

        def worker():
            while True:
                with lock:
                    i = idx[0]
                    idx[0] += 1
                if i >= len(todo):
                    return
                fo, ln, lba = todo[i]
                try:
                    d = 0
                    while d < ln:
                        n = min(16 << 20, ln - d)
                        n -= n % _ALIGN
                        if n <= 0:
                            break
                        got = _read_at(hv, dst_ptr + fo + d, n, lba + d)
                        d += got
                        if got <= 0:
                            raise OSError(0, "short raw read")
                        with lock:
                            done[0] += got
                except Exception as e:
                    with lock:
                        errs.append(e)
                    return

        ts = [threading.Thread(target=worker, daemon=True) for _ in range(max(1, min(threads, len(todo))))]
        for t in ts:
            t.start()
        for t in ts:
            t.join()
        if errs:
            raise errs[0]
        got = done[0]
    finally:
        _k32.CloseHandle(hv)

    if got < size:
        hb = _open(path, False)
        try:
            tail = size - got
            if tail > 0:
                got += _read_at(hb, dst_ptr + got, tail, got)
        finally:
            _k32.CloseHandle(hb)
    return got
