"""顺序预读：把大模型文件按文件偏移从前往后整段读一遍，喂给系统页缓存。

- 模型装载的读盘请求是「按模块顺序」发出的，而权重在 safetensors 里的物理顺序不同，

做法：模型文件开始装载时，起一个后台线程把整个文件从前往后顺序读一遍
"""

import logging
import os
import threading
import time

CHUNK = 32 << 20          # 32MB per read
THREADS = int(os.environ.get("COMFY_SEQ_THREADS", "2"))  # contiguous spans per thread
MIN_SIZE = 4 << 30       # only TE/DiT; VAE 的 safe_open 句柄会让 C 读取器
                         # ReadFile error=998 并把进程带崩
_active = {}
_lock = threading.Lock()

_STATS = {}


def _worker(path, start, end, stats, file_obj=None):
    try:
        # ★ 用模型自己的 file_obj（safetensors 打开的句柄）走 C 的
        # Python open() 的 FO_SYNCHRONOUS_IO 句柄；loader 自己的句柄可用。
        if file_obj is not None:
            try:
                import torch
                import comfy_aimdo.host_buffer as _hbm
                import comfy.memory_management as _cmm
                dev_buf = torch.empty(CHUNK, dtype=torch.uint8, device="cuda:0")
                _dev = dev_buf.device.index
                _ptr = dev_buf.data_ptr()
                off = start
                while off < end:
                    n = min(CHUNK, end - off)
                    # C 读取器不支持并发（见 _C_READ_LOCK 注释）：
                    # 预热与环首填共用同一把锁，否则第二次调用直接读失败。
                    with _cmm._C_READ_LOCK:
                        _hbm.read_file_to_device(file_obj, off, n, 0, _ptr, _dev, False)
                    torch.cuda.synchronize()
                    off += n
                    stats["bytes"] += n
                return
            except Exception as e:
                logging.debug("seq_prefetch fast read failed for %s: %s", path, e)
        # Fallback: 没有模型句柄时用 hostbuf/Python 读（兼容旧路径）。
        _hb = None
        try:
            import comfy_aimdo.host_buffer as _hbm
            _hb = _hbm.HostBuffer(0, 0, CHUNK)
            _hb.extend(CHUNK, register=False)
        except Exception:
            _hb = None
        with open(path, "rb", buffering=0) as f:
            if _hb is not None:
                off = start
                while off < end:
                    n = min(CHUNK, end - off)
                    _hb.read_file_slice(f, off, n, offset=0)
                    off += n
                    stats["bytes"] += n
                return
            buf = bytearray(CHUNK)
            view = memoryview(buf)
            off = start
            f.seek(off)
            while off < end:
                n = min(CHUNK, end - off)
                got = f.readinto(view[:n])
                if not got:
                    break
                off += got
                stats["bytes"] += got
    except Exception as e:
        logging.debug("seq_prefetch worker failed for %s: %s", path, e)


def start(path, reason="load", file_obj=None):
    """Read `path` front-to-back in the background to warm the page cache."""
    if os.environ.get("COMFY_SEQ_PREFETCH", "1") != "1":
        return None
    try:
        size = os.path.getsize(path)
    except OSError:
        return None
    if size < MIN_SIZE:
        return None
    with _lock:
        st = _active.get(path)
        # 只有【还在跑】的那次才复用。跑完的绝不能复用：页缓存会凉 —— 中间装载
        # 别的模型（TE / 另一个 DiT）就把它挤掉了。旧行为是 `if st is not None:
        # return st`，等于同一文件在一个进程里只预热一次，之后每次装载都直接
        # 走 mmap 缺页从盘上按需抓页，速度掉到顺序读的一个零头。
        if st is not None and not st["done"]:
            return st
        stats = {"bytes": 0, "size": size, "t0": time.time(), "done": False, "reason": reason}
        _active[path] = stats
        _STATS[path] = stats

    # 装载前的宿主归还：requant 缓存按策略可以把宿主可用压到地板，而下面这几条
    # 读线程要靠页缓存顺序吃进整个权重文件。只在【可用内存装不下这个文件】时释放：
    # 装得下就没有理由为一次读盘把缓存扔掉（扔掉意味着后面每一步都要重做
    # dequant+LoRA+requant）。释放必须发生在读之前，读完再放这一轮已经缺页了。
    if reason == "load":
        try:
            import comfy.slotring_cache as _sc
            _avail_gb = _sc._cache_avail_gb()
            if 0 <= _avail_gb < size / float(1 << 30):
                import comfy.ops as _ops_rel
                _ops_rel._cache_release_all("seq-prefetch")
        except Exception as _rel_e:
            logging.warning("seq_prefetch: 装载前释放缓存失败: %r", _rel_e)

    def run():
        per = size // THREADS
        threads = []
        for i in range(THREADS):
            s = i * per
            e = size if i == THREADS - 1 else (i + 1) * per
            t = threading.Thread(target=_worker, args=(path, s, e, stats, file_obj),
                                 name=f"seq-prefetch-{i}", daemon=True)
            t.start()
            threads.append(t)
        for t in threads:
            t.join()
        stats["done"] = True
        dt = time.time() - stats["t0"]
        logging.info("seq-prefetch: %s %.2fGB in %.1fs (%.0f MB/s) reason=%s",
                     os.path.basename(path), stats["bytes"] / (1 << 30), dt,
                     stats["bytes"] / dt / (1 << 20) if dt else 0, reason)

    threading.Thread(target=run, name="seq-prefetch", daemon=True).start()
    return stats


def wait_all(timeout=900.0):
    """等全部进行中的顺序预热收尾（反双读竞争闸门）。

    预热与 VBAR fault 同时读同一个文件时，两条不同偏移的顺序流会把这块
    fault 开始前让预热先收尾，盘上永远只有一条满深度顺序流。
    没有进行中的预热时零开销。"""
    t0 = time.time()
    while time.time() - t0 < timeout:
        with _lock:
            pending = [p for p, st in _active.items() if not st["done"]]
        if not pending:
            return True
        time.sleep(0.2)
    logging.warning("seq_prefetch.wait_all: timeout after %.0fs, pending=%s", timeout, pending)
    return False


def progress(path):
    st = _STATS.get(path)
    if not st:
        return None
    return {"pct": 100.0 * st["bytes"] / st["size"] if st["size"] else 0,
            "done": st["done"], "elapsed": time.time() - st["t0"]}
