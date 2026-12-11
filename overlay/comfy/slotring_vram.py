# -*- coding: utf-8 -*-
"""slotring_vram —— 唯一的可用显存口径。

    ComfyUI 可用显存 = 卡总显存 − 其他所有进程当前占用
                     = 驱动报告的剩余 + 本进程当前占用

第二行是恒等式：驱动剩余已经把别人的占用扣掉了，再加回本进程自己那份，
就是「ComfyUI 现在还能用多少」（自己的池可以回收）。

实现：
  * 本进程占用从 Windows 性能计数器 `GPU Process Memory(*)\\Local Usage` 按
    pid 取（与任务管理器同源），1Hz 后台线程刷新，热路径只读缓存值；
  * 驱动剩余用 torch.cuda.mem_get_info()；
  * 计数器不可用 ⇒ 退回只用驱动剩余（不含本进程占用），不抛异常。

热路径绝不抛异常，取不到就返回上一次的值。
"""
import ctypes
import ctypes.wintypes as wt
import logging
import os
import re
import threading
import time

import torch

_PDH_FMT_LARGE = 0x00000100
_PDH_MORE_DATA = 0x800007D2

_LOCAL_USAGE = r"\GPU Process Memory(*)\Local Usage"
_NONLOCAL_USAGE = r"\GPU Process Memory(*)\Non Local Usage"

_PID_RE = re.compile(r"pid_(\d+)")

_ST = {"own": -1.0, "others": -1.0, "total": -1.0, "own_nonlocal": -1.0, "t": 0.0, "ok": False}
_ST_LOCK = threading.Lock()
_THREAD = None


# 采样走常驻 PowerShell 的 Get-Counter 流：pdh.dll 的数组/标量 API 在本机
# 驱动上给出的 GPU Process Memory 数值与任务管理器/Get-Counter 不一致
# （同一时刻 2.00GB vs 19.15GB），Get-Counter 是唯一与本机监控同源的口径。
_PS_LOOP = (
    "while($true){"
    r"$t=Get-Counter '\GPU Process Memory(*)\Local Usage','\GPU Process Memory(*)\Non Local Usage'"
    " -ErrorAction SilentlyContinue;"
    "foreach($c in $t.CounterSamples){"
    "$k=if($c.Path -match 'non local'){'NL'}else{'L'};"
    "$i=$c.InstanceName;"
    "Write-Output ($i+'|'+$k+'|'+[int64]$c.CookedValue)};"
    "Write-Output 'END';"
    "Start-Sleep -Milliseconds 300}"
)

_PS = {"proc": None}
_PS_LOCK = threading.Lock()


def _ps_start():
    try:
        import subprocess
        _PS["proc"] = subprocess.Popen(
            ["powershell", "-NoProfile", "-NonInteractive", "-Command", _PS_LOOP],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, bufsize=1,
            creationflags=0x08000000)  # CREATE_NO_WINDOW
        return _PS["proc"]
    except Exception:
        _PS["proc"] = None
        return None


def _ps_next_sample(proc):
    """读一条完整样本：{pid: {L: bytes, NL: bytes}}。读失败返回 None。"""
    rows = {}
    try:
        while True:
            line = proc.stdout.readline()
            if not line:
                return None
            line = line.strip()
            if line == "END":
                return rows
            parts = line.split("|")
            if len(parts) != 3:
                continue
            m = _PID_RE.search(parts[0])
            if not m:
                continue
            try:
                pid, val = int(m.group(1)), int(parts[2])
            except ValueError:
                continue
            d = rows.setdefault(pid, {"L": 0, "NL": 0})
            _k = "L" if parts[1] == "L" else "NL"
            # 同一进程在多个 LUID/适配器实例下会各报一份，累加会翻倍；
            # 取实例最大值得到该进程的真实占用。
            d[_k] = max(d[_k], max(0, val))
    except Exception:
        return None


_HIST = []          # 最近若干次有效样本：(all_b, own_b, own_nl)
_HIST_N = 3


def _refresh(rows):
    if not rows:
        return
    me = os.getpid()
    all_b = sum(v["L"] for v in rows.values())
    own_b = rows.get(me, {}).get("L", 0)
    own_nl = rows.get(me, {}).get("NL", -1)
    # Get-Counter 偶发只回部分实例（总量骤降），这类坏样本直接丢：拿中值顶着。
    if _HIST and all_b < 0.5 * sorted(h[0] for h in _HIST)[len(_HIST) // 2]:
        return
    _HIST.append((all_b, own_b, own_nl))
    if len(_HIST) > _HIST_N:
        _HIST.pop(0)
    med = [sorted(h[i] for h in _HIST)[len(_HIST) // 2] for i in range(3)]
    all_b, own_b, own_nl = med
    try:
        free_b, total_b = torch.cuda.mem_get_info()
    except Exception:
        return
    others = max(0, all_b - own_b)
    with _ST_LOCK:
        _ST["own"] = float(own_b)
        _ST["own_nonlocal"] = own_nl
        _ST["others"] = float(others)
        _ST["total"] = float(total_b)
        _ST["t"] = time.time()
        _ST["ok"] = True
        # 恒等式两边取小的：缺口来自计数器与驱动口径差（驱动内部保留等）。
        _ST["avail"] = float(min(max(0.0, total_b - others), free_b + own_b))


def _loop():
    while True:
        try:
            proc = _PS["proc"]
            if proc is None or proc.poll() is not None:
                proc = _ps_start()
            rows = _ps_next_sample(proc) if proc is not None else None
            _refresh(rows)
        except Exception:
            pass
        time.sleep(0.2)


def start():
    global _THREAD
    if _THREAD is not None:
        return
    _THREAD = threading.Thread(target=_loop, name="slotring-vram", daemon=True)
    _THREAD.start()


def own_bytes():
    """本进程当前占用的显存（字节）。取不到 -1。"""
    with _ST_LOCK:
        return _ST["own"]


def available(device=None):
    """ComfyUI 可用显存（字节）——唯一口径。取不到就返回驱动剩余，绝不抛。"""
    start()
    with _ST_LOCK:
        v = _ST.get("avail", None)
    if v is not None:
        return v
    try:
        return float(torch.cuda.mem_get_info(device)[0])
    except Exception:
        return 0.0


def snapshot():
    start()
    with _ST_LOCK:
        return dict(_ST)
