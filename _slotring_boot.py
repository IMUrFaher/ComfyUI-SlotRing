"""Slot-ring activation from a custom node -- no files outside this folder.

WHY NOT A .pth
--------------
ComfyUI imports comfy.* long before custom nodes load, so by the time we run,
`comfy.ops` and friends already exist. A meta_path finder is too late for those.
What IS still available is that none of the ring's call sites have run yet: every
one of them fires during model load or sampling, never at import. So the modules
can be replaced in place.

HOW
---
Re-execute our version of each changed module inside that module's own namespace:

    exec(compile(our_source, our_path, "exec"), vars(target_module))

`vars(mod)` is the real module dict, so the new functions get `__globals__` ==
the live module dict. That kills the two problems the naive approach has:
  * no snapshot copy of the globals, so later rebinds/`global` writes are seen;
  * module-level constants the ring needs are created in the right place.
We never touch module-level *statements* of the upstream file -- we replace the
whole body with ours, which is a superset.

The one thing this cannot reach is a `from X import Y` that already captured an
old object. Exactly one matters (`ldm/minimax/controlnet.py` imports DiTBlock),
and a generic stale-reference sweep handles it.

Modules that have not been imported yet are covered by a meta_path finder, so
whichever path runs first wins and the other becomes a no-op.
"""

import ast
import importlib.util
import logging
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
OVERLAY = os.path.join(HERE, "overlay")

# The 22 modules we ship a modified copy of.
# `comfy.cli_args` is deliberately absent: its only change is the default of
# --vram-headroom, it is built at import time by ~100 parser.add_argument calls,
# and re-running those raises. The ring launcher passes the flag explicitly.
MODS = (
    # --- ComfyUI core (16): 环需要的模块 + storage 的顺序预热启动点。
    # minimax.model 只用于 H3 激活分块（MLP/Attention 两个类；其余语句 AST 比对后
    # 保持上游原样）。其余模块（sd / samplers / model_base / video_types）不覆盖。
    #   slotring_hostpin  锁页注册唯一账本
    #   slotring_config   环境变量单点读取
    #   slotring_guard    散落守卫的单一实现---
    #                     RING_ON/RING_GB/_RING_BUDGET/PRELOAD_QUEUE 的宿主，
    #                     节点 arm() 直接写它）
    #                     _CG 共享 dict 禁止重绑定，见其模块头）
    #                     3 个调参旋钮留居 minimax，本模块读取走属性式）
    "comfy.instr_log",
    "comfy.memory_management",
    "comfy.model_management",
    "comfy.model_patcher",
    "comfy.model_prefetch",
    "comfy.ops",
    "comfy.pinned_memory",
    "comfy.seq_prefetch",
    "comfy.slotring_cache",
    "comfy.slotring_config",
    "comfy.slotring_core",
    "comfy.slotring_evict",
    "comfy.slotring_fastread",
    "comfy.slotring_guard",
    "comfy.slotring_h3",
    "comfy.slotring_hostpin",
    # 可用显存口径（pressure_evict / win-rel / db-iss 通过函数内 import 使用）。
    "comfy.slotring_vram",
    "comfy.storage",
    "comfy.utils",
    "comfy.sd1_clip",
    "comfy.ldm.minimax.model",
    # --- comfy-aimdo 0.6.2 (6) ---
    "comfy_aimdo.control",
    "comfy_aimdo.host_buffer",
    "comfy_aimdo.model_vbar",
    "comfy_aimdo.torch",
    "comfy_aimdo.vram_buffer",
    "comfy_aimdo._lock",
    # --- comfy_kitchen 0.2.43 (1) ---
    "comfy_kitchen.tensor.base",
)
MODS = frozenset(MODS)
TESTED_COMFYUI_VERSION = "0.48.2"

# 不再设置任何进程级环境默认值：节点只影响串联了它的模型。环自己的参数
# 由 overlay 代码里的默认值提供（仅环路径读取），或用 SlotRingEnable 节点设置。

_MISSING = object()
_state = {"applied": set(), "stale_rebound": 0, "resubclassed": []}

# Which modules are worth scanning for stale references and stale base classes.
# Deliberately NOT all of sys.modules: walking every value of every module in a
# full torch stack pokes objects with PEP 562 __getattr__ (torch.distributed and
# friends) and prints their deprecation warnings. Only ComfyUI's own code can
# hold a reference to what we replace, so only that gets scanned.
SCAN_PREFIXES = ("comfy", "nodes", "comfy_api", "comfy_aimdo", "comfy_kitchen")


def _scannable(mod):
    name = getattr(mod, "__name__", "") or ""
    return name.startswith(SCAN_PREFIXES)


def path_for(modname):
    rel = modname.replace(".", os.sep) + ".py"
    p = os.path.join(OVERLAY, rel)
    return p if os.path.isfile(p) else None


class _OverlayFinder:
    """Serves our copy of the listed modules that have not been imported yet.

    Once a module is in sys.modules this never fires again, which is exactly the
    behaviour we want: it can never replace a module that was already patched.
    """

    def find_spec(self, fullname, path=None, target=None):
        if fullname not in MODS:
            return None
        p = path_for(fullname)
        if p is None:
            return None
        return importlib.util.spec_from_file_location(fullname, p)


def _install_finder():
    for f in sys.meta_path:
        if type(f).__name__ == "_OverlayFinder":
            return False
    sys.meta_path.insert(0, _OverlayFinder())
    return True


def finder_active():
    return any(type(f).__name__ == "_OverlayFinder" for f in sys.meta_path)


def _canon(tree):
    """Top-level statement fingerprints of a source file.

    ast.dump omits line numbers, so formatting and comments do not register --
    two statements match iff they are the same code.
    """
    return set(ast.dump(n) for n in tree.body)


def _statements_to_apply(our_path, up_path):
    """Top-level statements of OUR version that upstream does not already have.

    This is what makes replacing a module safe at custom-node time. Executing our
    file wholesale re-runs *every* top-level statement, including the ones
    upstream and we share -- and re-running those clobbers state established
    after the original import. The concrete failure this fixes:

        main.py:319  comfy.model_patcher.CoreModelPatcher = comfy.model_patcher.ModelPatcherDynamic

    while model_patcher.py ends with `CoreModelPatcher = ModelPatcher`. Re-running
    the body put the plain class back, so every patcher lost _vbar_get, no VBAR was
    ever created, and the whole prefetch/ring path went silent -- measured as the
    DiT fully resident at 19.53GB instead of 1.69GB, with `vbar(err AttributeError
    'ModelPatcher' object has no attribute '_vbar_get')`.

    Skipping unchanged statements keeps whatever the running process did to the
    module. Only statements that differ from upstream, plus new ones, are run.
    """
    our_tree = ast.parse(open(our_path, encoding="utf-8").read())
    up_forms = set()
    if up_path and os.path.isfile(up_path) and os.path.abspath(up_path) != os.path.abspath(our_path):
        try:
            up_forms = _canon(ast.parse(open(up_path, encoding="utf-8").read()))
        except Exception as e:
            logging.warning("[slotring] cannot read upstream %s for diffing (%r); "
                            "applying everything instead", up_path, e)
    keep = [n for n in our_tree.body if ast.dump(n) not in up_forms]

    # `from __future__ import ...` are compile-time flags, not runtime code, and
    # they must sit at the top of whatever unit gets compiled. They always match
    # upstream, so the diff drops them -- and then our subset compiles WITHOUT
    # them. model_management.py:18 has `from __future__ import annotations`; losing
    # it turned its lazy annotations into eager ones, so `def __init__(self, model:
    # ModelPatcher)` evaluated `ModelPatcher` at class-body time and raised
    # NameError (the name only exists under `if TYPE_CHECKING:`).
    futures = [n for n in our_tree.body
               if isinstance(n, ast.ImportFrom) and n.module == "__future__"]
    if futures:
        keep = futures + [n for n in keep if n not in futures]
    return keep, len(our_tree.body) - len([n for n in keep if n not in futures])


# Module-level containers: adopt the contents, keep the original object.
# Something else may already hold a reference to it (a `from X import DICT`
# capture), and swapping the object would send their writes into a dict that
# nobody reads any more.
_CONTAINERS = (dict, list, set)


def _adopt(old, new):
    if isinstance(old, dict) and isinstance(new, dict):
        old.clear(); old.update(new); return True
    if isinstance(old, list) and isinstance(new, list):
        old[:] = new; return True
    if isinstance(old, set) and isinstance(new, set):
        old.clear(); old.update(new); return True
    return False


def _apply_into(mod, our_path):
    """Apply our changes to a live module. Returns ([(name, old, new)], skipped)."""
    # overlay 副本；diff 必须对着【原始真树文件】做，否则 up_forms 恒空 ⇒
    # 整文件重跑 ⇒ 打回 main.py 在 import 后做的绑定（见 _statements_to_apply
    # 的注释）。首次记录在 _slotring_up_path 上。
    up_path = vars(mod).get("_slotring_up_path") or vars(mod).get("__file__")
    keep, skipped = _statements_to_apply(our_path, up_path)

    before = {k: v for k, v in vars(mod).items() if not k.startswith("__")}
    # The overlay needs the upstream source file: model_prefetch delegates queues
    # that were not opted in (the text encoder, any model without the node) to
    # the upstream implementation. Once __file__ points at our copy, that source
    # is no longer reachable from inside the module, so keep the path here.
    vars(mod)["_slotring_up_path"] = up_path
    # Point __file__ at our copy: comfy_aimdo.control derives its DLL path from
    # Path(__file__).parent, and that is how the locally built aimdo_rocm.dll is
    # picked up without copying anything into the venv. Metadata only -- not a
    # statement, so it lands even when no statement needs applying.
    vars(mod)["__file__"] = our_path

    if keep:
        sub = ast.Module(body=keep, type_ignores=[])
        ast.fix_missing_locations(sub)
        exec(compile(sub, our_path, "exec"), vars(mod))

    changed = []
    for k, old in before.items():
        new = vars(mod).get(k, _MISSING)
        if new is _MISSING or new is old:
            continue
        if _adopt(old, new):
            vars(mod)[k] = old          # identity kept, contents updated
            continue
        changed.append((k, old, new))
    return changed, skipped


def _sweep_stale(pairs):
    """Rebind `from X import Y` captures elsewhere in sys.modules.

    Only functions/classes/modules are considered -- those are the things an
    import can capture and that we actually replace. Anything else is left alone.
    """
    n = 0
    for old, new in pairs:
        if not callable(old) and not hasattr(old, "__dict__"):
            continue
        for mod in list(sys.modules.values()):
            if not _scannable(mod):
                continue
            d = getattr(mod, "__dict__", None)
            if not isinstance(d, dict):
                continue
            for k, v in list(d.items()):
                if v is old and not k.startswith("__"):
                    try:
                        setattr(mod, k, new)
                        n += 1
                    except Exception:
                        pass
    return n


def _resubclass(changed_classes):
    """Re-run modules whose classes inherit from a class we just replaced.

    `class ControlDiTBlock(DiTBlock)` baked in the OLD DiTBlock at import time.
    Rebinding the name does not change the base, so the subclass would keep
    running the old code. Re-executing that module from its original file
    rebuilds the subclass against the new base.

    Restricted to modules we do NOT overlay, so this can never fight our own
    replacement.
    """
    if not changed_classes:
        return []
    done = []
    for mod in list(sys.modules.values()):
        name = getattr(mod, "__name__", "")
        if name in MODS or not name or not _scannable(mod):
            continue
        path = getattr(mod, "__file__", None)
        if not path or not path.endswith(".py") or OVERLAY in path:
            continue
        d = getattr(mod, "__dict__", None)
        if not isinstance(d, dict):
            continue
        hits = []
        for v in list(d.values()):
            # isinstance FIRST. Touching __bases__ on arbitrary module contents
            # is not safe: modules with a PEP 562 __getattr__ (torch.distributed,
            # for one) answer to it and hand back things that are not tuples,
            # and merely asking fires their deprecation warnings.
            if not isinstance(v, type):
                continue
            for old in changed_classes:
                if old in v.__bases__:
                    hits.append(v)
                    break
        if not hits:
            continue
        try:
            src = open(path, encoding="utf-8").read()
            exec(compile(src, path, "exec"), d)
            done.append("%s(%s)" % (name, ",".join(getattr(h, "__name__", "?") for h in hits)))
        except Exception as e:
            logging.warning("[slotring] could not re-base %s: %r", name, e)
    return done


def _install_gfx1201_int8_workaround():
    """Disable comfy-kitchen's tiled INT8 GEMM on AMD RDNA4 (gfx1201 / R9700).

    On gfx1201 under Windows ROCm, comfy_kitchen.backends.hip._use_tiled_int8
    routes large GEMMs to int8_gemm_a_tiled128, which suffers severe latency
    regression / stall on long-sequence DiT layers. Overriding _use_tiled_int8
    in-process keeps every R9700 user on the fast non-tiled INT8 kernel with
    zero venv patching. Set COMFY_CK_NO_TILED=0 to opt out.
    """
    if _state.get("gfx1201_int8_checked"):
        return _state.get("gfx1201_int8_patched", False)
    _state["gfx1201_int8_checked"] = True
    if os.environ.get("COMFY_CK_NO_TILED") == "0":
        _state["gfx1201_int8_patched"] = False
        return False
    try:
        import torch
        if not torch.cuda.is_available() or not getattr(torch.version, "hip", None):
            _state["gfx1201_int8_patched"] = False
            return False
        arch = ""
        for idx in range(torch.cuda.device_count()):
            name = getattr(torch.cuda.get_device_properties(idx), "gcnArchName", "") or ""
            if "gfx1201" in name:
                arch = name
                break
        if not arch and os.environ.get("COMFY_CK_NO_TILED") != "1":
            _state["gfx1201_int8_patched"] = False
            return False
        import comfy_kitchen.backends.hip as _ck_hip
        orig = getattr(_ck_hip, "_use_tiled_int8", None)
        if orig is not None and not getattr(orig, "_slotring_disabled", False):
            def _no_tiled_int8(*_a, **_kw):
                return False
            _no_tiled_int8._slotring_disabled = True
            _ck_hip._use_tiled_int8 = _no_tiled_int8
            _state["gfx1201_int8_patched"] = True
            logging.info(
                "[slotring] gfx1201 workaround ACTIVE (%s): disabled comfy_kitchen.backends.hip._use_tiled_int8 "
                "(set COMFY_CK_NO_TILED=0 to restore)",
                arch or "forced",
            )
            return True
    except Exception as e:
        logging.debug("[slotring] gfx1201 int8 workaround skipped: %r", e)
    _state["gfx1201_int8_patched"] = False
    return False


def activate(verbose=True, only=None, mark_done=None):
    """Idempotent. Returns a dict describing what happened.

    bootstrap 用：mm/mp/pinned 三个模块在节点 import 期先行挂载，TE 窗口
    有我们的代码可用；其余模块留给 SlotRingEnable 执行期的全量 activate——
    无环 prompt 里它们从未挂载 ⇒ 完全官方行为，重构/05 文档）。
    子集激活不置 done（mark_done 默认随 only：全量置、子集不置），stale-ref
    扫描与子类重绑照跑（对已应用部分生效）。
    """
    _install_gfx1201_int8_workaround()
    if _state.get("done") and only is None:
        return dict(_state)
    if mark_done is None:
        mark_done = only is None
    _install_finder()

    targets = sorted(MODS if only is None else (MODS & set(only)))
    replaced, missing_files, not_imported = [], [], []
    changed_classes, pairs = [], []
    total_skipped = 0
    for name in targets:
        p = path_for(name)
        if p is None:
            missing_files.append(name)
            continue
        mod = sys.modules.get(name)
        if mod is None:
            not_imported.append(name)
            continue
        try:
            changed, skipped = _apply_into(mod, p)
        except Exception as e:
            logging.error("[slotring] failed to overlay %s: %r", name, e)
            continue
        replaced.append(name)
        total_skipped += skipped
        for _k, old, new in changed:
            if isinstance(old, type):
                changed_classes.append(old)
            pairs.append((old, new))

    # The core replacement already happened by now; a failure in either of these
    # fix-ups must not undo it or abort activation.
    try:
        _state["stale_rebound"] = _sweep_stale(pairs)
    except Exception as e:
        logging.error("[slotring] stale-reference sweep failed: %r", e)
        _state["stale_rebound"] = -1
    try:
        _state["resubclassed"] = _resubclass(changed_classes)
    except Exception as e:
        logging.error("[slotring] subclass re-base failed: %r", e)
        _state["resubclassed"] = ["<error: %r>" % (e,)]
    if mark_done:
        _state["done"] = True
    _state["replaced"] = replaced
    _state["not_imported"] = not_imported
    _state["missing_files"] = missing_files
    _state["statements_skipped"] = total_skipped

    if verbose:
        msg = ("[slotring] overlay ACTIVE%s from custom_nodes -- replaced in place: %d, "
               "deferred to finder: %d, upstream-identical statements left alone: %d, "
               "stale refs rebound: %d, COMFY_RING_GB=%s"
               % ("(bootstrap)" if only is not None else "", len(replaced),
                  len(not_imported), total_skipped,
                  _state["stale_rebound"], os.environ.get("COMFY_RING_GB")))
        if missing_files:
            msg += "  *** MISSING FILES: " + ", ".join(missing_files)
        logging.info(msg)
        if _state["resubclassed"]:
            logging.info("[slotring] re-based subclasses: %s", ", ".join(_state["resubclassed"]))
    return dict(_state)


# _exec_into hands its diff straight back to activate(); nothing is stashed on
# the comfy modules themselves -- they should look exactly like a normal import.


def report():
    st = _state
    lines = ["slotring: %s" % ("ACTIVE" if st.get("done") else "NOT ACTIVE")]
    lines.append("  finder: %s" % ("installed" if finder_active() else "absent"))
    if st.get("done"):
        lines.append("  replaced in place : %d" % len(st.get("replaced", [])))
        lines.append("  via finder (later) : %d  %s"
                     % (len(st.get("not_imported", [])),
                        ", ".join(st.get("not_imported", [])) or ""))
        lines.append("  upstream-identical statements left alone: %d"
                     % st.get("statements_skipped", 0))
        lines.append("  stale refs rebound: %d" % st.get("stale_rebound", 0))
        if st.get("resubclassed"):
            lines.append("  re-based          : %s" % ", ".join(st["resubclassed"]))
    for k in ("COMFY_RING_GB", "COMFY_RING_SHARDS", "COMFY_RING_PACER"):
        lines.append("  %s=%s" % (k, os.environ.get(k, "(unset)")))
    try:
        import comfy.model_prefetch as mp
        lines.append("  comfy.model_prefetch: %s" % mp.__file__)
        lines.append("  RING_ON=%s RING_GB=%s" % (getattr(mp, "RING_ON", "?"),
                                                  getattr(mp, "RING_GB", "?")))
    except Exception as e:
        lines.append("  comfy.model_prefetch: %r" % (e,))
    return "\n".join(lines)
