#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""upstream_diff.py — 「我们 vs 上游」函数级对比清单（可再生）。

每次跟上游更新后跑一遍：
    python tools/upstream_diff.py                 # 打印 markdown
    python tools/upstream_diff.py --out 清单.md   # 落盘

对每个 overlay 文件（custom_nodes/ComfyUI_SlotRing/overlay/**）：
  1. 取上游版本（git show HEAD:<repo路径>；取不到 = 新建文件）
  2. AST 级对比顶层符号（def/class/模块级语句；docstring 剥离后比较 ast.dump，
     与 _slotring_boot 的判定口径一致）→ 新增 / 修改 / 删除
  3. 收集本文件读取的全部环境变量及默认值
  4. 行数增量
  - 真树（git 工作区）相对 HEAD 的改动文件与行数（git diff --numstat）
  - overlay ↔ 真树同名文件是否一致（分叉探测器）
钩子化重构后，"修改"列表就是我们触碰上游的全部表面——上游更新后重跑，
新增的"上游侧改动"会在这里现形。

仅依赖 stdlib + git 只读命令。
"""
import argparse
import ast
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
NODE_ROOT = os.path.dirname(HERE)
OVERLAY_ROOT = os.path.join(NODE_ROOT, "overlay")
REPO = os.environ.get("SLOTRING_REPO", os.path.dirname(os.path.dirname(NODE_ROOT)))
UPSTREAM = os.environ.get("SLOTRING_UPSTREAM", "v0.48.2")

SKIP_DIRS = {"__pycache__"}


# ---------------------------------------------------------------- git helpers
def git_show(path):
    """上游文件内容；不存在返回 None。"""
    try:
        r = subprocess.run(
            ["git", "-C", REPO, "show", UPSTREAM + ":" + path.replace("\\", "/")],
            capture_output=True, timeout=60)
        if r.returncode != 0:
            return None
        return r.stdout.decode("utf-8", errors="replace")
    except Exception:
        return None


def venv_show(path):
    """comfy_aimdo / comfy_kitchen 等影子包的上游参照 = venv 里的原包。"""
    p = os.path.join(REPO, ".venv", "Lib", "site-packages", path.replace("\\", "/"))
    if os.path.exists(p):
        return open(p, encoding="utf-8", errors="replace").read()
    return None


def git_numstat():
    """真树相对 HEAD 的改动 [(insertions, deletions, path)]。"""
    try:
        r = subprocess.run(["git", "-C", REPO, "diff", "--numstat"],
                           capture_output=True, timeout=60)
        out = []
        for ln in (r.stdout or b"").decode("utf-8", errors="replace").splitlines():
            parts = ln.split("\t")
            if len(parts) == 3:
                a, d, p = parts
                out.append((int(a) if a.isdigit() else -1,
                            int(d) if d.isdigit() else -1, p))
        return out
    except Exception:
        return []


# ---------------------------------------------------------------- AST compare
class _StripDoc(ast.NodeTransformer):
    def _strip(self, node):
        if (node.body and isinstance(node.body[0], ast.Expr)
                and isinstance(node.body[0].value, ast.Constant)
                and isinstance(node.body[0].value.value, str)):
            node.body = node.body[1:] or [ast.Pass()]
        return node

    def visit_FunctionDef(self, node):
        self.generic_visit(node)
        return self._strip(node)

    visit_AsyncFunctionDef = visit_FunctionDef
    visit_ClassDef = visit_FunctionDef

    def visit_Module(self, node):
        self.generic_visit(node)
        return self._strip(node)


def _norm(src):
    try:
        tree = ast.parse(src)
        tree = _StripDoc().visit(tree)
        ast.fix_missing_locations(tree)
        return ast.dump(tree)
    except SyntaxError:
        return "SYNTAX_ERROR:" + src.strip()[:64]


def top_symbols(src):
    """{name: (kind, dump, decorators)}；另有模块级非定义语句的 dump 列表。"""
    tree = ast.parse(src)
    syms, stmts = {}, []

    def decs(node):
        out = []
        for d in node.decorator_list:
            if isinstance(d, ast.Name):
                out.append(d.id)
            elif isinstance(d, ast.Attribute):
                out.append(ast.unparse(d))
            elif isinstance(d, ast.Call):
                f = d.func
                out.append(f.id if isinstance(f, ast.Name) else ast.unparse(f))
        return tuple(sorted(out))

    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            syms[node.name] = (type(node).__name__,
                               ast.dump(_StripDoc().visit(node)), decs(node))
        elif isinstance(node, (ast.Import, ast.ImportFrom, ast.Assign, ast.AugAssign,
                              ast.If, ast.Try, ast.For, ast.While, ast.With, ast.Expr)):
            stmts.append(ast.dump(_StripDoc().visit(node)))
    return syms, stmts


ENV_PAT = re.compile(
    r"""[\w.]*environ\.get\(\s*["']([A-Z][A-Z0-9_]+)["']\s*
        (?:,\s*((?:["'][^"']*["'])|(?:[\d.]+)|(?:True|False)|(?:[+\-*/ %\d.'"]+))?)?""",
    re.X)


def env_reads(src):
    out = {}
    for m in ENV_PAT.finditer(src):
        # os.getenv(...) 形式也计入（[:\w.]*environ.get 只覆盖 environ.get）
        name, default = m.group(1), (m.group(2) or "").strip()
        out.setdefault(name, default)
    return out


# ---------------------------------------------------------------- scan overlay
def iter_overlay_files():
    for root, dirs, files in os.walk(OVERLAY_ROOT):
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS]
        for f in sorted(files):
            if not f.endswith(".py"):
                continue
            full = os.path.join(root, f)
            rel = os.path.relpath(full, OVERLAY_ROOT)
            yield full, rel.replace("\\", "/")


def compare_file(overlay_full, repo_rel):
    ours = open(overlay_full, encoding="utf-8", errors="replace").read()
    up = git_show(repo_rel)
    up_src = "git HEAD"
    if up is None and (repo_rel.startswith("comfy_aimdo/")
                       or repo_rel.startswith("comfy_kitchen/")):
        up = venv_show(repo_rel)
        up_src = "venv 包"
    rec = {
        "repo": repo_rel,
        "up_src": up_src,
        "ours_lines": ours.count("\n") + 1,
        "up_lines": (up.count("\n") + 1) if up is not None else 0,
        "new_file": up is None,
        "added": [], "removed": [], "modified": [], "decor_mismatch": [],
        "stmt_delta": 0,
        "envs": env_reads(ours),
    }
    if up is None:
        syms, _ = top_symbols(ours)
        rec["added"] = sorted(syms)
        return rec
    o_syms, o_stmts = top_symbols(ours)
    u_syms, u_stmts = top_symbols(up)
    for name in sorted(set(o_syms) - set(u_syms)):
        rec["added"].append(name)
    for name in sorted(set(u_syms) - set(o_syms)):
        rec["removed"].append(name)
    rec["decor_mismatch"] = []
    for name in sorted(set(o_syms) & set(u_syms)):
        if o_syms[name][1] != u_syms[name][1]:
            rec["modified"].append("%s(%s)" % (name, o_syms[name][0]))
        if len(o_syms[name]) > 2 and o_syms[name][2] != u_syms[name][2]:
            rec["decor_mismatch"].append(name)
    rec["stmt_delta"] = len(set(o_stmts) ^ set(u_stmts))
    return rec


# ---------------------------------------------------------------- real tree
def realtree_report():
    rows = git_numstat()
    lines = ["", "## 真树（工作区 vs HEAD）", "",
             "| 文件 | +行 | -行 |", "|---|---|---|"]
    for a, d, p in rows:
        lines.append("| %s | %d | %d |" % (p, a, d))
    lines += ["", "## overlay ↔ 真树 分叉探测", ""]
    n_same = n_diff = 0
    for full, rel in iter_overlay_files():
        tree_path = os.path.join(REPO, rel)
        if not os.path.exists(tree_path):
            continue
        a = open(full, "rb").read().replace(b"\r\n", b"\n")
        b = open(tree_path, "rb").read().replace(b"\r\n", b"\n")
        if a == b:
            n_same += 1
        else:
            n_diff += 1
            lines.append("- **分叉**: %s" % rel)
    lines.append("")
    lines.append("一致 %d 个 / 分叉 %d 个（分叉 = overlay 与真树同名文件内容不同；"
                 "重构阶段 3/5 的消除目标）" % (n_same, n_diff))
    return lines


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    L = ["# 我们 vs 上游 · 自动对比清单", "",
         "上游 = %s（%s；可用 SLOTRING_UPSTREAM 覆盖）" % (UPSTREAM, REPO), ""]
    total_delta = 0
    env_all = {}
    for full, rel in iter_overlay_files():
        rec = compare_file(full, rel)
        delta = rec["ours_lines"] - rec["up_lines"] if not rec["new_file"] else rec["ours_lines"]
        total_delta += delta
        env_all.update(rec["envs"])
        tag = "（新建）" if rec["new_file"] else ""
        L.append("### overlay/%s %s%s" % (rel, tag,
                 ("（参照 %s）" % rec["up_src"]) if rec["up_src"] != "git HEAD" else ""))
        L.append("")
        L.append("上游 %d 行 → 我们 %d 行（**%+d**）| 模块级语句差 %d" %
                 (rec["up_lines"], rec["ours_lines"], delta, rec["stmt_delta"]))
        if rec["added"]:
            L.append("")
            L.append("- 新增顶层（%d）: %s" % (len(rec["added"]), ", ".join(rec["added"])))
        if rec["modified"]:
            L.append("- **修改上游（%d）: %s**  ← 钩子面（跟上游时盯这里）" %
                     (len(rec["modified"]), ", ".join(rec["modified"])))
        if rec["removed"]:
            L.append("- 删除上游（%d）: %s" % (len(rec["removed"]), ", ".join(rec["removed"])))
        if rec["decor_mismatch"]:
            L.append("- ⚠ **装饰器差异（%d）: %s** ← 生成器丢 @contextmanager 这类静默炸点"
                     % (len(rec["decor_mismatch"]), ", ".join(rec["decor_mismatch"])))
        if rec["envs"]:
            L.append("- 环境变量（%d）: %s" % (
                len(rec["envs"]),
                ", ".join("%s=%s" % (k, v or "?") for k, v in sorted(rec["envs"].items()))))
        L.append("")

    L.append("## 合计")
    L.append("")
    L.append("- overlay 总增量 **%+d 行**；环境变量总数 %d" % (total_delta, len(env_all)))
    L += realtree_report()

    text = "\n".join(L) + "\n"
    if args.out:
        open(args.out, "w", encoding="utf-8").write(text)
        print("written:", args.out)
    else:
        sys.stdout.write(text)


if __name__ == "__main__":
    main()
