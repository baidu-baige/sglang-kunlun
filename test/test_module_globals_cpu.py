"""Static guard: every global a hook function loads must exist in its module.

`_cp_lod_from_host_lengths` reached for `get_parallel`, which its module only
imports inside another function, so the first long prefill died with NameError on
all eight ranks -- a `py_compile` pass cannot see that. This walks the loaded
names of each function in the modules this tree patches and checks them against
the module's top-level names (imports, defs, assignments) plus builtins.
"""

import ast
import builtins
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODULES = (
    "sglang_kunlun/hooks/layers/attention/kunlun_deepseek_v4_backend.py",
    "sglang_kunlun/hooks/layers/attention/dsv41_torch_indexer.py",
    "sglang_kunlun/hooks/models/dsv41_engram_int8.py",
)
# Names a module body legitimately gets from a star import or a `TYPE_CHECKING`
# block; keep this list short and justified.
STAR_ALLOWED = {"annotations"}


def module_globals(tree):
    names = set()
    star_import = False
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, ast.Assign):
            for tgt in node.targets:
                if isinstance(tgt, ast.Name):
                    names.add(tgt.id)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            names.add(node.target.id)
        elif isinstance(node, ast.AugAssign) and isinstance(node.target, ast.Name):
            names.add(node.target.id)
        elif isinstance(node, ast.Import):
            for a in node.names:
                names.add((a.asname or a.name).split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            for a in node.names:
                if a.name == "*":
                    star_import = True
                else:
                    names.add(a.asname or a.name)
        elif isinstance(node, ast.If):  # TYPE_CHECKING / platform guards
            for inner in ast.walk(node):
                if isinstance(inner, (ast.FunctionDef, ast.ClassDef)):
                    names.add(inner.name)
                elif isinstance(inner, ast.ImportFrom):
                    for a in inner.names:
                        if a.name != "*":
                            names.add(a.asname or a.name)
                elif isinstance(inner, ast.Import):
                    for a in inner.names:
                        names.add((a.asname or a.name).split(".")[0])
                elif isinstance(inner, ast.Assign):
                    for tgt in inner.targets:
                        if isinstance(tgt, ast.Name):
                            names.add(tgt.id)
        elif isinstance(node, ast.Try):
            for inner in ast.walk(node):
                if isinstance(inner, (ast.Import, ast.ImportFrom)):
                    mods = inner.names
                    for a in mods:
                        if a.name != "*":
                            names.add(a.asname or a.name.split(".")[0])
    return names, star_import


def bound_names(fn):
    """Every name bound anywhere in `fn`'s subtree (params, stores, imports,
    nested defs). Closures make the exact scope irrelevant for this check: we
    only need "is this name defined somewhere in the code we own"."""
    names = {a.arg for a in fn.args.args + fn.args.kwonlyargs}
    if fn.args.vararg:
        names.add(fn.args.vararg.arg)
    if fn.args.kwarg:
        names.add(fn.args.kwarg.arg)
    for node in ast.walk(fn):
        if isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
            names.add(node.id)
        elif isinstance(node, ast.arg):
            names.add(node.arg)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            for a in node.names:
                names.add((a.asname or a.name).split(".")[0])
        elif isinstance(node, ast.ExceptHandler) and node.name:
            names.add(node.name)
        elif isinstance(node, ast.Global):
            names.update(node.names)
    return names


def undefined_in(fn, module_globals):
    """Names `fn` loads that neither it nor its module defines."""
    loads = {
        n.id
        for n in ast.walk(fn)
        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)
    }
    known = bound_names(fn) | module_globals | BUILTINS | STAR_ALLOWED
    return sorted(loads - known)


BUILTINS = set(dir(builtins))


class ModuleGlobalsTest(unittest.TestCase):
    def check(self, rel):
        path = ROOT / rel
        tree = ast.parse(path.read_text())
        globals_, star = module_globals(tree)
        if star:
            self.skipTest(f"{rel} has a star import; globals cannot be resolved")
        missing = {}
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                bad = undefined_in(node, globals_)
                if bad:
                    missing[node.name] = bad
        self.assertEqual(missing, {}, f"undefined globals in {rel}: {missing}")

    def test_backend_globals(self):
        self.check(MODULES[0])

    def test_indexer_globals(self):
        self.check(MODULES[1])

    def test_engram_globals(self):
        self.check(MODULES[2])


if __name__ == "__main__":
    unittest.main()
