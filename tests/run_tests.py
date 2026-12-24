#!/usr/bin/env python3
"""Zero-dependency test runner (pytest also works if installed)."""
import contextlib, importlib.util, os, sys, types, traceback

pytest_stub = types.ModuleType("pytest")
@contextlib.contextmanager
def _raises(exc):
    try:
        yield
    except exc:
        return
    raise AssertionError(f"expected {exc}")
pytest_stub.raises = _raises
sys.modules.setdefault("pytest", pytest_stub)

spec = importlib.util.spec_from_file_location(
    "test_skyshield", os.path.join(os.path.dirname(__file__), "test_skyshield.py"))
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
tests = [(n, getattr(mod, n)) for n in dir(mod) if n.startswith("test_")]
passed = failed = 0
for name, fn in tests:
    try:
        fn(); passed += 1; print(f"PASS {name}")
    except Exception:
        failed += 1; print(f"FAIL {name}"); traceback.print_exc()
print(f"\n{passed} passed, {failed} failed, {len(tests)} total")
sys.exit(1 if failed else 0)
