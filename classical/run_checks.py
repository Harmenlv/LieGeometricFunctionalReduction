"""Run the dependency and mathematical correctness checks without pytest."""

from __future__ import annotations

import importlib.util
from pathlib import Path


TEST_PATH = Path(__file__).resolve().parent / "tests" / "test_sensitivity_subspace.py"
spec = importlib.util.spec_from_file_location("test_sensitivity_subspace", TEST_PATH)
module = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(module)

tests = sorted(name for name in dir(module) if name.startswith("test_"))
for name in tests:
    getattr(module, name)()
    print(f"PASS {name}")
print(f"All {len(tests)} core checks passed.")
