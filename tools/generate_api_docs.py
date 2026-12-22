"""Write docs/api.md from the docstrings. Run from the repository root:

    python tools/generate_api_docs.py
"""

import inspect
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from auger import AugerCalculator, MatrixElements, PairGenerator, utilities  # noqa: E402
from auger.cpp import prepare_cpp_input, prepare_pair_generation_input  # noqa: E402


def signature(obj):
    """Signature without the quotes of postponed annotations."""
    return re.sub(r"(: |-> )'([^']*)'", r"\1\2", str(inspect.signature(obj)))


def entry(name, obj, level):
    doc = inspect.getdoc(obj) or "*No description.*"
    return [f"{'#' * level} `{name}`", "", "```python", f"{name}{signature(obj)}", "```", "", "```text", doc, "```", ""]


def own_functions(owner, module):
    for name, obj in vars(owner).items():
        obj = inspect.unwrap(getattr(obj, "__func__", obj))
        if inspect.isfunction(obj) and obj.__module__ == module and not name.startswith("_") and obj.__doc__:
            yield name, obj


lines = ["# API reference", "",
         "Generated from the docstrings by `tools/generate_api_docs.py`. Do not edit by hand.", ""]
for cls in (AugerCalculator, PairGenerator, MatrixElements):
    lines += [f"## `{cls.__name__}`", "", "```text", inspect.getdoc(cls) or "", "```", ""]
    for name, func in own_functions(cls, cls.__module__):
        lines += entry(f"{cls.__name__}.{name}", func, 3)
lines += ["## `auger.utilities`", ""]
for name, func in own_functions(utilities, utilities.__name__):
    lines += entry(name, func, 3)
lines += ["## C++ input preparation", ""]
for module in (prepare_pair_generation_input, prepare_cpp_input):
    short = module.__name__.rsplit(".", 1)[-1]
    lines += entry(f"{short}.prepare", module.prepare, 3)
    lines[-3] = (inspect.getdoc(module.prepare) or inspect.getdoc(module) or "").strip()

(ROOT / "docs" / "api.md").write_text("\n".join(lines), encoding="utf-8", newline="\n")
print(f"Wrote docs/api.md ({len(lines)} lines)")
