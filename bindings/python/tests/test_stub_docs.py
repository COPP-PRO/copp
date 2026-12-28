"""The type stubs carry the docstrings of the extension module."""

from __future__ import annotations

import importlib.util
from pathlib import Path

TOOL = Path(__file__).resolve().parents[1] / "tools" / "stub_docs.py"


def test_stub_docstrings_match_the_extension_module() -> None:
    spec = importlib.util.spec_from_file_location("stub_docs", TOOL)
    assert spec is not None and spec.loader is not None
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    problems = tool.run()
    assert not problems, (
        f"{len(problems)} stub docstring(s) differ from the extension module:\n"
        + "\n".join(problems[:20])
        + "\nRun `python bindings/python/tools/stub_docs.py --write` after building the module."
    )
