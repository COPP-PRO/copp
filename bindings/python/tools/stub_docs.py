"""Keep the docstrings of the type stubs equal to those of the built extension.

The Rust doc comments of the extension module are the only source of the
Python docstrings. This tool copies them into the ``.pyi`` stubs that IDEs
read, or checks that the stubs hold them::

    python bindings/python/tools/stub_docs.py            # check, exit 1 on a difference
    python bindings/python/tools/stub_docs.py --write    # rewrite the stubs

The package is imported from the current environment; build or install it
first. The stubs are those of the source tree next to this file.

Rules:

- A class or function of ``copp_py/_stubs/*.pyi`` takes the docstring of the
  object with the same name in ``copp_py._native``; a member takes the
  docstring of the member of that class.
- A function of another stub of the package (``copp_py/solver/*.pyi`` and
  the like) takes the docstring of the function with the same name in its
  module, which shares the docstring of the native function that it calls.
- ``__init__`` and slot methods (``__len__``, ``__repr__``, ...) carry no
  docstring: constructor arguments are documented on the class.
- Of several ``@overload`` definitions, only the first carries the docstring.
- A class that the module does not have (a protocol or a typed dict) is left
  alone, and so are type aliases.
- A package module whose docstring is written in the extension module, as
  ``_native._doc_<module>`` (``_doc_objective`` for ``copp_py.objective``,
  ``_doc_package`` for the package itself), takes that docstring in its stub
  too, if the stub has a module docstring: a stub without one stays without.

The check also reports property docstrings whose first sentence holds a
colon, which Sphinx would read as ``type: description``.

The Rust sources may hold each docstring in English and in Chinese. A module
built from them directly carries both, the English text first, and the stubs
take the English text: the paragraphs before the first one in Chinese. A
module built from a Chinese export gives Chinese stubs.
"""

from __future__ import annotations

import ast
import importlib
import inspect
import re
import sys
from pathlib import Path

PACKAGE = "copp_py"
PACKAGE_DIR = Path(__file__).resolve().parents[1] / PACKAGE
HEADER = "\0header"  # the header line of a one-line definition, without `` ...``
HAN = re.compile("[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\U00020000-\U0002ffff]")


def english_part(doc: str) -> str:
    """The English block of a docstring that holds both languages, or the
    docstring itself when it holds one."""
    paragraphs = doc.split("\n\n")
    for index, paragraph in enumerate(paragraphs):
        if HAN.search(paragraph):
            return "\n\n".join(paragraphs[:index]).rstrip("\n") if index else doc
    return doc


def format_doc(doc: str, indent: int) -> list[str]:
    lines = [line.rstrip() for line in doc.strip("\n").split("\n")]
    if '"""' in doc:
        raise ValueError("docstring contains triple quotes")
    prefix = "r" if "\\" in doc else ""
    pad = " " * indent
    out = [pad + prefix + '"""' + lines[0]]
    for line in lines[1:]:
        out.append(pad + line if line else "")
    if all(lines) and not lines[-1].endswith('"'):
        # One paragraph: the closing quotes end its last line.
        out[-1] += '"""'
    else:
        out.append(pad + '"""')
    return out


def docstring_expr(body: list[ast.stmt]) -> ast.Expr | None:
    if body and isinstance(body[0], ast.Expr):
        value = body[0].value
        if isinstance(value, ast.Constant) and isinstance(value.value, str):
            return body[0]
    return None


def runtime_doc(obj: object) -> str | None:
    doc = getattr(obj, "__doc__", None)
    if not isinstance(doc, str) or not doc.strip():
        return None
    return english_part(doc.strip("\n"))


def member_doc(cls: type, name: str) -> str | None:
    if name == "__init__":
        return None
    member = inspect.getattr_static(cls, name)
    if isinstance(member, cls):
        # A value of an enumeration has the docstring of its class.
        return None
    if isinstance(member, (staticmethod, classmethod)):
        member = member.__func__
    if name.startswith("__") and name.endswith("__") and type(member).__name__ != "method_descriptor":
        return None
    return runtime_doc(member)


class Edit:
    def __init__(self, start: int, end: int, lines: list[str], label: str):
        self.start, self.end, self.lines, self.label = start, end, lines, label


def plan(node: ast.ClassDef | ast.FunctionDef, doc: str | None, is_class: bool, label: str) -> Edit | None:
    indent = node.col_offset + 4
    body = node.body
    old = docstring_expr(body)
    if old is None and doc is None:
        return None
    new = format_doc(doc, indent) if doc is not None else []
    if old is not None:
        if not new and len(body) == 1:
            new = [" " * indent + "..."]
        return Edit(old.lineno - 1, old.end_lineno, new, label)
    first = body[0]
    if first.col_offset != node.col_offset + 4:
        # ``def f(...) -> T: ...`` on its header line: the docstring replaces ``...``.
        if not (
            len(body) == 1
            and isinstance(first, ast.Expr)
            and isinstance(first.value, ast.Constant)
            and first.value.value is Ellipsis
        ):
            raise ValueError(f"{label}: body on the header line")
        return Edit(first.lineno - 1, first.lineno, [HEADER] + new, label)
    start = first.lineno - 1
    decorators = getattr(first, "decorator_list", [])
    if decorators:
        start = min(d.lineno for d in decorators) - 1
    return Edit(start, start, new + ([""] if is_class else []), label)


def plan_file(path: Path, module: object, functions_only: bool) -> tuple[list[str], list[Edit], list[str]]:
    text = path.read_text(encoding="utf-8")
    lines = text.split("\n")
    tree = ast.parse(text)
    edits: list[Edit] = []
    notes: list[str] = []

    def walk(body: list[ast.stmt], owner: object, owner_name: str | None) -> None:
        seen: set[str] = set()
        for index, node in enumerate(body):
            if isinstance(node, ast.FunctionDef):
                label = node.name if owner_name is None else f"{owner_name}.{node.name}"
                if node.name in seen:
                    doc = None
                else:
                    seen.add(node.name)
                    try:
                        doc = (
                            runtime_doc(getattr(owner, node.name))
                            if owner_name is None
                            else member_doc(owner, node.name)
                        )
                    except AttributeError:
                        notes.append(f"{path.name}: {label} is not in the module")
                        continue
                edit = plan(node, doc, False, label)
                if edit is not None:
                    edits.append(edit)
            elif (
                owner_name is not None
                and isinstance(node, ast.AnnAssign)
                and isinstance(node.target, ast.Name)
                and docstring_expr(body[index + 1 : index + 2]) is not None
            ):
                label = f"{owner_name}.{node.target.id}"
                try:
                    doc = member_doc(owner, node.target.id)
                except AttributeError:
                    notes.append(f"{path.name}: {label} is not in the module")
                    continue
                if doc is not None:
                    expr = body[index + 1]
                    edits.append(Edit(expr.lineno - 1, expr.end_lineno, format_doc(doc, node.col_offset), label))

    walk(tree.body, module, None)
    if not functions_only:
        for node in tree.body:
            if not isinstance(node, ast.ClassDef):
                continue
            cls = getattr(module, node.name, None)
            if cls is None:
                continue
            edit = plan(node, runtime_doc(cls), True, node.name)
            if edit is not None:
                edits.append(edit)
            walk(node.body, cls, node.name)
    for edit in edits:
        if edit.lines and edit.lines[0] == HEADER:
            header = lines[edit.start]
            if not header.endswith(": ..."):
                raise ValueError(f"{path.name}: {edit.label}: unexpected one-line definition")
            edit.lines[0] = header[: -len(" ...")]
    return lines, edits, notes


def module_doc_edit(path: Path, module_name: str) -> Edit | None:
    """The module docstring of a stub, if the extension module writes it."""
    native = importlib.import_module(f"{PACKAGE}._native")
    short = module_name[len(PACKAGE) + 1 :].replace(".", "_") or "package"
    source = getattr(native, f"_doc_{short}", None)
    if source is None:
        return None
    doc = runtime_doc(source)
    tree = ast.parse(path.read_text(encoding="utf-8"))
    old = docstring_expr(tree.body)
    if old is None:
        return None
    new = format_doc(doc, 0) if doc is not None else []
    return Edit(old.lineno - 1, old.end_lineno, new, "module docstring")


def module_files(package_dir: Path) -> list[tuple[Path, str]]:
    """(stub, module name) for every stub of a package module."""
    out = []
    for path in sorted(package_dir.rglob("*.pyi")):
        rel = path.relative_to(package_dir)
        if rel.parts[0] == "_stubs" or rel.name == "_native.pyi":
            continue
        parts = [PACKAGE, *rel.with_suffix("").parts]
        if parts[-1] == "__init__":
            parts.pop()
        out.append((path, ".".join(parts)))
    return out


def drop_blank_before_class_doc(lines: list[str]) -> int:
    dropped, index = 0, 0
    while index + 2 < len(lines):
        if (
            re.match(r"class \w+(\(.*\))?:$", lines[index])
            and lines[index + 1] == ""
            and re.match(r'    r?"""', lines[index + 2])
        ):
            del lines[index + 1]
            dropped += 1
        else:
            index += 1
    return dropped


def stub_files(package_dir: Path) -> list[tuple[Path, str, bool]]:
    """(stub, module to read, functions only) for every stub that this tool keeps."""
    out = [
        (path, f"{PACKAGE}._native", False)
        for path in sorted((package_dir / "_stubs").glob("*.pyi"))
        if path.stem != "__init__"
    ]
    for path, module_name in module_files(package_dir):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        if any(isinstance(node, ast.FunctionDef) for node in tree.body):
            out.append((path, module_name, True))
    return out


def colon_properties(native: object) -> list[str]:
    """Property docstrings whose first sentence holds a colon."""
    out = []
    for cname, cls in sorted(vars(native).items()):
        if not inspect.isclass(cls):
            continue
        for name, member in sorted(vars(cls).items()):
            if type(member).__name__ not in ("getset_descriptor", "member_descriptor", "property"):
                continue
            first = (member.__doc__ or "").strip().split("\n\n")[0]
            plain = re.sub(r"``.*?``", "", first.replace("\n", " "))
            if ":" in plain.split(". ")[0]:
                out.append(f"{cname}.{name}: the first sentence holds a colon")
    return out


def run(package_dir: Path = PACKAGE_DIR, write: bool = False) -> list[str]:
    """Check (or rewrite) every stub; return the differences found."""
    problems: list[str] = []
    for path, module_name in module_files(package_dir):
        edit = module_doc_edit(path, module_name)
        if edit is None:
            continue
        lines = path.read_text(encoding="utf-8").split("\n")
        if lines[edit.start : edit.end] != edit.lines:
            problems.append(f"{path.relative_to(package_dir).as_posix()}: {edit.label}")
            lines[edit.start : edit.end] = edit.lines
            if write:
                with open(path, "w", encoding="utf-8", newline="\n") as handle:
                    handle.write("\n".join(lines))
    for path, module_name, functions_only in stub_files(package_dir):
        module = importlib.import_module(module_name)
        lines, edits, _notes = plan_file(path, module, functions_only)
        changed = 0
        for edit in sorted(edits, key=lambda e: (e.start, e.end), reverse=True):
            if lines[edit.start : edit.end] != edit.lines:
                changed += 1
                problems.append(f"{path.relative_to(package_dir).as_posix()}: {edit.label}")
                lines[edit.start : edit.end] = edit.lines
        if not functions_only:
            changed += drop_blank_before_class_doc(lines)
        if changed and write:
            with open(path, "w", encoding="utf-8", newline="\n") as handle:
                handle.write("\n".join(lines))
    problems.extend(colon_properties(importlib.import_module(f"{PACKAGE}._native")))
    return sorted(problems)


def main(argv: list[str]) -> int:
    if "-h" in argv or "--help" in argv:
        print(__doc__)
        return 0
    write = "--write" in argv
    package_dir = PACKAGE_DIR
    if "--package-dir" in argv:
        package_dir = Path(argv[argv.index("--package-dir") + 1])
    problems = run(package_dir, write)
    for problem in problems:
        print(problem)
    if write:
        left = run(package_dir)
        for problem in left:
            print("left:", problem)
        return 1 if left else 0
    print(f"{len(problems)} difference(s)")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
