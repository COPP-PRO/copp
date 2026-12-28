"""Stage the C or C++ SDK documentation from the checkout used for the build."""

import os
from pathlib import Path
import re
import shutil
import sys


def package_docs(binding, prefix):
    root = Path.cwd()
    source = Path("bindings") / binding
    commit = os.environ["GITHUB_SHA"]
    readmes = {
        Path("README.md"): "README.md",
        source / "README.md": f"{binding.upper()}-README.md",
    }
    shutil.copy2("LICENSE", prefix)
    shutil.copy2("CHANGELOG.md", prefix)
    shutil.copytree(source / "examples", prefix / "examples", dirs_exist_ok=True)

    def sdk_link(match):
        # Keep bundled documents and examples usable offline. All other links
        # refer to the exact revision used to build this SDK.
        # The Doxygen homepage links to GitHub because the HTML is built
        # outside the source tree. Resolve these URLs from the repository root.
        base = root if match.group("repo") else readme.parent
        target = (base / match.group("path")).resolve(strict=True).relative_to(root)
        if target in readmes:
            return readmes[target]
        if target in (Path("LICENSE"), Path("CHANGELOG.md")):
            return target.name
        if target == source / "examples" or source / "examples" in target.parents:
            return target.relative_to(source).as_posix()
        kind = "tree" if target.is_dir() else "blob"
        return f"https://github.com/COPP-PRO/copp/{kind}/{commit}/{target.as_posix()}"

    for readme, name in readmes.items():
        text = readme.read_text(encoding="utf-8")
        text = re.sub(
            r"(?<=\]\()(?P<repo>https://github\.com/COPP-PRO/copp/(?:tree|blob)/main/)?"
            r"(?P<path>[\w./-]+)(?=[)#])",
            sdk_link,
            text,
        )
        (prefix / name).write_text(text, encoding="utf-8")


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] not in ("c", "cpp"):
        raise SystemExit("Usage: package_sdk_docs.py {c|cpp} INSTALL_PREFIX")
    package_docs(sys.argv[1], Path(sys.argv[2]))
