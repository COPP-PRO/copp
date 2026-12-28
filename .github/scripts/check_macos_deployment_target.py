"""Check that a packaged macOS SDK runs on the macOS version it is built for.

Usage: check_macos_deployment_target.py <SDK directory>

Every dynamic and static library in the SDK records the oldest macOS version
it supports. None of them may require a newer version than the one given by
MACOSX_DEPLOYMENT_TARGET.
"""

import os
from pathlib import Path
import re
import subprocess
import sys


# `otool -l` prints the version in one of two load commands: LC_BUILD_VERSION
# (`minos`) or, for older targets, LC_VERSION_MIN_MACOSX (`version`). Lines
# such as `libcopp.a(member.o):` name the object that follows.
ENTRY = re.compile(
    r"^(?P<name>\S.*):[ \t]*$"
    r"|cmd LC_(?:BUILD_VERSION|VERSION_MIN_MACOSX)\s+cmdsize \d+\s+"
    r"(?:platform \S+\s+)?(?:minos|version)\s+(?P<version>\d+(?:\.\d+)*)",
    re.MULTILINE,
)


def parse_version(text):
    parts = [int(part) for part in text.split(".")]
    return tuple(parts + [0] * (3 - len(parts)))


def minimum_versions(otool_output):
    """Return the (object name, minimum macOS version) pairs in the output."""
    name = ""
    found = []
    for match in ENTRY.finditer(otool_output):
        if match.group("name"):
            name = match.group("name")
        else:
            found.append((name, match.group("version")))
    return found


def check_library(path, otool_output, target):
    """Return the recorded versions of one library and its list of errors."""
    found = minimum_versions(otool_output)
    errors = [
        f"{name or path} requires macOS {version}, newer than {target}"
        for name, version in found
        if parse_version(version) > parse_version(target)
    ]
    # Some objects of a static library may carry no version. A dynamic library
    # always has one.
    if not found and path.suffix == ".dylib":
        errors.append(f"{path} records no minimum macOS version")
    return {version for _, version in found}, errors


def main():
    if len(sys.argv) != 2:
        sys.exit("Usage: check_macos_deployment_target.py <SDK directory>")
    target = os.environ.get("MACOSX_DEPLOYMENT_TARGET", "")
    if not re.fullmatch(r"\d+(\.\d+){0,2}", target):
        sys.exit(f"Invalid MACOSX_DEPLOYMENT_TARGET: {target!r}")

    prefix = Path(sys.argv[1])
    libraries = sorted(
        path for path in prefix.rglob("*")
        if path.is_file() and path.suffix in {".a", ".dylib"}
    )
    if not libraries:
        sys.exit(f"No macOS library found in {prefix}")

    versions = set()
    errors = []
    for path in libraries:
        output = subprocess.check_output(
            ["xcrun", "otool", "-l", str(path)], text=True, errors="replace"
        )
        recorded, failures = check_library(path, output, target)
        versions |= recorded
        errors += failures
        shown = ", ".join(sorted(recorded, key=parse_version)) or "none"
        print(f"{path}: minimum macOS {shown} (target {target})")
    if not versions:
        errors.append(f"No library in {prefix} records a minimum macOS version")
    if errors:
        sys.exit("\n".join(errors))


if __name__ == "__main__":
    main()
