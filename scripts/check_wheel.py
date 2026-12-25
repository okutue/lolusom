"""Checks that an install file is fit to give to others. Used by release.sh.

    python scripts/check_wheel.py windows|linux|macos USER_NAME
"""

import sys
import zipfile
from pathlib import Path

system, user = sys.argv[1:]
root = Path(__file__).resolve().parent.parent
folder = root / "dist"
paths = {f"{users}{slash}{user}" for users in ("users", "home") for slash in "\\/"} | {str(root), root.as_posix()}
wheel = max(folder.glob({"windows": "*win_amd64.whl", "linux": "*manylinux*.whl", "macos": "*macosx*.whl"}[system]), key=lambda f: f.stat().st_mtime)
problems = []
with zipfile.ZipFile(wheel) as files:
    names = files.namelist()
    for name in names:
        content = files.read(name).lower()
        found = sum(content.count(path.lower().encode()) for path in paths)
        if found:
            problems.append(f"{name} has a path of this computer {found} times")
        if "__pycache__" in name:
            problems.append(f"{name} should not be in it")
    for licence in ("LICENSE-MIT", "LICENSE-APACHE", "THIRD-PARTY-LICENCES.txt"):
        if not any(name.endswith(licence) for name in names):
            problems.append(f"{licence} is not in it")
print(f"{wheel.name}: {wheel.stat().st_size / 1e6:.1f} MB, " + ("fit to give to others" if not problems else "NOT fit"))
sys.exit("\n".join(problems) or 0)
