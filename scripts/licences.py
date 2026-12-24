"""Writes the licences of all Rust packages in the Python package to one file.

    python scripts/licences.py THIRD-PARTY-LICENCES.txt x86_64-unknown-linux-gnu [cargo options]
"""

import html
import json
import re
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

out, target, *options = sys.argv[1:]
root = Path(__file__).parent.parent
run = ["cargo", "metadata", "--format-version", "1", "--locked", "--filter-platform", target, *options]
run += ["--manifest-path", str(root / "crates/python/Cargo.toml")]
found = json.loads(subprocess.run(run, check=True, capture_output=True, encoding="utf-8").stdout)
packages = {package["id"]: package for package in found["packages"]}
nodes = {node["id"]: node for node in found["resolve"]["nodes"]}

# What ends up in the package: not what only tests or build scripts need.
todo, used = [found["resolve"]["root"]], set()
while todo:
    at = todo.pop()
    if at in used:
        continue
    used.add(at)
    todo += [dep["pkg"] for dep in nodes[at]["deps"] if any(kind["kind"] is None for kind in dep["dep_kinds"])]

texts, without = defaultdict(list), []
for package in sorted((packages[id] for id in used), key=lambda p: (p["name"], p["version"])):
    if package["source"] is None:
        continue  # Our own.
    name = f"{package['name']} {package['version']} ({package['license'] or 'see the text'})"
    folder = Path(package["manifest_path"]).parent
    files = [f for f in sorted(folder.rglob("*")) if f.is_file() and f.name.upper().startswith(("LICEN", "COPYING", "NOTICE"))]
    for file in files:
        text = file.read_text(encoding="utf-8", errors="replace").replace("\r\n", "\n").strip()
        if text and name not in texts[text]:
            texts[text].append(name)
    if not files:
        without.append(f"{name}: {package['repository'] or 'no address given'}")

line = "=" * 80
parts = ["lolusom contains the packages below, each under its own licence."]
parts += [f"{line}\n" + "\n".join(names) + f"\n{line}\n\n{text}" for text, names in texts.items()]
if without:
    parts.append(f"{line}\nThese come without a text of their licence:\n{line}\n\n" + "\n".join(without))

# The standard library of Rust is in the package too, and Rust comes with a page of its licences.
toolchain = subprocess.run(["rustc", "--print", "sysroot"], check=True, capture_output=True, encoding="utf-8").stdout.strip()
page = Path(toolchain) / "share/doc/rust/COPYRIGHT-library.html"
if not page.exists():
    sys.exit(f"{page} is missing: install Rust with its documentation")
text = re.sub(r"(?is)<(style|script|head)\b.*?</\1>", "", page.read_text(encoding="utf-8"))
text = re.sub(r"\n\s*\n\s*", "\n\n", html.unescape(re.sub(r"<[^>]+>", "", text))).strip()
parts.append(f"{line}\nThe standard library of Rust (MIT OR Apache-2.0), and what it contains\n{line}\n\n{text}")
Path(out).write_text("\n\n".join(parts) + "\n", encoding="utf-8", newline="\n")
print(f"{out}: {len(used)} packages, {len(texts)} texts, {len(without)} without")
