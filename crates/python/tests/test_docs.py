"""The reference and the type hints have everything that the library has, and nothing else."""

import ast
import inspect
import re
from pathlib import Path

import polars as pl
import pytest

import lolusom

ROOT = Path(__file__).parents[3]
REFERENCE = (ROOT / "docs/reference.md").read_text(encoding="utf-8")
HINTS = ast.parse((ROOT / "crates/python/python/lolusom/_core.pyi").read_text(encoding="utf-8"))
NAMES = [name for name in lolusom.__all__ if not name.startswith("_")]


def members(kind: type) -> set[str]:
    return {name for name in vars(kind) if not name.startswith("_")}


def parameters(function) -> list[str]:
    return list(inspect.signature(function).parameters)


def in_code(name: str) -> bool:
    """Whether the reference has this name between backticks or in an example."""
    code = re.findall(r"```.*?```|`[^`\n]+`", REFERENCE, re.S)
    return any(re.search(rf"(?<!\w){re.escape(name)}(?!\w)", part) for part in code)


@pytest.mark.parametrize("name", NAMES)
def test_the_reference_has_every_name(name: str) -> None:
    thing = getattr(lolusom, name)
    needed = [name]
    if inspect.isclass(thing):
        needed += [] if issubclass(thing, Exception) else members(thing)
    else:
        needed += parameters(thing)
    assert [one for one in needed if not in_code(one)] == []


def test_the_hints_are_those_of_the_library() -> None:
    classes = {node.name: node for node in HINTS.body if isinstance(node, ast.ClassDef)}
    functions = {node.name: node for node in HINTS.body if isinstance(node, ast.FunctionDef)}
    for name in NAMES:
        thing = getattr(lolusom, name)
        if inspect.isclass(thing):
            if not issubclass(thing, Exception):
                hinted = {node.name for node in classes[name].body if isinstance(node, ast.FunctionDef)}
                assert {one for one in hinted if not one.startswith("_")} == members(thing), name
        else:
            hinted = functions[name].args
            assert [arg.arg for arg in hinted.args + hinted.kwonlyargs] == parameters(thing), name


def test_the_checks_of_two_profiles_are_all_named() -> None:
    source = (ROOT / "crates/profile/src/drift.rs").read_text(encoding="utf-8")
    checks = set(re.findall(r'"([a-z ]+)"', source.split("pub const CHECKS")[1].split("];")[0])) | {"rows"}
    change = next(node for node in HINTS.body if isinstance(node, ast.ClassDef) and node.name == "ProfileChange")
    what = next(node for node in change.body if isinstance(node, ast.FunctionDef) and node.name == "what")
    assert {node.value for node in ast.walk(what.returns) if isinstance(node, ast.Constant)} == checks
    table = REFERENCE.split("### Two profiles")[1].split("```")[0]
    assert [check for check in sorted(checks) if f"`{check}`" not in table] == []
    limits = {p.name: p.default for p in inspect.signature(lolusom.compare_profiles).parameters.values()}
    for name in ("rows", "nulls", "values", "distinct", "mean", "spread", "scale"):
        assert f"`{name}={limits[name]}`" in table


def test_links_between_the_documents() -> None:
    def anchors(text: str) -> set[str]:
        text = re.sub(r"```.*?```", "", text, flags=re.S)
        titles = re.findall(r"^#+ (.+)$", text, re.M)
        return {re.sub(r"[^\w\- ]", "", title.lower()).replace(" ", "-") for title in titles}

    for file in ("README.md", "docs/reference.md", "docs/usage.md", "SECURITY.md", "CONTRIBUTING.md"):
        text = (ROOT / file).read_text(encoding="utf-8")
        for link in re.findall(r"\]\(([^)\s]+)\)", text):
            link = link.removeprefix("https://github.com/okutue/lolusom/blob/main/")
            if "://" in link:
                continue
            path, _, anchor = link.partition("#")
            # Those of the README are from the root, and the others from their own folder.
            folder = ROOT if (ROOT / path).exists() and path else (ROOT / file).parent
            target = folder / path if path else ROOT / file
            assert target.exists(), (file, link)
            if anchor:
                assert anchor in anchors(target.read_text(encoding="utf-8")), (file, link)


def test_the_new_examples(monkeypatch) -> None:
    monkeypatch.chdir(ROOT)
    for title in ("Other column names in the target", "Two profiles"):
        code = re.search(r"```python\n(.*?)```", REFERENCE.split(f"\n### {title}\n")[1], re.S)[1]
        names = {"lolusom": lolusom, "pl": pl}
        for line in code.splitlines():
            line, _, expected = line.partition("  # ")
            if re.match(r"\w+ = ", line):
                exec(line, names)
            elif expected.strip():
                assert eval(line, names) == ast.literal_eval(expected.strip()), line
