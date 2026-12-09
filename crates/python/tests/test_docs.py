"""The documentation covers the public API, and its examples run."""

import importlib
import inspect
import re
from pathlib import Path

import pytest

import kanok

DOCS = Path(__file__).resolve().parents[3] / "docs"
pytestmark = pytest.mark.skipif(not DOCS.is_dir(), reason="needs the repository")
MODULES = [
    "kanok",
    "kanok.bayes_opt",
    "kanok.cluster",
    "kanok.decomposition",
    "kanok.ensemble",
    "kanok.gaussian_process",
    "kanok.lightgbm",
    "kanok.linear_model",
    "kanok.manifold",
    "kanok.random_projection",
    "kanok.retrieval",
    "kanok.svm",
    "kanok.tree",
    "kanok.xgboost",
]
CLASSES = [n for n in kanok.__all__ if inspect.isclass(getattr(kanok, n))]


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def test_every_public_name_is_listed():
    listed = set(re.findall(r"^   kanok\.([\w.]+)$", _read(DOCS / "api" / "index.md"), flags=re.M))
    listed = {name.split(".")[-1] for name in listed}
    public = {n for m in MODULES for n in importlib.import_module(m).__all__} - {"__version__"}
    assert public <= listed


@pytest.mark.parametrize("name", CLASSES)
def test_every_public_member_has_a_docstring(name):
    cls = getattr(kanok, name)
    assert inspect.getdoc(cls)
    missing = [m for m in dir(cls) if not m.startswith("_") and not inspect.getdoc(getattr(cls, m))]
    assert not missing


@pytest.mark.parametrize("page", sorted(p.name for p in DOCS.glob("guide/*.md")) + ["index.md"])
def test_examples_run(page):
    path = DOCS / page if page == "index.md" else DOCS / "guide" / page
    if page == "gpu.md":
        gpu = pytest.importorskip("kanok_gpu")
        if not gpu.is_available():
            pytest.skip("needs a GPU")
    blocks = re.findall(r"^```python\n(.*?)^```", _read(path), flags=re.M | re.S)
    assert blocks
    exec(compile("\n".join(blocks), str(path), "exec"), {})
