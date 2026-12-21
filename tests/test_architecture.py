"""Architecture boundary guards (fail if layering is violated)."""

import ast
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src/cardioai"


def _imports(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    out = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            out |= {a.name for a in n.names}
        elif isinstance(n, ast.ImportFrom) and n.module:
            out.add(n.module)
    return out


def test_domain_has_no_framework_or_io_imports():
    banned = ("fastapi", "onnxruntime", "pydantic")
    for f in (SRC / "domain").glob("*.py"):
        for imp in _imports(f):
            assert not any(imp == b or imp.startswith(b + ".") for b in banned), f"{f}: {imp}"


def test_no_onnx_files_in_repo():
    root = SRC.parents[2] if (SRC.parents[2] / "pyproject.toml").exists() else SRC.parents[1]
    offenders = [
        f for f in root.rglob("*.onnx") if ".venv" not in f.parts and ".git" not in f.parts
    ]
    assert not offenders, f"model weights must never be committed (Phase 00): {offenders}"
