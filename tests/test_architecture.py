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



def _tracked_weight_offenders(root) -> list[str]:
    import subprocess

    suffixes = {".onnx", ".pt", ".pth", ".ckpt", ".bin"}
    try:
        out = subprocess.run(
            ["git", "ls-files"], cwd=root, capture_output=True, text=True, timeout=30
        )
        if out.returncode == 0 and out.stdout.strip():
            return [f for f in out.stdout.splitlines() if Path(f).suffix.lower() in suffixes]
    except Exception:  # noqa: BLE001 - git unavailable: fall back to disk scan
        pass
    return [
        str(f.relative_to(root))
        for f in root.rglob("*")
        if f.is_file()
        and f.suffix.lower() in suffixes
        and ".git" not in f.parts
        and ".venv" not in f.parts
    ]

def test_no_onnx_files_in_repo():
    root = SRC.parents[2] if (SRC.parents[2] / "pyproject.toml").exists() else SRC.parents[1]
    offenders = _tracked_weight_offenders(root)
    assert not offenders, f"model weights must never be committed: {offenders}"
