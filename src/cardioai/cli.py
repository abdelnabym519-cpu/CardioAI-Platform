"""Minimal CLI: `cardioai health` / `cardioai catalog` (no model execution in Phase 00)."""

from __future__ import annotations

import argparse
import json

from .domain.catalog import CATALOG, catalog_summary


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="cardioai")
    p.add_argument("command", choices=["health", "catalog"])
    args = p.parse_args(argv)
    if args.command == "health":
        print(json.dumps({"status": "ok", "models_loaded": 0}))
    else:
        print(json.dumps({p.value: list(f) for p, f in CATALOG.items()}, indent=2))
        print(json.dumps(catalog_summary()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
