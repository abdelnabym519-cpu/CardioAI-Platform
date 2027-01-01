"""Cloud-only ECGFounder -> ONNX export script (Kaggle / Google Colab).

NOT part of the local runtime: imports torch/onnx only inside main() so
local pytest/ruff/mypy stay clean without PyTorch installed. The upstream
Net1D architecture is imported from a local clone of
PKUDigitalHealth/ECGFounder (MIT) via --upstream-dir; no upstream code is
vendored into this repository.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

# Verified against official HF checkpoints (PyTorch 2.11.0+cpu, 509 tensors).
NET1D_CONSTANTS: dict[str, Any] = {
    "base_filters": 64,
    "ratio": 1,
    "filter_list": [64, 160, 160, 400, 400, 1024, 1024],
    "m_blocks_list": [2, 2, 2, 3, 3, 4, 4],
    "kernel_size": 16,
    "stride": 2,
    "groups_width": 16,
    "n_classes": 150,
}


def extract_state_dict(obj: Any) -> Any:
    """Accept a pure state_dict or a {"state_dict": ...} wrapper."""
    if isinstance(obj, dict) and "state_dict" in obj and isinstance(obj["state_dict"], dict):
        return obj["state_dict"]
    return obj


def strip_numpy_scalar_metadata(state: Any) -> dict[str, Any]:
    """Opt-in helper: keep tensor values only, drop numpy scalar metadata.

    Raw HF checkpoints may embed numpy.core.multiarray.scalar entries that
    weights_only=True rejects. Only invoked with --allow-numpy-scalar-metadata.
    """
    import torch  # type: ignore[import-untyped]

    state = extract_state_dict(state)
    return {k: v for k, v in state.items() if isinstance(v, torch.Tensor)}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def discover_label_table(checkpoint_dir: Path) -> dict[str, Any]:
    """Print any adjacent label-ordering evidence; never guess missing names."""
    found: dict[str, Any] = {}
    for pat in ("*.json", "*.csv", "*.txt", "README.md", "config.json"):
        for f in sorted(checkpoint_dir.glob(pat)):
            found[f.name] = f"present ({f.stat().st_size} bytes)"
    return found


class _DualOutputWrapper:  # built dynamically with torch in main(); see below
    pass


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--variant", choices=["12_lead", "1_lead"], default="12_lead")
    p.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
        help="Path to ECGFounder .pth checkpoint (HF: PKUDigitalHealth/ECGFounder)",
    )
    p.add_argument(
        "--upstream-dir",
        type=Path,
        required=True,
        help="Local clone of https://github.com/PKUDigitalHealth/ECGFounder (MIT)",
    )
    p.add_argument("--output-dir", type=Path, default=Path("models/ecg"))
    p.add_argument("--opset", type=int, default=17)
    p.add_argument(
        "--use-bn", action="store_true", help="Net1D use_bn (upstream eval default True)"
    )
    p.add_argument(
        "--use-do",
        action="store_true",
        help="Net1D use_do. Default OFF: HF checkpoints trained with "
        "use_do=False (eval() disables dropout regardless).",
    )
    p.add_argument(
        "--allow-numpy-scalar-metadata",
        action="store_true",
        help="Opt-in: if weights_only load fails on numpy scalar metadata, "
        "reload and strip to a tensor-only state_dict.",
    )
    p.add_argument(
        "--export-embeddings",
        action="store_true",
        help='Dual outputs ["logits", "embedding"] via return_features',
    )
    p.add_argument(
        "--quantize-int8",
        action="store_true",
        help="EXPERIMENTAL ONLY: INT8 dynamic quantization. NOT the default; "
        "do not ship until benchmarked on PTB-XL folds 9-10.",
    )
    p.add_argument(
        "--summary-out",
        type=Path,
        default=None,
        help="Where to write the manifest JSON fragment (default: stdout)",
    )
    args = p.parse_args(argv)

    import onnx  # type: ignore[import-untyped]
    import torch  # type: ignore[import-untyped]

    sys.path.insert(0, str(args.upstream_dir))
    from net1d import Net1D  # type: ignore[import-not-found]

    try:
        raw_state = torch.load(str(args.checkpoint), map_location="cpu", weights_only=True)
        state = extract_state_dict(raw_state)
    except Exception:
        if not args.allow_numpy_scalar_metadata:
            raise
        raw_state = torch.load(str(args.checkpoint), map_location="cpu", weights_only=False)
        state = strip_numpy_scalar_metadata(raw_state)
        print("stripped numpy scalar metadata -> tensor-only state_dict")
    print("checkpoint keys:", sorted(state.keys())[:20], "... total", len(state))
    labels_found = discover_label_table(args.checkpoint.parent)
    print("adjacent label/config files:", json.dumps(labels_found, indent=2))

    in_channels = 12 if args.variant == "12_lead" else 1
    model = Net1D(
        in_channels=in_channels,
        use_bn=args.use_bn,
        use_do=args.use_do,
        return_features=args.export_embeddings,
        **NET1D_CONSTANTS,
    )
    model.load_state_dict(state)
    model.eval()

    dummy = torch.randn(1, in_channels, 5000)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    out_name = "ecgfounder_12lead.onnx" if args.variant == "12_lead" else "ecgfounder_1lead.onnx"
    out_path = args.output_dir / out_name
    with torch.no_grad():
        torch.onnx.export(
            model,
            dummy,
            str(out_path),
            input_names=["input"],
            output_names=["logits", "embedding"] if args.export_embeddings else ["logits"],
            opset_version=args.opset,
            dynamo=False,
            dynamic_axes={"input": {0: "batch"}},
        )
    onnx.checker.check_model(str(out_path))

    import onnxruntime as ort

    sess = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
    with torch.no_grad():
        torch_out = model(dummy)
        torch_logits = torch_out[0] if isinstance(torch_out, (tuple, list)) else torch_out
    ort_out = sess.run(None, {"input": dummy.numpy()})[0]
    max_diff = float(abs(ort_out - torch_logits.numpy()).max())
    print(f"parity max_abs_diff={max_diff:.3e} (requirement < 1e-4)")
    if max_diff >= 1e-4:
        raise SystemExit("PARITY CHECK FAILED")

    if args.quantize_int8:
        from onnxruntime.quantization import QuantType, quantize_dynamic  # type: ignore[import-untyped]

        qpath = args.output_dir / (out_path.stem + "_int8.onnx")
        quantize_dynamic(str(out_path), str(qpath), weight_type=QuantType.QInt8)
        print(f"INT8 (experimental, unbenchmarked): {qpath}")

    fragment = {
        "variant": args.variant,
        "onnx_file": out_name,
        "sha256": sha256_file(out_path),
        "opset": args.opset,
        "parity_max_abs_diff": max_diff,
        "adjacent_files": labels_found,
        "label_indices": None,
        "note": "label_indices stay null until a 150-class ordering table is verified.",
    }
    text = json.dumps(fragment, indent=2)
    if args.summary_out:
        args.summary_out.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
