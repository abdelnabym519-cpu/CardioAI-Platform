# Model Governance

## Principle (non-negotiable)
We **obtain pretrained `.onnx` weight files independently**, copy approved files into
`models/artifacts/` (locally — weights are git-ignored), and independently implement all
surrounding code. We never clone/integrate upstream model projects and never copy their source.

## Lifecycle of a model artifact
1. **Candidate identified** upstream (record exact URL/release/commit in registry `source`).
2. **License verified by a human** — name + URL recorded; `UNKNOWN` license = reject.
3. **Integrity**: sha256 computed locally, recorded in registry; loader re-verifies on every load.
4. **Compatibility check**: input/output specs, opset, CPU EP run on Intel CPU within RAM budget.
5. **Registry entry** added with `verification: unverified` -> reviewed -> `verified`
   (requires `verified_by` + `verified_on`; enforced by schema validator).
6. **Limitations documented** in the record (`limitations` field) — dataset, population, known failure modes.
7. Only then may product preprocessor/postprocessor code be written and tests/fixtures added.

## Prohibitions
No fabricated/placeholder weights, no invented licenses, no clinical-validation claims,
no training/fine-tuning in this platform's scope, no silent registry edits (every change diffs in git).

## Storage layout
```
models/
  registry.json     # committed metadata (starts EMPTY: {"schema_version":1,"models":[]})
  artifacts/        # .onnx files live here locally only; git-ignored except .gitkeep
    <product>/<model_id>-<version>.onnx
```
