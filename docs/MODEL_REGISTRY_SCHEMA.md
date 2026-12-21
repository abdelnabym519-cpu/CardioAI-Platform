# Model Registry Schema (v1)

Defined in code by `src/cardioai/models/schemas.py` (`ModelRecord`/`ModelRegistry`, pydantic v2) —
this document must stay in sync with it. Registry file: `models/registry.json`.

| Field | Type | Rules |
|---|---|---|
| model_id | string | `^[a-z0-9][a-z0-9._-]*$`, unique |
| version | string | semver `X.Y.Z` |
| product | string | one of the 8 product ids |
| target_function_ids | string[] | global ids from domain catalog (e.g. `01`, `47`) |
| artifact_path | string | relative, `.onnx` only, no `..` |
| sha256 | string | 64 lowercase hex |
| source | string | upstream origin (recorded, never auto-fetched) |
| license_name / license_url | string | verified per-model; never invented |
| license_class | enum | `permissive-oss` \| `academic-only` \| `unknown` (unknown => never loadable) |
| input_spec / output_spec | {name, shape, dtype} | must match the ONNX graph |
| preprocessing | string | id of preprocessor implemented in this repo |
| labels | string[] | output class labels, in graph order |
| limitations | string | required honesty field: population/dataset/failure modes |
| verification | enum | `unverified` (default) \| `verified` |
| verified_by / verified_on | string/date | required iff `verified` (schema-enforced) |

Example (illustrative shape only — NOT a real model):
```json
{"schema_version": 1, "models": []}
```
