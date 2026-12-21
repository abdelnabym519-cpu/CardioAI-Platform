# CardioAI Platform — Architecture (Phase 00)

> Status: foundation only. **No model is implemented, no inference endpoint is
> exposed, and nothing here is clinically validated.** Academic graduation project.

## Context & constraints
- Target hardware: Windows 10/11, Intel CPU, ~16 GB RAM, integrated graphics, **no NVIDIA GPU, no CUDA**.
- Consequence: CPU-first ONNX Runtime execution (`CPUExecutionProvider` only), bounded threads
  (default 4 intra / 1 inter), small-batch/single-study inference. No microservices/Kubernetes —
  a modular monolith keeps a 16 GB laptop workable and the codebase reviewable by one team.

## Layers & dependency rules (enforced by `tests/test_architecture.py`)
```
api/          FastAPI app factory; maps CardioAIError -> HTTP. No model logic.
products/*    8 product packages. Future: preprocessor/postprocessor per target function.
inference/    Shared contracts (Preprocessor/Postprocessor/ModelRunner) + OnnxCpuRunner.
models/       Registry schemas + fail-closed loading (verified + sha256 gate).
domain/       Pure catalog & types. No fastapi/onnxruntime/pydantic imports allowed.
config.py, logging_config.py, exceptions.py  Cross-cutting primitives.
```
Rule: dependencies point **downward and inward** only (`api -> products/inference -> models/domain`).
`domain` imports nothing outward. A new model = 1 registry entry + product pre/post processors;
unrelated products are untouched (open/closed via `ModelRunner` protocol).

## The eight products — 48 target functions (NOT implemented)
| Product | Target function | Status |
|---|---|---|
| cardio-ecg | ECG-01 rhythm classification (sinus vs non-sinus) | target |
| cardio-ecg | ECG-02 atrial fibrillation screening | target |
| cardio-ecg | ECG-03 PR/QRS/QT interval measurement support | target |
| cardio-ecg | ECG-04 conduction abnormality flagging (bundle branch patterns) | target |
| cardio-ecg | ECG-05 ischemia-pattern flagging for clinician review | target |
| cardio-ecg | ECG-06 signal quality / artifact detection | target |
| cardio-ecg | ECG-07 heart rate variability (HRV) analysis support | target |
| cardio-ecg | ECG-08 premature beat / ectopic beat detection support | target |
| cardio-muscle | MUSC-01 myocardial strain estimation support | target |
| cardio-muscle | MUSC-02 wall-motion abnormality flagging | target |
| cardio-muscle | MUSC-03 ventricular hypertrophy pattern support | target |
| cardio-muscle | MUSC-04 scar/fibrosis pattern flagging (imaging adjunct) | target |
| cardio-muscle | MUSC-05 contractility index estimation support | target |
| cardio-muscle | MUSC-06 regional function asymmetry scoring | target |
| cardio-muscle | MUSC-07 mechanical dyssynchrony flagging support | target |
| cardio-muscle | MUSC-08 myocardial work index estimation support | target |
| cardio-valves | VALV-01 aortic stenosis severity support | target |
| cardio-valves | VALV-02 mitral regurgitation severity support | target |
| cardio-valves | VALV-03 aortic regurgitation severity support | target |
| cardio-valves | VALV-04 mitral stenosis severity support | target |
| cardio-valves | VALV-05 tricuspid regurgitation severity support | target |
| cardio-valves | VALV-06 valve calcification / leaflet mobility flagging | target |
| cardio-coronary | COR-01 coronary calcium burden estimation (CT adjunct) | target |
| cardio-coronary | COR-02 stenosis location flagging (CTA adjunct) | target |
| cardio-coronary | COR-03 plaque burden estimation support | target |
| cardio-coronary | COR-04 vessel segmentation support | target |
| cardio-coronary | COR-05 dominant lesion prioritization for review | target |
| cardio-coronary | COR-06 anatomical variant flagging | target |
| cardio-echo | ECHO-01 LVEF estimation support | target |
| cardio-echo | ECHO-02 chamber dimension measurement support | target |
| cardio-echo | ECHO-03 diastolic function grading support | target |
| cardio-echo | ECHO-04 pericardial effusion flagging | target |
| cardio-echo | ECHO-05 view classification (standard echo views) | target |
| cardio-echo | ECHO-06 image quality / foreshortening detection | target |
| cardio-echo | ECHO-07 global longitudinal strain (GLS) estimation support | target |
| cardio-mri | MRI-01 ventricular volume measurement support | target |
| cardio-mri | MRI-02 LVEF/Mass estimation support (CMR) | target |
| cardio-mri | MRI-03 late gadolinium enhancement flagging support | target |
| cardio-ct | CT-01 coronary calcium scoring support | target |
| cardio-ct | CT-02 aortic dimension measurement support | target |
| cardio-ct | CT-03 pulmonary embolism flagging support (CTA adjunct) | target |
| cardio-ct | CT-04 cardiac chamber volume estimation support | target |
| cardio-sounds-monitoring | SND-01 heart sound murmur flagging (phonocardiogram) | target |
| cardio-sounds-monitoring | SND-02 S1/S2 segmentation support | target |
| cardio-sounds-monitoring | SND-03 arrhythmia event flagging from monitoring streams | target |
| cardio-sounds-monitoring | SND-04 heart-rate trend / tachy-brady episode flagging | target |
| cardio-sounds-monitoring | SND-05 signal quality / noise detection | target |
| cardio-sounds-monitoring | SND-06 multi-source alert prioritization support | target |
|---|---|---|

## Runtime flow (future, once a verified model exists)
`HTTP -> validate -> Preprocessor -> OnnxCpuRunner (CPU EP) -> Postprocessor -> labeled result + ExecutionMetadata`.
Every result carries model_id/version/provider/latency — no silent, untraceable outputs.

## Architecture decisions (ADR summary)
| # | Decision | Rationale | Rejected alternative |
|---|---|---|---|
| A1 | Modular monolith, Python 3.11 | 16 GB CPU laptop; single deployable; one team | Microservices (ops overhead, no benefit yet) |
| A2 | ONNX + CPUExecutionProvider only | Hardware has no CUDA; ONNX is portable & inspectable | PyTorch-native serving (GPU assumptions) |
| A3 | Fail-closed model loading | Provenance/license integrity is a hard requirement | "Load whatever file exists" |
| A4 | Registry as data (JSON), not code | Auditable diffs; empty in Phase 00 by design | Hard-coded model paths in products |
| A5 | Protocols for pre/postprocessing | Each modality differs; runner stays generic | One god-pipeline per product |

## Scale-out path (only if measured need): extract a product behind the same
`ModelRunner` contract; contracts are transport-agnostic so extraction is mechanical.
