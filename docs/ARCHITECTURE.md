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
| ID | Product | Target function | Status |
|---|---|---|---|
| 01 | cardio-ecg | Arrhythmia Detection | target |
| 02 | cardio-ecg | Atrial Fibrillation Detection | target |
| 03 | cardio-ecg | Myocardial Infarction Detection | target |
| 04 | cardio-ecg | Myocardial Ischemia Detection | target |
| 05 | cardio-ecg | Conduction Disorders Detection | target |
| 06 | cardio-ecg | QT Prolongation Assessment | target |
| 07 | cardio-ecg | Electrical Age Estimation | target |
| 08 | cardio-ecg | Silent Cardiac Disease Indicators | target |
| 09 | cardio-muscle | Heart Failure Assessment | target |
| 10 | cardio-muscle | Ejection Fraction Estimation | target |
| 11 | cardio-muscle | Cardiomyopathy Detection | target |
| 12 | cardio-muscle | Hypertrophic Cardiomyopathy (HCM) | target |
| 13 | cardio-muscle | Dilated Cardiomyopathy (DCM) | target |
| 14 | cardio-muscle | Myocarditis Detection | target |
| 15 | cardio-muscle | Cardiac Amyloidosis Detection | target |
| 16 | cardio-muscle | Right Ventricular Assessment | target |
| 17 | cardio-valves | Aortic Stenosis | target |
| 18 | cardio-valves | Mitral Regurgitation | target |
| 19 | cardio-valves | Aortic Regurgitation | target |
| 20 | cardio-valves | Mitral Stenosis | target |
| 21 | cardio-valves | Tricuspid Valve Diseases | target |
| 22 | cardio-valves | General Valve Assessment | target |
| 23 | cardio-coronary | Coronary Artery Disease (CAD) | target |
| 24 | cardio-coronary | Coronary Artery Calcium (CAC) | target |
| 25 | cardio-coronary | Coronary Plaque Assessment | target |
| 26 | cardio-coronary | Coronary Artery Stenosis | target |
| 27 | cardio-coronary | Myocardial Ischemia | target |
| 28 | cardio-coronary | Pulmonary Artery Hypertension | target |
| 29 | cardio-echo | Echocardiographic View Classification | target |
| 30 | cardio-echo | Cardiac Segmentation | target |
| 31 | cardio-echo | Chamber Analysis | target |
| 32 | cardio-echo | Wall Motion Analysis | target |
| 33 | cardio-echo | Myocardial Strain | target |
| 34 | cardio-echo | 3D Cardiac Reconstruction | target |
| 35 | cardio-echo | Fetal Echocardiography | target |
| 36 | cardio-mri | Cardiac MRI Segmentation | target |
| 37 | cardio-mri | Myocardial Scar Detection | target |
| 38 | cardio-mri | Cardiac Tissue Characterization | target |
| 39 | cardio-ct | Cardiac CT Analysis | target |
| 40 | cardio-ct | Coronary CT Angiography (CCTA) | target |
| 41 | cardio-ct | Aortic Aneurysm Assessment | target |
| 42 | cardio-ct | Congenital Heart Defect Assessment | target |
| 43 | cardio-sounds-monitoring | Heart Murmur Detection | target |
| 44 | cardio-sounds-monitoring | Heart Sound Classification | target |
| 45 | cardio-sounds-monitoring | Wearable Cardiac Monitoring | target |
| 46 | cardio-sounds-monitoring | Holter Analysis | target |
| 47 | cardio-sounds-monitoring | Heart Rate Variability (HRV) | target |
| 48 | cardio-sounds-monitoring | Cardiac Monitoring Event Detection | target |
|---|---|---|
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
