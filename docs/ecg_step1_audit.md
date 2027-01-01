# Cardio ECG — Step 1 Scaffold Audit

> **Regulatory notice:** all CardioAI outputs are clinical decision support (CDS)
> only and remain subject to SaMD regulatory requirements (FDA January 2026 CDS
> guidance; EU MDR Rule 11). Nothing here is an independent medical diagnosis.

## Repository state found before this change (branch base `6277a0f`)
Phase 00 foundation (merged PR #1): modular monolith `src/cardioai/{domain,models,
inference,products,api}`, authoritative 48-function catalog, `pyproject.toml`
(canonical deps), `tests/` (14 tests), CI workflow, empty `models/registry.json`.
No `requirements.txt`, no `src/engines/`, no `models/ecg/` existed. All preserved.

## Upstream audit: PKUDigitalHealth/ECGFounder — SUCCEEDED in sandbox
Cloned `--depth 1` to `/tmp/ecgfounder-audit` (audit only; nothing copied into this repo).

Verified directly from upstream files:
- **License:** MIT — `LICENSE` file present ("MIT License, Copyright (c) 2025
  PKUDigitalHealth"); GitHub API SPDX = MIT. Scope covers repo code; no separate
  weights-license statement found.
- **Sampling/window:** `sampling_rate_hz = 500`, `window_seconds = 10`,
  `n_samples = 5000` (dataset.py: `self.fs = 5000 # 5000 = 500Hz * 10s`; ptbxl_eval.py agrees) — for **both** variants.
- **Lead order (12-lead):** `['I','II','III','aVR','aVL','aVF','V1','V2','V3','V4','V5','V6']`
  (upstream `new_leads`; note raw HEEDB order swaps aVF/aVL — reorder required).
- **1-lead:** lead `'I'` only (upstream `new_leads = ['I']`).
- **Preprocessing (mandatory per upstream README):** bandpass filter (50 Hz notch +
  Butterworth 0.67–40 Hz + median baseline removal), resample to 5000 @ 500 Hz,
  z-score normalization (dataset.py `filter_bandpass`, `resample_unequal`, `z_score_normalization`).
- **Net1D:** supports `use_bn`, `use_do`, and `return_features` (net1d.py `Net1D.__init__` signature verified).
- **Input voltage unit:** NOT stated in upstream code → manifest `input_unit: null` (pending).
- **150-class labels:** repo ships only PTB-XL label *vectors* (150-dim) in
  `csv/ptbxl_label.csv` with **no ordering/index table** → `clbbb`,
  `atrial_fibrillation`, `heart_block_keys` left `null`. Deriving indices from
  examples would be guessing; pending Kaggle/Colab inspection of the checkpoint/config.

## License status of related components
| Component | Status | Evidence |
|---|---|---|
| ECGFounder | MIT | LICENSE file in clone + GitHub API SPDX MIT |
| NeuroKit2 (`neuropsychology/NeuroKit`) | MIT | GitHub API license SPDX MIT |
| OS_HRV (`apinzone/OS_HRV`) | MIT | GitHub API license MIT ("ChronOS" alias unconfirmed) |
| BIMSBbioinfo/ECG_age | NO LICENSE | GitHub API license endpoint 404 — all rights reserved; **no code copied**; CLBBB bias gate (-15.18 y) applied independently as a safety rule |

## Still pending (explicitly unverified → `null` in manifest)
`input_unit` (both variants), `sha256` (no weights obtained), all `label_indices`.
These require the model checkpoint (Hugging Face/Kaggle) and Colab-side inspection —
out of scope for this scaffold PR. No model weights were downloaded or committed.
