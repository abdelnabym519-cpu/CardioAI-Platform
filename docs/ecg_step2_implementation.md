# Cardio ECG Engine — Step 2 Implementation Notes

All outputs are clinical decision support (CDS) only — not an independent
medical diagnosis (FDA Jan 2026 CDS guidance; EU MDR Rule 11).

## Verified upstream ECGFounder preprocessing math (re-checked in sandbox clone)
| Item | Verified fact | Source |
|---|---|---|
| Z-score | **GLOBAL** over whole (leads×samples) array: `(x-mean(x))/(std(x)+1e-8)` — not per-lead | dataset.py `z_score_normalization` |
| Notch | `iirnotch(50, Q=30, fs)` + `filtfilt` | util.py `filter_bandpass` |
| Bandpass | Butterworth **order 4**, Wn=[0.67, 40] Hz, `filtfilt` (we use SOS form, same design) | util.py |
| Baseline | median filter, kernel `int(0.4*fs)+1` (odd), subtracted | util.py |
| Resample | linear interp to 500 Hz/5000 samples; decimation `::2` when halving. Upstream `__getitem__` discards the resampled array (z-scores unresampled `data`) — **upstream bug, not reproduced** | dataset.py |
| Net1D inference | `use_bn`/`use_do` args exist; upstream eval uses `model.eval()` (BN running stats, dropout off). BIMSB's `use_bn=False/use_do=False` embedding recipe is NOT ECGFounder's inference default | net1d.py, ptbxl_eval.py |
| Label ordering | **No ordering/index file exists anywhere** in upstream repo (scripts, notebook, csvs searched) → `label_indices` stay `null`, service returns index-keyed raw scores with `labels_verified=False` | full-repo search |

Assumptions made where upstream is ambiguous: `input_unit` stays `null`;
resampling is applied to the filtered signal before z-score (correct order);
filtered clean signal is retained at original fs for HRV.

## Architecture integration
`src/engines/ecg/` (preprocess, runner_onnx, features_nk_hrv, clbbb_gate,
service) integrates with Phase 00 `src/cardioai/`: API gains lazy
`GET /ecg/status` + `POST /ecg/analyze` (existing `/health`, `/catalog`
untouched). `models/registry.json` intentionally unchanged — the ECGFounder
model is NOT registered as loadable until sha256 + label ordering are verified
(fail-closed governance). No weights present; runner returns
`model_unavailable` until a verified ONNX exists.

## Cloud export
`scripts/export_ecgfounder_onnx.py` (Kaggle/Colab only; torch/onnx imported
inside `main`) exports `--opset 17`, optional embeddings/INT8 (experimental),
verifies parity `max_abs_diff < 1e-4`, prints checkpoint keys + adjacent-file
label evidence, emits manifest fragment with sha256.
