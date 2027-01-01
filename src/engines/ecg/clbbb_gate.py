"""Fail-closed CLBBB ECG-age safety gate (independently implemented).

No code copied from BIMSBbioinfo/ECG_age (no LICENSE). The -15.18 year bias
and Cohen's d = -1.515 constants are applied as documented safety references.
"""

from __future__ import annotations

from dataclasses import dataclass

CLBBB_BIAS_YEARS_REF = -15.18
CLBBB_COHENS_D_REF = -1.515


@dataclass(frozen=True)
class GateResult:
    ecg_age_display: float | None
    ecg_age_suppressed: bool
    warning_code: str | None
    warning_message: str | None
    clbbb_prob: float | None
    qrs_duration_ms: float | None


def apply_gate(
    *,
    ecg_age_years: float | None = None,
    clbbb_prob: float | None = None,
    clbbb_threshold: float = 0.3,  # calibrated PTB-XL folds 9+10 (see manifest)
    qrs_duration_ms: float | None = None,
    clbbb_label_key: str | None = None,
    clbbb_label_index: int | None = None,
) -> GateResult:
    index_verified = clbbb_label_key is not None or clbbb_label_index is not None

    # State 1: fail closed — age supplied but CLBBB index unverified.
    if ecg_age_years is not None and not index_verified:
        return GateResult(
            ecg_age_display=None,
            ecg_age_suppressed=True,
            warning_code="CLBBB_INDEX_UNVERIFIED",
            warning_message=(
                "ECG age suppressed: CLBBB label index is unverified "
                "(label_indices.clbbb is null); suppressing display until the "
                "150-class ordering is verified from the checkpoint."
            ),
            clbbb_prob=clbbb_prob,
            qrs_duration_ms=qrs_duration_ms,
        )

    # State 2: CLBBB triggered.
    if clbbb_prob is not None and clbbb_prob >= clbbb_threshold:
        return GateResult(
            ecg_age_display=None,
            ecg_age_suppressed=True,
            warning_code="CLBBB_AGE_BIAS_LOCK",
            warning_message=(
                f"CLBBB pattern detected (prob={clbbb_prob:.3f} >= "
                f"{clbbb_threshold}); ECG-age display locked due to documented "
                f"{CLBBB_BIAS_YEARS_REF} year bias (Cohen's d = {CLBBB_COHENS_D_REF})."
            ),
            clbbb_prob=clbbb_prob,
            qrs_duration_ms=qrs_duration_ms,
        )

    # State 3: auxiliary wide-QRS warning (age display kept).
    if qrs_duration_ms is not None and qrs_duration_ms >= 120.0:
        return GateResult(
            ecg_age_display=ecg_age_years,
            ecg_age_suppressed=False,
            warning_code="WIDE_QRS_REVIEW_REQUIRED",
            warning_message=(
                f"Wide QRS ({qrs_duration_ms:.1f} ms >= 120 ms) without CLBBB "
                "lock: clinician review required before acting on ECG age."
            ),
            clbbb_prob=clbbb_prob,
            qrs_duration_ms=qrs_duration_ms,
        )

    return GateResult(
        ecg_age_display=ecg_age_years,
        ecg_age_suppressed=False,
        warning_code=None,
        warning_message=None,
        clbbb_prob=clbbb_prob,
        qrs_duration_ms=qrs_duration_ms,
    )
