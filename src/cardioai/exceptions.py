"""Domain exception hierarchy. API layer maps these to HTTP status codes."""

from __future__ import annotations


class CardioAIError(Exception):
    """Base for all platform errors."""

    code: str = "CARDIOAI_ERROR"
    http_status: int = 500


class ValidationError_(CardioAIError):
    code = "VALIDATION_ERROR"
    http_status = 422


class ModelNotFoundError(CardioAIError):
    code = "MODEL_NOT_FOUND"
    http_status = 404


class ModelNotLoadedError(CardioAIError):
    code = "MODEL_NOT_LOADED"
    http_status = 503


class InferenceError(CardioAIError):
    code = "INFERENCE_ERROR"
    http_status = 500


class RegistryError(CardioAIError):
    code = "REGISTRY_ERROR"
    http_status = 500


class ProvenanceError(CardioAIError):
    code = "PROVENANCE_ERROR"
    http_status = 422
