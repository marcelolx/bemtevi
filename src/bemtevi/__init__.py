"""Bem-te-vi: From-scratch Brazilian Portuguese on-device ASR (ONNX Runtime)."""

from bemtevi.runtime import VARIANTS, BemTeVi, download_weights

__all__ = ["BemTeVi", "VARIANTS", "download_weights"]
__version__ = "2.0.0"
