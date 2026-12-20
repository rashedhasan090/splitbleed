"""splitbleed: static AST detector for ML train/test split data leakage."""

from .analyzer import Finding, Severity, analyze_file, analyze_source

__all__ = ["Finding", "Severity", "analyze_file", "analyze_source", "__version__"]
__version__ = "0.1.0"
