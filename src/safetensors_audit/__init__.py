"""Zero-PyTorch .safetensors inspector, weight profiler, and RFC 6962 Merkle + Ed25519 verifier."""

from .core import (
    InspectionReport,
    SafetensorsAuditError,
    TensorEntry,
    TensorStats,
    compute_merkle_root_from_entries,
    diff_safetensors,
    float32_ulp,
    inspect_safetensors,
    parse_safetensors_bytes,
    run_ulp_self_check,
)
from .signing import (
    generate_ed25519_keypair,
    sign_safetensors,
    verify_safetensors,
)

__version__ = "0.1.0"

__all__ = [
    "InspectionReport",
    "SafetensorsAuditError",
    "TensorEntry",
    "TensorStats",
    "__version__",
    "compute_merkle_root_from_entries",
    "diff_safetensors",
    "float32_ulp",
    "generate_ed25519_keypair",
    "inspect_safetensors",
    "parse_safetensors_bytes",
    "run_ulp_self_check",
    "sign_safetensors",
    "verify_safetensors",
]
