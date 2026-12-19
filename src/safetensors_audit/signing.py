"""Detached Ed25519 signing and verification for .safetensors Merkle receipts."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

from .core import (
    SafetensorsAuditError,
    canonical_json_bytes,
    compute_merkle_root_from_entries,
    parse_safetensors_bytes,
    parse_strict_json_object,
)

RECEIPT_SCHEMA_VERSION = 1
REQUIRED_RECEIPT_FIELDS = {
    "schema_version",
    "model_id",
    "dtype_format",
    "tensor_count",
    "total_parameters",
    "metadata_sha256",
    "safetensors_merkle_root",
    "tensors",
    "signer_pubkey_hex",
    "ed25519_signature_hex",
}


def _require_cryptography():
    try:
        from cryptography.exceptions import InvalidSignature
        from cryptography.hazmat.primitives.asymmetric.ed25519 import (
            Ed25519PrivateKey,
            Ed25519PublicKey,
        )
        from cryptography.hazmat.primitives.serialization import (
            Encoding,
            NoEncryption,
            PrivateFormat,
            PublicFormat,
        )
    except ImportError as exc:
        raise SafetensorsAuditError(
            "Ed25519 signing/verification requires 'cryptography'. "
            "Install with: pip install 'safetensors-audit[crypto]'"
        ) from exc
    return (
        InvalidSignature,
        Ed25519PrivateKey,
        Ed25519PublicKey,
        Encoding,
        NoEncryption,
        PrivateFormat,
        PublicFormat,
    )


def _decode_strict_hex(value: Any, byte_len: int, field_name: str) -> bytes:
    if not isinstance(value, str) or len(value) != byte_len * 2:
        raise SafetensorsAuditError(
            f"Invalid {field_name}: expected {byte_len * 2} lowercase hex characters"
        )
    try:
        raw = bytes.fromhex(value)
    except ValueError as exc:
        raise SafetensorsAuditError(f"Invalid hex in {field_name}") from exc
    if len(raw) != byte_len or raw.hex() != value:
        raise SafetensorsAuditError(f"{field_name} must be canonical lowercase hex")
    return raw


def generate_ed25519_keypair() -> tuple[str, str]:
    """Generate a fresh Ed25519 keypair and return (private_key_hex, public_key_hex)."""
    (
        _,
        Ed25519PrivateKey,
        _,
        Encoding,
        NoEncryption,
        PrivateFormat,
        PublicFormat,
    ) = _require_cryptography()
    priv = Ed25519PrivateKey.generate()
    priv_hex = priv.private_bytes(Encoding.Raw, PrivateFormat.Raw, NoEncryption()).hex()
    pub_hex = priv.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw).hex()
    return priv_hex, pub_hex


def resolve_hex_key(key_or_path: str, byte_len: int = 32, label: str = "key") -> str:
    """Load a 32-byte Ed25519 key from a 64-char hex string or a file containing it."""
    candidate = key_or_path.strip()
    if len(candidate) != byte_len * 2:
        p = Path(candidate)
        if p.is_file():
            candidate = p.read_text(encoding="utf-8").strip()
    _decode_strict_hex(candidate, byte_len, label)
    return candidate


def sign_safetensors(
    safetensors_path: Path | str,
    *,
    private_key_hex: str,
    model_id: str | None = None,
    dtype_format: str = "safetensors",
) -> dict[str, Any]:
    """Create a signed Ed25519 + RFC 6962 Merkle receipt for a .safetensors checkpoint."""
    (
        _,
        Ed25519PrivateKey,
        _,
        Encoding,
        _,
        _,
        PublicFormat,
    ) = _require_cryptography()

    priv_raw = _decode_strict_hex(private_key_hex.strip(), 32, "private_key_hex")
    priv = Ed25519PrivateKey.from_private_bytes(priv_raw)
    pub_hex = priv.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw).hex()

    data = Path(safetensors_path).read_bytes()
    metadata, entries, _ = parse_safetensors_bytes(data)
    merkle_root, leaf_records = compute_merkle_root_from_entries(
        entries, dtype_format=dtype_format
    )
    meta_sha256 = hashlib.sha256(canonical_json_bytes(metadata)).hexdigest()

    tensors_manifest = [
        {
            "name": rec["name"],
            "dtype": rec["dtype"],
            "shape": rec["shape"],
            "sha256": rec["sha256"],
        }
        for rec in leaf_records
    ]

    unsigned_statement: dict[str, Any] = {
        "schema_version": RECEIPT_SCHEMA_VERSION,
        "model_id": model_id,
        "dtype_format": dtype_format,
        "tensor_count": len(entries),
        "total_parameters": sum(e.num_elements for e in entries),
        "metadata_sha256": meta_sha256,
        "safetensors_merkle_root": merkle_root,
        "tensors": tensors_manifest,
        "signer_pubkey_hex": pub_hex,
    }
    sig = priv.sign(canonical_json_bytes(unsigned_statement)).hex()
    return {**unsigned_statement, "ed25519_signature_hex": sig}


def verify_safetensors(
    safetensors_path: Path | str,
    receipt_path_or_obj: Path | str | dict[str, Any],
    *,
    trusted_pubkey_hex: str,
    expected_model_id: str | None = None,
) -> dict[str, Any]:
    """Verify a .safetensors file against a signed receipt and caller-pinned Ed25519 public key."""
    InvalidSignature, _, Ed25519PublicKey, _, _, _, _ = _require_cryptography()

    pinned_pub_raw = _decode_strict_hex(trusted_pubkey_hex.strip(), 32, "trusted_pubkey_hex")
    pinned_pub_hex = pinned_pub_raw.hex()

    if isinstance(receipt_path_or_obj, dict):
        # Round-trip through strict JSON parser to enforce identical validation rules
        receipt = parse_strict_json_object(canonical_json_bytes(receipt_path_or_obj))
    else:
        receipt = parse_strict_json_object(Path(receipt_path_or_obj).read_bytes())

    if set(receipt.keys()) != REQUIRED_RECEIPT_FIELDS:
        raise SafetensorsAuditError("Receipt schema fields do not match v1 specification")
    if type(receipt["schema_version"]) is not int or receipt["schema_version"] != RECEIPT_SCHEMA_VERSION:
        raise SafetensorsAuditError(f"Unsupported receipt schema_version: {receipt['schema_version']!r}")

    if receipt["signer_pubkey_hex"] != pinned_pub_hex:
        raise SafetensorsAuditError(
            "Untrusted signer public key: receipt signer does not match caller-pinned key"
        )

    signature_hex = receipt["ed25519_signature_hex"]
    sig_raw = _decode_strict_hex(signature_hex, 64, "ed25519_signature_hex")
    unsigned_statement = {k: v for k, v in receipt.items() if k != "ed25519_signature_hex"}

    try:
        Ed25519PublicKey.from_public_bytes(pinned_pub_raw).verify(
            sig_raw, canonical_json_bytes(unsigned_statement)
        )
    except InvalidSignature as exc:
        raise SafetensorsAuditError("Invalid Ed25519 signature on receipt") from exc

    if expected_model_id is not None and receipt["model_id"] != expected_model_id:
        raise SafetensorsAuditError(
            f"Model ID mismatch: expected {expected_model_id!r}, receipt has {receipt['model_id']!r}"
        )

    dtype_format = receipt["dtype_format"]
    if dtype_format not in {"safetensors", "torch"}:
        raise SafetensorsAuditError(f"Invalid dtype_format in receipt: {dtype_format!r}")

    data = Path(safetensors_path).read_bytes()
    metadata, entries, _ = parse_safetensors_bytes(data)
    actual_meta_sha256 = hashlib.sha256(canonical_json_bytes(metadata)).hexdigest()
    actual_root, actual_leaves = compute_merkle_root_from_entries(
        entries, dtype_format=dtype_format
    )

    if actual_meta_sha256 != receipt["metadata_sha256"]:
        raise SafetensorsAuditError(
            "Header __metadata__ digest mismatch (metadata modified after signing)"
        )

    if actual_root != receipt["safetensors_merkle_root"]:
        expected_map = {t["name"]: t for t in receipt["tensors"] if isinstance(t, dict) and "name" in t}
        actual_map = {rec["name"]: rec for rec in actual_leaves}
        added = sorted(set(actual_map) - set(expected_map))
        removed = sorted(set(expected_map) - set(actual_map))
        modified = sorted(
            name
            for name in (set(actual_map) & set(expected_map))
            if (
                actual_map[name]["dtype"],
                actual_map[name]["shape"],
                actual_map[name]["sha256"],
            )
            != (
                expected_map[name].get("dtype"),
                expected_map[name].get("shape"),
                expected_map[name].get("sha256"),
            )
        )
        details = []
        if modified:
            details.append(f"modified={modified}")
        if added:
            details.append(f"added={added}")
        if removed:
            details.append(f"removed={removed}")
        detail_str = f" ({', '.join(details)})" if details else ""
        raise SafetensorsAuditError(
            f"Safetensors Merkle root mismatch{detail_str}: "
            f"expected {receipt['safetensors_merkle_root'][:16]}..., got {actual_root[:16]}..."
        )

    return {
        "verified": True,
        "model_id": receipt["model_id"],
        "signer_pubkey_hex": pinned_pub_hex,
        "safetensors_merkle_root": actual_root,
        "tensor_count": len(entries),
        "total_parameters": sum(e.num_elements for e in entries),
    }
