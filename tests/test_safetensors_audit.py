"""Unit tests for safetensors-audit (zero PyTorch required)."""

from __future__ import annotations

import json
import math
from pathlib import Path
import struct
import sys
import tempfile
import unittest

PKG_SRC = Path(__file__).resolve().parents[1] / "src"
if str(PKG_SRC) not in sys.path:
    sys.path.insert(0, str(PKG_SRC))

from safetensors_audit import (  # noqa: E402
    SafetensorsAuditError,
    diff_safetensors,
    generate_ed25519_keypair,
    inspect_safetensors,
    parse_safetensors_bytes,
    run_ulp_self_check,
    sign_safetensors,
    verify_safetensors,
)
from safetensors_audit.cli import main as cli_main  # noqa: E402


def build_raw_safetensors(
    tensors: list[tuple[str, str, list[int], bytes]],
    metadata: dict[str, str] | None = None,
    trailing_bytes: bytes = b"",
) -> bytes:
    """Construct a minimal .safetensors binary buffer without external libraries."""
    header: dict[str, object] = {}
    if metadata is not None:
        header["__metadata__"] = metadata
    chunks: list[bytes] = []
    cursor = 0
    for name, dtype, shape, raw in tensors:
        header[name] = {
            "dtype": dtype,
            "shape": shape,
            "data_offsets": [cursor, cursor + len(raw)],
        }
        chunks.append(raw)
        cursor += len(raw)
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    return struct.pack("<Q", len(header_bytes)) + header_bytes + b"".join(chunks) + trailing_bytes


class SafetensorsAuditTests(unittest.TestCase):
    def _sample_checkpoint_bytes(self, metadata: dict[str, str] | None = None) -> bytes:
        w1 = struct.pack("<4f", 0.0, 1.0, 0.0, 200.0)
        bias = struct.pack("<2f", -1000.0001, -1000.0050)
        # BF16 representation of [0.0, 1.0]: 1.0 in F32 is 0x3F800000 -> BF16 0x3F80
        bf16 = struct.pack("<2H", 0x0000, 0x3F80)
        return build_raw_safetensors(
            [
                ("layer.weight", "F32", [2, 2], w1),
                ("head.bias", "F32", [2], bias),
                ("norm.scale", "BF16", [2], bf16),
            ],
            metadata=metadata or {"format": "pt"},
        )

    def test_inspect_sparsity_tiers_and_bf16(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "model.safetensors"
            p.write_bytes(self._sample_checkpoint_bytes())

            report = inspect_safetensors(p)
            self.assertEqual(report.tensor_count, 3)
            self.assertEqual(report.total_parameters, 8)
            self.assertEqual(report.total_zeros, 3)
            self.assertEqual(report.total_nonzeros, 5)
            self.assertAlmostEqual(report.overall_sparsity_pct or 0.0, 37.5, places=2)
            self.assertEqual(report.total_nans, 0)
            self.assertEqual(report.total_infs, 0)
            self.assertEqual(report.magnitude_tiers["1..1e2"], 2)    # 1.0 (F32) + 1.0 (BF16)
            self.assertEqual(report.magnitude_tiers["1e2..1e3"], 1)  # 200.0
            self.assertEqual(report.magnitude_tiers[">=1e3"], 2)     # -1000.0001, -1000.005

    def test_rejects_malformed_and_smuggled_files(self) -> None:
        # 1. Trailing unreferenced bytes (polyglot smuggling)
        smuggled = self._sample_checkpoint_bytes()
        with self.assertRaisesRegex(SafetensorsAuditError, "Unreferenced trailing data"):
            parse_safetensors_bytes(smuggled + b"HIDDEN")

        # 2. Duplicate JSON key in header
        dup_hdr = b'{"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]},"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}'
        dup_buf = struct.pack("<Q", len(dup_hdr)) + dup_hdr + struct.pack("<f", 1.0)
        with self.assertRaisesRegex(SafetensorsAuditError, "Duplicate JSON key"):
            parse_safetensors_bytes(dup_buf)

        # 3. Shape vs byte-offset mismatch
        bad_shape = build_raw_safetensors([("w", "F32", [3], struct.pack("<2f", 1.0, 2.0))])
        with self.assertRaisesRegex(SafetensorsAuditError, "Byte size mismatch"):
            parse_safetensors_bytes(bad_shape)

        # 4. Overlapping data_offsets
        ov_hdr = json.dumps(
            {
                "a": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]},
                "b": {"dtype": "F32", "shape": [2], "data_offsets": [4, 12]},
            }
        ).encode("utf-8")
        ov_buf = struct.pack("<Q", len(ov_hdr)) + ov_hdr + (b"\x00" * 12)
        with self.assertRaisesRegex(SafetensorsAuditError, "Overlapping tensor data_offsets"):
            parse_safetensors_bytes(ov_buf)

    def test_ulp_rounding_trap_vs_single_bit_flip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "model.safetensors"
            p.write_bytes(self._sample_checkpoint_bytes())

            res = run_ulp_self_check(p, epsilon=1e-5)
            self.assertEqual(res["target_tensor"], "head.bias")
            self.assertTrue(res["decimal_epsilon_test"]["rounded_to_zero_change"])
            self.assertEqual(res["decimal_epsilon_test"]["bits_changed"], 0)
            self.assertFalse(res["decimal_epsilon_test"]["merkle_root_changed"])

            self.assertEqual(res["single_bit_ulp_test"]["bits_changed"], 1)
            self.assertTrue(res["single_bit_ulp_test"]["merkle_root_changed"])

    def test_ed25519_sign_verify_and_tamper_detection(self) -> None:
        priv_hex, pub_hex = generate_ed25519_keypair()
        _, other_pub_hex = generate_ed25519_keypair()

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "model.safetensors"
            raw = bytearray(self._sample_checkpoint_bytes(metadata={"version": "1"}))
            p.write_bytes(raw)

            receipt = sign_safetensors(
                p,
                private_key_hex=priv_hex,
                model_id="example/tiny-policy-v1",
            )
            receipt_path = Path(tmp) / "model.safetensors.receipt.json"
            receipt_path.write_text(json.dumps(receipt), encoding="utf-8")

            # Clean verification passes
            ver = verify_safetensors(
                p,
                receipt_path,
                trusted_pubkey_hex=pub_hex,
                expected_model_id="example/tiny-policy-v1",
            )
            self.assertTrue(ver["verified"])

            # 1. Wrong caller-pinned public key is rejected
            with self.assertRaisesRegex(SafetensorsAuditError, "Untrusted signer public key"):
                verify_safetensors(p, receipt_path, trusted_pubkey_hex=other_pub_hex)

            # 2. Wrong expected_model_id pin is rejected
            with self.assertRaisesRegex(SafetensorsAuditError, "Model ID mismatch"):
                verify_safetensors(
                    p,
                    receipt_path,
                    trusted_pubkey_hex=pub_hex,
                    expected_model_id="example/other-model",
                )

            # 3. Header __metadata__ spoofing is rejected
            meta_spoofed = Path(tmp) / "spoofed_meta.safetensors"
            meta_spoofed.write_bytes(self._sample_checkpoint_bytes(metadata={"version": "2"}))
            with self.assertRaisesRegex(SafetensorsAuditError, "__metadata__ digest mismatch"):
                verify_safetensors(meta_spoofed, receipt_path, trusted_pubkey_hex=pub_hex)

            # 4. Single 1-ULP bit flip in raw tensor bytes is rejected AND names the modified layer
            _, entries, header_len = parse_safetensors_bytes(raw)
            bias_entry = next(e for e in entries if e.name == "head.bias")
            pos = 8 + header_len + bias_entry.data_offsets[0]
            tampered = bytearray(raw)
            tampered[pos] ^= 0x01  # Flip single LSB bit
            tampered_path = Path(tmp) / "tampered_1bit.safetensors"
            tampered_path.write_bytes(tampered)

            with self.assertRaisesRegex(SafetensorsAuditError, r"modified=\['head\.bias'\]"):
                verify_safetensors(tampered_path, receipt_path, trusted_pubkey_hex=pub_hex)

            # Diff pinpoints exact changed tensor too
            diff = diff_safetensors(p, tampered_path)
            self.assertFalse(diff["identical"])
            self.assertEqual([m["name"] for m in diff["modified_tensors"]], ["head.bias"])
            self.assertEqual(diff["unchanged_tensor_count"], 2)

    def test_cli_fail_on_nonfinite(self) -> None:
        import contextlib
        import io

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "nan_model.safetensors"
            p.write_bytes(
                build_raw_safetensors([("w", "F32", [2], struct.pack("<2f", 1.0, math.nan))])
            )
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                code = cli_main(["inspect", str(p), "--fail-on-nonfinite", "--json"])
            self.assertEqual(code, 2)
            parsed = json.loads(buf.getvalue())
            self.assertEqual(parsed["total_nans"], 1)


if __name__ == "__main__":
    unittest.main()
