"""Command-line interface for safetensors-audit."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from .core import (
    SafetensorsAuditError,
    compute_merkle_root_from_entries,
    diff_safetensors,
    inspect_safetensors,
    parse_safetensors_bytes,
    run_ulp_self_check,
)
from .signing import (
    generate_ed25519_keypair,
    resolve_hex_key,
    sign_safetensors,
    verify_safetensors,
)


def _print_inspection_human(report) -> None:
    print(f"File:             {report.file_path}")
    print(
        f"Size:             {report.file_size_bytes:,} bytes "
        f"(header: {report.header_size_bytes:,} B, payload: {report.payload_size_bytes:,} B)"
    )
    print(f"Tensors:          {report.tensor_count}")
    print(f"Total parameters: {report.total_parameters:,}")
    if report.overall_sparsity_pct is not None:
        print(
            f"Sparsity (zeros): {report.overall_sparsity_pct:.2f}% "
            f"({report.total_zeros:,} zeros / {report.total_nonzeros:,} active)"
        )
        print(
            f"Numeric health:   NaN={report.total_nans}, "
            f"Inf={report.total_infs}, Subnormal={report.total_subnormals}"
        )
    print(f"RFC 6962 Merkle:  {report.merkle_root}")

    if report.metadata:
        print("\nMetadata (__metadata__):")
        for k, v in report.metadata.items():
            print(f"  {k}: {v}")

    if report.total_nonzeros > 0:
        print("\nActive weight magnitude tiers (|w| > 0):")
        for tier, count in report.magnitude_tiers.items():
            pct = count / report.total_nonzeros * 100.0
            print(f"  {tier:12s} {count:10,d}  ({pct:5.1f}%)")

    print("\nTensors:")
    print(f"  {'NAME':28s} {'DTYPE':6s} {'SHAPE':16s} {'PARAMS':>10s} {'SPARSITY':>9s} {'RANGE':>22s}")
    print("  " + "-" * 96)
    for t in report.tensors:
        sp = f"{t.sparsity_pct:.1f}%" if t.sparsity_pct is not None else "n/a"
        rng = (
            f"[{t.min_val:g}, {t.max_val:g}]"
            if (t.min_val is not None and t.max_val is not None)
            else "n/a"
        )
        print(
            f"  {t.name[:28]:28s} {t.dtype:6s} {str(t.shape)[:16]:16s} "
            f"{t.num_elements:10,d} {sp:>9s} {rng:>22s}"
        )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="safetensors-audit",
        description=(
            "Inspect .safetensors model files, audit weight health/sparsity, and "
            "sign or verify RFC 6962 Merkle + Ed25519 receipts without PyTorch."
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # inspect
    p_ins = sub.add_parser("inspect", help="Inspect header safety, sparsity, numeric health, and Merkle root")
    p_ins.add_argument("file", help="Path to .safetensors file")
    p_ins.add_argument(
        "--dtype-format",
        choices=("safetensors", "torch"),
        default="safetensors",
        help="Dtype naming in Merkle leaves (default: safetensors)",
    )
    p_ins.add_argument("--json", action="store_true", help="Emit JSON output")
    p_ins.add_argument(
        "--fail-on-nonfinite",
        action="store_true",
        help="Exit with code 2 if any NaN or Inf values are present",
    )

    # merkle
    p_mrk = sub.add_parser("merkle", help="Compute RFC 6962 Merkle root and per-tensor leaf hashes")
    p_mrk.add_argument("file", help="Path to .safetensors file")
    p_mrk.add_argument(
        "--dtype-format",
        choices=("safetensors", "torch"),
        default="safetensors",
        help="Dtype naming in Merkle leaves (default: safetensors)",
    )
    p_mrk.add_argument("--json", action="store_true", help="Emit full JSON manifest with leaf hashes")

    # diff
    p_dif = sub.add_parser("diff", help="Compare two .safetensors files tensor-by-tensor")
    p_dif.add_argument("file_a", help="Baseline .safetensors file")
    p_dif.add_argument("file_b", help="Candidate .safetensors file")
    p_dif.add_argument("--json", action="store_true", help="Emit JSON output")

    # ulp-check
    p_ulp = sub.add_parser(
        "ulp-check",
        help="Compare a fixed decimal epsilon vs a 1-ULP single-bit flip on an in-memory copy",
    )
    p_ulp.add_argument("file", help="Path to .safetensors file containing at least one F32 tensor")
    p_ulp.add_argument("--epsilon", type=float, default=1e-5, help="Decimal perturbation to test (default: 1e-5)")
    p_ulp.add_argument("--json", action="store_true", help="Emit JSON output")

    # keygen
    p_key = sub.add_parser("keygen", help="Generate an Ed25519 signing keypair")
    p_key.add_argument(
        "--out-prefix",
        default="safetensors_signer",
        help="Output path prefix for <prefix>.key and <prefix>.pub",
    )

    # sign
    p_sgn = sub.add_parser("sign", help="Create a detached Ed25519-signed Merkle receipt")
    p_sgn.add_argument("file", help="Path to .safetensors file")
    p_sgn.add_argument("--key", required=True, help="64-char Ed25519 private key hex or path to .key file")
    p_sgn.add_argument("--model-id", default=None, help="Optional model identifier to pin in the receipt")
    p_sgn.add_argument(
        "--dtype-format",
        choices=("safetensors", "torch"),
        default="safetensors",
        help="Dtype naming in Merkle leaves (default: safetensors)",
    )
    p_sgn.add_argument("--out", default=None, help="Output receipt JSON path (default: <file>.receipt.json)")

    # verify
    p_ver = sub.add_parser("verify", help="Verify a .safetensors file against a signed receipt and pinned public key")
    p_ver.add_argument("file", help="Path to .safetensors file")
    p_ver.add_argument("--receipt", default=None, help="Receipt JSON path (default: <file>.receipt.json)")
    p_ver.add_argument("--pubkey", required=True, help="Trusted 64-char Ed25519 public key hex or path to .pub file")
    p_ver.add_argument("--model-id", default=None, help="Require receipt model_id to match this value")
    p_ver.add_argument("--json", action="store_true", help="Emit JSON output")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        if args.command == "inspect":
            report = inspect_safetensors(args.file, dtype_format=args.dtype_format)
            if args.json:
                print(json.dumps(report.to_dict(), indent=2))
            else:
                _print_inspection_human(report)
            if args.fail_on_nonfinite and (report.total_nans > 0 or report.total_infs > 0):
                return 2
            return 0

        if args.command == "merkle":
            data = Path(args.file).read_bytes()
            _, entries, _ = parse_safetensors_bytes(data)
            root, leaves = compute_merkle_root_from_entries(entries, dtype_format=args.dtype_format)
            if args.json:
                print(
                    json.dumps(
                        {
                            "file": str(args.file),
                            "dtype_format": args.dtype_format,
                            "safetensors_merkle_root": root,
                            "tensors": leaves,
                        },
                        indent=2,
                    )
                )
            else:
                print(root)
            return 0

        if args.command == "diff":
            result = diff_safetensors(args.file_a, args.file_b)
            if args.json:
                print(json.dumps(result, indent=2))
            else:
                if result["identical"]:
                    print(f"IDENTICAL ({result['unchanged_tensor_count']} tensors, Merkle root {result['merkle_root_a']})")
                else:
                    print(f"DIFFERENT:")
                    print(f"  Merkle A: {result['merkle_root_a']}")
                    print(f"  Merkle B: {result['merkle_root_b']}")
                    if result["metadata_changed"]:
                        print("  __metadata__: modified")
                    if result["added_tensors"]:
                        print(f"  Added ({len(result['added_tensors'])}): {', '.join(result['added_tensors'])}")
                    if result["removed_tensors"]:
                        print(f"  Removed ({len(result['removed_tensors'])}): {', '.join(result['removed_tensors'])}")
                    for mod in result["modified_tensors"]:
                        print(
                            f"  Modified: {mod['name']} "
                            f"({mod['a']['dtype']} {mod['a']['shape']} -> {mod['b']['dtype']} {mod['b']['shape']})"
                        )
            return 0 if result["identical"] else 1

        if args.command == "ulp-check":
            res = run_ulp_self_check(args.file, epsilon=args.epsilon)
            if args.json:
                print(json.dumps(res, indent=2))
            else:
                dec = res["decimal_epsilon_test"]
                ulp = res["single_bit_ulp_test"]
                print(f"Target tensor:      {res['target_tensor']}[0]")
                print(f"Baseline float32:   {res['original_float32']:.7f}  (bits: {res['original_bits']})")
                print(f"Local 1-ULP step:   {res['local_1_ulp']:.6e}")
                print(
                    f"Decimal +{dec['epsilon']:g} test: bits_changed={dec['bits_changed']}  "
                    f"merkle_changed={dec['merkle_root_changed']}"
                )
                print(
                    f"1-ULP bit-flip:     bits_changed={ulp['bits_changed']}  "
                    f"merkle_changed={ulp['merkle_root_changed']}  "
                    f"({ulp['original_merkle_root'][:16]}... -> {ulp['tampered_merkle_root'][:16]}...)"
                )
            return 0

        if args.command == "keygen":
            priv_hex, pub_hex = generate_ed25519_keypair()
            priv_path = Path(f"{args.out_prefix}.key")
            pub_path = Path(f"{args.out_prefix}.pub")
            priv_path.write_text(priv_hex + "\n", encoding="utf-8")
            pub_path.write_text(pub_hex + "\n", encoding="utf-8")
            print(f"Private key written to: {priv_path}")
            print(f"Public key written to:  {pub_path}")
            print(f"Public key (hex):       {pub_hex}")
            return 0

        if args.command == "sign":
            priv_hex = resolve_hex_key(args.key, 32, "private_key")
            receipt = sign_safetensors(
                args.file,
                private_key_hex=priv_hex,
                model_id=args.model_id,
                dtype_format=args.dtype_format,
            )
            out_path = Path(args.out) if args.out else Path(f"{args.file}.receipt.json")
            out_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
            print(f"Signed receipt written to: {out_path}")
            print(f"RFC 6962 Merkle root:      {receipt['safetensors_merkle_root']}")
            print(f"Signer public key:         {receipt['signer_pubkey_hex']}")
            return 0

        if args.command == "verify":
            pub_hex = resolve_hex_key(args.pubkey, 32, "trusted_pubkey")
            receipt_path = Path(args.receipt) if args.receipt else Path(f"{args.file}.receipt.json")
            res = verify_safetensors(
                args.file,
                receipt_path,
                trusted_pubkey_hex=pub_hex,
                expected_model_id=args.model_id,
            )
            if args.json:
                print(json.dumps(res, indent=2))
            else:
                print(
                    f"VERIFIED: {args.file} "
                    f"({res['tensor_count']} tensors, {res['total_parameters']:,} params, "
                    f"Merkle {res['safetensors_merkle_root'][:16]}...)"
                )
            return 0

    except (SafetensorsAuditError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
