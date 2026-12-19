"""Zero-dependency .safetensors binary parser, weight profiler, RFC 6962 Merkle tree, and 1-ULP helpers."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
import struct
from typing import Any

DTYPE_SIZES: dict[str, int] = {
    "BOOL": 1,
    "U8": 1,
    "I8": 1,
    "F8_E4M3": 1,
    "F8_E5M2": 1,
    "I16": 2,
    "U16": 2,
    "F16": 2,
    "BF16": 2,
    "I32": 4,
    "U32": 4,
    "F32": 4,
    "I64": 8,
    "U64": 8,
    "F64": 8,
}

TORCH_DTYPE_NAMES: dict[str, str] = {
    "BOOL": "torch.bool",
    "U8": "torch.uint8",
    "I8": "torch.int8",
    "I16": "torch.int16",
    "F16": "torch.float16",
    "BF16": "torch.bfloat16",
    "I32": "torch.int32",
    "F32": "torch.float32",
    "I64": "torch.int64",
    "F64": "torch.float64",
}

FLOAT_DTYPES = {"F16", "BF16", "F32", "F64"}
DEFAULT_MAX_HEADER_BYTES = 100 * 1024 * 1024  # 100 MiB


class SafetensorsAuditError(ValueError):
    """Raised when a .safetensors file or receipt fails format or integrity checks."""


@dataclass(frozen=True)
class TensorEntry:
    name: str
    dtype: str
    shape: tuple[int, ...]
    data_offsets: tuple[int, int]
    num_elements: int
    byte_length: int
    sha256: str


@dataclass(frozen=True)
class TensorStats:
    name: str
    dtype: str
    shape: list[int]
    num_elements: int
    byte_length: int
    sha256: str
    zero_count: int | None = None
    nonzero_count: int | None = None
    sparsity_pct: float | None = None
    nan_count: int | None = None
    inf_count: int | None = None
    subnormal_count: int | None = None
    min_val: float | None = None
    max_val: float | None = None


@dataclass(frozen=True)
class InspectionReport:
    file_path: str
    file_size_bytes: int
    header_size_bytes: int
    payload_size_bytes: int
    tensor_count: int
    total_parameters: int
    metadata: dict[str, str]
    merkle_root: str
    float_parameters_scanned: int
    total_zeros: int
    total_nonzeros: int
    overall_sparsity_pct: float | None
    total_nans: int
    total_infs: int
    total_subnormals: int
    magnitude_tiers: dict[str, int]
    tensors: list[TensorStats]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def canonical_json_bytes(value: Any) -> bytes:
    """Serialize an object to deterministic ASCII JSON without whitespace or NaN/Inf."""
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("utf-8")


def parse_strict_json_object(raw: bytes) -> dict[str, Any]:
    """Parse UTF-8 JSON while rejecting duplicate keys and non-object roots."""

    def _reject_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for key, val in pairs:
            if key in out:
                raise SafetensorsAuditError(f"Duplicate JSON key in header/receipt: {key!r}")
            out[key] = val
        return out

    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise SafetensorsAuditError("Header is not valid UTF-8") from exc

    try:
        obj = json.loads(text, object_pairs_hook=_reject_duplicates)
    except json.JSONDecodeError as exc:
        raise SafetensorsAuditError(f"Invalid JSON: {exc}") from exc

    if not isinstance(obj, dict):
        raise SafetensorsAuditError("Expected a JSON object at top level")
    return obj


def parse_safetensors_bytes(
    data: bytes | memoryview,
    *,
    max_header_bytes: int = DEFAULT_MAX_HEADER_BYTES,
) -> tuple[dict[str, str], list[TensorEntry], int]:
    """Validate a .safetensors buffer and return (metadata, sorted_tensors, header_len)."""
    mv = memoryview(data)
    total_len = len(mv)
    if total_len < 8:
        raise SafetensorsAuditError("File is smaller than 8-byte .safetensors header prefix")

    header_len = struct.unpack("<Q", mv[:8])[0]
    if header_len == 0:
        raise SafetensorsAuditError("Header length cannot be zero")
    if header_len > max_header_bytes:
        raise SafetensorsAuditError(
            f"Header length ({header_len} bytes) exceeds safety limit ({max_header_bytes} bytes)"
        )
    if 8 + header_len > total_len:
        raise SafetensorsAuditError("Header length extends past end of file")

    header_obj = parse_strict_json_object(bytes(mv[8 : 8 + header_len]))
    payload = mv[8 + header_len :]
    payload_len = len(payload)

    metadata: dict[str, str] = {}
    entries: list[TensorEntry] = []

    for name, meta in sorted(header_obj.items()):
        if name == "__metadata__":
            if not isinstance(meta, dict) or not all(
                isinstance(k, str) and isinstance(v, str) for k, v in meta.items()
            ):
                raise SafetensorsAuditError("__metadata__ must be a string-to-string map")
            metadata = dict(sorted(meta.items()))
            continue

        if not isinstance(meta, dict):
            raise SafetensorsAuditError(f"Tensor entry {name!r} must be a JSON object")
        allowed_keys = {"dtype", "shape", "data_offsets"}
        if set(meta.keys()) != allowed_keys:
            raise SafetensorsAuditError(
                f"Tensor entry {name!r} has unexpected keys: {sorted(meta.keys())}"
            )

        dtype = meta["dtype"]
        if not isinstance(dtype, str) or dtype not in DTYPE_SIZES:
            raise SafetensorsAuditError(f"Unsupported or invalid dtype {dtype!r} for {name!r}")

        shape_raw = meta["shape"]
        if not isinstance(shape_raw, list) or not all(
            type(d) is int and d >= 0 for d in shape_raw
        ):
            raise SafetensorsAuditError(f"Invalid shape {shape_raw!r} for {name!r}")
        shape = tuple(shape_raw)

        offsets_raw = meta["data_offsets"]
        if (
            not isinstance(offsets_raw, list)
            or len(offsets_raw) != 2
            or type(offsets_raw[0]) is not int
            or type(offsets_raw[1]) is not int
        ):
            raise SafetensorsAuditError(f"Invalid data_offsets {offsets_raw!r} for {name!r}")

        lo, hi = offsets_raw[0], offsets_raw[1]
        if lo < 0 or hi < lo or hi > payload_len:
            raise SafetensorsAuditError(
                f"Out-of-bounds data_offsets [{lo}, {hi}] for {name!r} (payload={payload_len})"
            )

        num_elements = math.prod(shape)
        expected_bytes = num_elements * DTYPE_SIZES[dtype]
        if (hi - lo) != expected_bytes:
            raise SafetensorsAuditError(
                f"Byte size mismatch for {name!r}: offsets span {hi - lo} bytes, "
                f"expected {expected_bytes} bytes for shape={list(shape)} dtype={dtype}"
            )

        digest = hashlib.sha256(payload[lo:hi]).hexdigest()
        entries.append(
            TensorEntry(
                name=name,
                dtype=dtype,
                shape=shape,
                data_offsets=(lo, hi),
                num_elements=num_elements,
                byte_length=expected_bytes,
                sha256=digest,
            )
        )

    # Verify non-overlapping, contiguous coverage of the data payload (no hidden gaps or trailing bytes)
    by_offset = sorted(entries, key=lambda e: (e.data_offsets[0], e.data_offsets[1]))
    cursor = 0
    for entry in by_offset:
        lo, hi = entry.data_offsets
        if lo < cursor:
            raise SafetensorsAuditError(
                f"Overlapping tensor data_offsets detected at {entry.name!r} ([{lo}, {hi}])"
            )
        if lo > cursor:
            raise SafetensorsAuditError(
                f"Unreferenced gap of {lo - cursor} bytes before tensor {entry.name!r}"
            )
        cursor = hi
    if cursor != payload_len:
        raise SafetensorsAuditError(
            f"Unreferenced trailing data ({payload_len - cursor} bytes) after last tensor"
        )

    return metadata, entries, header_len


def compute_merkle_root_from_entries(
    entries: list[TensorEntry],
    *,
    dtype_format: str = "safetensors",
) -> tuple[str, list[dict[str, Any]]]:
    """Compute RFC 6962 binary Merkle root over sorted canonical tensor descriptors."""
    if dtype_format not in {"safetensors", "torch"}:
        raise ValueError("dtype_format must be 'safetensors' or 'torch'")

    leaf_records: list[dict[str, Any]] = []
    leaf_hashes: list[bytes] = []

    for entry in sorted(entries, key=lambda e: e.name):
        if dtype_format == "torch":
            if entry.dtype not in TORCH_DTYPE_NAMES:
                raise SafetensorsAuditError(
                    f"No torch dtype mapping available for {entry.dtype!r}"
                )
            dtype_str = TORCH_DTYPE_NAMES[entry.dtype]
        else:
            dtype_str = entry.dtype

        descriptor = {
            "name": entry.name,
            "dtype": dtype_str,
            "shape": list(entry.shape),
            "sha256": entry.sha256,
        }
        leaf_digest = hashlib.sha256(b"\x00" + canonical_json_bytes(descriptor)).digest()
        leaf_hashes.append(leaf_digest)
        leaf_records.append({**descriptor, "leaf_hash": leaf_digest.hex()})

    def _merkle_node(nodes: list[bytes]) -> bytes:
        if not nodes:
            return hashlib.sha256(b"").digest()
        if len(nodes) == 1:
            return nodes[0]
        split = 1 << ((len(nodes) - 1).bit_length() - 1)
        left = _merkle_node(nodes[:split])
        right = _merkle_node(nodes[split:])
        return hashlib.sha256(b"\x01" + left + right).digest()

    return _merkle_node(leaf_hashes).hex(), leaf_records


def _iter_decoded_floats(raw: memoryview, dtype: str, chunk_elems: int = 65536):
    """Yield decoded Python floats in bounded memory chunks for F16, BF16, F32, and F64."""
    itemsize = DTYPE_SIZES[dtype]
    total_elems = len(raw) // itemsize
    for offset_elems in range(0, total_elems, chunk_elems):
        n = min(chunk_elems, total_elems - offset_elems)
        chunk = raw[offset_elems * itemsize : (offset_elems + n) * itemsize]
        if dtype == "F32":
            yield struct.unpack(f"<{n}f", chunk)
        elif dtype == "F64":
            yield struct.unpack(f"<{n}d", chunk)
        elif dtype == "F16":
            yield struct.unpack(f"<{n}e", chunk)
        elif dtype == "BF16":
            u16s = struct.unpack(f"<{n}H", chunk)
            f32_bytes = struct.pack(f"<{n}I", *(u << 16 for u in u16s))
            yield struct.unpack(f"<{n}f", f32_bytes)


def _subnormal_threshold(dtype: str) -> float:
    if dtype == "F16":
        return 2.0**-14
    if dtype in {"F32", "BF16"}:
        return 2.0**-126
    return 2.0**-1022


def inspect_safetensors(
    path: Path | str,
    *,
    dtype_format: str = "safetensors",
) -> InspectionReport:
    """Audit a .safetensors file for format safety, weight health, sparsity, and Merkle root."""
    file_path = Path(path)
    data = file_path.read_bytes()
    mv = memoryview(data)
    metadata, entries, header_len = parse_safetensors_bytes(mv)
    merkle_root, _ = compute_merkle_root_from_entries(entries, dtype_format=dtype_format)

    payload = mv[8 + header_len :]
    tiers = {
        "<1e-4": 0,
        "1e-4..1e-2": 0,
        "1e-2..1": 0,
        "1..1e2": 0,
        "1e2..1e3": 0,
        ">=1e3": 0,
    }

    total_params = 0
    float_scanned = 0
    total_zeros = 0
    total_nonzeros = 0
    total_nans = 0
    total_infs = 0
    total_subnormals = 0
    tensor_reports: list[TensorStats] = []

    for entry in entries:
        total_params += entry.num_elements
        if entry.dtype not in FLOAT_DTYPES:
            tensor_reports.append(
                TensorStats(
                    name=entry.name,
                    dtype=entry.dtype,
                    shape=list(entry.shape),
                    num_elements=entry.num_elements,
                    byte_length=entry.byte_length,
                    sha256=entry.sha256,
                )
            )
            continue

        lo, hi = entry.data_offsets
        raw = payload[lo:hi]
        sub_thresh = _subnormal_threshold(entry.dtype)
        zeros = 0
        nans = 0
        infs = 0
        subnormals = 0
        vmin = math.inf
        vmax = -math.inf

        for vals in _iter_decoded_floats(raw, entry.dtype):
            for v in vals:
                if math.isnan(v):
                    nans += 1
                    continue
                if math.isinf(v):
                    infs += 1
                    continue
                if v < vmin:
                    vmin = v
                if v > vmax:
                    vmax = v
                if v == 0.0:
                    zeros += 1
                else:
                    av = abs(v)
                    if av < sub_thresh:
                        subnormals += 1
                    if av < 1e-4:
                        tiers["<1e-4"] += 1
                    elif av < 1e-2:
                        tiers["1e-4..1e-2"] += 1
                    elif av < 1.0:
                        tiers["1e-2..1"] += 1
                    elif av < 1e2:
                        tiers["1..1e2"] += 1
                    elif av < 1e3:
                        tiers["1e2..1e3"] += 1
                    else:
                        tiers[">=1e3"] += 1

        nonzeros = entry.num_elements - zeros - nans - infs
        sparsity = (zeros / entry.num_elements * 100.0) if entry.num_elements > 0 else 0.0
        has_finite = (zeros + nonzeros) > 0

        float_scanned += entry.num_elements
        total_zeros += zeros
        total_nonzeros += nonzeros
        total_nans += nans
        total_infs += infs
        total_subnormals += subnormals

        tensor_reports.append(
            TensorStats(
                name=entry.name,
                dtype=entry.dtype,
                shape=list(entry.shape),
                num_elements=entry.num_elements,
                byte_length=entry.byte_length,
                sha256=entry.sha256,
                zero_count=zeros,
                nonzero_count=nonzeros,
                sparsity_pct=round(sparsity, 2),
                nan_count=nans,
                inf_count=infs,
                subnormal_count=subnormals,
                min_val=round(vmin, 6) if has_finite else None,
                max_val=round(vmax, 6) if has_finite else None,
            )
        )

    overall_sparsity = (
        round(total_zeros / float_scanned * 100.0, 2) if float_scanned > 0 else None
    )

    return InspectionReport(
        file_path=str(file_path),
        file_size_bytes=len(data),
        header_size_bytes=header_len,
        payload_size_bytes=len(data) - 8 - header_len,
        tensor_count=len(entries),
        total_parameters=total_params,
        metadata=metadata,
        merkle_root=merkle_root,
        float_parameters_scanned=float_scanned,
        total_zeros=total_zeros,
        total_nonzeros=total_nonzeros,
        overall_sparsity_pct=overall_sparsity,
        total_nans=total_nans,
        total_infs=total_infs,
        total_subnormals=total_subnormals,
        magnitude_tiers=tiers,
        tensors=tensor_reports,
    )


def diff_safetensors(path_a: Path | str, path_b: Path | str) -> dict[str, Any]:
    """Compare two .safetensors files tensor-by-tensor without loading PyTorch."""
    data_a = Path(path_a).read_bytes()
    data_b = Path(path_b).read_bytes()
    meta_a, entries_a, _ = parse_safetensors_bytes(data_a)
    meta_b, entries_b, _ = parse_safetensors_bytes(data_b)
    root_a, _ = compute_merkle_root_from_entries(entries_a)
    root_b, _ = compute_merkle_root_from_entries(entries_b)

    map_a = {e.name: e for e in entries_a}
    map_b = {e.name: e for e in entries_b}
    names_a = set(map_a)
    names_b = set(map_b)

    added = sorted(names_b - names_a)
    removed = sorted(names_a - names_b)
    modified: list[dict[str, Any]] = []
    unchanged = 0

    for name in sorted(names_a & names_b):
        ea, eb = map_a[name], map_b[name]
        if (ea.dtype, ea.shape, ea.sha256) == (eb.dtype, eb.shape, eb.sha256):
            unchanged += 1
        else:
            modified.append(
                {
                    "name": name,
                    "a": {"dtype": ea.dtype, "shape": list(ea.shape), "sha256": ea.sha256},
                    "b": {"dtype": eb.dtype, "shape": list(eb.shape), "sha256": eb.sha256},
                }
            )

    return {
        "identical": (root_a == root_b and meta_a == meta_b),
        "merkle_root_a": root_a,
        "merkle_root_b": root_b,
        "metadata_changed": meta_a != meta_b,
        "added_tensors": added,
        "removed_tensors": removed,
        "modified_tensors": modified,
        "unchanged_tensor_count": unchanged,
    }


def float32_ulp(value: float) -> float:
    """Return the IEEE-754 float32 1-ULP spacing adjacent to `value`."""
    packed = struct.pack("<f", value)
    u32 = struct.unpack("<I", packed)[0]
    f0 = struct.unpack("<f", packed)[0]
    if not math.isfinite(f0):
        return math.nan
    flipped = struct.unpack("<f", struct.pack("<I", u32 ^ 1))[0]
    return abs(flipped - f0)


def run_ulp_self_check(path: Path | str, epsilon: float = 1e-5) -> dict[str, Any]:
    """Compare a fixed decimal perturbation (+epsilon) vs a true 1-ULP LSB bit flip in memory."""
    raw_bytes = bytearray(Path(path).read_bytes())
    _, entries, header_len = parse_safetensors_bytes(raw_bytes)
    orig_root, _ = compute_merkle_root_from_entries(entries)

    f32_entries = [e for e in entries if e.dtype == "F32" and e.num_elements > 0]
    if not f32_entries:
        raise SafetensorsAuditError("No non-empty F32 tensor found for 1-ULP check")

    # Pick the largest-magnitude first element across F32 tensors to expose float32 ULP spacing clearly
    best_entry = f32_entries[0]
    best_val = 0.0
    for entry in f32_entries:
        pos = 8 + header_len + entry.data_offsets[0]
        v = struct.unpack("<f", raw_bytes[pos : pos + 4])[0]
        if abs(v) >= abs(best_val):
            best_val = v
            best_entry = entry

    byte_pos = 8 + header_len + best_entry.data_offsets[0]
    orig_u32 = struct.unpack("<I", raw_bytes[byte_pos : byte_pos + 4])[0]
    orig_f32 = struct.unpack("<f", struct.pack("<I", orig_u32))[0]
    ulp = float32_ulp(orig_f32)

    # 1. Fixed decimal perturbation test (+epsilon in float32)
    eps_f32 = struct.unpack("<f", struct.pack("<f", orig_f32 + epsilon))[0]
    eps_u32 = struct.unpack("<I", struct.pack("<f", eps_f32))[0]
    eps_buf = bytearray(raw_bytes)
    eps_buf[byte_pos : byte_pos + 4] = struct.pack("<I", eps_u32)
    _, eps_entries, _ = parse_safetensors_bytes(eps_buf)
    eps_root, _ = compute_merkle_root_from_entries(eps_entries)

    # 2. True 1-ULP single-bit mantissa LSB flip
    ulp_u32 = orig_u32 ^ 1
    ulp_f32 = struct.unpack("<f", struct.pack("<I", ulp_u32))[0]
    ulp_buf = bytearray(raw_bytes)
    ulp_buf[byte_pos : byte_pos + 4] = struct.pack("<I", ulp_u32)
    _, ulp_entries, _ = parse_safetensors_bytes(ulp_buf)
    ulp_root, _ = compute_merkle_root_from_entries(ulp_entries)

    return {
        "target_tensor": best_entry.name,
        "element_index": 0,
        "original_float32": orig_f32,
        "original_bits": f"{orig_u32:032b}",
        "local_1_ulp": ulp,
        "decimal_epsilon_test": {
            "epsilon": epsilon,
            "resulting_float32": eps_f32,
            "bits_changed": bin(orig_u32 ^ eps_u32).count("1"),
            "rounded_to_zero_change": (eps_u32 == orig_u32),
            "merkle_root_changed": (eps_root != orig_root),
        },
        "single_bit_ulp_test": {
            "resulting_float32": ulp_f32,
            "resulting_bits": f"{ulp_u32:032b}",
            "bits_changed": bin(orig_u32 ^ ulp_u32).count("1"),
            "merkle_root_changed": (ulp_root != orig_root),
            "original_merkle_root": orig_root,
            "tampered_merkle_root": ulp_root,
        },
    }
