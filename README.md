# safetensors-audit

Inspect `.safetensors` model checkpoints, detect `NaN`/`Inf` corruption or malformed byte layouts, and sign or verify per-tensor **RFC 6962 Merkle + Ed25519** receipts—without installing PyTorch or executing `pickle`.

## Why this exists

Checking a `.safetensors` checkpoint in CI, pre-deployment gates, or lightweight containers shouldn't require downloading a multi-gigabyte ML framework wheel:

- **Zero dependencies for inspection & diffing:** Pure Python standard library (`struct`, `json`, `hashlib`) parses headers, checks contiguous byte offsets, decodes `F32` / `BF16` / `F16` / `F64` weights, and flags `NaN`, `Inf`, subnormals, and sparsity.
- **Strict structural validation:** Rejects duplicate JSON header keys, shape-to-byte mismatches, overlapping tensor slices, and unreferenced trailing bytes before any model loader maps the file.
- **Explainable cryptographic verification:** Builds an RFC 6962 binary Merkle tree over sorted `(name, dtype, shape, sha256)` tensor leaves and signs the root with Ed25519. Unlike a flat file hash, a failed check tells you **which exact tensor(s)** changed, were added, or were removed, and separates `__metadata__` edits from weight modifications.
- **Bit-accurate `1-ULP` integrity testing:** Includes `ulp-check` to test single-bit IEEE-754 mantissa flips (`1 ULP`) rather than fixed decimal epsilons (such as `+1e-5`), which silently round to zero changed bits on large-magnitude `float32` weights.

## Installation

```bash
# Core inspector, tensor diff, Merkle root, and 1-ULP check (0 third-party dependencies)
pip install safetensors-audit

# Include Ed25519 keygen, signing, and signature verification
pip install "safetensors-audit[crypto]"
```

For local development from a Git checkout:

```bash
pip install -e ".[dev]"
```

## Quickstart (CLI)

### 1. Inspect a checkpoint (headers, weight health, sparsity, and Merkle root)

```bash
safetensors-audit inspect model.safetensors
```

Example output:

```text
File:             model.safetensors
Size:             5,408 bytes (header: 768 B, payload: 4,632 B)
Tensors:          10
Total parameters: 1,158
Sparsity (zeros): 78.50% (909 zeros / 249 active)
Numeric health:   NaN=0, Inf=0, Subnormal=0
RFC 6962 Merkle:  950427885a17afd31f82c12f8096ca4024f5eb27f30e24be76f05249ec7e9f8a

Active weight magnitude tiers (|w| > 0):
  <1e-4                 0  (  0.0%)
  1e-4..1e-2            0  (  0.0%)
  1e-2..1               0  (  0.0%)
  1..1e2              135  ( 54.2%)
  1e2..1e3            104  ( 41.8%)
  >=1e3                10  (  4.0%)
```

Use `--fail-on-nonfinite` in CI to exit with status `2` if any tensor contains `NaN` or `Inf`, and `--json` for machine-readable output.

### 2. Sign and verify a checkpoint with Ed25519

```bash
# Generate an Ed25519 keypair (release.key + release.pub)
safetensors-audit keygen --out-prefix release

# Create a detached signed receipt (model.safetensors.receipt.json)
safetensors-audit sign model.safetensors --key release.key --model-id "org/my-model-v1"

# Verify against a caller-pinned public key and expected model ID before loading
safetensors-audit verify model.safetensors \
  --receipt model.safetensors.receipt.json \
  --pubkey release.pub \
  --model-id "org/my-model-v1"
```

If even a single mantissa bit changes in one layer, `verify` exits non-zero and names the modified tensor:

```text
ERROR: Safetensors Merkle root mismatch (modified=['action_head.bias']): expected 950427885a17afd3..., got 96d27ae56ca16762...
```

### 3. Diff two checkpoints layer-by-layer

```bash
safetensors-audit diff baseline.safetensors candidate.safetensors
```

### 4. Test IEEE-754 `float32` `1-ULP` rounding vs. single-bit flips

```bash
safetensors-audit ulp-check model.safetensors --epsilon 1e-5
```

```text
Target tensor:      action_head.bias[0]
Baseline float32:   -1000.0001221  (bits: 11000100011110100000000000000010)
Local 1-ULP step:   6.103516e-05
Decimal +1e-05 test: bits_changed=0  merkle_changed=False
1-ULP bit-flip:     bits_changed=1  merkle_changed=True  (950427885a17afd3... -> 96d27ae56ca16762...)
```

## Python API

```python
from safetensors_audit import (
    generate_ed25519_keypair,
    inspect_safetensors,
    sign_safetensors,
    verify_safetensors,
)

report = inspect_safetensors("model.safetensors")
assert report.total_nans == 0 and report.total_infs == 0

priv_hex, pub_hex = generate_ed25519_keypair()
receipt = sign_safetensors(
    "model.safetensors",
    private_key_hex=priv_hex,
    model_id="org/my-model-v1",
)

result = verify_safetensors(
    "model.safetensors",
    receipt,
    trusted_pubkey_hex=pub_hex,
    expected_model_id="org/my-model-v1",
)
assert result["verified"] is True
```

## Running tests

```bash
python -m unittest discover -s tests -v
```

## Background

Companion tool to [Programming Neural Weights: Zero-Gradient Policies, Raw `.safetensors` Auditing, and Single-Bit Merkle Verification](https://charlesmcgowen.github.io/blog/reading-a-printed-neural-network/).

## License

MIT
