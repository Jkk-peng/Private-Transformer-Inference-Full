"""Plaintext reference dumper for `Bert_ckks::layer_norm_part2_attention`
(transformer_block_one step 2 = "block 2") for layer 0.

The CKKS protocol's step 2 fuses LN_part2 (gamma*sigma_inv*x_avg + beta) with
``linear_1`` (Q/K/V matmul) and the cross-packed ``QK^T``. Layer 0 is run
with the synthetic identity-LN (gamma=1, beta=0, sigma_inv=1, skip_sqrt=1),
so the math reduces to:

    pre_ln = H1                                  # H1 already comes from the HF
                                                 #   embedding LayerNorm (post)
    Q[h, p, k] = sum_i pre_ln[p, i] * Wq[h, i, k] + bq[h, k]      # (12, 128, 64)
    K[h, p, k] = sum_i pre_ln[p, i] * Wk[h, i, k] + bk[h, k]
    V[h, p, k] = sum_i pre_ln[p, i] * Wv[h, i, k] + bv[h, k]

    QK_raw[h, p, q]    = sum_k Q[h, p, k] * K[h, q, k]            # (12, 128, 128)
    QK_scaled[h, p, q] = QK_raw[h, p, q] / sqrt(head_dim)         # /sqrt(64) = /8

The C++ ``bert_cipher_cipher_cross_packing`` does NOT divide by sqrt(d_k).
We dump both versions so the diagnostic can disambiguate.

Usage:

    python scripts/dump_block2_ref.py \
        --weights_dir dataset/quantize/mrpc_uniform/weights_txt \
        --layer 0 \
        --sample_id 0
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


# ---------------------------------------------------------------------------


def load_int_matrix(path: Path) -> np.ndarray:
    return np.loadtxt(str(path), delimiter=",", dtype=np.int64)


def dequantize(arr: np.ndarray, scale_bits: int) -> np.ndarray:
    return arr.astype(np.float64) / float(1 << scale_bits)


def stats(name: str, x: np.ndarray, n_preview: int = 8) -> str:
    flat = x.reshape(-1)
    return (
        f"{name:<32s} shape={tuple(x.shape)!s:>20s} "
        f"abs-max={np.max(np.abs(flat)):.6g}  "
        f"mean={flat.mean():+.6g}  "
        f"std={flat.std():.6g}  "
        f"first[{n_preview}]="
        + np.array2string(flat[:n_preview], precision=4, separator=", ")
    )


# ---------------------------------------------------------------------------


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--weights_dir", type=str,
                   default="dataset/quantize/mrpc_uniform/weights_txt")
    p.add_argument("--layer", type=int, default=0,
                   help="Layer id (0 has identity LN; only layer 0 is supported "
                        "for now since L>=1 needs the previous block's LN_2 "
                        "centred residual which we don't have plaintext for).")
    p.add_argument("--sample_id", type=int, default=0)
    p.add_argument("--out_dir", type=str, default=None,
                   help="Output dir for .npz / .txt summary "
                        "(default: <weights_dir>/../ref).")
    p.add_argument("--num_heads", type=int, default=12)
    p.add_argument("--hidden", type=int, default=768)
    p.add_argument("--head_dim", type=int, default=64)
    p.add_argument("--seq_len", type=int, default=128)
    p.add_argument("--scale", type=int, default=None,
                   help="Override fixed-point scale; default = manifest.scale.")
    args = p.parse_args()

    weights_dir = Path(args.weights_dir)
    if not weights_dir.exists():
        raise SystemExit(f"weights_dir not found: {weights_dir}")

    manifest_path = weights_dir / "manifest.json"
    scale = args.scale
    if manifest_path.exists() and scale is None:
        with open(manifest_path) as f:
            manifest = json.load(f)
        scale = int(manifest.get("scale", 12))
    elif scale is None:
        scale = 12

    out_dir = Path(args.out_dir) if args.out_dir else weights_dir.parent / "ref"
    out_dir.mkdir(parents=True, exist_ok=True)

    layer = args.layer
    sid = args.sample_id

    # ------------------------------------------------------------------
    # 1. Load H1 (post-embedding LN, shape (seq_len, hidden), scale 2^scale)
    # ------------------------------------------------------------------
    h1_path = weights_dir / f"inputs_{sid}_data.txt"
    H1_int = load_int_matrix(h1_path)
    if H1_int.shape != (args.seq_len, args.hidden):
        raise SystemExit(
            f"H1 shape {H1_int.shape} != expected ({args.seq_len}, {args.hidden})"
        )
    H1 = dequantize(H1_int, scale)

    if layer != 0:
        raise SystemExit(
            "layer >= 1 not supported here: it would require the previous "
            "block's centred residual (x_flat_avg) which the protocol "
            "produces but the plaintext path doesn't have a stand-alone "
            "snapshot for. Use BLB_CKKS_DEBUG_DUMP=1's reveal_stats from "
            "the C++ run as the L>=1 reference instead.")

    pre_ln = H1.copy()           # identity LN for layer 0

    # ------------------------------------------------------------------
    # 2. Load Q/K/V weights and biases for this layer.
    #    File layout (per hf_to_blb.py ``export_layer``):
    #      weight  : (n_heads * hidden, head_dim)
    #      bias    : (n_heads * head_dim,) flat, 1 per line
    # ------------------------------------------------------------------
    n_heads, hidden, head_dim, seq_len = (
        args.num_heads, args.hidden, args.head_dim, args.seq_len)
    prefix = f"bert.encoder.layer.{layer}"

    qkv = {}
    for name in ("query", "key", "value"):
        W_int = load_int_matrix(weights_dir / f"{prefix}.attention.self.{name}.weight.txt")
        b_int = load_int_matrix(weights_dir / f"{prefix}.attention.self.{name}.bias.txt")
        if W_int.shape != (n_heads * hidden, head_dim):
            raise SystemExit(
                f"{name}.weight shape {W_int.shape} != expected "
                f"({n_heads * hidden}, {head_dim})")
        b_flat = b_int.reshape(-1)
        if b_flat.size != n_heads * head_dim:
            raise SystemExit(
                f"{name}.bias size {b_flat.size} != expected {n_heads * head_dim}")
        # (n_heads, hidden, head_dim)
        W = dequantize(W_int.reshape(n_heads, hidden, head_dim), scale)
        b = dequantize(b_flat.reshape(n_heads, head_dim), scale)
        qkv[name] = (W, b)

    # ------------------------------------------------------------------
    # 3. Compute Q, K, V per head: out[h, p, k] = pre_ln @ W[h] + b[h]
    #    pre_ln shape (seq_len, hidden); W[h] shape (hidden, head_dim)
    # ------------------------------------------------------------------
    Q = np.zeros((n_heads, seq_len, head_dim), dtype=np.float64)
    K = np.zeros_like(Q)
    V = np.zeros_like(Q)
    for h in range(n_heads):
        Q[h] = pre_ln @ qkv["query"][0][h] + qkv["query"][1][h][None, :]
        K[h] = pre_ln @ qkv["key"  ][0][h] + qkv["key"  ][1][h][None, :]
        V[h] = pre_ln @ qkv["value"][0][h] + qkv["value"][1][h][None, :]

    # ------------------------------------------------------------------
    # 4. QK^T per head — both unscaled and divided by sqrt(d_k).
    # ------------------------------------------------------------------
    QK_raw = np.zeros((n_heads, seq_len, seq_len), dtype=np.float64)
    for h in range(n_heads):
        QK_raw[h] = Q[h] @ K[h].T
    QK_scaled = QK_raw / np.sqrt(head_dim)

    # ------------------------------------------------------------------
    # 5. Save NPZ (full tensors) + a textual summary.
    # ------------------------------------------------------------------
    npz_path = out_dir / f"block2_L{layer}_S{sid}.npz"
    np.savez_compressed(
        npz_path,
        H1=H1, pre_ln=pre_ln,
        Q=Q, K=K, V=V,
        QK_raw=QK_raw, QK_scaled=QK_scaled,
        scale_bits=scale,
    )

    summary = []
    summary.append(f"Block 2 plaintext reference (layer {layer}, sample {sid}, "
                   f"scale 2^{scale}) — produced by dump_block2_ref.py")
    summary.append(stats("H1", H1))
    summary.append(stats("pre_ln (=H1 for L0)", pre_ln))
    for h in range(min(3, n_heads)):
        summary.append(stats(f"Q[h={h}]", Q[h]))
    for h in range(min(3, n_heads)):
        summary.append(stats(f"K[h={h}]", K[h]))
    for h in range(min(3, n_heads)):
        summary.append(stats(f"V[h={h}]", V[h]))
    for h in range(n_heads):
        summary.append(stats(f"QK_raw[h={h}]",    QK_raw[h]))
    for h in range(n_heads):
        summary.append(stats(f"QK_scaled[h={h}]", QK_scaled[h]))
    # Per-row CLS preview (token 0) for the heads, useful to compare
    # against C++ ct[0..15] decoded slot values: row 0 of QK^T per head.
    summary.append("")
    summary.append("--- QK_raw[h, row=0, col=0..15] (per head) ---")
    for h in range(n_heads):
        row0 = QK_raw[h, 0, :16]
        summary.append(
            f"  head {h:>2d}: "
            + np.array2string(row0, precision=4, separator=", ", max_line_width=200))
    summary.append("")
    summary.append("--- QK_scaled[h, row=0, col=0..15] (per head, /=sqrt(d_k)) ---")
    for h in range(n_heads):
        row0 = QK_scaled[h, 0, :16]
        summary.append(
            f"  head {h:>2d}: "
            + np.array2string(row0, precision=4, separator=", ", max_line_width=200))
    summary.append("")
    summary.append("--- V[h, row=0, col=0..15] (per head) ---")
    for h in range(n_heads):
        row0 = V[h, 0, :16]
        summary.append(
            f"  head {h:>2d}: "
            + np.array2string(row0, precision=4, separator=", ", max_line_width=200))

    txt_path = out_dir / f"block2_L{layer}_S{sid}.summary.txt"
    txt_path.write_text("\n".join(summary) + "\n")

    print(f"Saved {npz_path}")
    print(f"Saved {txt_path}")
    print()
    print("\n".join(summary[:30]))


if __name__ == "__main__":
    main()
