"""Reverse-engineer the BLB CKKS cross-packing slot layout.

Run with the C++ side under ``BLB_DELTA_WEIGHT=1 BLB_DUMP_FULL_SLOTS=path``,
then feed the dump back here.

Math under the override (set in ``ckks_bert_basic.cpp``):

    W_q[h=0][i=0][k=0] = W_k[h=0][i=0][k=0] = W_v[h=0][i=0][k=0] = 1.0
    everything else in Q/K/V weights = 0;  Q/K/V biases = 0

implies (per head h, sequence position p, head_dim col k):

    Q[h=0][p][0]    = H1[p][0]              else 0
    K[h=0][p][0]    = H1[p][0]              else 0
    V[h=0][p][0]    = H1[p][0]              else 0
    QK^T[h=0][p,q]  = H1[p][0] * H1[q][0]   else 0       (rank-1 outer product)

So in the C++ output cts:

  * Out of the 6 V cts, only the one cross-packing head 0 has any nonzero
    slot; that ct's nonzero slots equal (some permutation of) the 128
    values H1[:,0]. All other slots in that ct, AND every slot in the 5
    other V cts, should be approximately zero.

  * Out of the 12 QK^T cts, only the one for head 0 has nonzero slots; its
    nonzero slots equal (some permutation of) the 16384 outer-product
    values H1[p][0] * H1[q][0]. All other slots should be approximately
    zero.

This script reads the dump file (one line per ct, space-separated:
    ``L<layer> <tag> <ct><idx> local<local> <slot0> <slot1> ...``)
plus ``inputs_<sample>_data.txt`` to know H1[:,0], and prints:

  - per-ct stats (abs-max, count of "active" slots)
  - which ct(s) actually contain nonzero data ("head 0" cts)
  - for each active ct, its slot-by-slot mapping back to the rank-1 outer
    product or the 1-D vector H1[:,0]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def parse_dump(path: Path):
    cts = []
    for line in path.read_text().splitlines():
        toks = line.strip().split()
        if len(toks) < 5:
            continue
        layer_tok, tag, ct_tok, local_tok, *slot_toks = toks
        try:
            slots = np.fromiter((float(t) for t in slot_toks), dtype=np.float64,
                                count=len(slot_toks))
        except ValueError:
            continue
        cts.append({
            "layer": layer_tok,
            "tag": tag,
            "ct_str": ct_tok,
            "local_str": local_tok,
            "slots": slots,
        })
    return cts


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dump", required=True,
                   help="Path to the full-slot dump produced by"
                        " BLB_DUMP_FULL_SLOTS")
    p.add_argument("--inputs",
                   default="dataset/quantize/mrpc_uniform/weights_txt/inputs_0_data.txt",
                   help="Path to inputs_<sample>_data.txt to read H1")
    p.add_argument("--scale", type=int, default=12)
    p.add_argument("--threshold", type=float, default=1e-3,
                   help="abs-value threshold to call a slot 'active'")
    p.add_argument("--seq_len", type=int, default=128)
    p.add_argument("--hidden", type=int, default=768)
    args = p.parse_args()

    cts = parse_dump(Path(args.dump))
    print(f"Parsed {len(cts)} ct dumps from {args.dump}")
    if not cts:
        return
    H1_int = np.loadtxt(args.inputs, delimiter=",", dtype=np.int64)
    H1 = H1_int.astype(np.float64) / float(1 << args.scale)
    if H1.shape != (args.seq_len, args.hidden):
        print(f"WARN: H1 shape {H1.shape} != expected ({args.seq_len},{args.hidden})")
    h_col0 = H1[:, 0]                                  # (128,)
    QK_outer = np.outer(h_col0, h_col0)                # (128, 128)
    print(f"H1[:,0]: shape={h_col0.shape}"
          f" abs-max={np.abs(h_col0).max():.6g}"
          f" mean={h_col0.mean():+.6g} std={h_col0.std():.6g}"
          f" first[8]={h_col0[:8].round(4).tolist()}")
    print(f"QK_outer = H1[:,0] (x) H1[:,0]: shape={QK_outer.shape}"
          f" abs-max={np.abs(QK_outer).max():.6g}"
          f" mean={QK_outer.mean():+.6g} std={QK_outer.std():.6g}")

    # ------------------------------------------------------------------
    # 1. Identify which cts actually carry nonzero data (head 0 cts).
    # ------------------------------------------------------------------
    print()
    print("=" * 100)
    print(f"{'ct_str':<8}{'tag':<6}{'abs-max':>12}{'std':>12}"
          f"{'#active(>thr)':>18}{'note':>20}")
    print("=" * 100)
    head0_qk_cts = []
    head0_v_cts = []
    for c in cts:
        s = c["slots"]
        am = float(np.abs(s).max())
        sd = float(s.std())
        active = int((np.abs(s) > args.threshold).sum())
        note = ""
        if c["tag"].startswith("QK"):
            if am > 1.0 and active > 1000:
                note = "head-0 candidate"
                head0_qk_cts.append(c)
            else:
                note = "should be near-0"
        else:
            if am > 0.1 and active > 50:
                note = "head-0 candidate"
                head0_v_cts.append(c)
            else:
                note = "should be near-0"
        print(f"{c['ct_str']:<8}{c['tag']:<6}{am:>12.5g}{sd:>12.5g}"
              f"{active:>18d}{note:>20s}")

    # ------------------------------------------------------------------
    # 2. For each "head-0 candidate" V ct: try to map slots back to H1[:,0]
    #    by sliding over candidate sub-blocks.
    # ------------------------------------------------------------------
    print()
    print("--- V (head-0 candidate) slot-block analysis ---")
    for c in head0_v_cts:
        s = c["slots"]
        n = len(s)
        block = args.seq_len  # 128
        n_blocks = n // block
        print()
        print(f"{c['ct_str']:<8} {c['tag']:<6} (full) abs-max={np.abs(s).max():.5g}"
              f" std={s.std():.5g}  n_blocks={n_blocks} of size {block}")
        # For each 128-block, see which "active" rows of H1[:,0] best match.
        # We test contiguous and (head_dim-strided) layouts.
        for b in range(min(n_blocks, 16)):
            blk = s[b*block:(b+1)*block]
            am = float(np.abs(blk).max())
            if am < args.threshold:
                continue
            # Compare to h_col0 directly (contiguous) and to a transposed
            # variant.
            corr = float(np.corrcoef(blk, h_col0)[0, 1]) if h_col0.std() > 0 else 0.0
            # Find best-matching index map: argmax-overlap by position.
            sub16 = blk[:16]
            print(f"  block {b:>3d}  abs-max={am:.5g}"
                  f"  std={blk.std():.5g}  corr-with-H1[:,0]={corr:+.4f}"
                  f"  first[8]={sub16[:8].round(4).tolist()}")

    # ------------------------------------------------------------------
    # 3. For each "head-0 candidate" QK^T ct: search for the full outer
    #    product H1[p][0] * H1[q][0] match. We try the natural row-major
    #    (p*128 + q) layout first, then transposed, then a full slot
    #    "argmax-correlate" search.
    # ------------------------------------------------------------------
    print()
    print("--- QK^T (head-0 candidate) outer-product alignment ---")
    flat_outer = QK_outer.reshape(-1)
    flat_outer_T = QK_outer.T.reshape(-1)
    for c in head0_qk_cts:
        s = c["slots"]
        n = len(s)
        if n != flat_outer.size:
            print(f"{c['ct_str']}: slot count {n} != {flat_outer.size}; skipping")
            continue
        # Direct correlate
        cr = float(np.corrcoef(s, flat_outer)[0, 1])
        ct = float(np.corrcoef(s, flat_outer_T)[0, 1])
        print()
        print(f"{c['ct_str']:<8} {c['tag']:<6}: "
              f"corr(slots, outer_pq)={cr:+.4f}, corr(slots, outer_qp)={ct:+.4f}")
        # Slot-by-slot scan: for each (i, j), check if s[i*128 + j]
        # ≈ H1[i][0]*H1[j][0].
        s_resh = s.reshape(args.seq_len, args.seq_len)
        diff = s_resh - QK_outer
        diff_T = s_resh - QK_outer.T
        print(f"            ||slots - outer_pq||   = {np.linalg.norm(diff):.5g}"
              f" max-abs={np.abs(diff).max():.5g}")
        print(f"            ||slots - outer_qp||   = {np.linalg.norm(diff_T):.5g}"
              f" max-abs={np.abs(diff_T).max():.5g}")
        # Slot block-abs-max histogram
        n_blk = n // 128
        blk_abs = np.zeros(n_blk)
        for b in range(n_blk):
            blk_abs[b] = float(np.abs(s[b*128:(b+1)*128]).max())
        print(f"            block_abs_max non-zero count = "
              f"{int((blk_abs > args.threshold).sum())}/{n_blk}"
              f"  blk_abs[0..15] = {blk_abs[:16].round(3).tolist()}")


if __name__ == "__main__":
    main()
