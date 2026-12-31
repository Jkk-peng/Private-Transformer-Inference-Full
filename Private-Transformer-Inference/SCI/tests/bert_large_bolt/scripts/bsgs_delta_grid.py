"""bsgs_delta_grid.py
=========================

Sweep ``W[h=0, r, c]=1`` for r in {0, 1, ..., 63, 64, 65, ..., 127, 128, ..., 767}
and c in {0, 1, ..., 7, 8, 16, 32, 56, 63}, and report whether the BSGS
output matches ``X @ W`` at the expected slot range. Helps localize
which (i_strip, j_diag, l_diag) combinations are correct vs broken in
the existing CKKS-port BSGS algorithm.
"""

import numpy as np
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from bsgs_simulator import run_test


def main():
    np.random.seed(0)
    L = 128
    D = 768
    num_heads = 12
    head_dim = 64
    slot_count = 16384
    image_size = L
    X = np.random.randn(L, D)

    rs = list(range(0, 8)) + [16, 32, 56, 63, 64, 65, 70, 127, 128, 192, 256, 384, 700, 767]
    cs = [0, 1, 2, 3, 7, 8, 16, 32, 56, 63]

    print(f"{'r':>4} {'c':>4} {'i':>3} {'j':>3} {'l':>3} {'j%n1':>5} {'j//n1':>6} | "
          f"{'expmax':>9} {'outmax':>9} {'diffmax':>9} match")
    n1 = 8
    num_diag = slot_count // image_size // 2  # 64
    for r in rs:
        for c in cs:
            i_strip = r // num_diag
            j_diag = r % num_diag
            l_diag = (c - j_diag) % num_diag  # since (j+l)%num_diag = c
            W = np.zeros((num_heads, D, head_dim))
            W[0, r, c] = 1.0
            res = run_test(X, W, head_pair_idx=0, slot_count=slot_count,
                           image_size=image_size, n1=n1)
            mark = "OK" if res["match"] else "BAD"
            print(f"{r:>4} {c:>4} {i_strip:>3} {j_diag:>3} {l_diag:>3} "
                  f"{l_diag % n1:>5} {l_diag // n1:>6} | "
                  f"{res['abs_max_expected']:9.4f} {res['abs_max_out']:9.4f} "
                  f"{res['abs_max_diff']:9.4f} {mark}")


if __name__ == "__main__":
    main()
