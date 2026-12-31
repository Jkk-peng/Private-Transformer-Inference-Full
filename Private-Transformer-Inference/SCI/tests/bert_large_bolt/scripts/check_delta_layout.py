"""check_delta_layout.py: verify what BSGS produces for delta(0,0,0) and
the layout of slot indices we should expect (per BSGS simulator).

We embed the known H1[:,0][0..7] from the latest C++ debug dump into a
random-seed-0 X so we can directly compare slot[0..7] from BSGS to the
C++ alice debug values.
"""
import os, sys, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from bsgs_per_half import bsgs_per_half
from bsgs_simulator import (
    pack_input_column_first, encode_weight_pack, expected_v_slot_layout
)

L = 128
D = 768
num_heads = 12
head_dim = 64
slot_count = 16384
image_size = L
n1 = 8
num_diag = slot_count // image_size // 2
n2 = num_diag // n1

np.random.seed(0)
X = np.random.randn(L, D)
known_x_col0 = np.array([0.17041, -0.290283, -0.325684, -0.10498,
                         0.0300293, -0.258545, -0.0322266, -0.0407715])
X[:8, 0] = known_x_col0

W = np.zeros((num_heads, D, head_dim))
W[0, 0, 0] = 1.0

cts = pack_input_column_first(X, slot_count, image_size)
w1 = encode_weight_pack(W, 0, slot_count, image_size, n1, False)
w2 = encode_weight_pack(W, 0, slot_count, image_size, n1, True)
out = bsgs_per_half(cts, w1, w2, slot_count, image_size, n1, n2)

print("BSGS-sim out[0..15]   :", out[:16])
print("BSGS-sim out[128..135]:", out[128:136])
print("Expected H1[:,0][0..7]:", known_x_col0)

V_full = np.zeros((num_heads, L, head_dim))
V_full[0] = X @ W[0]
expected = expected_v_slot_layout(V_full, (0, 1), slot_count, image_size)
print("expected_v[0..15]   :", expected[:16])
print("expected_v[128..135]:", expected[128:136])
print("match (sim==expected):", np.allclose(out, expected, atol=1e-9))

cpp = np.array([0.170356, -0.441166, 0.0720004, 0.13453,
                -0.995827, -0.438961, 0.658521, -0.548887])
print("C++ slot[0..7]       :", cpp)
print("Sim - C++ slot[0..7] :", out[:8] - cpp)
