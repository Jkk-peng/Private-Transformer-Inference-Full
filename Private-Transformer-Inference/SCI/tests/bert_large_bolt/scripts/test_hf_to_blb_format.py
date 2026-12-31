"""Format-parity test for ``hf_to_blb.py``.

This test does NOT download a HuggingFace model. It builds a tiny synthetic
"fake BERT" state_dict, runs the exporter's *write* functions, then reads the
resulting txt files with a faithful Python re-implementation of the C++
parsers (``bert_utils.cpp``: ``read_data``, ``read_bias``, ``read_qkv_weights``,
``read_qkv_bias``). It asserts that every value round-trips exactly to verify
that the file layout we produce is consistent with what the BFV/CKKS C++
binaries expect at load time.

Run:
    python scripts/test_hf_to_blb_format.py

Returns non-zero exit code on any mismatch.
"""

from __future__ import annotations

import os
import sys
import tempfile
import shutil
from pathlib import Path

import numpy as np
import torch

# Allow ``import hf_to_blb`` even when this file is run directly.
sys.path.insert(0, str(Path(__file__).resolve().parent))
import hf_to_blb  # noqa: E402


# --------------------------------------------------------------------------
# Faithful re-implementations of the four C++ read functions in Python.
# Source: SCI/tests/bert_large_bolt/bert_utils.cpp
# --------------------------------------------------------------------------


def cpp_read_data(filename: str) -> list[list[int]]:
    """Mirror of ``vector<vector<uint64_t>> read_data(...)``."""
    out: list[list[int]] = []
    with open(filename) as f:
        for line in f:
            line = line.rstrip("\n")
            if not line:
                continue
            row = [int(x) for x in line.split(",")]
            out.append(row)
    return out


def cpp_read_bias(filename: str, output_dim: int) -> list[int]:
    """Mirror of ``vector<uint64_t> read_bias(filename, output_dim)``.

    Note the C++ semantics: it counts *lines* not numbers, every
    ``output_dim`` lines it copies the cell-buffer to ``data`` and resets.
    The function returns the *last* full chunk.
    """
    data: list[int] = []
    sub_mat: list[int] = []
    row_counting = 0
    with open(filename) as f:
        for line in f:
            line = line.rstrip("\n")
            if not line:
                continue
            for cell in line.split(","):
                sub_mat.append(int(cell))
            row_counting += 1
            if row_counting == output_dim:
                data = list(sub_mat)
                sub_mat = []
                row_counting = 0
    return data


def cpp_read_qkv_weights(filename: str, hidden: int = 768) -> list[list[list[int]]]:
    """Mirror of ``read_qkv_weights``.

    Reads a CSV file where every ``hidden`` lines is one head's
    (``hidden``, ``head_dim``) sub-matrix, and accumulates them into a list
    of ``(hidden, head_dim)`` matrices, one per head.
    """
    data: list[list[list[int]]] = []
    sub_mat: list[list[int]] = []
    row_counting = 0
    with open(filename) as f:
        for line in f:
            line = line.rstrip("\n")
            if not line:
                continue
            row = [int(x) for x in line.split(",")]
            sub_mat.append(row)
            row_counting += 1
            if row_counting == hidden:
                data.append(sub_mat)
                sub_mat = []
                row_counting = 0
    return data


def cpp_read_qkv_bias(filename: str, head_dim: int = 64) -> list[list[int]]:
    """Mirror of ``read_qkv_bias``: every ``head_dim`` lines = one head."""
    data: list[list[int]] = []
    sub_mat: list[int] = []
    row_counting = 0
    with open(filename) as f:
        for line in f:
            line = line.rstrip("\n")
            if not line:
                continue
            for cell in line.split(","):
                sub_mat.append(int(cell))
            row_counting += 1
            if row_counting == head_dim:
                data.append(sub_mat)
                sub_mat = []
                row_counting = 0
    return data


# --------------------------------------------------------------------------
# Tiny synthetic state dict (pretends to be the only entries of a BERT state)
# --------------------------------------------------------------------------


def make_fake_bert(hidden=768, n_heads=12, head_dim=64,
                   inter=3072, num_class=2, num_layers=2,
                   seed=0) -> dict[str, torch.Tensor]:
    """Returns just enough state-dict keys for ``export_layer`` &
    ``export_pool_classifier`` to run.
    """
    rng = np.random.default_rng(seed)
    sd: dict[str, torch.Tensor] = {}

    def rand(*shape):
        return torch.from_numpy(rng.standard_normal(shape).astype(np.float32))

    for L in range(num_layers):
        prefix = f"bert.encoder.layer.{L}"
        for nm in ("query", "key", "value"):
            sd[f"{prefix}.attention.self.{nm}.weight"] = rand(hidden, hidden)
            sd[f"{prefix}.attention.self.{nm}.bias"] = rand(hidden)
        sd[f"{prefix}.attention.output.dense.weight"] = rand(hidden, hidden)
        sd[f"{prefix}.attention.output.dense.bias"] = rand(hidden)
        sd[f"{prefix}.attention.output.LayerNorm.weight"] = rand(hidden)
        sd[f"{prefix}.attention.output.LayerNorm.bias"] = rand(hidden)
        sd[f"{prefix}.intermediate.dense.weight"] = rand(inter, hidden)
        sd[f"{prefix}.intermediate.dense.bias"] = rand(inter)
        sd[f"{prefix}.output.dense.weight"] = rand(hidden, inter)
        sd[f"{prefix}.output.dense.bias"] = rand(hidden)
        sd[f"{prefix}.output.LayerNorm.weight"] = rand(hidden)
        sd[f"{prefix}.output.LayerNorm.bias"] = rand(hidden)

    sd["bert.pooler.dense.weight"] = rand(hidden, hidden)
    sd["bert.pooler.dense.bias"] = rand(hidden)
    sd["classifier.weight"] = rand(num_class, hidden)
    sd["classifier.bias"] = rand(num_class)
    return sd


# --------------------------------------------------------------------------
# Reference computations: derive the integers we *expect* the C++ side to see
# from the float HF state, mirroring what ``export_layer`` does internally.
# --------------------------------------------------------------------------


def expected_qkv_packed(W_hf: torch.Tensor, hidden: int, n_heads: int,
                        head_dim: int, scale: int) -> np.ndarray:
    """The (n_heads, hidden, head_dim) int tensor we expect on disk."""
    W_in_out = W_hf.t().contiguous()
    W_blb = W_in_out.view(hidden, n_heads, head_dim).permute(1, 0, 2).contiguous()
    return hf_to_blb.quantize(W_blb, scale)  # int64 ndarray


def expected_qkv_bias_packed(b_hf: torch.Tensor, n_heads: int, head_dim: int,
                             scale: int) -> np.ndarray:
    return hf_to_blb.quantize(b_hf.view(n_heads, head_dim), scale)


# --------------------------------------------------------------------------
# Tests
# --------------------------------------------------------------------------


def test_layer_layout(out_root: Path, sd: dict, hidden: int, n_heads: int,
                      head_dim: int, inter: int, layer_idx: int,
                      weight_scales: list[int], bias_scales: list[int],
                      ln_scale: int) -> None:
    prefix = f"bert.encoder.layer.{layer_idx}"
    # ---- QKV weights ----
    for sub_idx, name in enumerate(("query", "key", "value")):
        path = out_root / f"{prefix}.attention.self.{name}.weight.txt"
        on_disk = cpp_read_qkv_weights(str(path), hidden=hidden)
        # Shape check
        assert len(on_disk) == n_heads, \
            f"{name}.weight.txt: expected {n_heads} heads, got {len(on_disk)}"
        for h, mat in enumerate(on_disk):
            assert len(mat) == hidden, \
                f"{name}.weight.txt head {h}: rows {len(mat)} != {hidden}"
            for row in mat:
                assert len(row) == head_dim, \
                    f"{name}.weight.txt head {h}: cols {len(row)} != {head_dim}"
        # Value check
        expected = expected_qkv_packed(
            sd[f"{prefix}.attention.self.{name}.weight"],
            hidden, n_heads, head_dim, weight_scales[0])
        actual = np.asarray(on_disk, dtype=np.int64)
        assert actual.shape == expected.shape, (actual.shape, expected.shape)
        assert (actual == expected).all(), \
            f"{name}.weight values differ (max diff={int(np.abs(actual - expected).max())})"

    # ---- QKV biases ----
    for name in ("query", "key", "value"):
        path = out_root / f"{prefix}.attention.self.{name}.bias.txt"
        on_disk = cpp_read_qkv_bias(str(path), head_dim=head_dim)
        assert len(on_disk) == n_heads
        for vec in on_disk:
            assert len(vec) == head_dim
        expected = expected_qkv_bias_packed(
            sd[f"{prefix}.attention.self.{name}.bias"], n_heads, head_dim,
            bias_scales[0])
        actual = np.asarray(on_disk, dtype=np.int64)
        assert actual.shape == expected.shape
        assert (actual == expected).all()

    # ---- Attention output dense ----
    path = out_root / f"{prefix}.attention.output.dense.weight.txt"
    on_disk = np.asarray(cpp_read_data(str(path)), dtype=np.int64)
    expected = hf_to_blb.quantize(
        sd[f"{prefix}.attention.output.dense.weight"].t(), weight_scales[1])
    assert on_disk.shape == expected.shape == (hidden, hidden), \
        (on_disk.shape, expected.shape)
    assert (on_disk == expected).all()

    path = out_root / f"{prefix}.attention.output.dense.bias.txt"
    on_disk = np.asarray(cpp_read_bias(str(path), output_dim=hidden), dtype=np.int64)
    expected = hf_to_blb.quantize(
        sd[f"{prefix}.attention.output.dense.bias"], bias_scales[1])
    assert on_disk.shape == expected.shape == (hidden,)
    assert (on_disk == expected).all()

    # ---- LayerNorm (post-attention) ----
    for nm in ("weight", "bias"):
        path = out_root / f"{prefix}.attention.output.LayerNorm.{nm}.txt"
        on_disk = np.asarray(cpp_read_bias(str(path), output_dim=hidden), dtype=np.int64)
        expected = hf_to_blb.quantize(
            sd[f"{prefix}.attention.output.LayerNorm.{nm}"], ln_scale)
        assert on_disk.shape == expected.shape == (hidden,)
        assert (on_disk == expected).all()

    # ---- Intermediate ----
    path = out_root / f"{prefix}.intermediate.dense.weight.txt"
    on_disk = np.asarray(cpp_read_data(str(path)), dtype=np.int64)
    expected = hf_to_blb.quantize(
        sd[f"{prefix}.intermediate.dense.weight"].t(), weight_scales[2])
    assert on_disk.shape == expected.shape == (hidden, inter)
    assert (on_disk == expected).all()

    path = out_root / f"{prefix}.intermediate.dense.bias.txt"
    on_disk = np.asarray(cpp_read_bias(str(path), output_dim=inter), dtype=np.int64)
    expected = hf_to_blb.quantize(sd[f"{prefix}.intermediate.dense.bias"],
                                  bias_scales[2])
    assert on_disk.shape == expected.shape == (inter,)
    assert (on_disk == expected).all()

    # ---- Output dense (FFN) ----
    path = out_root / f"{prefix}.output.dense.weight.txt"
    on_disk = np.asarray(cpp_read_data(str(path)), dtype=np.int64)
    expected = hf_to_blb.quantize(sd[f"{prefix}.output.dense.weight"].t(),
                                  weight_scales[3])
    assert on_disk.shape == expected.shape == (inter, hidden)
    assert (on_disk == expected).all()

    path = out_root / f"{prefix}.output.dense.bias.txt"
    on_disk = np.asarray(cpp_read_bias(str(path), output_dim=hidden), dtype=np.int64)
    expected = hf_to_blb.quantize(sd[f"{prefix}.output.dense.bias"],
                                  bias_scales[3])
    assert on_disk.shape == expected.shape == (hidden,)
    assert (on_disk == expected).all()

    # ---- LayerNorm (post-FFN) ----
    for nm in ("weight", "bias"):
        path = out_root / f"{prefix}.output.LayerNorm.{nm}.txt"
        on_disk = np.asarray(cpp_read_bias(str(path), output_dim=hidden), dtype=np.int64)
        expected = hf_to_blb.quantize(
            sd[f"{prefix}.output.LayerNorm.{nm}"], ln_scale)
        assert on_disk.shape == expected.shape == (hidden,)
        assert (on_disk == expected).all()

    print(f"  layer {layer_idx}: all 16 weight/bias files round-tripped exactly")


def test_pool_classifier(out_root: Path, sd: dict, hidden: int,
                         num_class: int, scale: int) -> None:
    path = out_root / "bert.pooler.dense.weight.txt"
    on_disk = np.asarray(cpp_read_data(str(path)), dtype=np.int64)
    expected = hf_to_blb.quantize(sd["bert.pooler.dense.weight"].t(), scale)
    assert on_disk.shape == expected.shape == (hidden, hidden)
    assert (on_disk == expected).all()

    path = out_root / "bert.pooler.dense.bias.txt"
    on_disk = np.asarray(cpp_read_bias(str(path), output_dim=hidden), dtype=np.int64)
    expected = hf_to_blb.quantize(sd["bert.pooler.dense.bias"], scale)
    assert on_disk.shape == expected.shape == (hidden,)
    assert (on_disk == expected).all()

    path = out_root / "classifier.weight.txt"
    on_disk = np.asarray(cpp_read_data(str(path)), dtype=np.int64)
    expected = hf_to_blb.quantize(sd["classifier.weight"].t(), scale)
    assert on_disk.shape == expected.shape == (hidden, num_class)
    assert (on_disk == expected).all()

    path = out_root / "classifier.bias.txt"
    on_disk = np.asarray(cpp_read_bias(str(path), output_dim=num_class), dtype=np.int64)
    expected = hf_to_blb.quantize(sd["classifier.bias"], scale)
    assert on_disk.shape == expected.shape == (num_class,)
    assert (on_disk == expected).all()

    print("  pooler + classifier files round-tripped exactly")


def test_input_sample(out_root: Path, idx: int, max_length: int, hidden: int,
                      H1_float: torch.Tensor, attn_mask: torch.Tensor,
                      scale: int, mask_value: int) -> None:
    path = out_root / f"inputs_{idx}_data.txt"
    on_disk = np.asarray(cpp_read_data(str(path)), dtype=np.int64)
    expected = hf_to_blb.quantize(H1_float, scale)
    assert on_disk.shape == expected.shape == (max_length, hidden)
    assert (on_disk == expected).all()

    path = out_root / f"inputs_{idx}_mask.txt"
    on_disk = np.asarray(cpp_read_bias(str(path), output_dim=max_length), dtype=np.int64)
    am = attn_mask.cpu().numpy().astype(np.int64)
    expected = np.where(am == 0, mask_value, 0).astype(np.int64)
    assert on_disk.shape == expected.shape == (max_length,)
    assert (on_disk == expected).all()
    print(f"  input sample {idx}: data + mask files round-tripped exactly")


def main():
    # ---- A miniature model so the test runs in <1s ----
    hidden, n_heads, head_dim = 32, 4, 8
    inter = 4 * hidden
    num_class = 2
    num_layers = 2
    max_length = 16
    scale = 12
    ln_scale = 12
    mask_value = -10000

    sd = make_fake_bert(hidden=hidden, n_heads=n_heads, head_dim=head_dim,
                        inter=inter, num_class=num_class,
                        num_layers=num_layers, seed=0)

    tmp = Path(tempfile.mkdtemp(prefix="hf_to_blb_test_"))
    weights_dir = tmp / "weights_txt"
    weights_dir.mkdir(parents=True)
    print(f"Test sandbox: {tmp}")

    try:
        # ---- Scale tables ----
        x_scale, w_scale, b_scale = hf_to_blb.make_scale_tables(
            num_layers, uniform=scale, use_protocol=False)
        for L in range(num_layers):
            ws = [int(w_scale[i, L]) for i in range(4)]
            bs = [int(b_scale[i, L]) for i in range(4)]
            hf_to_blb.export_layer(sd, L, hidden, n_heads, head_dim, inter,
                                   weight_scales=ws, bias_scales=bs,
                                   ln_scale=ln_scale, out_root=weights_dir)
            test_layer_layout(weights_dir, sd, hidden, n_heads, head_dim, inter,
                              layer_idx=L, weight_scales=ws, bias_scales=bs,
                              ln_scale=ln_scale)

        hf_to_blb.export_pool_classifier(sd, num_class,
                                         weight_scale=scale, bias_scale=scale,
                                         out_root=weights_dir)
        test_pool_classifier(weights_dir, sd, hidden, num_class, scale)

        # ---- Synthetic input sample ----
        rng = np.random.default_rng(123)
        H1 = torch.from_numpy(rng.standard_normal((max_length, hidden)).astype(np.float32))
        am = torch.tensor([1] * (max_length - 4) + [0] * 4, dtype=torch.int64)
        hf_to_blb.export_input_sample(0, H1, am, scale=scale,
                                      mask_value=mask_value, out_root=weights_dir)
        test_input_sample(weights_dir, 0, max_length, hidden, H1, am,
                          scale=scale, mask_value=mask_value)

        # ---- Scale-table round-trip via the legacy mode (uses 12 layers) ----
        x12, w12, b12 = hf_to_blb.make_scale_tables(12, uniform=None,
                                                    use_protocol=True)
        assert x12.shape == w12.shape == b12.shape == (4, 12)
        # Spot-check known values from bert.py::automatic_scale(original=True)
        assert int(x12[0, 0]) == 5 and int(w12[0, 0]) == 6 and int(b12[0, 0]) == 11
        assert int(x12[3, 9]) == 4 and int(w12[3, 9]) == 4 and int(b12[3, 9]) == 8
        print("  scale tables (protocol mode) match bert.py defaults")

        print("\nALL TESTS PASSED")
    finally:
        # leave the sandbox alone if the test failed; otherwise clean up
        if os.environ.get("KEEP_TEST_SANDBOX") == "1":
            print(f"  (kept {tmp} because KEEP_TEST_SANDBOX=1)")
        else:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
