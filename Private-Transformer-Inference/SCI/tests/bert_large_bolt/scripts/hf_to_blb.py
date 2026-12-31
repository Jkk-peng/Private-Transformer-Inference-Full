"""HuggingFace BERT -> BLB (Breaking the Layer Barrier) txt converter.

This tool exports a HuggingFace classification BERT (e.g.
``textattack/bert-base-uncased-MRPC``) into the *.txt format that the
``bolt_bert_large`` (BFV/BOLT) and ``ckks_bert_large_main`` (CKKS/BLB)
binaries in ``SCI/tests/bert_large_bolt`` expect.

Design choices (matched to the user's requirement of "no per-linear
calibrated quantization, keep the plaintext weights"):

* Weights, biases, LayerNorm gamma/beta and the input embedding tensor
  are all rounded to int64 with a SINGLE uniform fixed-point scale
  ``--scale`` (default 12). The C++ protocol still requires integers, so
  this is the minimum-loss faithful representation of the FP32 weights.
* The 4x12 per-linear ``x_scale`` / ``w_scale`` / ``b_scale`` tables
  (which ``bert.py`` and ``bert.cpp`` use as protocol parameters for
  intermediate rescales) are written out as the *same* uniform value by
  default. Pass ``--protocol_scales`` to fall back to ``bert.py``'s
  legacy 5/6/11/etc. tables (required for BFV, which has a small
  plain_modulus and would otherwise overflow).
* The HF tokenizer + BERT embeddings (word + position + token-type +
  LayerNorm) are run in float32, then quantized to int with the same
  uniform scale and dumped as ``inputs_<i>_data.txt``. The attention
  mask is converted to a per-token additive softmax mask (0 for valid
  tokens, ~ -1e4 for padding) at scale ``--scale`` and dumped as
  ``inputs_<i>_mask.txt``.

File layout produced (mirrors ``dataset/quantize/<task>/weights_txt/``):
    <out_dir>/weights_txt/
        bert.encoder.layer.{L}.attention.self.{q,k,v}.weight.txt   (12*768 lines x 64 cols)
        bert.encoder.layer.{L}.attention.self.{q,k,v}.bias.txt     (12*64 lines x 1 col)
        bert.encoder.layer.{L}.attention.output.dense.weight.txt   (768 x 768)
        bert.encoder.layer.{L}.attention.output.dense.bias.txt     (768 x 1)
        bert.encoder.layer.{L}.attention.output.LayerNorm.{weight,bias}.txt (768 x 1)
        bert.encoder.layer.{L}.intermediate.dense.weight.txt       (768 x 3072)
        bert.encoder.layer.{L}.intermediate.dense.bias.txt         (3072 x 1)
        bert.encoder.layer.{L}.output.dense.weight.txt             (3072 x 768)
        bert.encoder.layer.{L}.output.dense.bias.txt               (768 x 1)
        bert.encoder.layer.{L}.output.LayerNorm.{weight,bias}.txt  (768 x 1)
        bert.pooler.dense.weight.txt                               (768 x 768)
        bert.pooler.dense.bias.txt                                 (768 x 1)
        classifier.weight.txt                                      (768 x num_class)
        classifier.bias.txt                                        (num_class x 1)
        x_scale.txt, w_scale.txt, b_scale.txt                      (4 x num_layers)
        labels.txt                                                 (num_sample x 1)
        inputs_<i>_data.txt                                        (128 x 768)
        inputs_<i>_mask.txt                                        (128 x 1)

Usage:
    python scripts/hf_to_blb.py \\
        --model textattack/bert-base-uncased-MRPC \\
        --task mrpc \\
        --out_dir dataset/quantize/mrpc \\
        --num_samples 1 \\
        --texts "sentence A" "sentence B"

Or use the GLUE validation set automatically (requires ``datasets``):
    python scripts/hf_to_blb.py \\
        --model textattack/bert-base-uncased-MRPC \\
        --task mrpc \\
        --out_dir dataset/quantize/mrpc \\
        --num_samples 4 \\
        --use_glue_validation
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Iterable, List, Tuple

import numpy as np
import torch

# ---------------------------------------------------------------------------
# 1.  Quantization helpers
# ---------------------------------------------------------------------------


def quantize(tensor: torch.Tensor | np.ndarray, scale: int) -> np.ndarray:
    """Convert float -> int64 fixed point at 2**scale.

    Uses round-half-to-even via numpy.rint to avoid introducing systematic
    bias for centered-around-zero tensors (typical for trained weights).
    """
    if isinstance(tensor, torch.Tensor):
        arr = tensor.detach().cpu().to(torch.float64).numpy()
    else:
        arr = np.asarray(tensor, dtype=np.float64)
    return np.rint(arr * (1 << scale)).astype(np.int64)


def savetxt_int(path: Path, arr: np.ndarray) -> None:
    """Save 2-D int64 array as comma-separated csv, one matrix row per line."""
    arr = np.atleast_2d(arr)
    np.savetxt(path, arr, delimiter=",", fmt="%d")


def savetxt_int_per_line(path: Path, arr: np.ndarray) -> None:
    """Save a 1-D int array as one number per line (what read_bias expects)."""
    arr = np.asarray(arr).reshape(-1)
    np.savetxt(path, arr, delimiter=",", fmt="%d")


# ---------------------------------------------------------------------------
# 2.  Per-linear protocol scale tables
# ---------------------------------------------------------------------------

# Order:
#   row 0 = linear 1 (Q/K/V)
#   row 1 = linear 2 (attention.output.dense)
#   row 2 = linear 3 (intermediate.dense)
#   row 3 = linear 4 (output.dense)
# These are exactly the defaults of ``bert.py::automatic_scale(original=True)``.
_LEGACY_X = np.array([[5] * 12, [6] * 12, [5] * 12, [4] * 12], dtype=np.int64)
_LEGACY_W = np.array([[6] * 12, [6] * 12, [6] * 12, [5] * 12], dtype=np.int64)
_LEGACY_B = np.array([[11] * 12, [12] * 12, [11] * 12, [9] * 12], dtype=np.int64)
# bert.py also overrides layers 9, 10 for the 4th linear:
_LEGACY_X[3, 9] = 4
_LEGACY_W[3, 9] = 4
_LEGACY_B[3, 9] = 8
_LEGACY_X[3, 10] = 4
_LEGACY_W[3, 10] = 4
_LEGACY_B[3, 10] = 8


def make_scale_tables(num_layers: int, uniform: int | None,
                      use_protocol: bool) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    if use_protocol:
        if num_layers != 12:
            raise ValueError(
                "--protocol_scales currently only supports 12 layers; "
                f"got num_layers={num_layers}")
        return _LEGACY_X.copy(), _LEGACY_W.copy(), _LEGACY_B.copy()
    if uniform is None:
        uniform = 12
    x_scale = np.full((4, num_layers), uniform, dtype=np.int64)
    w_scale = np.full((4, num_layers), uniform, dtype=np.int64)
    b_scale = np.full((4, num_layers), uniform, dtype=np.int64)
    return x_scale, w_scale, b_scale


# ---------------------------------------------------------------------------
# 3.  Main exporter
# ---------------------------------------------------------------------------


def export_layer(state_dict: dict, layer_idx: int, hidden: int, n_heads: int,
                 head_dim: int, inter: int,
                 weight_scales: List[int], bias_scales: List[int],
                 ln_scale: int, out_root: Path) -> None:
    """Dump the txt files for a single transformer layer.

    ``weight_scales`` / ``bias_scales`` are length-4 lists corresponding to
    the four linear sub-layers (Q/K/V grouped, attention.output, intermediate,
    output), so the per-linear protocol scale of bert.py can be honored.
    """
    L = layer_idx
    prefix = f"bert.encoder.layer.{L}"
    out = out_root

    # ------------------------------------------------------------------
    # Q / K / V (3 separate tensors, but read_qkv_weights reads each file
    # as (num_heads, hidden, head_dim)).
    # ------------------------------------------------------------------
    for name in ("query", "key", "value"):
        # HF stores nn.Linear weight as (out=hidden, in=hidden); to get the
        # protocol-friendly (num_heads, hidden, head_dim) we first take the
        # transpose to (in=hidden, out=hidden), then reshape and permute.
        W = state_dict[f"{prefix}.attention.self.{name}.weight"]  # (hidden, hidden)
        b = state_dict[f"{prefix}.attention.self.{name}.bias"]    # (hidden,)
        W_in_out = W.t().contiguous()                              # (hidden, hidden)
        W_blb = W_in_out.view(hidden, n_heads, head_dim).permute(1, 0, 2).contiguous()
        b_blb = b.view(n_heads, head_dim)
        Wq_int = quantize(W_blb, weight_scales[0])  # (n_heads, hidden, head_dim)
        bq_int = quantize(b_blb, bias_scales[0])    # (n_heads, head_dim)
        # File layout: (n_heads*hidden) lines x head_dim cols  &  flat 1-per-line bias.
        savetxt_int(out / f"{prefix}.attention.self.{name}.weight.txt",
                    Wq_int.reshape(n_heads * hidden, head_dim))
        savetxt_int_per_line(out / f"{prefix}.attention.self.{name}.bias.txt",
                             bq_int.reshape(-1))

    # ------------------------------------------------------------------
    # Attention output dense ((hidden, hidden), 2nd linear).
    # ------------------------------------------------------------------
    Wo = state_dict[f"{prefix}.attention.output.dense.weight"].t()  # (in, out)
    bo = state_dict[f"{prefix}.attention.output.dense.bias"]
    savetxt_int(out / f"{prefix}.attention.output.dense.weight.txt",
                quantize(Wo, weight_scales[1]))
    savetxt_int_per_line(out / f"{prefix}.attention.output.dense.bias.txt",
                         quantize(bo, bias_scales[1]))

    # LayerNorm after attention.
    Wln1 = state_dict[f"{prefix}.attention.output.LayerNorm.weight"]
    bln1 = state_dict[f"{prefix}.attention.output.LayerNorm.bias"]
    savetxt_int_per_line(out / f"{prefix}.attention.output.LayerNorm.weight.txt",
                         quantize(Wln1, ln_scale))
    savetxt_int_per_line(out / f"{prefix}.attention.output.LayerNorm.bias.txt",
                         quantize(bln1, ln_scale))

    # ------------------------------------------------------------------
    # Intermediate dense (hidden -> 4*hidden, 3rd linear).
    # ------------------------------------------------------------------
    Wi = state_dict[f"{prefix}.intermediate.dense.weight"].t()  # (hidden, inter)
    bi = state_dict[f"{prefix}.intermediate.dense.bias"]
    assert Wi.shape == (hidden, inter), \
        f"unexpected intermediate shape: {tuple(Wi.shape)} vs ({hidden}, {inter})"
    savetxt_int(out / f"{prefix}.intermediate.dense.weight.txt",
                quantize(Wi, weight_scales[2]))
    savetxt_int_per_line(out / f"{prefix}.intermediate.dense.bias.txt",
                         quantize(bi, bias_scales[2]))

    # ------------------------------------------------------------------
    # Output dense (4*hidden -> hidden, 4th linear).
    # ------------------------------------------------------------------
    Wo2 = state_dict[f"{prefix}.output.dense.weight"].t()  # (inter, hidden)
    bo2 = state_dict[f"{prefix}.output.dense.bias"]
    assert Wo2.shape == (inter, hidden)
    savetxt_int(out / f"{prefix}.output.dense.weight.txt",
                quantize(Wo2, weight_scales[3]))
    savetxt_int_per_line(out / f"{prefix}.output.dense.bias.txt",
                         quantize(bo2, bias_scales[3]))

    # LayerNorm after the FFN.
    Wln2 = state_dict[f"{prefix}.output.LayerNorm.weight"]
    bln2 = state_dict[f"{prefix}.output.LayerNorm.bias"]
    savetxt_int_per_line(out / f"{prefix}.output.LayerNorm.weight.txt",
                         quantize(Wln2, ln_scale))
    savetxt_int_per_line(out / f"{prefix}.output.LayerNorm.bias.txt",
                         quantize(bln2, ln_scale))


def export_pool_classifier(state_dict: dict, num_class: int,
                           weight_scale: int, bias_scale: int,
                           out_root: Path) -> None:
    """Export pooler + classifier weights."""
    Wp = state_dict["bert.pooler.dense.weight"].t()  # (768, 768)
    bp = state_dict["bert.pooler.dense.bias"]
    savetxt_int(out_root / "bert.pooler.dense.weight.txt",
                quantize(Wp, weight_scale))
    savetxt_int_per_line(out_root / "bert.pooler.dense.bias.txt",
                         quantize(bp, bias_scale))

    # HuggingFace classification head's weight is (num_class, hidden); the
    # protocol expects (hidden, num_class).
    Wc = state_dict["classifier.weight"].t()  # (768, num_class)
    bc = state_dict["classifier.bias"]
    assert Wc.shape[1] == num_class, (Wc.shape, num_class)
    savetxt_int(out_root / "classifier.weight.txt",
                quantize(Wc, weight_scale))
    savetxt_int_per_line(out_root / "classifier.bias.txt",
                         quantize(bc, bias_scale))


# ---------------------------------------------------------------------------
# 4.  Input sample export
# ---------------------------------------------------------------------------


def encode_text_pair(model, tokenizer, text_a: str, text_b: str | None,
                     max_length: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    """Run HF tokenizer + BertEmbeddings, return (H1, attn_mask).

    ``H1`` is the post-embedding-LayerNorm hidden state, shape
    ``(max_length, hidden)`` in float32. ``attn_mask`` is a length
    ``max_length`` int tensor with 1 for real tokens, 0 for padding.
    """
    enc = tokenizer(
        text_a, text_b,
        padding="max_length", max_length=max_length,
        truncation=True, return_tensors="pt",
    ).to(device)
    embeddings = model.bert.embeddings(
        input_ids=enc.input_ids,
        token_type_ids=enc.token_type_ids,
    )
    return embeddings[0].detach(), enc.attention_mask[0].detach()


def export_input_sample(idx: int, H1: torch.Tensor, attn_mask: torch.Tensor,
                        scale: int, mask_value: int,
                        out_root: Path) -> None:
    """Dump inputs_<i>_data.txt and inputs_<i>_mask.txt at fixed-point scale."""
    H1_int = quantize(H1, scale)  # (L, hidden)
    savetxt_int(out_root / f"inputs_{idx}_data.txt", H1_int)
    # bert.py's softmax adds (input_mask * 2**12) to the QK^T scores; non-pad
    # positions should add 0, padded positions should add a large negative.
    am = attn_mask.cpu().numpy().astype(np.int64)
    mask = np.where(am == 0, mask_value, 0).astype(np.int64)
    savetxt_int_per_line(out_root / f"inputs_{idx}_mask.txt", mask)


# ---------------------------------------------------------------------------
# 5.  CLI
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", type=str,
                   default="textattack/bert-base-uncased-MRPC",
                   help="HuggingFace model id or local checkpoint dir.")
    p.add_argument("--out_dir", type=str, default="dataset/quantize/mrpc",
                   help="Output root. Files go to <out_dir>/weights_txt/.")
    p.add_argument("--task", type=str, default="mrpc",
                   help="GLUE task name (used only with --use_glue_validation).")
    p.add_argument("--num_class", type=int, default=2)
    p.add_argument("--max_length", type=int, default=128,
                   help="Sequence length (must equal INPUT_DIM in linear_ckks.h, default 128).")
    p.add_argument("--scale", type=int, default=12,
                   help="Uniform fixed-point scale (bits) used for everything when "
                        "--protocol_scales is NOT set.")
    p.add_argument("--ln_scale", type=int, default=12,
                   help="Fixed-point scale for LayerNorm gamma/beta (default 12).")
    p.add_argument("--mask_value", type=int, default=-(10 ** 4),
                   help="Additive softmax mask value applied to padded tokens "
                        "BEFORE the *2^scale rescale.")
    p.add_argument("--protocol_scales", action="store_true",
                   help="Use bert.py's per-linear x_scale/w_scale/b_scale tables "
                        "instead of a single uniform scale (recommended for BFV).")
    p.add_argument("--num_samples", type=int, default=1,
                   help="How many input samples to export.")
    p.add_argument("--texts", nargs="+", default=None,
                   help="One or more text pairs. Provide 2*N tokens (sentence_a, "
                        "sentence_b, ...) for N pairs (MRPC). For single-sentence "
                        "tasks just provide N tokens.")
    p.add_argument("--use_glue_validation", action="store_true",
                   help="Pull --num_samples examples from HF datasets glue/<task> "
                        "validation split instead of using --texts.")
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--dtype", type=str, default="float32",
                   choices=["float32", "float64"])
    return p.parse_args()


def collect_texts(args, expected_num_inputs_per_sample: int) -> List[Tuple[str, str | None]]:
    """Resolve the (text_a, text_b) tuples to encode."""
    if args.use_glue_validation:
        try:
            from datasets import load_dataset
        except ImportError as e:
            raise RuntimeError("--use_glue_validation needs `pip install datasets`") from e
        ds = load_dataset("glue", args.task, split="validation")
        keys = ds.column_names
        if "sentence1" in keys and "sentence2" in keys:
            picked = [(ex["sentence1"], ex["sentence2"]) for ex in ds.select(range(args.num_samples))]
        elif "sentence" in keys:
            picked = [(ex["sentence"], None) for ex in ds.select(range(args.num_samples))]
        elif "premise" in keys and "hypothesis" in keys:
            picked = [(ex["premise"], ex["hypothesis"]) for ex in ds.select(range(args.num_samples))]
        else:
            raise ValueError(f"Unrecognized GLUE schema: {keys}")
        labels = [int(ex["label"]) for ex in ds.select(range(args.num_samples))]
        return picked, labels

    if args.texts is None:
        # Provide a sensible default for MRPC so smoke testing works out of the box.
        defaults = {
            "mrpc": [
                ("The quick brown fox jumped over the lazy dog.",
                 "A swift fox jumped over a lazy dog."),
                ("Apple stock rose 5% today.",
                 "Microsoft stock dropped 2% yesterday."),
            ],
        }.get(args.task, [("Hello world.", "Hello there.")])
        picked = defaults[: args.num_samples]
        if len(picked) < args.num_samples:
            picked += [picked[-1]] * (args.num_samples - len(picked))
        labels = [0] * args.num_samples
        return picked, labels

    if expected_num_inputs_per_sample == 2:
        if len(args.texts) % 2 != 0:
            raise ValueError("--texts must contain pairs for sentence-pair tasks.")
        picked = [(args.texts[2 * i], args.texts[2 * i + 1])
                  for i in range(len(args.texts) // 2)]
    else:
        picked = [(t, None) for t in args.texts]
    if len(picked) < args.num_samples:
        raise ValueError(f"Got {len(picked)} texts but need {args.num_samples}.")
    picked = picked[: args.num_samples]
    labels = [0] * args.num_samples
    return picked, labels


def main() -> None:
    args = parse_args()
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)

    out_dir = Path(args.out_dir)
    weights_dir = out_dir / "weights_txt"
    weights_dir.mkdir(parents=True, exist_ok=True)

    # ---- Load HF model & tokenizer ----
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    print(f"Loading model {args.model} ...")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSequenceClassification.from_pretrained(args.model)
    model.eval()
    if args.dtype == "float64":
        model = model.to(torch.float64)
    model = model.to(device)

    cfg = model.config
    hidden = cfg.hidden_size
    n_heads = cfg.num_attention_heads
    head_dim = hidden // n_heads
    n_layers = cfg.num_hidden_layers
    inter = cfg.intermediate_size
    num_class = getattr(cfg, "num_labels", args.num_class)
    print(f"  hidden={hidden}, heads={n_heads}, head_dim={head_dim}, "
          f"layers={n_layers}, inter={inter}, num_class={num_class}")
    if hidden != 768 or head_dim != 64 or inter != 3072 or n_layers != 12:
        print("  WARNING: the C++ side currently hardcodes 12 layers / hidden=768 / "
              "head_dim=64 / inter=3072. You'll need Phase 2's bert_utils.cpp "
              "rework to use this exporter end-to-end.")

    sd = model.state_dict()

    # ---- Scale tables ----
    x_scale, w_scale, b_scale = make_scale_tables(
        n_layers, uniform=args.scale, use_protocol=args.protocol_scales)
    np.savetxt(weights_dir / "x_scale.txt", x_scale, delimiter=",", fmt="%d")
    np.savetxt(weights_dir / "w_scale.txt", w_scale, delimiter=",", fmt="%d")
    np.savetxt(weights_dir / "b_scale.txt", b_scale, delimiter=",", fmt="%d")
    print(f"  scale tables ({'protocol' if args.protocol_scales else 'uniform'}) written")

    # ---- Per-layer weights ----
    for L in range(n_layers):
        # Pull this layer's per-linear weight/bias scales from the table; this
        # makes uniform vs protocol modes seamless.
        ws = [int(w_scale[i, L]) for i in range(4)]
        bs = [int(b_scale[i, L]) for i in range(4)]
        export_layer(sd, L, hidden, n_heads, head_dim, inter,
                     weight_scales=ws, bias_scales=bs,
                     ln_scale=args.ln_scale,
                     out_root=weights_dir)
    print(f"  {n_layers} encoder layers written")

    # ---- Pooler + classifier ----
    # bert.py uses the same scale (12) for pooler/classifier. We follow that
    # convention to stay compatible with bert.cpp's pool_classify / Bert.run.
    export_pool_classifier(sd, num_class,
                           weight_scale=args.scale,
                           bias_scale=args.scale,
                           out_root=weights_dir)
    print("  pooler + classifier written")

    # ---- Input samples ----
    expected_inputs_per_sample = 2 if (
        "sentence2" in tokenizer.model_input_names or args.task == "mrpc") else 1
    picked, labels = collect_texts(args, expected_inputs_per_sample)
    assert len(picked) == args.num_samples
    print(f"  encoding {len(picked)} input sample(s) ...")

    for i, (a, b) in enumerate(picked):
        H1, am = encode_text_pair(model, tokenizer, a, b, args.max_length, device)
        export_input_sample(i, H1, am, scale=args.scale,
                            mask_value=args.mask_value, out_root=weights_dir)
    np.savetxt(weights_dir / "labels.txt",
               np.asarray(labels, dtype=np.int64), delimiter=",", fmt="%d")
    print(f"  {args.num_samples} sample(s) written, labels.txt produced")

    # ---- Manifest (for downstream tools / debugging) ----
    manifest = {
        "model": args.model,
        "task": args.task,
        "num_samples": args.num_samples,
        "max_length": args.max_length,
        "hidden": hidden,
        "num_heads": n_heads,
        "head_dim": head_dim,
        "num_layers": n_layers,
        "inter": inter,
        "num_class": num_class,
        "scale": args.scale,
        "ln_scale": args.ln_scale,
        "protocol_scales": bool(args.protocol_scales),
    }
    import json
    with open(weights_dir / "manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"\nDone. Files written to {weights_dir.resolve()}")


if __name__ == "__main__":
    main()
