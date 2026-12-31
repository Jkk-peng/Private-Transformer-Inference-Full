"""Plaintext (PyTorch) BERT inference, used as ground truth for the BLB
``bolt_bert_large`` / ``ckks_bert_large_main`` binaries.

There are two modes:

1.  ``--mode hf`` (default).
    Re-tokenize ``--texts`` with the HuggingFace tokenizer of ``--model`` and
    run the full HF model in float32. Prints final logits, probabilities,
    and predicted class. This is the reference "what should the protocol
    output be" answer.

2.  ``--mode from_h1``.
    Read ``inputs_<i>_data.txt`` and ``inputs_<i>_mask.txt`` produced by
    ``hf_to_blb.py`` (post-embedding LayerNorm output, fixed-point at
    scale ``2**args.scale``), dequantize, and run the encoder, pooler,
    classifier on top. Use this when you want to compare the C++ output
    directly to a python-side equivalent that started from the very same
    H1 tensor.

Optional: ``--fake_quantize`` rounds intermediate activations to int after
each linear, mimicking the protocol's fixed-point semantics. Useful for
isolating "quantization-induced" mismatches vs "protocol-induced" ones.

Examples:
    python scripts/run_plain_bert.py \\
        --model textattack/bert-base-uncased-MRPC \\
        --texts "Apple stock rose 5% today." "Microsoft stock dropped 2% yesterday."

    python scripts/run_plain_bert.py \\
        --model textattack/bert-base-uncased-MRPC \\
        --mode from_h1 \\
        --weights_dir dataset/quantize/mrpc/weights_txt \\
        --sample_id 0
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import List

import numpy as np
import torch


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def fake_quantize_round(x: torch.Tensor, scale_bits: int) -> torch.Tensor:
    """Round to int and back, simulating fixed-point precision loss."""
    s = float(1 << scale_bits)
    return torch.round(x * s) / s


def load_int_matrix(path: str) -> np.ndarray:
    """Load a comma-separated int csv matrix."""
    return np.loadtxt(path, delimiter=",", dtype=np.int64)


def dequantize(arr: np.ndarray, scale_bits: int) -> torch.Tensor:
    return torch.from_numpy(arr.astype(np.float64) / (1 << scale_bits)).to(torch.float32)


def softmax_attention_mask(attn_mask: torch.Tensor) -> torch.Tensor:
    """Convert (B, L) {0,1} mask into the additive (B, 1, 1, L) -inf-on-pad
    tensor that HF's BertEncoder expects.
    """
    extended = attn_mask[:, None, None, :].to(torch.float32)
    return (1.0 - extended) * torch.finfo(torch.float32).min


# ---------------------------------------------------------------------------
# Mode 1: standard HF inference
# ---------------------------------------------------------------------------


def run_mode_hf(args) -> None:
    from transformers import AutoTokenizer, AutoModelForSequenceClassification

    print(f"Loading {args.model} ...")
    tok = AutoTokenizer.from_pretrained(args.model)
    mdl = AutoModelForSequenceClassification.from_pretrained(args.model)
    mdl.eval()

    if args.texts is None:
        # MRPC default just so the script always has something to do.
        pairs = [("Apple stock rose 5% today.",
                  "Microsoft stock dropped 2% yesterday.")]
    else:
        if len(args.texts) % 2 == 0:
            pairs = [(args.texts[2 * i], args.texts[2 * i + 1])
                     for i in range(len(args.texts) // 2)]
        else:
            pairs = [(t, None) for t in args.texts]

    for i, (a, b) in enumerate(pairs):
        enc = tok(a, b, padding="max_length", max_length=args.max_length,
                  truncation=True, return_tensors="pt")
        with torch.no_grad():
            out = mdl(**enc)
        logits = out.logits[0]
        probs = torch.softmax(logits, dim=-1)
        pred = int(torch.argmax(logits).item())
        print(f"\n=== sample {i} ===")
        print(f"  text_a   : {a!r}")
        if b is not None:
            print(f"  text_b   : {b!r}")
        print(f"  logits   : {logits.tolist()}")
        print(f"  probs    : {[round(p, 6) for p in probs.tolist()]}")
        print(f"  predicted: {pred}")


# ---------------------------------------------------------------------------
# Mode 2: encoder-only, starting from the H1 saved by hf_to_blb.py
# ---------------------------------------------------------------------------


def run_mode_from_h1(args) -> None:
    from transformers import AutoModelForSequenceClassification

    weights_dir = Path(args.weights_dir)
    if not weights_dir.exists():
        raise SystemExit(f"weights_dir not found: {weights_dir}")

    # ---- Pull the scale that was used by the exporter ----
    scale = args.scale
    manifest_path = weights_dir / "manifest.json"
    if manifest_path.exists():
        with open(manifest_path) as f:
            manifest = json.load(f)
        scale = int(manifest.get("scale", scale))
        print(f"  found manifest, using scale={scale}")
    else:
        print(f"  no manifest.json; assuming scale={scale}")

    print(f"Loading model {args.model} ...")
    mdl = AutoModelForSequenceClassification.from_pretrained(args.model)
    mdl.eval()

    sample_id = args.sample_id
    h1_path = weights_dir / f"inputs_{sample_id}_data.txt"
    mask_path = weights_dir / f"inputs_{sample_id}_mask.txt"
    if not h1_path.exists() or not mask_path.exists():
        raise SystemExit(
            f"Missing input files: {h1_path} / {mask_path}. Did you run "
            "scripts/hf_to_blb.py first?")

    h1_int = load_int_matrix(str(h1_path))           # (L, hidden)
    mask_int = load_int_matrix(str(mask_path)).reshape(-1)  # (L,)

    H1 = dequantize(h1_int, scale)[None, ...]        # (1, L, hidden)
    # The mask file produced by hf_to_blb.py uses 0 for valid tokens and
    # the configured ``--mask_value`` for padded tokens. The comparison vs
    # zero gives us back the {0, 1}-valued attention mask that HF wants.
    am_bool = torch.from_numpy(mask_int == 0).to(torch.long)[None, ...]  # (1, L)

    # ---- Run encoder + pooler + classifier ----
    extended_attn_mask = softmax_attention_mask(am_bool)
    with torch.no_grad():
        # The HF encoder accepts the post-embedding hidden state directly.
        encoder_out = mdl.bert.encoder(
            hidden_states=H1,
            attention_mask=extended_attn_mask,
        )
        seq_out = encoder_out[0]                   # (1, L, hidden)
        pooled = mdl.bert.pooler(seq_out)          # (1, hidden)
        if hasattr(mdl, "dropout"):
            pooled = mdl.dropout(pooled)
        logits = mdl.classifier(pooled)[0]         # (num_class,)

    probs = torch.softmax(logits, dim=-1)
    pred = int(torch.argmax(logits).item())
    print("\n=== from_h1 inference ===")
    print(f"  sample id  : {sample_id}")
    print(f"  hidden, L  : {H1.shape[2]}, {H1.shape[1]}")
    print(f"  scale      : 2^{scale}")
    print(f"  logits     : {logits.tolist()}")
    print(f"  probs      : {[round(p, 6) for p in probs.tolist()]}")
    print(f"  predicted  : {pred}")

    if args.fake_quantize:
        # Re-run with rounded intermediates after every nn.Linear-like op.
        # This is a coarse but useful approximation of the protocol's
        # cumulative quantization error before we look at the C++ output.
        print("\n=== from_h1 inference, fake_quantize on ===")
        with torch.no_grad():
            x = fake_quantize_round(H1, scale)
            for layer in mdl.bert.encoder.layer:
                # Q/K/V
                x = fake_quantize_round(x, scale)
                attn_out = layer.attention(
                    hidden_states=x,
                    attention_mask=extended_attn_mask,
                )[0]
                attn_out = fake_quantize_round(attn_out, scale)
                inter = layer.intermediate(attn_out)
                inter = fake_quantize_round(inter, scale)
                x = layer.output(inter, attn_out)
                x = fake_quantize_round(x, scale)
            pooled = mdl.bert.pooler(x)
            pooled = fake_quantize_round(pooled, scale)
            logits = mdl.classifier(pooled)[0]
        probs = torch.softmax(logits, dim=-1)
        pred = int(torch.argmax(logits).item())
        print(f"  logits     : {logits.tolist()}")
        print(f"  probs      : {[round(p, 6) for p in probs.tolist()]}")
        print(f"  predicted  : {pred}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mode", choices=["hf", "from_h1"], default="hf")
    p.add_argument("--model", type=str,
                   default="textattack/bert-base-uncased-MRPC")
    p.add_argument("--max_length", type=int, default=128)
    p.add_argument("--texts", nargs="+", default=None)
    p.add_argument("--weights_dir", type=str,
                   default="dataset/quantize/mrpc/weights_txt")
    p.add_argument("--sample_id", type=int, default=0)
    p.add_argument("--scale", type=int, default=12)
    p.add_argument("--fake_quantize", action="store_true",
                   help="In from_h1 mode, additionally run a fake-quantized "
                        "trace to estimate cumulative fixed-point error.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.mode == "hf":
        run_mode_hf(args)
    else:
        run_mode_from_h1(args)


if __name__ == "__main__":
    main()
