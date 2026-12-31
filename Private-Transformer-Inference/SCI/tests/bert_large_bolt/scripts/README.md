# SCI/tests/bert_large_bolt/scripts/

Tooling for adapting plaintext HuggingFace BERT checkpoints to the BLB
(`bolt_bert_large` / `ckks_bert_large_main`) inference framework in
`SCI/tests/bert_large_bolt`.

## Files

| File | Purpose |
|---|---|
| `hf_to_blb.py` | Convert a HuggingFace classification BERT (e.g. `textattack/bert-base-uncased-MRPC`) plus a few example sentences into the `weights_txt/` layout that the C++ binaries expect. |
| `test_hf_to_blb_format.py` | Format-parity self-test. Builds a tiny synthetic state dict, runs the exporter, then re-reads the produced txt files using a faithful Python re-implementation of the four C++ `read_*` functions in `bert_utils.cpp`. Asserts every value round-trips exactly. |
| `run_plain_bert.py` | Plaintext PyTorch ground-truth runner. Use `--mode hf` to compare against the canonical HuggingFace prediction or `--mode from_h1` to start from the same `inputs_<i>_data.txt` that the C++ side reads. |

The scripts use `Path(__file__).resolve().parent` for cross-script imports,
so this directory can be moved without breaking them. All `--out_dir` /
`--weights_dir` arguments are however resolved relative to the **current
working directory**; absolute paths or running from the repo root keep
things predictable.

## Phase 1 quick start (run from repo root `CKKS-MPC-main/`)

```bash
# 0. The provided venv has torch+numpy. transformers/datasets need installing
#    once for the HF-loading scripts (test_hf_to_blb_format.py works without).
PY=./mpc_venv/bin/python
SCRIPTS=SCI/tests/bert_large_bolt/scripts

# 1. Format-parity test (no network, no transformers required, <1s).
$PY $SCRIPTS/test_hf_to_blb_format.py

# 2. Install HF dependencies into the venv (one-off).
$PY -m pip install transformers datasets

# 3. Export the MRPC HF checkpoint and 4 GLUE-MRPC validation samples to
#    dataset/quantize/mrpc/weights_txt/ . Add --protocol_scales for BFV
#    plain_modulus safety (5/6/11 per-linear scale tables matching bert.py).
$PY $SCRIPTS/hf_to_blb.py \
    --model textattack/bert-base-uncased-MRPC \
    --task mrpc \
    --num_samples 4 \
    --out_dir dataset/quantize/mrpc \
    --use_glue_validation

# 4. Plaintext ground truth (HF standard forward).
$PY $SCRIPTS/run_plain_bert.py \
    --mode hf \
    --model textattack/bert-base-uncased-MRPC

# 5. Plaintext ground truth starting from the same inputs_<i>_data.txt
#    that the C++ binaries will load. Use this for direct comparison.
$PY $SCRIPTS/run_plain_bert.py \
    --mode from_h1 \
    --model textattack/bert-base-uncased-MRPC \
    --weights_dir dataset/quantize/mrpc/weights_txt \
    --sample_id 0

# 6. Run the BFV (BOLT) two-party binary. Note the SCI ArgMapping syntax:
#    name=value, no leading dashes. ``path`` is the PARENT of weights_txt/.
#    Run the two roles in two shells (or background one of them).
cd SCI/tests/bert_large_bolt
../../build/bin/bolt_bert_large r=1 path="$(pwd)/../../../dataset/quantize/mrpc" &
../../build/bin/bolt_bert_large r=2 path="$(pwd)/../../../dataset/quantize/mrpc"
```

Default behaviour matches the user's request "no per-linear calibrated
quantization, keep the plaintext weights" by using a single uniform
fixed-point scale of `2^12` for **all** weights, biases, LayerNorm
parameters, and input embeddings. The 4×L `x_scale.txt` / `w_scale.txt` /
`b_scale.txt` tables that `bert.cpp` loads as protocol parameters are
written as the same uniform value.

> **BFV plain-modulus warning.** The current `Linear::Linear()` constructor
> sets `he_8192`'s plain modulus to `536_903_681` (~2^29) and
> `he_8192_tiny`'s to `557_057` (~2^19). Running the BFV path with uniform
> scale = 12 will overflow these moduli during QK^T accumulation. Use
> `--protocol_scales` to fall back to `bert.py::automatic_scale(original=True)`'s
> 5/6/11/etc. tables, which were calibrated to fit BFV. CKKS does not
> have this constraint.

## Output layout

`<out_dir>/weights_txt/` will contain (per the conventions of
`bert_utils.cpp::load_model`):

```
bert.encoder.layer.{0..L-1}.attention.self.{query,key,value}.weight.txt   # 12*768 lines x 64 cols
bert.encoder.layer.{0..L-1}.attention.self.{query,key,value}.bias.txt     # 768 lines x 1
bert.encoder.layer.{0..L-1}.attention.output.dense.{weight,bias}.txt
bert.encoder.layer.{0..L-1}.attention.output.LayerNorm.{weight,bias}.txt
bert.encoder.layer.{0..L-1}.intermediate.dense.{weight,bias}.txt          # 768 x 3072 / 3072 x 1
bert.encoder.layer.{0..L-1}.output.dense.{weight,bias}.txt                # 3072 x 768 / 768 x 1
bert.encoder.layer.{0..L-1}.output.LayerNorm.{weight,bias}.txt
bert.pooler.dense.{weight,bias}.txt                                       # 768 x 768 / 768 x 1
classifier.{weight,bias}.txt                                              # 768 x num_class / num_class x 1
x_scale.txt, w_scale.txt, b_scale.txt                                     # 4 x num_layers
labels.txt                                                                # num_sample x 1
inputs_<i>_data.txt                                                       # 128 x 768
inputs_<i>_mask.txt                                                       # 128 x 1
manifest.json                                                             # bookkeeping
```

The C++ side currently hardcodes BERT-base dimensions (`COMMON_DIM=768`,
`INTER_DIM=3072`, `n_heads=12`, `head_dim=64`, `num_layers=12`,
`INPUT_DIM=128`); using this exporter on a model with different
dimensions (e.g. BERT-large) requires the Phase 2 work
(`bert_utils.cpp` parameterization) before the binaries can consume it.
