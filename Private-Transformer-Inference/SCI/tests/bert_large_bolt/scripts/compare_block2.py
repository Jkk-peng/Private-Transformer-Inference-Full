"""Compare the C++ block 2 verification log to the python ground truth.

Reads:
  - dataset/quantize/mrpc_uniform/ref/block2_L<L>_S<S>.npz
      (produced by scripts/dump_block2_ref.py)
  - block2_bob.log
      (produced by run_block2_verify.sh, contains per-ct decoded slot
       statistics from BLB_VERIFY_BLOCK2=1)

Per-ct in the log (12 QK^T + 6 V), tries to find the python tensor (per
head, possibly transposed / per-row / per-col / averaged) that BEST
matches in (abs-max, mean, std) and the first 16 slot values.

Usage:
    python scripts/compare_block2.py \
        --ref dataset/quantize/mrpc_uniform/ref/block2_L0_S0.npz \
        --log block2_bob.log
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np


CT_LINE_RE = re.compile(
    r"\[VERIFY-BLOCK2 BOB\] L(?P<layer>\d+) (?P<tag>\S+)\s*\[ct(?P<idx>\d+) "
    r"local=(?P<local>\d+)\] abs-max=(?P<absmx>[-+0-9.eE]+) "
    r"mean=(?P<mean>[-+0-9.eE]+) std=(?P<std>[-+0-9.eE]+) "
    r"slots\[0\.\.15\]=(?P<slots>.+)$"
)


def parse_log(path: Path) -> list[dict]:
    out = []
    for line in path.read_text().splitlines():
        m = CT_LINE_RE.match(line.strip())
        if not m:
            continue
        slots = [float(x) for x in m.group("slots").split(",")[:16]]
        out.append({
            "layer": int(m.group("layer")),
            "tag":  m.group("tag").strip(),
            "idx":  int(m.group("idx")),
            "local": int(m.group("local")),
            "abs":  float(m.group("absmx")),
            "mean": float(m.group("mean")),
            "std":  float(m.group("std")),
            "slots16": np.array(slots, dtype=np.float64),
        })
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ref", required=True)
    p.add_argument("--log", required=True)
    args = p.parse_args()

    ref = np.load(args.ref)
    Q = ref["Q"]; K = ref["K"]; V = ref["V"]
    QK_raw = ref["QK_raw"]; QK_scaled = ref["QK_scaled"]
    log = parse_log(Path(args.log))
    print(f"Parsed {len(log)} ct entries from log")
    if not log:
        return

    print()
    print("=" * 110)
    print(f"{'ct':<6}{'tag':<6}{'C++ abs-max':>12}{'C++ mean':>14}{'C++ std':>12}"
          f"  | best python match (per-head abs-max-ratio,std-ratio)")
    print("=" * 110)
    for e in log:
        cpp_abs = e["abs"]; cpp_std = e["std"]; cpp_mean = e["mean"]
        if e["tag"].startswith("QK"):
            best = []
            for h in range(QK_raw.shape[0]):
                ref_abs = float(np.abs(QK_raw[h]).max())
                ref_std = float(QK_raw[h].std())
                ref_mean = float(QK_raw[h].mean())
                best.append((h, cpp_abs / max(ref_abs, 1e-30),
                             cpp_std / max(ref_std, 1e-30),
                             cpp_mean - ref_mean / max(ref_abs, 1e-30)))
            best.sort(key=lambda x: abs(np.log(max(x[2], 1e-30))))
            top = best[0]
            print(f"ct{e['idx']:<4}{e['tag']:<6}"
                  f"{cpp_abs:>12.5g}{cpp_mean:>14.5g}{cpp_std:>12.5g}"
                  f"  | best head={top[0]:>2d} "
                  f"abs-ratio={top[1]:>9.4g} std-ratio={top[2]:>9.4g}")
        else:
            best = []
            for h in range(V.shape[0]):
                ref_abs = float(np.abs(V[h]).max())
                ref_std = float(V[h].std())
                best.append((h, cpp_abs / max(ref_abs, 1e-30),
                             cpp_std / max(ref_std, 1e-30)))
            best.sort(key=lambda x: abs(np.log(max(x[2], 1e-30))))
            top = best[0]
            print(f"ct{e['idx']:<4}{e['tag']:<6}"
                  f"{cpp_abs:>12.5g}{cpp_mean:>14.5g}{cpp_std:>12.5g}"
                  f"  | best head={top[0]:>2d} "
                  f"abs-ratio={top[1]:>9.4g} std-ratio={top[2]:>9.4g}")

    # Sanity: aggregate stats across all C++ cts.
    qk_abs = np.array([e["abs"] for e in log if e["tag"].startswith("QK")])
    qk_std = np.array([e["std"] for e in log if e["tag"].startswith("QK")])
    qk_mean = np.array([e["mean"] for e in log if e["tag"].startswith("QK")])
    v_abs = np.array([e["abs"] for e in log if not e["tag"].startswith("QK")])
    v_std = np.array([e["std"] for e in log if not e["tag"].startswith("QK")])

    py_qk_abs = np.array([np.abs(QK_raw[h]).max() for h in range(QK_raw.shape[0])])
    py_qk_std = np.array([QK_raw[h].std() for h in range(QK_raw.shape[0])])
    py_v_abs  = np.array([np.abs(V[h]).max() for h in range(V.shape[0])])
    py_v_std  = np.array([V[h].std() for h in range(V.shape[0])])

    print()
    print("=" * 110)
    print(f"AGGREGATE: 12 QK^T cts: C++ abs-max mean={qk_abs.mean():.4g} (std={qk_abs.std():.3g}); "
          f"py per-head abs-max range [{py_qk_abs.min():.3g}, {py_qk_abs.max():.3g}], mean={py_qk_abs.mean():.4g}")
    print(f"               C++ std mean={qk_std.mean():.4g} (std={qk_std.std():.3g}); "
          f"py per-head std range [{py_qk_std.min():.3g}, {py_qk_std.max():.3g}], mean={py_qk_std.mean():.4g}")
    print(f"               C++ mean of means={qk_mean.mean():.4g}; "
          f"py per-head mean range [{QK_raw.mean(axis=(1,2)).min():.3g}, {QK_raw.mean(axis=(1,2)).max():.3g}]")
    print(f"               => abs-max ratio C++/py ~ {qk_abs.mean()/py_qk_abs.mean():.5g}")
    print(f"               => std     ratio C++/py ~ {qk_std.mean()/py_qk_std.mean():.5g}")
    print()
    print(f"AGGREGATE:  6 V cts:    C++ abs-max mean={v_abs.mean():.4g} (std={v_abs.std():.3g}); "
          f"py per-head abs-max range [{py_v_abs.min():.3g}, {py_v_abs.max():.3g}], mean={py_v_abs.mean():.4g}")
    print(f"                 C++ std mean={v_std.mean():.4g}; "
          f"py per-head std range [{py_v_std.min():.3g}, {py_v_std.max():.3g}], mean={py_v_std.mean():.4g}")
    print(f"                 => abs-max ratio C++/py ~ {v_abs.mean()/py_v_abs.mean():.5g}")
    print(f"                 => std     ratio C++/py ~ {v_std.mean()/py_v_std.mean():.5g}")


if __name__ == "__main__":
    main()
