# Private Transformer Inference (Hybrid CKKS + MPC) — Full Research Repository

Unified source repository consolidating the private Transformer inference framework ("Breaking the Layer Barrier: Remodeling Private Transformer Inference with Hybrid CKKS and MPC") and its optimization/analysis modules.

## Repository Structure

- `Private-Transformer-Inference/`: Core C++/CUDA hybrid CKKS + 2PC/MPC private Transformer inference engine (`SCI`, `EzPC`, `Athos`, `Porthos`, `Aramis`, `FSS`, `SIRNN`, `sytorch`, `OnnxBridge`, `bert.py`, CMake & Docker build scripts).
- `Reinforcement-For-Robustness/`: Reinforcement learning and comparator search suite for automated polynomial degree and precision configuration search.
- `Rescale_optimizer/`: Automated CKKS rescale chain & modulus-schedule optimizer (`rescale_optimizer/`, `configs/`, `replan_configs/`, `scripts/`).
- `EzPC_DLDB/`: Legacy EzPC / DLDB private inference baseline codebase (`SCI`, `bert_dldb`, `gpt2`, etc.).
- `ckks_noise_measure/`: CKKS encoding/rescaling noise measurement and calibration benchmarks (`CKKS_noise/`, `CKKS_noise_seal/`).

> Large build directories, virtual environments (`mpc_venv`), model checkpoints/weights, datasets, and multi-hundred-MB trace/CSV dumps are excluded to keep this repository lightweight and reproducible.
