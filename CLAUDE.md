# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

openpi is Physical Intelligence's open-source repository for vision-language-action (VLA) models for robotics. It contains:
- **π₀ (Pi0)**: Flow-based VLA model
- **π₀-FAST**: Autoregressive VLA with FAST action tokenizer
- **π₀.₅ (Pi0.5)**: Upgraded version with knowledge insulation for better generalization

The codebase provides pre-trained base models for fine-tuning and inference on robot platforms like ALOHA, DROID, and LIBERO.

## Common Commands

### Installation
```bash
git clone --recurse-submodules git@github.com:Physical-Intelligence/openpi.git
GIT_LFS_SKIP_SMUDGE=1 uv sync
GIT_LFS_SKIP_SMUDGE=1 uv pip install -e .

# For DROID dataset support (includes TensorFlow):
uv sync --group rlds
```

### Linting and Formatting
```bash
ruff check .              # Check for lint errors
ruff check . --fix        # Fix auto-fixable issues
ruff format .             # Format code
pre-commit run --all-files  # Run all pre-commit hooks (uv-lock, ruff, ruff-format)
```

### Testing
```bash
uv run pytest --strict-markers -m "not manual"  # Run all tests except manual
uv run pytest src/openpi/models/pi0_test.py     # Run specific test file
uv run pytest -k "test_name"                    # Run tests matching pattern
```
- Tests auto-detect GPU availability; `JAX_PLATFORMS=cpu` is set automatically when no GPU is found (see `conftest.py`)
- Test files are co-located with source code (`*_test.py` naming), not in a separate `tests/` directory
- The `debug` config is a small test config useful for quick local validation

### Training (JAX)
```bash
# Compute normalization stats first (required before training)
uv run scripts/compute_norm_stats.py --config-name <config_name>

# Single GPU training
XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 uv run scripts/train.py <config_name> --exp-name=<name> --overwrite

# Multi-GPU FSDP training
uv run scripts/train.py <config_name> --fsdp-devices=4 --exp-name=<name>
```

### Training (PyTorch)
```bash
# Requires transformers patches first:
cp -r ./src/openpi/models_pytorch/transformers_replace/* .venv/lib/python3.11/site-packages/transformers/

# Single GPU
uv run scripts/train_pytorch.py <config_name> --exp_name <name>

# Multi-GPU DDP
uv run torchrun --standalone --nnodes=1 --nproc_per_node=<gpus> scripts/train_pytorch.py <config_name> --exp_name <name>
```

### Serving and Inference
```bash
# Start policy server
uv run scripts/serve_policy.py --env=[DROID | ALOHA | LIBERO]

# Or with specific checkpoint
uv run scripts/serve_policy.py policy:checkpoint --policy.config=<config> --policy.dir=<checkpoint_path>
```

### Converting JAX to PyTorch
```bash
uv run examples/convert_jax_model_to_pytorch.py \
    --checkpoint_dir /path/to/jax/checkpoint \
    --config_name <config_name> \
    --output_path /path/to/pytorch/output
```

## Architecture

### Source Code Structure
- `src/openpi/models/`: Core JAX model implementations (pi0.py, pi0_fast.py, gemma.py, siglip.py)
- `src/openpi/models_pytorch/`: PyTorch model implementations
- `src/openpi/policies/`: Policy wrappers for inference (aloha_policy.py, droid_policy.py, libero_policy.py)
- `src/openpi/training/`: Training pipeline (config.py is the master configuration file)
- `src/openpi/serving/`: WebSocket policy server for remote inference
- `src/openpi/shared/`: Shared utilities (download.py, normalize.py, image_tools.py)
- `src/openpi/transforms.py`: Data transformation pipeline

### Key Configuration
All training configs are defined in `src/openpi/training/config.py`. Available configs include:
- `pi0_libero`, `pi0_fast_libero`, `pi05_libero`
- `pi0_aloha_sim`, `pi0_aloha_real`
- `pi0_droid`, `pi0_fast_droid`, `pi05_droid`
- `debug` (small test config)

### Client Package
`packages/openpi-client/` is a separate workspace package with minimal dependencies (Python 3.7+, no JAX/PyTorch) for robot-side inference via WebSocket.

### Data Pipeline
- Uses LeRobot datasets (HuggingFace format)
- 3-stage transform pipeline composed via `transforms.Group` (inputs + outputs):
  1. **Repack transforms**: Adapt dataset-specific formats to a common format
  2. **Data transforms**: Robot/task-specific processing (deltas, space adaptation) — defined in `policies/<robot>_policy.py`
  3. **Model transforms**: Image resizing, prompt tokenization, action padding
- Normalization (z-score or quantile-based, see `shared/normalize.py`) is computed per-dataset and stored in checkpoint assets

### Model Architecture Pattern
Vision (SigLIP + ViT) → Language Model (Gemma) → Action Expert → Action Tokens

## Key Patterns

### Dual Backend (JAX / PyTorch)
Both backends expose the same `BasePolicy.infer()` API. PyTorch requires patching the transformers library before use (see README). PyTorch does not yet support: π₀-FAST, mixed precision training, FSDP, LoRA, or EMA.

### Policy Interface
All policies inherit from `openpi_client.base_policy.BasePolicy` and implement the `infer()` method.

### Config-Driven Training
Training is fully config-driven. To add a new dataset/robot:
1. Define input/output transforms in `policies/<robot>_policy.py`
2. Add data config in `training/config.py`
3. Create a `TrainConfig` with appropriate weight loader

### Environment Variables
- `GIT_LFS_SKIP_SMUDGE=1`: Skip Git LFS when syncing (required for LeRobot)
- `OPENPI_DATA_HOME`: Custom cache directory (default: `~/.cache/openpi`)
- `XLA_PYTHON_CLIENT_MEM_FRACTION=0.9`: Allow JAX to use 90% GPU memory
- `MUJOCO_GL`: Rendering backend for LIBERO (egl/glx)

## Code Style
- Python 3.11 required
- Line length: 120 characters
- Uses ruff for linting and formatting (excludes `docker/`, `third_party/`, `src/openpi/models_pytorch/transformers_replace/*`)
- Force single-line imports
- Type checking with jaxtyping and beartype
- Test files use `*_test.py` naming pattern, co-located with source
