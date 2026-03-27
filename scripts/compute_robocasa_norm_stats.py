"""Compute normalization statistics for robocasa datasets directly from parquet files.

Skips video decoding entirely — only reads state and action columns from parquet,
which is orders of magnitude faster than the general compute_norm_stats.py.

Applies the same reordering as RobocasaInputs to match the pi0-aligned layout.

Usage:
    uv run scripts/compute_robocasa_norm_stats.py
    uv run scripts/compute_robocasa_norm_stats.py --dataset-dirs /path/to/dataset1 /path/to/dataset2
"""

import pathlib

import numpy as np
import polars as pl
import tqdm
import tyro

import openpi.shared.normalize as normalize
import openpi.training.config as _config

# Same reorder indices as robocasa_policy.py
_ACTION_REORDER = [5, 6, 7, 8, 9, 10, 11, 0, 1, 2, 3, 4]
_STATE_REORDER = [7, 8, 9, 10, 11, 12, 13, 0, 1, 2, 3, 4, 5, 6, 14, 15]


def compute_stats_from_parquet(
    dataset_dirs: list[str],
    output_dir: str,
) -> None:
    state_stats = normalize.RunningStats()
    action_stats = normalize.RunningStats()

    for dataset_dir in dataset_dirs:
        parquet_dir = pathlib.Path(dataset_dir) / "data"
        parquet_files = sorted(parquet_dir.rglob("*.parquet"))
        print(f"Reading {len(parquet_files)} parquet files from {dataset_dir}")

        for pf in tqdm.tqdm(parquet_files, desc=pathlib.Path(dataset_dir).parent.parent.name):
            df = pl.read_parquet(pf)

            if "observation.state" in df.columns:
                state = np.stack(df["observation.state"].to_list()).astype(np.float64)
                state = state[:, _STATE_REORDER]
                state_stats.update(state)

            if "action" in df.columns:
                action = np.stack(df["action"].to_list()).astype(np.float64)
                action = action[:, _ACTION_REORDER]
                action_stats.update(action)

    norm_stats = {
        "state": state_stats.get_statistics(),
        "actions": action_stats.get_statistics(),
    }

    # Fix degenerate dims with identity normalization (q01=-1, q99=1).
    # After reorder, action layout is:
    #   [ee_pos(3), ee_rot(3), gripper(1), base_motion(4), control_mode(1)]
    # Dims 6 (gripper), 7-10 (base_motion), 11 (control_mode) are degenerate.
    identity_action_dims = [6, 7, 8, 9, 10, 11]
    for dim in identity_action_dims:
        norm_stats["actions"].q01[dim] = -1.0
        norm_stats["actions"].q99[dim] = 1.0
        norm_stats["actions"].mean[dim] = 0.0
        norm_stats["actions"].std[dim] = 1.0

    # Fix degenerate state dims.
    # After reorder, state layout is:
    #   [ee_pos_rel(3), ee_rot_rel(4), base_pos(3), base_rot(4), gripper(2)]
    # Check for near-constant dims and fix them.
    for dim in range(norm_stats["state"].q01.shape[0]):
        q_range = abs(norm_stats["state"].q99[dim] - norm_stats["state"].q01[dim])
        if q_range < 0.01:
            print(f"  Fixing state dim {dim}: q_range={q_range:.6f}, mean={norm_stats['state'].mean[dim]:.4f}")
            norm_stats["state"].q01[dim] = norm_stats["state"].mean[dim] - 1.0
            norm_stats["state"].q99[dim] = norm_stats["state"].mean[dim] + 1.0
            norm_stats["state"].std[dim] = 1.0

    output_path = pathlib.Path(output_dir)
    print(f"\nWriting stats to: {output_path}")
    normalize.save(output_path, norm_stats)

    for key in ["state", "actions"]:
        s = norm_stats[key]
        print(f"\n{key} ({s.mean.shape[0]}D):")
        print(f"  mean: {np.array2string(s.mean, precision=4, suppress_small=True)}")
        print(f"  std:  {np.array2string(s.std, precision=4, suppress_small=True)}")
        print(f"  q01:  {np.array2string(s.q01, precision=4, suppress_small=True)}")
        print(f"  q99:  {np.array2string(s.q99, precision=4, suppress_small=True)}")


def main(
    config_name: str = "pi05_robocasa",
    dataset_dirs: list[str] | None = None,
):
    config = _config.get_config(config_name)
    data_config = config.data.create(config.assets_dirs, config.model)

    if dataset_dirs is None:
        dataset_dirs = list(data_config.repo_ids)
        if not dataset_dirs:
            raise ValueError("No dataset dirs provided and config has no repo_ids")

    output_dir = str(config.assets_dirs / (data_config.asset_id or data_config.repo_id))
    compute_stats_from_parquet(dataset_dirs, output_dir)


if __name__ == "__main__":
    tyro.cli(main)
