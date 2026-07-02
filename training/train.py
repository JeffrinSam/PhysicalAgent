#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Train the ML layer that maps skeleton features -> robot joint state.

Pipeline:
    skeleton_pixels -> feature extraction -> SimpleImputer(median) -> Regressor

The trained artifact is saved as a unified dict so both robots load through the
same code path (ml.model.ModelManager):

    {
      "pipeline": sklearn Pipeline,
      "robot_type": "ur3" | "g1",
      "state_dimension": 14 | 16,
      "model_type": "hgbr" | "rf" | "etr",
      "normalization_stats": {"scale_factors": {}},   # identity (no-op)
    }

Examples:
    python -m training.train --data_dir ../ICRA2025/new_yolo_data \
        --robot_type ur3 --augment --out models/ur3.joblib
    python -m training.train --data_dir ../bakup/yoloposefinal11x/dataset_g1 \
        --robot_type g1 --out models/g1.joblib
"""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

from ml.robot_profiles import get_profile
from ml.model import create_pipeline
from training.data_loader import load_episodes


def train(
    data_dir: str,
    robot_type: str = "ur3",
    model_type: str = "hgbr",
    out: str = "models/model.joblib",
    test_size: float = 0.10,
    seed: int = 42,
    augment: bool = False,
) -> dict:
    """Train a regressor and save the unified artifact. Returns metrics dict."""
    profile = get_profile(robot_type)

    print(f"Loading dataset (robot={robot_type}, augment={augment})...")
    X, y = load_episodes(data_dir, robot_type=robot_type, augment=augment, seed=seed)

    print("Splitting train/test...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=seed, shuffle=True
    )

    print(f"Training pipeline (model={model_type})...")
    pipe = create_pipeline(model_type=model_type, random_state=seed)
    pipe.fit(X_train, y_train)

    print("Evaluating on test set...")
    y_pred = pipe.predict(X_test)
    mae = mean_absolute_error(y_test, y_pred, multioutput="raw_values")
    mse = mean_squared_error(y_test, y_pred, multioutput="raw_values")
    r2 = r2_score(y_test, y_pred, multioutput="raw_values")

    for name, val in zip(profile.joint_names, mae):
        print(f"  MAE {name:<20}: {val:.4f}")
    print(f"Mean MAE: {np.mean(mae):.4f}")
    print(f"Mean MSE: {np.mean(mse):.4f}")
    print(f"Mean R2 : {np.mean(r2):.4f}")

    artifact = {
        "pipeline": pipe,
        "robot_type": robot_type,
        "state_dimension": profile.state_dim,
        "model_type": model_type,
        "normalization_stats": {"scale_factors": {}},
    }

    out_path = Path(out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, out_path)
    print(f"Model saved to: {out_path}")

    return {
        "mean_mae": float(np.mean(mae)),
        "mean_mse": float(np.mean(mse)),
        "mean_r2": float(np.mean(r2)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train skeleton -> joint state model")
    parser.add_argument("--data_dir", required=True, help="Directory of episodes")
    parser.add_argument("--robot_type", default="ur3", choices=["ur3", "g1"])
    parser.add_argument("--model", dest="model_type", default="hgbr",
                        choices=["hgbr", "rf", "etr"])
    parser.add_argument("--out", default="models/model.joblib")
    parser.add_argument("--test_size", type=float, default=0.10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--augment", action="store_true",
                        help="Add NaN-corrupted variants of each frame")
    args = parser.parse_args()

    train(
        data_dir=args.data_dir,
        robot_type=args.robot_type,
        model_type=args.model_type,
        out=args.out,
        test_size=args.test_size,
        seed=args.seed,
        augment=args.augment,
    )


if __name__ == "__main__":
    main()
