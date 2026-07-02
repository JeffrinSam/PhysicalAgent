#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Model definitions and utilities for robot state regression.
"""

from pathlib import Path
from typing import Tuple, Dict, Any, Optional
import json

import numpy as np
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.multioutput import MultiOutputRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
import joblib


def create_pipeline(model_type: str = "hgbr", random_state: int = 42) -> Pipeline:
    """
    Build Pipeline with a model.
    
    Args:
        model_type: "hgbr" (default), "rf", or "etr"
        random_state: Random state for reproducibility
        
    Returns:
        sklearn Pipeline with imputer and model
    """
    if model_type == "rf":
        estimator = RandomForestRegressor(
            n_estimators=1200,
            max_depth=None,
            min_samples_split=2,
            min_samples_leaf=1,
            max_features="sqrt",
            n_jobs=-1,
            random_state=random_state,
        )
    elif model_type == "etr":
        estimator = ExtraTreesRegressor(
            n_estimators=1400,
            max_depth=None,
            min_samples_split=2,
            min_samples_leaf=1,
            max_features="sqrt",
            bootstrap=False,
            n_jobs=-1,
            random_state=random_state,
        )
    else:
        estimator = MultiOutputRegressor(
            HistGradientBoostingRegressor(
                learning_rate=0.05,
                max_iter=1500,
                max_leaf_nodes=63,
                min_samples_leaf=20,
                l2_regularization=1e-3,
                max_bins=255,
                early_stopping=True,
                validation_fraction=0.10,
                random_state=random_state,
            ),
            n_jobs=-1,
        )

    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", estimator),
    ])


def denormalize_state(normalized_state: np.ndarray, norm_stats: Optional[Dict]) -> np.ndarray:
    """
    Reverse per-joint scaling using normalization_stats={'scale_factors': {i: s}}.

    A missing or empty scale_factors dict is treated as identity (no-op), which
    is the case for models trained by this repo's training.train.
    """
    if not norm_stats:
        return normalized_state
    scale_factors = norm_stats.get("scale_factors", {}) or {}
    if not scale_factors:
        return normalized_state
    out = np.asarray(normalized_state, dtype=float).copy()
    for i in range(out.shape[0]):
        # keys may be int or str depending on how the model was serialized
        factor = scale_factors.get(i, scale_factors.get(str(i), 1.0))
        if factor and factor != 1.0:
            out[i] = out[i] * factor
    return out


class ModelManager:
    """
    Manages robot state prediction models.

    Loads two artifact formats transparently:
      * a bare sklearn ``Pipeline`` (UR3 / this repo's simplest output), or
      * a dict ``{'pipeline', 'normalization_stats', 'robot_type', ...}``
        (G1 pretrained models and this repo's unified artifact).
    """

    def __init__(self, model_path: str, robot_type: Optional[str] = None):
        """
        Args:
            model_path: Path to trained model file (.joblib).
            robot_type: Optional override; otherwise taken from the artifact.
        """
        self.model_path = Path(model_path)
        self.robot_type = robot_type
        self.normalization_stats: Optional[Dict] = None
        self._pipeline = None
        self._load_model()

    def _load_model(self) -> None:
        """Load the trained model, handling both artifact formats."""
        if not self.model_path.exists():
            raise FileNotFoundError(f"Model not found: {self.model_path}")
        obj = joblib.load(self.model_path)
        if isinstance(obj, dict) and "pipeline" in obj:
            self._pipeline = obj["pipeline"]
            self.normalization_stats = obj.get("normalization_stats")
            if self.robot_type is None:
                self.robot_type = str(obj.get("robot_type", "")).lower() or None
        else:
            self._pipeline = obj

    @property
    def pipeline(self) -> Pipeline:
        """Get the loaded pipeline."""
        return self._pipeline

    def predict(self, features: np.ndarray) -> np.ndarray:
        """
        Predict robot state from a single feature vector.

        Args:
            features: Feature vector of shape (F,), (1, F), or (N, F).

        Returns:
            Predicted (and denormalized) state vector for the first row.
        """
        feats = np.asarray(features, dtype=float).reshape(1, -1)
        pred = self._pipeline.predict(feats)[0]
        return denormalize_state(pred, self.normalization_stats)
    
    def evaluate(self, X_test: np.ndarray, y_test: np.ndarray) -> Dict[str, float]:
        """Evaluate model on test data."""
        y_pred = self._pipeline.predict(X_test)
        mse = mean_squared_error(y_test, y_pred, multioutput='raw_values')
        mae = mean_absolute_error(y_test, y_pred, multioutput='raw_values')
        r2 = r2_score(y_test, y_pred, multioutput='raw_values')
        
        return {
            "mean_mae": float(np.mean(mae)),
            "mean_mse": float(np.mean(mse)),
            "mean_r2": float(np.mean(r2)),
            "mae_per_joint": mae.tolist(),
            "mse_per_joint": mse.tolist(),
            "r2_per_joint": r2.tolist(),
        }