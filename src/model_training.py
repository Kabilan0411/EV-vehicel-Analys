"""ML model definitions, training, clipping and persistence for EV demand."""
from __future__ import annotations

import time
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import RANDOM_STATE, get_logger
from src.feature_engineering import FEATURE_COLS, TARGET

log = get_logger(__name__)

_OHE_COLS = ["state_code", "region_code", "vehicle_category_code", "vehicle_type_code"]
_NUM_COLS = [c for c in FEATURE_COLS if c not in _OHE_COLS and c not in ("series_id_code", "vehicle_class_code")]
TREE_MODELS = {"Random Forest", "XGBoost", "LightGBM"}
BASELINES = ("Naive (last year)", "Moving Average (6m)")


def get_models(random_state: int = RANDOM_STATE, fast: bool = False) -> dict:
    """Return the four learned models."""
    from lightgbm import LGBMRegressor
    from xgboost import XGBRegressor

    n_est = 60 if fast else 350
    linear = Pipeline([
        ("prep", ColumnTransformer([
            ("cat", OneHotEncoder(handle_unknown="ignore"), _OHE_COLS),
            ("num", StandardScaler(), _NUM_COLS),
        ])),
        ("reg", LinearRegression()),
    ])
    return {
        "Linear Regression": linear,
        "Random Forest": RandomForestRegressor(
            n_estimators=40 if fast else 150, max_depth=12 if fast else 16,
            min_samples_leaf=5, max_features=0.7, n_jobs=-1, random_state=random_state,
        ),
        "XGBoost": XGBRegressor(
            n_estimators=n_est, learning_rate=0.05, max_depth=6, subsample=0.85,
            colsample_bytree=0.85, min_child_weight=5, tree_method="hist",
            n_jobs=-1, random_state=random_state,
        ),
        "LightGBM": LGBMRegressor(
            n_estimators=n_est, learning_rate=0.05, num_leaves=31, subsample=0.85,
            subsample_freq=1, colsample_bytree=0.85, min_child_samples=20,
            n_jobs=-1, random_state=random_state, verbose=-1,
        ),
    }


def train_models(train: pd.DataFrame, models: dict | None = None,
                 random_state: int = RANDOM_STATE) -> tuple[dict, dict]:
    """Fit all learned models on ``train``."""
    if train.empty:
        raise ValueError("Training frame is empty")
    models = models or get_models(random_state)
    X, y = train[FEATURE_COLS], train[TARGET].astype(float)
    fitted, secs = {}, {}
    for name, model in models.items():
        t0 = time.time()
        model.fit(X, y)
        fitted[name] = model
        secs[name] = round(time.time() - t0, 2)
        log.info("Trained %-18s in %5.2fs", name, secs[name])
    return fitted, secs


def predict_clipped(model, X: pd.DataFrame) -> np.ndarray:
    """Predict and clip at 0 (EV unit sales cannot be negative)."""
    return np.clip(np.asarray(model.predict(X[FEATURE_COLS])), 0, None)


def save_bundle(path: Path, model, model_name: str, encoders: dict, trained_through_m: int,
                trained_through_date, extra: dict | None = None) -> Path:
    bundle = {
        "model": model,
        "model_name": model_name,
        "feature_cols": list(FEATURE_COLS),
        "encoders": encoders,
        "trained_through_m": int(trained_through_m),
        "trained_through_date": str(trained_through_date),
        "created_at": datetime.now().isoformat(timespec="seconds"),
    }
    bundle.update(extra or {})
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, path, compress=3)
    return path


def load_bundle(path: Path) -> dict:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Model file not found: {path}. Run the pipeline first.")
    return joblib.load(path)
