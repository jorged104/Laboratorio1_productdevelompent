from __future__ import annotations
from pathlib import Path
import json
import math
import sys
import warnings
import sys
import io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
import pandas as pd
import yaml
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
import joblib

warnings.filterwarnings("ignore")


def load_params(root: Path) -> dict:
    params_path = root / "params.yml"
    if not params_path.exists():
        raise FileNotFoundError(f"No se encontró params.yaml en: {params_path}")
    with open(params_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def build_model(model_cfg: dict):
    """Construye un estimador de sklearn a partir de model_cfg={'type':..., 'params':{...}}."""
    typ = (model_cfg or {}).get("type", "LinearRegression")
    p = (model_cfg or {}).get("params", {}) or {}

    registry = {
        "LinearRegression": LinearRegression,
        "RandomForestRegressor": RandomForestRegressor,
        "GradientBoostingRegressor": GradientBoostingRegressor,
    }
    if typ not in registry:
        raise ValueError(
            f"Modelo no soportado: {typ}. Usa uno de: {list(registry.keys())}"
        )
    return registry[typ](**p)


def compute_metrics(y_true, y_pred) -> dict:
    r2 = r2_score(y_true, y_pred)
    rmse = math.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    return {"r2": float(r2), "rmse": float(rmse), "mae": float(mae)}


def main():

    ROOT = Path(__file__).resolve().parents[1]


    params = load_params(ROOT)
    target_col = params.get("target", "MedHouseVal")

    data_path = ROOT / "data" / "processed.csv"


    df = pd.read_csv(data_path)

    if target_col not in df.columns:
        raise ValueError(
            f"Columna target '{target_col}' no está en el dataset. "
            f"Columnas disponibles: {list(df.columns)}"
        )

    X = df.drop(columns=[target_col])
    y = df[target_col]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=params.get("split", {}).get("test_size", 0.2), random_state=params.get("split", {}).get("random_state", 42)
    )

    models_cfg = params.get("models", {}) or {
        "linear": {"type": "LinearRegression"},
        "random_forest": {"type": "RandomForestRegressor", "params": {"n_estimators": 200, "max_depth": 8, "n_jobs": -1, "random_state": 42}},
        "gradient_boosting": {"type": "GradientBoostingRegressor", "params": {"n_estimators": 150, "learning_rate": 0.1, "max_depth": 3, "random_state": 42}},
    }

    results = {}
    trained_models = {}

    for name, cfg in models_cfg.items():
        model = build_model(cfg)
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        metrics = compute_metrics(y_test, preds)
        results[name] = metrics
        trained_models[name] = model
        print(f"[{name}] R2={metrics['r2']:.4f}  RMSE={metrics['rmse']:.4f}  MAE={metrics['mae']:.4f}")

    best_name = max(results.keys(), key=lambda k: results[k]["r2"])
    best_model = trained_models[best_name]

    models_dir = ROOT / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    best_model_path = models_dir / "best_model.pkl"
    joblib.dump(best_model, best_model_path)

    metrics_path = ROOT / "metrics.json"
    payload = {
        "best_model": best_name,
        "metrics": results,
        "target": target_col,
        "n_features": int(X.shape[1]),
        "n_train": int(X_train.shape[0]),
        "n_test": int(X_test.shape[0]),
        "model_path": str(best_model_path.relative_to(ROOT)),
    }
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    print(f"\nModelo ganador: {best_name}")
    print(f"Métricas guardadas en: {metrics_path}")
    print(f"Modelo serializado en: {best_model_path}")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"[ERROR train.py] {e}", file=sys.stderr)
        sys.exit(1)
