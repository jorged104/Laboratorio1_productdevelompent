from __future__ import annotations
import json
from pathlib import Path
import sys
import pandas as pd
import sys
import io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
def main():
    ROOT = Path(__file__).resolve().parents[1]
    metrics_path = ROOT / "metrics.json"

    if not metrics_path.exists():
        print(f"[ERROR] No se encontró el archivo de métricas: {metrics_path}", file=sys.stderr)
        sys.exit(1)

    # Cargar métricas
    with open(metrics_path, "r", encoding="utf-8") as f:
        metrics = json.load(f)

    best_model = metrics.get("best_model", "Desconocido")
    results = metrics.get("metrics", {})
    target = metrics.get("target", "N/A")
    n_features = metrics.get("n_features", 0)
    n_train = metrics.get("n_train", 0)
    n_test = metrics.get("n_test", 0)

    print("\nRESULTADOS DEL EXPERIMENTO")
    print("---------------------------")
    print(f"Modelo ganador: {best_model}")
    print(f"Variable objetivo: {target}")
    print(f"Características: {n_features} | Train: {n_train} | Test: {n_test}\n")

    if results:
        df = pd.DataFrame(results).T
        ordered_cols = [c for c in ["r2", "rmse", "mae"] if c in df.columns]
        if ordered_cols:
            df = df[ordered_cols]
        print("Métricas por modelo:")
        with pd.option_context("display.max_columns", None, "display.width", 120):
            try:
                print(df.applymap(lambda x: f"{x:.4f}" if isinstance(x, (int, float)) else x).to_string())
            except Exception:
                print(df.to_string())
    else:
        print("No se encontraron métricas en el archivo JSON.")

    print("\nEvaluación completada correctamente.")

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"[ERROR evaluate.py] {e}", file=sys.stderr)
        sys.exit(1)
