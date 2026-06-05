from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.data import generate_sample_data
from src.model import save_model, train_and_evaluate


def main() -> None:
    data_path = Path("data/customer_churn.csv")
    if data_path.exists():
        df = pd.read_csv(data_path)
        source = data_path
    else:
        df = generate_sample_data()
        source = "generated sample data"

    pipeline, metrics = train_and_evaluate(df, model_name="Random Forest")
    model_path = save_model(pipeline)

    print(f"Data source: {source}")
    print(f"Model saved to: {model_path}")
    print(f"Accuracy: {metrics['accuracy']:.3f}")
    print(f"Precision: {metrics['precision']:.3f}")
    print(f"Recall: {metrics['recall']:.3f}")
    print(f"F1 score: {metrics['f1']:.3f}")
    print(f"ROC AUC: {metrics['roc_auc']:.3f}")


if __name__ == "__main__":
    main()

