from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from datasets import load_dataset
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"
DATASET_NAME = "gvlassis/california_housing"
TARGET_COLUMN = "MedHouseVal"
FEATURE_COLUMNS = [
    "MedInc",
    "HouseAge",
    "AveRooms",
    "AveBedrms",
    "Population",
    "AveOccup",
    "Latitude",
    "Longitude",
]


def load_split():
    dataset = load_dataset(DATASET_NAME)
    train_df = dataset["train"].to_pandas()
    test_df = dataset["test"].to_pandas()

    train_df = train_df[FEATURE_COLUMNS + [TARGET_COLUMN]].dropna()
    test_df = test_df[FEATURE_COLUMNS + [TARGET_COLUMN]].dropna()

    return (
        train_df[FEATURE_COLUMNS],
        test_df[FEATURE_COLUMNS],
        train_df[TARGET_COLUMN],
        test_df[TARGET_COLUMN],
    )


def regression_metrics(y_true, y_pred):
    mse = mean_squared_error(y_true, y_pred)
    return {
        "MAE": mean_absolute_error(y_true, y_pred),
        "MSE": mse,
        "RMSE": np.sqrt(mse),
        "R2": r2_score(y_true, y_pred),
    }


def save_metrics(metrics):
    lines = ["Multivariate Linear Regression Metrics"]
    lines.extend(f"{name}: {value:.4f}" for name, value in metrics.items())
    (OUTPUT_DIR / "metrics.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def save_prediction_plot(y_true, y_pred):
    plt.figure(figsize=(7, 6))
    plt.scatter(y_true, y_pred, alpha=0.35, edgecolors="none")
    low = min(y_true.min(), y_pred.min())
    high = max(y_true.max(), y_pred.max())
    plt.plot([low, high], [low, high], color="#c0392b", linewidth=2)
    plt.xlabel("Actual median house value")
    plt.ylabel("Predicted median house value")
    plt.title("Actual vs Predicted Values")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "predicted_vs_actual.png", dpi=160)
    plt.close()


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    x_train, x_test, y_train, y_test = load_split()

    model = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("regressor", LinearRegression()),
        ]
    )
    model.fit(x_train, y_train)
    predictions = model.predict(x_test)

    metrics = regression_metrics(y_test, predictions)
    save_metrics(metrics)
    save_prediction_plot(y_test, predictions)

    print("نتایج رگرسیون چندمتغیره:")
    for name, value in metrics.items():
        print(f"{name}: {value:.4f}")
    print(f"خروجی‌ها در این مسیر ذخیره شدند: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
