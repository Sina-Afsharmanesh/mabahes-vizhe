from pathlib import Path
from warnings import filterwarnings

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from datasets import load_dataset
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler


filterwarnings("ignore", category=ConvergenceWarning)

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

MODEL_CONFIGS = {
    "underfit": {
        "hidden_layer_sizes": (4,),
        "alpha": 0.10,
        "learning_rate_init": 0.0008,
        "epochs": 15,
    },
    "good_fit": {
        "hidden_layer_sizes": (24, 12),
        "alpha": 0.01,
        "learning_rate_init": 0.001,
        "epochs": 45,
    },
    "overfit": {
        "hidden_layer_sizes": (80, 40),
        "alpha": 0.000001,
        "learning_rate_init": 0.002,
        "epochs": 70,
    },
}


def load_splits():
    dataset = load_dataset(DATASET_NAME)
    train_df = dataset["train"].to_pandas().sample(
        n=5000,
        random_state=42,
    )
    validation_df = dataset["validation"].to_pandas()
    test_df = dataset["test"].to_pandas()

    train_df = train_df[FEATURE_COLUMNS + [TARGET_COLUMN]].dropna()
    validation_df = validation_df[FEATURE_COLUMNS + [TARGET_COLUMN]].dropna()
    test_df = test_df[FEATURE_COLUMNS + [TARGET_COLUMN]].dropna()

    return (
        train_df[FEATURE_COLUMNS],
        validation_df[FEATURE_COLUMNS],
        test_df[FEATURE_COLUMNS],
        train_df[TARGET_COLUMN],
        validation_df[TARGET_COLUMN],
        test_df[TARGET_COLUMN],
    )


def build_model(config):
    return MLPRegressor(
        hidden_layer_sizes=config["hidden_layer_sizes"],
        activation="relu",
        solver="adam",
        alpha=config["alpha"],
        learning_rate_init=config["learning_rate_init"],
        max_iter=1,
        random_state=42,
        shuffle=True,
        warm_start=True,
    )


def train_model(name, config, x_train, y_train, x_validation, y_validation):
    model = build_model(config)
    history = {"train_loss": [], "validation_loss": []}

    for _ in range(config["epochs"]):
        model.fit(x_train, y_train)
        train_predictions = model.predict(x_train)
        validation_predictions = model.predict(x_validation)
        history["train_loss"].append(mean_squared_error(y_train, train_predictions))
        history["validation_loss"].append(
            mean_squared_error(y_validation, validation_predictions)
        )

    print(
        f"{name}: final train MSE={history['train_loss'][-1]:.4f}, "
        f"validation MSE={history['validation_loss'][-1]:.4f}"
    )
    return model, history


def evaluate_model(name, model, x_test, y_test):
    predictions = model.predict(x_test)
    mse = mean_squared_error(y_test, predictions)
    return [
        f"Model: {name}",
        f"MAE: {mean_absolute_error(y_test, predictions):.4f}",
        f"MSE: {mse:.4f}",
        f"RMSE: {np.sqrt(mse):.4f}",
        f"R2: {r2_score(y_test, predictions):.4f}",
        "",
    ]


def save_loss_plot(histories):
    figure, axes = plt.subplots(1, 3, figsize=(15, 4), sharey=True)
    for axis, (name, history) in zip(axes, histories.items()):
        epochs = range(1, len(history["train_loss"]) + 1)
        axis.plot(epochs, history["train_loss"], label="Train loss")
        axis.plot(epochs, history["validation_loss"], label="Validation loss")
        axis.set_title(name)
        axis.set_xlabel("Epoch")
        axis.grid(alpha=0.25)
    axes[0].set_ylabel("Mean squared error")
    axes[-1].legend(loc="best")
    figure.suptitle("MLP Regression: Underfit, Good Fit, Overfit")
    figure.tight_layout()
    figure.savefig(OUTPUT_DIR / "loss_curves.png", dpi=160)
    plt.close(figure)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    x_train, x_validation, x_test, y_train, y_validation, y_test = load_splits()

    scaler = StandardScaler()
    x_train_scaled = scaler.fit_transform(x_train)
    x_validation_scaled = scaler.transform(x_validation)
    x_test_scaled = scaler.transform(x_test)

    histories = {}
    metrics_lines = ["MLP Regression Metrics", ""]

    for name, config in MODEL_CONFIGS.items():
        model, history = train_model(
            name,
            config,
            x_train_scaled,
            y_train,
            x_validation_scaled,
            y_validation,
        )
        histories[name] = history
        metrics_lines.extend(evaluate_model(name, model, x_test_scaled, y_test))

    save_loss_plot(histories)
    (OUTPUT_DIR / "metrics.txt").write_text("\n".join(metrics_lines), encoding="utf-8")

    print("تمرین شبکه عصبی رگرسیون اجرا شد.")
    print(f"خروجی‌ها در این مسیر ذخیره شدند: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
