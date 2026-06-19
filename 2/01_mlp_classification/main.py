from pathlib import Path
from warnings import filterwarnings

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from datasets import load_dataset
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    log_loss,
    precision_recall_fscore_support,
)
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.preprocessing import StandardScaler


filterwarnings("ignore", category=ConvergenceWarning)

OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"
DATASET_NAME = "scikit-learn/breast-cancer-wisconsin"
TARGET_COLUMN = "diagnosis"
DROP_COLUMNS = ["id", "Unnamed: 32"]
CLASSES = np.array([0, 1])

MODEL_CONFIGS = {
    "underfit": {
        "hidden_layer_sizes": (4,),
        "alpha": 0.08,
        "learning_rate_init": 0.001,
        "epochs": 20,
    },
    "good_fit": {
        "hidden_layer_sizes": (24, 12),
        "alpha": 0.01,
        "learning_rate_init": 0.001,
        "epochs": 80,
    },
    "overfit": {
        "hidden_layer_sizes": (128, 64, 32),
        "alpha": 0.000001,
        "learning_rate_init": 0.002,
        "epochs": 180,
    },
}


def load_data():
    dataset = load_dataset(DATASET_NAME, split="train")
    df = dataset.to_pandas()
    df = df.drop(columns=[column for column in DROP_COLUMNS if column in df.columns])
    df = df.dropna(subset=[TARGET_COLUMN])
    df[TARGET_COLUMN] = df[TARGET_COLUMN].map({"B": 0, "M": 1})
    feature_columns = [column for column in df.columns if column != TARGET_COLUMN]
    df = df[feature_columns + [TARGET_COLUMN]].dropna()
    return df[feature_columns], df[TARGET_COLUMN].astype(int)


def split_data(x, y):
    x_train, x_temp, y_train, y_temp = train_test_split(
        x,
        y,
        test_size=0.30,
        random_state=42,
        stratify=y,
    )
    x_validation, x_test, y_validation, y_test = train_test_split(
        x_temp,
        y_temp,
        test_size=0.50,
        random_state=42,
        stratify=y_temp,
    )
    return x_train, x_validation, x_test, y_train, y_validation, y_test


def build_model(config):
    return MLPClassifier(
        hidden_layer_sizes=config["hidden_layer_sizes"],
        activation="relu",
        solver="adam",
        alpha=config["alpha"],
        learning_rate_init=config["learning_rate_init"],
        max_iter=1,
        random_state=42,
        shuffle=True,
        warm_start=False,
    )


def train_model(name, config, x_train, y_train, x_validation, y_validation):
    model = build_model(config)
    history = {"train_loss": [], "validation_loss": []}

    for _ in range(config["epochs"]):
        model.partial_fit(x_train, y_train, classes=CLASSES)
        train_probabilities = model.predict_proba(x_train)
        validation_probabilities = model.predict_proba(x_validation)
        history["train_loss"].append(log_loss(y_train, train_probabilities, labels=CLASSES))
        history["validation_loss"].append(
            log_loss(y_validation, validation_probabilities, labels=CLASSES)
        )

    print(
        f"{name}: final train loss={history['train_loss'][-1]:.4f}, "
        f"validation loss={history['validation_loss'][-1]:.4f}"
    )
    return model, history


def evaluate_model(name, model, x_test, y_test):
    predictions = model.predict(x_test)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_test, predictions, average="binary", zero_division=0
    )
    return [
        f"Model: {name}",
        f"Accuracy: {accuracy_score(y_test, predictions):.4f}",
        f"Precision: {precision:.4f}",
        f"Recall: {recall:.4f}",
        f"F1: {f1:.4f}",
        "",
        "Classification report:",
        classification_report(y_test, predictions, zero_division=0),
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
    axes[0].set_ylabel("Log loss")
    axes[-1].legend(loc="best")
    figure.suptitle("MLP Classification: Underfit, Good Fit, Overfit")
    figure.tight_layout()
    figure.savefig(OUTPUT_DIR / "loss_curves.png", dpi=160)
    plt.close(figure)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    x, y = load_data()
    x_train, x_validation, x_test, y_train, y_validation, y_test = split_data(x, y)

    scaler = StandardScaler()
    x_train_scaled = scaler.fit_transform(x_train)
    x_validation_scaled = scaler.transform(x_validation)
    x_test_scaled = scaler.transform(x_test)

    histories = {}
    metrics_lines = ["MLP Binary Classification Metrics", ""]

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

    print("تمرین شبکه عصبی کلاس‌بندی اجرا شد.")
    print(f"خروجی‌ها در این مسیر ذخیره شدند: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
