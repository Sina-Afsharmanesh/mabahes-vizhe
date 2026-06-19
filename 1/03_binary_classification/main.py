from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from datasets import load_dataset
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    precision_recall_fscore_support,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"
DATASET_NAME = "scikit-learn/breast-cancer-wisconsin"
TARGET_COLUMN = "diagnosis"
DROP_COLUMNS = ["id", "Unnamed: 32"]


def load_data():
    dataset = load_dataset(DATASET_NAME, split="train")
    df = dataset.to_pandas()
    df = df.drop(columns=[column for column in DROP_COLUMNS if column in df.columns])
    df = df.dropna(subset=[TARGET_COLUMN])
    df[TARGET_COLUMN] = df[TARGET_COLUMN].map({"B": 0, "M": 1})
    feature_columns = [column for column in df.columns if column != TARGET_COLUMN]
    df = df[feature_columns + [TARGET_COLUMN]].dropna()
    return df[feature_columns], df[TARGET_COLUMN]


def save_metrics(y_true, y_pred):
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="binary", zero_division=0
    )
    lines = [
        "Binary Classification Metrics",
        f"Accuracy: {accuracy_score(y_true, y_pred):.4f}",
        f"Precision: {precision:.4f}",
        f"Recall: {recall:.4f}",
        f"F1: {f1:.4f}",
        "",
        "Classification report:",
        classification_report(y_true, y_pred, zero_division=0),
    ]
    (OUTPUT_DIR / "metrics.txt").write_text("\n".join(lines), encoding="utf-8")


def save_confusion_matrix(y_true, y_pred):
    display = ConfusionMatrixDisplay.from_predictions(
        y_true,
        y_pred,
        cmap="Blues",
        colorbar=False,
    )
    display.ax_.set_title("Binary Classification Confusion Matrix")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "confusion_matrix.png", dpi=160)
    plt.close()


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    x, y = load_data()
    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    model = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(max_iter=1000, random_state=42)),
        ]
    )
    model.fit(x_train, y_train)
    predictions = model.predict(x_test)

    save_metrics(y_test, predictions)
    save_confusion_matrix(y_test, predictions)

    print("نتایج کلاس‌بندی دودویی:")
    print(classification_report(y_test, predictions, zero_division=0))
    print(f"خروجی‌ها در این مسیر ذخیره شدند: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
