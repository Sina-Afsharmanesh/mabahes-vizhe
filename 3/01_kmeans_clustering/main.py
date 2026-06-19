from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import make_blobs


OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"
RANDOM_STATE = 42


def initialize_centroids(data, n_clusters, rng):
    indices = rng.choice(len(data), size=n_clusters, replace=False)
    return data[indices].copy()


def assign_clusters(data, centroids):
    distances = np.linalg.norm(data[:, np.newaxis, :] - centroids[np.newaxis, :, :], axis=2)
    return np.argmin(distances, axis=1)


def update_centroids(data, labels, centroids, rng):
    new_centroids = centroids.copy()
    for cluster_id in range(len(centroids)):
        cluster_points = data[labels == cluster_id]
        if len(cluster_points) == 0:
            new_centroids[cluster_id] = data[rng.integers(len(data))]
        else:
            new_centroids[cluster_id] = cluster_points.mean(axis=0)
    return new_centroids


def calculate_inertia(data, labels, centroids):
    distances = data - centroids[labels]
    return float(np.sum(distances**2))


def kmeans(data, n_clusters, max_iter=100, tolerance=1e-4, random_state=RANDOM_STATE):
    rng = np.random.default_rng(random_state)
    centroids = initialize_centroids(data, n_clusters, rng)
    history = []

    for iteration in range(1, max_iter + 1):
        labels = assign_clusters(data, centroids)
        inertia = calculate_inertia(data, labels, centroids)
        history.append(inertia)

        new_centroids = update_centroids(data, labels, centroids, rng)
        shift = np.linalg.norm(new_centroids - centroids)
        centroids = new_centroids

        if shift < tolerance:
            break

    labels = assign_clusters(data, centroids)
    final_inertia = calculate_inertia(data, labels, centroids)
    if not np.isclose(history[-1], final_inertia):
        history.append(final_inertia)

    return labels, centroids, history


def create_data():
    data, _ = make_blobs(
        n_samples=2500,
        centers=4,
        cluster_std=[0.75, 1.05, 0.65, 0.9],
        random_state=RANDOM_STATE,
    )
    return data


def save_cluster_plot(data, labels, centroids):
    plt.figure(figsize=(8, 6))
    plt.scatter(data[:, 0], data[:, 1], c=labels, cmap="viridis", s=14, alpha=0.75)
    plt.scatter(
        centroids[:, 0],
        centroids[:, 1],
        c="red",
        marker="X",
        s=220,
        edgecolors="black",
        linewidths=1.2,
        label="Centroids",
    )
    plt.title("K-means Clustering From Scratch")
    plt.xlabel("Feature 1")
    plt.ylabel("Feature 2")
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "clusters.png", dpi=160)
    plt.close()


def save_inertia_plot(history):
    plt.figure(figsize=(7, 5))
    plt.plot(range(1, len(history) + 1), history, marker="o")
    plt.title("Inertia During K-means Iterations")
    plt.xlabel("Iteration")
    plt.ylabel("Inertia")
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "inertia_curve.png", dpi=160)
    plt.close()


def save_metrics(labels, centroids, history):
    unique_labels, counts = np.unique(labels, return_counts=True)
    lines = [
        "K-means From Scratch Metrics",
        f"Number of samples: {len(labels)}",
        f"Number of clusters: {len(centroids)}",
        f"Iterations: {len(history)}",
        f"Final inertia: {history[-1]:.4f}",
        "",
        "Cluster sizes:",
    ]
    lines.extend(f"Cluster {label}: {count}" for label, count in zip(unique_labels, counts))
    lines.append("")
    lines.append("Centroids:")
    for index, centroid in enumerate(centroids):
        lines.append(f"Cluster {index}: ({centroid[0]:.4f}, {centroid[1]:.4f})")
    (OUTPUT_DIR / "metrics.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    data = create_data()
    labels, centroids, history = kmeans(data, n_clusters=4)

    save_cluster_plot(data, labels, centroids)
    save_inertia_plot(history)
    save_metrics(labels, centroids, history)

    print("تمرین K-means اجرا شد.")
    print(f"Iterations: {len(history)}")
    print(f"Final inertia: {history[-1]:.4f}")
    print(f"خروجی‌ها در این مسیر ذخیره شدند: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
