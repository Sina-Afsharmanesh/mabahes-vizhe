from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import cbook
from PIL import Image


OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"
RANDOM_STATE = 42
K_VALUES = [4, 8, 16, 32]
IMAGE_SAMPLE = "grace_hopper.jpg"


def initialize_centroids(data, n_clusters, rng):
    indices = rng.choice(len(data), size=n_clusters, replace=False)
    return data[indices].copy()


def assign_clusters(data, centroids, batch_size=20000):
    labels = np.empty(len(data), dtype=np.int32)
    for start in range(0, len(data), batch_size):
        end = start + batch_size
        batch = data[start:end]
        distances = np.sum((batch[:, np.newaxis, :] - centroids[np.newaxis, :, :]) ** 2, axis=2)
        labels[start:end] = np.argmin(distances, axis=1)
    return labels


def update_centroids(data, labels, centroids, rng):
    new_centroids = centroids.copy()
    for cluster_id in range(len(centroids)):
        cluster_pixels = data[labels == cluster_id]
        if len(cluster_pixels) == 0:
            new_centroids[cluster_id] = data[rng.integers(len(data))]
        else:
            new_centroids[cluster_id] = cluster_pixels.mean(axis=0)
    return new_centroids


def calculate_inertia(data, labels, centroids):
    diff = data - centroids[labels]
    return float(np.sum(diff**2))


def kmeans(data, n_clusters, max_iter=35, tolerance=1e-3, random_state=RANDOM_STATE):
    rng = np.random.default_rng(random_state)
    centroids = initialize_centroids(data, n_clusters, rng)
    history = []

    for _ in range(max_iter):
        labels = assign_clusters(data, centroids)
        history.append(calculate_inertia(data, labels, centroids))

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


def load_sample_image(max_width=360):
    sample_path = cbook.get_sample_data(IMAGE_SAMPLE, asfileobj=False)
    image = Image.open(sample_path).convert("RGB")
    if image.width > max_width:
        ratio = max_width / image.width
        new_size = (max_width, int(image.height * ratio))
        image = image.resize(new_size, Image.Resampling.LANCZOS)
    return np.asarray(image, dtype=np.uint8)


def compress_image(image, n_colors):
    pixels = image.reshape(-1, 3).astype(np.float64)
    labels, centroids, history = kmeans(
        pixels,
        n_clusters=n_colors,
        random_state=RANDOM_STATE + n_colors,
    )
    compressed_pixels = np.clip(centroids[labels], 0, 255).astype(np.uint8)
    compressed = compressed_pixels.reshape(image.shape)
    return compressed, history


def mean_squared_error(original, compressed):
    original_float = original.astype(np.float64)
    compressed_float = compressed.astype(np.float64)
    return float(np.mean((original_float - compressed_float) ** 2))


def psnr(original, compressed):
    mse = mean_squared_error(original, compressed)
    if mse == 0:
        return float("inf")
    return float(20 * np.log10(255.0 / np.sqrt(mse)))


def unique_color_count(image):
    return len(np.unique(image.reshape(-1, 3), axis=0))


def save_image(array, path):
    Image.fromarray(array).save(path)


def save_comparison_plot(original, compressed_images):
    figure, axes = plt.subplots(1, len(compressed_images) + 1, figsize=(16, 4))
    axes[0].imshow(original)
    axes[0].set_title("Original")
    axes[0].axis("off")

    for axis, (n_colors, image) in zip(axes[1:], compressed_images.items()):
        axis.imshow(image)
        axis.set_title(f"k={n_colors}")
        axis.axis("off")

    figure.suptitle("Image Compression With K-means")
    figure.tight_layout()
    figure.savefig(OUTPUT_DIR / "compression_comparison.png", dpi=160)
    plt.close(figure)


def save_metrics(original, compressed_images, histories):
    original_colors = unique_color_count(original)
    lines = [
        "K-means Image Compression Metrics",
        f"Original image size: {original.shape[1]}x{original.shape[0]}",
        f"Original unique colors: {original_colors}",
        "",
    ]

    for n_colors, compressed in compressed_images.items():
        compressed_colors = unique_color_count(compressed)
        mse = mean_squared_error(original, compressed)
        color_reduction = original_colors / compressed_colors
        lines.extend(
            [
                f"k={n_colors}",
                f"Compressed unique colors: {compressed_colors}",
                f"Approximate color reduction ratio: {color_reduction:.2f}x",
                f"MSE: {mse:.4f}",
                f"PSNR: {psnr(original, compressed):.4f} dB",
                f"Iterations: {len(histories[n_colors])}",
                f"Final inertia: {histories[n_colors][-1]:.4f}",
                "",
            ]
        )

    (OUTPUT_DIR / "metrics.txt").write_text("\n".join(lines), encoding="utf-8")


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    original = load_sample_image()
    save_image(original, OUTPUT_DIR / "original.png")

    compressed_images = {}
    histories = {}
    for n_colors in K_VALUES:
        compressed, history = compress_image(original, n_colors)
        compressed_images[n_colors] = compressed
        histories[n_colors] = history
        save_image(compressed, OUTPUT_DIR / f"compressed_k_{n_colors}.png")
        print(
            f"k={n_colors}: MSE={mean_squared_error(original, compressed):.4f}, "
            f"PSNR={psnr(original, compressed):.4f} dB"
        )

    save_comparison_plot(original, compressed_images)
    save_metrics(original, compressed_images, histories)

    print("تمرین فشرده‌سازی تصویر با K-means اجرا شد.")
    print(f"خروجی‌ها در این مسیر ذخیره شدند: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
