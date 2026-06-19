# تمرین ۳-۱: پیاده‌سازی الگوریتم K-means

در این تمرین الگوریتم K-means از صفر و با NumPy پیاده‌سازی می‌شود. داده دوبعدی با `make_blobs` ساخته می‌شود تا خوشه‌ها واضح باشند و بتوان نتیجه را روی نمودار دید.

## مراحل الگوریتم

1. انتخاب تصادفی centroidهای اولیه از بین نمونه‌ها
2. انتساب هر نمونه به نزدیک‌ترین centroid
3. به‌روزرسانی centroid هر خوشه با میانگین نمونه‌های همان خوشه
4. محاسبه inertia یا مجموع فاصله‌های مربعی
5. توقف در صورت کوچک شدن تغییر centroidها یا رسیدن به تعداد iteration مشخص

## اجرا

```bash
uv run python 3/01_kmeans_clustering/main.py
```

یا پس از نصب با pip:

```bash
python 3/01_kmeans_clustering/main.py
```

## خروجی‌ها

- `outputs/clusters.png`: داده‌های خوشه‌بندی‌شده و centroidها
- `outputs/inertia_curve.png`: تغییر inertia در طول iterationها
- `outputs/metrics.txt`: تعداد iteration، inertia نهایی، و اندازه خوشه‌ها
