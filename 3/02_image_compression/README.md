# تمرین ۳-۲: فشرده‌سازی تصویر با K-means

در این تمرین از عکس واقعی `grace_hopper.jpg` که همراه Matplotlib نصب می‌شود استفاده می‌کنیم، سپس با الگوریتم K-means تعداد رنگ‌های آن کاهش داده می‌شود. هر centroid در فضای RGB نماینده یک رنگ است و هر پیکسل با نزدیک‌ترین centroid جایگزین می‌شود.

## ایده فشرده‌سازی

اگر تصویر اصلی هزاران رنگ داشته باشد، با انتخاب `k` رنگ اصلی می‌توان تصویر را با پالت کوچک‌تری نمایش داد. هرچه `k` کمتر باشد، حجم اطلاعات رنگی کمتر و خطای بازسازی بیشتر می‌شود.

## اجرا

```bash
uv run python 3/02_image_compression/main.py
```

یا پس از نصب با pip:

```bash
python 3/02_image_compression/main.py
```

## خروجی‌ها

- `outputs/original.png`: عکس واقعی اولیه
- `outputs/compressed_k_4.png`، `compressed_k_8.png`، `compressed_k_16.png`، `compressed_k_32.png`: نسخه‌های فشرده
- `outputs/compression_comparison.png`: مقایسه تصویر اصلی و نسخه‌های فشرده
- `outputs/metrics.txt`: تعداد رنگ‌ها، نسبت کاهش رنگ، MSE و PSNR
