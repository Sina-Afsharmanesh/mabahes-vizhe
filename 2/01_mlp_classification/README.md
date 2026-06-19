# تمرین ۲-۱: شبکه عصبی برای کلاس‌بندی دودویی

در این تمرین یک شبکه عصبی MLP برای تشخیص نوع تومور روی دیتاست Breast Cancer Wisconsin از HuggingFace آموزش داده می‌شود. داده‌ها به سه بخش train، validation و test تقسیم می‌شوند تا بتوان رفتار مدل را در طول آموزش بررسی کرد.

## تابع خطا

تابع خطا به صورت صریح با `log_loss` محاسبه می‌شود. در هر epoch مقدار loss روی train و validation ذخیره می‌شود.

## نمایش overfit و underfit

سه مدل آموزش داده می‌شود:

- `underfit`: ظرفیت کم و epoch کم
- `good_fit`: ظرفیت و regularization متعادل
- `overfit`: ظرفیت بیشتر، regularization کمتر و epoch بیشتر

## اجرا

```bash
uv run python 2/01_mlp_classification/main.py
```

یا پس از نصب با pip:

```bash
python 2/01_mlp_classification/main.py
```

## خروجی‌ها

- `outputs/loss_curves.png`: نمودار train/validation loss برای سه حالت
- `outputs/metrics.txt`: معیارهای accuracy، precision، recall، F1 و گزارش کامل کلاس‌بندی
