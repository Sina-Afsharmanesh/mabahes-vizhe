# تمرین ۲-۲: شبکه عصبی برای رگرسیون

در این تمرین یک شبکه عصبی MLP برای پیش‌بینی مقدار میانه قیمت خانه‌ها روی دیتاست California Housing از HuggingFace آموزش داده می‌شود. splitهای آماده HuggingFace برای train، validation و test استفاده می‌شوند.

## تابع خطا

تابع خطا به صورت صریح با `mean_squared_error` محاسبه می‌شود. در هر epoch مقدار loss روی train و validation ذخیره می‌شود.

## نمایش overfit و underfit

سه مدل آموزش داده می‌شود:

- `underfit`: ظرفیت کم و epoch کم
- `good_fit`: ظرفیت و regularization متعادل
- `overfit`: ظرفیت بیشتر، regularization کمتر و epoch بیشتر

## اجرا

```bash
uv run python 2/02_mlp_regression/main.py
```

یا پس از نصب با pip:

```bash
python 2/02_mlp_regression/main.py
```

## خروجی‌ها

- `outputs/loss_curves.png`: نمودار train/validation loss برای سه حالت
- `outputs/metrics.txt`: معیارهای MAE، MSE، RMSE و R2
