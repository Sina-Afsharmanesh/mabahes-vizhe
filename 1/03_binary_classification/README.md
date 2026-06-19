# تمرین ۳: کلاس‌بندی دودویی

در این تمرین از دیتاست Breast Cancer Wisconsin در HuggingFace استفاده می‌شود. هدف، تشخیص نوع تومور بر اساس ویژگی‌های عددی استخراج‌شده از تصویر سلول‌ها است.

## الگوریتم

مدل با `LogisticRegression` ساخته شده و ویژگی‌ها با `StandardScaler` استاندارد می‌شوند.

## اجرا

```bash
uv run python 1/03_binary_classification/main.py
```

یا پس از نصب با pip:

```bash
python 1/03_binary_classification/main.py
```

## خروجی‌ها

- `outputs/metrics.txt`: accuracy، precision، recall، F1 و گزارش کامل کلاس‌بندی
- `outputs/confusion_matrix.png`: ماتریس درهم‌ریختگی
