# تمرین ۴: کلاس‌بندی چندکلاسی

در این تمرین از دیتاست Wine در HuggingFace استفاده می‌شود. هدف، پیش‌بینی نوع شراب بر اساس ویژگی‌های شیمیایی نمونه‌ها است.

## الگوریتم

مدل با `LogisticRegression` ساخته شده و ویژگی‌ها پیش از آموزش با `StandardScaler` استاندارد می‌شوند.

## اجرا

```bash
uv run python 1/04_multiclass_classification/main.py
```

یا پس از نصب با pip:

```bash
python 1/04_multiclass_classification/main.py
```

## خروجی‌ها

- `outputs/metrics.txt`: accuracy، precision، recall، F1 و گزارش کامل کلاس‌بندی
- `outputs/confusion_matrix.png`: ماتریس درهم‌ریختگی
