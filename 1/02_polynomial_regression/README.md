# تمرین ۲: رگرسیون چندجمله‌ای

در این تمرین دوباره از دیتاست California Housing در HuggingFace استفاده می‌شود، اما رابطه بین درآمد میانه منطقه (`MedInc`) و مقدار هدف با ویژگی‌های چندجمله‌ای درجه ۲ مدل‌سازی می‌شود. این انتخاب باعث می‌شود اثر رگرسیون چندجمله‌ای واضح‌تر و پایدارتر دیده شود.

## الگوریتم

مدل با یک `Pipeline` شامل `StandardScaler`، سپس `PolynomialFeatures(degree=2)` و در پایان `LinearRegression` ساخته می‌شود.

## اجرا

```bash
uv run python 1/02_polynomial_regression/main.py
```

یا پس از نصب با pip:

```bash
python 1/02_polynomial_regression/main.py
```

## خروجی‌ها

- `outputs/metrics.txt`: معیارهای `MAE`, `MSE`, `RMSE`, `R2`
- `outputs/residuals.png`: نمودار باقیمانده‌های مدل
