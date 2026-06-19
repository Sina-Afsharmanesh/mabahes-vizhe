# تمرین ۱: رگرسیون چندمتغیره

در این تمرین از دیتاست California Housing در HuggingFace استفاده می‌شود. هدف، پیش‌بینی مقدار میانه قیمت خانه‌ها (`MedHouseVal`) با استفاده از چند ویژگی عددی مانند درآمد، سن خانه، تعداد اتاق‌ها و موقعیت جغرافیایی است.

## الگوریتم

مدل با `LinearRegression` ساخته شده و ویژگی‌ها پیش از آموزش با `StandardScaler` استاندارد می‌شوند.

## اجرا

```bash
uv run python 1/01_multivariate_regression/main.py
```

یا پس از نصب با pip:

```bash
python 1/01_multivariate_regression/main.py
```

## خروجی‌ها

- `outputs/metrics.txt`: معیارهای `MAE`, `MSE`, `RMSE`, `R2`
- `outputs/predicted_vs_actual.png`: نمودار مقدار واقعی در برابر مقدار پیش‌بینی‌شده
