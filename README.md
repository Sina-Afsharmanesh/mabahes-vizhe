# تمرین‌های یادگیری ماشین با داده‌های HuggingFace

این پروژه شامل تمرین‌های مستقل برای اجرای الگوریتم‌های پایه یادگیری ماشین و شبکه‌های عصبی روی داده‌های جدولی است. داده‌ها هنگام اجرا از HuggingFace دریافت می‌شوند و داخل پروژه ذخیره نشده‌اند.

## نصب با uv

```bash
uv sync
```

## نصب با pip

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## اجرای تمرین‌ها

```bash
uv run python 1/01_multivariate_regression/main.py
uv run python 1/02_polynomial_regression/main.py
uv run python 1/03_binary_classification/main.py
uv run python 1/04_multiclass_classification/main.py
uv run python 2/01_mlp_classification/main.py
uv run python 2/02_mlp_regression/main.py
uv run python 3/01_kmeans_clustering/main.py
uv run python 3/02_image_compression/main.py
```

هر تمرین گزارش عددی و حداقل یک نمودار را در پوشه `outputs/` همان تمرین ذخیره می‌کند.

## نکته برای محیط‌های Nix

اگر هنگام اجرای NumPy یا scikit-learn خطای `libstdc++.so.6` دیدید، برنامه را با مسیر کتابخانه C++ اجرا کنید:

```bash
LIBSTDCPP="$(nix eval --raw nixpkgs#gcc.cc.lib)"
LD_LIBRARY_PATH="$LIBSTDCPP/lib" uv run python 1/01_multivariate_regression/main.py
```

در سیستم‌های معمولی Linux/macOS/Windows معمولا نیازی به این متغیر نیست.

## فهرست تمرین‌ها

- `01_multivariate_regression`: رگرسیون چندمتغیره با `LinearRegression`
- `02_polynomial_regression`: رگرسیون چندجمله‌ای با `PolynomialFeatures` و `LinearRegression`
- `03_binary_classification`: کلاس‌بندی دودویی با `LogisticRegression`
- `04_multiclass_classification`: کلاس‌بندی چندکلاسی با `LogisticRegression`
- `2/01_mlp_classification`: شبکه عصبی MLP برای کلاس‌بندی دودویی، همراه با نمودار train/validation loss
- `2/02_mlp_regression`: شبکه عصبی MLP برای رگرسیون، همراه با نمودار train/validation loss
- `3/01_kmeans_clustering`: پیاده‌سازی K-means از صفر با NumPy روی داده دوبعدی
- `3/02_image_compression`: فشرده‌سازی تصویر با K-means و کاهش تعداد رنگ‌ها
