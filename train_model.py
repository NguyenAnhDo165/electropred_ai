import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "data.xlsx"
MODEL_DIR = BASE_DIR / "models"
MODEL_DIR.mkdir(exist_ok=True)

FEATURES = [
    "songuoi", "maylanh", "quat", "tulanh", "sogiobatmaylanh",
    "dientichphong", "tang", "loainha"
]
TARGET = "sokWh"          # Yêu cầu mới: chỉ dự đoán kWh bằng Linear Regression
MONEY_COL = "tiendien"
PRICE_COL = "tien/kWh"
RANDOM_STATE = 42


def robust_zscore(series: pd.Series) -> pd.Series:
    """Robust z-score dùng median/MAD để phát hiện điểm lệch mạnh."""
    x = series.astype(float)
    med = x.median()
    mad = (x - med).abs().median()
    if mad == 0 or np.isnan(mad):
        return pd.Series(np.zeros(len(x)), index=x.index)
    return 0.6745 * (x - med) / mad


def clean_data(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    df["_row_id"] = np.arange(1, len(df) + 1)

    required = FEATURES + [TARGET]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Thiếu cột bắt buộc: {missing}")

    for col in FEATURES + [TARGET, MONEY_COL, PRICE_COL]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    before_basic = len(df)
    df = df.dropna(subset=FEATURES + [TARGET])
    df = df[df[TARGET] > 0]
    df.loc[df["maylanh"] == 0, "sogiobatmaylanh"] = 0

    # Miền giá trị hợp lý cho phòng trọ sinh viên.
    domain_rules = {
        "songuoi": (1, 8),
        "maylanh": (0, 4),
        "quat": (0, 8),
        "tulanh": (0, 1),
        "sogiobatmaylanh": (0, 24),
        "dientichphong": (8, 70),
        "tang": (0, 15),
        "loainha": (0, 3),
    }

    reasons = pd.Series("", index=df.index, dtype="object")
    outlier_mask = pd.Series(False, index=df.index)

    for col, (lo, hi) in domain_rules.items():
        bad = ~df[col].between(lo, hi)
        if bad.any():
            reasons.loc[bad] += f"{col} ngoài miền hợp lý; "
            outlier_mask |= bad

    # Kiểm tra tính nhất quán tiền điện = kWh × đơn giá nếu dữ liệu có đủ 3 cột.
    if MONEY_COL in df.columns and PRICE_COL in df.columns:
        effective_price = df[MONEY_COL] / df[TARGET].replace(0, np.nan)
        price_bad = effective_price.notna() & ~effective_price.between(2500, 4500)
        if price_bad.any():
            reasons.loc[price_bad] += "đơn giá hiệu dụng/kWh bất thường; "
            outlier_mask |= price_bad

        rel_error = (df[MONEY_COL] - df[TARGET] * df[PRICE_COL]).abs() / df[MONEY_COL].replace(0, np.nan)
        mismatch = rel_error.notna() & (rel_error > 0.15)
        if mismatch.any():
            reasons.loc[mismatch] += "tiền điện không khớp sokWh × tiền/kWh; "
            outlier_mask |= mismatch

    # IQR + robust MAD z-score trên kWh để loại giá trị cực đoan.
    q1, q3 = df[TARGET].quantile([0.25, 0.75])
    iqr = q3 - q1
    lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    bad_kwh = (~df[TARGET].between(lo, hi)) & (robust_zscore(df[TARGET]).abs() > 3.5)
    if bad_kwh.any():
        reasons.loc[bad_kwh] += "sokWh là outlier theo IQR/MAD; "
        outlier_mask |= bad_kwh

    outliers = df.loc[outlier_mask].copy()
    outliers["outlier_reason"] = reasons.loc[outlier_mask].str.strip()
    clean = df.loc[~outlier_mask].copy().reset_index(drop=True)

    # Winsorize nhẹ kWh theo percentile 1% - 99%, vẫn giữ đúng yêu cầu Linear Regression.
    p01, p99 = clean[TARGET].quantile([0.01, 0.99])
    clean["sokWh_original"] = clean[TARGET]
    clean[TARGET] = clean[TARGET].clip(lower=p01, upper=p99)

    stats = {
        "raw_rows": int(before_basic),
        "rows_after_basic_clean": int(len(df)),
        "outliers_removed": int(len(outliers)),
        "rows_after_outlier_removal": int(len(clean)),
        "target_winsorize": {"target": TARGET, "p01": float(p01), "p99": float(p99)},
        "methods": [
            "domain validation",
            "effective price/kWh consistency check",
            "sokWh × tien/kWh consistency check",
            "IQR + robust MAD z-score",
            "1%-99% winsorization for sokWh",
            "Linear Regression only",
            "80/20 random train-test split",
            "5-fold cross-validation"
        ],
    }
    return clean, outliers.reset_index(drop=True), stats


def build_linear_regression_model() -> Pipeline:
    """Pipeline duy nhất của project: StandardScaler + LinearRegression."""
    return Pipeline([
        ("scaler", StandardScaler()),
        ("model", LinearRegression())
    ])


def main():
    df, outliers, cleaning_stats = clean_data(pd.read_excel(DATA_PATH))
    X = df[FEATURES]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, shuffle=True
    )

    model = build_linear_regression_model()
    model.fit(X_train, y_train)
    pred = np.maximum(0, model.predict(X_test))

    cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    cv_mae = -cross_val_score(model, X_train, y_train, scoring="neg_mean_absolute_error", cv=cv).mean()

    # Lưu cùng một Linear Regression model cho cả hai tên file để app.py tương thích với logic kWh × đơn giá.
    joblib.dump(model, MODEL_DIR / "kwh_model.joblib")
    joblib.dump(model, MODEL_DIR / "electric_bill_model.joblib")

    # Feature importance của Linear Regression lấy theo trị tuyệt đối hệ số hồi quy.
    lin = model.named_steps["model"]
    abs_coef = np.abs(lin.coef_)
    total = abs_coef.sum() if abs_coef.sum() != 0 else 1
    importances = [
        {
            "feature": f,
            "coefficient": float(c),
            "importance": float(abs(c) / total)
        }
        for f, c in sorted(zip(FEATURES, lin.coef_), key=lambda x: abs(x[1]), reverse=True)
    ]

    avg_price = float(df[PRICE_COL].median()) if PRICE_COL in df.columns else 3500.0
    actual_amount = y_test.values * avg_price
    predicted_amount = pred * avg_price

    test_df = X_test.copy()
    test_df["actual_kwh"] = y_test.values
    test_df["predicted_kwh"] = pred
    test_df["actual"] = actual_amount
    test_df["predicted"] = predicted_amount
    test_df["error"] = test_df["predicted"] - test_df["actual"]
    test_df["abs_error"] = test_df["error"].abs()
    test_df["percent_error"] = np.where(test_df["actual"] == 0, 0, test_df["abs_error"] / test_df["actual"] * 100)

    r2 = float(r2_score(y_test, pred))
    mae = float(mean_absolute_error(y_test, pred))
    rmse = float(np.sqrt(mean_squared_error(y_test, pred)))

    metrics = {
        "features": FEATURES,
        "target": TARGET,
        "target_description": "Dự đoán số kWh bằng Linear Regression, sau đó tiền điện = kWh × đơn giá người dùng chọn.",
        "best_model": "Linear Regression",
        "model_type": "LinearRegression",
        "only_model_used": True,
        "random_state": RANDOM_STATE,
        "split": {"train": int(len(X_train)), "test": int(len(X_test)), "test_size": 0.2},
        "dataset_rows_after_clean": int(len(df)),
        "average_price_per_kwh": avg_price,
        "cleaning": cleaning_stats,
        "model_comparison": [
            {"name": "Linear Regression", "r2": r2, "mae": mae, "rmse": rmse, "cv_mae": float(cv_mae), "unit": "kWh"}
        ],
        "feature_importance": importances,
        "linear_regression": {
            "intercept": float(lin.intercept_),
            "coefficients": {f: float(c) for f, c in zip(FEATURES, lin.coef_)},
            "note": "Coefficients are learned after StandardScaler, so compare relative magnitude, not direct raw-unit impact."
        },
        "summary": {
            "kwh_min": float(df[TARGET].min()),
            "kwh_max": float(df[TARGET].max()),
            "kwh_mean": float(df[TARGET].mean()),
            "money_mean_estimated": float(df[TARGET].mean() * avg_price),
        }
    }

    (MODEL_DIR / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    (MODEL_DIR / "test_results.json").write_text(test_df.round(2).to_json(orient="records", force_ascii=False), encoding="utf-8")
    (MODEL_DIR / "dataset_preview.json").write_text(df.head(80).to_json(orient="records", force_ascii=False), encoding="utf-8")
    (MODEL_DIR / "outliers_removed.json").write_text(outliers.to_json(orient="records", force_ascii=False), encoding="utf-8")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
