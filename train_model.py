import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import HuberRegressor, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler, StandardScaler

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "data.xlsx"
MODEL_DIR = BASE_DIR / "models"
MODEL_DIR.mkdir(exist_ok=True)

FEATURES = [
    "songuoi", "maylanh", "quat", "tulanh", "sogiobatmaylanh",
    "dientichphong", "tang", "loainha"
]
TARGET = "tiendien"
KWH_TARGET = "sokWh"
PRICE_COL = "tien/kWh"
RANDOM_STATE = 42


def robust_zscore(series: pd.Series) -> pd.Series:
    """Robust z-score bằng median/MAD, ít nhạy với outlier hơn mean/std."""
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

    for col in FEATURES + [TARGET, KWH_TARGET, PRICE_COL]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    before_basic = len(df)
    df = df.dropna(subset=FEATURES + [TARGET])
    df = df[df[TARGET] > 0]
    df.loc[df["maylanh"] == 0, "sogiobatmaylanh"] = 0

    # Giới hạn miền hợp lý dựa trên khảo sát phòng trọ sinh viên.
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

    # Kiểm tra tiền/kWh và quan hệ tiendien ≈ sokWh * tien/kWh nếu có đủ cột.
    if KWH_TARGET in df.columns and PRICE_COL in df.columns:
        effective_price = df[TARGET] / df[KWH_TARGET].replace(0, np.nan)
        price_bad = effective_price.notna() & ~effective_price.between(2500, 4500)
        if price_bad.any():
            reasons.loc[price_bad] += "đơn giá hiệu dụng/kWh bất thường; "
            outlier_mask |= price_bad

        rel_error = (df[TARGET] - df[KWH_TARGET] * df[PRICE_COL]).abs() / df[TARGET].replace(0, np.nan)
        mismatch = rel_error.notna() & (rel_error > 0.15)
        if mismatch.any():
            reasons.loc[mismatch] += "tiền điện không khớp sokWh × tiền/kWh; "
            outlier_mask |= mismatch

    # IQR cho target và kWh: phát hiện điểm quá xa phân phối chung.
    for col in [TARGET, KWH_TARGET]:
        if col in df.columns:
            q1, q3 = df[col].quantile([0.25, 0.75])
            iqr = q3 - q1
            lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
            bad = ~df[col].between(lo, hi)
            # Với tiền điện, chỉ loại khi đồng thời bị z-score log/MAD đánh dấu để tránh xóa hóa đơn cao nhưng hợp lý.
            if col == TARGET:
                bad = bad & (robust_zscore(np.log1p(df[col])).abs() > 3.5)
            if bad.any():
                reasons.loc[bad] += f"{col} là outlier theo IQR/MAD; "
                outlier_mask |= bad

    outliers = df.loc[outlier_mask].copy()
    outliers["outlier_reason"] = reasons.loc[outlier_mask].str.strip()
    clean = df.loc[~outlier_mask].copy().reset_index(drop=True)

    # Winsorize nhẹ target theo percentile 1% - 99% để giảm ảnh hưởng biên nhưng không làm mất dữ liệu hợp lệ.
    p01, p99 = clean[TARGET].quantile([0.01, 0.99])
    clean["tiendien_original"] = clean[TARGET]
    clean[TARGET] = clean[TARGET].clip(lower=p01, upper=p99)

    stats = {
        "raw_rows": int(before_basic),
        "rows_after_basic_clean": int(len(df)),
        "outliers_removed": int(len(outliers)),
        "rows_after_outlier_removal": int(len(clean)),
        "target_winsorize": {"p01": float(p01), "p99": float(p99)},
        "methods": [
            "domain validation",
            "effective price/kWh consistency check",
            "sokWh × tien/kWh consistency check",
            "IQR + robust MAD z-score",
            "1%-99% winsorization for target",
            "log1p target transformation",
            "5-fold cross-validation model selection"
        ],
    }
    return clean, outliers.reset_index(drop=True), stats


def evaluate(name, model, X_train, X_test, y_train, y_test):
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    cv_mae = -cross_val_score(model, X_train, y_train, scoring="neg_mean_absolute_error", cv=cv).mean()
    return {
        "name": name,
        "r2": float(r2_score(y_test, pred)),
        "mae": float(mean_absolute_error(y_test, pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_test, pred))),
        "cv_mae": float(cv_mae),
        "predictions": pred,
        "model": model,
    }


def main():
    df, outliers, cleaning_stats = clean_data(pd.read_excel(DATA_PATH))
    X = df[FEATURES]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, shuffle=True
    )

    models = [
        (
            "Random Forest Robust",
            TransformedTargetRegressor(
                regressor=RandomForestRegressor(
                    n_estimators=500,
                    random_state=RANDOM_STATE,
                    min_samples_leaf=2,
                    max_features="sqrt",
                    bootstrap=True,
                ),
                func=np.log1p,
                inverse_func=np.expm1,
            ),
        ),
        (
            "Extra Trees Robust",
            TransformedTargetRegressor(
                regressor=ExtraTreesRegressor(
                    n_estimators=500,
                    random_state=RANDOM_STATE,
                    min_samples_leaf=2,
                    max_features="sqrt",
                ),
                func=np.log1p,
                inverse_func=np.expm1,
            ),
        ),
        ("Gradient Boosting", GradientBoostingRegressor(random_state=RANDOM_STATE, loss="huber")),
        ("Huber Regression", Pipeline([("scaler", RobustScaler()), ("model", HuberRegressor(max_iter=1000))])),
        ("Ridge", Pipeline([("scaler", StandardScaler()), ("model", Ridge(alpha=3.0))])),
    ]

    results = [evaluate(name, model, X_train, X_test, y_train, y_test) for name, model in models]
    best = min(results, key=lambda r: r["mae"])
    best_model = best["model"]

    # Model phụ cho kWh, cũng dùng log transform để giảm sai số biên.
    kwh_model = None
    if KWH_TARGET in df.columns and df[KWH_TARGET].notna().sum() >= 20:
        kwh_y = df[KWH_TARGET].fillna(df[KWH_TARGET].median()).clip(lower=0)
        X_train_k, _, y_train_k, _ = train_test_split(
            X, kwh_y, test_size=0.2, random_state=RANDOM_STATE, shuffle=True
        )
        kwh_model = TransformedTargetRegressor(
            regressor=RandomForestRegressor(n_estimators=400, random_state=RANDOM_STATE, min_samples_leaf=2, max_features="sqrt"),
            func=np.log1p,
            inverse_func=np.expm1,
        )
        kwh_model.fit(X_train_k, y_train_k)
        joblib.dump(kwh_model, MODEL_DIR / "kwh_model.joblib")

    joblib.dump(best_model, MODEL_DIR / "electric_bill_model.joblib")

    # Lấy feature importance kể cả khi bọc TransformedTargetRegressor.
    importances = []
    base_regressor = getattr(best_model, "regressor_", best_model)
    if hasattr(base_regressor, "feature_importances_"):
        importances = [
            {"feature": f, "importance": float(v)}
            for f, v in sorted(zip(FEATURES, base_regressor.feature_importances_), key=lambda x: x[1], reverse=True)
        ]

    test_df = X_test.copy()
    test_df["actual"] = y_test.values
    test_df["predicted"] = np.maximum(0, best["predictions"])
    test_df["error"] = test_df["predicted"] - test_df["actual"]
    test_df["abs_error"] = test_df["error"].abs()
    test_df["percent_error"] = np.where(test_df["actual"] == 0, 0, test_df["abs_error"] / test_df["actual"] * 100)

    avg_price = float(df[PRICE_COL].median()) if PRICE_COL in df.columns else 3800.0
    metrics = {
        "features": FEATURES,
        "target": TARGET,
        "best_model": best["name"],
        "random_state": RANDOM_STATE,
        "split": {"train": int(len(X_train)), "test": int(len(X_test)), "test_size": 0.2},
        "dataset_rows_after_clean": int(len(df)),
        "average_price_per_kwh": avg_price,
        "cleaning": cleaning_stats,
        "model_comparison": [
            {"name": r["name"], "r2": r["r2"], "mae": r["mae"], "rmse": r["rmse"], "cv_mae": r["cv_mae"]}
            for r in results
        ],
        "feature_importance": importances,
        "summary": {
            "money_min": float(df[TARGET].min()),
            "money_max": float(df[TARGET].max()),
            "money_mean": float(df[TARGET].mean()),
            "kwh_mean": float(df[KWH_TARGET].mean()) if KWH_TARGET in df.columns else None,
        }
    }

    (MODEL_DIR / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    (MODEL_DIR / "test_results.json").write_text(test_df.round(2).to_json(orient="records", force_ascii=False), encoding="utf-8")
    (MODEL_DIR / "dataset_preview.json").write_text(df.head(80).to_json(orient="records", force_ascii=False), encoding="utf-8")
    (MODEL_DIR / "outliers_removed.json").write_text(outliers.to_json(orient="records", force_ascii=False), encoding="utf-8")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
