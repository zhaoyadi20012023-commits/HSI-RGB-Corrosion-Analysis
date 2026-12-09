
from pathlib import Path
import os
import re
import json
import warnings
from collections import Counter

import numpy as np
import pandas as pd
import joblib

from scipy.signal import savgol_filter
from scipy.stats import spearmanr

from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge, LinearRegression
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor, GradientBoostingRegressor
from sklearn.svm import SVR
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

DATA_ROOT = Path(os.environ.get("WEATHERING_STEEL_DATA_ROOT", Path.cwd())).resolve()
OUT_DIR = DATA_ROOT / "nested_time_grouped_5x4_outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
N_OUTER_SPLITS = 5
N_INNER_SPLITS = 4
N_VIP_BANDS = 8
N_VIP_RGB_FEATURES = 8
MIN_VIP_GAP_NM = 12.0
TIME_ONLY_RIDGE_ALPHA = 1e-6
RUN_SHAP = True
SHAP_BACKGROUND_SIZE = 40
SHAP_EXPLAIN_SIZE = 60

FULL_TABLE_CANDIDATES = [
    "features_clean_numeric.csv",
]

TARGET_CONFIGS = {
    "PAI": {
        "target_column": "PAI",
        "compact_candidates": [
            "features_model_input_PAI_PLS_reengineered_RGB_unchanged.csv",
            "features_model_input_PAI_PLS_interpretable_bands.csv",
            "features_model_input_PAI_compact_PLS.csv",
        ],
        "hsi_preprocess": "snv_sg_first_derivative",
        "pls_components": 3,
        "target_transform": "identity",
    },
    "CR": {
        "target_column": "corrosion_rate",
        "compact_candidates": [
            "features_model_input_corrosion_rate_PLS_reengineered_RGB_unchanged.csv",
            "features_model_input_corrosion_rate_PLS_interpretable_bands.csv",
            "features_model_input_corrosion_rate_compact_PLS.csv",
        ],
        "hsi_preprocess": "snv",
        "pls_components": 4,
        "target_transform": "identity",
    },
}

MODALITIES = [
    "RGB-only",
    "HSI-only",
    "HSI+RGB",
]

H_SINGLE_BAND_RE = re.compile(
    r"^hsi_mean_([0-9]+(?:p[0-9]+)?)nm$",
    re.IGNORECASE,
)


def read_csv_robust(path):
    last_error = None
    for encoding in ["utf-8-sig", "utf-8", "gb18030", "gbk"]:
        try:
            df = pd.read_csv(path, encoding=encoding, low_memory=False)
            df.columns = [str(c).strip() for c in df.columns]
            return df
        except Exception as exc:
            last_error = exc
    raise last_error


def candidate_roots():
    roots = []
    for root in [DATA_ROOT, Path.cwd(), Path("/root/autodl-tmp")]:
        try:
            root = root.resolve()
        except Exception:
            continue
        try:
            if root.exists() and root not in roots:
                roots.append(root)
        except OSError:
            continue
    return roots


def find_file(names):
    for root in candidate_roots():
        for name in names:
            direct = root / name
            if direct.exists():
                print("Found:", direct)
                return direct
    matches = []
    for root in candidate_roots():
        for name in names:
            matches.extend(root.rglob(name))
    clean = []
    out_resolved = OUT_DIR.resolve()
    for path in matches:
        resolved = path.resolve()
        if resolved == out_resolved or out_resolved in resolved.parents:
            continue
        clean.append(resolved)
    if clean:
        clean = sorted(set(clean), key=lambda p: (len(p.parts), str(p)))
        print("Found:", clean[0])
        return clean[0]
    raise FileNotFoundError("Cannot find any of these files:\n" + "\n".join(names))


def normalize_key_series(series):
    text = series.astype(str).str.strip()
    return text.str.replace(r"\.0$", "", regex=True)


def make_join_key(df, columns):
    parts = [normalize_key_series(df[c]) for c in columns]
    key = parts[0]
    for part in parts[1:]:
        key = key + "|" + part
    return key


def align_compact_to_full(full_df, compact_df, value_columns):
    key_options = [
        ["patch_id"],
        ["time_h", "sample", "row", "col"],
    ]
    for keys in key_options:
        if not all(k in full_df.columns for k in keys):
            continue
        if not all(k in compact_df.columns for k in keys):
            continue
        full_key = make_join_key(full_df, keys)
        compact_key = make_join_key(compact_df, keys)
        if compact_key.duplicated().any():
            continue
        if not full_key.isin(set(compact_key)).all():
            continue
        tmp = compact_df.copy()
        tmp["_join_key"] = compact_key
        aligned = (
            tmp.set_index("_join_key")[value_columns]
            .reindex(full_key)
            .reset_index(drop=True)
        )
        print("Aligned compact table by:", keys)
        return aligned
    if len(full_df) == len(compact_df):
        check_columns = [
            c for c in ["time_h", "sample", "row", "col"]
            if c in full_df.columns and c in compact_df.columns
        ]
        same_order = all(
            normalize_key_series(full_df[c]).equals(
                normalize_key_series(compact_df[c])
            )
            for c in check_columns
        )
        if same_order:
            print("Aligned compact table by row order.")
            return compact_df[value_columns].reset_index(drop=True)
    raise ValueError("Cannot align compact RGB table to full table.")


def parse_wavelength(column):
    match = H_SINGLE_BAND_RE.match(str(column))
    if match is None:
        return None
    return float(match.group(1).replace("p", "."))


def find_hsi_mean_bands(df):
    pairs = []
    for column in df.columns:
        wavelength = parse_wavelength(column)
        if wavelength is not None:
            pairs.append((column, wavelength))
    if len(pairs) < 10:
        raise ValueError("Too few hsi_mean_*nm bands were detected.")
    pairs = sorted(pairs, key=lambda item: item[1])
    columns = [p[0] for p in pairs]
    wavelengths = np.array([p[1] for p in pairs], dtype=float)
    print(
        f"Detected {len(columns)} HSI mean bands: "
        f"{wavelengths.min():.1f}-{wavelengths.max():.1f} nm"
    )
    return columns, wavelengths


def find_rgb_columns(compact_df):
    rgb_columns = []
    for column in compact_df.columns:
        if not str(column).lower().startswith("rgb_"):
            continue
        values = pd.to_numeric(compact_df[column], errors="coerce")
        if values.notna().mean() >= 0.50:
            rgb_columns.append(column)
    if not rgb_columns:
        raise ValueError("No RGB feature columns were detected.")
    return rgb_columns


def numeric_matrix(df, columns):
    X = (
        df.loc[:, columns]
        .apply(pd.to_numeric, errors="coerce")
        .to_numpy(dtype=float, copy=True)
    )
    X[~np.isfinite(X)] = np.nan
    return X


def fit_medians(X):
    X = np.asarray(X, dtype=float)
    med = np.zeros(X.shape[1], dtype=float)
    for j in range(X.shape[1]):
        col = X[:, j]
        col = col[np.isfinite(col)]
        med[j] = float(np.median(col)) if len(col) else 0.0
    return med


def fill_with_medians(X, medians):
    X = np.asarray(X, dtype=float).copy()
    bad = ~np.isfinite(X)
    if np.any(bad):
        X[bad] = np.take(medians, np.where(bad)[1])
    return np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)


def snv(X):
    mean = np.mean(X, axis=1, keepdims=True)
    std = np.std(X, axis=1, keepdims=True)
    std[(~np.isfinite(std)) | (std < 1e-12)] = 1.0
    return (X - mean) / std


def safe_savgol(X, wavelengths, deriv):
    n_bands = X.shape[1]
    window = min(11, n_bands)
    if window % 2 == 0:
        window -= 1
    if window < 5:
        if deriv == 0:
            return X.copy()
        delta = float(np.median(np.diff(wavelengths)))
        if not np.isfinite(delta) or delta <= 0:
            delta = 1.0
        return np.gradient(X, axis=1) / delta
    delta = float(np.median(np.diff(wavelengths)))
    if not np.isfinite(delta) or delta <= 0:
        delta = 1.0
    return savgol_filter(
        X,
        window_length=window,
        polyorder=2,
        deriv=deriv,
        delta=delta,
        axis=1,
        mode="interp",
    )


def preprocess_hsi(X, wavelengths, method):
    X = np.asarray(X, dtype=float)
    if method == "raw":
        out = X.copy()
    elif method == "snv":
        out = snv(X)
    elif method == "sg_first_derivative":
        out = safe_savgol(X, wavelengths, deriv=1)
    elif method == "snv_sg_first_derivative":
        out = safe_savgol(snv(X), wavelengths, deriv=1)
    else:
        raise ValueError(f"Unknown HSI preprocessing: {method}")
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


def target_forward(y, transform):
    y = np.asarray(y, dtype=float).reshape(-1)
    if transform == "identity":
        return y.copy()
    if transform == "log":
        if np.any(y <= 0):
            raise ValueError("Log target transform requires positive values.")
        return np.log(y)
    raise ValueError(f"Unknown target transform: {transform}")


def target_inverse(y, transform):
    y = np.asarray(y, dtype=float).reshape(-1)
    if transform == "identity":
        return y
    if transform == "log":
        return np.exp(np.clip(y, -30.0, 30.0))
    raise ValueError(f"Unknown target transform: {transform}")


def calculate_vip(pls):
    T = np.asarray(pls.x_scores_, dtype=float)
    W = np.asarray(pls.x_weights_, dtype=float)
    Q = np.asarray(pls.y_loadings_, dtype=float)
    p = W.shape[0]
    s = np.sum(T ** 2, axis=0) * np.sum(Q ** 2, axis=0)
    total_s = np.sum(s)
    if not np.isfinite(total_s) or total_s <= 1e-15:
        return np.zeros(p, dtype=float)
    w_norm = np.sum(W ** 2, axis=0)
    w_norm[w_norm <= 1e-15] = 1.0
    vip = np.sqrt(p * ((W ** 2 / w_norm) @ s) / total_s)
    return np.nan_to_num(vip, nan=0.0, posinf=0.0, neginf=0.0)


def select_vip_indices(vip, wavelengths):
    order = np.argsort(-vip)
    selected = []
    for idx in order:
        wl = wavelengths[idx]
        if all(
            abs(wl - wavelengths[old]) >= MIN_VIP_GAP_NM
            for old in selected
        ):
            selected.append(int(idx))
        if len(selected) >= N_VIP_BANDS:
            break
    if len(selected) < min(N_VIP_BANDS, len(vip)):
        for idx in order:
            idx = int(idx)
            if idx not in selected:
                selected.append(idx)
            if len(selected) >= min(N_VIP_BANDS, len(vip)):
                break
    return np.array(selected, dtype=int)


def nm_text(value):
    return f"{value:.1f}".replace(".", "p")


def interval_features(X_raw, wavelengths):
    intervals = [
        (400, 500),
        (500, 600),
        (600, 700),
        (700, 800),
        (800, 900),
        (900, 1000.1),
    ]
    data = {}
    for low, high in intervals:
        mask = (wavelengths >= low) & (wavelengths < high)
        if not np.any(mask):
            continue
        values = X_raw[:, mask]
        data[f"HSI_interval_{int(low)}_{int(high)}_mean"] = np.mean(
            values, axis=1
        )
        data[f"HSI_interval_{int(low)}_{int(high)}_std"] = np.std(
            values, axis=1
        )
    return pd.DataFrame(data)


def fit_transform_hsi_features(
    X_raw_all,
    train_idx,
    y_all,
    wavelengths,
    config,
):
    medians = fit_medians(X_raw_all[train_idx])
    X_filled_all = fill_with_medians(X_raw_all, medians)
    train_std = np.std(X_filled_all[train_idx], axis=0)
    keep = np.isfinite(train_std) & (train_std > 1e-12)
    if keep.sum() < 5:
        raise ValueError("Too few non-constant HSI bands.")
    X_keep_all = X_filled_all[:, keep]
    wavelengths_keep = wavelengths[keep]
    X_processed_all = preprocess_hsi(
        X_keep_all,
        wavelengths_keep,
        config["hsi_preprocess"],
    )
    y_pls = target_forward(
        y_all[train_idx],
        config["target_transform"],
    )
    n_components = int(
        min(
            config["pls_components"],
            X_processed_all[train_idx].shape[0] - 1,
            X_processed_all.shape[1],
        )
    )
    n_components = max(1, n_components)
    pls = PLSRegression(
        n_components=n_components,
        scale=True,
        max_iter=1000,
        tol=1e-6,
    )
    pls.fit(
        X_processed_all[train_idx],
        y_pls.reshape(-1, 1),
    )
    scores = pls.transform(X_processed_all)
    if scores.ndim == 1:
        scores = scores.reshape(-1, 1)
    features = {}
    for i in range(scores.shape[1]):
        features[f"HSI_PLS{i + 1}"] = scores[:, i]
    vip = calculate_vip(pls)
    vip_indices = select_vip_indices(vip, wavelengths_keep)
    for idx in vip_indices:
        features[
            f"HSI_VIP_raw_{nm_text(wavelengths_keep[idx])}nm"
        ] = X_keep_all[:, idx]
    hsi_df = pd.concat(
        [
            pd.DataFrame(features),
            interval_features(X_keep_all, wavelengths_keep),
        ],
        axis=1,
    )
    vip_table = pd.DataFrame(
        {
            "wavelength_nm": wavelengths_keep,
            "VIP": vip,
            "selected": False,
        }
    )
    vip_table.loc[vip_indices, "selected"] = True
    vip_table = vip_table.sort_values(
        "VIP",
        ascending=False,
    ).reset_index(drop=True)
    artifact = {
        "medians": medians,
        "keep_mask": keep,
        "wavelengths_keep": wavelengths_keep,
        "preprocess": config["hsi_preprocess"],
        "pls": pls,
        "vip": vip,
        "vip_indices": vip_indices,
        "feature_names": list(hsi_df.columns),
    }
    return hsi_df, artifact, vip_table


def make_feature_tables(hsi_df, rgb_df):
    return {
        "RGB-only": rgb_df.copy(),
        "HSI-only": hsi_df.copy(),
        "HSI+RGB": pd.concat([hsi_df, rgb_df], axis=1),
    }


def fit_transform_rgb_features(
    X_rgb_raw_all,
    rgb_feature_names,
    train_idx,
    y_all,
    config,
):
    medians = fit_medians(X_rgb_raw_all[train_idx])
    X_filled_all = fill_with_medians(X_rgb_raw_all, medians)
    train_std = np.std(X_filled_all[train_idx], axis=0)
    keep = np.isfinite(train_std) & (train_std > 1e-12)
    if keep.sum() < 2:
        raise ValueError("Too few non-constant RGB features.")
    X_keep_all = X_filled_all[:, keep]
    kept_names = np.asarray(rgb_feature_names, dtype=object)[keep]
    y_pls = target_forward(
        y_all[train_idx],
        config["target_transform"],
    )
    n_components = int(
        min(
            config["pls_components"],
            X_keep_all[train_idx].shape[0] - 1,
            X_keep_all.shape[1],
        )
    )
    n_components = max(1, n_components)
    pls = PLSRegression(
        n_components=n_components,
        scale=True,
        max_iter=1000,
        tol=1e-6,
    )
    pls.fit(
        X_keep_all[train_idx],
        y_pls.reshape(-1, 1),
    )
    scores = pls.transform(X_keep_all)
    if scores.ndim == 1:
        scores = scores.reshape(-1, 1)
    vip = calculate_vip(pls)
    selected = np.argsort(-vip)[:min(N_VIP_RGB_FEATURES, len(vip))]
    features = {}
    for i in range(scores.shape[1]):
        features[f"RGB_PLS{i + 1}"] = scores[:, i]
    for idx in selected:
        features[f"RGB_VIP_raw_{kept_names[idx]}"] = X_keep_all[:, idx]
    rgb_feature_df = pd.DataFrame(features)
    vip_table = pd.DataFrame(
        {
            "feature": kept_names,
            "VIP": vip,
            "selected": False,
        }
    )
    vip_table.loc[selected, "selected"] = True
    vip_table = vip_table.sort_values(
        "VIP",
        ascending=False,
    ).reset_index(drop=True)
    artifact = {
        "medians": medians,
        "keep_mask": keep,
        "kept_feature_names": kept_names,
        "pls": pls,
        "vip": vip,
        "selected_indices": selected,
        "feature_names": list(rgb_feature_df.columns),
    }
    return rgb_feature_df, artifact, vip_table


def make_param_grid(model_name, n_features, n_train):
    if model_name == "PLSR":
        max_components = max(1, min(n_features, n_train - 1))
        return [
            {"n_components": n}
            for n in [1, 2, 3, 4, 5]
            if n <= max_components
        ]
    if model_name == "RBF-SVR":
        return [
            {"C": c, "epsilon": e, "gamma": "scale"}
            for c in [1.0, 10.0, 100.0]
            for e in [0.01, 0.1]
        ]
    if model_name == "RF":
        return [
            {
                "n_estimators": 300,
                "max_features": mf,
                "min_samples_leaf": leaf,
            }
            for mf in [0.5, 1.0]
            for leaf in [1, 2]
        ]
    if model_name == "ET":
        return [
            {
                "n_estimators": 300,
                "max_features": mf,
                "min_samples_leaf": leaf,
            }
            for mf in [0.5, 1.0]
            for leaf in [1, 2]
        ]
    if model_name == "GBR":
        return [
            {
                "n_estimators": n,
                "learning_rate": lr,
                "max_depth": depth,
                "min_samples_leaf": 2,
            }
            for n in [100, 300]
            for lr in [0.03, 0.1]
            for depth in [2, 3]
        ]
    raise ValueError(f"Unknown model: {model_name}")


def make_regression_model(model_name, params):
    if model_name == "PLSR":
        estimator = PLSRegression(
            n_components=int(params["n_components"]),
            scale=True,
            max_iter=1000,
            tol=1e-6,
        )
        return Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("model", estimator),
            ]
        )
    if model_name == "RBF-SVR":
        estimator = SVR(
            kernel="rbf",
            C=float(params["C"]),
            epsilon=float(params["epsilon"]),
            gamma=params["gamma"],
        )
        return Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("model", estimator),
            ]
        )
    if model_name == "RF":
        estimator = RandomForestRegressor(
            n_estimators=int(params["n_estimators"]),
            max_features=params["max_features"],
            min_samples_leaf=int(params["min_samples_leaf"]),
            random_state=RANDOM_STATE,
            n_jobs=1,
        )
        return Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("model", estimator),
            ]
        )
    if model_name == "ET":
        estimator = ExtraTreesRegressor(
            n_estimators=int(params["n_estimators"]),
            max_features=params["max_features"],
            min_samples_leaf=int(params["min_samples_leaf"]),
            random_state=RANDOM_STATE,
            n_jobs=1,
        )
        return Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("model", estimator),
            ]
        )
    if model_name == "GBR":
        estimator = GradientBoostingRegressor(
            n_estimators=int(params["n_estimators"]),
            learning_rate=float(params["learning_rate"]),
            max_depth=int(params["max_depth"]),
            min_samples_leaf=int(params["min_samples_leaf"]),
            loss="huber",
            random_state=RANDOM_STATE,
        )
        return Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("model", estimator),
            ]
        )
    raise ValueError(f"Unknown model: {model_name}")


def safe_corr(y_true, y_pred, kind):
    y_true = np.asarray(y_true, dtype=float).reshape(-1)
    y_pred = np.asarray(y_pred, dtype=float).reshape(-1)
    if (
        len(y_true) < 2
        or np.std(y_true) < 1e-12
        or np.std(y_pred) < 1e-12
    ):
        return np.nan
    if kind == "pearson":
        return float(np.corrcoef(y_true, y_pred)[0, 1])
    if kind == "spearman":
        return float(spearmanr(y_true, y_pred).statistic)
    raise ValueError(kind)


def metrics(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float).reshape(-1)
    y_pred = np.asarray(y_pred, dtype=float).reshape(-1)
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    mape = float(
        np.mean(
            np.abs(
                (y_true - y_pred)
                / np.maximum(np.abs(y_true), 1e-12)
            )
        )
        * 100.0
    )
    return {
        "R2": float(r2_score(y_true, y_pred)),
        "RMSE": rmse,
        "MAE": mae,
        "MAPE_percent": mape,
        "Pearson_r": safe_corr(y_true, y_pred, "pearson"),
        "Spearman_rho": safe_corr(y_true, y_pred, "spearman"),
    }


def validate_timepoint_targets(df, y, target_name):
    check = pd.DataFrame(
        {
            "time_h": pd.to_numeric(df["time_h"], errors="raise"),
            "target": np.asarray(y, dtype=float),
        }
    )
    grouped = check.groupby("time_h")["target"].agg(["min", "max", "mean"])
    tolerance = np.maximum(1e-8, np.abs(grouped["mean"]) * 1e-6)
    inconsistent = (grouped["max"] - grouped["min"]) > tolerance
    if inconsistent.any():
        bad_times = grouped.index[inconsistent].tolist()
        raise ValueError(
            f"{target_name} is not constant within exposure time: {bad_times}"
        )


def aggregate_to_timepoint(df, row_indices, y_true, y_pred):
    metadata = df.iloc[row_indices][["time_h"]].reset_index(drop=True)
    if "sample" in df.columns:
        metadata["sample"] = (
            df.iloc[row_indices]["sample"].astype(str).to_numpy()
        )
    table = metadata[["time_h"]].copy()
    table["True_Values"] = np.asarray(y_true, dtype=float).reshape(-1)
    table["Predicted_Values"] = np.asarray(y_pred, dtype=float).reshape(-1)
    result = (
        table.groupby("time_h", as_index=False)
        .agg(
            True_Values=("True_Values", "mean"),
            Predicted_Values=("Predicted_Values", "mean"),
            n_patches=("True_Values", "size"),
        )
    )
    if "sample" in metadata.columns:
        sample_counts = (
            metadata.groupby("time_h")["sample"]
            .nunique()
            .rename("n_samples")
            .reset_index()
        )
        result = result.merge(sample_counts, on="time_h", how="left")
    result["Residual_True_minus_Predicted"] = (
        result["True_Values"] - result["Predicted_Values"]
    )
    return result.sort_values("time_h").reset_index(drop=True)


def make_time_group_folds(df, n_splits):
    groups = pd.to_numeric(
        df["time_h"],
        errors="raise",
    ).to_numpy(dtype=float)
    unique_groups = np.unique(groups)
    if len(unique_groups) < n_splits:
        raise ValueError(
            f"Only {len(unique_groups)} exposure times are available "
            f"for {n_splits}-fold grouped CV."
        )
    splitter = GroupKFold(n_splits=n_splits)
    row_fold = np.full(len(df), -1, dtype=int)
    for fold, (_, test_idx) in enumerate(
        splitter.split(np.zeros(len(df)), groups=groups)
    ):
        row_fold[test_idx] = fold
    if np.any(row_fold < 0):
        raise RuntimeError("Some observations were not assigned to an outer fold.")
    assignment = df[
        [
            c for c in ["patch_id", "time_h", "sample", "row", "col"]
            if c in df.columns
        ]
    ].copy()
    assignment.insert(0, "row_index", np.arange(len(df)))
    assignment["outer_test_fold"] = row_fold + 1
    return row_fold, assignment


def make_inner_time_splits(df, outer_train_idx):
    groups = pd.to_numeric(
        df.iloc[outer_train_idx]["time_h"],
        errors="raise",
    ).to_numpy(dtype=float)
    if len(np.unique(groups)) < N_INNER_SPLITS:
        raise ValueError(
            f"Fewer than {N_INNER_SPLITS} exposure times remain "
            "in an outer training fold."
        )
    splitter = GroupKFold(n_splits=N_INNER_SPLITS)
    splits = []
    for local_train, local_valid in splitter.split(
        np.zeros(len(outer_train_idx)),
        groups=groups,
    ):
        splits.append(
            (
                outer_train_idx[local_train],
                outer_train_idx[local_valid],
            )
        )
    return splits


def decorate_timepoint_table(
    table,
    target_name,
    modality,
    model_name,
    fold,
    split,
):
    out = table.copy()
    out.insert(0, "target", target_name)
    out.insert(1, "modality", modality)
    out.insert(2, "model", model_name)
    out.insert(3, "fold", int(fold))
    out.insert(4, "split", split)
    return out


def make_patch_prediction_table(
    df,
    row_indices,
    y_true,
    y_pred,
    target_name,
    modality,
    model_name,
    fold,
    split,
):
    columns = [
        c for c in ["patch_id", "time_h", "sample", "row", "col"]
        if c in df.columns
    ]
    out = df.iloc[row_indices][columns].reset_index(drop=True).copy()
    out.insert(0, "target", target_name)
    out.insert(1, "modality", modality)
    out.insert(2, "model", model_name)
    out.insert(3, "fold", int(fold))
    out.insert(4, "split", split)
    out["True_Values"] = np.asarray(y_true, dtype=float).reshape(-1)
    out["Predicted_Values"] = np.asarray(y_pred, dtype=float).reshape(-1)
    out["Residual_True_minus_Predicted"] = (
        out["True_Values"] - out["Predicted_Values"]
    )
    return out


def make_prediction_frame(df, row_indices, y, pred):
    return pd.DataFrame(
        {
            "time_h": pd.to_numeric(
                df.iloc[row_indices]["time_h"],
                errors="raise",
            ).to_numpy(dtype=float),
            "True_Values": np.asarray(y, dtype=float).reshape(-1),
            "Predicted_Values": np.asarray(pred, dtype=float).reshape(-1),
        }
    )


def tune_one_model(
    model_name,
    modality,
    inner_cache,
    y,
    y_model,
    target_transform,
    n_features,
    n_train,
    full_df,
):
    candidate_rows = []
    best_params = None
    best_metrics = None
    best_rmse = np.inf

    for params in make_param_grid(model_name, n_features, n_train):
        prediction_parts = []
        failed = None

        for inner_train_idx, inner_valid_idx, feature_tables in inner_cache:
            X_all = feature_tables[modality]
            model = make_regression_model(model_name, params)
            try:
                model.fit(
                    X_all.iloc[inner_train_idx],
                    y_model[inner_train_idx],
                )
                pred = target_inverse(
                    model.predict(X_all.iloc[inner_valid_idx]),
                    target_transform,
                )
                prediction_parts.append(
                    make_prediction_frame(
                        full_df,
                        inner_valid_idx,
                        y[inner_valid_idx],
                        pred,
                    )
                )
            except Exception as exc:
                failed = repr(exc)
                break

        if failed is not None or not prediction_parts:
            candidate_rows.append(
                {
                    "model": model_name,
                    "modality": modality,
                    "params": json.dumps(params, sort_keys=True),
                    "inner_timepoint_RMSE": np.nan,
                    "inner_timepoint_MAE": np.nan,
                    "inner_timepoint_R2": np.nan,
                    "error": failed or "No validation predictions.",
                }
            )
            continue

        inner_predictions = pd.concat(
            prediction_parts,
            ignore_index=True,
        )
        inner_timepoint = (
            inner_predictions.groupby("time_h", as_index=False)
            .agg(
                True_Values=("True_Values", "mean"),
                Predicted_Values=("Predicted_Values", "mean"),
                n_patches=("True_Values", "size"),
            )
        )
        score = metrics(
            inner_timepoint["True_Values"],
            inner_timepoint["Predicted_Values"],
        )
        candidate_rows.append(
            {
                "model": model_name,
                "modality": modality,
                "params": json.dumps(params, sort_keys=True),
                "inner_timepoint_RMSE": score["RMSE"],
                "inner_timepoint_MAE": score["MAE"],
                "inner_timepoint_R2": score["R2"],
                "n_inner_timepoints": int(
                    inner_timepoint["time_h"].nunique()
                ),
                "error": "",
            }
        )
        if score["RMSE"] < best_rmse:
            best_rmse = score["RMSE"]
            best_params = params.copy()
            best_metrics = score

    if best_params is None:
        raise RuntimeError(
            f"No valid inner-CV candidate for {modality}/{model_name}."
        )

    return best_params, best_metrics, candidate_rows


def find_ols_hsi_band(hsi_columns, wavelengths, target_wavelength=406.7):
    index = int(np.argmin(np.abs(wavelengths - target_wavelength)))
    if abs(float(wavelengths[index]) - target_wavelength) > 2.0:
        raise ValueError(
            f"No HSI band close enough to {target_wavelength} nm."
        )
    return hsi_columns[index], float(wavelengths[index])


def find_rgb_r_hist_bin06(rgb_columns):
    matches = []
    for column in rgb_columns:
        tokens = re.findall(r"[a-z]+|[0-9]+", str(column).lower())
        has_red = ("r" in tokens) or ("red" in tokens)
        has_bin06 = (
            ("bin" in tokens and ("06" in tokens or "6" in tokens))
            or ("bin06" in "".join(tokens))
        )
        if has_red and has_bin06:
            matches.append(column)
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        exact = [
            c for c in matches
            if "bin06" in re.sub(r"[^a-z0-9]", "", str(c).lower())
        ]
        if len(exact) == 1:
            return exact[0]
        raise ValueError(
            "Multiple RGB red-channel histogram bin-06 features were found: "
            + ", ".join(matches)
        )
    raise ValueError(
        "The RGB red-channel histogram bin-06 feature was not found."
    )


def run_baseline_cv(
    target_name,
    y,
    full_df,
    row_fold,
    hsi_columns,
    wavelengths,
    rgb_df,
    rgb_columns,
):
    rows = []
    prediction_tables = []
    times = pd.to_numeric(
        full_df["time_h"],
        errors="raise",
    ).to_numpy(dtype=float)

    ols_feature_name = None
    ols_feature_values = None

    try:
        if target_name == "PAI":
            ols_feature_name, _ = find_ols_hsi_band(
                hsi_columns,
                wavelengths,
                406.7,
            )
            ols_feature_values = pd.to_numeric(
                full_df[ols_feature_name],
                errors="coerce",
            ).to_numpy(dtype=float)
        elif target_name == "CR":
            original_name = find_rgb_r_hist_bin06(rgb_columns)
            ols_feature_name = f"RGB__{original_name}"
            ols_feature_values = pd.to_numeric(
                rgb_df[ols_feature_name],
                errors="coerce",
            ).to_numpy(dtype=float)
    except Exception as exc:
        print(f"OLS baseline feature unavailable for {target_name}: {exc}")

    for fold_zero in range(N_OUTER_SPLITS):
        fold = fold_zero + 1
        test_idx = np.flatnonzero(row_fold == fold_zero)
        train_idx = np.flatnonzero(row_fold != fold_zero)

        train_time_table = (
            pd.DataFrame(
                {
                    "time_h": times[train_idx],
                    "target": y[train_idx],
                }
            )
            .drop_duplicates("time_h")
            .sort_values("time_h")
        )
        time_model = Ridge(alpha=TIME_ONLY_RIDGE_ALPHA)
        time_model.fit(
            train_time_table[["time_h"]],
            train_time_table["target"],
        )
        test_time_values = np.sort(np.unique(times[test_idx]))
        time_predictions = time_model.predict(
            pd.DataFrame({"time_h": test_time_values})
        )
        time_baseline = pd.DataFrame(
            {
                "time_h": test_time_values,
                "True_Values": [
                    float(np.mean(y[test_idx][times[test_idx] == t]))
                    for t in test_time_values
                ],
                "Predicted_Values": np.asarray(
                    time_predictions
                ).reshape(-1),
                "n_patches": [
                    int(np.sum(times[test_idx] == t))
                    for t in test_time_values
                ],
            }
        )
        time_baseline = decorate_timepoint_table(
            time_baseline,
            target_name,
            "Time-only",
            "Ridge",
            fold,
            "Test_OOF",
        )
        score = metrics(
            time_baseline["True_Values"],
            time_baseline["Predicted_Values"],
        )
        rows.append(
            {
                "target": target_name,
                "baseline": "Time-only Ridge",
                "fold": fold,
                "feature": "time_h",
                **{f"Test_Timepoint_{k}": v for k, v in score.items()},
                "error": "",
            }
        )
        prediction_tables.append(time_baseline)

        if ols_feature_values is not None:
            x_train = ols_feature_values[train_idx].reshape(-1, 1)
            x_test = ols_feature_values[test_idx].reshape(-1, 1)
            imputer = SimpleImputer(strategy="median")
            x_train = imputer.fit_transform(x_train)
            x_test = imputer.transform(x_test)
            ols_model = LinearRegression()
            ols_model.fit(x_train, y[train_idx])
            pred = ols_model.predict(x_test)
            ols_timepoint = aggregate_to_timepoint(
                full_df,
                test_idx,
                y[test_idx],
                pred,
            )
            ols_timepoint = decorate_timepoint_table(
                ols_timepoint,
                target_name,
                "Single-feature",
                "OLS",
                fold,
                "Test_OOF",
            )
            score = metrics(
                ols_timepoint["True_Values"],
                ols_timepoint["Predicted_Values"],
            )
            rows.append(
                {
                    "target": target_name,
                    "baseline": "Single-feature OLS",
                    "fold": fold,
                    "feature": ols_feature_name,
                    **{f"Test_Timepoint_{k}": v for k, v in score.items()},
                    "error": "",
                }
            )
            prediction_tables.append(ols_timepoint)

    baseline_predictions = (
        pd.concat(prediction_tables, ignore_index=True)
        if prediction_tables
        else pd.DataFrame()
    )
    baseline_metrics = pd.DataFrame(rows)
    return baseline_metrics, baseline_predictions


def summarize_nested_models(timepoint_predictions, outer_metrics):
    summary_rows = []
    keys = ["target", "modality", "model"]
    for target_name, modality, model_name in (
        timepoint_predictions[keys]
        .drop_duplicates()
        .itertuples(index=False, name=None)
    ):
        panel = timepoint_predictions[
            (timepoint_predictions["target"] == target_name)
            & (timepoint_predictions["modality"] == modality)
            & (timepoint_predictions["model"] == model_name)
        ]
        test_panel = panel[panel["split"] == "Test_OOF"].copy()
        train_panel = panel[panel["split"] == "Train_in_sample"].copy()
        test_panel = test_panel.sort_values("time_h")
        if test_panel["time_h"].duplicated().any():
            raise RuntimeError(
                f"Duplicate OOF timepoint predictions: "
                f"{target_name}/{modality}/{model_name}"
            )
        oof_score = metrics(
            test_panel["True_Values"],
            test_panel["Predicted_Values"],
        )
        train_score = metrics(
            train_panel["True_Values"],
            train_panel["Predicted_Values"],
        )
        fold_panel = outer_metrics[
            (outer_metrics["target"] == target_name)
            & (outer_metrics["modality"] == modality)
            & (outer_metrics["model"] == model_name)
            & (outer_metrics["error"] == "")
        ]
        params_counter = Counter(
            fold_panel["best_params"].dropna().astype(str).tolist()
        )
        common_params = (
            params_counter.most_common(1)[0][0]
            if params_counter
            else "{}"
        )
        summary_rows.append(
            {
                "target": target_name,
                "modality": modality,
                "model": model_name,
                "n_outer_folds": int(fold_panel["fold"].nunique()),
                "n_OOF_timepoints": int(test_panel["time_h"].nunique()),
                "OOF_Timepoint_R2": oof_score["R2"],
                "OOF_Timepoint_RMSE": oof_score["RMSE"],
                "OOF_Timepoint_MAE": oof_score["MAE"],
                "OOF_Timepoint_MAPE_percent": oof_score["MAPE_percent"],
                "OOF_Timepoint_Pearson_r": oof_score["Pearson_r"],
                "OOF_Timepoint_Spearman_rho": oof_score["Spearman_rho"],
                "Repeated_Train_Timepoint_R2": train_score["R2"],
                "Repeated_Train_Timepoint_RMSE": train_score["RMSE"],
                "Fold_Test_Timepoint_R2_mean": (
                    fold_panel["Test_Timepoint_R2"].mean()
                ),
                "Fold_Test_Timepoint_R2_std": (
                    fold_panel["Test_Timepoint_R2"].std()
                ),
                "Fold_Test_Timepoint_RMSE_mean": (
                    fold_panel["Test_Timepoint_RMSE"].mean()
                ),
                "Fold_Test_Timepoint_RMSE_std": (
                    fold_panel["Test_Timepoint_RMSE"].std()
                ),
                "modal_best_params": common_params,
            }
        )
    return (
        pd.DataFrame(summary_rows)
        .sort_values(
            [
                "target",
                "OOF_Timepoint_RMSE",
                "OOF_Timepoint_R2",
            ],
            ascending=[True, True, False],
        )
        .reset_index(drop=True)
    )


def export_best_model_files(
    target_name,
    target_dir,
    summary_df,
    timepoint_predictions,
    patch_predictions,
):
    target_summary = (
        summary_df[summary_df["target"] == target_name]
        .sort_values(
            ["OOF_Timepoint_RMSE", "OOF_Timepoint_R2"],
            ascending=[True, False],
        )
    )
    if target_summary.empty:
        raise RuntimeError(f"No valid model results for {target_name}.")
    best_row = target_summary.iloc[0]
    best_modality = str(best_row["modality"])
    best_model = str(best_row["model"])

    best_timepoints = timepoint_predictions[
        (timepoint_predictions["target"] == target_name)
        & (timepoint_predictions["modality"] == best_modality)
        & (timepoint_predictions["model"] == best_model)
    ].copy()

    best_patch = patch_predictions[
        (patch_predictions["target"] == target_name)
        & (patch_predictions["modality"] == best_modality)
        & (patch_predictions["model"] == best_model)
        & (patch_predictions["split"] == "Test_OOF")
    ].copy()

    train_points = best_timepoints[
        best_timepoints["split"] == "Train_in_sample"
    ].copy()
    test_points = best_timepoints[
        best_timepoints["split"] == "Test_OOF"
    ].copy()

    train_mean = (
        train_points.groupby("time_h", as_index=False)
        .agg(
            Train_True_Values=("True_Values", "mean"),
            Train_Predicted_Mean=("Predicted_Values", "mean"),
            Train_Predicted_STD=("Predicted_Values", "std"),
            n_training_folds=("fold", "nunique"),
        )
    )
    test_wide = test_points[
        [
            "time_h",
            "fold",
            "True_Values",
            "Predicted_Values",
        ]
    ].rename(
        columns={
            "fold": "Test_Fold",
            "True_Values": "Test_True_Values",
            "Predicted_Values": "Test_Predicted_OOF",
        }
    )
    origin_wide = train_mean.merge(
        test_wide,
        on="time_h",
        how="outer",
        validate="one_to_one",
    )
    origin_wide.insert(0, "target", target_name)
    origin_wide.insert(1, "selected_modality", best_modality)
    origin_wide.insert(2, "selected_model", best_model)

    best_timepoints.to_csv(
        target_dir / "BEST_nested_5x4_timepoint_predictions_long.csv",
        index=False,
        encoding="utf-8-sig",
    )
    best_patch.to_csv(
        target_dir / "BEST_nested_5x4_patch_OOF_predictions.csv",
        index=False,
        encoding="utf-8-sig",
    )
    origin_wide.to_csv(
        target_dir / "BEST_nested_5x4_Origin_timepoint_wide.csv",
        index=False,
        encoding="utf-8-sig",
    )
    best_summary = pd.DataFrame(
        [
            {
                **best_row.to_dict(),
                "selected_modality": best_modality,
                "selected_model": best_model,
            }
        ]
    )
    best_summary.to_csv(
        target_dir / "BEST_nested_5x4_model_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )
    return best_summary.iloc[0], origin_wide


def run_shap_analysis(model, X, target_name, target_transform, output_dir):
    if not RUN_SHAP:
        return
    try:
        import shap
    except Exception as exc:
        print(f"SHAP skipped for {target_name}: {exc}")
        return
    if len(X) < 5:
        print(f"SHAP skipped for {target_name}: insufficient observations.")
        return
    rng = np.random.default_rng(RANDOM_STATE)
    background_size = min(SHAP_BACKGROUND_SIZE, len(X))
    explain_size = min(SHAP_EXPLAIN_SIZE, len(X))
    background_idx = rng.choice(len(X), size=background_size, replace=False)
    explain_idx = rng.choice(len(X), size=explain_size, replace=False)
    background = X.iloc[background_idx].copy()
    explain_data = X.iloc[explain_idx].copy()
    columns = list(X.columns)

    def predict_function(values):
        frame = pd.DataFrame(
            np.asarray(values, dtype=float),
            columns=columns,
        )
        return target_inverse(
            model.predict(frame),
            target_transform,
        )

    try:
        explainer = shap.PermutationExplainer(
            predict_function,
            background,
        )
        shap_values = explainer(
            explain_data,
            max_evals=max(2 * len(columns) + 1, 100),
        )
        values = np.asarray(shap_values.values, dtype=float)
        importance = pd.DataFrame(
            {
                "feature": columns,
                "mean_abs_SHAP": np.mean(np.abs(values), axis=0),
                "mean_SHAP": np.mean(values, axis=0),
            }
        ).sort_values(
            "mean_abs_SHAP",
            ascending=False,
        )
        importance.to_csv(
            output_dir / "SHAP_feature_importance.csv",
            index=False,
            encoding="utf-8-sig",
        )
        plt.figure()
        shap.summary_plot(
            shap_values,
            explain_data,
            show=False,
        )
        plt.tight_layout()
        plt.savefig(
            output_dir / "SHAP_summary.png",
            dpi=300,
            bbox_inches="tight",
        )
        plt.close()
    except Exception as exc:
        print(f"SHAP failed for {target_name}: {exc}")


def run_nested_time_grouped_cv():
    print("=" * 90)
    print("Nested time-grouped cross-validation")
    print("Outer folds:", N_OUTER_SPLITS)
    print("Inner folds:", N_INNER_SPLITS)
    print("Model input modalities:", MODALITIES)
    print("=" * 90)

    full_path = find_file(FULL_TABLE_CANDIDATES)
    full_df = read_csv_robust(full_path).reset_index(drop=True)

    required_columns = [
        "time_h",
        "sample",
        "PAI",
        "corrosion_rate",
    ]
    missing_columns = [
        c for c in required_columns if c not in full_df.columns
    ]
    if missing_columns:
        raise KeyError(
            "Missing required columns: " + ", ".join(missing_columns)
        )

    for column in ["time_h", "PAI", "corrosion_rate"]:
        full_df[column] = pd.to_numeric(
            full_df[column],
            errors="raise",
        )

    hsi_columns, wavelengths = find_hsi_mean_bands(full_df)
    row_fold, fold_assignment = make_time_group_folds(
        full_df,
        N_OUTER_SPLITS,
    )
    fold_assignment.to_csv(
        OUT_DIR / "outer_time_group_fold_assignment.csv",
        index=False,
        encoding="utf-8-sig",
    )

    fold_summary = (
        fold_assignment.groupby("outer_test_fold", as_index=False)
        .agg(
            n_test_patches=("row_index", "size"),
            n_test_timepoints=("time_h", "nunique"),
        )
    )
    total_times = full_df["time_h"].nunique()
    fold_summary["n_train_timepoints"] = (
        total_times - fold_summary["n_test_timepoints"]
    )
    fold_summary.to_csv(
        OUT_DIR / "outer_fold_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )

    all_timepoint_predictions = []
    all_patch_predictions = []
    all_outer_metrics = []
    all_inner_tuning = []
    all_baseline_metrics = []
    all_baseline_predictions = []

    for target_name, config in TARGET_CONFIGS.items():
        print("\n" + "=" * 90)
        print("Target:", target_name)
        print("=" * 90)

        target_dir = OUT_DIR / target_name
        target_dir.mkdir(parents=True, exist_ok=True)

        y = full_df[config["target_column"]].to_numpy(dtype=float)
        validate_timepoint_targets(full_df, y, target_name)
        y_model = target_forward(y, config["target_transform"])

        compact_path = find_file(config["compact_candidates"])
        compact_df = read_csv_robust(compact_path)
        rgb_columns = find_rgb_columns(compact_df)
        rgb_aligned = align_compact_to_full(
            full_df,
            compact_df,
            rgb_columns,
        )
        rgb_raw_df = rgb_aligned.apply(
            pd.to_numeric,
            errors="coerce",
        )
        rgb_raw_df.columns = [f"RGB__{c}" for c in rgb_raw_df.columns]
        X_rgb_raw = numeric_matrix(
            rgb_raw_df,
            list(rgb_raw_df.columns),
        )

        X_hsi_raw = numeric_matrix(full_df, hsi_columns)

        baseline_metrics, baseline_predictions = run_baseline_cv(
            target_name,
            y,
            full_df,
            row_fold,
            hsi_columns,
            wavelengths,
            rgb_raw_df,
            rgb_columns,
        )

        target_timepoint_tables = []
        target_patch_tables = []
        target_outer_metric_rows = []
        target_tuning_rows = []

        for fold_zero in range(N_OUTER_SPLITS):
            fold = fold_zero + 1
            outer_test_idx = np.flatnonzero(row_fold == fold_zero)
            outer_train_idx = np.flatnonzero(row_fold != fold_zero)

            outer_train_times = np.unique(
                full_df.iloc[outer_train_idx]["time_h"].to_numpy()
            )
            outer_test_times = np.unique(
                full_df.iloc[outer_test_idx]["time_h"].to_numpy()
            )

            print(
                f"\nOuter fold {fold}: "
                f"train times={len(outer_train_times)}, "
                f"test times={len(outer_test_times)}, "
                f"train patches={len(outer_train_idx)}, "
                f"test patches={len(outer_test_idx)}"
            )

            inner_splits = make_inner_time_splits(
                full_df,
                outer_train_idx,
            )

            inner_cache = []
            for inner_train_idx, inner_valid_idx in inner_splits:
                hsi_inner_df, _, _ = fit_transform_hsi_features(
                    X_hsi_raw,
                    inner_train_idx,
                    y,
                    wavelengths,
                    config,
                )
                rgb_inner_df, _, _ = fit_transform_rgb_features(
                    X_rgb_raw,
                    list(rgb_raw_df.columns),
                    inner_train_idx,
                    y,
                    config,
                )
                inner_feature_tables = make_feature_tables(
                    hsi_inner_df,
                    rgb_inner_df,
                )
                inner_cache.append(
                    (
                        inner_train_idx,
                        inner_valid_idx,
                        inner_feature_tables,
                    )
                )

            hsi_outer_df, _, vip_outer = fit_transform_hsi_features(
                X_hsi_raw,
                outer_train_idx,
                y,
                wavelengths,
                config,
            )
            rgb_outer_df, _, vip_rgb_outer = fit_transform_rgb_features(
                X_rgb_raw,
                list(rgb_raw_df.columns),
                outer_train_idx,
                y,
                config,
            )
            vip_outer.to_csv(
                target_dir / f"outer_fold_{fold}_HSI_PLS_VIP_train_only.csv",
                index=False,
                encoding="utf-8-sig",
            )
            vip_rgb_outer.to_csv(
                target_dir / f"outer_fold_{fold}_RGB_PLS_VIP_train_only.csv",
                index=False,
                encoding="utf-8-sig",
            )
            outer_feature_tables = make_feature_tables(
                hsi_outer_df,
                rgb_outer_df,
            )

            for modality in MODALITIES:
                X_outer_all = outer_feature_tables[modality]
                n_features = X_outer_all.shape[1]

                for model_name in [
                    "PLSR",
                    "RBF-SVR",
                    "RF",
                    "ET",
                    "GBR",
                ]:
                    best_params, inner_best_metrics, candidate_rows = (
                        tune_one_model(
                            model_name,
                            modality,
                            inner_cache,
                            y,
                            y_model,
                            config["target_transform"],
                            n_features,
                            len(outer_train_idx),
                            full_df,
                        )
                    )

                    for row in candidate_rows:
                        row.update(
                            {
                                "target": target_name,
                                "outer_fold": fold,
                            }
                        )
                    target_tuning_rows.extend(candidate_rows)

                    model = make_regression_model(
                        model_name,
                        best_params,
                    )
                    model.fit(
                        X_outer_all.iloc[outer_train_idx],
                        y_model[outer_train_idx],
                    )

                    pred_train = target_inverse(
                        model.predict(
                            X_outer_all.iloc[outer_train_idx]
                        ),
                        config["target_transform"],
                    )
                    pred_test = target_inverse(
                        model.predict(
                            X_outer_all.iloc[outer_test_idx]
                        ),
                        config["target_transform"],
                    )

                    train_timepoint = aggregate_to_timepoint(
                        full_df,
                        outer_train_idx,
                        y[outer_train_idx],
                        pred_train,
                    )
                    test_timepoint = aggregate_to_timepoint(
                        full_df,
                        outer_test_idx,
                        y[outer_test_idx],
                        pred_test,
                    )

                    target_timepoint_tables.append(
                        decorate_timepoint_table(
                            train_timepoint,
                            target_name,
                            modality,
                            model_name,
                            fold,
                            "Train_in_sample",
                        )
                    )
                    target_timepoint_tables.append(
                        decorate_timepoint_table(
                            test_timepoint,
                            target_name,
                            modality,
                            model_name,
                            fold,
                            "Test_OOF",
                        )
                    )

                    target_patch_tables.append(
                        make_patch_prediction_table(
                            full_df,
                            outer_test_idx,
                            y[outer_test_idx],
                            pred_test,
                            target_name,
                            modality,
                            model_name,
                            fold,
                            "Test_OOF",
                        )
                    )

                    test_score = metrics(
                        test_timepoint["True_Values"],
                        test_timepoint["Predicted_Values"],
                    )
                    train_score = metrics(
                        train_timepoint["True_Values"],
                        train_timepoint["Predicted_Values"],
                    )

                    target_outer_metric_rows.append(
                        {
                            "target": target_name,
                            "fold": fold,
                            "modality": modality,
                            "model": model_name,
                            "n_features": n_features,
                            "n_train_timepoints": len(outer_train_times),
                            "n_test_timepoints": len(outer_test_times),
                            "n_train_patches": len(outer_train_idx),
                            "n_test_patches": len(outer_test_idx),
                            "best_params": json.dumps(
                                best_params,
                                sort_keys=True,
                            ),
                            "inner_best_timepoint_RMSE": (
                                inner_best_metrics["RMSE"]
                            ),
                            **{
                                f"Train_Timepoint_{k}": v
                                for k, v in train_score.items()
                            },
                            **{
                                f"Test_Timepoint_{k}": v
                                for k, v in test_score.items()
                            },
                            "error": "",
                        }
                    )

                    print(
                        f"  {modality:<10} {model_name:<8} "
                        f"inner RMSE={inner_best_metrics['RMSE']:.4f} "
                        f"outer OOF RMSE={test_score['RMSE']:.4f}"
                    )

        target_timepoint_df = pd.concat(
            target_timepoint_tables,
            ignore_index=True,
        )
        target_patch_df = pd.concat(
            target_patch_tables,
            ignore_index=True,
        )
        target_outer_metrics_df = pd.DataFrame(
            target_outer_metric_rows
        )
        target_tuning_df = pd.DataFrame(target_tuning_rows)

        target_summary_df = summarize_nested_models(
            target_timepoint_df,
            target_outer_metrics_df,
        )

        target_timepoint_df.to_csv(
            target_dir / "ALL_models_nested_5x4_timepoint_predictions.csv",
            index=False,
            encoding="utf-8-sig",
        )
        target_patch_df.to_csv(
            target_dir / "ALL_models_nested_5x4_patch_OOF_predictions.csv",
            index=False,
            encoding="utf-8-sig",
        )
        target_outer_metrics_df.to_csv(
            target_dir / "ALL_models_nested_5x4_outer_metrics.csv",
            index=False,
            encoding="utf-8-sig",
        )
        target_tuning_df.to_csv(
            target_dir / "ALL_models_nested_5x4_inner_tuning.csv",
            index=False,
            encoding="utf-8-sig",
        )
        target_summary_df.to_csv(
            target_dir / "ALL_models_nested_5x4_summary.csv",
            index=False,
            encoding="utf-8-sig",
        )

        best_row, origin_wide = export_best_model_files(
            target_name,
            target_dir,
            target_summary_df,
            target_timepoint_df,
            target_patch_df,
        )

        all_timepoint_predictions.append(target_timepoint_df)
        all_patch_predictions.append(target_patch_df)
        all_outer_metrics.append(target_outer_metrics_df)
        all_inner_tuning.append(target_tuning_df)
        all_baseline_metrics.append(baseline_metrics)
        all_baseline_predictions.append(baseline_predictions)

        print("\nModel ranking:")
        print(
            target_summary_df[
                [
                    "target",
                    "modality",
                    "model",
                    "OOF_Timepoint_R2",
                    "OOF_Timepoint_RMSE",
                    "OOF_Timepoint_MAE",
                ]
            ].round(4).to_string(index=False)
        )
        print(
            f"\nBest model for {target_name}: "
            f"{best_row['selected_modality']} / "
            f"{best_row['selected_model']}"
        )

        best_modality = str(best_row["selected_modality"])
        best_model_name = str(best_row["selected_model"])
        best_params = json.loads(best_row["modal_best_params"])

        all_idx = np.arange(len(full_df))
        hsi_all_df, hsi_all_artifact, vip_all = fit_transform_hsi_features(
            X_hsi_raw,
            all_idx,
            y,
            wavelengths,
            config,
        )
        rgb_all_df, rgb_all_artifact, vip_rgb_all = fit_transform_rgb_features(
            X_rgb_raw,
            list(rgb_raw_df.columns),
            all_idx,
            y,
            config,
        )
        vip_all.to_csv(
            target_dir / "HSI_PLS_VIP_all_data_final_fit.csv",
            index=False,
            encoding="utf-8-sig",
        )
        vip_rgb_all.to_csv(
            target_dir / "RGB_PLS_VIP_all_data_final_fit.csv",
            index=False,
            encoding="utf-8-sig",
        )
        all_feature_tables = make_feature_tables(
            hsi_all_df,
            rgb_all_df,
        )
        X_final = all_feature_tables[best_modality]
        final_model = make_regression_model(
            best_model_name,
            best_params,
        )
        final_model.fit(X_final, y_model)
        final_bundle = {
            "target": target_name,
            "target_column": config["target_column"],
            "target_transform": config["target_transform"],
            "selected_modality": best_modality,
            "selected_model": best_model_name,
            "selected_params": best_params,
            "feature_names": list(X_final.columns),
            "hsi_artifact": hsi_all_artifact,
            "rgb_artifact": rgb_all_artifact,
            "model": final_model,
        }
        joblib.dump(
            final_bundle,
            target_dir / "final_model_all_data.joblib",
        )
        run_shap_analysis(
            final_model,
            X_final,
            target_name,
            config["target_transform"],
            target_dir,
        )

        baseline_metrics.to_csv(
            target_dir / "baseline_outer_fold_metrics.csv",
            index=False,
            encoding="utf-8-sig",
        )
        baseline_predictions.to_csv(
            target_dir / "baseline_timepoint_OOF_predictions.csv",
            index=False,
            encoding="utf-8-sig",
        )

    combined_timepoint = pd.concat(
        all_timepoint_predictions,
        ignore_index=True,
    )
    combined_patch = pd.concat(
        all_patch_predictions,
        ignore_index=True,
    )
    combined_outer_metrics = pd.concat(
        all_outer_metrics,
        ignore_index=True,
    )
    combined_inner_tuning = pd.concat(
        all_inner_tuning,
        ignore_index=True,
    )
    combined_baseline_metrics = pd.concat(
        all_baseline_metrics,
        ignore_index=True,
    )
    combined_baseline_predictions = pd.concat(
        all_baseline_predictions,
        ignore_index=True,
    )

    combined_timepoint.to_csv(
        OUT_DIR / "PAI_CR_ALL_models_nested_5x4_timepoint_predictions.csv",
        index=False,
        encoding="utf-8-sig",
    )
    combined_patch.to_csv(
        OUT_DIR / "PAI_CR_ALL_models_nested_5x4_patch_OOF_predictions.csv",
        index=False,
        encoding="utf-8-sig",
    )
    combined_outer_metrics.to_csv(
        OUT_DIR / "PAI_CR_ALL_models_nested_5x4_outer_metrics.csv",
        index=False,
        encoding="utf-8-sig",
    )
    combined_inner_tuning.to_csv(
        OUT_DIR / "PAI_CR_ALL_models_nested_5x4_inner_tuning.csv",
        index=False,
        encoding="utf-8-sig",
    )
    combined_baseline_metrics.to_csv(
        OUT_DIR / "PAI_CR_baseline_outer_fold_metrics.csv",
        index=False,
        encoding="utf-8-sig",
    )
    combined_baseline_predictions.to_csv(
        OUT_DIR / "PAI_CR_baseline_timepoint_OOF_predictions.csv",
        index=False,
        encoding="utf-8-sig",
    )

    best_summaries = []
    for target_name in TARGET_CONFIGS:
        best_path = (
            OUT_DIR
            / target_name
            / "BEST_nested_5x4_model_summary.csv"
        )
        best_summaries.append(pd.read_csv(best_path))
    combined_best_summary = pd.concat(
        best_summaries,
        ignore_index=True,
    )
    combined_best_summary.to_csv(
        OUT_DIR / "PAI_CR_BEST_nested_5x4_model_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )

    print("\nCompleted.")
    print("Output directory:", OUT_DIR)
    print(
        combined_best_summary[
            [
                "target",
                "selected_modality",
                "selected_model",
                "OOF_Timepoint_R2",
                "OOF_Timepoint_RMSE",
                "OOF_Timepoint_MAE",
            ]
        ].round(4).to_string(index=False)
    )

    return (
        combined_best_summary,
        combined_timepoint,
        combined_outer_metrics,
    )


nested_best_summary, nested_timepoint_predictions, nested_outer_metrics = (
    run_nested_time_grouped_cv()
)
