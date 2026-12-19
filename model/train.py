import pandas as pd
import numpy as np
import joblib
import re
import os
import shutil
import tempfile

from pathlib import Path

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor

from sklearn.model_selection import (
    train_test_split,
    cross_val_score,
    KFold
)

from sklearn.metrics import mean_absolute_error, r2_score


# ==========================================
# MODEL VERSION CONFIGURATION
# ==========================================

MODEL_DIR = Path("/Project_salary/Salary_prediction/model")

MODEL_DIR.mkdir(
    parents=True,
    exist_ok=True
)

MODEL_PREFIX = "Salary_model"

LATEST_MODEL_PATH = (
    MODEL_DIR / f"{MODEL_PREFIX}_latest.pkl"
)


def get_next_model_version():

    """
    Automatically determine the next model version.

    Example:
        Salary_model_v1.pkl
        Salary_model_v2.pkl

    Returns:
        3
    """

    existing_versions = []

    pattern = re.compile(
        rf"^{re.escape(MODEL_PREFIX)}_v(\d+)\.pkl$"
    )

    for model_file in MODEL_DIR.glob(
        f"{MODEL_PREFIX}_v*.pkl"
    ):

        match = pattern.fullmatch(
            model_file.name
        )

        if match:

            version = int(
                match.group(1)
            )

            existing_versions.append(
                version
            )

    if not existing_versions:
        return 1

    return max(existing_versions) + 1


def save_model_with_version(model):

    """
    Save the model with automatic versioning.

    Every run creates:
        Salary_model_vN.pkl

    And updates:
        Salary_model_latest.pkl
    """

    version = get_next_model_version()

    versioned_model_path = (
        MODEL_DIR /
        f"{MODEL_PREFIX}_v{version}.pkl"
    )

    # Save new version without overwriting
    # an existing version.
    with open(versioned_model_path, "xb") as file:
        joblib.dump(
            model,
            file
        )

    # Atomically replace the latest model.
    # Temporary file is created in the same folder.
    temporary_path = None

    try:

        with tempfile.NamedTemporaryFile(
            dir=MODEL_DIR,
            prefix=".Salary_model_latest_",
            suffix=".tmp",
            delete=False
        ) as temporary_file:

            temporary_path = Path(
                temporary_file.name
            )

        shutil.copy2(
            versioned_model_path,
            temporary_path
        )

        os.replace(
            temporary_path,
            LATEST_MODEL_PATH
        )

    finally:

        if (
            temporary_path is not None
            and temporary_path.exists()
        ):
            temporary_path.unlink()

    print("\n========== MODEL SAVED ==========")

    print(
        f"Model Version : v{version}"
    )

    print(
        f"Versioned Path: {versioned_model_path}"
    )

    print(
        f"Latest Path   : {LATEST_MODEL_PATH}"
    )

    print(
        "\nModel versioning completed successfully!"
    )

    return version


# ==========================================
# LOAD DATASET
# ==========================================

df = pd.read_csv("../data.csv")

X = df[
    [
        "experience",
        "skill",
        "education",
        "location",
        "age"
    ]
]

y = df["salary"]


# ==========================================
# FEATURES
# ==========================================

categorical_features = [
    "skill",
    "education",
    "location"
]

numerical_features = [
    "experience",
    "age"
]


# ==========================================
# PREPROCESSING
# ==========================================

preprocessor = ColumnTransformer(
    transformers=[
        (
            "cat",
            OneHotEncoder(
                handle_unknown="ignore"
            ),
            categorical_features
        ),
        (
            "num",
            "passthrough",
            numerical_features
        )
    ]
)


# ==========================================
# TRAIN TEST SPLIT
# ==========================================

X_train, X_test, y_train, y_test = (
    train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )
)


# ==========================================
# MODELS
# ==========================================

models = {

    "Linear Regression": LinearRegression(),

    "Random Forest": RandomForestRegressor(
        n_estimators=100,
        random_state=42
    )

}


# ==========================================
# ADAPTIVE CROSS VALIDATION
# ==========================================

n_train = len(X_train)

if n_train < 2:

    raise ValueError(
        "Not enough training samples "
        "for cross-validation."
    )


cv_folds = min(
    5,
    n_train // 2
)

cv_folds = max(
    2,
    cv_folds
)


cv = KFold(
    n_splits=cv_folds,
    shuffle=True,
    random_state=42
)


print(
    f"\nTotal Records: {len(df)}"
)

print(
    f"Training Records: {len(X_train)}"
)

print(
    f"Testing Records: {len(X_test)}"
)

print(
    f"Cross Validation Folds: {cv_folds}"
)


results = {}

trained_models = {}


# ==========================================
# MODEL COMPARISON
# ==========================================

print(
    "\n========== MODEL COMPARISON =========="
)


for name, regressor in models.items():

    model = Pipeline([
        (
            "preprocessor",
            preprocessor
        ),
        (
            "regressor",
            regressor
        )
    ])

    # Cross-validation MAE

    cv_mae_scores = -cross_val_score(
        model,
        X_train,
        y_train,
        cv=cv,
        scoring="neg_mean_absolute_error",
        error_score="raise"
    )

    cv_mae = cv_mae_scores.mean()


    # Cross-validation R2

    if n_train // cv_folds >= 2:

        cv_scores = cross_val_score(
            model,
            X_train,
            y_train,
            cv=cv,
            scoring="r2",
            error_score="raise"
        )

        if np.all(np.isfinite(cv_scores)):

            cv_r2 = cv_scores.mean()

        else:

            cv_r2 = np.nan

    else:

        cv_r2 = np.nan


    # Train

    model.fit(
        X_train,
        y_train
    )


    # Predict

    y_pred = model.predict(
        X_test
    )


    # Test metrics

    mae = mean_absolute_error(
        y_test,
        y_pred
    )

    if len(y_test) >= 2:

        r2 = r2_score(
            y_test,
            y_pred
        )

    else:

        r2 = np.nan


    results[name] = {

        "MAE": mae,

        "R2": r2,

        "CV_R2": cv_r2,

        "CV_MAE": cv_mae

    }


    trained_models[name] = model


    print(
        f"\nModel: {name}"
    )

    print(
        f"MAE    : {mae:.2f}"
    )

    print(
        f"R2     : {r2:.4f}"
    )

    print(
        f"CV R2  : {cv_r2:.4f}"
    )

    print(
        f"CV MAE : {cv_mae:.2f}"
    )


# ==========================================
# SELECT BEST MODEL
# ==========================================

valid_cv_r2 = all(
    np.isfinite(
        metrics["CV_R2"]
    )
    for metrics in results.values()
)


if valid_cv_r2:

    best_model_name = max(
        results,
        key=lambda name: (
            results[name]["CV_R2"],
            -results[name]["CV_MAE"]
        )
    )

    selection_reason = (
        "Highest Cross-Validation R2 score"
    )

else:

    best_model_name = min(
        results,
        key=lambda name: results[name]["CV_MAE"]
    )

    selection_reason = (
        "Lowest Cross-Validation MAE "
        "(CV R2 was unavailable)"
    )


best_model = trained_models[
    best_model_name
]

best_metrics = results[
    best_model_name
]


# ==========================================
# FINAL COMPARISON
# ==========================================

print(
    "\n========== FINAL COMPARISON =========="
)


for name, metrics in results.items():

    print(
        f"{name}: "
        f"MAE={metrics['MAE']:.2f}, "
        f"R2={metrics['R2']:.4f}, "
        f"CV R2={metrics['CV_R2']:.4f}, "
        f"CV MAE={metrics['CV_MAE']:.2f}"
    )


# ==========================================
# BEST MODEL
# ==========================================

print(
    "\n========== BEST MODEL =========="
)

print(
    f"Selected Model : {best_model_name}"
)

print(
    f"MAE            : {best_metrics['MAE']:.2f}"
)

print(
    f"R2             : {best_metrics['R2']:.4f}"
)

print(
    f"CV R2          : {best_metrics['CV_R2']:.4f}"
)

print(
    f"CV MAE         : {best_metrics['CV_MAE']:.2f}"
)

print(
    "\nReason for Selection:"
)

print(
    selection_reason
)


# ==========================================
# RETRAIN SELECTED MODEL
# ==========================================

print(
    "\nRetraining best model on full dataset..."
)

best_model.fit(
    X,
    y
)


# ==========================================
# AUTOMATIC MODEL VERSIONING
# ==========================================

model_version = save_model_with_version(
    best_model
)


# ==========================================
# TRAINING COMPLETED
# ==========================================

print(
    "\n========== TRAINING COMPLETED =========="
)

print(
    f"Best Model      : {best_model_name}"
)

print(
    f"Current Version : v{model_version}"
)

print(
    f"Latest Model    : {LATEST_MODEL_PATH}"
)

print(
    "\nReady for API predictions!"
)
