import contextlib
import io
import os
import tempfile
from collections.abc import Callable

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, r2_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder


class DataWorkspace:
    def __init__(self):
        self.df: pd.DataFrame | None = None
        self.filename: str | None = None
        self.generated_charts: list[str] = []

    def clear_turn_artifacts(self):
        self.generated_charts = []

    def load_file(self, uploaded_file) -> dict:
        self.df = None
        self.filename = uploaded_file.name
        ext = os.path.splitext(uploaded_file.name)[1].lower()

        if ext in [".csv", ".xlsx", ".xls"]:
            df = pd.read_csv(uploaded_file) if ext == ".csv" else pd.read_excel(uploaded_file)
            self.df = df
            profile = (
                f"Dataset: {uploaded_file.name}\n"
                f"Shape: {df.shape[0]} rows x {df.shape[1]} columns\n"
                f"Columns & Types:\n{df.dtypes.to_string()}\n\n"
                f"Missing Values:\n{df.isnull().sum().to_string()}\n\n"
                f"Summary Stats:\n{df.describe(include='all').to_string()}\n\n"
                f"Sample Rows:\n{df.head(10).to_csv(index=False)}"
            )
            return {"type": "tabular", "name": uploaded_file.name, "text_context": profile, "file_path": None}

        elif ext in [".png", ".jpg", ".jpeg", ".webp", ".pdf"]:
            tmp = tempfile.NamedTemporaryFile(delete=False, suffix=ext)
            tmp.write(uploaded_file.read())
            tmp.flush()
            tmp.close()
            file_type = "pdf" if ext == ".pdf" else "image"
            return {"type": file_type, "name": uploaded_file.name, "text_context": None, "file_path": tmp.name}

        else:
            raw_text = uploaded_file.read().decode("utf-8", errors="ignore")
            return {
                "type": "text",
                "name": uploaded_file.name,
                "text_context": f"File: {uploaded_file.name}\n\n{raw_text[:80000]}",
                "file_path": None,
            }

    def get_agent_tools(self) -> list[Callable[..., str]]:
        def run_analysis_and_plot(python_code: str) -> str:
            """Executes Python code on the loaded DataFrame `df` using `pd`, `np`, and `plt`. Always print exact numbers to stdout and call `plt.figure()` when creating charts."""
            if self.df is None:
                return "Error: No tabular CSV/Excel dataset is loaded."
            plt.close("all")
            stdout_buffer = io.StringIO()
            local_env = {"df": self.df.copy(), "pd": pd, "np": np, "plt": plt}
            try:
                with contextlib.redirect_stdout(stdout_buffer):
                    exec(python_code, {}, local_env)

                if plt.get_fignums():
                    tmp_chart = tempfile.NamedTemporaryFile(delete=False, suffix=".png")
                    plt.savefig(tmp_chart.name, bbox_inches="tight", dpi=150)
                    plt.close("all")
                    self.generated_charts.append(tmp_chart.name)

                output = stdout_buffer.getvalue().strip()
                chart_note = " [Chart saved and displayed to user]" if self.generated_charts else ""
                return f"Execution succeeded.{chart_note}\nStdout:\n{output or '(No printed output)'}"
            except Exception as e:
                plt.close("all")
                return f"Python execution error: {type(e).__name__}: {e}. Fix your code and retry."

        def train_baseline_ml_model(target_column: str, task_type: str = "auto") -> str:
            """Trains a leakage-free Random Forest pipeline with cross-validation and dummy baseline comparison to predict `target_column`. `task_type` can be 'auto', 'classification', or 'regression'."""
            if self.df is None:
                return "Error: No tabular CSV/Excel dataset is loaded."
            if target_column not in self.df.columns:
                return f"Error: Column '{target_column}' not found. Available columns: {list(self.df.columns)}"

            try:
                data = self.df.dropna(subset=[target_column]).copy()
                if len(data) < 20:
                    return "Error: Fewer than 20 valid rows after dropping missing targets; insufficient for ML training."

                y_raw = data[target_column]
                X = data.drop(columns=[target_column])

                # Drop likely unique ID columns (>80% unique strings)
                drop_cols = [
                    c for c in X.columns
                    if X[c].dtype == "object" and X[c].nunique() > 0.8 * len(X)
                ]
                X = X.drop(columns=drop_cols)
                if X.shape[1] == 0:
                    return "Error: No usable feature columns remain after filtering ID columns."

                num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
                cat_cols = [c for c in X.columns if c not in num_cols]

                preprocessor = ColumnTransformer(
                    transformers=[
                        ("num", SimpleImputer(strategy="median"), num_cols),
                        (
                            "cat",
                            Pipeline([
                                ("impute", SimpleImputer(strategy="most_frequent")),
                                ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                            ]),
                            cat_cols,
                        ),
                    ]
                )

                if task_type == "auto":
                    is_classification = (y_raw.dtype == "object") or (y_raw.nunique() <= 15)
                else:
                    is_classification = task_type.lower() == "classification"

                if is_classification:
                    le = LabelEncoder()
                    y = le.fit_transform(y_raw.astype(str))
                    min_class = pd.Series(np.asarray(y)).value_counts().min()
                    stratify = y if min_class >= 2 else None
                    X_train, X_test, y_train, y_test = train_test_split(
                        X, y, test_size=0.2, random_state=42, stratify=stratify
                    )
                    pipe = Pipeline([
                        ("prep", preprocessor),
                        ("model", RandomForestClassifier(n_estimators=150, random_state=42)),
                    ])
                    dummy = DummyClassifier(strategy="most_frequent").fit(X_train, y_train)
                    pipe.fit(X_train, y_train)
                    preds = pipe.predict(X_test)
                    acc = accuracy_score(y_test, preds)
                    dummy_acc = accuracy_score(y_test, dummy.predict(X_test))
                    f1 = f1_score(y_test, preds, average="weighted")
                    cv_folds = min(5, int(min_class)) if min_class >= 2 else 0
                    cv_str = (
                        f" | {cv_folds}-Fold CV Accuracy: {cross_val_score(pipe, X_train, y_train, cv=cv_folds).mean():.2%}"
                        if cv_folds >= 2 else ""
                    )
                    metric_report = (
                        f"Task: Classification | Test Accuracy: {acc:.2%} (Baseline Majority Guess: {dummy_acc:.2%})"
                        f" | Weighted F1: {f1:.3f}{cv_str}"
                    )
                else:
                    numeric_target = pd.to_numeric(y_raw, errors="coerce")
                    y = numeric_target.fillna(numeric_target.median())
                    X_train, X_test, y_train, y_test = train_test_split(
                        X, y, test_size=0.2, random_state=42
                    )
                    pipe = Pipeline([
                        ("prep", preprocessor),
                        ("model", RandomForestRegressor(n_estimators=150, random_state=42)),
                    ])
                    dummy = DummyRegressor(strategy="mean").fit(X_train, y_train)
                    pipe.fit(X_train, y_train)
                    preds = pipe.predict(X_test)
                    r2 = r2_score(y_test, preds)
                    mae = mean_absolute_error(y_test, preds)
                    dummy_mae = mean_absolute_error(y_test, dummy.predict(X_test))
                    cv_r2 = cross_val_score(pipe, X_train, y_train, cv=5, scoring="r2").mean()
                    metric_report = (
                        f"Task: Regression | Test R²: {r2:.3f} (5-Fold CV R²: {cv_r2:.3f})"
                        f" | Test MAE: {mae:.3f} (Baseline Mean MAE: {dummy_mae:.3f})"
                    )

                feature_names = pipe.named_steps["prep"].get_feature_names_out()
                importances = pd.Series(
                    pipe.named_steps["model"].feature_importances_, index=feature_names
                ).sort_values(ascending=False)
                top_features = "\n".join([f"  - {feat}: {val:.3f}" for feat, val in importances.head(5).items()])

                return (
                    f"ML Pipeline Trained Successfully (Random Forest)\n"
                    f"Target: '{target_column}' | Dropped IDs: {drop_cols or 'None'} | Split: {len(X_train)}/{len(X_test)} rows\n"
                    f"{metric_report}\n"
                    f"Top Predictive Drivers:\n{top_features}"
                )
            except Exception as e:
                return f"ML Training Error: {type(e).__name__}: {e}"

        return [run_analysis_and_plot, train_baseline_ml_model]