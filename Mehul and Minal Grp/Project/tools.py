import contextlib
import io
import os
import tempfile
from collections.abc import Callable

import cv2
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import accuracy_score, f1_score, r2_score, mean_absolute_error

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
        elif ext in [".png", ".jpg", ".jpeg", ".webp"]:
            file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
            img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
            if img is None:
                raise ValueError("The uploaded image could not be decoded.")
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            enhanced = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
            cleaned = cv2.fastNlMeansDenoising(enhanced, h=10)
            tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".png")
            tmp.close()
            cv2.imwrite(tmp.name, cleaned)
            return {"type": "image", "name": uploaded_file.name, "text_context": None, "file_path": tmp.name}
        elif ext == ".pdf":
            tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".pdf")
            tmp.write(uploaded_file.read())
            tmp.flush()
            tmp.close()
            return {"type": "pdf", "name": uploaded_file.name, "text_context": None, "file_path": tmp.name}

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
            """Executes Python code using pandas (`df`, `pd`), numpy (`np`), and matplotlib (`plt`) on the loaded dataset. Print numerical results to stdout and call plt.figure() to generate charts."""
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
            """Trains a baseline Random Forest classifier or regressor to predict `target_column` and returns test metrics and top feature importances. `task_type` can be 'auto', 'classification', or 'regression'."""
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
                drop_cols = [
                    c for c in X.columns
                    if X[c].dtype == "object" and X[c].nunique() > 0.5 * len(X)
                ]
                X = X.drop(columns=drop_cols)
                if X.shape[1] == 0:
                    return "Error: No usable feature columns remain after filtering ID columns."
                X_encoded = pd.get_dummies(X, drop_first=True)
                imputer = SimpleImputer(strategy="median")
                X_clean = pd.DataFrame(imputer.fit_transform(X_encoded), columns=X_encoded.columns)
                if task_type == "auto":
                    is_classification = (y_raw.dtype == "object") or (y_raw.nunique() <= 15)
                else:
                    is_classification = task_type.lower() == "classification"

                if is_classification:
                    le = LabelEncoder()
                    y = le.fit_transform(y_raw.astype(str))
                    stratify = y if pd.Series(np.asarray(y)).value_counts().min() >= 2 else None
                    X_train, X_test, y_train, y_test = train_test_split(
                        X_clean, y, test_size=0.2, random_state=42, stratify=stratify
                    )
                    model = RandomForestClassifier(n_estimators=100, random_state=42)
                    model.fit(X_train, y_train)
                    preds = model.predict(X_test)
                    acc = accuracy_score(y_test, preds)
                    f1 = f1_score(y_test, preds, average="weighted")
                    metric_report = f"Task: Classification | Test Accuracy: {acc:.2%} | Weighted F1: {f1:.3f}"
                else:
                    numeric_target = pd.to_numeric(y_raw, errors="coerce")
                    y = numeric_target.fillna(numeric_target.median())
                    X_train, X_test, y_train, y_test = train_test_split(
                        X_clean, y, test_size=0.2, random_state=42
                    )
                    model = RandomForestRegressor(n_estimators=100, random_state=42)
                    model.fit(X_train, y_train)
                    preds = model.predict(X_test)
                    r2 = r2_score(y_test, preds)
                    mae = mean_absolute_error(y_test, preds)
                    metric_report = f"Task: Regression | Test R² Score: {r2:.3f} | Mean Absolute Error: {mae:.3f}"
                importances = pd.Series(
                    np.asarray(model.feature_importances_), index=X_clean.columns
                ).sort_values(ascending=False)
                top_features = "\n".join([f"  - {feat}: {val:.3f}" for feat, val in importances.head(5).items()])

                return (
                    f"ML Model Trained Successfully (Random Forest)\n"
                    f"Target: '{target_column}' | Train/Test Split: 80%/20% ({len(X_train)}/{len(X_test)} rows)\n"
                    f"{metric_report}\n"
                    f"Top Predictive Drivers (Feature Importance):\n{top_features}"
                )
            except Exception as e:
                return f"ML Training Error: {type(e).__name__}: {e}"

        return [run_analysis_and_plot, train_baseline_ml_model]