"""Experiment with multiple regression models on the scikit-learn diabetes dataset.

Running the module will train three regressors, evaluate their performance,
and report the top performer along with supporting metrics.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.linear_model import LinearRegression, RidgeCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor


@dataclass
class ModelResult:
    """Container for evaluation metrics of a trained model."""

    name: str
    mse: float
    rmse: float
    mae: float
    r2: float

    def as_row(self) -> str:
        """Return metrics formatted as a single table row."""
        return (
            f"{self.name:<20}"
            f"{self.mse:>12.4f}"
            f"{self.rmse:>12.4f}"
            f"{self.mae:>12.4f}"
            f"{self.r2:>12.4f}"
        )


class DiabetesRegressionExperiment:
    """Train and evaluate regression models on the diabetes dataset."""

    def __init__(self, test_size: float = 0.2, random_state: int = 42) -> None:
        self.test_size = test_size
        self.random_state = random_state
        self.models: Dict[str, Pipeline] = self._build_models()
        self.X_train: np.ndarray | None = None
        self.X_test: np.ndarray | None = None
        self.y_train: np.ndarray | None = None
        self.y_test: np.ndarray | None = None

    def _build_models(self) -> Dict[str, Pipeline]:
        """Configure the regression models to evaluate."""
        return {
            "LinearRegression": Pipeline(
                [("scaler", StandardScaler()), ("model", LinearRegression())]
            ),
            "RidgeCV": Pipeline(
                [
                    ("scaler", StandardScaler()),
                    ("model", RidgeCV(alphas=(0.1, 1.0, 10.0), cv=5)),
                ]
            ),
            "RandomForest": Pipeline(
                [
                    ("model", RandomForestRegressor(random_state=self.random_state)),
                ]
            ),
        }

    def load_data(self) -> None:
        """Load the dataset and create the train/test split."""
        dataset = load_diabetes()
        X = dataset.data
        y = dataset.target
        (
            self.X_train,
            self.X_test,
            self.y_train,
            self.y_test,
        ) = train_test_split(
            X,
            y,
            test_size=self.test_size,
            random_state=self.random_state,
        )

    def run(self) -> List[ModelResult]:
        """Train each model and collect evaluation metrics."""
        if any(split is None for split in (self.X_train, self.X_test, self.y_train, self.y_test)):
            self.load_data()

        results: List[ModelResult] = []
        for name, pipeline in self.models.items():
            pipeline.fit(self.X_train, self.y_train)
            predictions = pipeline.predict(self.X_test)
            mse = mean_squared_error(self.y_test, predictions)
            rmse = np.sqrt(mse)
            mae = mean_absolute_error(self.y_test, predictions)
            r2 = r2_score(self.y_test, predictions)
            results.append(ModelResult(name=name, mse=mse, rmse=rmse, mae=mae, r2=r2))
        return results

    @staticmethod
    def select_best(results: List[ModelResult]) -> ModelResult:
        """Select the best model using R^2 as the primary metric, tie-breaking on MAE."""
        return sorted(results, key=lambda res: (res.r2, -res.mae), reverse=True)[0]

    @staticmethod
    def print_report(results: List[ModelResult], best: ModelResult) -> None:
        """Pretty-print the evaluation summary."""
        header = (
            f"{'Model':<20}"
            f"{'MSE':>12}"
            f"{'RMSE':>12}"
            f"{'MAE':>12}"
            f"{'R^2':>12}"
        )
        divider = "-" * len(header)
        print(header)
        print(divider)
        for result in results:
            print(result.as_row())

        print("\nBest model based on R^2 (with MAE tie-break):")
        print(f"- {best.name}: R^2={best.r2:.4f}, RMSE={best.rmse:.4f}, MAE={best.mae:.4f}")


def main() -> None:
    experiment = DiabetesRegressionExperiment()
    results = experiment.run()
    best = experiment.select_best(results)
    experiment.print_report(results, best)


if __name__ == "__main__":
    main()
