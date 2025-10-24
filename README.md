# Assignment 7: Scikit Learn Regression

This project trains three different regression models on the built-in scikit-learn diabetes dataset. Each model is trained on a standard 80/20 train-test split and evaluated on several regression metrics to identify the strongest performer.

## Project Structure

- `diabetes_regression.py` — runs the end-to-end experiment, from loading data to printing a performance report.

## How to Run

1. (Optional) Create and activate a virtual environment.
2. Install dependencies:
   ```bash
   python3 -m pip install scikit-learn numpy
   ```
3. Execute the experiment:
   ```bash
   python3 diabetes_regression.py
   ```

## Key Classes and Design

- `ModelResult`
  - **Attributes:** `name`, `mse`, `rmse`, `mae`, `r2`.
  - **Purpose:** Lightweight container for the evaluation metrics of a trained model.
  - **Key method:** `as_row()` returns a pre-formatted string for the summary table.

- `DiabetesRegressionExperiment`
  - **Attributes:** `test_size`, `random_state`, cached train/test splits, and a dictionary of pipelines.
  - **Methods:**
    - `_build_models()` sets up the three scikit-learn pipelines.
    - `load_data()` loads the diabetes dataset and performs the train/test split.
    - `run()` trains each model and collects its metrics.
    - `select_best()` picks the model with the highest R² (ties broken by MAE).
    - `print_report()` prints a clean, readable summary table for the user.
  - **Limitations:** Only three models are explored with minimal tuning; expanding the hyperparameter search or adding additional regressors could improve performance.

## Evaluation Summary

Running the script with the default configuration produces the following metrics (scores will vary slightly between runs due to randomness in the Random Forest model):

```
Model                        MSE        RMSE         MAE         R^2
--------------------------------------------------------------------
LinearRegression       2900.1936     53.8534     42.7941      0.4526
RidgeCV                2875.7787     53.6263     42.8568      0.4572
RandomForest           2952.0106     54.3324     44.0530      0.4428
```

### Best Model

`RidgeCV` currently delivers the highest R² score (0.4572) while keeping the RMSE (53.63) and MAE (42.86) competitive. Its built-in cross-validated regularization helps avoid overfitting better than the plain linear regression, and it consistently edges out the random forest with lower error metrics on this dataset.

