# heat-exchanger-model
Surrogate modeling of a heat exchanger using machine learning to predict heat load and reduce computational cost of high-fidelity simulations.
# Heat Exchanger Surrogate Model

## Overview
This project develops a machine-learning surrogate model to predict heat exchanger heat load (kW) from operational state variables.
The objective is to reduce the computational cost of high-fidelity simulations by enabling fast, data-driven predictions suitable for system-level analysis.

## Data
The dataset consists of parametric heat exchanger simulations generated using DWSIM.
Both original and noisy variants of process variables are provided to emulate realistic measurement uncertainty.

Target variable:
- `hx_1_heat_load_kw_noisy`

## Models Evaluated
The following regression models are trained and compared:
- Linear Regression
- Lasso Regression (hyperparameter tuned via cross-validation)
- Polynomial Regression (degree selection via cross-validation)
- Bagging Decision Trees
- Gradient Boosting Regressor
- Support Vector Regression (SVR)
- Keras Multilayer Perceptron (MLP)

## Model Selection
Models are evaluated using **R² (coefficient of determination)**.
Selection is based on **4-fold cross-validated R²**, followed by final evaluation on a held-out test dataset.

## Results
The best-performing model is selected automatically and evaluated on unseen test data.
Predicted vs. actual plots and residual diagnostics are generated for the final model.

## Data Source & License
This project uses a publicly released heat exchanger parametric study dataset.
The dataset is licensed under the MIT License.

Original dataset documentation and license are included in the `data/` directory.
