md 
# Heat Exchanger Surrogate Model

## Overview
This project develops a machine-learning surrogate model to predict **heat exchanger heat load (kW)** from operational state variables.
The motivation is to reduce the computational cost of high-fidelity simulations by replacing them with fast, data-driven predictors suitable for system-level analysis and design studies.

Multiple regression model families are trained and compared, and the best-performing model is selected using cross-validated performance metrics.

## Academic Context
This work was completed as part of a **group project for a course at the University of California, Berkeley**.
All analysis, modeling, and implementation presented in this repository reflect my individual technical contributions to the group project.

## Data
The dataset consists of parametric heat exchanger simulations generated using **DWSIM**.
Both original and noisy variants of key process variables are included to emulate realistic measurement uncertainty.

Target variable:
- `hx_1_heat_load_kw_noisy`

Feature variables include inlet/outlet temperatures, pressures, mass flow rates, and derived thermal quantities.

## Models Evaluated
The following models are implemented and evaluated:
- Linear Regression
- Lasso Regression (hyperparameter tuning via cross-validation)
- Polynomial Regression (degree selection via cross-validation)
- Bagging Decision Trees
- Gradient Boosting Regressor
- Support Vector Regression (SVR)
- Keras Multilayer Perceptron (MLP)

## Model Selection & Evaluation
Model performance is evaluated using **R² (coefficient of determination)**.

- Model selection is based on **4-fold cross-validated R²** on the training dataset.
- The selected best model is then evaluated on a held-out test dataset.
- Diagnostic plots are generated, including predicted vs. actual heat load and residual distributions.

## How to Run
```bash
pip install -r requirements.txt
python src/train_models.py
```md

## Data Source & License
This project uses a publicly released heat exchanger parametric study dataset.
The dataset is licensed under the **MIT License**.

Original dataset documentation and licensing information are included unchanged in the `data/` directory.
The license for this repository applies **only to the original code** contained herein.
