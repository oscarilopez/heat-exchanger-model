# Importing Packages

import numpy as np
import pandas as pd

import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.metrics import r2_score, make_scorer
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import BaggingRegressor
from sklearn.linear_model import LinearRegression, Lasso
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import BaggingRegressor

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from pathlib import Path


# Section 0: Choosing Our Performance Metric

# We will mostly be using dealing with a linear regression suited problem, 
# thus our primary we will evaluate models primarily with: R^2 (coefficient of determination).
# It will also be the case that some models such as the preformance of our nueral networks
# will use to trained, internally, using MSE loss but our evaluated with R^2.

r2_scorer = make_scorer(r2_score)

# 1. Loading Our Data

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "Data" / "heat_exchanger_dataset.csv"
DATA_PATH_STR = str(DATA_PATH)


df = pd.read_csv(DATA_PATH_STR)

print(df.shape)   #Quick sanity check
df.head()

# 1.1 Target Variable: Heat Load

data_noisy = df.drop(df.columns[:10], axis=1) #Dropping these columns, for noisier data for linear regression

data_noisy = data_noisy.drop(
    columns=["hx_1_logarithmic_mean_temperature_difference_lmtd_k_noisy"] # Reductant for our model
) 

target = "hx_1_heat_load_kw_noisy" # [kW], this our target parameter

X_df = data_noisy.drop(columns=[target]) # remaining noisy columns except heat load
y_series = data_noisy[target]            # remaining noisy columns except heat load

print("Features shape:", X_df.shape)
print("Target shape:", y_series.shape)
X_df.head()

# 1.2 Features vs. Target

rows = 4 
columns = 2 
fig, ax = plt.subplots(nrows=rows, ncols=columns, figsize=(12, 12))

for i in range(rows):
    for j in range(columns):
        col_idx = i * columns + j
        if col_idx >= X_df.shape[1]:
            break
        ax[i, j].scatter(X_df.iloc[:, col_idx], y_series, color="k", marker=".")
        ax[i, j].set_xlabel(X_df.columns[col_idx])
        ax[i, j].set_ylabel(target)

plt.tight_layout()
plt.show()





# 2. Split Off The Test Dataset

Xtrain, Xtest, ytrain, ytest = train_test_split(
    X_df, y_series, test_size=0.2, random_state=42
)

print("Xtrain:", Xtrain.shape, "Xtest:", Xtest.shape)
print("ytrain:", ytrain.shape, "ytest:", ytest.shape)




# 3. Choosing Model Families and Hyperparameter Grids

results = [] # For summary table

# Models we will evaluate: - Linear Regression, - Lasso, - Polynomial Regression,
# - Random Forest, - Gradient Boosting, - SVR, - Keras MLP

alphas = np.logspace(-2, 2, num=20) # Lasso alpha values

poly_degrees_max = 5
poly_degrees = np.arange(1, poly_degrees_max + 1)


# 4. Train & evaluate models

# 4.1 Linear Regression

linreg_pipe = Pipeline([
    ("scaler", StandardScaler()),                      # Standardarization of data and creation of pipeline
    ("model", LinearRegression()) 
])

linreg_pipe.fit(Xtrain, ytrain)                        # Training of model
ytrain_pred_lin = linreg_pipe.predict(Xtrain)          # Evaluating preformance
lin_train_r2 = r2_score(ytrain, ytrain_pred_lin)

lin_cv_scores = cross_val_score(
    linreg_pipe, Xtrain, ytrain, cv=4, scoring=r2_scorer # Preforming 4 fold cross validation on our model
)
lin_cv_r2 = np.mean(lin_cv_scores)

print("Model Results: Linear Regression")
print(f"  Our Trained R\u00b2 = {lin_train_r2:.8f}")
print(f"  4-fold Cross Validated R\u00b2 = {lin_cv_r2:.8f}")


results.append({
    "Model Results": "Linear Regression",
    "Our Trained R\u00b2": lin_train_r2,
    "4-fold Cross Validated R\u00b2": lin_cv_r2,
   
})




# 4.2 Lasso Regression

r2_lasso_values = np.zeros(len(alphas))
lasso_models = []

for i, alpha in enumerate(alphas):
    lasso_pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("model", Lasso(alpha=alpha, max_iter=10000))
    ])
    lasso_pipe.fit(Xtrain, ytrain)
    lasso_models.append(lasso_pipe)

    cvscores = cross_val_score(
        lasso_pipe, Xtrain, ytrain, cv=4, scoring=r2_scorer    #Hyperparameter tuning
    )
    r2_lasso_values[i] = np.mean(cvscores)

istar_lasso = np.argmax(r2_lasso_values)
alpha_star = alphas[istar_lasso]
r2_star_lasso = r2_lasso_values[istar_lasso]

print(f"Best Lasso Alpha: {alpha_star:.8f}, 4-fold Cross Validated R\u00b2 = {r2_star_lasso:.8f}")

theta = np.vstack([
    model.named_steps["model"].coef_ for model in lasso_models
])

fig, ax = plt.subplots(figsize=(8, 8), nrows=2, sharex=True) 

ax[0].semilogx(alphas, r2_lasso_values, "o-", linewidth=2)
ax[0].semilogx(alphas[istar_lasso], r2_star_lasso, "*", markersize=14)
ax[0].grid(linestyle=":")
ax[0].set_ylabel("4-fold Cross Validated R\u00b2", fontsize=12)
ax[0].set_title("Lasso: 4-fold Cross Validated R\u00b2 vs Alpha")

ax[1].semilogx(alphas, theta)
ax[1].grid(linestyle=":")
ax[1].set_xlabel("Alpha", fontsize=14)
ax[1].set_ylabel("Coefficients")

plt.tight_layout()
plt.show()

lasso_best = lasso_models[istar_lasso] #Best Lasso model
ytrain_pred_lasso = lasso_best.predict(Xtrain)
lasso_train_r2 = r2_score(ytrain, ytrain_pred_lasso)
ytest_pred_lasso = lasso_best.predict(Xtest)


print(f"Model Results: Lasso (Alpha={alpha_star:.8f}):")
print(f"  Our Trained R\u00b2 = {lasso_train_r2:.8f}")
print(f"  4-fold Cross Validated R\u00b2 = {r2_star_lasso:.8f}")

results.append({
    "Model Results": f"Lasso (Alpha={alpha_star:.3g})",
    "Our Trained R\u00b2": lasso_train_r2,
    "4-fold Cross Validated R\u00b2": r2_star_lasso,
    
})




# 4.3 Polynomial Regression

r2_vals_poly = np.zeros(poly_degrees_max)
poly_models = []

for i, deg in enumerate(poly_degrees):
    poly_pipe = Pipeline([
        ("poly", PolynomialFeatures(degree=int(deg), include_bias=False)),
        ("scaler", StandardScaler()),
        ("model", LinearRegression())
    ])

    poly_pipe.fit(Xtrain, ytrain)
    poly_models.append(poly_pipe)
    cvscores = cross_val_score(
        poly_pipe, Xtrain, ytrain, cv=4, scoring=r2_scorer
    )
    r2_vals_poly[i] = np.mean(cvscores)

istar_poly = np.argmax(r2_vals_poly)
deg_star = int(poly_degrees[istar_poly])
r2_star_poly = r2_vals_poly[istar_poly]

print(f"Best Polynomial Degree: {deg_star}, 4-fold Cross Validated R\u00b2 = {r2_star_poly:.8f}")
fig, ax = plt.subplots(figsize=(8, 4))
ax.plot(poly_degrees, r2_vals_poly, "o-", linewidth=2)
ax.plot(poly_degrees[istar_poly], r2_star_poly, "*", markersize=14)
ax.grid(linestyle=":")
ax.set_xlabel("Polynomial Degree", fontsize=14)
ax.set_ylabel("4-fold Cross Validated R\u00b2", fontsize=12)
ax.set_title("Polynomial Regression: 4-fold Cross Validated R\u00b2 vs Degree")
plt.show()

poly_best = poly_models[istar_poly]
ytrain_pred_poly = poly_best.predict(Xtrain)
wapoly_train_r2 = r2_score(ytrain, ytrain_pred_poly)


print(f"Model Results: Polynomial (degree={deg_star}):")
print(f"  Our Trained R\u00b2 = {wapoly_train_r2:.8f}")
print(f"  4-fold Cross Validated R\u00b2 = {r2_star_poly:.8f}")


results.append({
    "Model Results": f"Polynomial (deg={deg_star})",
    "Our Trained R\u00b2": wapoly_train_r2,
    "4-fold Cross Validated R\u00b2": r2_star_poly,
    
})


# 4.4 Neural Network: Multilayer Perceptron (MLP)
mlp_scaler = StandardScaler()
Xtrain_scaled = mlp_scaler.fit_transform(Xtrain)
Xtest_scaled = mlp_scaler.transform(Xtest)

mlp_model = Sequential([
    Dense(10, activation="relu", input_shape=(Xtrain_scaled.shape[1],)),
    Dense(1)
])

mlp_model.compile(optimizer="adam", loss="mse")

history_mlp = mlp_model.fit(
    Xtrain_scaled, ytrain,
    epochs=100,
    batch_size=32,
    verbose=0,
    validation_split=0.2
)

ytrain_pred_mlp = mlp_model.predict(Xtrain_scaled).flatten()
mlp_train_r2 = r2_score(ytrain, ytrain_pred_mlp)
ytest_pred_mlp = mlp_model.predict(Xtest_scaled).flatten()


print("Model Results: Keras Multilayer Perceptron, (MLP):")
print(f"  Our Trained R\u00b2 = {mlp_train_r2:.8f}")
print("  (Validation monitored with val_loss during training.)")


# Plot training vs validation loss
plt.plot(history_mlp.history["loss"], label="Train Loss")
plt.plot(history_mlp.history["val_loss"], label="Val Loss")
plt.xlabel("Epoch")
plt.ylabel("MSE Loss")
plt.title("MLP: Training vs Validation Loss")
plt.grid(linestyle=":")
plt.legend()
plt.show()

results.append({
    "Model Results": "Keras Multilayer Perceptron, (MLP):",
    "Our Trained R\u00b2": mlp_train_r2,
    "4-fold Cross Validated R\u00b2": np.nan,  # Validation Split Cross validation is not applicable
})




# 4.5 Random Forest Regressor



from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import BaggingRegressor


rfr_pipe = Pipeline([
    ("model", BaggingRegressor(
        estimator=DecisionTreeRegressor(),
        n_estimators=100,
        bootstrap=True,
        random_state=42
    ))
])

rfr_pipe.fit(Xtrain, ytrain)

ytrain_pred_rf = rfr_pipe.predict(Xtrain)
rfr_train_r2 = r2_score(ytrain, ytrain_pred_rf)

cvscores_rfr = cross_val_score(
    rfr_pipe, Xtrain, ytrain, cv=4, scoring=r2_scorer
)
rfr_crossv_r2 = np.mean(cvscores_rfr)
ytest_pred_rfr = rfr_pipe.predict(Xtest)

print("Model Results: Random Forest")
print(f"  Our Trained R\u00b2 = {rfr_train_r2:.8f}")
print(f"  4-fold Cross Validated R\u00b2 = {rfr_crossv_r2:.8f}")

results.append({
    "Model Results": "Random Forest",
    "Our Trained R\u00b2": rfr_train_r2,
    "4-fold Cross Validated R\u00b2": rfr_crossv_r2,
   
})




# 4.6 Gradient Boosting Regressor

grad_b_pipe = Pipeline([
    ("model", GradientBoostingRegressor(random_state=42))
])

grad_b_pipe.fit(Xtrain, ytrain)

ytrain_pred_grad_b = grad_b_pipe.predict(Xtrain)
grad_b_train_r2 = r2_score(ytrain, ytrain_pred_grad_b)

cvscores_grad_b = cross_val_score(
    grad_b_pipe, Xtrain, ytrain, cv=4, scoring=r2_scorer
)
grad_b_cv_r2 = np.mean(cvscores_grad_b)

ytest_pred_grad_b = grad_b_pipe.predict(Xtest)
print("Model Results: Gradient Boosting")
print(f"  Our Trained R\u00b2 = {grad_b_train_r2:.4f}")
print(f"  4-fold Cross Validated R\u00b2 = {grad_b_cv_r2:.4f}")


results.append({
    "Model Results": "Gradient Boosting",
    "Our Trained R\u00b2": grad_b_train_r2,
    "4-fold Cross Validated R\u00b2": grad_b_cv_r2,

})






# 4.7 Support Vector Regression (SVR)

svm_pipe = Pipeline([
    ("scaler", StandardScaler()),
    ("model", SVR())
])

svm_pipe.fit(Xtrain, ytrain)

ytrain_pred_svm = svm_pipe.predict(Xtrain)
vsvm_train_r2 = r2_score(ytrain, ytrain_pred_svm)

cvscores_svm = cross_val_score(
    svm_pipe, Xtrain, ytrain, cv=4, scoring=r2_scorer
)
svm_cv_r2 = np.mean(cvscores_svm)

print("Model Results: Support Vector Regression, (SVR)")
print(f"  Our Trained R\u00b2 = {vsvm_train_r2:.8f}")
print(f"  4-fold Cross Validated R\u00b2 = {svm_cv_r2:.8f}")


results.append({
    "Model Results": "Support Vector Regression, (SVR)",
    "Our Trained R\u00b2": vsvm_train_r2,
    "4-fold Cross Validated R\u00b2": svm_cv_r2,
   
})



# 5. Choose Best Model and Summary Table

best_heat_pipe_model = pd.DataFrame(results)
print(best_heat_pipe_model.to_string())
valid_best_heat_pipe_model_results = best_heat_pipe_model.dropna(
    subset=["4-fold Cross Validated R\u00b2"]
)

best_idx = valid_best_heat_pipe_model_results["4-fold Cross Validated R\u00b2"].idxmax()
best_model_label = valid_best_heat_pipe_model_results.loc[best_idx, "Model Results"]
best_trained_model_r2 = valid_best_heat_pipe_model_results.loc[best_idx, "Our Trained R\u00b2"]
best_cross_validated_r2 = valid_best_heat_pipe_model_results.loc[best_idx, "4-fold Cross Validated R\u00b2"]

best_model = None
if "Lasso" in best_model_label:
    best_model = lasso_best
elif "Polynomial" in best_model_label:
    best_model = poly_best
elif "Linear Regression" in best_model_label:
    best_model = linreg_pipe
elif "Random Forest" in best_model_label:
    best_model = rfr_pipe
elif "Gradient Boosting" in best_model_label:
    best_model = grad_b_pipe
elif "Support Vector Regression" in best_model_label:
    best_model = svm_pipe

if best_model is not None:
    ytest_pred_best = best_model.predict(Xtest)

    final_test_r2 = r2_score(ytest, ytest_pred_best)
    print("\n================ FINAL MODEL EVALUATION ================")
    print(f"Best Model Identified: {best_model_label}")
    print(f"Final Test R\u00b2 (Evaluated on Best Model)= {final_test_r2:.8f}")
    print(f"Our Trained R\u00b2            = {best_trained_model_r2:.8f}")
    print(f"4-fold Cross Validated R\u00b2  = {best_cross_validated_r2:.8f}")
    print("=========================================================\n")

    ytest_pred_best = best_model.predict(Xtest)
    plt.figure(figsize=(6, 6))
    plt.scatter(ytest, ytest_pred_best, alpha=0.5)
    plt.plot(
        [ytest.min(), ytest.max()],
        [ytest.min(), ytest.max()],
        "r--",
        linewidth=2
    )
    plt.xlabel("True Heat Load [kW]")
    plt.ylabel("Predicted Heat Load [kW]")
    plt.title(f"Best Model: {best_model_label}\nPredicted vs Actual")
    plt.grid(linestyle=":")
    plt.show()


    residuals = ytest - ytest_pred_best
    plt.figure(figsize=(6, 6))
    plt.scatter(ytest_pred_best, residuals, alpha=0.5)
    plt.axhline(0, color="r", linestyle="--", linewidth=1.5)
    plt.xlabel("Predicted Heat Load [kW]")
    plt.ylabel("Residual (True − Predicted)")
    plt.title(f"{best_model_label} Residual Plot")
    plt.grid(linestyle=":")
    plt.show()
else:
    print("Warning: could not match best model label to a model object.")
