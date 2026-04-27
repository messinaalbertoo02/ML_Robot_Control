import os
import time
import numpy as np
import pandas as pd
import matplotlib
from matplotlib import pyplot as plt

import tensorflow as tf
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsRegressor
from sklearn.ensemble import RandomForestRegressor


# ============================================================
# 0. Dataset choice (version 1 or 2) with input check
# ============================================================

def choose_dataset_version():
    while True:
        choice = input(
            "Select Reacher6 dataset (1 = version_1, 2 = version_2): "
        ).strip()
        if choice in ("1", "2"):
            return choice
        print("Dataset not available. Please enter 1 or 2.\n")

dataset_version = choose_dataset_version()
print(f"User selected Reacher6 dataset version {dataset_version}")

train_csv = f"data/reacher6_train_{dataset_version}.csv"
test_csv  = f"data/reacher6_test_{dataset_version}.csv"
dataset_tag = f"reacher6_v{dataset_version}"

os.makedirs("models", exist_ok=True)

# ============================================================
# 1. General settings
# ============================================================

matplotlib.rcParams["figure.figsize"] = [9, 6]

base_seed = 20251130
np.random.seed(base_seed)
tf.random.set_seed(base_seed)

HP_SEEDS = [base_seed, base_seed + 1, base_seed + 2]

# ============================================================
# 2. Loading Reacher6 data
# ============================================================

print(f"Loading training data from: {train_csv}")
print(f"Loading test     data from: {test_csv}")

df_train = pd.read_csv(train_csv)
df_test  = pd.read_csv(test_csv)

# Reacher6: x in R^3, q in R^6, dx in R^3, dq in R^6 → 12 inputs, 6 outputs
feature_cols = ["x", "y", "z",
                "q1", "q2", "q3", "q4", "q5", "q6",
                "dx", "dy", "dz"]
target_cols  = ["dq1", "dq2", "dq3", "dq4", "dq5", "dq6"]

X_train = df_train[feature_cols].values
Y_train = df_train[target_cols].values

X_test  = df_test[feature_cols].values
Y_test  = df_test[target_cols].values

print("Train shape X:", X_train.shape, "Y:", Y_train.shape)
print("Test  shape X:", X_test.shape,  "Y:", Y_test.shape)


# ============================================================
# 3. Scaling and train/validation split
# ============================================================

x_scaler = StandardScaler()
y_scaler = StandardScaler()

X_train_scaled = x_scaler.fit_transform(X_train)
X_test_scaled  = x_scaler.transform(X_test)

Y_train_scaled = y_scaler.fit_transform(Y_train)
Y_test_scaled  = y_scaler.transform(Y_test)

input_dim  = X_train.shape[1]
output_dim = Y_train.shape[1]

X_tr, X_val, Y_tr, Y_val = train_test_split(
    X_train_scaled, Y_train_scaled,
    test_size=0.2,
    random_state=42
)

print("Train/Val split:")
print("  X_tr:", X_tr.shape, "Y_tr:", Y_tr.shape)
print("  X_val:", X_val.shape, "Y_val:", Y_val.shape)



# 4. Function to build ANN (MLP) model

def build_model(nh, lr):
    
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(input_dim,)),
        tf.keras.layers.Dense(nh, activation="relu"),
        tf.keras.layers.Dense(nh, activation="relu"),
        tf.keras.layers.Dense(output_dim)
    ])

    model.compile(
        loss=tf.keras.losses.MSE,
        optimizer=tf.keras.optimizers.Adam(learning_rate=lr),
        metrics=["MSE", "MAE"]
    )
    return model


# PART A — BASE ANN MODEL

print(f"\n BASE ANN MODEL ({dataset_tag}) ")

nh_base = 64
lr_base = 1e-3
nepochs_base = 100
batch_size_base = 64

np.random.seed(base_seed)
tf.random.set_seed(base_seed)

model_base = build_model(nh_base, lr_base)
print(model_base.summary())

history_base = model_base.fit(
    X_tr, Y_tr,
    validation_data=(X_val, Y_val),
    epochs=nepochs_base,
    batch_size=batch_size_base,
    verbose=1
)

print(f"Final train loss (base): {history_base.history['loss'][-1]:.6f}")
print(f"Final val loss   (base): {history_base.history['val_loss'][-1]:.6f}")


# --- Test evaluation (original scale) ---
Y_test_pred_scaled = model_base.predict(X_test_scaled)
Y_test_pred = y_scaler.inverse_transform(Y_test_pred_scaled)

mse_test_base = np.mean((Y_test - Y_test_pred) ** 2)
mae_test_base = np.mean(np.abs(Y_test - Y_test_pred))
r2_test_base  = r2_score(Y_test, Y_test_pred)

print("=======================================")
print("BASE ANN - Test MSE: ", mse_test_base)
print("BASE ANN - Test MAE: ", mae_test_base)
print("BASE ANN - Test R^2:", r2_test_base)
print("=======================================")


# --- Plot LOSS (MSE) train vs validation ---
plt.figure()
plt.plot(history_base.history["loss"],     'r')
plt.plot(history_base.history["val_loss"], 'b')
plt.xlabel("Epoch")
plt.ylabel("Loss (MSE)")
plt.title(f"Base ANN – Training vs Validation loss ({dataset_tag})")
plt.legend(["train", "val"])
plt.grid(True)
plt.tight_layout()
plt.savefig(f"models/{dataset_tag}_loss_base_ann.png", dpi=200)
plt.show()


# --- Plot MAE train vs validation ---
train_mae_base = history_base.history["MAE"]
val_mae_base   = history_base.history["val_MAE"]

plt.figure()
plt.plot(train_mae_base, 'r')
plt.plot(val_mae_base,   'b')
plt.xlabel("Epoch")
plt.ylabel("MAE")
plt.title(f"Base ANN – Training vs Validation MAE ({dataset_tag})")
plt.legend(["train", "val"])
plt.grid(True)
plt.tight_layout()
plt.savefig(f"models/{dataset_tag}_mae_base_ann.png", dpi=200)
plt.show()


# --- Save base model and scalers ---
model_base.save(f"models/{dataset_tag}_model_base_ann.h5")
joblib.dump(x_scaler, f"models/{dataset_tag}_x_scaler.pkl")
joblib.dump(y_scaler, f"models/{dataset_tag}_y_scaler.pkl")

print("Base ANN model and scalers saved in models/")


# ============================================================
# PART B — ANN HYPER-PARAMETER SEARCH
# ============================================================

print(f"\n ANN HYPER-PARAMETER SEARCH ({dataset_tag}) ")

configs = [
    {"name": "nh32_lr1e-3", "nh": 32, "lr": 1e-3},
    {"name": "nh32_lr5e-4", "nh": 32, "lr": 5e-4},
    {"name": "nh64_lr1e-3", "nh": 64, "lr": 1e-3},
    {"name": "nh64_lr5e-4", "nh": 64, "lr": 5e-4},
]

nepochs_grid = 100
batch_size_grid = 64

results = []
histories_grid = []

for cfg in configs:
    print("\n--------------------------------------")
    print(f"Config: {cfg['name']}")
    print("  nh =", cfg["nh"], " lr =", cfg["lr"])

    for i_seed, seed in enumerate(HP_SEEDS):
        print(f"    > Seed: {seed}")
        np.random.seed(seed)
        tf.random.set_seed(seed)

        model = build_model(cfg["nh"], cfg["lr"])

        start_time = time.time()

        history = model.fit(
            X_tr, Y_tr,
            validation_data=(X_val, Y_val),
            epochs=nepochs_grid,
            batch_size=batch_size_grid,
            verbose=0
        )

        train_time = time.time() - start_time
        print(f"      Training time: {train_time:.2f} s")

        Y_test_pred_scaled = model.predict(X_test_scaled)
        Y_test_pred = y_scaler.inverse_transform(Y_test_pred_scaled)

        mse_test_cfg = np.mean((Y_test - Y_test_pred) ** 2)
        mae_test_cfg = np.mean(np.abs(Y_test - Y_test_pred))
        r2_test_cfg  = r2_score(Y_test, Y_test_pred)

        print(f"      Test MSE: {mse_test_cfg:.6f}")
        print(f"      Test MAE: {mae_test_cfg:.6f}")
        print(f"      Test R^2: {r2_test_cfg:.6f}")

        results.append({
            "config": cfg["name"],
            "nh": cfg["nh"],
            "lr": cfg["lr"],
            "seed": seed,
            "epochs": nepochs_grid,
            "batch_size": batch_size_grid,
            "train_time_s": train_time,
            "test_mse": mse_test_cfg,
            "test_mae": mae_test_cfg,
            "test_r2": r2_test_cfg
        })

        if i_seed == 0:
            histories_grid.append({
                "config": cfg["name"],
                "history": history
            })

            # LOSS
            plt.figure()
            plt.plot(history.history["loss"],     'r')
            plt.plot(history.history["val_loss"], 'b')
            plt.xlabel("Epoch")
            plt.ylabel("Loss (MSE)")
            plt.title(f"ANN Loss – {cfg['name']} ({dataset_tag})")
            plt.legend(["train", "val"])
            plt.grid(True)
            plt.tight_layout()
            plt.savefig(f"models/{dataset_tag}_loss_{cfg['name']}.png", dpi=200)
            plt.close()

            # MAE
            train_mae = history.history["MAE"]
            val_mae   = history.history["val_MAE"]

            plt.figure()
            plt.plot(train_mae, 'r')
            plt.plot(val_mae,   'b')
            plt.xlabel("Epoch")
            plt.ylabel("MAE")
            plt.title(f"ANN MAE – {cfg['name']} ({dataset_tag})")
            plt.legend(["train", "val"])
            plt.grid(True)
            plt.tight_layout()
            plt.savefig(f"models/{dataset_tag}_mae_{cfg['name']}.png", dpi=200)
            plt.close()

        model_path = f"models/{dataset_tag}_ann_{cfg['name']}_seed{seed}.h5"
        model.save(model_path)
        print(f"      Model saved to {model_path}")


results_df = pd.DataFrame(results)
print("\n===== ANN: DETAILED RESULTS OF HYPERPARAMETER SEARCH =====")
print(results_df)

results_df.to_csv(f"models/{dataset_tag}_ann_hyperparam_results_all.csv", index=False)
print("Saved detailed ANN results.")

summary_df = (
    results_df
    .groupby("config")
    .agg(
        nh=("nh", "first"),
        lr=("lr", "first"),
        mean_train_time=("train_time_s", "mean"),
        std_train_time=("train_time_s", "std"),
        mean_test_mse=("test_mse", "mean"),
        std_test_mse=("test_mse", "std"),
        mean_test_mae=("test_mae", "mean"),
        std_test_mae=("test_mae", "std"),
        mean_test_r2=("test_r2", "mean"),
        std_test_r2=("test_r2", "std"),
    )
    .reset_index()
)

print("\n ANN: SUMMARY (MEAN ± STD OVER SEEDS) ")
print(summary_df)

summary_df.to_csv(
    f"models/{dataset_tag}_ann_hyperparam_results_summary.csv", index=False
)
print("Saved ANN summary.")


# --- Graphical comparison between ANN configurations (val_loss and val_MAE) ---
plt.figure(figsize=(10, 6))
for item in histories_grid:
    h = item["history"]
    plt.plot(h.history["val_loss"], label=item["config"])
plt.xlabel("Epoch")
plt.ylabel("Validation Loss (MSE)")
plt.title(f"ANN Hyperparameter search – Validation loss comparison ({dataset_tag})")
plt.legend(loc="upper right")
plt.grid(True)
plt.tight_layout()
plt.savefig(f"models/{dataset_tag}_ann_val_loss_comparison.png", dpi=200)
plt.show()

plt.figure(figsize=(10, 6))
for item in histories_grid:
    h = item["history"]
    plt.plot(h.history["val_MAE"], label=item["config"])
plt.xlabel("Epoch")
plt.ylabel("Validation MAE")
plt.title(f"ANN Hyperparameter search – Validation MAE comparison ({dataset_tag})")
plt.legend(loc="upper right")
plt.grid(True)
plt.tight_layout()
plt.savefig(f"models/{dataset_tag}_ann_val_mae_comparison.png", dpi=200)
plt.show()


# PART C — NON-ANN MODELS (scikit-learn) and COMPARISON

print(f"\n NON-ANN MODELS ({dataset_tag}) ")

non_ann_results = []

X_full_tr = X_train_scaled
Y_full_tr = Y_train_scaled


def eval_regressor(name, regressor):
    start_time = time.time()
    regressor.fit(X_full_tr, Y_full_tr)
    train_time = time.time() - start_time

    Y_test_pred_scaled = regressor.predict(X_test_scaled)
    Y_test_pred = y_scaler.inverse_transform(Y_test_pred_scaled)

    mse_test = np.mean((Y_test - Y_test_pred) ** 2)
    mae_test = np.mean(np.abs(Y_test - Y_test_pred))
    r2_test  = r2_score(Y_test, Y_test_pred)

    print("--------------------------------------")
    print(f"{name}:")
    print(f"  Train time: {train_time:.2f} s")
    print(f"  Test MSE: {mse_test:.6f}")
    print(f"  Test MAE: {mae_test:.6f}")
    print(f"  Test R^2: {r2_test:.6f}")

    non_ann_results.append({
        "model": name,
        "train_time_s": train_time,
        "test_mse": mse_test,
        "test_mae": mae_test,
        "test_r2": r2_test
    })


# 1) Linear Regression
lin_reg = LinearRegression()
eval_regressor("LinearRegression", lin_reg)

# 2) KNN Regressor
for k in [3, 5, 10, 20]:
    knn = KNeighborsRegressor(n_neighbors=k, weights="distance")
    eval_regressor(f"KNN_k={k}", knn)

# 3) Random Forest
for n_estimators in [50, 100]:
    for max_depth in [None, 10]:
        rf = RandomForestRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            random_state=base_seed,
            n_jobs=-1
        )
        eval_regressor(f"RF_n{n_estimators}_depth{max_depth}", rf)

non_ann_df = pd.DataFrame(non_ann_results)
non_ann_df.to_csv(f"models/{dataset_tag}_non_ann_results.csv", index=False)
print("\nSaved non-ANN results.")



# PART D — ANN vs NON-ANN COMPARISON PLOTS

print("\n ANN vs NON-ANN COMPARISON ")

best_idx = summary_df["mean_test_r2"].idxmax()
best_ann_row = summary_df.loc[best_idx]

best_ann_name = f"ANN_{best_ann_row['config']}"
best_ann_mse  = best_ann_row["mean_test_mse"]
best_ann_mae  = best_ann_row["mean_test_mae"]
best_ann_r2   = best_ann_row["mean_test_r2"]

model_names = [best_ann_name] + list(non_ann_df["model"])
mse_values  = [best_ann_mse] + list(non_ann_df["test_mse"])
mae_values  = [best_ann_mae] + list(non_ann_df["test_mae"])
r2_values   = [best_ann_r2]  + list(non_ann_df["test_r2"])

x_pos = np.arange(len(model_names))

# --- MSE comparison ---
plt.figure(figsize=(8, 6))
plt.bar(x_pos, mse_values)
plt.xticks(x_pos, model_names, rotation=45, ha="right")
plt.ylabel("Test MSE")
plt.title(f"MSE comparison – ANN vs non-ANN ({dataset_tag})")
plt.tight_layout()
plt.grid(axis="y", linestyle="--", alpha=0.5)
plt.savefig(f"models/{dataset_tag}_comparison_mse.png", dpi=200)
plt.show()

# --- MAE comparison ---
plt.figure(figsize=(8, 6))
plt.bar(x_pos, mae_values)
plt.xticks(x_pos, model_names, rotation=45, ha="right")
plt.ylabel("Test MAE")
plt.title(f"MAE comparison – ANN vs non-ANN ({dataset_tag})")
plt.tight_layout()
plt.grid(axis="y", linestyle="--", alpha=0.5)
plt.savefig(f"models/{dataset_tag}_comparison_mae.png", dpi=200)
plt.show()

# --- R^2 comparison ---
plt.figure(figsize=(8, 6))
plt.bar(x_pos, r2_values)
plt.xticks(x_pos, model_names, rotation=45, ha="right")
plt.ylabel("Test R²")
plt.title(f"R² comparison – ANN vs non-ANN ({dataset_tag})")
plt.tight_layout()
plt.grid(axis="y", linestyle="--", alpha=0.5)
plt.savefig(f"models/{dataset_tag}_comparison_r2.png", dpi=200)
plt.show()

print("Done.")

