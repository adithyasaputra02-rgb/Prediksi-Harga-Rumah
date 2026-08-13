import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score


# ==============================
# MEMBACA DATASET
# ==============================

import os

BASE_DIR = os.path.dirname(
    os.path.dirname(
        os.path.abspath(__file__)
    )
)

DATASET_PATH = os.path.join(
    BASE_DIR,
    "dataset",
    "rumah_noise.csv"
)

data = pd.read_csv(DATASET_PATH)


# ==============================
# FITUR
# ==============================

X = data[[
    "luas_tanah",
    "luas_bangunan",
    "kamar_tidur",
    "kamar_mandi",
    "jumlah_lantai",
    "tahun_bangun",
    "jarak_pusat_kota",
    "jarak_stasiun",
    "kondisi_rumah"
]]


# ==============================
# TARGET
# ==============================

Y = data["harga"]


# ==============================
# TRAINING & TESTING
# ==============================

X_train, X_test, Y_train, Y_test = train_test_split(
    X,
    Y,
    test_size=0.2,
    random_state=42
)


print("Jumlah data training:", len(X_train))
print("Jumlah data testing :", len(X_test))


# ==============================
# MEMBUAT MODEL
# ==============================

model_linear = LinearRegression()

model_tree = DecisionTreeRegressor(
    random_state=42
)

model_forest = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)


# ==============================
# TRAINING MODEL
# ==============================

model_linear.fit(X_train, Y_train)

model_tree.fit(X_train, Y_train)

model_forest.fit(X_train, Y_train)


# ==============================
# PREDIKSI
# ==============================

pred_linear = model_linear.predict(X_test)

pred_tree = model_tree.predict(X_test)

pred_forest = model_forest.predict(X_test)


# ==============================
# EVALUASI
# ==============================

mae_linear = mean_absolute_error(
    Y_test,
    pred_linear
)

r2_linear = r2_score(
    Y_test,
    pred_linear
)


mae_tree = mean_absolute_error(
    Y_test,
    pred_tree
)

r2_tree = r2_score(
    Y_test,
    pred_tree
)


mae_forest = mean_absolute_error(
    Y_test,
    pred_forest
)

r2_forest = r2_score(
    Y_test,
    pred_forest
)


# ==============================
# HASIL
# ==============================

print("\n")
print("======================================")
print("       PERBANDINGAN MODEL")
print("======================================")


print("\nLinear Regression")

print("MAE :", mae_linear)

print("R²  :", r2_linear)


print("\nDecision Tree")

print("MAE :", mae_tree)

print("R²  :", r2_tree)


print("\nRandom Forest")

print("MAE :", mae_forest)

print("R²  :", r2_forest)


# ==============================
# MENENTUKAN MODEL TERBAIK
# ==============================

hasil_model = {
    "Linear Regression": mae_linear,
    "Decision Tree": mae_tree,
    "Random Forest": mae_forest
}


model_terbaik = min(
    hasil_model,
    key=hasil_model.get
)


print("\n======================================")

print("MODEL TERBAIK")

print("======================================")

print(model_terbaik)

print(
    "MAE terbaik :",
    hasil_model[model_terbaik]
)


# ==============================
# GRAFIK MAE
# ==============================

nama_model = [
    "Linear Regression",
    "Decision Tree",
    "Random Forest"
]

nilai_mae = [
    mae_linear,
    mae_tree,
    mae_forest
]

plt.figure(figsize=(9, 5))

plt.bar(
    nama_model,
    nilai_mae
)

plt.title("Perbandingan MAE Model")

plt.xlabel("Model")

plt.ylabel("MAE")

plt.xticks(rotation=15)

plt.tight_layout()

plt.show()


# ==============================
# GRAFIK R²
# ==============================

nilai_r2 = [
    r2_linear,
    r2_tree,
    r2_forest
]

plt.figure(figsize=(9, 5))

plt.bar(
    nama_model,
    nilai_r2
)

plt.title("Perbandingan R² Model")

plt.xlabel("Model")

plt.ylabel("R²")

plt.xticks(rotation=15)

plt.tight_layout()

plt.show()