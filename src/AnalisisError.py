import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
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


# ==============================
# MODEL
# ==============================

model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)


model.fit(X_train, Y_train)


# ==============================
# PREDIKSI
# ==============================

Y_pred = model.predict(X_test)


# ==============================
# MEMBUAT TABEL HASIL
# ==============================

hasil = X_test.copy()

hasil["harga_asli"] = Y_test.values

hasil["harga_prediksi"] = Y_pred

hasil["error"] = (
    hasil["harga_asli"] -
    hasil["harga_prediksi"]
)

hasil["error_absolut"] = (
    abs(hasil["error"])
)


# ==============================
# EVALUASI
# ==============================

mae = mean_absolute_error(
    Y_test,
    Y_pred
)

r2 = r2_score(
    Y_test,
    Y_pred
)


print("====================================")
print("       ANALISIS ERROR MODEL")
print("====================================")

print()

print("MAE :", mae)

print("R²  :", r2)


# ==============================
# 10 ERROR TERBESAR
# ==============================

error_terbesar = hasil.sort_values(
    by="error_absolut",
    ascending=False
).head(10)


print()
print("====================================")
print("       10 ERROR TERBESAR")
print("====================================")

print(
    error_terbesar[
        [
            "harga_asli",
            "harga_prediksi",
            "error_absolut"
        ]
    ]
)


# ==============================
# GRAFIK HARGA ASLI VS PREDIKSI
# ==============================

plt.figure(figsize=(8, 6))

plt.scatter(
    Y_test,
    Y_pred
)

plt.plot(
    [Y_test.min(), Y_test.max()],
    [Y_test.min(), Y_test.max()]
)

plt.xlabel("Harga Asli")

plt.ylabel("Harga Prediksi")

plt.title("Harga Asli vs Harga Prediksi")

plt.grid()

plt.tight_layout()

plt.show()


# ==============================
# GRAFIK ERROR
# ==============================

plt.figure(figsize=(9, 5))

plt.hist(
    hasil["error_absolut"],
    bins=20
)

plt.xlabel("Error Absolut")

plt.ylabel("Jumlah Rumah")

plt.title("Distribusi Error Prediksi")

plt.grid()

plt.tight_layout()

plt.show()