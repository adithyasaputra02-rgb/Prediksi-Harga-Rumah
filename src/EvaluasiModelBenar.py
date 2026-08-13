import pandas as pd
import joblib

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
# MEMBAGI DATA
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

model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)


# ==============================
# TRAINING
# ==============================

print("\nTraining model...")

model.fit(X_train, Y_train)

print("Training selesai!")


# ==============================
# PREDIKSI DATA TESTING
# ==============================

Y_pred = model.predict(X_test)


# ==============================
# EVALUASI
# ==============================

mae = mean_absolute_error(Y_test, Y_pred)

r2 = r2_score(Y_test, Y_pred)


print("\n=== EVALUASI MODEL YANG BENAR ===")

print("MAE :", mae)

print("R²  :", r2)


# ==============================
# SIMPAN MODEL
# ==============================

MODEL_DIR = os.path.join(
    BASE_DIR,
    "model"
)

os.makedirs(MODEL_DIR, exist_ok=True)

MODEL_PATH = os.path.join(
    MODEL_DIR,
    "model_rumah_final.pkl"
)

joblib.dump(model, MODEL_PATH)


print("\nModel final berhasil disimpan!")

print("Nama file : model_rumah_final.pkl")