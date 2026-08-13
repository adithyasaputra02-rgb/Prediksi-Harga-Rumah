import pandas as pd
import joblib
import matplotlib.pyplot as plt


# ==============================
# LOAD DATASET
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

fitur = [
    "luas_tanah",
    "luas_bangunan",
    "kamar_tidur",
    "kamar_mandi",
    "jumlah_lantai",
    "tahun_bangun",
    "jarak_pusat_kota",
    "jarak_stasiun",
    "kondisi_rumah"
]


# ==============================
# LOAD MODEL FINAL
# ==============================

MODEL_PATH = os.path.join(
    BASE_DIR,
    "model",
    "model_rumah_final.pkl"
)

model = joblib.load(MODEL_PATH)


# ==============================
# FEATURE IMPORTANCE
# ==============================

importance = model.feature_importances_


# ==============================
# MEMBUAT TABEL
# ==============================

hasil = pd.DataFrame({
    "Fitur": fitur,
    "Importance": importance
})


# Urutkan dari terbesar
hasil = hasil.sort_values(
    by="Importance",
    ascending=False
)


# ==============================
# TAMPILKAN HASIL
# ==============================

print("======================================")
print("       FEATURE IMPORTANCE")
print("======================================")

print()

print(hasil.to_string(index=False))


# ==============================
# GRAFIK
# ==============================

plt.figure(figsize=(10, 6))

plt.barh(
    hasil["Fitur"],
    hasil["Importance"]
)

plt.xlabel("Importance")

plt.ylabel("Fitur")

plt.title(
    "Feature Importance - Random Forest"
)

plt.gca().invert_yaxis()

plt.tight_layout()

plt.show()