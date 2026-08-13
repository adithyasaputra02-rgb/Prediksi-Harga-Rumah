import pandas as pd
import joblib
import os

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score


# ==============================
# PATH PROJECT
# ==============================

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

MODEL_DIR = os.path.join(
    BASE_DIR,
    "model"
)

MODEL_PATH = os.path.join(
    MODEL_DIR,
    "model_rumah_final.pkl"
)


# ==============================
# LOAD DATA
# ==============================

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


X = data[fitur]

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
# MODEL FINAL
# ==============================

print()
print("Training Linear Regression...")

model = LinearRegression()

model.fit(
    X_train,
    Y_train
)

print("Training selesai!")


# ==============================
# PREDIKSI
# ==============================

Y_pred = model.predict(X_test)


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


print()
print("======================================")
print("       MODEL FINAL")
print("======================================")

print("Model : Linear Regression")

print(
    "MAE   :",
    mae
)

print(
    "R²    :",
    r2
)


# ==============================
# SIMPAN MODEL
# ==============================

os.makedirs(
    MODEL_DIR,
    exist_ok=True
)

joblib.dump(
    model,
    MODEL_PATH
)

print()
print("Model berhasil disimpan!")

print(
    "Lokasi :",
    MODEL_PATH
)