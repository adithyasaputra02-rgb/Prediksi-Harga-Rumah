import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score

# Membaca dataset
data = pd.read_csv("rumah.csv")

# Menentukan X dan Y
X = data[[
    "luas_tanah",
    "luas_bangunan",
    "kamar_tidur",
    "kamar_mandi",
    "jumlah_lantai"
]]

Y = data["harga"]

# Membagi data training dan testing
X_train, X_test, Y_train, Y_test = train_test_split(
    X,
    Y,
    test_size=0.2,
    random_state=42
)

print("Jumlah data training:", len(X_train))
print("Jumlah data testing :", len(X_test))

# Membuat model
model = LinearRegression()

# Training model
model.fit(X_train, Y_train)

# Prediksi data testing
prediksi = model.predict(X_test)

print("\n=== HASIL PREDIKSI ===")

for i in range(len(prediksi)):
    print("Harga asli :", Y_test.iloc[i])
    print("Prediksi    :", prediksi[i])
    print()

# Evaluasi model
mae = mean_absolute_error(Y_test, prediksi)
r2 = r2_score(Y_test, prediksi)

print("=== EVALUASI MODEL ===")
print("MAE :", mae)
print("R²  :", r2)

# ==============================
# PREDIKSI RUMAH BARU
# ==============================

print("\n=== PREDIKSI RUMAH BARU ===")

luas_tanah = float(input("Luas tanah (m²): "))
luas_bangunan = float(input("Luas bangunan (m²): "))
kamar_tidur = int(input("Jumlah kamar tidur: "))
kamar_mandi = int(input("Jumlah kamar mandi: "))
jumlah_lantai = int(input("Jumlah lantai: "))

rumah_baru = pd.DataFrame([[
    luas_tanah,
    luas_bangunan,
    kamar_tidur,
    kamar_mandi,
    jumlah_lantai
]], columns=[
    "luas_tanah",
    "luas_bangunan",
    "kamar_tidur",
    "kamar_mandi",
    "jumlah_lantai"
])

harga_prediksi = model.predict(rumah_baru)

print("\nPrediksi harga rumah:")
print("Rp", round(harga_prediksi[0]))