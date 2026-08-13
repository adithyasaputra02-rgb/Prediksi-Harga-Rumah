# 🏠 Prediksi Harga Rumah dengan Machine Learning

Project Machine Learning untuk memprediksi harga rumah berdasarkan karakteristik rumah.

Project ini dibuat menggunakan Python dan beberapa algoritma Machine Learning untuk membandingkan performa model sebelum menentukan model final.

---

## 📌 Tujuan Project

Tujuan project ini adalah membuat model Machine Learning yang dapat memperkirakan harga rumah berdasarkan beberapa karakteristik seperti luas tanah, luas bangunan, jumlah kamar, kondisi rumah, dan jarak dari pusat kota.

---

## 🧠 Algoritma yang Digunakan

Project membandingkan tiga algoritma:

1. Linear Regression
2. Decision Tree Regression
3. Random Forest Regression

Model dievaluasi menggunakan:

- MAE (Mean Absolute Error)
- R² (R-Squared)
- Cross Validation

---

## 📊 Dataset

Dataset terdiri dari 1000 data rumah.

Fitur yang digunakan:

| Fitur | Keterangan |
|---|---|
| luas_tanah | Luas tanah dalam m² |
| luas_bangunan | Luas bangunan dalam m² |
| kamar_tidur | Jumlah kamar tidur |
| kamar_mandi | Jumlah kamar mandi |
| jumlah_lantai | Jumlah lantai |
| tahun_bangun | Tahun rumah dibangun |
| jarak_pusat_kota | Jarak dari pusat kota dalam km |
| jarak_stasiun | Jarak dari stasiun dalam km |
| kondisi_rumah | Kondisi rumah dengan skala 1-5 |

Target:

```text
harga