import tkinter as tk
from tkinter import messagebox
import pandas as pd
import joblib
import os



# ==============================
# LOAD MODEL
# ==============================

BASE_DIR = os.path.dirname(
    os.path.dirname(
        os.path.abspath(__file__)
    )
)

MODEL_PATH = os.path.join(
    BASE_DIR,
    "model",
    "model_rumah_final.pkl"
)

model = joblib.load(MODEL_PATH)

print("Model berhasil dimuat!")



# ==============================
# FUNGSI PREDIKSI
# ==============================

def prediksi_harga():

    try:

        luas_tanah = float(entry_luas_tanah.get())
        luas_bangunan = float(entry_luas_bangunan.get())
        kamar_tidur = int(entry_kamar_tidur.get())
        kamar_mandi = int(entry_kamar_mandi.get())
        jumlah_lantai = int(entry_jumlah_lantai.get())
        tahun_bangun = int(entry_tahun_bangun.get())
        jarak_pusat_kota = float(entry_jarak_kota.get())
        jarak_stasiun = float(entry_jarak_stasiun.get())
        kondisi_rumah = int(entry_kondisi.get())


        # ==============================
        # VALIDASI DATA
        # ==============================

        if luas_tanah <= 0:
            messagebox.showerror(
                "Input Salah",
                "Luas tanah harus lebih dari 0."
            )
            return


        if luas_bangunan <= 0:
            messagebox.showerror(
                "Input Salah",
                "Luas bangunan harus lebih dari 0."
            )
            return


        if kamar_tidur <= 0:
            messagebox.showerror(
                "Input Salah",
                "Jumlah kamar tidur harus lebih dari 0."
            )
            return


        if kamar_mandi <= 0:
            messagebox.showerror(
                "Input Salah",
                "Jumlah kamar mandi harus lebih dari 0."
            )
            return


        if jumlah_lantai <= 0:
            messagebox.showerror(
                "Input Salah",
                "Jumlah lantai harus lebih dari 0."
            )
            return


        if tahun_bangun < 1900 or tahun_bangun > 2026:
            messagebox.showerror(
                "Input Salah",
                "Tahun bangun harus antara 1900 dan 2026."
            )
            return


        if jarak_pusat_kota < 0:
            messagebox.showerror(
                "Input Salah",
                "Jarak pusat kota tidak boleh negatif."
            )
            return


        if jarak_stasiun < 0:
            messagebox.showerror(
                "Input Salah",
                "Jarak stasiun tidak boleh negatif."
            )
            return


        if kondisi_rumah < 1 or kondisi_rumah > 5:
            messagebox.showerror(
                "Input Salah",
                "Kondisi rumah harus antara 1 sampai 5."
            )
            return


        # ==============================
        # DATA RUMAH BARU
        # ==============================

        rumah_baru = pd.DataFrame([[
        luas_tanah,
        luas_bangunan,
        kamar_tidur,
        kamar_mandi,
        jumlah_lantai,
        tahun_bangun,
        jarak_pusat_kota,
        jarak_stasiun,
        kondisi_rumah
    ]], columns=[
        "luas_tanah",
        "luas_bangunan",
        "kamar_tidur",
        "kamar_mandi",
        "jumlah_lantai",
        "tahun_bangun",
        "jarak_pusat_kota",
        "jarak_stasiun",
        "kondisi_rumah"
    ])

        # ==============================
        # PREDIKSI
        # ==============================

        hasil = model.predict(rumah_baru)


        # ==============================
        # FORMAT HARGA
        # ==============================

        harga = f"Rp {hasil[0]:,.0f}".replace(",", ".")


        # ==============================
        # MENAMPILKAN HASIL
        # ==============================

        label_hasil.config(
            text="ESTIMASI HARGA\n" + harga
        )


    except ValueError:

        messagebox.showerror(
            "Input Salah",
            "Semua kolom harus diisi menggunakan angka."
        )


# ==============================
# FUNGSI RESET
# ==============================

def reset_data():

    entry_luas_tanah.delete(0, tk.END)
    entry_luas_bangunan.delete(0, tk.END)
    entry_kamar_tidur.delete(0, tk.END)
    entry_kamar_mandi.delete(0, tk.END)
    entry_jumlah_lantai.delete(0, tk.END)
    entry_tahun_bangun.delete(0, tk.END)
    entry_jarak_kota.delete(0, tk.END)
    entry_jarak_stasiun.delete(0, tk.END)
    entry_kondisi.delete(0, tk.END)

    label_hasil.config(
        text="ESTIMASI HARGA\n-"
    )


# ==============================
# WINDOW
# ==============================

window = tk.Tk()

window.title("Prediksi Harga Rumah")

window.geometry("600x760")

window.resizable(False, False)


# ==============================
# JUDUL
# ==============================

judul = tk.Label(
    window,
    text="🏠 PREDIKSI HARGA RUMAH",
    font=("Arial", 22, "bold")
)

judul.pack(pady=(25, 5))


subjudul = tk.Label(
    window,
    text="Machine Learning - Linear Regression",
    font=("Arial", 11)

)

subjudul.pack(pady=(0, 20))


# ==============================
# FRAME INPUT
# ==============================

frame_input = tk.Frame(window)

frame_input.pack()


# ==============================
# LUAS TANAH
# ==============================

tk.Label(
    frame_input,
    text="Luas tanah (m²)"
).grid(row=0, column=0, padx=10, pady=6, sticky="w")

entry_luas_tanah = tk.Entry(
    frame_input,
    width=25
)

entry_luas_tanah.grid(
    row=0,
    column=1,
    padx=10,
    pady=6
)


# ==============================
# LUAS BANGUNAN
# ==============================

tk.Label(
    frame_input,
    text="Luas bangunan (m²)"
).grid(row=1, column=0, padx=10, pady=6, sticky="w")

entry_luas_bangunan = tk.Entry(
    frame_input,
    width=25
)

entry_luas_bangunan.grid(
    row=1,
    column=1,
    padx=10,
    pady=6
)


# ==============================
# KAMAR TIDUR
# ==============================

tk.Label(
    frame_input,
    text="Jumlah kamar tidur"
).grid(row=2, column=0, padx=10, pady=6, sticky="w")

entry_kamar_tidur = tk.Entry(
    frame_input,
    width=25
)

entry_kamar_tidur.grid(
    row=2,
    column=1,
    padx=10,
    pady=6
)


# ==============================
# KAMAR MANDI
# ==============================

tk.Label(
    frame_input,
    text="Jumlah kamar mandi"
).grid(row=3, column=0, padx=10, pady=6, sticky="w")

entry_kamar_mandi = tk.Entry(
    frame_input,
    width=25
)

entry_kamar_mandi.grid(
    row=3,
    column=1,
    padx=10,
    pady=6
)


# ==============================
# JUMLAH LANTAI
# ==============================

tk.Label(
    frame_input,
    text="Jumlah lantai"
).grid(row=4, column=0, padx=10, pady=6, sticky="w")

entry_jumlah_lantai = tk.Entry(
    frame_input,
    width=25
)

entry_jumlah_lantai.grid(
    row=4,
    column=1,
    padx=10,
    pady=6
)


# ==============================
# TAHUN BANGUN
# ==============================

tk.Label(
    frame_input,
    text="Tahun bangun"
).grid(row=5, column=0, padx=10, pady=6, sticky="w")

entry_tahun_bangun = tk.Entry(
    frame_input,
    width=25
)

entry_tahun_bangun.grid(
    row=5,
    column=1,
    padx=10,
    pady=6
)


# ==============================
# JARAK PUSAT KOTA
# ==============================

tk.Label(
    frame_input,
    text="Jarak pusat kota (km)"
).grid(row=6, column=0, padx=10, pady=6, sticky="w")

entry_jarak_kota = tk.Entry(
    frame_input,
    width=25
)

entry_jarak_kota.grid(
    row=6,
    column=1,
    padx=10,
    pady=6
)


# ==============================
# JARAK STASIUN
# ==============================

tk.Label(
    frame_input,
    text="Jarak stasiun (km)"
).grid(row=7, column=0, padx=10, pady=6, sticky="w")

entry_jarak_stasiun = tk.Entry(
    frame_input,
    width=25
)

entry_jarak_stasiun.grid(
    row=7,
    column=1,
    padx=10,
    pady=6
)


# ==============================
# KONDISI RUMAH
# ==============================

tk.Label(
    frame_input,
    text="Kondisi rumah (1-5)"
).grid(row=8, column=0, padx=10, pady=6, sticky="w")

entry_kondisi = tk.Entry(
    frame_input,
    width=25
)

entry_kondisi.grid(
    row=8,
    column=1,
    padx=10,
    pady=6
)


# ==============================
# TOMBOL
# ==============================

frame_tombol = tk.Frame(window)

frame_tombol.pack(pady=25)


tombol_prediksi = tk.Button(
    frame_tombol,
    text="PREDIKSI HARGA",
    command=prediksi_harga,
    font=("Arial", 12, "bold"),
    width=18
)

tombol_prediksi.grid(
    row=0,
    column=0,
    padx=5
)


tombol_reset = tk.Button(
    frame_tombol,
    text="RESET",
    command=reset_data,
    font=("Arial", 12),
    width=10
)

tombol_reset.grid(
    row=0,
    column=1,
    padx=5
)


# ==============================
# HASIL
# ==============================

label_hasil = tk.Label(
    window,
    text="ESTIMASI HARGA\n-",
    font=("Arial", 18, "bold")
)

label_hasil.pack(pady=15)


# ==============================
# INFORMASI MODEL
# ==============================

info = tk.Label(
    window,
    text="Model: Linear Regression\n"
    "Dataset: 1000 data rumah",
    font=("Arial", 9)
)

info.pack(pady=10)


# ==============================
# MENJALANKAN APLIKASI
# ==============================

window.mainloop()