import os
import json
import joblib
import pandas as pd
from django.conf import settings
from django.shortcuts import render, redirect, get_object_or_404
from .models import RiwayatPrediksi

# Load model Random Forest & hasil evaluasi satu kali saat server dijalankan
MODEL_PATH = os.path.join(settings.BASE_DIR, "ml_engine", "model_gizi.joblib")
METRICS_PATH = os.path.join(settings.BASE_DIR, "ml_engine", "eval_metrics.json")
DATA_PATH = os.path.join(settings.BASE_DIR, "dataset", "nutrition.csv")

model_gizi = joblib.load(MODEL_PATH)

with open(METRICS_PATH, "r", encoding="utf-8") as f:
    eval_metrics = json.load(f)

# Load seluruh 1.346 menu makanan & minuman langsung dari nutrition.csv
df_csv = pd.read_csv(DATA_PATH)
df_csv.columns = df_csv.columns.str.strip().str.lower()
df_csv["name"] = df_csv["name"].astype(str).str.strip()
df_csv = df_csv.drop_duplicates(subset=["name"]).dropna(
    subset=["name", "calories", "proteins", "fat", "carbohydrate"]
)

SEMUA_MENU = [
    {
        "nama": row["name"],
        "calories": float(row["calories"]),
        "proteins": float(row["proteins"]),
        "fat": float(row["fat"]),
        "carbohydrate": float(row["carbohydrate"]),
    }
    for _, row in df_csv.iterrows()
]
SEMUA_MENU_JSON = json.dumps(SEMUA_MENU).replace("</", "<\\/")

# 15 Contoh Makanan Populer (Data Asli CSV per 100g)
CONTOH_MAKANAN = [
    {"nama": "Nasi Goreng", "calories": 276.0, "proteins": 3.2, "fat": 3.2, "carbohydrate": 30.2},
    {"nama": "Nasi Uduk", "calories": 253.3, "proteins": 4.3, "fat": 21.0, "carbohydrate": 11.7},
    {"nama": "Nasi jagung", "calories": 357.0, "proteins": 8.8, "fat": 0.5, "carbohydrate": 79.5},
    {"nama": "Bakso", "calories": 76.0, "proteins": 4.1, "fat": 2.5, "carbohydrate": 9.2},
    {"nama": "Mie bakso", "calories": 114.0, "proteins": 5.3, "fat": 3.0, "carbohydrate": 16.4},
    {"nama": "Siomay", "calories": 95.3, "proteins": 4.4, "fat": 2.2, "carbohydrate": 14.4},
    {"nama": "Gado-gado", "calories": 137.0, "proteins": 6.1, "fat": 3.2, "carbohydrate": 21.0},
    {"nama": "Ketoprak", "calories": 153.0, "proteins": 7.9, "fat": 7.7, "carbohydrate": 13.0},
    {"nama": "Pempek kapal selam", "calories": 152.0, "proteins": 4.5, "fat": 2.3, "carbohydrate": 28.2},
    {"nama": "Tempe Goreng", "calories": 328.0, "proteins": 18.4, "fat": 23.2, "carbohydrate": 12.8},
    {"nama": "Tahu goreng", "calories": 115.0, "proteins": 9.7, "fat": 8.5, "carbohydrate": 2.5},
    {"nama": "Sate Bandeng", "calories": 283.0, "proteins": 12.1, "fat": 16.8, "carbohydrate": 20.9},
    {"nama": "Rendang sapi masakan", "calories": 193.0, "proteins": 22.6, "fat": 7.9, "carbohydrate": 7.8},
    {"nama": "Rawon masakan", "calories": 60.0, "proteins": 5.4, "fat": 2.5, "carbohydrate": 4.0},
    {"nama": "Martabak manis", "calories": 265.3, "proteins": 4.7, "fat": 5.5, "carbohydrate": 49.3},
]

# 11 Contoh Minuman Populer (Data Asli CSV per 100g)
CONTOH_MINUMAN = [
    {"nama": "Kelapa Muda air", "calories": 17.0, "proteins": 0.2, "fat": 0.1, "carbohydrate": 3.8},
    {"nama": "Susu Sapi", "calories": 61.0, "proteins": 3.2, "fat": 3.5, "carbohydrate": 4.3},
    {"nama": "Susu Kedelai", "calories": 41.0, "proteins": 3.5, "fat": 2.5, "carbohydrate": 5.0},
    {"nama": "Susu Kambing", "calories": 64.0, "proteins": 4.3, "fat": 2.3, "carbohydrate": 6.6},
    {"nama": "Susu Skim (tak berlemak)", "calories": 36.0, "proteins": 3.5, "fat": 0.1, "carbohydrate": 5.1},
    {"nama": "Susu Kental Manis", "calories": 336.0, "proteins": 8.2, "fat": 10.0, "carbohydrate": 55.0},
    {"nama": "Susu Kental Tak Manis", "calories": 138.0, "proteins": 7.0, "fat": 7.9, "carbohydrate": 9.9},
    {"nama": "Es Sirup", "calories": 44.8, "proteins": 0.0, "fat": 0.0, "carbohydrate": 11.3},
    {"nama": "Es Mambo", "calories": 152.0, "proteins": 0.0, "fat": 0.0, "carbohydrate": 37.6},
    {"nama": "Es krim", "calories": 210.0, "proteins": 4.0, "fat": 12.5, "carbohydrate": 20.6},
    {"nama": "Tomat air (juice) segar", "calories": 20.0, "proteins": 1.0, "fat": 0.2, "carbohydrate": 3.5},
]


def index(request):
    hasil = None

    if request.method == "POST":
        nama_makanan = request.POST.get("nama_makanan", "").strip() or "Menu Tanpa Nama"
        calories = float(request.POST.get("calories", 0))
        proteins = float(request.POST.get("proteins", 0))
        fat = float(request.POST.get("fat", 0))
        carbohydrate = float(request.POST.get("carbohydrate", 0))

        # Susun DataFrame sesuai urutan kolom saat pelatihan model
        fitur_input = pd.DataFrame(
            [[calories, proteins, fat, carbohydrate]],
            columns=["calories", "proteins", "fat", "carbohydrate"],
        )

        prediksi = int(model_gizi.predict(fitur_input)[0])
        proba = model_gizi.predict_proba(fitur_input)[0]
        keyakinan = round(float(proba[prediksi]) * 100, 2)

        if prediksi == 1:
            kategori = "Padat Energi / Perlu Porsi Terukur"
            saran = (
                "Menu ini memiliki kepadatan kalori, lemak, atau karbohidrat yang tinggi per 100g. "
                "Sebaiknya batasi porsi dan imbangi dengan sayur serta air putih."
            )
            is_padat = True
        else:
            kategori = "Aman / Gizi Relatif Seimbang"
            saran = (
                "Kandungan kalori dan makronutrien menu ini tergolong terkontrol per 100g. "
                "Tetap jaga variasi lauk dan kecukupan serat harian."
            )
            is_padat = False

        # Simpan hasil ke database SQLite
        RiwayatPrediksi.objects.create(
            nama_makanan=nama_makanan,
            calories=calories,
            proteins=proteins,
            fat=fat,
            carbohydrate=carbohydrate,
            hasil_kategori=kategori,
            is_padat_energi=is_padat,
            probabilitas=keyakinan,
        )

        hasil = {
            "nama_makanan": nama_makanan,
            "calories": calories,
            "proteins": proteins,
            "fat": fat,
            "carbohydrate": carbohydrate,
            "kategori": kategori,
            "is_padat_energi": is_padat,
            "keyakinan": keyakinan,
            "saran": saran,
        }

    riwayat = RiwayatPrediksi.objects.all()[:10]
    context = {
        "hasil": hasil,
        "riwayat": riwayat,
        "contoh_makanan": CONTOH_MAKANAN,
        "contoh_minuman": CONTOH_MINUMAN,
        "semua_menu": SEMUA_MENU,
        "semua_menu_json": SEMUA_MENU_JSON,
    }
    return render(request, "predictor/index.html", context)


def evaluasi(request):
    context = {"metrics": eval_metrics}
    return render(request, "predictor/evaluasi.html", context)


def hapus_riwayat(request, pk):
    if request.method == "POST":
        item = get_object_or_404(RiwayatPrediksi, pk=pk)
        item.delete()
    return redirect("index")