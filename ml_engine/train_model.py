"""
Judul Proyek   : Sistem Klasifikasi Kategori Gizi Makanan dan Minuman Indonesia
                 Berbasis Machine Learning (Random Forest)
Sumber Dataset : Indonesian Food and Drink Nutrition Dataset (Kaggle)
Link Dataset   : https://www.kaggle.com/datasets/open-source-indonesian-food-nutrition
Lisensi        : CC0: Public Domain
Metode         : Random Forest Classifier (Split 70% Training, 30% Testing)
"""

import os
import json
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)

# 1. Load Dataset Makanan Indonesia
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "dataset", "nutrition.csv")

df = pd.read_csv(DATA_PATH)
df.columns = df.columns.str.strip().str.lower()
print(f"Jumlah data awal: {len(df)} baris")

# 2. Preprocessing Data (Hapus duplikat nama & nilai kosong)
kolom_nutrisi = ["calories", "proteins", "fat", "carbohydrate"]
if "name" in df.columns:
    df = df.drop_duplicates(subset=["name"])

df_clean = df.dropna(subset=kolom_nutrisi).copy()
for col in kolom_nutrisi:
    df_clean[col] = pd.to_numeric(df_clean[col], errors="coerce")
df_clean = df_clean.dropna(subset=kolom_nutrisi)

print(f"Jumlah data bersih siap latih: {len(df_clean)} baris")

# 3. Feature Engineering (Pelabelan Kategori Gizi per 100g)
# Indeks Kepadatan Gizi mempertimbangkan kalori, lemak, karbohidrat, dan protein:
# Skor > 1.8 -> 1 (Padat Energi / Perlu Porsi Terukur)
# Skor <= 1.8 -> 0 (Aman / Gizi Seimbang)
skor_gizi = (
    (df_clean["calories"] / 250.0)
    + (df_clean["fat"] / 15.0)
    + (df_clean["carbohydrate"] / 45.0)
    - (df_clean["proteins"] / 20.0)
)
df_clean["kategori_gizi"] = (skor_gizi > 1.8).astype(int)

# 4. Menentukan Fitur (X) dan Target (y)
X = df_clean[kolom_nutrisi]
y = df_clean["kategori_gizi"]

# 5. Split Data: 70% Training dan 30% Testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.30, random_state=42, stratify=y
)

# 6. Pelatihan Model Random Forest
model = RandomForestClassifier(n_estimators=100, max_depth=6, random_state=42)
model.fit(X_train, y_train)

# 7. Evaluasi Model pada Data Testing (30%)
y_pred = model.predict(X_test)

acc = round(accuracy_score(y_test, y_pred) * 100, 2)
prec = round(precision_score(y_test, y_pred) * 100, 2)
rec = round(recall_score(y_test, y_pred) * 100, 2)
f1 = round(f1_score(y_test, y_pred) * 100, 2)
cm = confusion_matrix(y_test, y_pred)
tn, fp, fn, tp = cm.ravel()

importances = {
    col: round(float(val) * 100, 2)
    for col, val in zip(kolom_nutrisi, model.feature_importances_)
}

print("\n=== HASIL EVALUASI MODEL (70% TRAIN / 30% TEST) ===")
print(f"Total Data Latih (70%) : {len(X_train)} sampel")
print(f"Total Data Uji (30%)   : {len(X_test)} sampel")
print(f"Accuracy               : {acc}%")
print(f"Precision              : {prec}%")
print(f"Recall                 : {rec}%")
print(f"F1-Score               : {f1}%")
print(f"Confusion Matrix       -> TN: {tn}, FP: {fp}, FN: {fn}, TP: {tp}")
print("\nDetail Classification Report:")
print(
    classification_report(
        y_test,
        y_pred,
        target_names=["Aman / Seimbang (0)", "Padat Energi / Dibatasi (1)"],
    )
)

# 8. Simpan Model (.joblib) dan Hasil Evaluasi (.json)
model_path = os.path.join(os.path.dirname(__file__), "model_gizi.joblib")
metrics_path = os.path.join(os.path.dirname(__file__), "eval_metrics.json")

joblib.dump(model, model_path)

eval_data = {
    "total_dataset": int(len(df_clean)),
    "train_count": int(len(X_train)),
    "test_count": int(len(X_test)),
    "accuracy": acc,
    "precision": prec,
    "recall": rec,
    "f1_score": f1,
    "tn": int(tn),
    "fp": int(fp),
    "fn": int(fn),
    "tp": int(tp),
    "feature_importances": importances,
}

with open(metrics_path, "w", encoding="utf-8") as f:
    json.dump(eval_data, f, indent=4)

print(f"\nModel berhasil disimpan ke: {model_path}")
print(f"Metrik evaluasi disimpan ke: {metrics_path}")