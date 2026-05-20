# Praktikum 7 — Kecerdasan Buatan: Jaringan Syaraf Tiruan 2


---

## Tujuan

Menerapkan konsep JST dalam kode Python menggunakan TensorFlow dan Keras untuk mengklasifikasikan spesies bunga Iris berdasarkan fitur morfologinya.

---

## Deskripsi

Repositori ini berisi implementasi neural network menggunakan **TensorFlow** dan **Keras** untuk menyelesaikan masalah klasifikasi multi-kelas pada dataset **Iris UCI**.

Model dibangun dengan arsitektur 4 layer Dense (1000 → 500 → 300 → 3 neuron) menggunakan fungsi aktivasi ReLU dan Softmax, lalu dilatih dengan optimizer Adam selama 50 epoch.

---

## Dataset

**Iris Dataset** — UCI Machine Learning Repository  
🔗 https://archive.ics.uci.edu/dataset/53/iris

| Fitur         | Keterangan                  |
|---------------|-----------------------------|
| sepal_length  | Panjang sepal (cm)          |
| sepal_width   | Lebar sepal (cm)            |
| petal_length  | Panjang petal (cm)          |
| petal_width   | Lebar petal (cm)            |
| species       | Label kelas (target)        |

Terdiri dari **150 sampel** dengan distribusi seimbang:

| Kelas           | Jumlah |
|-----------------|--------|
| Iris-setosa     | 50     |
| Iris-versicolor | 50     |
| Iris-virginica  | 50     |

---

## Struktur Repositori

```
├── iris_classification.py   # Source code utama (semua langkah percobaan)
├── iris.data                # Dataset Iris format UCI CSV (fallback lokal)
├── training_history.png     # Grafik loss & accuracy per epoch
├── confusion_matrix.png     # Visualisasi confusion matrix
└── README.md
```

---

## Persyaratan

- Python 3.x
- TensorFlow ≥ 2.x
- scikit-learn
- pandas
- numpy
- matplotlib
- seaborn

Install semua dependensi:

```bash
pip install tensorflow scikit-learn pandas numpy matplotlib seaborn
```

---

## Cara Menjalankan

```bash
python iris_classification.py
```

Saat program berjalan, akan muncul prompt untuk memasukkan data baru:

```
Masukkan sepal length (cm): 5.1
Masukkan sepal width  (cm): 3.5
Masukkan petal length (cm): 1.4
Masukkan petal width  (cm): 0.2
```

Output yang dihasilkan:
- Grafik training history → `training_history.png`
- Confusion matrix → `confusion_matrix.png`
- Tabel prediksi vs label asli di terminal
- Prediksi spesies untuk input manual

---

## Arsitektur Model

```
Input (4 fitur)
     ↓
Dense(1000, activation='relu')
     ↓
Dense(500,  activation='relu')
     ↓
Dense(300,  activation='relu')
     ↓
Dense(3,    activation='softmax')   ← Output: 3 kelas
```

| Layer  | Neuron | Aktivasi | Parameter  |
|--------|--------|----------|------------|
| Dense 1 | 1000  | ReLU     | 5,000      |
| Dense 2 | 500   | ReLU     | 500,500    |
| Dense 3 | 300   | ReLU     | 150,300    |
| Output  | 3     | Softmax  | 903        |
| **Total** |     |          | **656,703** |

---

## Konfigurasi Pelatihan

| Parameter   | Nilai                          |
|-------------|-------------------------------|
| Optimizer   | Adam                          |
| Loss        | sparse_categorical_crossentropy |
| Metric      | Accuracy                      |
| Epochs      | 50                            |
| Batch size  | 32                            |
| Split       | 80% train / 20% test          |

---

## Hasil

| Metrik         | Nilai   |
|----------------|---------|
| Loss           | 0.1243  |
| **Accuracy**   | **96.67%** |
| Data benar     | 29 / 30 |
| Data salah     | 1 / 30  |

### Prediksi Data Uji (30 sampel)

| No | Label Asli      | Prediksi        | Status  |
|----|-----------------|-----------------|---------|
| 1  | Iris-versicolor | Iris-versicolor | ✓ Benar |
| 2  | Iris-setosa     | Iris-setosa     | ✓ Benar |
| 3  | Iris-virginica  | Iris-virginica  | ✓ Benar |
| 9  | Iris-versicolor | Iris-virginica  | ✗ Salah |
| … | … | … | … |

### Contoh Prediksi Input Baru

```
Input   : sepal_length=5.1, sepal_width=3.5, petal_length=1.4, petal_width=0.2
Prediksi: Iris-setosa
Probabilitas: {'Iris-setosa': 1.0, 'Iris-versicolor': 0.0, 'Iris-virginica': 0.0}
```

---

## Alur Percobaan

1. **Import library** — TensorFlow, Keras, pandas, sklearn, seaborn
2. **Muat dataset** dari URL UCI / file lokal `iris.data`
3. **Encode label** string → numerik (LabelEncoder)
4. **Split data** 80% latih / 20% uji (`train_test_split`)
5. **Bangun model** Sequential dengan 4 Dense layer
6. **Compile** dengan Adam + sparse categorical crossentropy
7. **Latih model** selama 50 epoch
8. **Evaluasi** — loss & accuracy pada data uji
9. **Visualisasi** — grafik loss/accuracy per epoch
10. **Prediksi** — tabel prediksi vs label asli
11. **Confusion matrix** — heatmap visualisasi
12. **Input manual** — prediksi spesies untuk data baru
