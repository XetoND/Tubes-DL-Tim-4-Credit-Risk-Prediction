# Panduan Kolaborasi Tim (Git & Standar Reproducibility)

Dokumen ini menjadi pegangan bersama agar hasil kerja Data Engineer, Model Engineer, Evaluator, dan System Engineer langsung menyatu tanpa konflik.

---

## 1. Aturan Branch Git

Jangan langsung *push* eksperimen mentah ke `main`. Gunakan branch per peran:

- `feat/preprocessing` — Ratu (Data Engineer)
- `feat/model-baseline` — Clara (Model Engineer 1)
- `feat/model-mlp` — Alvin (Model Engineer 2)
- `feat/evaluation` — Muti (Evaluator)
- `feat/system-streamlit` — Seto (System Engineer)

Alur singkat:
```bash
git checkout main
git pull origin main
git checkout -b feat/<nama-branch>
# ... kerjakan bagian masing-masing ...
git add .
git commit -m "feat(<peran>): deskripsi singkat perubahan"
git push -u origin feat/<nama-branch>
```
Lalu buat **Pull Request** ke `main` agar dicek reproducibility-nya sebelum di-merge.

---

## 2. Standar Reproducibility Wajib (Sesuai Template Laporan)

1. **Path Relatif:** Seluruh notebook wajib memakai path relatif terhadap folder `notebooks/` (contoh: `../data/processed/scaled/train.csv`, bukan `/content/drive/...`).
2. **Jumlah Fitur Konsisten:** Semua split menggunakan tepat **18 fitur** (19 kolom termasuk `target`) sesuai `models/preprocessor.joblib`.
3. **Minimal 3 Random Seed:** Pelatihan model baseline & usulan wajib diulang pada minimal 3 seed:
   ```python
   SEEDS = [42, 100, 2026]
   ```
   Laporkan **rerata ± simpangan baku** di Tabel 4 laporan.
4. **Penanganan Imbalance (6,70% gagal bayar):** `class_weight` / `scale_pos_weight` / SMOTE **hanya boleh diterapkan pada data `train`**, jangan pernah menyentuh `val` atau `test`.
5. **Catat Waktu Inferensi (ms) & Jumlah Parameter:** Dibutuhkan untuk Tabel 4 laporan dan evaluasi prototipe (Bagian 4.4).
6. **Simpan Artefak Model ke `models/`:** Ikuti nama file di [`models/README.md`](models/README.md) agar aplikasi Streamlit otomatis mengenali model tanpa ubah kode UI.
