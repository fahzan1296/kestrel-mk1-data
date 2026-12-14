CHANGELOG
=========

Semua perubahan penting dicatat di sini. Format mengikuti Keep a Changelog;
versi awalnya `0.x` (pra-1.0, belum stabil).

## 0.1.0 — 2026-12-14

### Ditambahkan
- Pembaca format rekam **KMRCDS01** (`src/kmrcds01.py`): validasi penanda,
  versi, dan ukuran rekam; pembacaan header, seluruh rekam, dan iterasi bundel.
- Encoder fitur nilai (`src/fitur.py`): 12×64 satu-panas + fitur giliran dan
  separuh (770 dim), sisi aktif dinormalkan ke putih (flip vertikal `kotak ^ 56`).
- Trainer jaringan nilai gen-1 (`src/trainer.py`): regresi skor search diperhalus
  hasil permainan (`bobot_hasil`), Adam mini-batch, kuantisasi int8 per tensor.
- Uji kontrak (`tests/`): 10 kasus terhadap fixture dari mesin kestrel-mk1 nyata.
- Notebook Kaggle (`notebooks/latihan-01.ipynb`) bertiga gerbang verifikasi.
- CI GitHub Actions: `pytest -q` pada setiap push/PR.

## 0.2.0 — 2026-12-14

### Diubah
- Trainer gen-1 difinalkan: kapasitas efektif H=128 (H=256 membunuh ReLU dan
  lebih buruk: 224 cp vs 168 cp), epok 40 → 80, pemisahan uji per posisi.
- Metrik trainer kini lengkap: `rmse_uji`, `korelasi_uji`, `tanda_benar`,
  `aktif`, `latih`/`uji`/`rekam` — bukan hanya kerugian akhir.
- Posisi mate (`|skor| >= 20000`) disaring dari latihan dan metrik.

### Diperbaiki
- Kuantisasi int8: bias kini **float32**, bukan int32. Pembulatan int32
  menghilangkan bias (nilai orde 1e-3) dan membuat rmse 678 cp vs 183 cp.
- Latihan kini ternormalisasi (`target / CP_KLIP`), gradien terklip global 1.0.
  Sebelumnya gradien teramplifikasi `bobot_hasil`-kali dan meledak.

### Ditambahkan
- Bobot gen-1 terlatih: `bobot/bobot-gen1-int8.npz` (99 KiB) dan
  `bobot/bobot-gen1-float.npz`; `scripts/latih_gen1.py` melatih ulang dari
  seluruh batch dan mencetak metrik.
- Notebook Kaggle (`notebooks/latihan-01.ipynb`) memuat tabel konfig terukur
  dan gerbang verifikasi kuantisasi/tanda.
## 0.3.0 — 2026-12-14

### Ditambahkan
- Peluruhan laju linear di trainer (`KonfigLatih.laju_akhir`, default `None` =
  konstan seperti gen-1): laju 0.01 → target per epok, Adam tidak memantul di
  sekitar minimum dangkal pada data gen-2. Artefak kini memuat `laju_akhir`.
- Notebook Kaggle gen-2 (`notebooks/latihan-02.ipynb`): muat seluruh
  `dataset/*.bin` (gen-1 `train-*` + self-play depth-3 `gen2-*`), konfig
  `epok=100, laju_akhir=0.002`, gerbang kuantisasi deviasi < 400 cp,
  korelasi/tanda-benar, dan tabel perbandingan gen-1 vs gen-2.
- Dua uji trainer: peluruhan laju mencapai `laju_akhir`, default konstan.

### Diperbaiki
- Notebook gen-1: jalur int8 di gerbang verifikasi memakai `.T` pada `w1`/`w2`
  — sebelumnya gagal matmul di sel kuantisasi (bug ditemukan lewat eksekusi
  ulang sel, bukan sekadar membaca).
