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