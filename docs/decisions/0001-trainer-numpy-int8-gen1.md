<div align="center">

# ADR 0001 — Pelatihan gen-1: NumPy + jaringan int8 dua lapis

</div>

- Status: diterima (2026-12-14; direvisi 2026-12-14 setelah pengukuran gen-1)
- Konteks: mesin kestrel-mk1 menghasilkan rekam KMRCDS01 dari self-play. Target
  gen-1 adalah jaringan nilai kecil yang bisa dieksekusi di C freestanding
  tanpa pustaka, dengan latihan yang bisa dijalankan di Kaggle.
- Alternatif: PyTorch (butuh runtime ekspor berat + konversi int8 terpisah),
  serta satu lapis linear langsung ke evaluasi (tanpa kapasitas merepresentasikan
  interaksi bidak).

## Keputusan

1. **Trainer NumPy murni** (`src/trainer.py`): satu lapis tersembunyi ReLU
   (128 neuron), keluaran dua kepala (`skor`, `pembobot hasil`), Adam
   mini-batch, klip gradien global 1.0.
2. **Kuantisasi int8 per tensor**: `w_q = rint(w / s)` dengan `s = max|w| / 127`,
   **bias tetap float32**. Mesin C hanya mengalikan balik dengan `s`.
3. **Target latih** = skor pencarian diperhalus menuju hasil permainan:
   `target = clip(skor + 320 · hasil, ±8000)`. Latihan TERNORMALISASI
   (`target / 8000`); sisi C mengalikan balik.
4. **Sisi permainan dinormalkan ke putih** (flip vertikal `kotak ^ 56` + tukar
   warna) saat encode, sehingga jaringan tak perlu mempelajari simetri warna.
5. **Posisi mate disaring** (`|skor| >= 20000`) dari latih dan metrik; pencarian
   menangani mate sendiri, nilai absolut ±30000 hanya merusak regresi.

## Alasan

- Tanpa framework berarti tanpa dependensi berat di Kaggle dan tanpa konversi
  format ekspor yang rapuh; bobot int8 langsung bisa disalin ke C.
- 770 fitur × 128 neuron × 2 kepala ≈ 99k parameter int8 (≈ 96 KiB bobot int8
  aktual) — cukup untuk gen-1 dan separuh murah dari H=256 saat inferensi.
- Propagasi hasil permainan (bobot 320 cp) memberi sinyal arah menang/kalah
  yang tidak dimiliki skor pencarian mentah.
- Latihan tanpa normalisasi membuat gradien teramplifikasi `bobot_hasil`-kali
  (320×) dan meledak (dw2 3.7e3 → 2.3e6); normalisasi + klip gradien
  menyelesaikannya tanpa mengubah kontrak cp.

## Bukti terukur (dataset gen-1: 5 batch, 6.151 rekam, 6.061 non-mate)

- Uji pemisahan per posisi (20%): **rmse uji 183 cp, korelasi 0.934,
  tanda benar 0.880**. Sebaran antar-benih 168–224 cp; reproduksi dengan
  `scripts/latih_gen1.py` (benih default 20261214).
- Kapasitas: H=64 → 194 cp, H=128 → 168 cp, H=256 → 224 cp. H=256 mati lebih
  banyak (fraksi ReLU aktif 0.7% vs 3.5%) dan justru lebih buruk.
- Laju: 0.05 mematikan ReLU jaringan mati sebelah; 0.01 stabil.
- Bias int32: pembulatan menghilangkan bias (nilai orde 1e-3) → rmse 678 cp
  vs 183 cp float. Karena itu bias dikecualikan dari kuantisasi int8.
- Kuantisasi int8 bobot: rmse 111 cp pada seluruh data non-mate (delta kecil;
  bukan pembanding langsung dengan angka uji karena pembagiannya berbeda).
- Garis dasar: regresi linear pada fitur 770-dim memberi korelasi setara pada
  6k rekam; kelangkaan data, bukan arsitektur, adalah batas gen-1. Lever
  sesungguhnya adalah volume data — dijalankan lewat Kaggle.

## Konsekuensi

- Ekspresivitas terbatas; gen-2 (dua lapis tersembunyi, augmentasi simetri
  tambahan, atau fitur set-wise) dievaluasi setelah gen-1 terukur.
- `skala1`/`skala2` adalah bagian kontrak ekspor; mengubah representasi
  kuantisasi = perubahan kontrak mesin.
- Kontrak cp untuk sisi C: `skor_cp = (keluar[:,0] + 0.04 * keluar[:,1]) * 8000`.
- Metrik keberhasilan sementara adalah rmse/korelasi/tanda pada pemisah uji
  (bukan Elo); Elo menjadi target setelah mesin memuat bobot.