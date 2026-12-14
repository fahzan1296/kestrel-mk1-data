<div align="center">

# kestrel-mk1-data

**Pipa data & pelatihan jaringan nilai Kestrel MK1**

Membaca rekam self-play mesin (format biner *KMRCDS01*), men-encode fitur
posisi catur, melatih jaringan nilai kecil, dan mengekspor bobot int8 yang
siap dikonsumsi mesin C di [kestrel-mk1](https://github.com/fahzan1296/kestrel-mk1).

Python · NumPy · pytest — *tanpa framework deep learning, tanpa CLI berat.*

</div>

---

## Isi repo

```
src/          # pustaka Python: pembaca KMRCDS01, encoder fitur, trainer
tests/        # kontrak format + fitur (fixture dibangkitkan mesin nyata)
notebooks/    # notebook Kaggle (pelatihan terstruktur + ekspor bobot)
docs/         # catatan format & protokol latihan
```

## Penggunaan lokal

```bash
uv venv .venv
uv pip install --python .venv/bin/python numpy pytest
.venv/bin/pytest -q              # 10 lolos: kontrak KMRCDS01 + fitur
```

Latih cepat dari fixture:

```python
from trainer import KonfigLatih, latih, kuantisasi
artefak = latih("fixture-sample.bin", KonfigLatih(epok=2, tersembunyi=8, bundel=64))
kuant = kuantisasi(artefak)      # bobot int8 + skala float32 per tensor
```

## Pipa latihan

```mermaid
flowchart LR
  A[self-play mesin C] -->|KMRCDS01 .bin| B[pembaca rekam]
  B --> C[encoder fitur 770]
  C --> D[trainer NumPy<br/>regresi skor + hasil]
  D --> E[kuantisasi int8]
  E -->|bobot .npz| F[machine mesin C]
  E --> G[notebook Kaggle]
```

1. **Rekam** — `mesin selfplay` di repo kestrel-mk1 menghasilkan tiap posisi
   yang dicari: FEN, skor, giliran, hasil permainan.
2. **Fitur** — 12 × 64 satu-panas (bidak per kotak), sisi aktif dinormalkan
   ke putih (flip vertikal `kotak ^ 56` + tukar warna), plus fitur giliran
   dan separuh. Total 770 dimensi.
3. **Pelajaran** — regresi pada skor pencarian yang diperhalus menuju hasil
   permainan (`bobot_hasil = 320 cp`), sehingga jaringan menangkap arah
   menang/kalah, bukan hanya nilai sesaat.
4. **Ekspor** — bobot int8 + skala float32 per tensor; mesin C cukup
   mengalikan balik. Format ekspor didokumentasikan di `docs/`.

## Kontribusi

Protokol: `gh` CLI (branch terpisah, *Conventional Commit*, PR dengan deskripsi
lengkap, CI hijau sebelum merge ke `main`). Detail lihat repositori induk
[kestrel-mk1](https://github.com/fahzan1296/kestrel-mk1).