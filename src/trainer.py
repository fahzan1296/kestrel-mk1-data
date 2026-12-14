"""Pelatih jaringan nilai Kestrel MK1 (NumPy murni, bebas framework).

Regresi pada skor pencarian (cp) dari self-play, dengan perataan kecil ke hasil
permainan agar jaringan belajar arah menang/kalah, bukan hanya nilai sesaat.
Karena sisi C memakai int8, bobel dilatih float32 lalu dikuantisasi dengan
skala per tensor (int8 · skala + nol-titik untuk bias int32) — sederhana, dan
cukup kuat untuk gen-1 dengan jaringan satu lapis tersembunyi.

Arsitektur gen-1 (NNUE kecil):
    masukan 770 fitur → matriks tersembunyi int8 (H × 770) → ReLU →
    matriks keluaran int8 (2 × H) → nilai cp (clipped), + bias int32.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from fitur import FITUR_TOTAL, encode_matriks
from kmrcds01 import baca_info, fen_teks, hasil_absolut

# batas nilai cp jaringan: cukup jauh di atas rentang evaluasi statis PeSTO.
CP_KLIP = 8000
# bobel perataan hasil permainan terhadap skor pencarian (cp per unit hasil).
BOBOT_HASIL = 320.0
# jumlah neuron tersembunyi gen-1.
TERSEMBUNYI_BAWAAN = 256
EPOK_BAWAAN = 8


@dataclass
class KonfigLatih:
    """Hiperparameter latih gen-1 (sengaja sedikit, semuanya eksplisit)."""

    tersembunyi: int = TERSEMBUNYI_BAWAAN
    epok: int = EPOK_BAWAAN
    laju: float = 0.05
    bundel: int = 8192
    benih: int = 20261214
    bobot_hasil: float = BOBOT_HASIL


def siapkan_target(rekam: np.ndarray, konfig: KonfigLatih) -> np.ndarray:
    """Target regresi: skor pencarian diperhalus menuju hasil permainan."""
    hasil = hasil_absolut(rekam)
    # rekam dari permainan batas ply dianggap netral (hasil 0) sehingga tak
    # menarik nilai kencang ke arah yang belum diketahui.
    target = rekam["skor"].astype(np.float32) + konfig.bobot_hasil * hasil
    return np.clip(target, -CP_KLIP, CP_KLIP)


def latih(path_rekam: str | Path, konfig: KonfigLatih | None = None) -> dict:
    """Latih jaringan dari berkas KMRCDS01; kembalikan artefak + statistik."""
    konfig = konfig or KonfigLatih()
    rng = np.random.default_rng(konfig.benih)
    tersembunyi = konfig.tersembunyi

    # inisialisasi He/Kaiming ringkas: bobel kecil, bias nol.
    w1 = (rng.standard_normal((tersembunyi, FITUR_TOTAL)) * 0.02).astype(np.float32)
    b1 = np.zeros(tersembunyi, dtype=np.float32)
    w2 = (rng.standard_normal((2, tersembunyi)) * 0.02).astype(np.float32)
    b2 = np.zeros(2, dtype=np.float32)
    # momen Adam sederhana (m, v) per parameter.
    m = [np.zeros_like(p) for p in (w1, b1, w2, b2)]
    v = [np.zeros_like(p) for p in (w1, b1, w2, b2)]
    langkah_adam = 0

    info = baca_info(path_rekam)
    for _epok in range(konfig.epok):
        # streaming bundel: satu bundel = satu langkah gradient penuh.
        for bundel in _iter_bundel(path_rekam, konfig.bundel):
            fen_list = [fen_teks(f) for f in bundel["fen"]]
            x = encode_matriks(fen_list)
            y = siapkan_target(bundel, konfig)
            n = x.shape[0]

            h_pre = x @ w1.T + b1
            h = np.maximum(h_pre, 0.0)  # ReLU
            keluar = h @ w2.T + b2  # (n, 2): [cp, bobot_hasil]
            prediksi = keluar[:, 0] + konfig.bobot_hasil * keluar[:, 1]
            galat = prediksi - y
            kerugian = float(np.mean(galat * galat))

            # backprop turun melalui kedua jalur keluaran.
            d_pred = 2.0 * galat / n
            d_keluar = np.stack([d_pred, d_pred * konfig.bobot_hasil], axis=1)
            dw2 = d_keluar.T @ h
            db2 = d_keluar.sum(axis=0)
            dh = d_keluar @ w2
            dh[h_pre <= 0] = 0.0
            dw1 = dh.T @ x
            db1 = dh.sum(axis=0)

            for i, (p, g) in enumerate(((w1, dw1), (b1, db1), (w2, dw2), (b2, db2))):
                langkah_adam += 1 if i == 0 else 0
                m[i] = 0.9 * m[i] + 0.1 * g
                v[i] = 0.999 * v[i] + 0.001 * g * g
                mhat = m[i] / (1.0 - 0.9**langkah_adam)
                vhat = v[i] / (1.0 - 0.999**langkah_adam)
                p -= konfig.laju * mhat / (np.sqrt(vhat) + 1e-8)

    return {
        "w1": w1,
        "b1": b1,
        "w2": w2,
        "b2": b2,
        "tersembunyi": tersembunyi,
        "cp_klip": float(CP_KLIP),
        "fitur": FITUR_TOTAL,
        "kerugian": kerugian,
        "rekam": info.jumlah,
    }


def _iter_bundel(path: str | Path, ukuran: int):
    """Bundel streaming lokal (hindari circular import dengan kmrcds01)."""
    from kmrcds01 import iter_bundel

    yield from iter_bundel(path, ukuran)


def kuantisasi(artefak: dict) -> dict:
    """Kuantisasi bobel ke int8 dengan skala per tensor + bias int32.

    Skala dipilih sebagai maks |w| / 127 agar rentang penuh int8 terpakai;
    sisi C hanya perlu menyimpan skala float32 dan mengalikan kembali.
    """
    w1 = artefak["w1"]
    w2 = artefak["w2"]
    skala1 = float(np.max(np.abs(w1))) / 127.0 or 1e-8
    skala2 = float(np.max(np.abs(w2))) / 127.0 or 1e-8
    return {
        "w1": np.clip(np.rint(w1 / skala1), -127, 127).astype(np.int8),
        "b1": np.rint(artefak["b1"] / 1.0).astype(np.int32),
        "w2": np.clip(np.rint(w2 / skala2), -127, 127).astype(np.int8),
        "b2": np.rint(artefak["b2"] / 1.0).astype(np.int32),
        "skala1": np.float32(skala1),
        "skala2": np.float32(skala2),
        "tersembunyi": artefak["tersembunyi"],
        "cp_klip": np.float32(artefak["cp_klip"]),
        "fitur": np.int32(artefak["fitur"]),
    }


def simpan_npz(artefak: dict, path: str | Path) -> None:
    """Simpan artefak (int8 maupun float) ke .npz untuk sisi C / notebook."""
    np.savez(Path(path), **{k: v for k, v in artefak.items() if not isinstance(v, bool)})


def evaluasi_mse(artefak: dict, path_rekam: str | Path) -> float:
    """MSE pada seluruh rekam (verifikasi latihan; bukan metrik Elo)."""
    from kmrcds01 import baca_semua

    rekam = baca_semua(path_rekam)
    x = encode_matriks([fen_teks(f) for f in rekam["fen"]])
    y = siapkan_target(rekam, KonfigLatih())
    h = np.maximum(x @ artefak["w1"].T + artefak["b1"], 0.0)
    keluar = h @ artefak["w2"].T + artefak["b2"]
    galat = keluar[:, 0] + BOBOT_HASIL * keluar[:, 1] - y
    return float(np.mean(galat * galat))


def lapor_hasil(path_rekam: str | Path, konfig: KonfigLatih | None = None) -> dict:
    """Jalankan latih penuh + kuantisasi, cetak ringkasan (dipakai notebook)."""
    konfig = konfig or KonfigLatih()
    artefak = latih(path_rekam, konfig)
    print(
        f"rekam={artefak['rekam']} tersembunyi={artefak['tersembunyi']} "
        f"kerugian_akhir={artefak['kerugian']:.2f}"
    )
    kuant = kuantisasi(artefak)
    print(
        "kuantisasi: w1 {} int8 skala1={:.3e} w2 {} int8 skala2={:.3e}".format(
            kuant["w1"].shape, float(kuant["skala1"]), kuant["w2"].shape,
            float(kuant["skala2"]),
        )
    )
    return artefak