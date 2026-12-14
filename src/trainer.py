"""Pelatih jaringan nilai Kestrel MK1 (NumPy murni, bebas framework).

Regresi pada skor pencarian (cp) dari self-play, dengan perataan kecil ke hasil
permainan agar jaringan belajar arah menang/kalah, bukan hanya nilai sesaat.
Karena sisi C memakai int8, bobel dilatih float32 lalu dikuantisasi per tensor
(int8 · skala; bias tetap float32) — sederhana dan cukup kuat untuk gen-1.

Arsitektur gen-1 (NNUE kecil):
    masukan 770 fitur → matriks tersembunyi int8 (H × 770) → ReLU →
    matriks keluaran int8 (2 × H) → nilai cp (clipped), + bias int32.

Kontrak keluaran (penting untuk sisi C): latihan berjalan TERNORMALISASI,
keluaran jaringan berada di sekitar ±1. Skor dalam cp adalah
    skor_cp = (keluar[:, 0] + 0.04 * keluar[:, 1]) * CP_KLIP
dengan 0.04 = BOBOT_HASIL / CP_KLIP (320/8000). Tanpa normalisasi gradien
diperbesar faktor bobot hasil hingga ratusan kali dan meledak (lihat ADR 0001).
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
# kapasitas gen-1: H=128 kalah telak dari H=256 (ReLU mati lebih banyak,
# rekam 6k) dan lebih murah 2× dari H=256 saat inferensi — terukur, lihat
# notebook Kaggle. Epok 80 stabil (40 kurang konvergen).
TERSEMBUNYI_BAWAAN = 128
EPOK_BAWAAN = 80
# laju Adam gen-1: 0.05 mematikan ReLU (fraksi aktif < 0.5%, jaringan mati
# sebelah, RMSE lebih buruk dari menebak rata-rata). 0.01 konvergen stabil.
LAJU_BAWAAN = 0.01
# batas norma gradien global: satu bundel posisi skor ekstrem tidak boleh
# merusak momen Adam untuk seluruh pelatihan.
KLIP_GRADIEN = 1.0
# posisi dengan |skor| >= batas ini adalah mate (nilai pencarian absolut
# ±30000, bukan evaluasi). Mmereka diklip target sehingga memuncak bimodal yang
# merusak regresi; pencarian menangani mate sendiri — saring dari latih/ukur.
BATAS_MATE = 20000


@dataclass
class KonfigLatih:
    """Hiperparameter latih gen-1 (sengaja sedikit, semuanya eksplisit)."""

    tersembunyi: int = TERSEMBUNYI_BAWAAN
    epok: int = EPOK_BAWAAN
    laju: float = LAJU_BAWAAN
    klip: float = KLIP_GRADIEN
    uji: float = 0.2
    bundel: int = 2048
    # laju di epok terakhir; None = konstan (perilaku gen-1).
    laju_akhir: float | None = None
    benih: int = 20261214
    bobot_hasil: float = BOBOT_HASIL


def siapkan_target(rekam: np.ndarray, konfig: KonfigLatih) -> np.ndarray:
    """Target regresi dalam cp: skor pencarian diperhalus menuju hasil."""
    hasil = hasil_absolut(rekam)
    # rekam dari permainan batas ply dianggap netral (hasil 0) sehingga tak
    # menarik nilai kencong ke arah yang belum diketahui.
    target = rekam["skor"].astype(np.float32) + konfig.bobot_hasil * hasil
    return np.clip(target, -CP_KLIP, CP_KLIP)


def _saring_mate(rekam: np.ndarray) -> np.ndarray:
    """Buang rekam posisi mate (skor absolut >= BATAS_MATE) dari latihan."""
    return rekam[np.abs(rekam["skor"].astype(np.float32)) < BATAS_MATE]


def _korelasi(prediksi: np.ndarray, target: np.ndarray) -> float:
    """Korelasi Pearson; 0 bila salah satu sisi konstan (tak bermakna)."""
    if prediksi.std() == 0 or target.std() == 0:
        return 0.0
    return float(np.corrcoef(prediksi, target)[0, 1])


def _tanda_benar(prediksi: np.ndarray, target: np.ndarray) -> float:
    """Fraksi posisi uji yang tandanya cocok (positif→positif, negatif→negatif).

    Nol dibatasi netral; ukur diukur hanya pada posisi dengan target != 0
    supaya rasio tidak encer oleh kedudukan seimbang yang tak bernilai tanda.
    """
    tak_nol = target != 0
    if not tak_nol.any():
        return 0.0
    return float(np.mean(np.sign(prediksi[tak_nol]) == np.sign(target[tak_nol])))


def _kumpulkan(path):
    """Muat satu atau beberapa berkas KMRCDS01 menjadi satu array."""
    from kmrcds01 import baca_semua

    berkas = [path] if isinstance(path, (str, Path)) else list(path)
    return np.concatenate([baca_semua(b) for b in berkas])


def latih(path_rekam: "str | Path | list", konfig: KonfigLatih | None = None) -> dict:
    """Latih jaringan dari berkas KMRCDS01; kembalikan artefak + statistik.

    Data diacak per rekam (bukan per berkas) agar pemisahan uji tidak bias ke
    satu berkas; posisi mate disaring; latihan ternormalisasi ke ±CP_KLIP.
    """
    konfig = konfig or KonfigLatih()
    rng = np.random.default_rng(konfig.benih)

    berkas = [path_rekam] if isinstance(path_rekam, (str, Path)) else list(path_rekam)
    rekam = _saring_mate(_kumpulkan(berkas))
    if not len(rekam):
        raise ValueError("tidak ada rekam non-mate untuk dilatih")

    # pemisahan uji per posisi (determinis oleh benih): ukur generalisasi.
    urutan = rng.permutation(len(rekam))
    batas_uji = int(len(rekam) * konfig.uji)
    idx_uji, idx_latih = urutan[:batas_uji], urutan[batas_uji:]
    x_uji = encode_matriks([fen_teks(f) for f in rekam["fen"][idx_uji]])
    y_uji = siapkan_target(rekam[idx_uji], konfig) / CP_KLIP
    bobot_hasil = konfig.bobot_hasil / CP_KLIP

    tersembunyi = konfig.tersembunyi
    # inisialisasi He/Kaiming ringkas: bobel kecil, bias nol.
    w1 = (rng.standard_normal((tersembunyi, FITUR_TOTAL)) * 0.02).astype(np.float32)
    b1 = np.zeros(tersembunyi, dtype=np.float32)
    w2 = (rng.standard_normal((2, tersembunyi)) * 0.05).astype(np.float32)
    b2 = np.zeros(2, dtype=np.float32)
    # momen Adam sederhana (m, v) per parameter.
    m = [np.zeros_like(p) for p in (w1, b1, w2, b2)]
    v = [np.zeros_like(p) for p in (w1, b1, w2, b2)]
    langkah_adam = 0

    # laju Adam di awal tiap epok; bila laju_akhir diberikan, peluruhan linear
    # dari konfig.laju ke laju_akhir (None = konstan, perilaku gen-1).
    tuju_laju = konfig.laju_akhir if konfig.laju_akhir is not None else konfig.laju
    fraksi_laju = 1.0 / max(konfig.epok - 1, 1) if konfig.laju_akhir is not None else 0.0

    kerugian = 0.0
    for _epok in range(konfig.epok):
        # peluruhan linear laju per epok (dihitung di awal setiap epok).
        laju = konfig.laju + fraksi_laju * _epok * (tuju_laju - konfig.laju)
        urutan_latih = rng.permutation(idx_latih)
        for i_awal in range(0, len(urutan_latih), konfig.bundel):
            idx = urutan_latih[i_awal:i_awal + konfig.bundel]
            x = encode_matriks([fen_teks(f) for f in rekam["fen"][idx]])
            y = siapkan_target(rekam[idx], konfig) / CP_KLIP
            n = x.shape[0]

            h_pre = x @ w1.T + b1
            h = np.maximum(h_pre, 0.0)  # ReLU
            keluar = h @ w2.T + b2  # (n, 2): [cp, bobot_hasil]
            prediksi = keluar[:, 0] + bobot_hasil * keluar[:, 1]
            galat = prediksi - y
            kerugian = float(np.mean(galat * galat))

            # backprop turun melalui kedua jalur keluaran (skala ternormalisasi).
            d_pred = 2.0 * galat / n
            d_keluar = np.stack([d_pred, d_pred * bobot_hasil], axis=1)
            dw2 = d_keluar.T @ h
            db2 = d_keluar.sum(axis=0)
            dh = d_keluar @ w2
            dh[h_pre <= 0] = 0.0
            dw1 = dh.T @ x
            db1 = dh.sum(axis=0)

            # klip norma global: momen Adam tetap seimbang antar bundel.
            norma = np.sqrt(
                sum(float(np.sum(g * g)) for g in (dw1, db1, dw2, db2))
            )
            if norma > konfig.klip:
                skala = konfig.klip / norma
                dw1 *= skala
                db1 *= skala
                dw2 *= skala
                db2 *= skala

            langkah_adam += 1  # satu langkah bersama untuk seluruh parameter
            for i, (p, g) in enumerate(((w1, dw1), (b1, db1), (w2, dw2), (b2, db2))):
                m[i] = 0.9 * m[i] + 0.1 * g
                v[i] = 0.999 * v[i] + 0.001 * g * g
                mhat = m[i] / (1.0 - 0.9**langkah_adam)
                vhat = v[i] / (1.0 - 0.999**langkah_adam)
                p -= laju * mhat / (np.sqrt(vhat) + 1e-8)

    # ukur pada data uji: model yang hanya bagus di data latih tak berguna.
    h_pre = x_uji @ w1.T + b1
    h = np.maximum(h_pre, 0.0)
    keluar = h @ w2.T + b2
    prediksi_uji = keluar[:, 0] + bobot_hasil * keluar[:, 1]
    galat_uji = prediksi_uji - y_uji

    return {
        "w1": w1,
        "b1": b1,
        "w2": w2,
        "b2": b2,
        "tersembunyi": tersembunyi,
        "cp_klip": float(CP_KLIP),
        "bobot_hasil_norm": float(bobot_hasil),
        "fitur": FITUR_TOTAL,
        "kerugian": kerugian,
        "laju_akhir": float(laju),
        "rmse_uji": float(np.sqrt(np.mean(galat_uji * galat_uji)) * CP_KLIP),
        "korelasi_uji": _korelasi(prediksi_uji, y_uji),
        "tanda_benar": _tanda_benar(prediksi_uji, y_uji),
        "aktif": float((h > 0).mean()),
        "rekam": int(len(rekam)),
        "uji": int(len(idx_uji)),
        "latih": int(len(idx_latih)),
    }


def kuantisasi(artefak: dict) -> dict:
    """Kuantisasi bobel ke int8 dengan skala per tensor; bias tetap float32.

    Skala dipilih sebagai maks |w| / 127 agar rentang penuh int8 terpakai;
    sisi C hanya perlu menyimpan skala float32 dan mengalikan kembali. Bias
    dibiarkan float32: nilainya kecil (orde 1e-3), pembulatan int32/riffle
    membuat bias menjadi nol dan merusak model — terukur, lihat ADR 0001.
    """
    w1 = artefak["w1"]
    w2 = artefak["w2"]
    skala1 = float(np.max(np.abs(w1))) / 127.0 or 1e-8
    skala2 = float(np.max(np.abs(w2))) / 127.0 or 1e-8
    return {
        "w1": np.clip(np.rint(w1 / skala1), -127, 127).astype(np.int8),
        "b1": np.asarray(artefak["b1"], dtype=np.float32),
        "w2": np.clip(np.rint(w2 / skala2), -127, 127).astype(np.int8),
        "b2": np.asarray(artefak["b2"], dtype=np.float32),
        "skala1": np.float32(skala1),
        "skala2": np.float32(skala2),
        "tersembunyi": np.int32(artefak["tersembunyi"]),
        "cp_klip": np.float32(artefak["cp_klip"]),
        "bobot_hasil_norm": np.float32(
            artefak.get("bobot_hasil_norm", BOBOT_HASIL / artefak["cp_klip"])
        ),
        "fitur": np.int32(artefak["fitur"]),
    }


def simpan_npz(artefak: dict, path: str | Path) -> None:
    """Simpan artefak (int8 maupun float) ke .npz untuk sisi C / notebook."""
    np.savez(Path(path), **{k: v for k, v in artefak.items() if not isinstance(v, bool)})


def dekuantisasi(artefak: dict) -> dict:
    """Kembalikan artefak int8 ke float32 (skala per tensor) untuk uji."""
    return {
        **{k: v for k, v in artefak.items() if k not in ("w1", "w2", "b1", "b2")},
        "w1": artefak["w1"].astype(np.float32) * artefak["skala1"],
        "b1": artefak["b1"].astype(np.float32),
        "w2": artefak["w2"].astype(np.float32) * artefak["skala2"],
        "b2": artefak["b2"].astype(np.float32),
    }


def prediksi_cp(artefak: dict, rekam: np.ndarray) -> np.ndarray:
    """Prediksi skor cp pada rekam (artefak int8 ikut didekuantisasi)."""
    if "skala1" in artefak:
        artefak = dekuantisasi(artefak)
    x = encode_matriks([fen_teks(f) for f in rekam["fen"]])
    h = np.maximum(x @ artefak["w1"].T + artefak["b1"], 0.0)
    keluar = h @ artefak["w2"].T + artefak["b2"]
    bobot = artefak.get("bobot_hasil_norm", BOBOT_HASIL / artefak["cp_klip"])
    return (keluar[:, 0] + bobot * keluar[:, 1]) * artefak["cp_klip"]


def evaluasi_mse(artefak: dict, path_rekam: "str | Path | list") -> float:
    """MSE pada seluruh rekam non-mate (verifikasi latihan; bukan metrik Elo)."""
    rekam = _saring_mate(_kumpulkan(path_rekam))
    y = siapkan_target(rekam, KonfigLatih())
    galat = prediksi_cp(artefak, rekam) - y
    return float(np.mean(galat * galat))


def lapor_hasil(path_rekam: str | Path, konfig: KonfigLatih | None = None) -> dict:
    """Jalankan latih penuh + kuantisasi, cetak ringkasan (dipakai notebook)."""
    konfig = konfig or KonfigLatih()
    artefak = latih(path_rekam, konfig)
    print(
        f"rekam={artefak['rekam']} (latih {artefak['latih']}, uji {artefak['uji']}) "
        f"tersembunyi={artefak['tersembunyi']} "
        f"rmse_uji={artefak['rmse_uji']:.0f}cp "
        f"korelasi_uji={artefak['korelasi_uji']:.3f} "
        f"tanda_benar={artefak['tanda_benar']:.3f} aktif={artefak['aktif']:.3f}"
    )
    kuant = kuantisasi(artefak)
    print(
        "kuantisasi: w1 {} int8 skala1={:.3e} w2 {} int8 skala2={:.3e}".format(
            kuant["w1"].shape, float(kuant["skala1"]), kuant["w2"].shape,
            float(kuant["skala2"]),
        )
    )
    return artefak