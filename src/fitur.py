"""Encoder fitur jaringan nilai Kestrel MK1 (NNUE gen-1).

Fitur: indeks satu-panas (one-hot) bidak-per-kotak, 12 × 64 = 768 dimensi,
dengan sisi-berjalan dinormalkan ke putih (flip vertikal + tukar warna) supaya
jaringan melihat posisi selalu dari sudut pandang aktif. Fitur dibangun saat
pelatihan daripada saat tulis rekam, karena rekam hanya menyimpan FEN.

Indeks fitur (kontrak dengan sisi C nanti):
    0..767   = (jenis_bidak * 64 + kotak_relatif), jenis 0..5 = P N B R Q K
              (urutan putih), 6..11 = hitam; kotak selalu relatif putih.
    +768     sisi berjalan (0 = putih, 1 = hitam) sebagai fitur skalar.
    +769     hitungan aturan 50 langkah (skalar kecil, 0..1 sesuai /100).
    Konversi sisi aktif ke putih: balik vertikal (kotak ^ 56) + tukar warna; file tidak dibalik (a-file tetap a-file).
"""

from __future__ import annotations

import numpy as np

JENIS_URUTAN = "PNBRQK"  # indeks jenis = posisi huruf di sini
JENIS_JUMLAH = 12  # 6 warna × 6 jenis (putih 0..5, hitam 6..11)
KOTAK_JUMLAH = 64
FITUR_BIDAK = JENIS_JUMLAH * KOTAK_JUMLAH  # 768
FITUR_TOTAL = FITUR_BIDAK + 2  # + giliran + separuh


def indeks_jenis(huruf: str) -> int:
    """Indeks jenis 0..11 dari huruf FEN (huruf kecil = hitam)."""
    dasar = JENIS_URUTAN.index(huruf.upper())
    return dasar + (0 if huruf.isupper() else 6)


def kotak_indeks(lajur: int, baris: int) -> int:
    """a1 = 0 ... h8 = 63 — sama dengan konvensi core/koordinat/kotak.c."""
    return baris * 8 + lajur


def encode_fen(fen: str) -> np.ndarray:
    """Ubah satu FEN menjadi vektor fitur float32 padat (FITUR_TOTAL)."""
    vektor = np.zeros(FITUR_TOTAL, dtype=np.float32)
    bagian = fen.split()
    susunan, berjalan = bagian[0], bagian[1]
    separuh = int(bagian[4]) if len(bagian) > 4 else 0

    baris = 7  # FEN mulai dari rank 8
    for token in susunan.split("/"):
        lajur = 0
        for ch in token:
            if ch.isdigit():
                lajur += int(ch)
                continue
            kotak = kotak_indeks(lajur, baris)
            if berjalan == "b":
                kotak = kotak_indeks(lajur, baris ^ 7)
                jenis = indeks_jenis(ch.swapcase())
            else:
                jenis = indeks_jenis(ch)
            vektor[jenis * KOTAK_JUMLAH + kotak] = 1.0
            lajur += 1
        baris -= 1

    vektor[FITUR_BIDAK] = 1.0 if berjalan == "b" else 0.0
    vektor[FITUR_BIDAK + 1] = min(separuh, 100) / 100.0
    return vektor


def encode_matriks(fen_list: list[str]) -> np.ndarray:
    """Batch encode: matriks (n_rekam, FITUR_TOTAL) float32."""
    matriks = np.empty((len(fen_list), FITUR_TOTAL), dtype=np.float32)
    for i, fen in enumerate(fen_list):
        matriks[i] = encode_fen(fen)
    return matriks