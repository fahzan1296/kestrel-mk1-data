"""Pembaca rekam data latih Kestrel MK1 (format biner KMRCDS01).

Format diproduksi oleh `core/dataset/dataset.c` di repo mesin (C11
freestanding) dan sengaja dibuat bisa dibaca tanpa pustaka pihak ketiga:
satu header 32 byte, lalu N rekam berukuran tetap 112 byte, tanpa trailer
(jumlah rekam diturunkan dari panjang berkas).

Endianness: little-endian. Semua artefak mesin dibangkitkan oleh build host
(x86_64/arm64), yang keduanya little-endian, dan ditulis sebagai salinan struct
mentah — jadi layout di bawah ini kontrak, bukan kebetulan platform.

Layout header (32 byte):
    [0:8]   penanda ASCII "KMRCDS01"
    [8:12]  versi layout (u32)
    [12:16] ukuran satu rekam (u32)
    [16:32] padding nol

Layout rekam (112 byte):
    [0:8]     kunci Zobrist posisi (u64)
    [8:104]   FEN ASCII, NUL-terminated; sisa dipadatkan nol
    [104:108] skor pencarian cp, sudut pandang pihak berjalan (i32)
    [108]     giliran: 0 = putih, 1 = hitam
    [109]     hasil permainan: 0 tak selesai (batas ply), 1 putih, 2 hitam, 3 seri
    [110]     urutan ply di dalam permainan (0-based, dipotong 255)
    [111]     cadangan (perataan + ruang tumbuh format)
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np

# konstanta kontrak format, satu sumber kebenaran bersama mesin.
PENANDA = b"KMRCDS01"
VERSI_COCOK = 1
HEADER_UKURAN = 32
REKAM_UKURAN = 112
FEN_UKURAN = 96

# kode hasil permainan (sudut pandang absolut, bukan relatif berjalan).
HASIL_TAK_SELESAI = 0
HASIL_PUTIH = 1
HASIL_HITAM = 2
HASIL_SERI = 3

# dtype biner satu rekam; urutan field = urutan byte di berkas.
REKAM_DTYPE = np.dtype(
    [
        ("kunci", "<u8"),
        ("fen", "S96"),
        ("skor", "<i4"),
        ("giliran", "u1"),
        ("hasil", "u1"),
        ("ply", "u1"),
        ("cadangan", "u1"),
    ]
)

_HEADER_STRUCT = struct.Struct("<8sII16x")


class FormatRekamSalah(ValueError):
    """Berkas bukan KMRCDS01 yang sah (penanda/versi/ukuran rekam tak cocok)."""


@dataclass(frozen=True)
class InfoRekam:
    """Ringkasan isi berkas rekam (tanpa memuat seluruh data ke memori)."""

    jumlah: int
    versi: int
    ukuran_rekam: int
    ukuran_berkas: int


def baca_info(path: str | Path) -> InfoRekam:
    """Baca header saja: jumlah rekam, versi, dan ukuran rekam.

    Menolak berkas yang penanda/versinya tak cocok (bukan salah dibaca diam-diam)
    dan berkas yang sisa byte-nya bukan kelipatan ukuran rekam (data terpotong).
    """
    berkas = Path(path)
    ukuran_berkas = berkas.stat().st_size
    if ukuran_berkas < HEADER_UKURAN:
        raise FormatRekamSalah(
            f"{berkas}: {ukuran_berkas} byte terlalu pendek untuk header KMRCDS01"
        )
    with berkas.open("rb") as f:
        penanda, versi, ukuran_rekam = _HEADER_STRUCT.unpack(
            f.read(HEADER_UKURAN)
        )
    if penanda != PENANDA:
        raise FormatRekamSalah(
            f"{berkas}: penanda {penanda!r} != {PENANDA!r}"
        )
    if versi != VERSI_COCOK:
        raise FormatRekamSalah(
            f"{berkas}: versi {versi} belum didukung (harap {VERSI_COCOK})"
        )
    if ukuran_rekam != REKAM_UKURAN:
        raise FormatRekamSalah(
            f"{berkas}: ukuran rekam {ukuran_rekam} != {REKAM_UKURAN}"
        )
    sisa = ukuran_berkas - HEADER_UKURAN
    if sisa % REKAM_UKURAN:
        raise FormatRekamSalah(
            f"{berkas}: sisa {sisa} byte bukan kelipatan {REKAM_UKURAN} "
            "(berkas terpotong atau campur format)"
        )
    return InfoRekam(
        jumlah=sisa // REKAM_UKURAN,
        versi=versi,
        ukuran_rekam=ukuran_rekam,
        ukuran_berkas=ukuran_berkas,
    )


def baca_semua(path: str | Path) -> np.ndarray:
    """Muat seluruh rekam sebagai array terstruktur (satu baris per rekam).

    Dipakai untuk dataset kecil/uji; untuk dataset besar pakai `iter_bundel`
    agar memori pelatih tetap terbatas.
    """
    info = baca_info(path)
    with Path(path).open("rb") as f:
        f.seek(HEADER_UKURAN)
        data = np.fromfile(f, dtype=REKAM_DTYPE, count=info.jumlah)
    if data.size != info.jumlah:  # pertahanan: berkas berubah saat dibaca
        raise FormatRekamSalah(
            f"{path}: terbaca {data.size} rekam, header klaim {info.jumlah}"
        )
    return data


def iter_bundel(path: str | Path, ukuran_bundel: int = 8192) -> Iterator[np.ndarray]:
    """Iterasi bundel rekam berukuran tetap untuk pelatihan streaming."""
    if ukuran_bundel <= 0:
        raise ValueError("ukuran_bundel harus > 0")
    info = baca_info(path)
    with Path(path).open("rb") as f:
        f.seek(HEADER_UKURAN)
        sisa = info.jumlah
        while sisa > 0:
            jumlah = min(ukuran_bundel, sisa)
            bundel = np.fromfile(f, dtype=REKAM_DTYPE, count=jumlah)
            if bundel.size != jumlah:  # berkas terpotong saat dibaca
                raise FormatRekamSalah(
                    f"{path}: bundel hanya {bundel.size}/{jumlah} rekam"
                )
            yield bundel
            sisa -= jumlah


def fen_teks(rekam_fen: bytes) -> str:
    """Ambil teks FEN dari field biner (dipotong di NUL pertama)."""
    return rekam_fen.split(b"\x00", 1)[0].decode("ascii")


def hasil_absolut(rekam: np.ndarray) -> np.ndarray:
    """Vektor hasil absolut (0 = seri/tak selesai, +1 putih menang, -1 hitam)."""
    return np.select(
        [rekam["hasil"] == HASIL_PUTIH, rekam["hasil"] == HASIL_HITAM],
        [1.0, -1.0],
        default=0.0,
    ).astype(np.float32)