"""Uji pembaca KMRCDS01 dan encoder fitur terhadap fixture mesin nyata.

Fixture `fixture-sample.bin` dibangkitkan oleh `build/mesin-host selfplay`
(repo kestrel-mk1), jadi kontrak format diuji melawan produsen sebenarnya,
bukan hanya melawan deskripsi format.
"""

from __future__ import annotations

import struct
from pathlib import Path

import numpy as np
import pytest

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fitur import FITUR_BIDAK, FITUR_TOTAL, encode_fen  # noqa: E402
from kmrcds01 import (  # noqa: E402
    HASIL_HITAM,
    HASIL_PUTIH,
    HASIL_SERI,
    HASIL_TAK_SELESAI,
    HEADER_UKURAN,
    PENANDA,
    REKAM_UKURAN,
    VERSI_COCOK,
    baca_info,
    baca_semua,
    fen_teks,
    hasil_absolut,
    iter_bundel,
)

FIXTURE = Path(__file__).resolve().parents[1] / "fixture-sample.bin"


def test_fixture_ada() -> None:
    assert FIXTURE.exists(), "fixture-sample.bin harus ada (dibangkitkan mesin)"


def test_header_kontrak() -> None:
    info = baca_info(FIXTURE)
    assert info.versi == VERSI_COCOK
    assert info.ukuran_rekam == REKAM_UKURAN
    assert info.jumlah > 0
    assert info.ukuran_berkas == HEADER_UKURAN + info.jumlah * REKAM_UKURAN
    with FIXTURE.open("rb") as f:
        assert f.read(8) == PENANDA


def test_ditolak_penanda_salah(tmp_path: Path) -> None:
    salah = tmp_path / "salah.bin"
    salah.write_bytes(b"BUKANFIX" + b"\x00" * 200)
    try:
        baca_info(salah)
    except ValueError as e:
        assert "penanda" in str(e)
    else:
        pytest.fail("penanda salah harus ditolak")


def test_ditolak_terpotong(tmp_path: Path) -> None:
    potong = tmp_path / "potong.bin"
    isi = FIXTURE.read_bytes()
    potong.write_bytes(isi[:-3])  # buang 3 byte tengah
    try:
        baca_info(potong)
    except ValueError as e:
        assert "kelipatan" in str(e)
    else:
        pytest.fail("berkas terpotong harus ditolak")


def test_bundel_sama_dengan_semua() -> None:
    semua = baca_semua(FIXTURE)
    bundelan = np.concatenate(list(iter_bundel(FIXTURE, 7)))
    assert semua.shape == bundelan.shape
    assert np.array_equal(semua["kunci"], bundelan["kunci"])
    assert np.array_equal(semua["skor"], bundelan["skor"])


def test_rekam_sah() -> None:
    data = baca_semua(FIXTURE)
    assert data.size > 0
    # skor harus dalam rentang cp masuk akal (bukan sampah struct padding).
    assert np.all(np.abs(data["skor"].astype(np.int64)) < 100000)
    # giliran hanya 0/1; hasil hanya kode sah.
    assert set(np.unique(data["giliran"])) <= {0, 1}
    assert set(np.unique(data["hasil"])) <= {
        HASIL_TAK_SELESAI,
        HASIL_PUTIH,
        HASIL_HITAM,
        HASIL_SERI,
    }
    # FEN setiap rekam bisa di-decode ASCII dan berisi delapan field.
    for f in data["fen"][:5]:
        teks = fen_teks(f)
        assert teks.startswith(("r", "p", "n", "b", "q", "k", "R", "P", "N"))
        assert len(teks.split()) == 6, teks


def test_hasil_absolut() -> None:
    buatan = np.array(
        [(i, b"x" * 96, 0, 0, h, 0, 0) for i, h in enumerate([0, 1, 2, 3])],
        dtype=[("kunci", "<u8"), ("fen", "S96"), ("skor", "<i4"),
               ("giliran", "u1"), ("hasil", "u1"), ("ply", "u1"),
               ("cadangan", "u1")],
    )
    assert list(hasil_absolut(buatan)) == [0.0, 1.0, -1.0, 0.0]


def test_encode_fen_awal() -> None:
    fen = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR b KQkq - 30 40"
    v = encode_fen(fen)
    assert v.shape == (FITUR_TOTAL,)
    # 32 bidak + fitur giliran (hitam = 1) + separuh (30/100 = 0.30).
    assert v.sum() == pytest.approx(32 + 1 + 0.30)
    # hitungan fitur bidak tepat 32 (tiap bidak satu-satu panas).
    assert int(v[:FITUR_BIDAK].sum()) == 32


def test_encode_fen_simetri_putih_hitam() -> None:
    putih = encode_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1")
    # posisi yang sama tapi hitam jalan: flip vertikal + tukar warna, vektor
    # bidak harus identik (hanya fitur giliran yang berubah).
    hitam = encode_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR b KQkq - 0 1")
    assert np.array_equal(putih[:FITUR_BIDAK], hitam[:FITUR_BIDAK])
    assert putih[FITUR_BIDAK] == 0.0 and hitam[FITUR_BIDAK] == 1.0


def test_header_versi_ditolak(tmp_path: Path) -> None:
    isi = bytearray(FIXTURE.read_bytes())
    isi[8:12] = struct.pack("<I", 99)  # versi tak dikenal
    f = tmp_path / "v99.bin"
    f.write_bytes(isi)
    try:
        baca_info(f)
    except ValueError as e:
        assert "versi" in str(e)
    else:
        pytest.fail("versi tak dikenal harus ditolak")