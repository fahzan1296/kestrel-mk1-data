"""Kasus untuk trainer gen-1: saringan mate, kuantisasi, dan latih mini."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from kmrcds01 import HASIL_SERI, PENANDA, REKAM_DTYPE, REKAM_UKURAN, baca_semua  # noqa: E402
import tempfile

from trainer import BATAS_MATE, LAJU_BAWAAN, KonfigLatih, kuantisasi, latih  # noqa: E402

FEN_UJI = b"4k3/8/8/8/8/8/8/4K3 w - - 0 1"


def _rekam_sintetis(jumlah: int) -> np.ndarray:
    """Rekam sintetis: posisi K v K, skor bervariasi, hasil seri/tak selesai."""
    rng = np.random.default_rng(3)
    rekam = np.zeros(jumlah, dtype=REKAM_DTYPE)
    for i in range(jumlah):
        rekam[i]["fen"] = FEN_UJI.ljust(96, b"\x00")
        rekam[i]["skor"] = int(rng.integers(-800, 800))
        rekam[i]["giliran"] = i % 2
        rekam[i]["hasil"] = HASIL_SERI if i % 2 else 0  # tak selesai
        rekam[i]["ply"] = (i * 7) % 200
        rekam[i]["kunci"] = i
    return rekam


def _tulis(path: Path, rekam: np.ndarray) -> None:
    """Tulis berkas KMRCDS01 sintetis memakai header baku reader."""
    import struct

    head = struct.Struct("<8sII16x").pack(PENANDA, 1, REKAM_UKURAN)
    path.write_bytes(head + rekam.tobytes())


def test_kuantisasi_bentuk_dan_dekuantisasi_dapat_dibalik() -> None:
    rng = np.random.default_rng(1)
    artefak = {
        "w1": rng.standard_normal((16, 770)).astype(np.float32),
        "b1": rng.standard_normal(16).astype(np.float32),
        "w2": rng.standard_normal((2, 16)).astype(np.float32),
        "b2": rng.standard_normal(2).astype(np.float32),
        "tersembunyi": 16,
        "cp_klip": 8000.0,
        "fitur": 770,
        "kerugian": 1.0,
        "rekam": 1,
    }
    q = kuantisasi(artefak)
    assert q["w1"].shape == (16, 770) and q["w1"].dtype == np.int8
    assert q["w2"].dtype == np.int8
    # bias tetap float32: pembulatannya nol dan merusak model (ADR 0001).
    assert q["b1"].dtype == np.float32 and q["b2"].dtype == np.float32
    assert np.issubdtype(q["skala1"].dtype, np.floating)
    assert int(np.max(np.abs(q["w1"]))) <= 127
    # dekuantisasi mendekati aslinya dalam toleransi satu langkah kuantum.
    assert np.allclose(q["w1"] * q["skala1"], artefak["w1"], atol=q["skala1"] * 1.01)


def test_latih_data_minim_selesai_terukur(tmp_path: Path) -> None:
    path = tmp_path / "mini.bin"
    _tulis(path, _rekam_sintetis(64))
    artefak = latih(str(path))
    # saringan mate tidak membuang apa pun di data ini: rekam == jumlah rekam.
    assert artefak["rekam"] == 64
    assert np.isfinite(artefak["kerugian"])
    assert artefak["fitur"] == 770
    assert baca_semua(str(path))["skor"].shape == (64,)


def test_batas_mate_menyaring_skor_absolut() -> None:
    rekam = np.zeros(4, dtype=REKAM_DTYPE)
    rekam["skor"] = [29999, -30000, 0, 15000]
    sisa = np.abs(rekam["skor"].astype(np.float32)) < BATAS_MATE
    assert sisa.tolist() == [False, False, True, True]
def test_peluruhan_laju_akhir_mencapai_target() -> None:
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "mini.bin"
        _tulis(path, _rekam_sintetis(64))
        artefak = latih(str(path), KonfigLatih(epok=12, laju_akhir=0.002))
        # laju epok terakhir tepat pada laju_akhir (peluruhan linear penuh).
        assert abs(artefak["laju_akhir"] - 0.002) < 1e-9

def test_tanpa_laju_akhir_konstan() -> None:
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "mini.bin"
        _tulis(path, _rekam_sintetis(64))
        artefak = latih(str(path), KonfigLatih(epok=8))
        # default gen-1: tanpa peluruhan, laju epok terakhir = laju awal.
        assert abs(artefak["laju_akhir"] - LAJU_BAWAAN) < 1e-9
