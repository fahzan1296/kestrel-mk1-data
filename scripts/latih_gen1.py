"""Latih artefak NNUE gen-1 dari seluruh batch dataset KMRCDS01.

Pemakaian (dari akar repo):  python scripts/latih_gen1.py [globin ...]
Globin default: dataset/train-*.bin. Artefak float + int8 ditulis ke
bobot/bobot-gen1-{float,int8}.npz; metrik ringkas ke stdout (untuk dicatat ke
notebook Kaggle).
"""

from __future__ import annotations

import sys
from glob import glob
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from trainer import evaluasi_mse, kuantisasi, latih, simpan_npz  # noqa: E402
from trainer import KonfigLatih  # noqa: E402


def main() -> int:
    globin_list = sys.argv[1:] or ["dataset/train-*.bin"]
    berkas = sorted({b for g in globin_list for b in glob(g)})
    if not berkas:
        print(f"tidak ada berkas: {' '.join(globin_list)}", file=sys.stderr)
        return 1

    konfig = KonfigLatih()  # default gen-1: H=128, epok=80 (terukur terbaik)
    artefak = latih(berkas, konfig)
    terkualifikasi = kuantisasi(artefak)

    # MSE terkuantisasi diukur ulang pada seluruh data supaya delta kuantisasi
    # terlihat, bukan diasumsikan nol.
    mse_kuant = evaluasi_mse(terkualifikasi, berkas)

    Path("bobot").mkdir(exist_ok=True)
    simpan_npz(terkualifikasi, "bobot/bobot-gen1-int8.npz")
    simpan_npz(artefak, "bobot/bobot-gen1-float.npz")

    print(f"globin          : {' '.join(globin_list)}")
    print(f"rekam non-mate  : {artefak['rekam']} "
          f"(latih {artefak['latih']}, uji {artefak['uji']})")
    print(f"rmse uji        : {artefak['rmse_uji']:.0f} cp")
    print(f"korelasi uji    : {artefak['korelasi_uji']:.4f}")
    print(f"tanda benar    : {artefak['tanda_benar']:.4f}")
    print(f"fraksi aktif    : {artefak['aktif']:.3f}")
    print(f"mse kuantisasi  : {mse_kuant:.0f} "
          f"(rmse {mse_kuant ** 0.5:.0f} cp)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())