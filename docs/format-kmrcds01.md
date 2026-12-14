<div align="center">

# Format rekam data latih KMRCDS01

Ringkas, biner, tanpa kompresi, determinan — kontrak antara mesin C
(`core/dataset`) dan pipa Python di repo ini.

</div>

## Susunan berkas

```
+0   .. +7    penanda "KMRCDS01"             (8 byte)
+8   .. +11   versi format (u32 LE)          = 1
+12  .. +15   ukuran satu rekam (u32 LE)     = 112
+16  .. +31   cadangan (16 byte)             = nol
+32  ..        rekam, masing-masing 112 byte
```

Ukuran berkas **wajib** `32 + n × 112`. Pembaca menolak berkas yang bukan
kelipatan itu, penanda yang salah, atau versi tak dikenal (`FormatRekamSalah`).

## Satu rekam (112 byte)

```
+0   .. +95   FEN posisi (ASCII, NUL-padded)         96 byte
+96  .. +99  skor pencarian (i32 LE, cp, sudut pandang aktif)
+100         giliran (u8: 0 = putih, 1 = hitam)
+101         hasil permainan (u8, lihat tabel di bawah)
+102         ply (u8, indeks langkah sejak awal permainan)
+103         cadangan (u8)                            = nol
```

### Kode hasil (sudut pandang absolut)

| Nilai | Arti |
| --- | --- |
| 0 | tak selesai (permainan batas ply; jangan dipakai sebagai label) |
| 1 | putih menang |
| 2 | hitam menang |
| 3 | seri |

`hasil_absolut()` memetakan kode itu ke `+1 / -1 / 0`; hasil 0 untuk
tak-selesai maupun seri.