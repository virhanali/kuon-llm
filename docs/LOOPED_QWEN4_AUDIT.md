# Kuon 1.1 Finale + Looped Qwen4 (recurrent depth)

Catatan audit dan percobaan pemasangan patch loopeness Qwen4 ke llama.cpp.

Tanggal: 6 Desember 2026.

## Ringkasan

Patch runtime "looped Qwen4" menjalankan layer tengah model dua atau tiga kali
tanpa menambah bobot. Ada dua karya berbeda yang sering dicampur di media sosial:

| | Blog tiltastech (`sliderforthewin`) | Repo `Shokou1` di Hugging Face |
|---|---|---|
| Layer diulang | **L12–27 (16 layer)** | **L20–23 (4 layer)** |
| Mekanisme | Adapter 22,8 MB + plugin vLLM | Patch runtime llama.cpp |
| LiveCodeBench v6 | 48,3% → **66,7%** | tidak diukur |
| AIME 2024 | 86,7% → 93,3% | tidak diukur |
| GPQA Diamond | tidak diukur | **kalah**: 54 benar vs 66 single-pass |

Twit yang beredar memakai angka blog, tetapi menautkan repo Shokou1. Angka
besarnya milik blog; repo Shokou1 hanya melaporkan satu contoh perbaikan kode.

## Signifikansi statistik (hitungan sendiri, McNemar eksak)

| Uji | Menang/Kalah | n | p |
|---|---|---|---|
| LiveCodeBench v6 | +14/−3 | 60 | **0,013** |
| LCB Hard | +15/−3 | 33 | **0,008** |
| AIME 2024 | +2/−0 | 30 | 0,50 |
| AIME 2025 | +1/−0 | 30 | 1,00 |
| BFCL | +4/−0 | 120 | 0,125 |

Hanya dua uji kode yang signifikan. Kenaikan AIME berasal dari dua soal dan
tidak didukung statistik.

## Pemasangan patch di llama.cpp b12977 (terverifikasi)

| Pemeriksaan | Hasil |
|---|---|
| `git apply --check` di tag `b12977` | cocok |
| `libllama.so.1.1.1` terkompilasi | berhasil |
| `llama-server` terkompilasi | berhasil |
| Simbol `QWEN4_LOOP_PASSES` di binary | ada |
| Dukungan `qwen4exp` | 134 string, utuh |

Patch juga cocok di commit penulis `59b7165` dan di HEAD saat itu.

## Tambalan wajib: MTP harus dimatikan

Patch menolak model bila `n_layer() != 40`. GGUF Qwen4 mendeklarasikan 41 layer
karena membawa satu blok MTP, sehingga guard melempar error.

`load_mtp` default-nya `false`, dan kode sudah punya preseden untuk kasus ini di
`llama_model_deepseek4`. Perbaikannya kecil, ada di
`patches/qwen4-loop-mtp-fix.patch`.

## Status verifikasi ulang (6 Des 2026, setelah reboot)

| Pemeriksaan | Hasil |
|---|---|
| Dua patch berurutan dari repo bersih | **lolos** (lewat `scripts/patch_llama_looped_qwen4.sh`) |
| `cmake` konfigurasi | lolos |
| `llama-server` terkompilasi | **berhasil** (build 12977) |
| `QWEN4_LOOP_PASSES` di binary | ada |
| Guard "40-layer Qwen4" di binary | ada |

Patch MTP yang saya tulis sebelumnya sempat cacat (hunk tidak lengkap) dan sudah
diperbaiki; sekarang teruji lewat `git apply` dari keadaan bersih.

## Yang belum terverifikasi

- **Belum ada uji dengan GGUF sungguhan.** Yang terbukti baru: patch terpasang,
  kode terkompilasi, guard dan simbol ada di binary.
- Uji model butuh unduhan ~20 GiB (IQ1_S) atau 33,5 GiB (Q4) dan RAM besar;
  mesin lokal (8 GB) tidak cukup.
- Kompilasi ulang perlu dilakukan setelah reboot karena `/tmp` terhapus.

## Berkas

- `patches/qwen4-loop-upstream.patch` — patch asli dari repo Shokou1
- `patches/qwen4-loop-mtp-fix.patch` — tambalan MTP
- `docs/looped-qwen4/upstream-variants.json` — konfigurasi varian upstream
