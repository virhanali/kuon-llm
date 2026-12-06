# Kuon 1.1 Finale + Looped Qwen4 (recurrent depth)

Catatan audit dan percobaan pemasangan patch loopeness Qwen4 ke llama.cpp.

Tanggal: 6 Desember 2026.

## Ringkasan

Patch runtime "looped Qwen4" menjalankan layer tengah model dua atau tiga kali
tanpa menambah bobot. Ada dua karya berbeda yang sering dicampur di media sosial:

| | Blog tiltastech (`sliderforthewin`) | Repo `Shokou1` di Hugging Face |
|---|---|---|
| Layer diulang | **L12–27 (16 layer)** | **L20–23 (4 layer)** |
| Mekanisme | Adapter 22,8 MB (`HCWorkspaceEntry` + 4 `HCCrossPassMixers`, 0 LoRA; `vLLM`/`sushi`/`Hibana`) | Patch runtime llama.cpp |
| LiveCodeBench v6 | 48,3% → **66,7%** | tidak diukur |
| AIME 2024 | 86,7% → 93,3% | tidak diukur |
| GPQA Diamond | tidak diukur | **kalah**: 54 benar vs 66 single-pass |

Twit yang beredar memakai angka blog, tetapi menautkan repo Shokou1. Angka
besarnya milik blog; repo Shokou1 hanya melaporkan satu contoh perbaikan kode.

## Signifikansi statistik (hitungan sendiri, McNemar eksak)

| Uji | Menang/Kalah | n | p |
|---|---|---|---|
| LiveCodeBench v6 | +14/−3 | 60 | **0,013** |
| LCB Hard (`lcb_dsv41_all33`) | +6/−2 | 33 | 0,289 |
| AIME 2024 | +2/−0 | 30 | 0,50 |
| AIME 2025 | +1/−0 | 30 | 1,00 |
| BFCL | +4/−0 | 120 | 0,125 |

Hanya **LiveCodeBench v6** (`p = 0,013`) yang signifikan secara statistik secara individu pada α = 0,05. `LCB Hard` (`6/33 → 10/33`, `+6/−2`) dan kenaikan AIME (`+2/−0` dan `+1/−0`) masih berada di dalam rentang variasi acak bila diuji terpisah, meski secara agregat 8 suite (681 soal) total skor naik dari 561 ke 585 (`+24` soal bersih, `0` regresi).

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
- Uji model butuh unduhan ~20 GiB (`IQ1_S`) atau 33,5 GiB (`Q4`) untuk jalur `llama.cpp` dan RAM/VRAM besar; mesin lokal (8,7 GiB RAM, tanpa GPU NVIDIA) tidak cukup untuk `llama.cpp` GGUF biasa.
- Binary hasil build `llama-server` + `libllama.so.1.1.1` sudah disalin permanen ke `/home/esb/bin/llama-looped/` (wrapper: `/home/esb/bin/llama-server-looped`) agar tidak hilang saat reboot/pembersihan `/tmp`.

## Catatan tambahan: LookAtMyQuant (3,5 GB peak RAM) & twit `@mushanchu1`

- **LookAtMyQuant (`TeksEdge` / `ShinMegamiBoson/lookatmyquant`):** `Qwen4-35B-A3B-LookAtMyQuant-3.5-10.6GB` memang bisa berjalan di **3,5 GB peak RAM** (`2,90 GB` bobot panas + `0,256 GB` LRU cache + `~0,45 GB` KV) dengan streaming cold experts & tabel n-gram dari flash (`15,62 GB` cold / `18,56 GB` total di disk; akurasi `85,17%` mode `stock` vs `87,07%` BF16). Namun formatnya `qwen4-packed-1-split` (MLX/CUDA + fallback PyTorch CPU untuk uji), **bukan GGUF**, belum mendukung adapter loop `sliderforthewin`, dan tidak memuat PEFT LoRA Kuon 1.1.
- **Twit `@mushanchu1` (`sliderforthewin/Looped-Qwen4-35B-A3B`):** Merujuk langsung ke karya `@jasontitus` (`L12..27`, 22,8 MB, 0 LoRA), bukan `Shokou1`. Dua koreksi kecil atas ringkasan twit: `T=3` adalah 3 pass total (1 dasar + 2 ekstra), dan klaim `~2×` lebih cepat di M5 Max merujuk pada pengurangan token/waktu jawab seri `Looped-Qwen3.8-27B` — pada `Qwen4-35B-A3B` di H100, `T=3` memang memangkas token (`-5,3%` LCB v6, `-13,9%` AIME 2025), tetapi throughput turun ~2× (`2.495 → 1.121 tok/s`). Patch `llama.cpp` di repo ini (`Shokou1`, `L20..23` tanpa bridge) tetap berbeda dari mekanisme `HCWorkspaceEntry`/`HCCrossPassMixers` milik `sliderforthewin`.

## Berkas

- `patches/qwen4-loop-upstream.patch` — patch asli dari repo Shokou1
- `patches/qwen4-loop-mtp-fix.patch` — tambalan MTP
- `docs/looped-qwen4/upstream-variants.json` — konfigurasi varian upstream
