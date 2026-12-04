# Kuon 1.1 Finale — status SWE-bench Verified

Diperbarui: 5 Desember 2026.

## Hasil resmi

Dijalankan di H100 dengan vLLM native FP8 (tanpa kuantisasi 4-bit), lalu dinilai
memakai harness Docker resmi `SWE-bench/SWE-bench_Verified`.

| Metrik | Kuon 1.1 Finale | Baseline reference |
|---|---:|---:|
| Instance selesai | 9/16 (56,2%) | 7/16 (43,8%) |
| Presisi patch | 9/9 (100%) | 7/11 (63,6%) |
| Menang langsung | 2 | 0 |
| Regresi | 0 | — |

Biaya GPU: US$0,94 untuk 701 detik.

## Batas kejujuran

- Sampel hanya 16 instance dari 8 repo, bukan 500 instance penuh.
- Uji McNemar menghasilkan p = 0,5, jauh di atas ambang 0,05.
- Rentang kepercayaan 95%: Finale 33,2–76,9%; baseline 23,1–66,8%. Keduanya
  tumpang tindih, jadi keunggulan belum terbukti secara statistik.
- Kebocoran data latih terhadap 16 instance ini **belum diperiksa**.
- Agen dibatasi 14 langkah tanpa alat shell. Tujuh instance menghasilkan patch
  kosong karena batas langkah, bukan karena patch rusak.

Kesimpulan yang boleh dipakai: pada sampel kecil ini Finale menghasilkan patch
yang jauh lebih bersih, tetapi belum terbukti lebih unggul secara umum.

## Kebutuhan host

| Bentuk | Ukuran | Minimum RAM/VRAM |
|---|---:|---:|
| FP8 (presisi rilis) | 56 GiB | 80 GB |
| Q4_K_M GGUF | 32,8 GiB | 48 GB |
| Q2_K_XL GGUF | 25,8 GiB | 32 GB |
| IQ1_S GGUF | 19,8 GiB | 24 GB |

Cache KV menambah sekitar 2,6 GB pada konteks 32K.

FP8 tidak bisa dipakai untuk mengecilkan model ke perangkat rendah: format itu
hanya menghemat separuh dari BF16. Di kartu Ada Lovelace (L4/L40S/RTX 4090),
checkpoint block-FP8 juga jatuh ke kernel weight-only, bukan tensor core FP8.

## Asal-usul model

Finale adalah adaptor LoRA di atas model open-weight MoE 35B (3B aktif). Bobot
basis tidak dilatih dari nol. Adaptor dilatih dengan 1.517 sampel pada H200.
Asal-usul lengkap dan lisensi tercatat di `docs/KUON_1_1_STRATEGY.md`.

## Artefak

- `reports/kuon11_swebench_verified_report.html` — laporan resmi
- `logs/swebench_reports/` — hasil harness per model
- `logs/swebench_clean4k_predictions.json` — patch mentah
- `logs/swebench_h100_run_summary.json` — ringkasan eksekusi GPU
