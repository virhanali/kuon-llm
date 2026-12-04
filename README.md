# Kuon 1.1 Finale

Model bisnis dan coding bilingual (Indonesia–Inggris) yang bisa dilatih, diuji, dan
dijalankan sendiri. Finale adalah rilis Kuon 1.1 yang dipakai untuk produksi.

## Spesifikasi

| Properti | Nilai |
|---|---|
| Arsitektur | MoE (Mixture of Experts) transformer |
| Parameter total | 35B |
| Parameter aktif per token | 3B |
| Presisi rilis | FP8 |
| Konteks maksimum | 1.048.576 token |
| Bahasa | Indonesia dan Inggris |
| Kuat di | perbaikan bug repo, kode Python, konsultasi bisnis, kepatuhan instruksi |

### Kebutuhan host

| Bentuk | Ukuran | Minimum RAM/VRAM |
|---|---:|---:|
| FP8 (presisi rilis) | 56 GiB | 80 GB |
| Q4_K_M GGUF | 32,8 GiB | 48 GB |
| Q2_K_XL GGUF | 25,8 GiB | 32 GB |
| IQ1_S GGUF | 19,8 GiB | 24 GB |

Tambahan untuk cache KV: sekitar 2,6 GB pada konteks 32K.

Catatan: Q4_K_M dan yang lebih kecil adalah konversi GGUF, belum diuji setara
dengan FP8. FP8 hanya menghemat separuh dari BF16, jadi tidak cukup untuk
menjalankan Finale di kartu 24 GB.

## Hasil uji

### SWE-bench Verified (harness Docker resmi, native FP8)

16 instance terpilih dari 8 repo, agen 14 langkah tanpa shell, H100.

| Metrik | Kuon 1.1 | Baseline |
|---|---:|---:|
| Instance selesai | 9/16 (56,2%) | 7/16 (43,8%) |
| Presisi patch | 9/9 (100%) | 7/11 (63,6%) |
| Menang langsung | 2 | 0 |
| Regresi | 0 | — |

Biaya GPU: US$0,94 untuk 701 detik.

Batas kejujuran: n=16, uji McNemar p=0,5, dan rentang kepercayaan kedua model
tumpang tindih. Hasil ini **belum** membuktikan Kuon lebih baik secara statistik.
Belum diperiksa juga apakah ada kebocoran data latih pada 16 instance tersebut.

### Uji internal

| Uji | Hasil |
|---|---|
| Perbaikan repo internal (8 tugas) | 7/8 |
| MBPP tanpa thinking | 15/20 |
| MBPP dengan thinking | 11/15 |
| Reasoning 15 soal | 15/15 |
| Throughput | 192 tok/s |

## Mulai

```bash
python -m venv venv && source venv/bin/activate
pip install -e .
pytest -q
```

Menjalankan agen:

```bash
bin/kuon chat
```

Angka acuan di atas berasal dari laporan di `reports/` dan `docs/`.

## Struktur repo

| Path | Isi |
|---|---|
| `kuon/` | arsitektur, tokenizer, kuantisasi, SFT, alignment |
| `kuon_agent/` | loop agen, harness agentic, keamanan, server |
| `scripts/` | pelatihan, evaluasi, kuantisasi, laporan |
| `notebooks/` | runner untuk Kaggle dan Colab |
| `deploy/` | server vLLM dan pelatihan di Modal |
| `tests/` | unit test |
| `reports/` | laporan HTML siap dibagikan |
| `docs/` | status eksperimen dan catatan strategi |

## Lisensi

Lihat [LICENSE](LICENSE). Bobot basis berasal dari model open-weight; asal-usul
lengkap tercatat di `docs/`.
