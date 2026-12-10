# Kuon 1

Kuon 1 adalah asisten AI bilingual (Indonesia–Inggris) dari Kuon Studio untuk
operasional dan analisis bisnis. Versi produksi berjalan di VPS kecil:
**Nanbeige4.3-3B** (bobot open-weight, GGUF `Q4_K_M`) dilayani `llama-server`,
dibungkus `kuon_agent` yang memeriksa bukti, menghitung angka dengan rumus
pasti, dan menjawab dengan sitasi — atau mengakui terus terang bila bukti
belum menjawab pertanyaan.

| Properti | Nilai |
|---|---|
| Model Kuon 1 | Nanbeige4.3-3B (GGUF `Q4_K_M`, ~1,9 GiB) via `llama-server` |
| API publik | `POST /v1/chat/completions`, model id `kuon-1` |
| Konteks | 4096 token (VPS 2 vCPU / 7,5 GiB) |
| Bahasa | Indonesia dan Inggris |
| Kuat di | tabel penjualan & KPI bisnis (dihitung deterministik), ringkasan dokumen lampiran, fakta terkini dari web dengan sitasi |

Mode chat ada dua: `business` (angka hanya dari data pengguna/dokumen, KPI
dihitung alat deterministik) dan `general` (fakta eksternal dari pencarian
web). Untuk pertanyaan faktual, potongan web yang tidak relevan dibuang
sebelum sampai ke model; bila tidak ada bukti yang menjawab, Kuon 1 abstain
dengan jujur alih-alih menebak entitas.

## Menjalankan di VPS

Detail lengkap di [deploy/vps.md](deploy/vps.md); cara tercepat:

```bash
NANBEIGE_GGUF_URL="https://.../Nanbeige4.3-3B-Q4_K_M.gguf" bash deploy/setup-vps.sh
curl -s 127.0.0.1:8000/api/kuon/health
# {"status":"ok","model":"kuon-1","engine":"kuon-1",...}
```

Ringkasnya: `llama-server` pada `127.0.0.1:8081`
(`-t 2 -c 4096 --cache-ram 256`, `MemoryMax=4500M`, unit
`deploy/kuon-llama.service`), lalu server agen pada `127.0.0.1:8000`
(`--engine llama-server --llama-url http://127.0.0.1:8081`, unit
`deploy/kuon-studio.service`). Thinking mode mati secara default di VPS (token
reasoning adalah jalur lambat di 2 vCPU); blok `<think>` yang tetap lolos
dibuang di klien maupun lapisan agen, termasuk saat streaming SSE.

## Pengembangan lokal

```bash
python -m venv venv && source venv/bin/activate
pip install -e ".[dev]"        # dev/tests; server produksi cukup: pip install --no-deps -e .
pytest -q
```

Server tanpa `llama-server` (untuk smoke test UI):

```bash
venv/bin/python -m kuon_agent.server --engine mock --port 8000
```

## Struktur repo

| Path | Isi |
|---|---|
| `kuon_agent/` | produksi: loop agen, pencarian web + filter relevansi, alat KPI deterministik, server OpenAI-compatible (`llama-server` sebagai engine Kuon 1) |
| `deploy/` | unit systemd `kuon-llama` + `kuon-studio`, skrip setup VPS, Caddy, panduan 1.1 |
| `kuon/` | paket riset lama (arsitektur Transformer internal, tokenizer, SFT/alignment) — dipertahankan untuk tes dan sejarah riset 1.1; **bukan** jalur produksi Kuon 1 dan tidak dipasang di VPS |
| `scripts/` | evaluasi & preparasi data riset 1.1, distilasi, laporan SWE-bench (skrip pelatihan Kuon 1 lama sudah dihapus) |
| `notebooks/` | runner riset 1.1 (Finale/REAP) untuk Colab/Kaggle |
| `tests/` | unit test agen, server, pencarian, alat bisnis, dan paket riset |
| `reports/` | laporan HTML 1.1 siap dibagikan |
| `docs/` | status & strategi riset 1.1 |

## Kuon 1.1 Finale (riset, bukan engine VPS)

Bagian ini adalah catatan riset untuk lini Kuon 1.1, bukan deskripsi engine
produksi Kuon 1 di atas.

Model bisnis dan coding bilingual (Indonesia–Inggris) yang biasanya dilatih
dengan adaptor LoRA di atas model open-weight MoE 35B.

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

### Hasil uji

#### SWE-bench Verified (harness Docker resmi, native FP8)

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

#### Uji internal

| Uji | Hasil |
|---|---|
| Perbaikan repo internal (8 tugas) | 7/8 |
| MBPP tanpa thinking | 15/20 |
| MBPP dengan thinking | 11/15 |
| Reasoning 15 soal | 15/15 |
| Throughput | 192 tok/s |

Angka acuan di atas berasal dari laporan di `reports/` dan `docs/`
(antara lain `docs/SWEBENCH_FINALE_STATUS.md` dan
`docs/KUON_1_1_STRATEGY.md`).

## Lisensi

Lihat [LICENSE](LICENSE). Bobot Kuon 1 (Nanbeige4.3-3B) mengikuti lisensi
upstream-nya; periksa kartu modelnya sebelum redistribusi. Kode agen dan
riset di repo ini mengikuti LICENSE repo.
