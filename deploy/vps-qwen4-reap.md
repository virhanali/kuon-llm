# Kuon 1.1 REAP-96 (+ Lazy PLE) di Laptop Lokal & VPS 4 vCPU / 8 GB RAM

Panduan menjalankan hasil GGUF dari [reap_prune_qwen4.py](../scripts/reap_prune_qwen4.py) (`K=96`, 48-sample `frequency_weighted` REAP + Clean 4K LoRA + 64-chunk imatrix + Lazy PLE) di **Laptop lokal (`Ryzen 5 5500U`)** maupun **VPS `4 vCPU / 8 GB RAM`** memakai **NVMe SSD**.

## 1. Hasil Benchmark Terverifikasi (CPU 4-thread, `--ple` lazy mmap)

Semua varian diuji memakai `llama.cpp b12977` (`-ot per_layer_token_embd=CPU -ngl 0 -t 4 -c 4096 --jinja --reasoning-budget 0 --repeat-penalty 1.05 --temperature 0.0`) pada 5 prompt inti (`id_identity`, `py_margin`, `acct_debit_credit`, `agent_tool_json`, `go_half_up`):

| Varian REAP-96 | Ukuran GGUF | Total Disk (+ PLE `11,52 GB`) | `VmRSS` Pre / Post | Decode / Prefill (4 thread) | Kualitas (5 Prompt) |
|---|---|---|---|---|---|
| **`IQ4_XS`** | `7,64 GiB` (`8,20 GB`) | `19,72 GB` | `8,38 / 9,66 GiB` | `6,46–6,77` / `14,65–23,90 tok/s` | **5/5 lolos** (paling bersih & cepat; typo ID minor `hunggal_margin`, `dekat`, `Pembesian`) |
| **`IQ3_XS`** | `5,99 GiB` (`6,43 GB`) | `17,95 GB` | `6,73 / 8,02 GiB` | `4,42–4,53` / `11,01–26,11 tok/s` | **4/5** (**gagal faktual** di `acct_debit_credit`: Liabilitas/Ekuitas/Pendapatan ditulis Debit `+`, Debit Kas / Kredit Kas) |
| **`IQ3_XXS`** (`+ output_hc=q8_0`) | `5,62 GiB` (`6,03 GB`) | `17,55 GB` | `6,36 / 7,66 GiB` | `4,73–4,88` / `11,79–27,74 tok/s` | **5/5 faktual lolos** (kalahkan `IQ3_XS` di kecepatan `+8%`, RAM `-370 MiB`, & akuntansi benar; ada artefak ejaan ID `pembahan`, `Bebiaya`, `pembibatan`, `Purbanya`) |

*(Baseline lama 8-sample `REAP-64` tanpa `--reasoning-budget 0` gagal total `0/3` di semua varian karena loop & kebocoran thinking token.)*

## 2. Pilihan Varian & Hardware

### Laptop Lokal (`AMD Ryzen 5 5500U`, `173 GB` free `C:\`) — Rekomendasi Utama
- **Windows native `llama-server.exe` atau WSL2 dengan `.wslconfig` `memory>=12GB`:** pakai **`kuon11-clean4k-reap96-IQ4_XS.gguf`** (`7,64 GiB`, `VmRSS 9,66 GiB`, `6,46–6,77 tok/s` di 4 thread — lebih cepat di 6–8 thread). Kualitas & bahasa Indonesia paling bersih (`5/5` lolos).
- **WSL2 default (`8,7 GiB` RAM tanpa ubah `.wslconfig`):** pakai **`kuon11-clean4k-reap96-IQ3_XXS.gguf`** (`5,62 GiB`, `VmRSS 7,66 GiB`, `4,73–4,88 tok/s`).

### VPS `4 vCPU / 8 GB RAM`
- Pakai **`kuon11-clean4k-reap96-IQ3_XXS.gguf`** (`VmRSS` post-infer `7,66 GiB`, muat di RAM 8 GB dengan swap cadangan 4 GB).
- **Peringatan Disk `20 GB` (mis. `instabox.sh`):** `IQ3_XXS` (`6,03 GB`) + PLE (`11,52 GB`) = **`17,55 GB`**, hanya menyisakan `~2,45 GB` untuk OS + log (tidak cukup untuk swapfile 4 GB; `IQ4_XS` + PLE = `19,72 GB` tidak muat). Untuk self-host di VPS disarankan **minimal disk `25–30 GB` NVMe** — atau jalankan model di laptop dan jadikan VPS `20 GB` sekadar reverse proxy/tunnel.

## 3. File model & tabel PLE N-gram (tidak disentuh LoRA)
1. **Model utama (tanpa PLE):**
   - Laptop (RAM >= 12 GB / Windows native): `kuon11-clean4k-reap96-IQ4_XS.gguf` (`7,64 GiB` / `8,20 GB`)
   - VPS 8 GB RAM / WSL2 8,7 GiB: `kuon11-clean4k-reap96-IQ3_XXS.gguf` (`5,62 GiB` / `6,03 GB`)
2. **Tabel PLE N-gram (`10,73 GiB` / `11,52 GB`):**
   ```bash
   hf download unsloth/Qwen4-35B-A3B-GGUF \
     --include "engram/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file" \
     --local-dir /opt/kuon/models
   ```
   Dibaca *lazy on-demand* lewat `mmap` dari NVMe SSD (`-ot per_layer_token_embd=CPU`).

## 4. Siapkan swap (wajib di VPS RAM 8 GB, butuh disk >= 25 GB)
```bash
sudo fallocate -l 4G /swapfile && sudo chmod 600 /swapfile
sudo mkswap /swapfile && sudo swapon /swapfile
echo '/swapfile none swap sw 0 0' | sudo tee -a /etc/fstab
```

## 5. Jalankan `llama-server` (`b12977+`, CPU 4 thread + PLE lazy mmap)
Ganti path `-m` ke `IQ4_XS` (laptop >=12 GB) atau `IQ3_XXS` (8 GB RAM):
```bash
/opt/kuon/llama-server \
  -m /opt/kuon/models/kuon11-clean4k-reap96-IQ4_XS.gguf \
  --ple /opt/kuon/models/engram/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file \
  -ot per_layer_token_embd=CPU \
  -ngl 0 -t 4 -np 1 -c 4096 --jinja \
  --reasoning-budget 0 --repeat-penalty 1.05 \
  --host 127.0.0.1 --port 8000
```
*(Untuk OpenCode harness dengan system prompt + tool schema besar, naikkan konteks menjadi `-c 16384 -ctk q8_0 -ctv q8_0` dan tambahkan `--alias kuon11-reap96`.)*

## 6. Hubungkan `kuon_agent` CLI & OpenCode
Untuk `kuon_agent` CLI:
```bash
export KUON_API_BASE="http://127.0.0.1:8000/v1"
export KUON_MODEL="kuon11-clean4k-reap96-IQ4_XS.gguf"
bin/kuon chat
```

Untuk **OpenCode** (`~/.config/opencode/opencode.json` atau `opencode.json` di root project):
```json
{
  "$schema": "https://opencode.ai/config.json",
  "provider": {
    "kuon-local": {
      "npm": "@ai-sdk/openai-compatible",
      "name": "Kuon Local (llama-server)",
      "options": { "baseURL": "http://127.0.0.1:8000/v1" },
      "models": {
        "kuon11-reap96": { "name": "Kuon 1.1 REAP-96" }
      }
    }
  },
  "model": "kuon-local/kuon11-reap96"
}
```

## Catatan jujur
- **Beban disk:** tabel PLE (`10,73 GiB` / `11,52 GB`) wajib berada di **NVMe SSD** (bukan HDD) karena setiap token membaca baris hash n-gram dari disk bila belum ada di Linux page cache.
- **Kapasitas pruning `REAP-96`:** menjaga `79,95%` mean routing mass retention (`65,24%` min layer) dibanding `65,49%` / `49,36%` pada `K=64`. Pengetahuan trivia/domain langka di luar set kalibrasi Kuon tetap berkurang dibanding `256` experts penuh.
- **Mengapa `IQ3_XXS` butuh `--tensor-type output_hc=q8_0` & mengungguli `IQ3_XS`:** tanpa override tersebut, `llama-quantize` berhenti karena `output_hc_down.weight` & `output_hc_up.weight` tidak punya entri imatrix; menjaganya pada `q8_0` (`+2,12 MiB` masing-masing) membuat `IQ3_XXS` tetap koheren secara faktual dan justru lolos `acct_debit_credit` (berbeda dengan `IQ3_XS` yang tergelincir polaritas debit/kredit), meski `IQ3_XXS` tetap menunjukkan typo ejaan Indonesia minor dari kompresi `3,06 bpw`.
- **Clean 4K LoRA tetap terpisah (`74 MB`):** `kuon11_clean_frontier_lora/adapter_model.safetensors` (`sha256: bdfbf051...`) tidak ditimpa, sehingga tetap bisa dipasang atau di-merge ulang ke model penuh `256` experts ketika GPU/Modal tersedia lagi.

---

## 7. Kuon 1.1 v2 (Level-2 Identity + Post-Pruning Healing + Anti-Lag Windows)

Pipeline v2 melatih LoRA Level-2 + **40/40 full-rank MoE top-k routers** di atas `REAP-96 + Clean-4K` (`460` sampel identitas Kuon Studio + healing coding/akuntansi, `2` epoch / `115` steps, puncak VRAM `16,62 GiB` di Colab L4, lalu di-merge ke `291` tensor + `40` router + `lm_head`).

### Perbandingan Varian Terverifikasi (`eval_kuon11_v2_gate.py`, Zero System Prompt)

| Varian v2 | Ukuran (`bytes`) | Config Uji | `VmRSS` Pre / Post | Identity Leaks | Decode / Prefill | Keputusan |
|---|---|---|---|---|---|---|
| **`bf16` (Gate)** | `27,77 GiB` (`29.813.956.224`) | `-ngl 12 -t 4` | `29,60 / 31,58 GB` | **0/5** | `4,34–4,43` / `12,04–14,49 tok/s` | Lulus gate (`4/5` core) |
| **`SmartQ` (`iq2_s` gate/up)** | `6,18 GiB` (`6.637.231.648`) | `-ngl 0 -t 4` | `6,65 / 8,53 GiB` | **0/5** | `5,98–6,13` / `11,14–15,04 tok/s` | **Ditolak** (regresi kualitas & lebih lambat di CPU) |
| **`IQ4_XS` (`kuon-1.1-v2-reap96-IQ4_XS.gguf`)** | `7,67 GiB` (`8.240.897.568`) | `-ngl 0 -t 4` | `8,14 / 10,03 GiB` | **0/5** | **`6,77–6,88`** / **`14,52–19,70 tok/s`** | **Rilis Produksi Utama** |

*Mengapa `SmartQ` (`iq2_s`) ditolak:* menghasilkan syntax error Python (`Margin kotor = ...`), membalik aturan debit/kredit akuntansi, salah aritmetika pembulatan Go, serta dequantisasi `iq2_s` di CPU AVX2 `13%` lebih lambat saat decode dibanding `IQ4_XS`.

### Konfigurasi Anti-Lag Laptop (`16 GB` RAM Windows + `9 GB` WSL2)

Penyebab lag di v1 (`start-kuon.bat`): tidak ada `--cache-ram`, sehingga `llama-server.exe` mengalokasikan prompt cache default **`8192 MiB` (8 GB)** bersama `-c 16384 -t 6 -tb 8`. Di v2, batas RAM dikunci ketat:

```bat
start "Kuon-1.1" /MIN /BELOWNORMAL "C:\tools\llama-cpp\llama-server.exe" ^
  -m "C:\models\kuon-1.1\kuon-1.1-v2-reap96-IQ4_XS.gguf" ^
  --ple "C:\models\kuon-1.1\engram\Qwen4-35B-A3B-engram-IQ4_NL.gguf_file" ^
  -ot per_layer_token_embd=CPU ^
  -ngl 0 -t 4 -tb 6 -np 1 -c 8192 ^
  -ctk q8_0 -ctv q8_0 --cache-ram 256 ^
  --jinja --reasoning-budget 0 --repeat-penalty 1.05 ^
  --alias kuon-1.1-reap96 --host 0.0.0.0 --port 8000 ^
  --log-file "C:\tools\llama-cpp\kuon-server.log"
```

*(Jangan gunakan `--no-mlock` karena `llama.cpp b13034` menolaknya, dan jangan offload Vulkan iGPU AMD Vega 7 karena hang UMA pinned memory.)*
