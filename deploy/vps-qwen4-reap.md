# Kuon 1.1 Finale (REAP-Pruned + Lazy PLE) on 4 vCPU / 8 GB RAM VPS

Panduan menjalankan hasil GGUF dari [reap_prune_qwen4.py](../scripts/reap_prune_qwen4.py) dan [finale_reap_gguf_colab.py](../notebooks/finale_reap_gguf_colab.py) di VPS **4 vCPU / 8 GB RAM** memakai **NVMe SSD**.

## 1. File model yang ditaruh di VPS
1. **Model utama (tanpa PLE):** `kuon11-finale-reap64-IQ4_XS.gguf` (`~5,60 GiB`) — muat penuh di RAM 8 GB pada presisi 4-bit.
   - *(Alternatif: `reap96-IQ3_XS.gguf` `~5,85 GiB`.)*
2. **Tabel PLE N-gram (tidak disentuh LoRA):**
   ```bash
   hf download unsloth/Qwen4-35B-A3B-GGUF \
     --include "engram/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file" \
     --local-dir /opt/kuon/models
   ```
   Ukuran file: `10,73 GiB`, dibaca *lazy on-demand* lewat `mmap` dari NVMe SSD (`-ot per_layer_token_embd=CPU`).

## 2. Siapkan swap + batas cgroup (wajib di RAM 8 GB)
```bash
sudo fallocate -l 4G /swapfile && sudo chmod 600 /swapfile
sudo mkswap /swapfile && sudo swapon /swapfile
echo '/swapfile none swap sw 0 0' | sudo tee -a /etc/fstab
```

## 3. Jalankan `llama-server` (CPU 4 thread + PLE lazy mmap)
```bash
/opt/kuon/llama-server-looped \
  -m /opt/kuon/models/kuon11-finale-reap64-IQ4_XS.gguf \
  --ple /opt/kuon/models/engram/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file \
  -ot per_layer_token_embd=CPU \
  -ngl 0 -t 4 -np 1 -c 8192 --jinja \
  --host 127.0.0.1 --port 8000
```

## 4. Hubungkan `kuon_agent` CLI
```bash
export KUON_API_BASE="http://127.0.0.1:8000/v1"
export KUON_MODEL="kuon11-finale-reap64-IQ4_XS.gguf"
bin/kuon chat
```

## Catatan jujur
- **Beban disk:** tabel PLE (`10,73 GiB`) harus berada di **NVMe SSD** (bukan HDD) karena setiap token membaca baris hash n-gram dari disk bila belum ada di Linux page cache.
- **Kapasitas domain:** pruning `256 → 64` atau `96` experts menjaga domain coding & ID/EN dari set kalibrasi Kuon, tetapi pengetahuan trivia/domain langka di luar kalibrasi pasti berkurang dibanding `256` experts penuh.
