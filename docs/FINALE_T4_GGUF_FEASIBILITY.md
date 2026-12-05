# Kuon 1.1 Finale di GPU gratis (uji kelayakan)

```json
{
  "tanggal": "5 Desember 2026",
  "gpu": "Tesla T4 + Tesla T4",
  "kuantisasi": "UD-IQ1_S",
  "ukuran_shard": "2 shard, ~19,8 GiB total",
  "lora_terpasang": false,
  "waktu_jawab_detik": 39.2,
  "jawaban_contoh": "Cuaca adalah kondisi atmosfer dalam jangka waktu singkat — seperti suhu, hujan, dan angin pada hari atau minggu tertentu di suatu tempat. Iklim, sebaliknya, adalah pola rata-rata cuaca dalam jangka waktu panjang (umumnya 30 tahun atau lebih) di suatu wilayah, sehingga mencerminkan kecenderungan umum, bukan kejadian sesaat.",
  "catatan": [
    "Model basis 35B MoE berhasil dimuat dan menjawab di Kaggle T4 x2 (gratis), kuantisasi IQ1_S.",
    "Ini BUKAN Kuon 1.1 Finale: adaptor LoRA Kuon belum terpasang (konverter GGUF belum mendukung qwen4exp).",
    "Uji MBPP pada run ini tidak menghasilkan baris (filter task_id), jadi belum ada skor kode.",
    "Kualitas IQ1_S tidak diukur terhadap FP8; jawaban contoh benar secara isi tetapi belum dinilai sistematis."
  ],
  "uji_colab_l4": {
    "gpu": "NVIDIA L4 22 GB (A100 diminta, Colab menolak)",
    "kuantisasi": "IQ1_S, satu GPU",
    "model_dimuat": true,
    "waktu_jawab_detik": 16.9,
    "lora_terpasang": false,
    "catatan": [
      "Colab L4 menjawab 16,9 detik vs Kaggle T4 x2 39 detik: satu GPU lebih efisien.",
      "Uji MBPP mengembalikan 0 baris karena filter task_id memakai int() pada nilai non-numerik. Bug skrip, sudah diperbaiki; kualitas kode belum terukur."
    ]
  },
  "kesimpulan": "Jalur gratis menjalankan model basis 35B terbukti bekerja di Kaggle T4 x2 dan Colab L4. Finale dengan LoRA belum bisa, karena convert_lora_to_gguf.py belum mendukung arsitektur qwen4exp. Kualitas IQ1_S belum diukur terhadap FP8."
}
```
