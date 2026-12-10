# EXP-03 — Audit Panjang Token NLLB

## Tujuan
Menganalisis distribusi panjang token chunk MedQuAD
menggunakan tokenizer NLLB-200 Distilled 600M.

## Konfigurasi
- Dataset: MedQuAD
- Chunking retrieval: 256 token E5
- Overlap: 64 token
- Tokenizer penerjemahan: facebook/nllb-200-distilled-600M
- Bahasa sumber: Inggris

## Hasil
- Total chunk: 31042
- Minimum token: 4
- Maksimum token: 288
- Rata-rata token: 190.1
- Chunk >128 token: 23487
- Chunk >192 token: 18229
- Chunk >256 token: 1753
- Chunk >384 token: 0
- Chunk >512 token: 0

## Temuan
Seluruh chunk memiliki panjang kurang dari 512 token
menurut tokenizer NLLB.

Sebanyak 1753 chunk melampaui 256 token NLLB,
meskipun dibentuk menggunakan batas 256 token E5.

Perbedaan ini menunjukkan bahwa panjang token
bergantung pada tokenizer yang digunakan.

## Keputusan
Konfigurasi chunking retrieval 256/64 dipertahankan.

Segmentasi penerjemahan akan diuji secara terpisah
menggunakan pilot terkontrol sebelum penerjemahan massal.

## Status
EXP-03 SELESAI.
EXP-04 MENUNGGU PELAKSANAAN.