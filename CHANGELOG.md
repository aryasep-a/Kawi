# Changelog

## [v0.5.0] - 2026-12-19 — Kawi-100M Base RELEASE

### Pretraining & rilis (2026-12-19)
- **v0.5.0-Base DIRILIS**: pretraining 100M tuntas 10.000/10.000 langkah (5,24B token),
  val 2.3052, bpb 0.8909 (ppl 10,35).
- bpb per sumber: code 0,598 | py 0,624 | git 0,757 | tech 1,016 | id 1,020 | en 1,129.
- Gate v0.5.0 lolos; eval.json lengkap; sampel generation koheren untuk base model;
  HumanEval pass@1 0.0 + MBPP 0,39% + MMLU-eng 26,2% dicatat jujur di model card.
- Rilis: HF `KawiLM/kawi-100m` (publik, Apache-2.0, safetensors + best.pt + eval), tag git v0.5.0.

### SFT v1.0 pondasi (2026-12-19)
- Converter v3 diperbaiki (OASST1 root-chain 1.515 -> 2.478; TyDiQA 12 shard;
  IDK-MRC human-only dari GitHub resmi) + `assemble_sft_v1.py`: 10.108 pasangan
  (train 9.603 + val 505), 0 duplikat global, 0 kontaminasi golden.
- Kaggle kernel `kawi-sft` + workflow `sft.yml` (dispatch manual, tanpa cron):
  konversi -> assemble -> tahap A (2 epoch) -> tahap B anneal human-only (3 epoch)
  -> sampel -> upload HF `KawiLM/kawi-100m-sft-ckpt` (privat).

### Audit fixes (2026-12-19)
- FIX SFT-01: kernel SFT menimpa `sft_path` Stage B ke dataset human yang diunduh
  (`/tmp/sft/assets/human/train.jsonl`) — sebelumnya config B menunjuk path yang
  tidak ada dan Stage B pasti FileNotFoundError.
- FIX SFT-02: workflow SFT kini mem-poll status kernel Kaggle (max ~5 jam) dan
  FAIL jika kernel ERROR — green check tidak lagi berarti "push berhasil saja".
- FIX SFT-03: status pre-push tidak menelan error diam-diam; permission
  `kernels.get` denied kini memunculkan warning eksplisit di ringkasan.
- FIX SFT-05: substitusi sed REF/CONFIG_A/CONFIG_B diperbaiki (backslash `\$`
  sebelum anchor membuat substitusi tidak pernah terjadi) — kernel kini clone
  commit pemicu `${GITHUB_SHA}`, bukan main.
- FIX SFT-06: semua step setelah guard secrets dikondisikan `ok == 'true'`.
- FIX SFT-07: `tests/test_sft_regression.py` (8 tes) menutup path Stage B,
  substitusi workflow, guard secrets, polling, dan pinning commit.
- HF: model card dikoreksi (klaim "memahami instruksi" -> "base, belum di-tune";
  baris GGUF dihapus karena artifact tidak ada); dataset card ditambahkan untuk
  `KawiLM/kawi-sft-human` dan `KawiLM/kawi-sft-v1-assembled`.
- Catatan storage: `KawiLM/kawi-100m-ckpt` memakai ~59,2 GB (47 commit, revisi
  historis). Review retensi sebelum upload ckpt SFT.

## [Unreleased] - 0.3.2.dev0

### Dokumentasi (2026-12-14)
- Sinkronisasi status pretraining ke laporan sesi 4: 8.406/10.000 langkah (84,06%),
  4,41B/5,24B token, validation loss 2.3231 (terbaik sejauh ini).
- Catat sesi berhenti karena time budget setelah kuota GPU mingguan Kaggle habis, bukan error;
  tersisa 1.594 langkah (~9,3 jam GPU), target sesi berikutnya setelah reset 20 Desember.
- Tegaskan semua metrik adalah snapshot laporan bertanggal, bukan telemetry live; gate rilis
  tetap memakai `eval.json` pasca-training.


### Dokumentasi (2026-12-13)
- Sinkronisasi README, roadmap, arsitektur, runbook rilis, setup, dan rencana induk
  dengan status pretraining 100M terakhir yang dilaporkan (6.321/10.000 langkah).
- Perbarui resep aktif ke tech 25%, FIM 0.5, sequence length 1024, tanpa annealing.
- Dokumentasikan converter SFT v3 sebagai implementasi yang tersedia, terpisah dari
  dataset final yang telah lolos preprocessing, fine-tuning, dan evaluasi yang belum
  terverifikasi.
- Angka training dicatat sebagai snapshot bertanggal, bukan telemetry live.

### Diubah (rebranding filosofis)
- **Arti nama Kawi dirumuskan ulang**, universal: dari *kavi* (Sanskerta) — penyair,
  perumus, orang yang menguasai bahasa sedalam-dalamnya. Kawi = model yang belajar menjadi
  *kavi* untuk bahasa rekayasa. Tiga keyakinan: bahasa adalah teknologi tertua; ditulis dari
  nol (tanpa distilasi); ukur, jangan menebak. Nama tidak terikat bangsa/suku/negara.
- Logo (mark "Ka") tidak berubah bentuk — narasinya diperjelas: huruf pertama dari sebuah
  bahasa yang ditulis sendiri dari nol (bukan klaim kebudayaan).
- Dokumen: `docs/brand/BRAND.md` §1b baru + §1/§3 diperbarui, `docs/PLAN.md` tabel identitas.

### Diperbaiki (audit Desember 2026)
- **train.py**: eval final + update `best.pt` kini juga berjalan saat training selesai
  normal di `max_steps` (sebelumnya val_loss final tidak pernah dihitung dan `best.pt`
  bisa stale); `dist.barrier()` setelah eval agar rank DDP lain tidak berjalan terlalu
  jauh saat rank 0 mengevaluasi.
- **export.py**: id EOS akhir kini memakai konstanta `END` + assertion — sebelumnya
  `SPECIAL_TOKENS.index("<|end|>")` yang diam-diam salah bila urutan token berubah.
- **shards.py**: `meta_<part>.json` kini mencatat **fertility per bahasa/jenis dokumen**
  (`tokens`, `bytes`, `docs`, `tokens_per_byte`) — memenuhi checklist F1; fertility per
  sumber terlihat dari meta tiap part.
- **docs**: roadmap diperbarui (ToU StarCoderData accepted Desember 2026, referensi
  `docs/_deferred/` dihapus), `docs/experiments/` dibuat sebagai tempat hasil ablasi F2.

### Dirilis
- **KawiLM/kawi-tiny publik** (model repo, MIT): checkpoint validasi pipeline 2.15M params
  (60 langkah, 2×T4 DDP, 3.3 menit) — val_loss 7.90, bpb 3.21 (id 2.85), card jujur +
  eval.json/summary.json/log.jsonl. Ini artefak publik pertama project.
- **KawiLM/kawi-corpus kini publik** (11.73B token train+val, 12.09M dokumen, 44.45 GB teks,
  12 part, ODC-By 1.0) + dataset card dengan statistik per-part nyata dari meta_*.json.
- **KawiLM/kawi-tokenizer publik** (BPE 32k) + tokenizer card; link di tokenizer-lab
  README/index/app.js diarahkan ke artefak yang benar.

### Diubah
- **Rebranding lengkap: Lauca → Kawi.** Paket `lauca` → `kawi` (`src/kawi/`), CLI `lauca` →
  `kawi`, class `LaucaConfig`/`KawiConfig` dsb., config `lauca-*.yaml` → `kawi-*.yaml`,
  handle HF `KawiLM/kawi-corpus` / `kawi-100m-ckpt`, repo GitHub `KawiLM/kawi`,
  env var `LAUCA_*` → `KAWI_*`. Riwayat commit dan tag lama dipertahankan;
  repositori asal tetap ada di `aryasep-a/Lauca`.

## [0.3.1] - 2026-12-02

### Diperbaiki
- `lauca eval-code`: batas memori/CPU proses anak kini diset oleh launcher `exec` di
  proses anak, bukan `preexec_fn` — yang tidak aman dipanggil dari `ThreadPoolExecutor`
  (risiko deadlock acak saat HumanEval/MBPP penuh).
- `generate()`: validasi input eksplisit (bentuk `idx`, panjang prompt vs konteks).
- Checkpoint `best.pt` kini disimpan fp16 (hemat ~50% disk di Kaggle); `ckpt.pt` tetap
  fp32 supaya resume training identik bit-per-bit.
- Eval final kini tetap dijalankan saat training berhenti karena batas waktu/NaN,
  sehingga val loss sesi terakhir tidak hilang dari `summary.json`.
- Dependensi diberi batas versi atas (`torch<3`, `tokenizers<1`, dst.) supaya CI dan
  sesi Kaggle tidak tiba-tiba berubah numerik.

### Ditambahkan
- Test dekontaminasi: dokumen latih yang menyalin 13-gram benchmark harus ditolak
  `iter_clean_docs` dan terhitung di `stats["kontaminasi"]`.

### Diubah
- Arah Lauca: **General-Purpose Engineering Intelligence Model** untuk software engineering,
  programming, dan computer engineering (10 kemampuan, 12 bidang), dibangun dari nol.
  Bahasa manusia Indonesia + Inggris, Python + 12 bahasa pemrograman. Versi model bahasa
  Indonesia murni ada di commit `ed5f2cf`.
- Tokenizer: 24 token spesial (chat, FIM, `<|repo_name|>`, `<|file_sep|>`, `<|think|>`,
  `<|tool_call|>`, cadangan); dilatih dari sampel 45% kode / 10% tanya-jawab teknik / 17% Inggris / 28% Indonesia.
- Normalisasi teks punya mode kode yang mempertahankan indentasi.
- Lauca-100M: konteks 2048, batch 4 x 32 akumulasi x 2 GPU; campuran data `mix` per sumber.
- Golden set ditulis ulang: 48 prompt engineering dwibahasa, 25 kategori, field `domain` untuk 12 bidang.
- Campuran data: `py` 0,18, `code` 0,20, `git` 0,07, `tech` 0,15, `en` 0,25, `id` 0,15.
- Repo HF baru: `aryasep-a/lauca-corpus`, `aryasep-a/lauca-100m-v2-ckpt`,
  `aryasep-a/lauca-100m-instruct-v2-ckpt`.

### Ditambahkan
- `lauca.scratch`: autograd NumPy + transformer mini + Adam manual, diuji identik dengan PyTorch.
- `lauca.data.code`: filter kualitas kode, metadata repo, FIM (PSM/SPM), dekontaminasi 13-gram.
- `lauca.data.sources`: katalog bagian korpus (`py`, `code`, `git`, `en`, `id`).
- `TokenLoader` dengan sampling berbobot per sumber.
- `lauca eval-code`: HumanEval/MBPP pass@k dengan eksekusi di sandbox; gerbang rilis pass@1.
- `lauca generate --suffix` (fill-in-the-middle); bpb per sumber di `lauca eval`.
- Format SFT dengan field `reasoning`; spec format `code` dan `code:python`.
- Config ablasi `lauca-20m`.
- Sumber `tech-p00`/`tech-p01`: 36 situs teknik Stack Exchange + Stack Overflow dari Common Pile
  (CC BY-SA), dengan mode pembersihan `mixed` (teks + kode).
- `lauca eval-mc`: MMLU bidang teknik (cloze, acc/acc_norm per subjek); dekontaminasi MMLU.
- `docs/agent.md`: jalur Lauca Agent (F8). `docs/brand/`: identitas, logo, warna, tipografi, fotografi.
- Dokumen: `PLAN.md` (identitas, visi, misi, prinsip, strategi), roadmap F0-F7,
  `evaluation.md`, `foundations.md`.

## 0.2.0.dev0

### Diubah
- Lauca sekarang **model murni yang dilatih dari nol**, bukan produk/asisten hasil fine-tune.
  Versi sebelumnya (fine-tune Qwen3 + gateway VPS + siklus feedback) disimpan di tag
  `lauca-finetune-v0`.

### Ditambahkan
- Arsitektur Lauca (PyTorch): decoder-only gaya Llama dengan RMSNorm, RoPE, SwiGLU, GQA,
  embedding di-tie, generate dengan KV cache. Config `lauca-100m` = 100.092.672 parameter.
- Tokenizer BPE byte-level sendiri dengan token chat tetap sejak pretraining.
- Pipeline data: pembersihan, PII, langid, dedup exact, shard uint16 + loader memmap, pemrosesan bertahap per bagian.
- Loop training: fp16 + GradScaler, DDP torchrun, akumulasi gradien, cosine LR, resume penuh,
  batas waktu sesi, mode SFT dengan loss hanya pada jawaban asisten.
- Evaluasi bits-per-byte, golden set lokal, gerbang rilis berbasis bpb.
- Ekspor ke `LlamaForCausalLM` (diuji identik dengan transformers) dan konversi GGUF.
- Kernel Kaggle `prepare` (CPU) dan `pretrain` (2x T4) + workflow `prepare-data`, `pretrain`, `release`.

### Dihapus
- Gateway FastAPI, docker-compose VPS, penyimpanan feedback, workflow `train`/`promote`, config Qwen3.

## 0.1.0.dev0 (tag `lauca-finetune-v0`)

### Diubah
- Repo direkonstruksi mengikuti "Paket Perencanaan Lauca". Toolkit NumPy lama dipindah ke tag
  `legacy-laucaa-v0.2.2` (commit hijau terakhir) dan branch `legacy/laucaa`.

### Ditambahkan
- Paket `lauca`: pembersihan data, deteksi bahasa ringan, dedup, cek kontaminasi golden set.
- Evaluasi otomatis (bahasa, format, keselamatan), runner OpenAI-compatible, gerbang promosi.
- Penyimpanan feedback SQLite + ekspor SFT/DPO.
- Gateway FastAPI + UI chat dengan tombol feedback, docker-compose VPS dengan Cloudflare Tunnel.
- Kernel Kaggle (SFT QLoRA via Unsloth → eval → GGUF → HF) dan workflow `train` / `promote`.
- Golden set awal (20 prompt), rubrik, 8 contoh seed.
