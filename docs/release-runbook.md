# Runbook rilis kawi-100m

Prasyarat teknis rilis telah disiapkan sebelum training. Dokumen ini mencatat status run
terakhir yang tersedia dan langkah dari training selesai sampai publik. Jangan lewati
langkah verifikasi.

## Status proyek (snapshot laporan terakhir: 2026-12-14, sesi 4)

- [x] `configs/kawi-100m.yaml` FINAL — resep terukur: a3 mix (tech 25%) + FIM 0.5 +
      seq 1024 + tanpa annealing; gate code = informasi (±5 poin), gate utama bpb per sumber
- [x] Data shard lengkap di `KawiLM/kawi-corpus` (py/code FIM 0.5, id/en/git/tech) — tidak perlu prepare baru
- [x] Repo checkpoint `KawiLM/kawi-100m-ckpt` dibuat **private** (dibuat ulang setelah pembersihan audit2)
- [x] Workflow rilis `.github/workflows/release.yml` siap (gate eval → ekspor HF → GGUF → unggah),
      secret `HF_TOKEN` + `KAGGLE_API_TOKEN`/`KAGGLE_USERNAME` terpasang
- [x] Generator model card: `scripts/model_card.py` (membangun card dari eval.json — angka tidak diketik manual)
- [x] Workflow pretrain default `CONFIG = configs/kawi-100m.yaml`
- [x] Temuan review eksternal (eval-code harness, PII scrub, val_mix, SFT best.pt) dibereskan
- [x] Dokumentasi kegagalan & metodologi lengkap (f2-ablation.md, /about "Failures, kept")
- [x] SFT converter v3 tersedia untuk enam sumber; lint Ruff bersih pada commit 13 Desember
- [~] Pretraining 100M: laporan sesi 4 terakhir 8.406 / 10.000 langkah (84,06%), sekitar 4,41B / 5,24B token; validation loss 2.3231 (best so far)
- [ ] Finalisasi pretraining dan verifikasi artifact final belum dikonfirmasi
- [ ] Dataset SFT final, fine-tuning, dan evaluasi Instruct belum terverifikasi

Catatan sesi 4 (14 Desember): sesi berjalan 650,9 menit dan berhenti karena time_budget setelah kuota GPU mingguan Kaggle habis, bukan error. Kecepatan sesi 4 sekitar 28,3k tok/s; total GPU kumulatif sekitar 43 jam. Tersisa 1.594 langkah (~9,3 jam GPU), direncanakan setelah reset kuota Sabtu, 20 Desember. Checkpoint tercatat `ckpt.pt` (1,2 GB) dan `best.pt` (249 MB) di repo privat `KawiLM/kawi-100m-ckpt`, commit "sesi selesai: step 8406". Angka ini berasal dari laporan sesi, bukan status live; verifikasi `summary.json`, `eval.json`, dan `log.jsonl` sebelum dispatch atau rilis.

## Operasional training (sudah berjalan)

- Resep final: a3 mix (tech 25%), FIM 0.5, sequence length 1024, tanpa annealing.
- Target: 10.000 langkah / sekitar 5,24B token.
- Laporan terakhir (13 Desember): 6.321 langkah / 63,2%, sekitar 3,31B token.
- Auto-resume dan upload checkpoint berkala ditangani oleh kernel; jangan dispatch ulang
  atau mengubah config tanpa memeriksa state terbaru di repo checkpoint privat.
- Untuk status aktual, baca `log.jsonl`, `summary.json`, dan `eval.json` di
  `KawiLM/kawi-100m-ckpt`. Laporan ini bukan telemetry live.

## Saat batch berjalan

- Jangan gunakan estimasi throughput 20M sebagai hasil ukur 100M. Re-estimasi waktu
  penyelesaian hanya dari throughput aktual pada `log.jsonl` 100M.
- Per sesi: pantau `log.jsonl` di `KawiLM/kawi-100m-ckpt` (step, loss, tok_s, gnorm).
- Guard yang sudah terpasang otomatis: resume fingerprint (tokenizer+config hash), NaN stop
  (checkpoint tidak ditimpa saat NaN), checkpoint atomik, upload berkala.
- Kalau OOM di backward (log: "CUDA out of memory" di kedua rank, mati < 3 menit): potong
  `micro_batch` 8 → 4 dan naikkan `grad_accum` 32 → 64 (token/step tetap 524.288) — commit,
  push, re-dispatch. JANGAN turunkan max_seq_len atau max_steps.

## Setelah batch selesai (10.000 step)

1. **Verifikasi artifact** di `KawiLM/kawi-100m-ckpt`: `summary.json` (step 10000,
   stop=max_steps), `eval.json` (bpb per sumber + humaneval/mbpp/mmlu), `log.jsonl` lengkap.
2. **Bandingkan vs baseline 20M** (a0/a3) — jurnal angka di f2-ablation.md; catat gain per
   sumber. Ekspektasi: bpb overall turun jauh dari 20M; kalau tidak, STOP dan analisis
   sebelum lanjut.
3. **Gate rilis** (dievaluasi otomatis oleh workflow release, tapi baca manual juga):
   - bpb per sumber: tidak boleh lebih buruk dari proyeksi — keputusan dari `eval.json`.
   - humaneval/mbpp: informasi (±5 poin absolut antar rilis — bukan gate keras, review #4).
4. **SFT (Instruct)**: jalankan `configs/kawi-100m-sft.yaml` (cek isinya masih konsisten
   dulu) — base model saja bisa dirilis duluan tanpa menunggu SFT.
5. **Rilis**: GitHub → Actions → **release** → Run workflow → **version = lanjutan dari
   line repo (v0.3.2.dev0). SKEMA FINAL (revisi kedua): Base 100M = `0.5.0`, Instruct +
   eval gate pola sekarang = `1.0.0`, racikan baru (WAJIB ukuran noise seed dulu) =
   `1.5.0`. Era 100M selesai di v1.5 → repo baru `Kawi2` (300/500M, corpus/racikan/token
   semua baru, versi restart). JANGAN restart ke 0.1.0.**, stage `base`. Workflow: unduh ckpt → jalankan gate → ekspor HF + GGUF → unggah ke
   `KawiLM/kawi-100m` + generate model card dari eval.json. `force` TIDAK dipakai.
6. **Setelah rilis sukses**:
   - Review model card di `KawiLM/kawi-100m` (angka dari eval.json; license Apache-2.0;
     blok ATTRIBUTION data harus ada — sama seperti card a0).
   - Set visibility repo publik bila masih private.
   - Post di README repo kawi + site (`kawi.astro` tabel + "Current focus" + FACTS chat.js)
     — sinkron semua angka, deploy vercel, verifikasi desktop 1440 + mobile 390.
   - Tag git: `git tag v0.5.0 && git push origin v0.5.0` (Base; sesuaikan version yang diisi di workflow).
7. **Demo web (opsional)**: ekspor bobot numpy untuk demo aryaseptian.my.id dari ckpt 100m
   (pola sama dengan a0); 100M lebih berat — uji latensi cold-start sebelum mengganti demo.

## Catatan keamanan eval-code (temuan audit eksternal, 2026-12-07)

Kode yang dihasilkan model saat `eval-code` adalah **kode untrusted**. Harness
(`eval/code.py`) membatasi env, cwd, resource, dan memakai `python -I -B`, tetapi
**tidak** mengisolasi filesystem dan jaringan sepenuhnya. Di kernel Kaggle,
kredensial (`/kaggle/input/**/hf_token.txt`, env `HF_TOKEN`) berada di lingkungan
yang sama. Mitigasi berlapis:

1. **Diterapkan di `kaggle/pretrain/run.py`**: eval-code dijalankan dengan
   `env -u HF_TOKEN` — token tidak ada di env proses eval.
2. **Sisa risiko**: file token di `/kaggle/input` tetap terbaca. Mitigasi penuh:
   jalankan `eval-code` di **kernel/step terpisah tanpa dataset kawi-creds**.
   Untuk release gate ini bukan masalah — gate berjalan di GitHub Actions yang
   memang tidak memakai kredensial kernel Kaggle.
3. Jangan pernah menaruh secret lain (Kaggle token, GH PAT) di kernel yang sama
   dengan eval-code.

## Checklist kualitas publikasi (jangan dilewati)

- [ ] Model card: license apache-2.0, tabel training details, blok ATTRIBUTION lengkap
      (FineWeb-2/FineWeb-Edu ODC-By + CommonCrawl ToU, Wikipedia CC BY-SA caveat share-alike,
      Stack-Edu opt-out + near-copies terms), kontak = GitHub Issues
- [ ] Dataset card kawi-corpus tidak berubah (sudah bersih: tanpa email pribadi, ada
      "Data storage & removal")
- [ ] Semua angka di situs/repo/HF sinkron (satu sumber: eval.json)
- [ ] pytest hijau di commit rilis; CI main hijau
- [ ] Tidak ada PII baru (email pribadi) di card/log/tag apapun
- [ ] "Failures, kept" di /about ditambah entri F4 kalau ada kegagalan berarti selama batch
