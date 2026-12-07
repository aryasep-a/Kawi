# F2 — Kawi-20M ablation

Log eksperimen F2. Satu file per run; keputusan resep 100M ditulis di bagian
**Keputusan** paling bawah dan hanya boleh diambil dari angka bpb per sumber.

## Setup bersama

- Model: 20M (dim 384, 6 layer, vocab 32k, seq 1024) — `configs/kawi-20m.yaml`.
- 3.000 step ≈ 0,8 miliar token, satu sesi Kaggle 2xT4 (~4–6 jam).
- Data: `KawiLM/kawi-corpus` (12 part, 11,67 miliar token — F1 selesai).
- Eval: bpb per sumber tiap 250 step; gate F2 = final recipe dipilih dari bpb.
- Urutan run: **a0 → a1 → a2 → a3** (satu sesi Kaggle per run, jangan paralel).

## Run

| ID | Perubahan | mix (py/code/git/tech/en/id) | Status | bpb per sumber |
|---|---|---|---|---|
| a0 | baseline (default mix) | 0.18/0.20/0.07/0.15/0.25/0.15 | ✅ selesai (2026-12-06, Kaggle) | val_loss 2.9755 · bpb 1.1283 · id 1.2767 en 1.3478 code 0.8238 git 1.0064 tech ~1.33 |
| a1 | id 10% (en naik ke 30%) | 0.18/0.20/0.07/0.15/0.30/0.10 | ✅ selesai (2026-12-06, Kaggle) | val_loss 2.9623 (best) · bpb 1.1320 · id 1.3092 en 1.3324 code 0.8234 git 1.0050 py 0.8356 tech 1.3168 |
| a2 | id 25% | 0.18/0.20/0.07/0.15/0.15/0.25 | ✅ selesai (2026-12-06, Colab T4) | val_loss 3.0746 · bpb 1.1618 · id 1.2744 en 1.4278 py 0.8654 git 1.0420 tech 1.3608 |
| a3 | tech 25% | 0.18/0.20/0.07/0.25/0.15/0.15 | ✅ selesai (2026-12-07, Kaggle) | val_loss 2.8965 (best) · bpb 1.1043 · id 1.2519 en 1.3631 code 0.7926 git 0.9737 py 0.8090 tech 1.2491 |
| a4 | seq 2048 (sisa sama a0) | 0.18/0.20/0.07/0.15/0.25/0.15 | ❌ ditolak (2026-12-07, Kaggle, 157.4 min) | val_loss 3.0402 · bpb 1.1530 · id 1.3174 en 1.3852 code 0.8342 git 0.9996 py 0.8517 tech 1.3568 · tok_s 84.5k |
| a5 | FIM 0 (kontrol FIM) | pynf/codenf (fim 0.0, meta 0.5) | ✅ selesai (2026-12-07, Kaggle) | val_loss 2.9884 · pynf 0.8493 codenf 0.8068 en 1.3484 git 1.0065 |
| a6 | annealing data-mix en70/py30 | a0 + anneal_frac 0.1 | ❌ ditolak (2026-12-07) | final 3.0227 > a0 2.9755 (best 2.9984); semua bpb memburuk (py 0.8389, id 1.2921) |

## Kegagalan yang dicatat (failures, kept)

- **a4-seq2048 run pertama — CUDA OOM (2026-12-07, Kaggle v22, mati di 153.7s, 0 byte output).**
  Config awal micro_batch 16 × seq 2048 per GPU melebihi T4 15 GB: saat `backward()` PyTorch
  butuh alokasi 3.91 GiB tambahan padahal sisa cuma 350 MiB (kedua rank OOM, NCCL abort).
  Di seq 1024 (a0–a6 lain) konfigurasi serupa aman — kegagalan ini murni konsekuensi
  memori-aktivasi yang tumbuh linear dengan seq_len. **Fix (0b6cdf8): micro_batch 16 → 8,
  grad_accum 8 → 16** — token/step tetap 524.288 (8×2048×16×2), jadi total budget ~0.79B dan
  hasil tetap comparable dengan a0. Pelajaran: saat menaikkan seq_len di T4, potong
  micro_batch (bukan grad_accum) — grad_accum gratis, aktivasi tidak.

## Eksperimen lanjutan (butuh kerja tambahan, jadwal setelah a0–a3)

- **FIM 0 vs 0.5** (a5-fim0, 2026-12-07): varian `pynf-p00`/`codenf-p00` (fim_rate 0,
  sumber & meta_rate sama dengan py-p00/code-p00) ditambahkan ke katalog; dispatch:
  2 sesi prepare-data (part `pynf-p00`, `codenf-p00`) lalu pretrain config
  `configs/ablation/kawi-20m-a5-fim0.yaml`. Gate: bpb `pynf` L2R vs a0 py 0.8090 —
  jika FIM 0.5 memburukkan L2R, FIM dipindah ke fase SFT untuk kawi-100m.
  Catatan: bpb pynf dibandingkan lintas run dengan set val berbeda (fim0 vs fim0.5) —
  beda distribusi dokumen ikut masuk angka, jadi interpretasi perlu hati-hati.
- **Annealing 10% akhir — GATE GAGAL** (a6-anneal, 2026-12-07): hasil step 3000:
  val_loss akhir 3.0227 / best 2.9984 — DUA-DUANYA lebih buruk dari a0 2.9755. Setelah
  loader pindah ke anneal_mix (en 70% + py 30%) di step 2700, val loss malah naik: model
  ke-overfit ke en/py dan kehilangan id/code/git/tech. Semua bpb per sumber memburuk
  (py 0.8389 vs 0.8238; id 1.2921 vs 1.2767). Versi asli: dukungan `anneal_frac`/`anneal_mix`
  di `train.py` sudah ada (6 test). Config `kawi-20m-a6-anneal.yaml` siap (anneal_mix
  en 70% + py 30%, step 2700+). Gate: val_loss akhir < a0 2.9755 — TIDAK lolos.
  Kesimpulan: annealing data-mix seperti ini DITOLAK untuk kawi-100m. Jika mau dicoba
  lagi di masa depan, kandidat: anneal_mix yang tetap mempertahankan semua sumber
  (bukan hanya en+py) atau annealing hanya LR tanpa ganti data.
- **Vocab size**: tertunda; tokenizer 32k sudah rilis, ganti ukuran = ganti tokenizer.

## Keputusan

**Kurva data-mix id (dari a0/a1/a2, 2026-12-06):**

- id share 10% → 15% → 25% menghasilkan id bpb 1.3092 → 1.2767 → 1.2744:
  gain dari 15% → 25% hanya **−0.002**, sementara en bpb bayar +0.081 (1.3478 → 1.4278)
  dan overall val_loss memburuk jauh (2.9755 → 3.0746).
- **Keputusan sementara: pertahankan mix default (id 15%) untuk kawi-100m.** Oversampling id
  di atas 15% tidak efisien — trade-off satu-sided. Dual tokenizer / vocab tambahan
  adalah jalur lain untuk meningkatkan id tanpa mengorbankan en (jadwal setelah F2).

**Kurva data-mix tech (dari a3, 2026-12-07):**

- tech share 15% → 25% (a3): val_loss **2.8965 — terbaik dari semua run**, overall bpb
  1.1043 (terbaik). id bpb malah membaik (1.2519, terbaik), code 0.7926 dan git 0.9737
  juga terbaik; tech turun 0.08 (1.33 → 1.2491). Satu-satunya biaya: en bpb +0.015
  (1.3478 → 1.3631) — jauh lebih murah daripada trade-off a2 (+0.081).
- **Keputusan final data-mix kawi-100m DITUNDA ke F3** (2026-12-07): hasil a3 menunjukkan
  tech 25% menang di hampir semua sumber, tapi tech serumpun dengan code/git/py sehingga
  ada kemungkinan overlap/transfer — perlu FIM gate + annealing experiment di F3 sebelum
  mix final dikunci. Kandidat: a3 (tech 25%) vs default (tech 15%).

(belum ada keputusan lain — a5/a6 sudah selesai; a4 berjalan)

## Catatan metodologi (review eksternal, 2026-12-07)

- **val_loss agregat a0–a6 TIDAK apple-to-apple**: val_loader lama memakai mix run
  masing-masing, jadi naiknya porsi sumber ber-loss rendah menurunkan agregat secara
  mekanis. Keputusan ablation SAH dari **bpb per sumber** (`eval.json`), bukan val_loss
  agregat. Fix: `val_mix` di TrainConfig — config ablation baru (a4 dst.) menghitung
  val_loss pada mix baseline a0. Angka val_loss lama dibiarkan apa adanya (dicatat,
  tidak dipakai untuk keputusan lintas-mix).
- **n=1 per perlakuan, tanpa repetisi seed**: selisih bpb kecil (±0.01–0.02, mis.
  id 1.2767 → 1.2744) berada di dalam kemungkinan noise run — jangan dijadikan dasar
  keputusan tanpa pengukuran noise.
- **Korpus 11,67 miliar token** di dokumen lama = train split saja; angka final
  publik **11,73 miliar** = train+val (11,729,405,914).
