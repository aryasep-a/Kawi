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

(belum ada keputusan lain — a3 menunggu hasil)
