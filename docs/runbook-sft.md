# Runbook SFT v1.0 — Kawi-100M Instruct

> Tujuan: menjalankan SFT tahap A+B sampai rilis Instruct dengan **interaksi manual minimal**
> dan **setiap gerbang terverifikasi**, mengikuti pola runbook rilis repo model yang matang
> (gate → train → eval → export → publish → docs). Semua angka diambil dari file proyek,
> bukan perkiraan.

## 0. Status fondasi (2026-12-19)

| Komponen | Status | Bukti |
|---|---|---|
| Dataset tahap A | ✅ siap | `KawiLM/kawi-sft-v1-assembled` (10.108 pasangan: 9.603 train + 505 val; 0 duplikat global, 0 kontaminasi golden — `stats.json`) |
| Dataset tahap B | ✅ siap | `KawiLM/kawi-sft-human` (1.231 pasangan human-only, `train.jsonl` + `validation.jsonl`) |
| Kernel Kaggle | ✅ siap | `kaggle/sft/run.py` — konversi → assemble → tahap A (2 epoch) → tahap B anneal (3 epoch) → sampel → upload |
| Workflow dispatch | ✅ siap | `.github/workflows/sft.yml` — guard secrets, pin commit `${GITHUB_SHA}`, poll status (fail on ERROR) |
| Base model | ✅ rilis | `KawiLM/kawi-100m` v0.5.0 (val 2.3052, bpb 0.8909) |
| Repo ckpt SFT | ✅ privat | `KawiLM/kawi-100m-sft-ckpt` (dibuat otomatis oleh kernel) |

Perbaikan audit 2026-12-19 yang membuat jalur ini aman: path Stage B diperbaiki (SFT-01),
workflow kini menunggu status Kaggle dan gagal saat ERROR (SFT-02), pin commit berfungsi
(SFT-05), guard secrets lengkap (SFT-06), tes regresi (SFT-07).

## 1. Pra-jalankan (checklist manual, ±5 menit)

- [ ] **Kuota GPU tersedia** (reset Sabtu 07:00 WIB; sisa cek di kaggle.com/settings).
      Run penuh tahap A+B dirancang muat dalam SATU sesi ≤650 menit (`max_minutes` config).
- [ ] **Secrets GitHub terisi**: `KAGGLE_USERNAME`, `KAGGLE_API_TOKEN`, `HF_TOKEN`
      (Settings → Secrets → Actions). Jika kosong, workflow akan skip dengan penjelasan.
- [ ] **`kernels.get` bisa baca status**: dispatch pertama akan menampilkan WARNING di
      ringkasan jika permission ditolak. Jika muncul, perbaiki secrets dulu (lihat §5).
- [ ] **Tidak ada dispatch berulang**: cukup SATU dispatch. Job GitHub menunggu hingga
      ~5 jam; run SFT bisa lebih lama — status lanjutan dipantau di Kaggle/HF (§3).

## 2. Jalankan SFT (1 klik)

GitHub → repo `aryasep-a/Kawi` → Actions → **sft** → *Run workflow* → (kosongkan input
untuk default: config A `kawi-100m-sft-v1.yaml`, config B `kawi-100m-sft-v1-anneal.yaml`).

Yang terjadi otomatis:
1. Workflow memverifikasi secrets → menulis `HF_TOKEN` ke dataset privat `kawi-creds`
   (versi baru, token lama tergantikan di versi terbaru).
2. Push kernel `kawi-sft` versi baru (menendang antrean Kaggle).
3. Poll status tiap 5 menit. **Job GitHub akan FAIL kalau kernel ERROR** — hijau berarti
   berjalan selesai atau masih RUNNING di batas polling.

## 3. Pantau (tanpa interaksi sampai ada alarm)

| Sinyal | Sumber | Arti |
|---|---|---|
| Ringkasan job "status akhir" | Actions summary | COMPLETE / RUNNING / ERROR |
| Commit baru di `KawiLM/kawi-100m-sft-ckpt` | HF | Tahap A+B selesai + samples.txt terunggah |
| Log runtime kernel | kaggle.com/code/\<user\>/kawi-sft | Detail per-step (assemble stats, val loss per 10 step) |

Estimasi durasi lihat formula kernel: `steps = ceil(epochs × pairs / (micro_batch ×
grad_accum × n_gpu))` — config A: micro_batch 8, grad_accum 8; durasi aktual tercatat
di `summary.json` setelah selesai.

## 4. Setelah ckpt terunggah → rilis Instruct v1.0.0 (2 langkah manual)

1. **Rilis**: Actions → **release** → `version: 1.0.0`, `stage: instruct`.
   Workflow otomatis: gerbang eval (fail jika lebih buruk dari rilis sebelumnya, kecuali
   `force`) → ekspor HF float16 → GGUF (f16 + q8_0) → model card dari `scripts/model_card.py`
   → upload `KawiLM/kawi-100m-instruct` + tag `v1.0.0`.
2. **Dokumentasi**: README (badge status), `docs/PLAN.md` (versi sinkron), CHANGELOG
   (entry v1.0.0), situs portfolio (`src/content/projects.ts` — angka dari eval.json),
   DEVLOG kawi-notes.

## 5. Playbook kegagalan

| Gejala | Penyebab paling mungkin | Tindakan |
|---|---|---|
| Workflow skip "Secrets ... belum diisi" | secrets kosong | isi secrets, dispatch ulang |
| WARNING `kernels.get denied` | username/scope token Kaggle salah | cek `KAGGLE_USERNAME` = pemilik kernel; scope token KGAT |
| Job FAIL "Kernel Kaggle ERROR" | lihat log Kaggle (OOM/quota/data) | baca log kernel; perbaiki; dispatch ulang |
| Kernel mati di tengah (quota/session) | sesi > kuota | **SFT belum punya resume** — dispatch ulang = mulai dari nol (dataset assemble ±20–30 mnt, training menyesuaikan) |
| `tahap B NaN` | instabilitas anneal | kernel otomatis menolak upload kandidat (guard ada di `run.py`) — turunkan `lr` config B, dispatch ulang |
| Upload HF gagal (rate limit) | 128 commit/jam | tunggu, dispatch ulang (dataset kecil, bukan bottleneck) |

## 6. Prinsip keamanan yang dipertahankan

- Dataset kawi-creds **private**; token tidak pernah masuk log.
- Setiap commit workflow pinned by SHA.
- Rilis selalu lewat gerbang eval; `force` hanya untuk kondisi luar biasa.
- Semua metrik di model card digenerate dari `eval.json`, tidak diketik manual.
