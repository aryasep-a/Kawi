# Rencana Induk Kawi

Dokumen ini adalah sumber kebenaran untuk arah Kawi: identitas, visi, misi, prinsip, cakupan
kemampuan, strategi teknis, dan cara mengukur kemajuan. Tahapan per fase ada di
[roadmap.md](roadmap.md), jalur menuju agent di [agent.md](agent.md), identitas visual di
[brand/BRAND.md](brand/BRAND.md).

## 1. Identitas

| | |
|---|---|
| Nama | **Kawi** (dari *kavi*, Sanskerta: penyair, perumus — orang yang menguasai bahasa sedalam-dalamnya; filosofi lengkap di [brand/BRAND.md §1b](brand/BRAND.md)) |
| Kategori | General-Purpose Engineering Intelligence Model |
| Jenis | Artificial Intelligence Model: model bahasa decoder-only (transformer) yang dilatih dari nol |
| Spesialisasi | Software Engineering, Programming, dan Computer Engineering |
| Bahasa manusia | Indonesia dan Inggris |
| Bahasa pemrograman | Python (fokus utama), JavaScript, TypeScript, Java, C, C++, C#, Go, Rust, PHP, Kotlin, Shell, SQL; kemudian Verilog/VHDL, HCL, YAML |
| Keluarga model | **Kawi Base** (pretraining), **Kawi Instruct** (instruksi), **Kawi Agent** (model + kemampuan alat) |
| Pengembang | aryasep-a |
| Lisensi | Kode: MIT. Bobot model: Apache-2.0 |
| Status | v0.3.2.dev0 — F1 selesai; corpus HF berisi 11.671.849.461 token train pada 12 part. F2 selesai; resep F3 terkunci: tech 25%, FIM 0.5, seq 1024, tanpa annealing. F3 pretraining 100M sedang berjalan: laporan sesi 4 (2026-12-14) menunjukkan 8.406/10.000 langkah (84,06%), sekitar 4,41B/5,24B token; validation loss 2.3231 (terbaik sejauh ini). Sesi berhenti karena time budget setelah kuota GPU mingguan Kaggle habis, bukan error; tersisa 1.594 langkah (~9,3 jam GPU), direncanakan setelah reset kuota 2026-12-20. SFT converter v3 tersedia untuk enam sumber, tetapi dataset final, fine-tuning, dan evaluasi Instruct belum terverifikasi. **Skema rilis: v0.5.0 = 100M Base; v1.0.0 = Base + Instruct + eval gate; v1.5.0 = recipe baru yang diuji dengan ukuran noise seed. Era berikutnya (300/500M, corpus dan recipe baru) pindah ke repo `Kawi2`.** |
| Slogan | "From poet to machine." / "Dari penyair, jadi mesin." |

**Kawi adalah model, bukan produk.** Kawi bukan aplikasi chat, bukan kumpulan script atau
automasi, bukan wrapper API AI pihak ketiga, dan bukan fine-tune dari model orang lain. Semua
kemampuan Kawi harus berasal dari bobot yang dilatih di repo ini. Agent, plugin editor, atau
aplikasi yang memakai Kawi adalah lapisan di atasnya.

Karakter Kawi sebagai engineer:

- **Teliti**: membaca konteks dulu (kode, log, konfigurasi) sebelum menyimpulkan.
- **Berpikir sistem**: melihat hubungan antara kode, database, jaringan, server, cloud, dan hardware.
- **Berbasis bukti**: menyarankan cara memverifikasi (test, benchmark, log, profiling), bukan sekadar menebak.
- **Jujur**: menyebut asumsi dan ketidakpastian; tidak mengarang API atau angka.
- **Dwibahasa**: menjawab dalam bahasa pengguna; kode, nama fungsi, perintah, dan pesan error tetap apa adanya.
- **Bertanggung jawab**: menolak membantu tindakan yang merugikan (malware, akses tanpa izin), tetapi
  tetap membantu keamanan defensif, audit, dan hardening.

### Status fase (snapshot terakhir: 2026-12-13)

- **F0 Fondasi: selesai.** Autograd NumPy teruji identik dengan PyTorch; arsitektur dan
  pipeline fondasi tersedia. Temuan audit yang telah diperbaiki tercatat di changelog.
- **F1 Data & tokenizer: selesai.** Corpus tersedia di Hugging Face: 11.671.849.461
  token train pada 12 part; statistik terperinci ada di [data-card.md](data-card.md).
- **F2 Ablasi: selesai.** Recipe 100M dipilih dari eksperimen terukur: tech 25%, FIM 0.5,
  seq 1024, tanpa annealing.
- **F3 Pretraining 100M: berjalan.** Laporan 13 Desember: 6.321/10.000 langkah (63,2%),
  sekitar 3,31B token; validation loss 2.3745 dan aggregate perplexity 11.11 pada snapshot.
- **F4 SFT/Instruct: persiapan data berjalan.** Converter v3 tersedia untuk enam sumber.
  Jumlah pasangan final setelah konversi, deduplikasi, dan contamination check belum
  tercatat sebagai selesai; fine-tuning dan evaluasi belum terverifikasi.
- Angka training di atas adalah snapshot bertanggal, bukan status live dari checkpoint privat.

## 2. Visi

Membangun Kawi sebagai **General-Purpose Engineering Intelligence Model**: AI model independen
yang dibangun dari nol, terbuka, dan memiliki spesialisasi mendalam di berbagai disiplin software,
computing, dan technology engineering, yang mampu memahami, merancang, membangun, menguji,
mengaudit, mengoptimalkan, dan merawat sistem teknologi secara menyeluruh, dengan dukungan kelas
satu untuk engineer berbahasa Indonesia.

## 3. Misi

1. **Membangun setiap lapisan sendiri**: neural network dan backpropagation, arsitektur, tokenizer,
   rekayasa dataset, pretraining, instruction tuning, dan evaluasi.
2. **Satu model, banyak disiplin**: semua kemampuan engineering tumbuh di dalam satu model inti,
   bukan dipecah menjadi script atau aturan terpisah.
3. **Memahami lintas lapisan**: melatih Kawi pada data yang menghubungkan software, hardware,
   database, jaringan, server, cloud, dan infrastruktur.
4. **Mengukur, bukan menebak**: setiap perubahan dibuktikan dengan evaluasi yang bisa diulang
   (bits-per-byte per sumber, pass@k berbasis eksekusi, pengetahuan per bidang, golden set).
5. **Belajar dari kebenaran yang bisa diverifikasi**: eksekusi kode, query, perintah, dan simulasi
   dipakai sebagai sinyal belajar, supaya Kawi memperbaiki dirinya tanpa meminjam kecerdasan model lain.
6. **Bertahap dari fondasi**: kemampuan baru, termasuk agent, hanya ditambahkan setelah fondasi di
   bawahnya lolos gerbang evaluasi.
7. **Terbuka dan bisa direproduksi**: config, data card, log training, dan bobot dirilis publik.
8. **Melayani engineer Indonesia**: instruksi, penjelasan, dan benchmark berbahasa Indonesia.

## 4. Prinsip yang tidak bisa ditawar

1. **Tanpa fondasi pinjaman.** Tidak memakai bobot pretrained, tidak memanggil API AI pihak
   ketiga, tidak melakukan distilasi (melatih Kawi dari jawaban model lain). Data sintetis
   buatan GPT/Claude/Qwen/dll. termasuk distilasi, jadi tidak dipakai.
2. **Yang boleh dipakai sebagai data:** teks dan kode buatan manusia dengan lisensi jelas; data
   yang diturunkan dari *eksekusi program* (input/output hasil menjalankan kode); dan data yang
   dihasilkan **Kawi sendiri** lalu diverifikasi oleh unit test, interpreter, database, shell,
   atau simulator.
3. **Library matematika boleh, model tidak.** PyTorch dan `tokenizers` dipakai sebagai alat hitung
   (perkalian matriks di GPU, BPE cepat), setara kalkulator. Untuk membuktikan bahwa tidak ada
   "kotak hitam", `src/kawi/scratch/` berisi autograd NumPy yang ditulis dari nol dan diuji
   menghasilkan gradien identik dengan PyTorch (lihat [foundations.md](foundations.md)).
4. **Satu perubahan, satu eksperimen.** Ide baru diuji dulu di model ablasi 20M, baru dipakai di
   model yang lebih besar.
5. **Benchmark tidak boleh bocor.** Data latih didekontaminasi terhadap soal evaluasi.
6. **Jujur soal skala.** Target ditulis berdasarkan referensi publik, bukan harapan.
7. **Fondasi sebelum fitur.** Kemampuan agent tidak boleh mengorbankan kualitas model inti:
   setiap tahap agent wajib lolos gerbang yang sama (kode, pengetahuan, bahasa) dengan model sebelumnya.


## 5. Sepuluh kemampuan inti

Semua kemampuan di bawah adalah perilaku **satu model yang sama**. Yang berbeda hanya data yang
membentuknya dan cara mengukurnya.

| Kemampuan | Arti bagi Kawi | Dibentuk oleh | Diukur dengan | Fase |
|---|---|---|---|---|
| Coding | Memahami dan menghasilkan kode di banyak bahasa | Pretraining kode 45%, FIM | HumanEval, MBPP, MultiPL-E, bpb `py`/`code` | F3 |
| Debugging | Membaca error, menemukan akar masalah, memperbaiki | Commit (pesan + perubahan), issue, tanya-jawab teknik, SFT bug-fix | golden `debugging`, soal perbaikan bug berbasis test | F4-F5 |
| Building | Membangun aplikasi, sistem, dan platform utuh | Kode tingkat repo, `<\|file_sep\|>`, konteks panjang | CrossCodeEval, SWE-bench Lite, tugas agent | F6-F8 |
| Evaluating | Menilai kualitas, performa, efisiensi, ketepatan sistem | Code review, tanya-jawab performa, SFT evaluasi | golden `evaluasi`, `code_review` | F4 |
| Auditing | Audit kode, arsitektur, keamanan, konfigurasi | security/serverfault/codereview Stack Exchange, SFT audit | golden `audit_keamanan`, MMLU computer_security | F4-F5 |
| Testing | Merancang test dan membaca hasilnya | Kode test di korpus, SFT unit test, data eksekusi | golden `unit_test`, test buatan model yang lolos/menangkap bug | F4-F5 |
| Designing | Merancang arsitektur software, sistem, database, API, infrastruktur | softwareengineering/dba/networkengineering SE, SFT desain | golden `desain_sistem`, `desain_api`, `database` (rubrik) | F4-F6 |
| Optimizing | Meningkatkan performa, efisiensi, skalabilitas | Tanya-jawab performa, commit optimasi, data eksekusi (waktu jalan) | golden `optimasi`, benchmark kecepatan kode buatan sendiri | F5 |
| Analyzing | Menganalisis masalah teknis, kebutuhan, dan sistem | Semua sumber + format `<\|think\|>` | golden `analisis`, `penalaran`, CRUXEval | F4-F5 |
| Maintaining | Memahami dan mengembangkan sistem yang sudah berjalan | Commit, issue, refactor, kode tingkat repo | golden `maintenance`, `refactor`, SWE-bench | F4-F8 |

## 6. Cakupan pengetahuan: 12 bidang

Kedalaman tiap bidang tumbuh bersama ukuran model. Di 100M, fokusnya adalah kosakata, konsep
dasar, dan pola kode yang benar; penalaran desain yang dalam baru realistis di 300M-1B.

| # | Bidang | Sumber data utama (pretraining) | Evaluasi |
|---|---|---|---|
| 1 | Programming Languages & Software Development | StarCoderData 13 bahasa, python-edu, commit | HumanEval, MBPP, MultiPL-E |
| 2 | Algorithms, Data Structures, Computer Science | python-edu, cs/cstheory SE, FineWeb-Edu | MMLU college/high_school_computer_science, CRUXEval |
| 3 | Database Engineering & Data Management | SQL StarCoderData, dba SE, Stack Overflow | golden `database`; nanti soal SQL dieksekusi di SQLite |
| 4 | Backend, Frontend, Full-Stack | JS/TS/PHP/Java/Go, Stack Overflow, webmasters SE | MultiPL-E, golden `desain_api` |
| 5 | API, Networking, Distributed Systems | networkengineering SE, serverfault, Go/Java | golden `jaringan`, `analisis` |
| 6 | Cloud Computing & Cloud Infrastructure | devops SE, serverfault, Shell, konfigurasi di repo | golden `cloud` |
| 7 | Server Engineering, Linux, System Administration | unix, askubuntu, serverfault, superuser SE, Shell | golden `linux`; nanti perintah shell dieksekusi di sandbox |
| 8 | DevOps, CI/CD, Deployment | devops SE, Dockerfile/YAML di repo, commit | golden `devops` |
| 9 | Cybersecurity & Application Security | security, crypto, reverseengineering SE | MMLU computer_security, golden `audit_keamanan`, `keamanan` |
| 10 | Machine Learning, Deep Learning, AI | ai, datascience, stats SE, notebook Jupyter, FineWeb-Edu | MMLU machine_learning, golden `machine_learning` |
| 11 | Computer Architecture & Hardware Engineering | electronics, arduino, raspberrypi, retrocomputing, hardwarerecs SE, kode C | MMLU electrical_engineering, golden `arsitektur_komputer` |
| 12 | System Design & disiplin Computer Engineering lain | softwareengineering, engineering SE, FineWeb-Edu | golden `desain_sistem`, `evaluasi` (rubrik) |

Sumber tanya-jawab teknik adalah 36 situs Stack Exchange plus Stack Overflow dari
[Common Pile v0.1](https://arxiv.org/abs/2506.05209) (berlisensi CC BY-SA), dipilih per situs di
`src/kawi/data/sources.py` (`TECH_SITES`).

## 7. Pemahaman lintas bidang

Lintas bidang tidak muncul dari menumpuk 12 dataset terpisah. Strateginya:

1. **Data yang memang lintas lapisan.** Tanya-jawab serverfault/devops/dba biasanya memuat kode,
   konfigurasi, log, dan penjelasan jaringan dalam satu dokumen. Commit menghubungkan pesan
   manusia dengan perubahan kode. Notebook menghubungkan data, kode, dan penjelasan.
2. **Dilatih bersama sejak pretraining.** Semua bidang ada di satu campuran data, jadi representasi
   internal model berbagi konsep (misalnya "latency" di kode, jaringan, dan hardware).
3. **Instruksi yang memaksa berpikir sistem.** Golden set dan data SFT memuat soal yang melewati
   batas bidang: query lambat (kode + index + disk), timeout pembayaran (aplikasi + jaringan +
   database), array berurutan vs acak (kode + cache CPU).
4. **Diukur per bidang dan lintas bidang.** Golden set punya field `domain`; evaluasi pengetahuan
   dilaporkan per subjek. Nanti ditambah Kawi-EngBench-ID (lihat bagian 11).

## 8. Dari model ke agent

Target jangka panjang Kawi adalah **AI agent model**: model yang bisa menjalankan perintah
terminal, mengelola file, menjalankan test, dan berinteraksi dengan development tools untuk
menyelesaikan tugas multi-langkah. Prinsipnya:

- **Agent = model inti + kemampuan memakai alat yang dilatih ke dalam bobot.** Perencanaan,
  pemilihan alat, membaca hasil, dan memperbaiki langkah tetap keputusan model, bukan aturan.
- **Token sudah disiapkan sejak sekarang**: `<|tool_call|>`, `<|tool_result|>`, `<|think|>`.
- **Dimulai setelah fondasi kuat** (F8, setelah Kawi 300M lolos gerbang kode dan pengetahuan).
- **Trajektori agent dibuat oleh Kawi sendiri** di sandbox, lalu hanya yang lolos test dipakai
  untuk latihan, mengikuti pola lingkungan terverifikasi seperti
  [SWE-Gym](https://arxiv.org/abs/2412.21139). Trajektori dari model lain tidak dipakai.

Rincian format, lingkungan, data, dan evaluasi agent ada di [agent.md](agent.md).

## 9. Realita komputasi (anggaran Rp0)

Sumber komputasi: Kaggle 2x T4 gratis (~30 jam GPU/minggu), GitHub Actions untuk otomasi,
Hugging Face untuk menyimpan data, checkpoint, dan rilis.

| Model | Parameter | Token latih | HumanEval pass@1 |
|---|---|---|---|
| CodeParrot-small | 110M | ~30 miliar | 3,80% |
| Codex-300M | 300M | (tidak dipublikasikan) | 13,17% |
| Codex-12B | 12B | (tidak dipublikasikan) | 28,81% |
| SmolLM2-135M | 135M | 2 triliun | (model umum, bukan khusus kode) |
| **Kawi-100M (rencana)** | 100M | ~5,2 miliar | target realistis 2-5% |

Angka CodeParrot dan Codex dari [README CodeParrot](https://github.com/huggingface/transformers-research-projects/blob/main/codeparrot/README.md),
SmolLM2 dari [paper SmolLM2](https://arxiv.org/abs/2502.02737).

Artinya: Kawi-100M akan bisa melengkapi pola kode umum, menulis fungsi pendek, dan menjelaskan
kode sederhana, serta mengenali konsep dasar di 12 bidang. Debugging lintas file dan tugas kompleks butuh model jauh lebih besar dan
komputasi lebih banyak. Karena itu Kawi dibangun sebagai **tangga model**:

| Tahap | Model | Tujuan | Komputasi |
|---|---|---|---|
| Ablasi | Kawi-20M | Menguji resep data/tokenizer dengan murah | 1 sesi Kaggle per eksperimen |
| Fondasi | Kawi-100M | Model rilis pertama: base + instruct | ~4-8 minggu Kaggle |
| Skala 1 | Kawi-300M | Konteks 4-8k, antarfile | Kaggle berbulan-bulan atau hibah TPU |
| Skala 2 | Kawi-1B | Tugas engineering kompleks, 12 bidang lebih dalam | Hibah komputasi riset |
| Agent | Kawi Agent (300M/1B) | Terminal, file, test, dev tools | Sandbox CPU + GPU hibah |

Jalur hibah yang realistis: [TPU Research Cloud](https://sites.research.google/trc/about/) dari
Google memberi akses Cloud TPU gratis untuk peneliti yang mau membagikan hasil risetnya secara
terbuka. Rilis Kawi-100M yang terdokumentasi rapi adalah portofolio untuk mendaftar.

### 9.1 Rencana F3–F7: menuju "partner ngoding" (diperbarui 2026-12-13)

Tujuan akhir bukan chatbot: Kawi adalah **partner ngoding** — temen diskusi teknis,
debugging partner, brainstorm ide, review kode sederhana, planning project. Gaya: santai,
nyambung, bukan mesin kaku dan bukan jawaban template. Strategi inti: **base model = otot
teknis (en-dominan, kode 45%)**, **SFT = kepribadian partner (id+en casual)**. Konsistensi
corpus di awal tetap benar; bahasa Indonesia dan vibe masuk lewat SFT, bukan pretraining.

| Fase | Isi | Gerbang lolos | Durasi |
|---|---|---|---|
| F3 recipe | Gate FIM, annealing, dan sequence length telah diukur; resep final a3 mix (tech 25%) + FIM 0.5 + seq 1024 + tanpa annealing | resep terkunci | selesai |
| F4 pretrain Kawi-100M | 10.000 step / 5,24B token; checkpoint berkala + auto-resume. Laporan terakhir 6.321 step (63,2%) dan ±3,31B token pada 2026-12-13 | bpb per sumber stabil/membaik, evaluasi final dan artifact lengkap | berjalan |
| F5 SFT partner | Converter v3 mendukung Dolly, OpenAssistant, StackExchange, TyDiQA-ID, IDK-MRC human, dan SQuAD v1.1; provenance dan lisensi disimpan. Finalisasi melalui prep-sft masih harus dilakukan | dataset lolos dedup/kontaminasi, language/format gates, lalu SFT + golden/code eval | persiapan |
| F6 align DPO-lite | Pasangan preferensi dinilai pemilik sendiri (legal: tanpa API/distillation) + koreksi support-kawi + pengalaman pakai sehari-hari | jawaban terpilih konsisten menang >80% pada set evaluasi internal | 2 minggu |
| F7 deploy & hidup bersama | GGUF Q4 (±60-80MB) via llama.cpp: laptop i3/16GB (±5-15 tok/s) dan HP 8GB (Termux, lambat tapi jalan); integrasi demo arya-site (numpy 20M → GGUF 100M); **pakai Kawi sehari-hari** — tiap jawaban jelek = pasangan DPO baru | semua permukaan (laptop, HP, web) jalan; loop data hidup | 1 minggu |

Aturan yang tidak berubah: no distillation, no third-party model API, no pretrained weights —
data SFT hanya tulisan sendiri, teks publik berlisensi, dan interaksi sendiri.

Yang tidak dilakukan: SFT sebelum base 100M lolos gate (SFT di base lemah = buang data);
melompat ke 1B (350M dengan data bagus > 1B setengah hati); membeli dataset SFT jadi
(melanggar aturan dan vibe-nya generik).

Setelah F7: kawi-300M (konteks 4-8k, antar-file), tool use sederhana (baca file, run test),
long context — jalan panjang menuju §8.

## 10. Strategi teknis

### 10.1 Fondasi dari nol

`src/kawi/scratch/` berisi autograd NumPy (Tensor, aturan rantai per operasi, urutan topologis),
transformer mini (attention kausal, SwiGLU, RMSNorm), dan optimizer Adam manual. Test
membandingkan loss dan gradiennya dengan PyTorch untuk blok transformer yang sama (selisih <
1e-9). Model produksi (`src/kawi/model/`) memakai struktur yang sama, dijalankan PyTorch di GPU.

### 10.2 Arsitektur

Decoder-only gaya Llama yang ditulis sendiri: RMSNorm pre-norm, RoPE, SwiGLU, Grouped-Query
Attention, embedding di-tie. Nama modul kompatibel `LlamaForCausalLM`, jadi bobot Kawi bisa
dijalankan di transformers, llama.cpp, dan Ollama tanpa kode khusus. Konteks model Kawi-100M
saat ini 1024 token, sesuai gate sequence-length yang menolak 2048. Detail: [architecture.md](architecture.md).

### 10.3 Tokenizer

BPE byte-level 32.000 token, dilatih dari sampel 120.000 dokumen campuran: kode, tanya-jawab
teknik, Inggris, dan Indonesia. Rincian corpus dan statistik fertility ada di [data-card.md](data-card.md). Indentasi dipertahankan saat normalisasi supaya BPE belajar token spasi/tab.
24 token spesial dipesan sejak awal (chat, FIM, antarfile, penalaran, alat, cadangan) karena
tokenizer **tidak bisa diganti** setelah pretraining dimulai tanpa mengulang dari nol.

### 10.4 Rekayasa dataset pretraining

| Sumber (`mix`) | Porsi | Isi | Lisensi |
|---|---|---|---|
| `py` | 18% | [starcoderdata-python-edu](https://huggingface.co/datasets/jon-tow/starcoderdata-python-edu), skor edukatif >= 3 | CC-BY-4.0 |
| `code` | 20% | [StarCoderData](https://huggingface.co/datasets/bigcode/starcoderdata): 12 bahasa lain | Terms of Use The Stack (gated) |
| `git` | 7% | StarCoderData: commit (diff + pesan), issue GitHub, notebook Jupyter | sama |
| `tech` | 25% | [Common Pile Stack Exchange](https://huggingface.co/datasets/common-pile/stackexchange_filtered): 36 situs teknik + Stack Overflow | CC BY-SA |
| `en` | 15% | FineWeb-Edu dari [SmolLM-Corpus](https://huggingface.co/datasets/HuggingFaceTB/smollm-corpus) | ODC-By 1.0 |
| `id` | 15% | FineWeb-2 `ind_Latn` + Wikipedia Indonesia | ODC-By 1.0 / CC BY-SA 4.0 |

Kenapa campuran ini, bukan "bahasa dulu baru kode": kode dan teks dilatih bersama sejak awal
seperti StarCoder dan SmolLM2; tokenizer harus melihat kode sejak hari pertama; tanya-jawab
teknik membawa pengetahuan 12 bidang (server, database, jaringan, keamanan, hardware, ML) dalam
bentuk masalah nyata + solusinya; teks Inggris edukatif membawa dasar sains dan matematika; teks
Indonesia menjaga kemampuan memahami instruksi Indonesia.

Pipeline (`src/kawi/data/`):

1. **Normalisasi**: Unicode NFC; untuk kode, indentasi dan spasi dalam baris tidak disentuh.
2. **Filter kualitas kode** (heuristik StarCoder/Codex): buang file minified (baris > 1000
   karakter, rata-rata > 100), file hasil generator ("DO NOT EDIT"), file > 200 KB, dan file
   yang hampir tanpa huruf.
3. **PII** untuk teks (NIK, telepon, email); StarCoderData sudah diredaksi penyusunnya.
4. **Dedup exact** per bagian, dan **dekontaminasi** 13-gram terhadap HumanEval, MBPP, dan soal
   MMLU bidang teknik.
   Tanya-jawab teknik diproses dengan mode `mixed`: PII dibuang, tetapi indentasi kode di dalam
   jawaban dipertahankan.
5. **Metadata** (50% file kode): `<|repo_name|>repo<|file_sep|>path` di depan isi file.
6. **FIM** (50% file kode): format PSM/SPM tingkat karakter mengikuti
   [Bavarian dkk., 2022](https://arxiv.org/abs/2207.14255), yang menunjukkan FIM tidak merusak
   kemampuan menulis kiri-ke-kanan.
7. **Token spesial tidak bisa disuntik** lewat data: string seperti `<|eos|>` di dalam file dihapus.

### 10.5 Pretraining

| Tahap | Isi | Status |
|---|---|---|
| P1 | Kawi-100M, 10.000 step x 524.288 token = ~5,2 miliar token, campuran di atas | siap dijalankan |
| P2 (annealing) | 10% akhir: LR turun ke 0, porsi `py` + `en` edukatif dinaikkan | rencana, diuji di 20M dulu |
| P3 (tingkat repo) | File dari repo yang sama disambung dengan `<\|file_sep\|>`, konteks 4-8k | Kawi-300M |

Training berjalan otomatis 2x seminggu di Kaggle, melanjutkan checkpoint, dengan eval bpb per
sumber, HumanEval/MBPP, dan MMLU bidang teknik setiap akhir sesi.

### 10.6 Instruction tuning (SFT)

Format chat Kawi: `<|system|>`, `<|user|>`, `<|assistant|>`, `<|end|>`; pesan asisten boleh
punya field `reasoning` yang ditulis di antara `<|think|>` dan `<|/think|>`. Loss hanya dihitung
pada jawaban asisten.

Data SFT mengikuti prinsip no-distillation:

| Sumber | Isi | Lisensi |
|---|---|---|
| [CommitPackFT](https://huggingface.co/datasets/bigcode/commitpackft) ([OctoPack](https://arxiv.org/abs/2308.07124)) | Pesan commit buatan manusia sebagai instruksi, kode sebelum -> sesudah sebagai jawaban | MIT |
| [MBPP](https://huggingface.co/datasets/google-research-datasets/mbpp) split train | Soal Python + solusi + test buatan manusia | CC-BY-4.0 |
| [APPS](https://huggingface.co/datasets/codeparrot/apps) train | Soal kompetitif + solusi manusia | MIT |
| [CodeContests](https://huggingface.co/datasets/deepmind/code_contests) train | Soal kompetitif + solusi manusia | CC-BY-4.0 |
| Buatan sendiri | 300-1000 contoh Indonesia: jelaskan kode, debugging, review, unit test | CC-BY-4.0 |

Data instruksi Indonesia untuk kode memang langka. Karena itu contoh buatan sendiri adalah
investasi terpenting di F4, dan bisa diperbanyak lewat F5.

### 10.7 Belajar dari eksekusi dan verifikasi (pembelajaran otomatis yang sah)

Ini cara Kawi memperbaiki dirinya tanpa model lain, mengikuti ide
[STaR](https://arxiv.org/abs/2203.14465) dan [SelfCodeAlign](https://arxiv.org/abs/2410.24198):

1. Kawi membuat beberapa solusi untuk soal yang punya unit test (MBPP/APPS train, soal buatan sendiri).
2. Solusi dijalankan di sandbox (`kawi.eval.code.run_program`); hanya yang lolos test disimpan.
3. Solusi yang lolos dipakai sebagai data SFT putaran berikutnya.
4. Setiap putaran harus menaikkan pass@1 di benchmark yang **tidak** dipakai untuk latihan.

Variasi kedua: **data eksekusi**. Fungsi dari korpus dijalankan dengan input acak, lalu dibuat
soal "prediksi output" seperti [CRUXEval](https://arxiv.org/abs/2401.03065). Jawabannya berasal
dari interpreter Python, bukan dari model lain, jadi melatih pemahaman logika program secara jujur.

Pola yang sama diperluas ke bidang lain dengan **verifier per bidang**, semuanya gratis dan
berjalan di sandbox:

| Bidang | Verifier | Contoh soal |
|---|---|---|
| Python / algoritma | interpreter + unit test | fungsi, perbaikan bug, optimasi (diukur waktu jalan) |
| Database | SQLite / DuckDB | query yang hasilnya harus sama dengan jawaban acuan |
| Linux / Shell | container sekali pakai | perintah yang harus menghasilkan state file tertentu |
| DevOps | `docker build`, `actionlint`, `yamllint` | Dockerfile/workflow yang harus valid dan lolos lint |
| Hardware | Icarus Verilog (simulasi) | modul Verilog yang harus lolos testbench |
| Keamanan | test exploit di aplikasi uji lokal | perbaikan celah yang harus menutup exploit tanpa merusak test |

### 10.8 Evaluasi

Rincian lengkap di [evaluation.md](evaluation.md). Ringkasnya:

- **bits-per-byte per sumber** (`py`, `code`, `git`, `tech`, `en`, `id`): kesehatan pretraining.
- **HumanEval** ([Chen dkk., 2021](https://arxiv.org/abs/2107.03374)) dan **MBPP**
  ([Austin dkk., 2021](https://arxiv.org/abs/2108.07732)): pass@k berbasis eksekusi unit test.
- **Pengetahuan lintas bidang** (`kawi eval-mc`): subjek MMLU ([arXiv:2009.03300](https://arxiv.org/abs/2009.03300))
  computer science, computer security, machine learning, electrical engineering, matematika.
- **Golden set engineering** (`data/eval/golden.jsonl`, 48 prompt ID/EN, 25 kategori, field `domain`).
- **Gerbang rilis** (`kawi gate`): bpb tidak boleh naik, pass@1 tidak boleh turun, metrik golden
  tidak boleh turun melewati toleransi.
- Nanti: MultiPL-E, CRUXEval, CrossCodeEval, SWE-bench, Kawi-EngBench-ID, dan Terminal-Bench untuk agent.

### 10.9 Interaksi alat

Dibahas di bagian 8 dan [agent.md](agent.md).

## 11. Saran dan rekomendasi

Saran yang sudah berlaku sejak v0.3:

1. **Backpropagation dari nol untuk pemahaman, bukan untuk produksi.** Autograd NumPy di
   `kawi.scratch` membuktikan pemahaman dan diuji identik dengan PyTorch; produksi tetap PyTorch.
2. **Kode, pengetahuan engineering, dan bahasa dilatih bersamaan**, bukan bergantian.
3. **Kebijakan no-distillation ditulis eksplisit.** Banyak model kode kecil terlihat pintar karena
   dilatih dari jawaban GPT. Contohnya phi-1 ([arXiv:2306.11644](https://arxiv.org/abs/2306.11644))
   memakai data sintetis GPT-3.5. Kawi menggantinya dengan belajar dari verifikasi (10.7).
4. **Ablasi 20M sebelum setiap keputusan besar.**
5. **Publikasikan hasil setiap fase**, syarat program hibah komputasi seperti TPU Research Cloud.

Saran baru untuk arah General-Purpose Engineering Intelligence:

6. **Luas mengikuti skala ("depth first, breadth with scale").** Model 100M punya kapasitas
   terbatas; memaksakan 12 bidang secara merata akan membuat semuanya dangkal. Karena itu kode
   tetap 45% dan tanya-jawab teknik 15% di 100M, lalu porsi bidang non-kode dinaikkan di 300M-1B
   setelah ablasi membuktikan tidak menurunkan kemampuan kode.
7. **Verifier per bidang adalah aset terpenting Kawi.** Model besar bisa meminjam kecerdasan dari
   model lain; Kawi tidak. Satu-satunya sumber belajar mandiri yang jujur adalah lingkungan yang
   bisa memeriksa jawaban: interpreter, SQLite, shell sandbox, docker build, simulator Verilog.
   Setiap verifier baru membuka satu bidang untuk pembelajaran otomatis (bagian 10.7).
8. **Bangun Kawi-EngBench-ID**: benchmark buatan sendiri, 12 bidang x minimal 20 soal, berbahasa
   Indonesia, setiap soal punya jawaban yang bisa diverifikasi (dieksekusi atau pilihan ganda).
   Ditambah HumanEval-ID (terjemahan manual 164 soal HumanEval). Keduanya bisa menjadi kontribusi
   publik pertama Kawi dan mengukur hal yang tidak diukur benchmark lain.
9. **Pisahkan nama model dan nama kemampuan.** Kawi Base, Kawi Instruct, dan Kawi Agent adalah
   tahap dari model yang sama, bukan produk berbeda. Ini menjaga identitas "Kawi adalah model".
10. **Agent dimulai dari lingkungan kecil yang terverifikasi**, bukan dari repo besar: perbaiki satu
    fungsi, jalankan test, baca error, ulangi. SWE-bench dan Terminal-Bench menjadi target akhir.
11. **Domain token untuk bidang tidak perlu.** Model belajar bidang dari isi dokumen; menambah token
    bidang hanya membuat model bergantung pada label yang tidak ada saat pengguna bertanya.

## 12. Risiko dan mitigasi

| Risiko | Dampak | Mitigasi |
|---|---|---|
| Throughput T4 lebih lambat dari perkiraan | Pretraining > 8 minggu | Pantau `tok_s` aktual pada `log.jsonl` 100M dan hitung ulang jadwal; jangan menganggap estimasi 20M sebagai hasil ukur 100M |
| Kuota Kaggle berubah / T4x2 dihitung ganda | Jadwal molor | Jadwal `pretrain.yml` diubah ke 1x seminggu; checkpoint aman di HF |
| Cakupan 12 bidang terlalu luas untuk 100M | Semua bidang dangkal | Depth first, breadth with scale (saran 6); ukur per bidang |
| Skor HumanEval / MMLU mendekati acak di 100M | Motivasi turun | Target realistis ditulis di depan; pantau bpb per sumber dan golden; skala lewat hibah |
| Data instruksi Indonesia kurang | Instruct lemah di bahasa Indonesia | Contoh buatan sendiri + belajar dari verifikasi + HumanEval-ID / EngBench-ID |
| Kontaminasi benchmark | Skor menipu | Dekontaminasi 13-gram (HumanEval, MBPP, MMLU), eval hanya pada split test |
| Lisensi data (CC BY-SA, The Stack) | Rilis bermasalah | Hanya sumber berlisensi jelas; data card mencatat atribusi dan share-alike |
| Agent dikerjakan terlalu dini | Fondasi model dikorbankan | Agent baru di F8, wajib lolos gerbang model inti |
| Kode atau perintah berbahaya dijalankan | Keamanan | Eksekusi hanya di sandbox sekali pakai dengan batas waktu, memori, dan tanpa jaringan |

## 13. Keputusan eksperimen dan pekerjaan tersisa

Keputusan recipe untuk Kawi-100M yang sudah diukur:
- Mix `tech` 25% dipilih dari eksperimen 10% / 15% / 25%.
- Porsi Indonesia 15% dipertahankan untuk recipe 100M.
- FIM 0.5 dipertahankan setelah gate FIM.
- Annealing ditolak setelah hasil a6 memburuk dibanding baseline.
- Sequence length 2048 ditolak; recipe 100M tetap 1024.

Eksperimen yang masih dapat dipertimbangkan untuk generasi model berikutnya (bukan
perubahan yang boleh diterapkan ke run 100M aktif tanpa eksperimen dan checkpoint baru):
- FIM 0.5 vs 0.9.
- Vocabulary 32k vs 49k.
- `rope_theta` lebih besar untuk persiapan konteks 8k.
- Mix data dan annealing baru berdasarkan hasil ablasi dan kebutuhan Kawi2.

## Referensi utama

- StarCoder: [arXiv:2305.06161](https://arxiv.org/abs/2305.06161); StarCoder2 & The Stack v2: [arXiv:2402.19173](https://arxiv.org/abs/2402.19173)
- Common Pile v0.1: [arXiv:2506.05209](https://arxiv.org/abs/2506.05209)
- FIM: [arXiv:2207.14255](https://arxiv.org/abs/2207.14255)
- Chinchilla (compute-optimal): [arXiv:2203.15556](https://arxiv.org/abs/2203.15556)
- Codex / HumanEval: [arXiv:2107.03374](https://arxiv.org/abs/2107.03374); MBPP: [arXiv:2108.07732](https://arxiv.org/abs/2108.07732)
- MMLU: [arXiv:2009.03300](https://arxiv.org/abs/2009.03300)
- OctoPack / CommitPackFT: [arXiv:2308.07124](https://arxiv.org/abs/2308.07124)
- STaR: [arXiv:2203.14465](https://arxiv.org/abs/2203.14465); SelfCodeAlign: [arXiv:2410.24198](https://arxiv.org/abs/2410.24198)
- CRUXEval: [arXiv:2401.03065](https://arxiv.org/abs/2401.03065); MultiPL-E: [arXiv:2208.08227](https://arxiv.org/abs/2208.08227)
- CrossCodeEval: [arXiv:2310.11248](https://arxiv.org/abs/2310.11248); SWE-bench: [arXiv:2310.06770](https://arxiv.org/abs/2310.06770)
- SWE-Gym: [arXiv:2412.21139](https://arxiv.org/abs/2412.21139); Terminal-Bench: [arXiv:2601.11868](https://arxiv.org/abs/2601.11868)
- ReAct: [arXiv:2210.03629](https://arxiv.org/abs/2210.03629)
- SmolLM2: [arXiv:2502.02737](https://arxiv.org/abs/2502.02737)
