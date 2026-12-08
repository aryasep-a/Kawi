# Kebijakan Keamanan

## Melaporkan kerentanan

Jika kamu menemukan kerentanan atau masalah keamanan di repositori ini, jangan buat issue publik. Laporkan melalui [GitHub Security Advisories](https://github.com/aryasep-a/Kawi/security/advisories) (tab "Security" → "Report a vulnerability") atau hubungi pemilik repositori secara langsung. Kami akan merespons dan memberi perbaikan sesegera mungkin.

## Aturan token dan kredensial

- Token Hugging Face (`HF_TOKEN`) dan kredensial Kaggle **tidak boleh** masuk ke git, issue, log CI, atau dataset publik apa pun.
- Workflow `prepare-data`/`pretrain` membuat/memperbarui dataset Kaggle **privat** `kawi-creds` berisi `hf_token.txt` (dataset dibuat dengan `isPrivate: true`; pastikan statusnya tetap privat). Alternatif jangka panjang yang direkomendasikan: migrasi penuh ke Kaggle Secrets, lalu hapus langkah pembuatan dataset dan mount `kawi-creds` dari kedua kernel-metadata.json.
- Kredensial Kaggle untuk GitHub Actions hanya disimpan sebagai GitHub Secrets (`KAGGLE_USERNAME`, `KAGGLE_API_TOKEN`).
- Jika sebuah token terlanjur bocor, anggap kompromi: cabut (revoke) token tersebut di dashboard HF/Kaggle dan buat yang baru sebelum mengganti secret.
