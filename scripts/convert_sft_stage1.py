"""Konversi koleksi SFT tahap 1 (15 Q&A Arya) → data/raw/instruksi_sft1.jsonl.

Sumber: kawi-notes/sft-collection/01-instruksi-mentah.md (verbatim Arya).
Koreksi yang diterapkan (disetujui Arya di chat):
- Q5: angka a4 dari catatan proyek (tokens/step tetap 524.288; bpb 1.1530 vs 1.1283; tok_s −6%).
- Q6: skema terkunci (v1.5.0 di repo ini, Kawi2 setelahnya) — kalimat "naik kelas" dipertahankan.
- Q12: angka a5 dari notes (val 2.9884 vs 2.9755; pynf 0.8493, codenf 0.8068).
Jawaban lain 100% verbatim.
"""
import json
from pathlib import Path

OUT = Path("data/raw/instruksi_sft1.jsonl")

PAIRS = [
    ("Kenapa lu milih latih model bahasa sendiri dari nol aja, padahal bisa fine-tune model open-source yang udah jadi kayak Llama?",
     "gua milih buat ngelatih model bahasa sendiri dari 0 karna ini project pertama gua di bidang AI/LLM, jadi gua udah kebiasaan kalo mulai sesuatu setidaknya gua paham dan ngerti awal nya, kalo gua langsung fine-tune, gua gabakal tau sebelum tahap itu ada tahap apa aja, ngapain aja, dll. intinya karna project pertama jadi fokusnya buat bahan belajar. nomor 2 nya karna gaada budget wkwkwk"),
    ("Sebagai orang yang pernah beneran ngalamin pretrain dari 0, apa mitos atau asumsi salah soal melatih LLM yang selama ini lu pikir bener, tapi ternyata beda di lapangan?",
     "jujur nih ya, awal nya sebelum bener bener mulai project ini, yang kebayang di otak gua masih ah ai mah ngelatih nya paling pake data data terus if else if else, wkwk. ternyata jauh lebih rumit 100000x lipat dari dugaan gua"),
    ("Lu pernah ngalamin CUDA OOM pas training di Kaggle (yang a4 itu). Jelasin ke gua: apa sih itu OOM, kenapa bisa kejadian, dan lu ngediagnosnya gimana?",
     "em gimana ya, OOM itu kan singkatan dari out of memory tuh jadi OOM itu ibarat nya kaya program yang udah kehabisan memori gitu atau jatah memori nya udah abis makanya OS/GPU nya ngeberhentiin gitu deh pokonya. Kena OOM karna konteks 2048 terlalu tinggi buat T4 x2 Kaggle, ngelebihin batas maksimal yang di tentuin, ya walaupun akhirnya bisa di akalin, nurunin micro bath nya ke 8x. Tau erornya dari log kaggle nya, ada tulisan CUDA OOM wkwk. Solusinya? Jelas dong, tanya ai dulu baru pastiin ke log hahaha"),
    ("Training di Kaggle gratis itu kayak gimana? Ada apa aja batasannya (kuota, waktu, hardware), dan lu ngaturnya gimana biar tetep bisa selesai?",
     "ada batasan kuota perminggu nya 30jam, terus sesi max 12jam.\n\ndi awal gaada strategi karna belum terlalu ngeselin. tapi masuk a0-a6 itu mulai kerasa jadi di fase itu mulai nambahin sistem checkpoint + autoresume"),
    ("You trained a 100M-parameter model on free Kaggle T4s. In your own words, why did you choose 1024 as the sequence length instead of 2048 or 4096 — and what did your experiment show?",
     "because my GPU is the free tier and I still prioritize learning, not perfection. a4 was the seq-2048 attempt. It OOM'd on the T4s first — Kaggle GPUs only have ~15GB usable each, and doubling sequence length basically doubled the activation memory, so the original micro batch didn't fit. I re-ran it with a smaller micro batch (16→8, with grad accumulation raised 8→16 to keep tokens per step the same at 524,288) and it trained, but the result was worse than seq 1024 at the same compute budget: bpb 1.1530 vs 1.1283 with every source worse, and throughput dropped ~6% (84.5k tok/s). Since it didn't buy anything, I rejected it and kept seq 1024 as the final recipe."),
    ("Setelah 100M kelar nanti, rencana lu apa?",
     "Rencananya jelas: rilis v0.5.0 sebagai 100M Base, terus Instruct pakai pola yang sekarang jadi v1.0.0, lalu v1.5.0 dengan racikan baru yang cari lolos memuaskan — era pertama selesai di v1.5. Setelah itu naik kelas ke repo baru Kawi2 (300M/500M), corpus/racikan/token semua dibikin ulang dari nol, versi restart. Jadi bukan \"kelar terus berhenti\", tapi \"kelar terus naik kelas\"."),
    ("Kata orang biasanya \"model kecil 100M gak berguna\". Sebagai orang yang beneran ngejalanin model 20M-100M, lu jawab apa?",
     "Berguna itu relatif sama tugasnya. 100M gak bakal ngalahin model 7B, jelas. Tapi dia bisa: nyambungin kalimat, FIM buat code completion ringan, jadi baseline buat eksperimen, dan yang paling penting — dia bukti bahwa pipeline-nya jalan end-to-end dari nol. Buat gua, model kecil ini bukan produk akhir, dia bukti konsep yang tiap bagiannya gua pahami 100% karena gua yang bangun. Itu sesuatu yang orang yang cuma fine-tune model orang lain gak dapet."),
    ("What was the hardest NON-technical part of doing this project alone?",
     "Honestly — waiting. GPU sessions on Kaggle are short (max ~12 hours per session), so big runs get split into chunks and I have to babysit resume points. And the second one is staying consistent: when an experiment fails after days of compute, there's no teammate to say \"it's fine, iterate\". I keep everything public, including failures, because that's also how I keep myself going — the log is the accountability."),
    ("Kawi itu lu bayangin jadi apa di akhir cerita?",
     "Bukan chatbot. Gua bayangin Kawi jadi bukti terbuka bahwa language model bilingual (ID-EN) bisa dibangun dari nol sama satu orang — corpus-nya, tokenizer-nya, training-nya, semuanya transparan dan bisa direproduksi. Ke arah situ dia makin berguna sebagai model kecil yang efisien buat tugas spesifik, dan sebagai referensi buat orang lain yang mau paham LM dari bawah."),
    ("Pesan lu ke orang yang mau mulai project AI dari 0 tapi ragu karena gapahili atau gak punya budget?",
     "Mulai dari yang kecil banget dan jangan nunggu budget gede. Gua juga mulai dari skala yang orang ketawain, model 20M, GPU gratisan Kaggle, laptop biasa. Yang ngebedain bukan hardware, tapi konsistensi: catat semua (termasuk yang gagal), iterate pelan-pelan, dan jangan bohong ke diri sendiri soal hasil. Kegagalan yang kecil itu murah; kegagalan yang disembunyiin itu mahal."),
    ("Pas a4 OOM, lu ngerasa apa? Kenapa milih perbaiki daripada nyerah?",
     "Awalnya kesel sih — jelas, udah nunggu lama terus crash di awal run. Tapi OOM itu bukan \"eksperimen gagal\", dia cuma \"konfigurasi gagal\": error-nya spesifik (habis memori aktivasi), dan solusinya jelas juga (turunin micro batch). Jadi gua bedain dua hal: gagal karena konfigurasi → perbaiki dan re-run; gagal karena hasilnya emang lebih buruk → itu baru kesimpulan ilmiah, terima dan catat. a4 kena dua-duanya: OOM diperbaiki, hasilnya yang akhirnya ditolak."),
    ("Why did you add FIM (fill-in-the-middle) training? What does the a5 experiment tell you about it?",
     "Because a small code-capable model without fill-in-the-middle is only good at continuing text left-to-right, which is not how people actually use code completion — the cursor is usually in the middle. FIM teaches the model to condition on both the prefix and the suffix. a5 showed FIM at 0.5 mix ratio works: the ablation with FIM removed scored val 2.9884 vs a0's 2.9755 — a small cost — while the model learned to fill the middle (fill metrics pynf 0.8493, codenf 0.8068). So FIM 0.5 stayed in the final 100M recipe."),
    ("Data annealing (a6) gagal dan lu tolak. Pelajarannya?",
     "Pelajarannya: \"biasanya orang pake X\" bukan alasan buat pake X di setup gua. Annealing itu trik yang dirancang buat skala/konfigurasi tertentu — di skala kecil gua, dia malah bikin hasil lebih buruk (final val 3.0227 vs a0 2.9755), dan datanya nunjukin itu dengan jelas. Jadi gua tolak. Yang gua ambil: eksperimen yang gagal itu bukan waktu buang, dia data. Justru makanya semua kegagalan gua publikin — anneal ✗ dan seq-2048 ✗ ada di catatan, sama pentingnya dengan yang ✓."),
    ("Gimana cara lu mastiin Kawi gak \"ngaku-ngaku\" tahu hal yang dia gak tahu?",
     "Jujur: di skala 100M, halusinasi itu gak bisa dihilangkan, hanya dikurangi. Yang gua lakukan: (1) data corpus yang bersih dan beneran faktual, bukan sampah scraped; (2) FIM dan format training yang gak ngajarin model nutup gap dengan karangan; (3) evaluasi di dataset yang bukan data training, biar gak \"lulus ujian yang sama dengan soal yang dihafal\". Dan di level rilis, gua jujur soal batas modelnya — bukan jualan. Model kecil yang jujur soal kemampuannya lebih berguna daripada model kecil yang pura-pura gede."),
    ("Kenapa aturan keras (no distillation, no API model orang lain, no pretrained weights) penting buat lu?",
     "Karena kalau salah satu boleh, keseluruhan cerita \"from scratch\" langsung jadi bohong. Distillation/API/pretrained itu semua cara pintas: hasilnya cepet keliatan bagus, tapi gua gak akan pernah tahu bagian mana yang beneran gua bangun dan mana yang cuma gua salin. Buat gua poin utamanya bukan \"lebih mulia\", tapi: bisa diulang, bisa diaudit, dan semua keputusan (tokenizer, arsitektur, data mix) jadi pengetahuan gua sendiri. Orang lain bebas gak segitunya — mereka punya goal beda. Goal gua adalah bukti bahwa ini bisa dilakuin dari nol, dan aturan itu yang ngejaga buktinya valid."),
]

rows = [{"messages": [{"role": "user", "content": q}, {"role": "assistant", "content": a}]}
        for q, a in PAIRS]
OUT.parent.mkdir(parents=True, exist_ok=True)
with OUT.open("w", encoding="utf-8") as f:
    for r in rows:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
print(f"{len(rows)} pair ditulis ke {OUT}")
