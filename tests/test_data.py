from kawi.data import clean_records, dedup_records, find_contamination, is_indonesian, to_messages
from kawi.data.clean import scrub_pii


def test_is_indonesian():
    assert is_indonesian("Saya sedang belajar membuat model bahasa yang bisa jalan di laptop.")
    assert not is_indonesian("This is an English sentence that should not pass the filter at all.")


def test_to_messages_alpaca_and_prompt():
    m = to_messages({"instruction": "Ringkas", "input": "teks", "output": "hasil"})
    assert [x["role"] for x in m] == ["user", "assistant"]
    assert m[0]["content"] == "Ringkas\n\nteks"
    m = to_messages({"prompt": "a", "response": "b"}, system="sys")
    assert m[0] == {"role": "system", "content": "sys"}


def test_clean_records_filters_and_stats():
    recs = [
        {"prompt": "Apa itu air?", "response": "Air adalah zat cair yang ada di sekitar kita dan sangat penting."},
        {"prompt": "What?", "response": "This answer is written in English and is not what we want here."},
        {"prompt": "x"},
        {"messages": [{"role": "assistant", "content": "salah urutan"}]},
    ]
    stats = {}
    out = list(clean_records(recs, stats=stats, require_indonesian=True))
    assert len(out) == 1
    assert stats["bukan_indonesia"] == 1 and stats["skema_rusak"] == 1 and stats["urutan_role"] == 1


def test_scrub_pii():
    s = scrub_pii("hubungi 081234567890 atau a.b@contoh.id, NIK 3171234567890123")
    assert "[TELEPON]" in s and "[EMAIL]" in s and "[NIK]" in s


def test_scrub_pii_tidak_rusak_git_dan_kode():
    """PII scrub tidak boleh merusak alamat repositori/kode (review eksternal).
    - git/ssh/scp address: bukan email, tidak diganti.
    - angka 16-digit di kode tanpa konteks NIK: tidak diganti.
    - email biasa tetap diganti.
    """
    assert scrub_pii("clone git@github.com:org/repo.git dulu") == "clone git@github.com:org/repo.git dulu"
    assert scrub_pii("ssh://git@github.com/org/repo") == "ssh://git@github.com/org/repo"
    assert scrub_pii("scp user@server.com:/var/log/app .") == "scp user@server.com:/var/log/app ."
    assert scrub_pii("const N = 1234567890123456") == "const N = 1234567890123456"
    # NIK asli (struktur valid) tanpa kata NIK/KTP tetap terscrub
    assert "[NIK]" in scrub_pii("nomornya 3174010101800001")
    # email biasa tetap diganti
    assert "[EMAIL]" in scrub_pii("hubungi budi.santoso@contoh.co.id ya")


def _r(p, a="ok"):
    return {"messages": [{"role": "user", "content": p}, {"role": "assistant", "content": a}]}


def test_dedup_exact_and_near():
    # Sejak AUD-013, dedup menghitung seluruh messages (prompt + jawaban):
    # duplikat persis dibuang, prompt sama dengan jawaban berbeda dipertahankan.
    rows = [_r("Jelaskan cara kerja mesin uap secara singkat dan jelas"),
            _r("Jelaskan cara kerja mesin uap secara singkat dan jelas"),
            _r("Jelaskan cara kerja mesin uap secara singkat dan jelas", "jawaban berbeda dan cukup panjang agar beda"),
            _r("Apa ibu kota Jawa Barat?")]
    assert len(dedup_records(rows)) == 3


def test_contamination():
    golden = [{"id": "g1", "prompt": "Kenapa langit berwarna biru pada siang hari?"}]
    train = [_r("Kenapa langit berwarna biru pada siang hari?"), _r("Resep nasi goreng")]
    hits = find_contamination(train, golden)
    assert [(i, g) for i, g, _ in hits] == [(0, "g1")]


def test_decontaminator_catches_benchmark_leak():
    """Dokumen latih yang menyalin 13-gram dari soal benchmark harus terdeteksi."""
    from kawi.data.code import Decontaminator

    bench = (
        "def add(a, b):\n"
        "    return a + b\n"
        "assert add(1, 2) == 3\n"
        "assert add(10, 20) == 30\n"
        "assert add(-1, 1) == 0\n"
        "assert add(0, 0) == 0\n"
    )
    dec = Decontaminator([bench])
    bocor = (
        "Penjelasan soal: def add(a, b):\n"
        "    return a + b\n"
        "assert add(1, 2) == 3\n"
        "assert add(10, 20) == 30\n"
        "assert add(-1, 1) == 0\n"
        "assert add(0, 0) == 0\n"
        "dengan pembahasan lengkap."
    )
    bersih = "Resep rendang padang asli dengan santan kental dan daun jeruk yang harum."
    assert len(dec) > 0
    assert dec.is_contaminated(bocor)
    assert not dec.is_contaminated(bersih)


def test_iter_clean_docs_drops_contaminated():
    from kawi.data.code import Decontaminator
    from kawi.data.shards import iter_clean_docs

    bench = (
        "def mul(a, b):\n"
        "    hasil = a * b\n"
        "    return hasil\n"
        "assert mul(2, 3) == 6\n"
        "assert mul(4, 5) == 20\n"
        "assert mul(0, 9) == 0\n"
    )
    dec = Decontaminator([bench])
    docs = [
        {"text": bench + " Jawaban benchmark lengkap di bawah ini tanpa perubahan."},
        {"text": "Panduan memasak soto ayam lamongan dengan koya kedelai dan jeruk nipis segar."},
    ]
    stats = {}
    out = list(iter_clean_docs(docs, min_chars=20, require_indonesian=False, stats=stats, decontam=dec))
    assert len(out) == 1 and "soto" in out[0]["text"]
    assert stats.get("kontaminasi") == 1


def test_to_messages_empty_messages_no_indexerror():
    """T-01: record {"messages": []} + system tidak boleh IndexError."""
    from kawi.data.clean import clean_records, to_messages

    msgs = to_messages({"messages": []}, system="x")
    assert msgs == []
    stats = {}
    out = list(clean_records([{"messages": []}], system="x", stats=stats))
    assert out == []
    assert sum(stats.values()) == 1  # record kosong masuk statistik
