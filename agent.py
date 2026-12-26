"""Otak agent: memilih aksi, memanggil alat, menyimpan memori, dan meminta keputusan pengguna."""
import json
import re

import numpy as np
import pandas as pd
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.pipeline import make_pipeline

BATAS_YAKIN = 0.70   # keyakinan di bawah ini: agent meminta pengguna memutuskan
BATAS_TOPIK = 0.20   # kemiripan di bawah ini dan tanpa istilah bidang: mungkin di luar tiga topik
BATAS_MIRIP = 0.10   # kemiripan di bawah ini: tidak ditampilkan sebagai referensi
MIN_KATA = 12        # pesan sepanjang ini dianggap abstrak

# Istilah khas tiap topik, dipakai untuk memeriksa ulang hasil IndoBERT.
ISTILAH = {
    "Machine Learning": ["machine learning", "deep learning", "neural network", "jaringan saraf", "cnn", "convolutional",
                         "lstm", "long short-term memory", "svm", "support vector", "random forest", "decision tree",
                         "naive bayes", "knn", "k-nearest", "k-means", "gradient boosting", "regresi", "clustering", "yolo", "yolov8"],
    "Jaringan Komputer": ["router", "routing", "mikrotik", "vlan", "vpn", "bandwidth", "throughput", "packet loss",
                          "quality of service", "qos", "ospf", "eigrp", "bgp", "wi-fi", "wifi", "wlan", "nirkabel",
                          "load balancing", "topologi jaringan", "ipv4", "ipv6", "lora", "lorawan"],
    "Keamanan Siber": ["serangan siber", "kerentanan", "penetration testing", "sql injection", "xss", "malware", "phishing",
                       "enkripsi", "mengenkripsi", "aes", "rsa", "owasp", "kriptografi", "steganografi", "intrusi", "firewall", "brute force", "ddos", "keamanan siber",
                       "keamanan informasi", "keamanan jaringan", "keamanan website", "autentikasi"],
}

BANTUAN = (
    "Halo! Saya membantu menyortir abstrak jurnal. Kamu bisa:\n"
    "- **menempelkan abstrak**, lalu saya tentukan topiknya;\n"
    "- menulis **carikan penelitian tentang ...** untuk mencari referensi;\n"
    "- menulis **carikan yang mirip** setelah mengirim abstrak.\n\n"
    "Topik yang saya kenal: " + ", ".join(ISTILAH) + "."
)


class ModelIndoBERT:
    """IndoBERT hasil fine-tuning (format ONNX) dari latih_model.py."""

    def __init__(self, folder):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        with open(f"{folder}/info.json", encoding="utf-8") as f:
            self.info = json.load(f)
        self.nama = "IndoBERT fine-tuning"
        self.label = self.info["label"]
        self.tokenizer = Tokenizer.from_file(f"{folder}/tokenizer.json")
        self.tokenizer.no_padding()
        self.tokenizer.enable_truncation(self.info["max_len"])
        self.sesi = ort.InferenceSession(f"{folder}/model.onnx", providers=["CPUExecutionProvider"])

    def probabilitas(self, teks):
        enc = self.tokenizer.encode(teks)
        masukan = {"input_ids": np.array([enc.ids], dtype=np.int64),
                   "attention_mask": np.array([enc.attention_mask], dtype=np.int64)}
        logit = self.sesi.run(None, masukan)[0][0]
        e = np.exp(logit - logit.max())
        return dict(zip(self.label, (e / e.sum()).tolist()))


class ModelCadangan:
    """TF-IDF + Logistic Regression (pembanding di UTS). Hanya dipakai jika file IndoBERT belum tersedia."""

    def __init__(self, df):
        self.nama = "TF-IDF + Logistic Regression (cadangan)"
        self.pipa = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True), LogisticRegression(max_iter=1000))
        self.pipa.fit(df["teks"], df["label"])

    def probabilitas(self, teks):
        return dict(zip(self.pipa.classes_, self.pipa.predict_proba([teks])[0].tolist()))


class Agent:
    def __init__(self, df: pd.DataFrame, model):
        self.df, self.model = df.reset_index(drop=True), model
        self.stemmer = StemmerFactory().create_stemmer()
        self.stopword = set(StopWordRemoverFactory().get_stop_words()) | set(
            """penelitian studi kajian jurnal paper abstrak artikel tentang mengenai membahas cari carikan tolong contoh
            referensi apa apakah mana bagaimana yang ada saya mau ingin mirip serupa hasil hasilnya berbasis metode
            memakai menggunakan pakai sistem data membangun merancang menguji menilai membandingkan sebuah""".split())
        korpus = self.df["teks"] + " " + self.df["sumber"].str.replace(r"https?://\S+", "", regex=True)
        self.tfidf = TfidfVectorizer(tokenizer=self._praproses, token_pattern=None, lowercase=False, sublinear_tf=True)
        self.matriks = self.tfidf.fit_transform(korpus)

    def _praproses(self, teks):
        return [self.stemmer.stem(k) for k in re.findall(r"[a-z0-9]+", teks.lower()) if k not in self.stopword]

    # ---------- alat ----------
    def alat_klasifikasi(self, teks):
        """Alat 1: menentukan topik abstrak."""
        return sorted(self.model.probabilitas(teks).items(), key=lambda x: -x[1])

    def alat_cari(self, teks, k=3):
        """Alat 2: mencari penelitian yang mirip di dataset."""
        skor = cosine_similarity(self.tfidf.transform([teks]), self.matriks)[0]
        return [{"sumber": self.df["sumber"][i], "topik": self.df["label"][i], "kemiripan": float(skor[i])}
                for i in np.argsort(-skor)[:k]]

    def alat_istilah(self, teks):
        """Alat 3: mencatat istilah khas tiap topik yang muncul di teks."""
        t = teks.lower()
        temuan = {topik: [i for i in daftar if re.search(rf"(?<!\w){re.escape(i)}(?!\w)", t)] for topik, daftar in ISTILAH.items()}
        return {topik: i for topik, i in temuan.items() if i}

    # ---------- pemilih aksi ----------
    def pilih_aksi(self, pesan, memori):
        p = pesan.lower().strip()
        if len(p.split()) >= MIN_KATA:
            return "klasifikasi"
        if re.search(r"\b(mirip|serupa|sejenis)\b", p) and memori.get("abstrak"):
            return "cari_dari_memori"
        if re.search(r"\b(cari|carikan|referensi|contoh|penelitian|jurnal)\b", p):
            return "cari"
        return "bantuan"

    # ---------- menjalankan satu giliran ----------
    def jalankan(self, pesan, memori):
        """Mengembalikan dict: jawaban, aksi, langkah, status, topik, pilihan. Memori diperbarui di tempat."""
        aksi = self.pilih_aksi(pesan, memori)
        langkah = [f"Memilih aksi: **{aksi}**"]
        hasil = {"aksi": aksi, "langkah": langkah, "status": None, "topik": None, "pilihan": []}

        if aksi == "klasifikasi":
            memori["abstrak"] = pesan
            self._klasifikasi(pesan, hasil)
        elif aksi == "cari_dari_memori":
            langkah.append("Mengambil abstrak terakhir dari **memori**")
            hasil["jawaban"] = "**Penelitian yang mirip dengan abstrak terakhirmu:**\n\n" + self._referensi(memori["abstrak"], langkah, 5)
        elif aksi == "cari":
            hasil["jawaban"] = "**Hasil pencarian:**\n\n" + self._referensi(pesan, langkah)
        else:
            hasil["jawaban"] = BANTUAN
        return hasil

    def _klasifikasi(self, teks, hasil):
        langkah = hasil["langkah"]
        urutan = self.alat_klasifikasi(teks)
        (topik, p1), (kedua, p2) = urutan[:2]
        langkah.append(f"Alat klasifikasi ({self.model.nama}): " + ", ".join(f"{t} {p:.0%}" for t, p in urutan))
        istilah = self.alat_istilah(teks)
        langkah.append("Alat pemeriksa istilah: " + ("; ".join(f"{t}: {', '.join(i)}" for t, i in istilah.items()) or "tidak ada istilah bidang"))
        termirip = self.alat_cari(teks, 1)[0]["kemiripan"]
        lain = [t for t in istilah if t != topik]

        if not istilah and termirip < BATAS_TOPIK:
            hasil["status"] = "di luar topik"
            hasil["pilihan"] = ["Di luar topik"] + [t for t, _ in urutan]
            teks_hasil = ("### Mungkin di luar tiga topik saya\n"
                          "Tidak ada istilah bidang yang saya kenal dan hampir tidak ada penelitian serupa di data saya. "
                          f"Tebakan terdekat {topik} ({p1:.0%}), tetapi belum bisa dipercaya. Silakan tentukan sendiri.")
        elif p1 < BATAS_YAKIN or lain:
            hasil["status"] = "perlu keputusan"
            hasil["pilihan"] = list(dict.fromkeys([topik] + (lain or [kedua])))
            alasan = ("abstrak ini juga memuat istilah " + " dan ".join(f"{t} ({', '.join(istilah[t])})" for t in lain)
                      if lain else f"selisihnya tipis dengan {kedua} ({p2:.0%})")
            teks_hasil = f"### Perlu keputusanmu\nTebakan saya **{topik}** ({p1:.0%}), tetapi {alasan}. Apa tujuan utama penelitiannya?"
        else:
            hasil["status"] = "yakin"
            teks_hasil = f"### Topik: {topik}\nKeyakinan {p1:.0%}. Kandidat berikutnya {kedua} ({p2:.0%})."
        langkah.append(f"Keputusan: **{hasil['status']}**")
        hasil["topik"] = topik
        hasil["jawaban"] = teks_hasil + "\n\n**Penelitian yang mirip:**\n\n" + self._referensi(teks, langkah)

    def _referensi(self, teks, langkah, k=3):
        cocok = [h for h in self.alat_cari(teks, k) if h["kemiripan"] >= BATAS_MIRIP]
        langkah.append(f"Alat pencarian: {len(cocok)} penelitian cocok")
        if not cocok:
            return "Tidak ada penelitian yang cocok di data saya."
        return "\n".join(f"{n}. {h['sumber']} *({h['topik']}, kemiripan {h['kemiripan']:.2f})*" for n, h in enumerate(cocok, 1))
