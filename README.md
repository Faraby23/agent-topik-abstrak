# Agent Topik Abstrak Jurnal

Agent NLP yang menyortir abstrak jurnal berbahasa Indonesia ke tiga topik: **Machine Learning**, **Jaringan Komputer**, dan **Keamanan Siber**. Proyek UAS NLP (CPMK0503), lanjutan dari desain UTS.

## Yang bisa dilakukan agent

1. **Memilih aksi** dari pesan pengguna: mengklasifikasikan abstrak, mencari referensi, mencari yang mirip dengan abstrak sebelumnya, atau memberi bantuan.
2. **Memakai tiga alat**: klasifikasi (IndoBERT), pemeriksa istilah bidang, dan pencarian penelitian mirip (TF-IDF dan cosine similarity).
3. **Mengingat** abstrak terakhir dalam satu sesi.
4. **Meminta keputusan pengguna** saat model ragu, abstrak memuat istilah dua bidang, atau abstrak mungkin di luar tiga topik.

Setiap jawaban punya bagian "Lihat langkah agent" yang menampilkan aksi, alat, dan skor yang dipakai.

## Isi repositori

| Berkas | Isi |
|---|---|
| `app.py` | Tampilan Streamlit |
| `agent.py` | Pemilih aksi, alat, memori, dan aturan keputusan |
| `latih_model.py` | Fine-tuning IndoBERT di Google Colab, menghasilkan `model_indobert.zip` |
| `dataset_agent.csv` | 30 abstrak (10 per topik) beserta sumbernya |
| `requirements.txt` | Daftar pustaka |

File model lebih besar dari batas 100 MB per file di repositori GitHub, jadi disimpan di **Releases** dengan tag `v1` dan diunduh otomatis saat aplikasi pertama kali berjalan.

## Menjalankan di komputer sendiri

```
pip install -r requirements.txt
streamlit run app.py
```

## Model dan hasil evaluasi

- Model: `indobenchmark/indobert-base-p1` (124,4 juta parameter), fine-tuning 8 epoch, batch 4, learning rate 3e-5, panjang maksimum 160 token.
- Evaluasi UTS dengan 5-fold cross-validation pada 30 abstrak: accuracy 0,867 ± 0,075 dan macro-F1 0,858 ± 0,080 (26 dari 30 benar).
- Pembanding TF-IDF + Logistic Regression: accuracy 0,867. Tebakan mayoritas: 0,333.

## Keterbatasan

- Data hanya 30 abstrak dan dilabeli satu orang, jadi hasil tidak bisa digeneralisasi.
- Pada data sekecil ini IndoBERT setara dengan metode kata kunci, belum lebih baik.
- Deteksi "di luar topik" memakai daftar istilah dan ambang kemiripan. Pada 20 abstrak contoh, 9 dari 10 abstrak luar topik tertandai dan 2 dari 10 abstrak dalam topik ikut tertandai.

## Pernyataan penggunaan GenAI

| Bagian | Dibantu GenAI? | Alat |
|---|---|---|
| Ide, tema, dan dataset | Sebagian (lihat notebook UTS) | Claude |
| Kode aplikasi, agent, dan pelatihan | Ya, sebagian besar | Claude |
| Pelatihan model, pengujian, dan deploy | Dijalankan sendiri oleh mahasiswa | - |

## Pustaka

- Wilie, B., dkk. (2020). *IndoNLU: Benchmark and Resources for Evaluating Indonesian Natural Language Understanding.* AACL-IJCNLP.
- Devlin, J., dkk. (2019). *BERT: Pre-training of Deep Bidirectional Transformers.* NAACL-HLT.
