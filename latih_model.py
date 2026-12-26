# Jalankan di Google Colab dengan GPU T4 (Runtime > Change runtime type > T4 GPU).
# Hasilnya model_indobert.zip untuk diunggah ke GitHub Release. Pengaturan pelatihan sama dengan UTS nomor 2.
import subprocess, sys
subprocess.run([sys.executable, "-m", "pip", "-q", "install", "onnx", "onnxruntime"], check=True)

import json, os, random, zipfile
import numpy as np, pandas as pd, torch, onnxruntime
from huggingface_hub import hf_hub_download
from onnxruntime.quantization import QuantType, quantize_dynamic
from transformers import AutoConfig, AutoTokenizer, BertForSequenceClassification, get_linear_schedule_with_warmup

MODEL_NAME = "indobenchmark/indobert-base-p1"
MAX_LEN, EPOCHS, BATCH, LR, SEED = 160, 8, 4, 3e-5, 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
device = "cuda" if torch.cuda.is_available() else "cpu"
print("Perangkat:", device)

# 1. Data
if not os.path.exists("dataset_agent.csv"):
    from google.colab import files
    print("Pilih file dataset_agent.csv")
    files.upload()
df = pd.read_csv("dataset_agent.csv")
LABELS = sorted(df["label"].unique())
print(len(df), "abstrak:", df["label"].value_counts().to_dict())

# 2. IndoBERT pra-latih (format bobot lama, jadi dimuat langsung dari file resminya)
tok = AutoTokenizer.from_pretrained(MODEL_NAME)
cfg = AutoConfig.from_pretrained(MODEL_NAME, num_labels=len(LABELS))
cfg._attn_implementation = "eager"
model = BertForSequenceClassification(cfg)
bobot = torch.load(hf_hub_download(MODEL_NAME, "pytorch_model.bin"), map_location="cpu", weights_only=False)
bobot = {k.removeprefix("bert."): v for k, v in bobot.items() if not k.startswith("cls.")}
hilang = model.bert.load_state_dict(bobot, strict=False).missing_keys
assert not [k for k in hilang if "position_ids" not in k], f"Bobot IndoBERT tidak lengkap: {hilang}"
model.to(device)

# 3. Fine-tuning
y = torch.tensor([LABELS.index(l) for l in df["label"]])
enc = tok(df["teks"].tolist(), truncation=True, max_length=MAX_LEN, padding=True, return_tensors="pt")
optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
jadwal = get_linear_schedule_with_warmup(optimizer, 0, EPOCHS * ((len(df) + BATCH - 1) // BATCH))
model.train()
for epoch in range(EPOCHS):
    total = 0
    for idx in torch.randperm(len(df)).split(BATCH):
        loss = model(**{k: v[idx].to(device) for k, v in enc.items()}, labels=y[idx].to(device)).loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step(); jadwal.step(); optimizer.zero_grad()
        total += loss.item() * len(idx)
    print(f"epoch {epoch + 1}/{EPOCHS}, loss={total / len(df):.4f}")
model.to("cpu").eval()

# 4. Simpan ke ONNX agar ringan di Streamlit
class Pembungkus(torch.nn.Module):
    def __init__(self, m):
        super().__init__(); self.m = m
    def forward(self, input_ids, attention_mask):
        return self.m(input_ids=input_ids, attention_mask=attention_mask).logits

contoh = tok("contoh kalimat untuk ekspor model", return_tensors="pt")
sumbu = {"input_ids": {0: "b", 1: "n"}, "attention_mask": {0: "b", 1: "n"}}
torch.onnx.export(Pembungkus(model).eval(), (contoh["input_ids"], contoh["attention_mask"]), "model_penuh.onnx",
                  input_names=["input_ids", "attention_mask"], output_names=["logits"],
                  dynamic_axes=sumbu, opset_version=17, dynamo=False)
quantize_dynamic("model_penuh.onnx", "model_ringan.onnx", weight_type=QuantType.QInt8)

# 5. Uji: enam abstrak baru dari UTS, lalu bandingkan model asli dengan versi ONNX
UJI = [
    ("Penelitian ini mengembangkan model convolutional neural network untuk mengklasifikasikan jenis sampah organik dan anorganik dari foto, lalu menguji akurasinya pada data uji.", "Machine Learning"),
    ("Penelitian ini mengukur throughput, delay, dan packet loss jaringan Wi-Fi di sebuah perpustakaan kampus untuk menilai kualitas layanan pada jam sibuk.", "Jaringan Komputer"),
    ("Penelitian ini menguji kerentanan sebuah aplikasi web terhadap serangan SQL injection dan menyusun rekomendasi perbaikan keamanannya.", "Keamanan Siber"),
    ("Penelitian ini memprediksi harga beras bulanan dengan model long short-term memory berdasarkan data historis lima tahun.", "Machine Learning"),
    ("Penelitian ini merancang konfigurasi VLAN dan manajemen bandwidth pada router untuk membagi jaringan di sebuah laboratorium komputer.", "Jaringan Komputer"),
    ("Aplikasi enkripsi file.", "Keamanan Siber"),
]
def softmax(z):
    e = np.exp(z - z.max(-1, keepdims=True)); return e / e.sum(-1, keepdims=True)
def prob_asli(t):
    i = tok(t, return_tensors="pt", truncation=True, max_length=MAX_LEN)
    with torch.no_grad():
        return softmax(model(input_ids=i["input_ids"], attention_mask=i["attention_mask"]).logits.numpy())[0]
def prob_onnx(sesi, t):
    i = tok(t, return_tensors="np", truncation=True, max_length=MAX_LEN)
    return softmax(sesi.run(None, {k: i[k].astype(np.int64) for k in ("input_ids", "attention_mask")})[0])[0]

semua = df["teks"].tolist() + [t for t, _ in UJI]
asli = np.array([prob_asli(t) for t in semua])
for kandidat in ("model_ringan.onnx", "model_penuh.onnx"):      # versi ringan dipakai hanya jika hasilnya sama
    sesi = onnxruntime.InferenceSession(kandidat, providers=["CPUExecutionProvider"])
    hasil = np.array([prob_onnx(sesi, t) for t in semua])
    sama = int((hasil.argmax(1) == asli.argmax(1)).sum()); beda = float(abs(hasil - asli).max())
    print(f"{kandidat}: {sama} dari {len(semua)} prediksi sama, beda probabilitas terbesar {beda:.3f}")
    if sama == len(semua) and beda < 0.15:
        break
else:
    raise SystemExit("Hasil ONNX berbeda dari model asli. Jangan dipakai, kirim keluaran ini ke Claude.")
baru = [LABELS[k] for k in hasil[len(df):].argmax(1)]
for (t, l), p in zip(UJI, baru):
    print("BENAR" if p == l else "SALAH", "|", p, "|", t[:70])
print("Abstrak baru benar:", sum(p == l for (_, l), p in zip(UJI, baru)), "dari", len(UJI))

# 6. Bungkus dan unduh
tok.backend_tokenizer.save("tokenizer.json")
json.dump({"model": MODEL_NAME, "label": LABELS, "max_len": MAX_LEN, "berkas": kandidat}, open("info.json", "w"))
with zipfile.ZipFile("model_indobert.zip", "w", zipfile.ZIP_DEFLATED) as z:
    z.write(kandidat, "model.onnx"); z.write("tokenizer.json"); z.write("info.json")
print("Selesai: model_indobert.zip,", os.path.getsize("model_indobert.zip") // 2**20, "MB")
try:
    from google.colab import files
    files.download("model_indobert.zip")
except ImportError:
    pass
