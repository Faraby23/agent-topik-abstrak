"""Tampilan Streamlit untuk Agent Topik Abstrak Jurnal."""
import os
import urllib.request
import zipfile

import pandas as pd
import streamlit as st

from agent import BANTUAN, Agent, ModelCadangan, ModelIndoBERT

# ====== GANTI BARIS INI dengan "username/nama-repo" milikmu ======
REPO_GITHUB = "Faraby23/agent-topik-abstrak"
# =================================================================
URL_MODEL = f"https://github.com/{REPO_GITHUB}/releases/download/v1/model_indobert.zip"
FOLDER = os.path.dirname(os.path.abspath(__file__))
FOLDER_MODEL = os.path.join(FOLDER, "model_indobert")
ISI_MODEL = ("model.onnx", "tokenizer.json", "info.json")

CONTOH = {
    "Abstrak keamanan": "Penelitian ini menguji kerentanan sebuah aplikasi web terhadap serangan SQL injection dan menyusun rekomendasi perbaikan keamanannya.",
    "Cari yang mirip": "carikan yang mirip",
    "Abstrak dua bidang": "Penelitian ini membangun sistem deteksi intrusi jaringan berbasis machine learning untuk mengenali serangan pada lalu lintas data.",
    "Abstrak di luar topik": "Penelitian ini mengkaji pengaruh pemberian pupuk kandang terhadap pertumbuhan tanaman cabai rawit pada lahan kering selama tiga bulan pengamatan.",
    "Cari referensi": "carikan penelitian tentang prediksi harga saham",
}


def siapkan_model():
    """Mengunduh model dari GitHub Release jika belum ada di server."""
    if all(os.path.exists(os.path.join(FOLDER_MODEL, n)) for n in ISI_MODEL):
        return
    os.makedirs(FOLDER_MODEL, exist_ok=True)
    arsip = os.path.join(FOLDER_MODEL, "unduhan.zip")
    urllib.request.urlretrieve(URL_MODEL, arsip)
    with zipfile.ZipFile(arsip) as z:
        for nama in ISI_MODEL:
            z.extract(nama, FOLDER_MODEL)
    os.remove(arsip)


@st.cache_resource(show_spinner="Menyiapkan model, tunggu sebentar...")
def muat_agent():
    df = pd.read_csv(os.path.join(FOLDER, "dataset_agent.csv"))
    siapkan_model()
    return Agent(df, ModelIndoBERT(FOLDER_MODEL))


@st.cache_resource
def muat_cadangan():
    df = pd.read_csv(os.path.join(FOLDER, "dataset_agent.csv"))
    return Agent(df, ModelCadangan(df))


st.set_page_config(page_title="Agent Topik Abstrak Jurnal", page_icon="📚", layout="wide")
try:
    agent, masalah = muat_agent(), None
except Exception as e:
    agent, masalah = muat_cadangan(), f"{type(e).__name__}: {e}"

for kunci, awal in {"obrolan": [], "memori": {}, "riwayat": []}.items():
    st.session_state.setdefault(kunci, awal)
S = st.session_state


def kirim(pesan):
    hasil = agent.jalankan(pesan, S.memori)
    S.obrolan += [{"peran": "user", "teks": pesan}, {"peran": "assistant", "teks": hasil["jawaban"], "langkah": hasil["langkah"]}]
    if hasil["aksi"] == "klasifikasi":
        baris = {"abstrak": pesan, "topik": hasil["topik"], "status": hasil["status"]}
        if hasil["status"] != "yakin":
            baris["topik"] = "(belum diputuskan)"
        S.riwayat.append(baris)
        S.obrolan[-1].update(pilihan=hasil["pilihan"], baris=len(S.riwayat) - 1)


def putuskan(nomor, topik):
    S.obrolan[nomor]["pilihan"] = []
    S.obrolan[nomor]["teks"] += f"\n\n**Diputuskan pengguna: {topik}**"
    S.riwayat[S.obrolan[nomor]["baris"]].update(topik=topik, status="diputuskan pengguna")


def mulai_ulang():
    S.obrolan, S.memori, S.riwayat = [], {}, []


with st.sidebar:
    st.header("Coba contoh")
    for nama, teks in CONTOH.items():
        st.button(nama, on_click=kirim, args=(teks,), width="stretch")
    st.divider()
    st.caption(f"Model: **{agent.model.nama}**")
    st.caption(f"Data: {len(agent.df)} abstrak, 3 topik")
    st.button("Mulai ulang", on_click=mulai_ulang, width="stretch")

st.title("📚 Agent Topik Abstrak Jurnal")
st.caption("Menyortir abstrak berbahasa Indonesia ke topik Machine Learning, Jaringan Komputer, atau Keamanan Siber.")
if masalah:
    st.warning("Model IndoBERT belum bisa dimuat, jadi aplikasi memakai model cadangan TF-IDF. "
               f"Periksa REPO_GITHUB di app.py dan file model_indobert.zip di Release v1.\n\n`{masalah}`")

tab_agent, tab_riwayat = st.tabs(["Agent", f"Riwayat ({len(S.riwayat)})"])
with tab_agent:
    if not S.obrolan:
        st.chat_message("assistant").markdown(BANTUAN)
    for n, o in enumerate(S.obrolan):
        with st.chat_message(o["peran"]):
            st.markdown(o["teks"])
            if o.get("pilihan"):
                for kolom, topik in zip(st.columns(len(o["pilihan"])), o["pilihan"]):
                    kolom.button(topik, key=f"pilih-{n}-{topik}", on_click=putuskan, args=(n, topik), width="stretch")
            if o.get("langkah"):
                with st.expander("Lihat langkah agent"):
                    st.markdown("\n".join(f"{i}. {l}" for i, l in enumerate(o["langkah"], 1)))
with tab_riwayat:
    if S.riwayat:
        tabel = pd.DataFrame(S.riwayat)
        st.dataframe(tabel, width="stretch", hide_index=True)
        st.download_button("Unduh CSV", tabel.to_csv(index=False).encode("utf-8-sig"), "riwayat_topik.csv", "text/csv")
    else:
        st.info("Belum ada abstrak yang diklasifikasikan.")

if pesan := st.chat_input("Tempel abstrak atau tulis permintaan..."):
    if pesan.strip():
        kirim(pesan)
        st.rerun()
