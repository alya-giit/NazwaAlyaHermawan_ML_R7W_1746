from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Prediksi Tier Speedrun Subway Surfers",
    page_icon="🏆",
    layout="wide",
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "subsurf_tier_pipeline.pkl"
CSV_PATH = BASE_DIR / "subsurf.csv"

CATEGORIES = [
    "All Powerups",
    "Any%",
    "Coins",
    "Mystery Hurdles",
    "Mystery box",
    "Obtain Item",
    "Score (x38-)",
    "Score (x39+)",
]

PLATFORMS = ["Android", "iOS", "Web", "Windows Phone"]


@st.cache_resource
def load_model_pipeline(model_file: Path):
    if not model_file.exists():
        return None
    return joblib.load(model_file)


@st.cache_data
def load_subsurf_data(csv_file: Path):
    if not csv_file.exists():
        return None
    df = pd.read_csv(csv_file)
    if "place" in df.columns:
        df["is_top_tier"] = (df["place"] <= 100).astype(int)
    return df


pipeline = load_model_pipeline(MODEL_PATH)
df_subsurf = load_subsurf_data(CSV_PATH)

st.title("Prediksi Tier Peringkat Speedrun Subway Surfers")
st.write(
    "Aplikasi klasifikasi peluang masuk **Top 100 Tier (`place ≤ 100`)** menggunakan "
    "*pipeline* machine learning tersimpan berdasarkan kategori *run*, platform, waktu tempuh, dan usia akun."
)

if pipeline is None:
    st.error(
        f"File `{MODEL_PATH.name}` tidak ditemukan di folder `{BASE_DIR}`. "
        "Pastikan file pipeline hasil ekspor dari Google Colab sudah diletakkan di folder yang sama dengan `app.py`."
    )
    st.stop()

cat_options = (
    sorted(df_subsurf["cat_name"].dropna().astype(str).unique().tolist())
    if df_subsurf is not None and "cat_name" in df_subsurf.columns
    else CATEGORIES
)
plat_options = (
    sorted(df_subsurf["platform_name"].dropna().astype(str).unique().tolist())
    if df_subsurf is not None and "platform_name" in df_subsurf.columns
    else PLATFORMS
)

tab1, tab2 = st.tabs(["🎯 Prediksi Tier", "📈 Statistik Dataset"])

with tab1:
    left_col, right_col = st.columns([1.1, 1], gap="large")

    with left_col:
        st.subheader("Masukkan Data Speedrun")
        with st.form("form_prediksi_tier"):
            cat_name = st.selectbox("Kategori Run (`cat_name`)", options=cat_options)
            platform_name = st.selectbox("Platform (`platform_name`)", options=plat_options)
            speedrun_time = st.number_input(
                "Waktu Tempuh / Speedrun Time (detik)",
                min_value=0.1,
                max_value=20000.0,
                value=15.867,
                step=0.1,
            )
            account_age_days = st.number_input(
                "Usia Akun Saat Submit (hari)",
                min_value=0,
                max_value=5000,
                value=30,
                step=1,
            )
            btn_prediksi = st.form_submit_button("Jalankan Prediksi", type="primary")

    with right_col:
        st.subheader("Hasil Prediksi")
        if btn_prediksi:
            clean_time = float(max(speedrun_time, 0.0))
            log_time = float(np.log1p(clean_time))

            X_input = pd.DataFrame(
                [
                    {
                        "cat_name": str(cat_name),
                        "platform_name": str(platform_name),
                        "speedrun_time": clean_time,
                        "log_speedrun_time": log_time,
                        "account_age_days": int(account_age_days),
                    }
                ]
            )

            pred = int(pipeline.predict(X_input)[0])
            proba_top100 = (
                float(pipeline.predict_proba(X_input)[0][1])
                if hasattr(pipeline, "predict_proba")
                else None
            )

            if pred == 1:
                st.success("**Hasil: Top 100 Tier (`place ≤ 100`)**")
            else:
                st.warning("**Hasil: Non-Top 100 Tier (`place > 100`)**")

            if proba_top100 is not None:
                st.metric("Probabilitas Top 100 Tier", f"{proba_top100 * 100:.2f}%")
                st.progress(min(max(proba_top100, 0.0), 1.0))

            if df_subsurf is not None and {"cat_name", "speedrun_time"}.issubset(df_subsurf.columns):
                subset = df_subsurf[df_subsurf["cat_name"] == cat_name]["speedrun_time"].dropna()
                if not subset.empty:
                    median_cat = float(subset.median())
                    st.info(
                        f"Median waktu kategori **{cat_name}** pada dataset adalah **{median_cat:.3f} detik** "
                        f"(waktu yang Anda masukkan: **{clean_time:.3f} detik**)."
                    )

            st.caption(
                "Catatan: Prediksi bersifat estimasi berbasis pola data historis dan memiliki batasan "
                "karena tidak memuat detail item/hoverboard in-game."
            )
        else:
            st.info("Atur input di panel kiri lalu klik **Jalankan Prediksi**.")

with tab2:
    st.subheader("Ringkasan Data `subsurf.csv`")
    if df_subsurf is None:
        st.warning(
            f"File `{CSV_PATH.name}` tidak ditemukan di folder `{BASE_DIR}`. "
            "Tab Prediksi Tier tetap bisa digunakan selama `subsurf_tier_pipeline.pkl` tersedia."
        )
    else:
        c1, c2, c3 = st.columns(3)
        c1.metric("Total Baris", f"{len(df_subsurf):,}")
        if "is_top_tier" in df_subsurf.columns:
            c2.metric("Persentase Top 100", f"{df_subsurf['is_top_tier'].mean() * 100:.2f}%")
        if "speedrun_time" in df_subsurf.columns:
            c3.metric("Median Waktu (dtk)", f"{df_subsurf['speedrun_time'].median():.3f}")

        if {"cat_name", "speedrun_time"}.issubset(df_subsurf.columns):
            tabel_cat = (
                df_subsurf.groupby("cat_name", as_index=False)["speedrun_time"]
                .agg(jumlah="count", rata_rata="mean", median="median")
                .sort_values("jumlah", ascending=False)
            )
            st.dataframe(tabel_cat, use_container_width=True, hide_index=True)
        