
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import streamlit as st

# ==========================================
# 1. PENGATURAN HALAMAN
# ==========================================

st.set_page_config(
    page_title="Prediksi Tier Speedrun Subway Surfers",
    page_icon="🏆",
    layout="wide",
)

# ==========================================
# 2. LOKASI FILE
# ==========================================

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "subsurf_tier_pipeline.pkl"
CSV_PATH = BASE_DIR / "subsurf.csv"

# ==========================================
# 3. KATEGORI SPEEDRUN
# ==========================================

CATEGORY_LABELS = {
    "All Powerups": "Semua Power-Up (All Powerups)",
    "Any%": "Mode Bebas (Any%)",
    "Coins": "Mengumpulkan Koin (Coins)",
    "Mystery Hurdles": "Rintangan Misterius (Mystery Hurdles)",
    "Mystery box": "Kotak Misteri (Mystery box)",
    "Obtain Item": "Mendapatkan Item (Obtain Item)",
    "Score (x38-)": "Skor (Score (x38-))",
    "Score (x39+)": "Skor (Score (x39+))",
}

CATEGORIES = list(CATEGORY_LABELS.keys())

PLATFORMS = [
    "Android",
    "iOS",
    "Web",
    "Windows Phone",
]

# ==========================================
# 4. MEMUAT MODEL MACHINE LEARNING
# ==========================================

@st.cache_resource
def load_model_pipeline(model_file: Path):
    if not model_file.exists():
        return None

    return joblib.load(model_file)


# ==========================================
# 5. MEMUAT DATASET
# ==========================================

@st.cache_data
def load_subsurf_data(csv_file: Path):
    if not csv_file.exists():
        return None

    df = pd.read_csv(csv_file)

    if "place" in df.columns:
        df["is_top_tier"] = (
            df["place"] <= 100
        ).astype(int)

    return df


pipeline = load_model_pipeline(MODEL_PATH)
df_subsurf = load_subsurf_data(CSV_PATH)

# ==========================================
# 6. JUDUL DAN DESKRIPSI APLIKASI
# ==========================================

st.title("🏆 Prediksi Tier Speedrun Subway Surfers")

st.write(
    """
    Aplikasi ini digunakan untuk memprediksi peluang
    seorang pemain masuk ke dalam **Top 100 Tier**
    berdasarkan data speedrun Subway Surfers.

    Prediksi menggunakan metode Machine Learning
    berdasarkan kategori speedrun, platform, waktu tempuh,
    dan usia akun.
    """
)

st.divider()

# ==========================================
# 7. PEMERIKSAAN FILE MODEL
# ==========================================

if pipeline is None:
    st.error(
        f"File model `{MODEL_PATH.name}` tidak ditemukan. "
        "Pastikan file model berada dalam folder yang sama "
        "dengan app.py."
    )
    st.stop()

# ==========================================
# 8. PILIHAN KATEGORI DAN PLATFORM
# ==========================================

cat_options = (
    sorted(
        df_subsurf["cat_name"]
        .dropna()
        .astype(str)
        .unique()
        .tolist()
    )
    if df_subsurf is not None
    and "cat_name" in df_subsurf.columns
    else CATEGORIES
)

plat_options = (
    sorted(
        df_subsurf["platform_name"]
        .dropna()
        .astype(str)
        .unique()
        .tolist()
    )
    if df_subsurf is not None
    and "platform_name" in df_subsurf.columns
    else PLATFORMS
)

# ==========================================
# 9. TAB APLIKASI
# ==========================================

tab1, tab2 = st.tabs(
    [
        "🎯 Prediksi Tier",
        "📊 Statistik Dataset"
    ]
)

# ==========================================
# TAB 1: PREDIKSI TIER
# ==========================================

with tab1:

    left_col, right_col = st.columns(
        [1.1, 1],
        gap="large"
    )

    with left_col:

        st.subheader("Masukkan Data Speedrun")

        st.write(
            "Silakan masukkan informasi speedrun "
            "yang ingin diprediksi."
        )

        with st.form("form_prediksi_tier"):

            # Pilihan kategori
            cat_name = st.selectbox(
                "Kategori Speedrun",
                options=cat_options,
                format_func=lambda x: CATEGORY_LABELS.get(x, x)
            )

            # Pilihan platform
            platform_name = st.selectbox(
                "Platform Permainan",
                options=plat_options
            )

            # Waktu speedrun
            speedrun_time = st.number_input(
                "Waktu Penyelesaian (detik)",
                min_value=0.1,
                max_value=20000.0,
                value=15.867,
                step=0.1,
                help="Masukkan waktu yang diperlukan untuk menyelesaikan speedrun dalam detik."
            )

            # Usia akun
            account_age_days = st.number_input(
                "Usia Akun Saat Pengiriman (hari)",
                min_value=0,
                max_value=5000,
                value=30,
                step=1,
                help="Masukkan usia akun pemain dalam satuan hari."
            )

            # Tombol prediksi
            btn_prediksi = st.form_submit_button(
                "🔍 Jalankan Prediksi",
                type="primary",
                use_container_width=True
            )

    # ======================================
    # HASIL PREDIKSI
    # ======================================

    with right_col:

        st.subheader("Hasil Prediksi")

        if btn_prediksi:

            # Persiapan data input
            clean_time = float(
                max(speedrun_time, 0.0)
            )

            log_time = float(
                np.log1p(clean_time)
            )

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

            # Proses prediksi
            pred = int(
                pipeline.predict(X_input)[0]
            )

            # Menghitung probabilitas kelas Top 100
            proba_top100 = None

            if hasattr(pipeline, "predict_proba"):
                probabilities = pipeline.predict_proba(X_input)[0]

                if hasattr(pipeline, "classes_"):
                    classes = list(pipeline.classes_)

                    if 1 in classes:
                        proba_top100 = float(
                            probabilities[classes.index(1)]
                        )

            st.markdown("### Hasil Klasifikasi")

            if pred == 1:

                st.success(
                    "🏆 **Top 100 Tier**\n\n"
                    "Pemain diprediksi masuk dalam "
                    "peringkat 100 besar."
                )

            else:

                st.warning(
                    "Belum masuk Top 100 Tier\n\n"
                    "Pemain diprediksi berada di luar "
                    "peringkat 100 besar."
                )

            # Probabilitas prediksi
            if proba_top100 is not None:

                st.metric(
                    "Probabilitas Masuk Top 100",
                    f"{proba_top100 * 100:.2f}%"
                )

                st.progress(
                    min(
                        max(proba_top100, 0.0),
                        1.0
                    )
                )

            # Perbandingan median waktu kategori
            if (
                df_subsurf is not None
                and {
                    "cat_name",
                    "speedrun_time"
                }.issubset(df_subsurf.columns)
            ):

                subset = df_subsurf[
                    df_subsurf["cat_name"] == cat_name
                ]["speedrun_time"].dropna()

                if not subset.empty:

                    median_cat = float(
                        subset.median()
                    )

                    display_category = CATEGORY_LABELS.get(
                        cat_name,
                        cat_name
                    )

                    st.info(
                        f"**Informasi Kategori: {display_category}**\n\n"
                        f"Median waktu berdasarkan dataset: "
                        f"**{median_cat:.3f} detik**.\n\n"
                        f"Waktu yang dimasukkan: "
                        f"**{clean_time:.3f} detik**."
                    )

            # Catatan aplikasi
            st.caption(
                "Catatan: Hasil prediksi merupakan estimasi "
                "berdasarkan pola data historis. Hasil dapat "
                "memiliki keterbatasan karena tidak memuat "
                "seluruh detail permainan seperti item "
                "dan hoverboard."
            )

        else:

            st.info(
                "Silakan isi data speedrun pada panel sebelah kiri, "
                "kemudian klik tombol Jalankan Prediksi."
            )

# ==========================================
# TAB 2: STATISTIK DATASET
# ==========================================

with tab2:

    st.subheader("Ringkasan Dataset Subway Surfers")

    if df_subsurf is None:

        st.warning(
            f"File `{CSV_PATH.name}` tidak ditemukan. "
            "Pastikan file dataset berada dalam folder "
            "yang sama dengan app.py."
        )

    else:

        # Statistik utama
        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Total Data Speedrun",
            f"{len(df_subsurf):,}"
        )

        if "is_top_tier" in df_subsurf.columns:

            c2.metric(
                "Persentase Top 100",
                f"{df_subsurf['is_top_tier'].mean() * 100:.2f}%"
            )

        if "speedrun_time" in df_subsurf.columns:

            c3.metric(
                "Median Waktu Speedrun",
                f"{df_subsurf['speedrun_time'].median():.3f} detik"
            )

        st.divider()

        # Statistik berdasarkan kategori
        if {
            "cat_name",
            "speedrun_time"
        }.issubset(df_subsurf.columns):

            st.subheader(
                "Statistik Waktu Berdasarkan Kategori"
            )

            tabel_cat = (
                df_subsurf.groupby(
                    "cat_name",
                    as_index=False
                )["speedrun_time"]
                .agg(
                    jumlah="count",
                    rata_rata="mean",
                    median="median"
                )
                .sort_values(
                    "jumlah",
                    ascending=False
                )
            )

            # Mengubah nama kategori pada tampilan tabel
            tabel_cat["cat_name"] = (
                tabel_cat["cat_name"]
                .map(
                    lambda x: CATEGORY_LABELS.get(x, x)
                )
            )

            tabel_cat = tabel_cat.rename(
                columns={
                    "cat_name": "Kategori Speedrun",
                    "jumlah": "Jumlah Data",
                    "rata_rata": "Rata-rata Waktu (detik)",
                    "median": "Median Waktu (detik)"
                }
            )

            st.dataframe(
                tabel_cat,
                use_container_width=True,
                hide_index=True
            )

        # Informasi dataset
        st.divider()

        st.subheader("Informasi Dataset")

        st.write(
            f"Jumlah kolom dataset: **{len(df_subsurf.columns)}**"
        )

        st.write(
            f"Jumlah baris dataset: **{len(df_subsurf):,}**"
        )

        with st.expander("Lihat Data Dataset"):

            st.dataframe(
                df_subsurf,
                use_container_width=True,
                hide_index=True
            )

# ==========================================
# 10. FOOTER
# ==========================================

st.divider()

st.caption(
    "Prediksi Tier Speedrun Subway Surfers | "
    "Machine Learning Classification"
)
