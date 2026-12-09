
import streamlit as st
import pandas as pd
import numpy as np
import os
import html

from pathlib import Path
from sentence_transformers import SentenceTransformer


# ==========================================
# 1. KONFIGURASI APLIKASI
# ==========================================

st.set_page_config(
    page_title="GameFit AI",
    page_icon="🎮",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent

GAMES_PATH = BASE_DIR / "dataset" / "processed" / "games_master.csv"
GPUS_PATH = BASE_DIR / "dataset" / "processed" / "gpus_clean.csv"
EMBEDDINGS_PATH = BASE_DIR / "models" / "game_embeddings.npy"
MODEL_PATH = BASE_DIR / "models" / "sentence_bert"
OUTPUT_DIR = BASE_DIR / "output"


# ==========================================
# 2. MEMUAT DATASET DAN MODEL
# ==========================================

@st.cache_data
def load_datasets():
    games = pd.read_csv(GAMES_PATH)
    gpus = pd.read_csv(GPUS_PATH)
    embeddings = np.load(EMBEDDINGS_PATH)

    games = games.reset_index(drop=True)

    return games, gpus, embeddings


@st.cache_resource
def load_sentence_model():
    return SentenceTransformer(str(MODEL_PATH))


try:
    games_master, gpus_clean, game_embeddings = load_datasets()

    games_master["genre"] = (
    games_master["genre"]
    .fillna("")
    .astype(str)
    .apply(html.unescape)
    )

    model = load_sentence_model()

except Exception as e:
    st.error(f"Gagal memuat dataset atau model: {e}")
    st.stop()


# Pastikan jumlah game dan embedding sesuai
if len(games_master) != len(game_embeddings):
    st.error(
        "Jumlah data game tidak sama dengan jumlah embedding. "
        "Periksa kembali urutan dataset dan embedding."
    )
    st.stop()


# ==========================================
# 3. FUNGSI MEMBUAT PROFIL PENGGUNA
# ==========================================

def create_user_profile(selected_genres, favorite_games):

    profile_parts = []

    if selected_genres:
        profile_parts.append(
            "Genre yang disukai: " +
            ", ".join(selected_genres)
        )

    for favorite in favorite_games:
        matching_rows = games_master[
            games_master["name"] == favorite
        ]

        if not matching_rows.empty:
            game_text = matching_rows.iloc[0]["game_text"]

            if pd.notna(game_text):
                profile_parts.append(str(game_text))

    return ". ".join(profile_parts)


# ==========================================
# 4. FUNGSI REKOMENDASI DAN HARDWARE
# ==========================================

def recommend_games(
    selected_genres,
    favorite_games,
    user_gpu_benchmark,
    user_ram_gb,
    top_n
):

    # Membuat profil pengguna
    user_profile = create_user_profile(
        selected_genres,
        favorite_games
    )

    if not user_profile.strip():
        return None

    # Membuat embedding profil pengguna
    user_embedding = model.encode(
        [user_profile],
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    # Menghitung cosine similarity
    similarity_scores = (
        game_embeddings @ user_embedding[0]
    )

    results = games_master.copy()

    results["similarity_score"] = similarity_scores

    # Mengeluarkan game favorit dari hasil rekomendasi
    keep_mask = ~results["name"].isin(favorite_games)

    results = results.loc[keep_mask].copy()

    # Pemeriksaan kebutuhan minimum GPU dan RAM
    min_gpu = pd.to_numeric(
        results["min_gpu_g3d"],
        errors="coerce"
    )

    min_ram = pd.to_numeric(
        results["min_ram_gb"],
        errors="coerce"
    )

    results["gpu_status"] = "Tidak diketahui"
    results["ram_status"] = "Tidak diketahui"

    gpu_known = min_gpu.notna()
    ram_known = min_ram.notna()

    results.loc[
        gpu_known & (user_gpu_benchmark >= min_gpu),
        "gpu_status"
    ] = "Memenuhi"

    results.loc[
        gpu_known & (user_gpu_benchmark < min_gpu),
        "gpu_status"
    ] = "Tidak memenuhi"

    results.loc[
        ram_known & (user_ram_gb >= min_ram),
        "ram_status"
    ] = "Memenuhi"

    results.loc[
        ram_known & (user_ram_gb < min_ram),
        "ram_status"
    ] = "Tidak memenuhi"

    # CPU belum diverifikasi otomatis
    results["cpu_status"] = "Belum diverifikasi"

    # Menentukan status hardware
    results["recommendation_status"] = "Perlu pemeriksaan"

    both_meet = (
        (results["gpu_status"] == "Memenuhi") &
        (results["ram_status"] == "Memenuhi")
    )

    any_fail = (
        (results["gpu_status"] == "Tidak memenuhi") |
        (results["ram_status"] == "Tidak memenuhi")
    )

    results.loc[
        both_meet,
        "recommendation_status"
    ] = "Direkomendasikan"

    results.loc[
        any_fail,
        "recommendation_status"
    ] = "Tidak memenuhi spesifikasi"

    # Mengurutkan hasil rekomendasi
    priority = {
        "Direkomendasikan": 1,
        "Perlu pemeriksaan": 2,
        "Tidak memenuhi spesifikasi": 3
    }

    results["status_priority"] = (
        results["recommendation_status"].map(priority)
    )

    results = results.sort_values(
        by=["status_priority", "similarity_score"],
        ascending=[True, False]
    )

    return results.head(top_n).reset_index(drop=True)


# ==========================================
# 5. TAMPILAN JUDUL APLIKASI
# ==========================================

st.title("🎮 GameFit AI")

st.subheader("PC & Laptop Game Recommendation System")

st.write(
    "Temukan rekomendasi game berdasarkan genre, "
    "game favorit, dan spesifikasi PC atau laptop kamu."
)

st.divider()


# ==========================================
# 6. INPUT PREFERENSI GAME
# ==========================================

st.header("1. Preferensi Game")

# Mengambil daftar genre dari dataset
all_genres = set()

for genre_value in games_master["genre"].dropna():
    for genre in str(genre_value).split(","):
        genre = genre.strip()

        if genre:
            all_genres.add(genre)

genre_options = sorted(all_genres)

selected_genres = st.multiselect(
    "Pilih genre game yang kamu sukai",
    options=genre_options,
    placeholder="Pilih satu atau beberapa genre"
)

game_options = sorted(
    games_master["name"].dropna().astype(str).unique().tolist()
)

favorite_games = st.multiselect(
    "Pilih game favorit kamu",
    options=game_options,
    placeholder="Cari dan pilih game favorit"
)


# ==========================================
# 7. INPUT SPESIFIKASI HARDWARE
# ==========================================

st.divider()

st.header("2. Spesifikasi PC / Laptop")

# GPU
gpu_options = sorted(
    gpus_clean["name"].dropna().astype(str).unique().tolist()
)

selected_gpu = st.selectbox(
    "Pilih GPU yang kamu gunakan",
    options=gpu_options,
    index=None,
    placeholder="Cari nama GPU"
)

# CPU
user_cpu = st.text_input(
    "Masukkan nama CPU",
    placeholder="Contoh: Intel Core i5-12400F"
)

# RAM
user_ram = st.number_input(
    "Masukkan kapasitas RAM (GB)",
    min_value=1,
    max_value=256,
    value=8,
    step=1
)


# ==========================================
# 8. PENGATURAN JUMLAH REKOMENDASI
# ==========================================

st.divider()

st.header("3. Pengaturan Rekomendasi")

top_n = st.slider(
    "Jumlah game yang ingin ditampilkan",
    min_value=5,
    max_value=20,
    value=10
)


# ==========================================
# 9. TOMBOL PROSES REKOMENDASI
# ==========================================

if st.button(
    "Cari Rekomendasi Game",
    type="primary",
    use_container_width=True
):

    if not selected_genres and not favorite_games:
        st.warning(
            "Pilih minimal satu genre atau satu game favorit."
        )

    elif selected_gpu is None:
        st.warning("Silakan pilih GPU terlebih dahulu.")

    elif not user_cpu.strip():
        st.warning("Silakan masukkan nama CPU.")

    else:

        gpu_row = gpus_clean[
            gpus_clean["name"] == selected_gpu
        ]

        if gpu_row.empty:
            st.error("GPU tidak ditemukan dalam dataset.")

        else:

            user_gpu_benchmark = pd.to_numeric(
                gpu_row.iloc[0]["g3d_mark"],
                errors="coerce"
            )

            if pd.isna(user_gpu_benchmark):
                st.error("Benchmark GPU tidak tersedia.")

            else:

                with st.spinner(
                    "Sedang mencari rekomendasi game..."
                ):

                    final_results = recommend_games(
                        selected_genres=selected_genres,
                        favorite_games=favorite_games,
                        user_gpu_benchmark=float(
                            user_gpu_benchmark
                        ),
                        user_ram_gb=user_ram,
                        top_n=top_n
                    )

                if final_results is None or final_results.empty:
                    st.warning(
                        "Tidak ditemukan hasil rekomendasi."
                    )

                else:

                    st.success(
                        "Rekomendasi game berhasil dibuat!"
                    )

                    st.divider()

                    # Informasi spesifikasi pengguna
                    st.header("Spesifikasi Pengguna")

                    col1, col2, col3 = st.columns(3)

                    col1.metric(
                        "GPU",
                        selected_gpu
                    )

                    col2.metric(
                        "GPU Benchmark",
                        f"{int(user_gpu_benchmark):,}"
                    )

                    col3.metric(
                        "RAM",
                        f"{user_ram} GB"
                    )

                    st.caption(
                        f"CPU: {user_cpu} — belum diverifikasi "
                        "secara otomatis."
                    )

                    # Ringkasan rekomendasi
                    st.divider()

                    st.header("4. Hasil Rekomendasi")

                    total_recommended = (
                        final_results["recommendation_status"]
                        == "Direkomendasikan"
                    ).sum()

                    total_check = (
                        final_results["recommendation_status"]
                        == "Perlu pemeriksaan"
                    ).sum()

                    total_not_meet = (
                        final_results["recommendation_status"]
                        == "Tidak memenuhi spesifikasi"
                    ).sum()

                    col1, col2, col3 = st.columns(3)

                    col1.metric(
                        "Direkomendasikan",
                        int(total_recommended)
                    )

                    col2.metric(
                        "Perlu Pemeriksaan",
                        int(total_check)
                    )

                    col3.metric(
                        "Tidak Memenuhi",
                        int(total_not_meet)
                    )

                    # Tabel rekomendasi
                    display_columns = [
                        "name",
                        "genre",
                        "similarity_score",
                        "gpu_status",
                        "ram_status",
                        "cpu_status",
                        "recommendation_status"
                    ]

                    display_results = final_results[
                        display_columns
                    ].copy()

                    display_results["similarity_score"] = (
                        display_results["similarity_score"].round(4)
                    )

                    st.dataframe(
                        display_results,
                        use_container_width=True,
                        hide_index=True
                    )

                    st.caption(
                        "Similarity score menunjukkan kemiripan "
                        "profil pengguna dengan informasi game, "
                        "bukan persentase akurasi."
                    )

                    # Simpan hasil ke CSV
                    os.makedirs(
                        OUTPUT_DIR,
                        exist_ok=True
                    )

                    output_path = (
                        OUTPUT_DIR / "final_recommendations.csv"
                    )

                    final_results.to_csv(
                        output_path,
                        index=False
                    )

                    csv_data = final_results.to_csv(
                        index=False
                    ).encode("utf-8")

                    st.download_button(
                        label="Download Hasil Rekomendasi CSV",
                        data=csv_data,
                        file_name="final_recommendations.csv",
                        mime="text/csv",
                        use_container_width=True
                    )

                    st.success(
                        "Hasil rekomendasi berhasil disimpan."
                    )