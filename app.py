import streamlit as st
import pandas as pd
import numpy as np
import os
import html
import re

from pathlib import Path
from functools import lru_cache
from rapidfuzz import process, fuzz
from sentence_transformers import SentenceTransformer


# ==========================================
# 1. KONFIGURASI APLIKASI
# ==========================================

st.set_page_config(
    page_title="GameFit AI",
    page_icon="🎮",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).resolve().parent

GAMES_PATH = BASE_DIR / "dataset" / "processed" / "games_master.csv"
GPUS_PATH = BASE_DIR / "dataset" / "processed" / "gpus_clean.csv"
CPUS_PATH = BASE_DIR / "dataset" / "processed" / "cpus_clean.csv"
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
    cpus = pd.read_csv(CPUS_PATH)
    embeddings = np.load(EMBEDDINGS_PATH)

    games = games.reset_index(drop=True)

    return games, gpus, cpus, embeddings


@st.cache_resource
def load_sentence_model():
    return SentenceTransformer(str(MODEL_PATH))


try:
    games_master, gpus_clean, cpus_clean, game_embeddings = load_datasets()

    # Validasi kolom yang dibutuhkan untuk pengecekan CPU
    required_cpu_columns = [
        "min_cpu_mark",
        "matched_min_cpu",
        "cpu_requirements_complete"
    ]

    missing_columns = [
        col for col in required_cpu_columns
        if col not in games_master.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Kolom CPU berikut tidak ditemukan di games_master.csv: {missing_columns}. "
            "Pastikan dataset terbaru dari Google Colab sudah digunakan."
        )

    # Memperbaiki tampilan genre
    games_master["genre"] = (
        games_master["genre"].fillna("").astype(str).apply(html.unescape)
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
# CPU MAPPING
# ==========================================

def normalize_cpu_name(name):
    if pd.isna(name):
        return ""

    if re.search(
        r"^\s*\[[^\]]*CPU[^\]]*\]|\(\s*[2-9]\d*\s*CPUs?\s*\)",
        str(name),
        re.I
    ):
        return ""

    name = str(name).lower().replace("®", "").replace("™", "")
    name = re.sub(r"\((?:r|tm)\)", "", name)
    name = re.sub(r"@.*$", "", name)
    name = re.sub(
        r"\b\d+(?:\.\d+)?\s*(?:ghz|mhz)\b",
        "",
        name
    )
    name = re.sub(r"\(\s*\d+\s*cpus?\s*\)", "", name)
    name = re.sub(
        r"\b(?:cpu|processor|apu|intel|amd|core)\b",
        "",
        name
    )

    return re.sub(r"[^a-z0-9]", "", name)


def cpu_model_tokens(name):
    return tuple(re.findall(r"\d{3,}[a-z0-9]*", name))


# Membersihkan dataset CPU
cpus_clean.columns = [
    re.sub(r"[^a-z0-9]", "", str(col).lower())
    for col in cpus_clean.columns
]

cpus_clean = cpus_clean.rename(
    columns={
        "cpuname": "cpu_name",
        "cpumark": "cpu_mark"
    }
)

if not {"cpu_name", "cpu_mark"}.issubset(cpus_clean.columns):
    st.error("Dataset CPU harus memiliki kolom cpu_name dan cpu_mark.")
    st.stop()

cpus_clean["cpu_mark"] = pd.to_numeric(
    cpus_clean["cpu_mark"].astype(str).str.replace(",", "", regex=False),
    errors="coerce"
)

cpus_clean = cpus_clean.dropna(
    subset=["cpu_name", "cpu_mark"]
).copy()

cpus_clean = cpus_clean.loc[
    np.isfinite(cpus_clean["cpu_mark"]) &
    (cpus_clean["cpu_mark"] > 0)
].copy()

# Normalisasi nama CPU
cpus_clean["normalized_name"] = (
    cpus_clean["cpu_name"].map(normalize_cpu_name)
)

cpus_clean = cpus_clean.loc[
    cpus_clean["normalized_name"].map(
        lambda x: bool(cpu_model_tokens(x))
    )
].copy()

# Menghilangkan nama CPU ambigu
counts = cpus_clean.groupby(
    "normalized_name"
)["cpu_mark"].transform("nunique")

cpus_clean = cpus_clean.loc[
    counts == 1
].drop_duplicates(
    "normalized_name"
).reset_index(drop=True)

# Membuat lookup CPU
cpu_lookup = cpus_clean.set_index(
    "normalized_name"
)[["cpu_name", "cpu_mark"]].to_dict("index")

cpu_candidates = {}

for key in cpu_lookup:
    cpu_candidates.setdefault(
        cpu_model_tokens(key), []
    ).append(key)


@lru_cache(maxsize=None)
def find_user_cpu(cpu_input, threshold=90):

    normalized = normalize_cpu_name(cpu_input)
    tokens = cpu_model_tokens(normalized)

    if not tokens:
        return None

    # Exact matching
    if normalized in cpu_lookup:
        key = normalized
        score = 100

    else:
        candidates = cpu_candidates.get(tokens, [])

        family = re.sub(
            r"\d{3,}[a-z0-9]*",
            "",
            normalized
        )

        candidates = [
            k for k in candidates
            if re.sub(
                r"\d{3,}[a-z0-9]*",
                "",
                k
            ) == family
        ]

        matches = process.extract(
            normalized,
            candidates,
            scorer=fuzz.ratio,
            limit=2
        )

        if (
            not matches
            or matches[0][1] < threshold
            or (
                len(matches) > 1
                and matches[0][1] == matches[1][1]
            )
        ):
            return None

        key, score, _ = matches[0]

    row = cpu_lookup[key]

    return {
        "matched_cpu": row["cpu_name"],
        "cpu_benchmark": float(row["cpu_mark"]),
        "match_score": score
    }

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
    user_cpu_benchmark,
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

    # Mengeluarkan game favorit
    keep_mask = ~results["name"].isin(favorite_games)
    results = results.loc[keep_mask].copy()

    # Konversi kebutuhan minimum hardware
    min_gpu = pd.to_numeric(
        results["min_gpu_g3d"],
        errors="coerce"
    )

    min_ram = pd.to_numeric(
        results["min_ram_gb"],
        errors="coerce"
    )

    min_cpu = pd.to_numeric(
        results["min_cpu_mark"],
        errors="coerce"
    )

    cpu_complete = (
        results["cpu_requirements_complete"]
        .fillna(False)
        .astype(bool)
    )

    # Status awal
    results["gpu_status"] = "Tidak diketahui"
    results["cpu_status"] = "Tidak diketahui"
    results["ram_status"] = "Tidak diketahui"

    # Pemeriksaan GPU
    gpu_known = min_gpu.notna()

    results.loc[
        gpu_known & (user_gpu_benchmark >= min_gpu),
        "gpu_status"
    ] = "Memenuhi"

    results.loc[
        gpu_known & (user_gpu_benchmark < min_gpu),
        "gpu_status"
    ] = "Tidak memenuhi"

    # Pemeriksaan CPU
    # Hanya kebutuhan CPU yang berhasil dipetakan
    # secara lengkap yang dapat dinilai.
    cpu_known = min_cpu.notna() & cpu_complete

    results.loc[
        cpu_known & (user_cpu_benchmark >= min_cpu),
        "cpu_status"
    ] = "Memenuhi"

    results.loc[
        cpu_known & (user_cpu_benchmark < min_cpu),
        "cpu_status"
    ] = "Tidak memenuhi"

    # Pemeriksaan RAM
    ram_known = min_ram.notna()

    results.loc[
        ram_known & (user_ram_gb >= min_ram),
        "ram_status"
    ] = "Memenuhi"

    results.loc[
        ram_known & (user_ram_gb < min_ram),
        "ram_status"
    ] = "Tidak memenuhi"

    # Menentukan status kompatibilitas keseluruhan
    results["recommendation_status"] = "Perlu pemeriksaan"

    all_meet = (
        (results["gpu_status"] == "Memenuhi") &
        (results["cpu_status"] == "Memenuhi") &
        (results["ram_status"] == "Memenuhi")
    )

    any_fail = (
        (results["gpu_status"] == "Tidak memenuhi") |
        (results["cpu_status"] == "Tidak memenuhi") |
        (results["ram_status"] == "Tidak memenuhi")
    )

    results.loc[
        all_meet,
        "recommendation_status"
    ] = "Direkomendasikan"

    results.loc[
        any_fail,
        "recommendation_status"
    ] = "Tidak memenuhi spesifikasi"

    # Prioritas rekomendasi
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
# 5. STYLE (CSS)
# ==========================================

st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

:root {
    --accent: #0f766e;
    --line: rgba(128,128,128,.24);
    --soft: rgba(128,128,128,.06);
    --ok: #16a34a; --warn: #d97706; --bad: #dc2626; --unk: #8b929e;
}
html, body, .stApp, .stApp h1, .stApp h2, .stApp h3, .stApp p,
.stApp label, .stApp input, .stApp button {font-family: 'Plus Jakarta Sans', sans-serif;}
.block-container {padding-top: 3.5rem; padding-bottom: 3rem; max-width: 1080px;}
#MainMenu, footer {visibility: hidden;}

.head {border-bottom: 1px solid var(--line); padding-bottom: 1.25rem; margin-bottom: .5rem;}
.head h1 {margin: 0; padding: 0; font-size: 2rem; font-weight: 800; letter-spacing: -.02em;}
.head h1 i {display: inline-block; width: .55rem; height: 1.6rem; margin-right: .7rem;
    background: var(--accent); border-radius: 3px; vertical-align: -.2rem;}
.head p {margin: .5rem 0 0; opacity: .7; max-width: 60ch;}

.sec-title {font-size: 1.15rem; font-weight: 700; margin-top: 1.4rem;}
.sec-sub {font-size: .88rem; opacity: .65; margin-bottom: .8rem;}

.strip {display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
    gap: 1px; background: var(--line); border: 1px solid var(--line);
    border-radius: 12px; overflow: hidden;}
.strip > div {padding: .9rem 1.1rem; background: var(--background-color, transparent);}
.strip .lbl {font-size: .8rem; opacity: .65;}
.strip .val {font-weight: 700; margin-top: .15rem; overflow-wrap: anywhere;}
.strip .sub {font-size: .8rem; opacity: .65;}
.strip .num {font-size: 1.8rem; font-weight: 800; line-height: 1.2;}

.stApp button[kind="primary"] {border-radius: 10px; font-weight: 700; min-height: 2.9rem;}
</style>
""",
    unsafe_allow_html=True
)


# ==========================================
# 6. HELPER TAMPILAN
# ==========================================

def esc(value):
    return html.escape(str(value))


def section(title, subtitle=""):
    st.markdown(
        f'<div class="sec-title">{esc(title)}</div>'
        f'<div class="sec-sub">{esc(subtitle)}</div>',
        unsafe_allow_html=True
    )


def strip(items):
    cells = "".join(
        f'<div><div class="lbl">{esc(label)}</div>'
        f'<div class="{css}">{esc(value)}</div>'
        f'<div class="sub">{esc(sub)}</div></div>'
        for label, value, sub, css in items
    )
    st.markdown(f'<div class="strip">{cells}</div>', unsafe_allow_html=True)


STATUS_STYLE = {
    "Direkomendasikan": ("ok", "Direkomendasikan"),
    "Perlu pemeriksaan": ("warn", "Perlu pemeriksaan"),
    "Tidak memenuhi spesifikasi": ("bad", "Tidak memenuhi"),
}

# ==========================================
# 7. HEADER
# ==========================================

st.markdown(
    """
<div class="head">
    <h1><i></i>GameFit AI</h1>
    <p>Temukan game yang sesuai selera dan sanggup dijalankan oleh PC atau laptop.</p>
</div>
""",
    unsafe_allow_html=True
)


# ==========================================
# 8. SIDEBAR : SPESIFIKASI & PENGATURAN
# ==========================================

with st.sidebar:
    st.markdown("### Spesifikasi PC")

    gpu_options = sorted(
        gpus_clean["name"].dropna().astype(str).unique().tolist()
    )

    selected_gpu = st.selectbox(
        "GPU",
        options=gpu_options,
        index=None,
        placeholder="Cari nama GPU"
    )

    cpu_options = sorted(
        cpus_clean["cpu_name"].dropna().astype(str).unique()
    )

    user_cpu = st.selectbox(
        "CPU",
        options=cpu_options,
        index=None,
        placeholder="Cari nama CPU"
    )

    user_ram = st.number_input(
        "RAM (GB)",
        min_value=1,
        max_value=256,
        value=8,
        step=1
    )

    st.divider()
    st.markdown("### Pengaturan")

    top_n = st.slider(
        "Jumlah rekomendasi",
        min_value=5,
        max_value=20,
        value=10
    )

    st.divider()
    st.caption(
        "Game dengan status **Direkomendasikan** memenuhi spesifikasi "
        "minimum GPU, CPU, dan RAM."
    )


# ==========================================
# 9. INPUT PREFERENSI GAME
# ==========================================

section("Preferensi game", "Pilih genre dan/atau game sebagai dasar rekomendasi.")

all_genres = set()

for genre_value in games_master["genre"].dropna():
    for genre in str(genre_value).split(","):
        genre = genre.strip()

        if genre:
            all_genres.add(genre)

genre_options = sorted(all_genres)

game_options = sorted(
    games_master["name"].dropna().astype(str).unique().tolist()
)

col_g1, col_g2 = st.columns(2, gap="large")

with col_g1:
    selected_genres = st.multiselect(
        "Genre",
        options=genre_options,
        placeholder="Pilih satu atau beberapa genre"
    )

with col_g2:
    favorite_games = st.multiselect(
        "Game",
        options=game_options,
        placeholder="Cari dan pilih game favorit"
    )

missing = [
    label for label, value in (("GPU", selected_gpu), ("CPU", user_cpu))
    if not value
]
if missing:
    st.caption(f"Pilih {' dan '.join(missing)} di sidebar untuk melengkapi spesifikasi.")

run = st.button(
    "Cari rekomendasi",
    type="primary",
    use_container_width=True
)


# ==========================================
# 10. PROSES REKOMENDASI
# ==========================================

if run:

    st.session_state.pop("result", None)

    if not selected_genres and not favorite_games:
        st.warning("Pilih minimal satu genre atau satu game favorit.")

    elif selected_gpu is None:
        st.warning("Silakan pilih GPU di sidebar terlebih dahulu.")

    elif not user_cpu:
        st.warning("Silakan pilih CPU di sidebar terlebih dahulu.")

    else:
        gpu_row = gpus_clean[gpus_clean["name"] == selected_gpu]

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
                user_cpu_data = find_user_cpu(user_cpu)

                if user_cpu_data is None:
                    st.error(
                        "CPU tidak ditemukan atau pencocokannya ambigu. "
                        "Periksa kembali nama CPU yang dipilih."
                    )
                    st.stop()

                with st.spinner("Sedang mencari rekomendasi game..."):
                    final_results = recommend_games(
                        selected_genres=selected_genres,
                        favorite_games=favorite_games,
                        user_gpu_benchmark=float(user_gpu_benchmark),
                        user_cpu_benchmark=float(user_cpu_data["cpu_benchmark"]),
                        user_ram_gb=user_ram,
                        top_n=top_n
                    )

                if final_results is None or final_results.empty:
                    st.warning("Tidak ditemukan hasil rekomendasi.")

                else:
                    # Simpan hasil ke CSV
                    os.makedirs(OUTPUT_DIR, exist_ok=True)
                    final_results.to_csv(
                        OUTPUT_DIR / "final_recommendations.csv",
                        index=False
                    )

                    st.session_state["result"] = {
                        "df": final_results,
                        "gpu": selected_gpu,
                        "gpu_bench": int(user_gpu_benchmark),
                        "cpu": user_cpu_data["matched_cpu"],
                        "cpu_bench": int(user_cpu_data["cpu_benchmark"]),
                        "ram": user_ram,
                    }


# ==========================================
# 11. TAMPILAN HASIL
# ==========================================

res = st.session_state.get("result")

if res:

    final_results = res["df"]

    section("Spesifikasi", "Hasil pencocokan dengan database benchmark.")
    strip([
        ("GPU", res["gpu"], f"G3D Mark {res['gpu_bench']:,}", "val"),
        ("CPU", res["cpu"], f"CPU Mark {res['cpu_bench']:,}", "val"),
        ("RAM", f"{res['ram']} GB", "", "val"),
    ])

    section("Hasil rekomendasi", "Diurutkan berdasarkan kecocokan spesifikasi, lalu kemiripan game.")
    status = final_results["recommendation_status"]
    strip([
        (name, int((status == name).sum()), "game", "num")
        for name in STATUS_STYLE
    ])

    st.write("")

    status_filter = st.radio(
        "Filter status",
        options=["Semua", "Direkomendasikan", "Perlu pemeriksaan", "Tidak memenuhi spesifikasi"],
        horizontal=True,
        label_visibility="collapsed"
    )

    shown = final_results
    if status_filter != "Semua":
        shown = final_results[final_results["recommendation_status"] == status_filter]

    if shown.empty:
        st.info("Tidak ada game dengan status tersebut.")
    else:
        display_results = shown[
            [
                "name", "genre", "similarity_score",
                "gpu_status", "cpu_status", "ram_status",
                "recommendation_status",
            ]
        ].copy()

        display_results.columns = [
            "Game", "Genre", "Similarity",
            "GPU", "CPU", "RAM", "Status",
        ]

        st.dataframe(
            display_results,
            use_container_width=True,
            hide_index=True,
            column_config={
                "Similarity": st.column_config.ProgressColumn(
                    "Similarity",
                    min_value=0.0,
                    max_value=1.0,
                    format="%.4f"
                )
            }
        )

    st.caption(
        "Similarity score menunjukkan kemiripan profil pengguna dengan "
        "informasi game, bukan persentase akurasi."
    )

    st.download_button(
        label="Download hasil (CSV)",
        data=final_results.to_csv(index=False).encode("utf-8"),
        file_name="final_recommendations.csv",
        mime="text/csv",
        use_container_width=True
    )

else:
    st.info(
        "Atur spesifikasi PC di sidebar, pilih preferensi game, "
        "lalu klik **Cari Rekomendasi Game**."
    )