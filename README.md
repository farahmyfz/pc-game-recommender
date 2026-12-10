# PC Game Recommender System

A machine learning-powered PC game recommendation system built with Python and Streamlit. This application analyzes game metadata and descriptions to recommend similar PC titles based on user preferences.

---

## Table of Contents
- [Overview](#-overview)
- [Key Features](#-key-features)
- [Project Structure](#-project-structure)
- [Methodology](#-methodology)
- [Tech Stack](#-tech-stack)
- [Installation & Setup](#-installation--setup)
- [Usage](#-usage)

---

## Overview
Discovering new PC games that match a player's specific interests can be challenging given the vast number of titles available across digital storefronts. **PC Game Recommender** solves this problem by leveraging natural language processing and similarity metrics to suggest relevant games based on a selected title or user query.

---

## Key Features
- **Content-Based Game Recommendations:** Find the top-$N$ most similar PC games based on genres, tags, and game descriptions.
- **Interactive Web Interface:** Built with Streamlit (`app.py`) for quick, user-friendly searching and filtering.
- **Precomputed Embeddings & Models:** Uses pre-trained models and processed datasets for fast, low-latency inference.

---

## Project Structure
```text
pc-game-recommender/
├── dataset/
│   └── processed/          # Cleaned and preprocessed PC game datasets
├── models/                 # Saved model artifacts, vectorizers, or precomputed embeddings
├── output/                 # Generated recommendation outputs, plots, or evaluation results
├── .gitignore              # Git ignore rules
├── app.py                  # Main Streamlit web application
└── README.md               # Project documentation
```

---

## Methodology
1. **Data Preprocessing (`dataset/processed/`):** Cleaned raw game metadata, handled missing values, standardized text fields, and combined key attributes (such as genres, tags, and descriptions).
2. **Feature Extraction (`models/`):** Transformed textual game metadata into dense vector representations using **[Sentence-BERT / TF-IDF — update with your specific model]**.
3. **Similarity Ranking:** Computed **Cosine Similarity** between game embeddings to rank and retrieve the most relevant recommendations.

---

## Tech Stack
- **Language:** Python 3.x
- **Frontend / Web App:** Streamlit
- **Machine Learning & NLP:** Scikit-learn, Sentence-Transformers / PyTorch *(adjust based on your exact imports)*
- **Data Processing:** Pandas, NumPy

---

## Installation & Setup

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/farahmyfz/pc-game-recommender.git](https://github.com/farahmyfz/pc-game-recommender.git)
   cd pc-game-recommender
   ```

2. **Create and activate a virtual environment (recommended):**
   ```bash
   python -m venv venv
   # On Windows:
   venv\Scripts\activate
   # On macOS/Linux:
   source venv/bin/activate
   ```

3. **Install the required packages:**
   ```bash
   pip install streamlit pandas numpy scikit-learn sentence-transformers
   ```
   *(Tip: You can generate a `requirements.txt` file using `pip freeze > requirements.txt` and update this step to `pip install -r requirements.txt`.)*

4. **Run the Streamlit application:**
   ```bash
   streamlit run app.py
   ```

---

## Usage
1. Launch the app using `streamlit run app.py`.
2. Open the local URL provided in your terminal (usually `http://localhost:8501`).
3. Select or search for a PC game title from the dropdown/search bar.
4. View the recommended games along with their similarity scores and metadata.
