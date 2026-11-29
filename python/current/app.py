import os
import importlib

try:
    st = importlib.import_module("streamlit")
except ModuleNotFoundError as exc:
    if exc.name == "streamlit":
        raise ModuleNotFoundError(
            "Streamlit is required. Install it with: python -m pip install streamlit"
        ) from exc
    raise

import pandas as pd
import numpy as np
import scipy.sparse as sp
from sklearn.metrics.pairwise import linear_kernel, cosine_similarity

st.set_page_config(page_title="Hybrid Movie Recommender", layout="wide")

# Replace line 20 with this:
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

@st.cache_resource
def load_data():
    required_files = ["movies_data.pkl", "ratings_data.pkl", "pred_ratings.pkl", "tfidf_matrix.npz"]
    missing = [f for f in required_files if not os.path.exists(os.path.join(BASE_DIR, f))]
    if missing:
        st.error(f"Missing files in `{BASE_DIR}`: {', '.join(missing)}. Please download them from Kaggle `/kaggle/working/` into this folder.")
        st.stop()

    movies = pd.read_pickle(os.path.join(BASE_DIR, "movies_data.pkl"))
    ratings = pd.read_pickle(os.path.join(BASE_DIR, "ratings_data.pkl"))
    pred_ratings = pd.read_pickle(os.path.join(BASE_DIR, "pred_ratings.pkl"))
    tfidf_matrix = sp.load_npz(os.path.join(BASE_DIR, "tfidf_matrix.npz"))
    return movies, ratings, pred_ratings, tfidf_matrix

movies, ratings, pred_ratings_df, tfidf_matrix = load_data()

st.title("🎬 Hybrid Movie Recommendation System")
st.markdown("Combines **Collaborative Filtering (SVD)** + **Content-Based Filtering (TF-IDF)** with automatic **Cold-Start Switching**.")

# Sidebar Controls
st.sidebar.header("User & Model Settings")
user_mode = st.sidebar.radio("User Type", ["Existing User", "New User (Cold-Start)"])

if user_mode == "Existing User":
    user_id = st.sidebar.selectbox("Select User ID", sorted(ratings["userId"].unique()))
else:
    user_id = None

movie_options = ["None (Use Watch History)"] + sorted(movies["title"].unique().tolist())
seed_choice = st.sidebar.selectbox("Pick a Movie You Like (Optional)", movie_options)
seed_movie = None if seed_choice == "None (Use Watch History)" else seed_choice

manual_alpha = st.sidebar.checkbox("Override Alpha Manually?")
custom_alpha = st.sidebar.slider("Alpha (0 = Pure Content, 1 = Pure CF)", 0.0, 1.0, 0.5, 0.05) if manual_alpha else None
top_n = st.sidebar.slider("Number of Recommendations", 5, 20, 10)

if st.button("Get Recommendations", type="primary"):
    user_history = (
        ratings[ratings["userId"] == user_id]
        if user_id is not None
        else pd.DataFrame(columns=ratings.columns)
    )
    n_ratings = len(user_history)

    # Dynamic alpha unless manually overridden
    if manual_alpha:
        alpha = custom_alpha
        strategy = f"Manual Override (alpha={alpha:.2f})"
    elif n_ratings == 0:
        alpha = 0.0
        strategy = "Cold-Start Switching (0 ratings → Pure Content / Popularity)"
    elif n_ratings < 20:
        alpha = 0.3
        strategy = f"Warm User ({n_ratings} ratings → alpha=0.30)"
    elif n_ratings < 50:
        alpha = 0.5
        strategy = f"Active User ({n_ratings} ratings → alpha=0.50)"
    else:
        alpha = 0.75
        strategy = f"Power User ({n_ratings} ratings → alpha=0.75)"

    st.info(f"**Active Strategy:** {strategy}")

    # 1. Collaborative Filtering Score
    if alpha > 0 and user_id in pred_ratings_df.index:
        raw_cf = movies["movieId"].map(pred_ratings_df.loc[user_id]).fillna(0).values
        cf_scores = (raw_cf - raw_cf.min()) / (raw_cf.max() - raw_cf.min() + 1e-9)
    else:
        cf_scores = np.zeros(len(movies))

    # 2. Content-Based Score
    if seed_movie is not None:
        seed_idx = movies[movies["title"] == seed_movie].index[0]
        cb_scores = linear_kernel(tfidf_matrix[seed_idx], tfidf_matrix).flatten()
    elif n_ratings > 0:
        liked = user_history[user_history["rating"] >= 3.5]["movieId"]
        liked_idx = [movies.index[movies["movieId"] == mid][0] for mid in liked if mid in movies["movieId"].values]
        if liked_idx:
            prof = np.asarray(tfidf_matrix[liked_idx].mean(axis=0))
            cb_scores = cosine_similarity(prof, tfidf_matrix).flatten()
        else:
            cb_scores = movies["pop_norm"].values
    else:
        cb_scores = movies["pop_norm"].values

    # 3. Blend & Filter
    final_scores = (alpha * cf_scores) + ((1 - alpha) * cb_scores)
    results = movies[["movieId", "title", "genres_text", "director_text", "vote_average"]].copy()
    results["Match Score"] = np.round(final_scores, 3)

    seen_ids = set(user_history["movieId"])
    if seed_movie is not None:
        seen_ids.update(movies[movies["title"] == seed_movie]["movieId"])

    recs = results[~results["movieId"].isin(seen_ids)].sort_values("Match Score", ascending=False).head(top_n)
    st.dataframe(recs.drop(columns=["movieId"]), width="stretch", hide_index=True)