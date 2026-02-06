import streamlit as st
import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity


st.set_page_config(page_title="Movie Recommender", layout="centered")

columns = ['user_id', 'movie_id', 'rating', 'timestamp']
train = pd.read_csv('data/u1.base', sep='\t', names=columns)

item_cols = [
    'movie_id', 'movie_title', 'release_date', 'video_release_date',
    'imdb_url', 'unknown', 'Action', 'Adventure', 'Animation',
    'Children', 'Comedy', 'Crime', 'Documentary', 'Drama', 'Fantasy',
    'Film-Noir', 'Horror', 'Musical', 'Mystery', 'Romance', 'Sci-Fi',
    'Thriller', 'War', 'Western'
]

movies = pd.read_csv('data/u.item', sep='|', names=item_cols, encoding='latin-1')

movie_id_to_title = dict(zip(movies.movie_id, movies.movie_title))

user_movie_matrix = train.pivot_table(
    index='user_id',
    columns='movie_id',
    values='rating'
).fillna(0)

user_similarity = cosine_similarity(user_movie_matrix)
user_similarity_df = pd.DataFrame(
    user_similarity,
    index=user_movie_matrix.index,
    columns=user_movie_matrix.index
)

def get_similar_users(user_id, k=5):
    sim_users = user_similarity_df[user_id].sort_values(ascending=False)
    sim_users = sim_users.drop(user_id)
    return sim_users.head(k)

def predict_rating(user_id, movie_id, k=5):
    similar_users = get_similar_users(user_id, k)
    num, den = 0, 0

    for sim_user, sim in similar_users.items():
        rating = user_movie_matrix.loc[sim_user, movie_id]
        if rating > 0:
            num += sim * rating
            den += abs(sim)

    return num / den if den != 0 else 0

def recommend_movies(user_id, n=5):
    user_ratings = user_movie_matrix.loc[user_id]
    unseen_movies = user_ratings[user_ratings == 0].index

    predictions = {}
    for movie_id in unseen_movies:
        predictions[movie_id] = predict_rating(user_id, movie_id)

    recommendations = sorted(
        predictions.items(),
        key=lambda x: x[1],
        reverse=True
    )[:n]

    return [
        (movie_id_to_title[movie_id], round(score, 2))
        for movie_id, score in recommendations
    ]

def recommend_for_new_user(new_user_ratings, n=5, k=5):
    new_user_vector = pd.Series(0, index=user_movie_matrix.columns)

    for movie_id, rating in new_user_ratings.items():
        new_user_vector[movie_id] = rating

    temp_matrix = user_movie_matrix.copy()
    temp_user_id = temp_matrix.index.max() + 1
    temp_matrix.loc[temp_user_id] = new_user_vector

    similarity = cosine_similarity(
        temp_matrix.loc[[temp_user_id]],
        temp_matrix.drop(temp_user_id)
    )[0]

    sim_users = pd.Series(
        similarity,
        index=temp_matrix.drop(temp_user_id).index
    ).sort_values(ascending=False).head(k)

    predictions = {}
    for movie_id in temp_matrix.columns:
        if new_user_vector[movie_id] == 0:
            num, den = 0, 0
            for user, sim in sim_users.items():
                rating = temp_matrix.loc[user, movie_id]
                if rating > 0:
                    num += sim * rating
                    den += abs(sim)
            if den > 0:
                predictions[movie_id] = num / den

    top_movies = sorted(
        predictions.items(),
        key=lambda x: x[1],
        reverse=True
    )[:n]

    return [
        (movie_id_to_title[movie_id], round(score, 2))
        for movie_id, score in top_movies
    ]


st.title("Movie Recommendation System")
st.write("Collaborative Filtering using MovieLens 100K")

st.subheader("Existing User")

user_id = st.selectbox(
    "Select User ID",
    user_movie_matrix.index
)

num_recs = st.slider(
    "Number of recommendations",
    1, 10, 5
)

if st.button("Recommend for Existing User"):
    recs = recommend_movies(user_id, num_recs)
    st.subheader("Recommended Movies:")
    for i, (title, rating) in enumerate(recs, 1):
        st.write(f"**{i}. {title}** — {rating}")

st.markdown("---")
st.subheader("New User? Get Quick Recommendations")

if "movie_sample" not in st.session_state:
    st.session_state.movie_sample = movies[['movie_id', 'movie_title']].sample(
        100, random_state=41
    )

is_new_user = st.checkbox("I am a new user")

if is_new_user:
    movie_sample = st.session_state.movie_sample

    selected_titles = st.multiselect(
        "Select movies you like (rate at least 3)",
        movie_sample.movie_title.tolist()
    )

    new_ratings = {}
    for title in selected_titles:
        movie_id = movie_sample.loc[
            movie_sample.movie_title == title, 'movie_id'
        ].values[0]

        rating = st.slider(
            f"Rate '{title}'",
            1, 5, 3,
            key=f"rating_{movie_id}"
        )

        new_ratings[movie_id] = rating

    if st.button("Get Recommendations for Me"):
        if len(new_ratings) < 3:
            st.warning("Please rate at least 3 movies")
        else:
            recs = recommend_for_new_user(new_ratings)
            st.subheader("Recommended Movies for You:")
            for i, (title, score) in enumerate(recs, 1):
                st.write(f"**{i}. {title}** — {score}")
