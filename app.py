import pickle
import numpy as np
import streamlit as st


# Page setup
st.set_page_config(page_title="Book Recommendation System", page_icon="📚", layout="wide")


@st.cache_data
def load_data():
    popular_df = pickle.load(open("popular.pkl", "rb"))
    pivot_table = pickle.load(open("pivot_table.pkl", "rb"))
    books_info = pickle.load(open("books.pkl", "rb"))
    similarity_scores = pickle.load(open("similarity_scores.pkl", "rb"))
    return popular_df, pivot_table, books_info, similarity_scores


def recommend(book_name, pivot_table, books_info, similarity_scores, top_n=5):
    """Return the top_n most similar books to book_name."""
    index = np.where(pivot_table.index == book_name)[0][0]

    # Sort books by similarity score (skip index 0 because that is the selected book itself)
    similar_items = sorted(
        list(enumerate(similarity_scores[index])),
        key=lambda x: x[1],
        reverse=True,
    )[1 : top_n + 1]

    recommendations = []
    for item_index, _score in similar_items:
        title = pivot_table.index[item_index]
        book_row = books_info[books_info["Book-Title"] == title].iloc[0]
        recommendations.append(
            {
                "title": book_row["Book-Title"],
                "author": book_row["Book-Author"],
                "image": book_row["Image-URL-M"],
            }
        )
    return recommendations


# Load saved model files
popular_df, pivot_table, books_info, similarity_scores = load_data()

# Header
st.title("Book Recommendation System")
st.write("Browse top popular books or select a book you like to get similar recommendations.")

# Two simple tabs
tab1, tab2 = st.tabs(["Popular Books", "Recommend Books"])

# --- Tab 1: Popular Books ---
with tab1:
    st.subheader("Top 50 Popular Books")
    books_list = popular_df.to_dict("records")

    # Display books in rows of 5
    for start in range(0, len(books_list), 5):
        cols = st.columns(5)
        for col, book in zip(cols, books_list[start : start + 5]):
            with col:
                st.image(book["Image-URL-M"], width="stretch")
                st.markdown(f"**{book['Book-Title']}**")
                st.caption(f"Author: {book['Book-Author']}")
                st.caption(f"Rating: {book['avg_rating']} ({book['num_ratings']} votes)")

# --- Tab 2: Recommend Books ---
with tab2:
    st.subheader("Find Similar Books")
    book_titles = list(pivot_table.index)
    selected_book = st.selectbox("Choose a book you like:", book_titles)

    if st.button("Recommend"):
        results = recommend(selected_book, pivot_table, books_info, similarity_scores)
        st.write(f"Because you liked **{selected_book}**, you might also enjoy:")

        cols = st.columns(5)
        for col, book in zip(cols, results):
            with col:
                st.image(book["image"], width="stretch")
                st.markdown(f"**{book['title']}**")
                st.caption(f"Author: {book['author']}")
