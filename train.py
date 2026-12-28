import pickle
import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity


# 1. Load datasets
books = pd.read_csv("Books.csv", low_memory=False)
ratings = pd.read_csv("Ratings.csv")

print(f"Loaded {len(books)} books and {len(ratings)} ratings.")

# Merge ratings with book details using ISBN
ratings_with_books = ratings.merge(books, on="ISBN")


# 2. Popularity-Based Recommendation
# Count how many ratings each book has
num_ratings = (
    ratings_with_books.groupby("Book-Title")["Book-Rating"]
    .count()
    .reset_index()
    .rename(columns={"Book-Rating": "num_ratings"})
)

# Calculate average rating for each book
avg_ratings = (
    ratings_with_books.groupby("Book-Title")["Book-Rating"]
    .mean()
    .reset_index()
    .rename(columns={"Book-Rating": "avg_rating"})
)

# Combine counts and averages, then keep books with at least 250 ratings
popular_df = num_ratings.merge(avg_ratings, on="Book-Title")
popular_df = (
    popular_df[popular_df["num_ratings"] >= 250]
    .sort_values("avg_rating", ascending=False)
    .head(50)
)

# Add author and cover image (drop duplicate titles)
popular_df = popular_df.merge(
    books[["Book-Title", "Book-Author", "Image-URL-M"]], on="Book-Title"
).drop_duplicates("Book-Title")

# Round average rating for cleaner display
popular_df["avg_rating"] = popular_df["avg_rating"].round(2)


# 3. Collaborative Filtering (Item-Based)
# Keep users who have rated at least 200 books
user_counts = ratings_with_books.groupby("User-ID")["Book-Rating"].count()
active_users = user_counts[user_counts >= 200].index
filtered_ratings = ratings_with_books[ratings_with_books["User-ID"].isin(active_users)]

# Keep books that have at least 50 ratings from those active users
book_counts = filtered_ratings.groupby("Book-Title")["Book-Rating"].count()
famous_books = book_counts[book_counts >= 50].index
final_ratings = filtered_ratings[filtered_ratings["Book-Title"].isin(famous_books)]

# Create a Book x User matrix of ratings
pivot_table = final_ratings.pivot_table(
    index="Book-Title",
    columns="User-ID",
    values="Book-Rating",
).fillna(0)

# Compute cosine similarity between books
similarity_scores = cosine_similarity(pivot_table)

# Keep one clean row per book for looking up author and image later
books_info = books[["Book-Title", "Book-Author", "Image-URL-M"]].drop_duplicates(
    "Book-Title"
)


# 4. Save everything for the Streamlit app
pickle.dump(popular_df, open("popular.pkl", "wb"))
pickle.dump(pivot_table, open("pivot_table.pkl", "wb"))
pickle.dump(books_info, open("books.pkl", "wb"))
pickle.dump(similarity_scores, open("similarity_scores.pkl", "wb"))

print("Done! Saved model files:")
print(f" - popular.pkl ({len(popular_df)} popular books)")
print(f" - pivot_table.pkl ({pivot_table.shape[0]} books x {pivot_table.shape[1]} users)")
print(" - books.pkl")
print(f" - similarity_scores.pkl ({similarity_scores.shape})")
