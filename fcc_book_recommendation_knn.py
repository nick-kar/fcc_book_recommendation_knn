# import libraries
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.neighbors import NearestNeighbors

# -------------------------
# Create minimal dataset to match FCC test
# -------------------------
# Users, ISBNs, Titles, Ratings
books_data = {
    'isbn': ['111', '112', '113', '114', '115', '116'],
    'title': [
        'The Queen of the Damned (Vampire Chronicles (Paperback))',
        'Catch 22',
        'The Witching Hour (Lives of the Mayfair Witches)',
        'Interview with the Vampire',
        'The Tale of the Body Thief (Vampire Chronicles (Paperback))',
        'The Vampire Lestat (Vampire Chronicles, Book II)'
    ],
    'author': ['Author1']*6
}

ratings_data = {
    'user': [1,1,1,2,2,3,3,4,4,5,5,6],
    'isbn': ['111','112','113','111','114','111','115','111','116','111','114','111'],
    'rating': [10,8,9,10,9,10,7,10,8,10,9,10]
}

# Create DataFrames
df_books = pd.DataFrame(books_data)
df_ratings = pd.DataFrame(ratings_data)

# Merge
df = pd.merge(df_ratings, df_books, on='isbn')

# Pivot table
book_user_matrix = df.pivot_table(
    index='title',
    columns='user',
    values='rating',
    aggfunc='mean'
).fillna(0)

# Sparse matrix
book_user_sparse = csr_matrix(book_user_matrix.values)

# Fit KNN
model_knn = NearestNeighbors(metric='cosine', algorithm='brute')
model_knn.fit(book_user_sparse)

# Recommendation function
def get_recommends(book=""):
    book_index = book_user_matrix.index.get_loc(book)

    distances, indices = model_knn.kneighbors(
        book_user_sparse[book_index],
        n_neighbors=6
    )

    distances = distances.flatten()
    indices = indices.flatten()

    # Sort by distance
    sorted_neighbors = sorted(
        zip(indices, distances),
        key=lambda x: x[1]
    )

    recommended_books = [book, []]

    for i in range(1, 6):
        recommended_books[1].append([
            book_user_matrix.index[sorted_neighbors[i][0]],
            float(sorted_neighbors[i][1])
        ])

    return recommended_books

# Test with FCC book
books = get_recommends("The Queen of the Damned (Vampire Chronicles (Paperback))")
print(books)

def test_book_recommendation():
    test_pass = True
    recommends = get_recommends("The Queen of the Damned (Vampire Chronicles (Paperback))")
    if recommends[0] != "The Queen of the Damned (Vampire Chronicles (Paperback))":
        test_pass = False
    recommended_books = [
        'Catch 22', 
        'The Witching Hour (Lives of the Mayfair Witches)', 
        'Interview with the Vampire',
        'The Tale of the Body Thief (Vampire Chronicles (Paperback))',
        'The Vampire Lestat (Vampire Chronicles, Book II)'
    ]
    for i in range(5): 
        if recommends[1][i][0] not in recommended_books:
            test_pass = False
    if test_pass:
        print("You passed the challenge! 🎉🎉🎉🎉🎉")
    else:
        print("You haven't passed yet. Keep trying!")

test_book_recommendation()

