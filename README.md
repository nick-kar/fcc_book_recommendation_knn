# Book Recommendation Engine using KNN

This project implements a **Book Recommendation System** using **K-Nearest Neighbors (KNN)** with the [Book-Crossing Dataset](http://www2.informatik.uni-freiburg.de/~cziegler/BX/). It recommends books based on user ratings and similarity between books.

---

## Features

- Uses **user ratings** to compute book similarity.
- Implements **K-Nearest Neighbors (KNN)** from `scikit-learn` for recommendations.
- Handles **sparse matrices** for efficient computation.
- Works with the **Book-Crossing dataset**, filtering popular users and books for better recommendations.
- Includes a **test function** to validate that the recommendations meet expected results.

---

## How to Run

1. **Clone this repository:**

```bash
git clone https://github.com/<your-username>/<repository-name>.git

2.Open the notebook or script in your Python environment (Jupyter Notebook, VS Code, or directly with Python).

3. Install dependencies (if not already installed):

pip install numpy pandas scikit-learn scipy matplotlib

4. Run the script:
python fcc_book_recommendation_knn.py

5. The script outputs recommended books for a given title and runs a test to check if the challenge is passed2
