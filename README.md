# Book Recommendation System

This project is a Book Recommendation System built using Python and Machine Learning (k-Nearest Neighbors). It follows the tutorial by **Aman Kharwal**.

## Dataset
The project uses the **Goodreads Books** dataset from Kaggle.
Ensure you have the `books.csv` file in the project directory.

## How to Run

1.  **Install dependencies**:
    ```bash
    pip install -r requirements.txt
    ```

2.  **Launch the Streamlit App**:
    ```bash
    streamlit run app.py
    ```

## Project Overview
- **Data Exploration**: Check for null values and visualize top authors/books.
- **Feature Engineering**: One-hot encoding of ratings (categorized) and language codes.
- **Model**: k-Nearest Neighbors algorithm used for finding similar books based on multiple features.
- **UI**: Streamlit interface to search and get recommendations.
