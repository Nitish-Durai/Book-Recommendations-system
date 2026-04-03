import streamlit as st
import pandas as pd
import numpy as np
import os
from sklearn.preprocessing import MinMaxScaler
from sklearn.neighbors import NearestNeighbors
import plotly.express as px
import seaborn as sns
import matplotlib.pyplot as plt

# Styling the app
st.set_page_config(page_title="Book Recommendation System", layout="wide")

st.markdown("""
    <style>
    .main {
        background-color: #f0f2f6;
    }
    .stButton>button {
        background-color: #4CAF50;
        color: white;
        border-radius: 10px;
    }
    </style>
    """, unsafe_allow_html=True)

st.title("📚 Book Recommendation System")
st.write("Using Machine Learning to recommend your next read based on popularity, ratings, and language.")

# Load Data
@st.cache_data
def load_data():
    file_path = "books.csv"
    if not os.path.exists(file_path):
        st.error("Error: `books.csv` not found in the directory. Please upload the dataset.")
        return None
    
    # The dataset often has bad lines due to commas in authors/publisher names
    try:
        df = pd.read_csv(file_path, on_bad_lines='skip')
    except Exception as e:
        df = pd.read_csv(file_path, error_bad_lines=False)
    
    # Cleaning column names (stripping some spaces if present)
    df.columns = [col.strip() for col in df.columns]
    return df

df = load_data()

if df is not None:
    # Sidebar for EDA
    with st.sidebar:
        st.header("Exploratory Data Analysis")
        if st.checkbox("Show Raw Data"):
            st.write(df.head())
        
        if st.checkbox("Top Authors"):
            top_authors = df['authors'].value_counts().head(10)
            fig = px.bar(top_authors, x=top_authors.index, y=top_authors.values, labels={'y':'No. of Books', 'x': 'Authors'})
            st.plotly_chart(fig)

    # Data Preparation (referring to website logic)
    df2 = df.copy()
    
    # Rating categories
    df2.loc[(df2['average_rating'] >= 0) & (df2['average_rating'] <= 1), 'rating_between'] = "between 0 and 1"
    df2.loc[(df2['average_rating'] > 1) & (df2['average_rating'] <= 2), 'rating_between'] = "between 1 and 2"
    df2.loc[(df2['average_rating'] > 2) & (df2['average_rating'] <= 3), 'rating_between'] = "between 2 and 3"
    df2.loc[(df2['average_rating'] > 3) & (df2['average_rating'] <= 4), 'rating_between'] = "between 4 and 5"
    df2.loc[(df2['average_rating'] > 4) & (df2['average_rating'] <= 5), 'rating_between'] = "between 4 and 5"

    # Encoding
    rating_df = pd.get_dummies(df2['rating_between'])
    language_df = pd.get_dummies(df2['language_code'])

    # Building features
    features = pd.concat([rating_df, language_df, df2['average_rating'], df2['ratings_count']], axis=1)
    
    # Scaling
    min_max_scaler = MinMaxScaler()
    features = min_max_scaler.fit_transform(features)

    # Model training (Nearest Neighbors)
    model = NearestNeighbors(n_neighbors=6, algorithm='ball_tree')
    model.fit(features)
    dist, idlist = model.kneighbors(features)

    # Recommendation Logic
    def get_recommendations(book_name):
        book_list_name = []
        try:
            # Find the ID of the selected book
            book_id = df2[df2['title'] == book_name].index[0]
            for newid in idlist[book_id]:
                # Avoid recommending the same book
                result_title = df2.loc[newid].title
                if result_title != book_name:
                    book_list_name.append(result_title)
            return book_list_name
        except IndexError:
            return ["Book not found in database."]

    # UI for Recommendation
    book_names = df2['title'].values
    selected_book = st.selectbox("Type or select a book to get recommendations:", book_names)

    if st.button("Find Similar Books"):
        recommendations = get_recommendations(selected_book)
        st.subheader(f"Books similar to '{selected_book}':")
        for i, book in enumerate(recommendations):
            st.success(f"{i+1}. {book}")

else:
    st.info("Please make sure `books.csv` is in the same folder as this script.")
    st.markdown("""
        ### Dataset Source
        You can download the dataset from [Kaggle - Goodreads Books](https://www.kaggle.com/datasets/jealousleopard/goodreadsbooks).
        Save it as `books.csv` in this directory.
    """)
