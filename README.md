# 📚 Book Recommendation System

A modern and intelligent book recommendation engine built using **Machine Learning (k-Nearest Neighbors)**. This project analyzes thousands of books to recommend your next read based on popularity, user ratings, and language.

![Preview](preview.jpg)

## 💡 Features
- **Intelligent Recommendations**: Uses the Neighbors algorithm to find books with similar rating profiles and language patterns.
- **Exploratory Data Analysis**: Visualize top-rated books and most prolific authors.
- **Modern UI**: Clean and responsive interface built with Streamlit.
- **Multilingual Support**: Recommends books across different language codes.

## 🛠️ Technology Stack
- **Python 3.x**
- **Streamlit** (User Interface)
- **Scikit-Learn** (Machine Learning Model)
- **Pandas & NumPy** (Data Processing)
- **Plotly & Seaborn** (Data Visualization)

## 📊 Dataset Requirement
This project uses the **Goodreads Books** dataset. 
1. Download `books.csv` from [Kaggle - Goodreads Books](https://www.kaggle.com/datasets/jealousleopard/goodreadsbooks).
2. Save the file in the **root directory** of this project as `books.csv`.

## 🚀 Installation & Setup

### 1. Clone or Copy the Project
Ensure all files (`app.py`, `requirements.txt`, `books.csv`) are in the same folder.

### 2. Install Dependencies
Open your terminal and run:
```bash
pip install -r requirements.txt
```

### 3. Run the Application
Start the Streamlit dashboard by running:
```bash
streamlit run app.py
```

## 🧠 How It Works
1. **Data Prep**: The system categorizes books by rating ranges (e.g., "between 4 and 5").
2. **Feature Engineering**: It converts categorical data (language, rating ranges) into numerical vectors using One-Hot Encoding.
3. **Scaling**: Uses `MinMaxScaler` to normalize features like `ratings_count` to ensure fair comparison.
4. **kNN Model**: The `NearestNeighbors` algorithm calculates the "distance" between the selected book and all others in the database to find the 5 closest matches.

---
*Created by Antigravity AI, inspired by the Aman Kharwal tutorial.*
