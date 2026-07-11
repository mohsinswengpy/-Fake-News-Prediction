# 📰 Fake News Prediction

A machine learning model that classifies news articles as **Real** or **Fake** based on their title, author, and text content — built with Python, NLTK, and Scikit-learn.

## 🎯 Problem Statement

With the rapid spread of misinformation online, manually verifying every news article is impractical. The goal of this project is to build a **binary text classification model** that can automatically predict whether a given news article is **real (0)** or **fake (1)**, using only the article's metadata and text — no external fact-checking required.

## 📂 Dataset

The dataset contains **20,800 news articles** with the following columns:

| Column | Description |
|---|---|
| `id` | Unique identifier for a news article |
| `title` | Title of the news article |
| `author` | Author of the news article |
| `text` | Body text of the article (may be incomplete) |
| `label` | Target: `1` = Fake news, `0` = Real news |

## 🛠️ Approach

### 1. Data Preprocessing
- Loaded the dataset into a Pandas DataFrame and checked for missing values
- Filled all null values with empty strings (rather than dropping rows, to preserve data)
- Merged the `author` and `title` columns into a single `content` feature — this alone is used for prediction, since full article text is noisy/incomplete

### 2. Text Cleaning — Stemming
- Removed all non-alphabetic characters using regex
- Converted text to lowercase and tokenized it
- Removed English **stopwords** (e.g., "the", "is", "in") using NLTK
- Applied **Porter Stemming** to reduce words to their root form (e.g., *actor, actress, acting → act*), reducing vocabulary size and improving generalization

### 3. Feature Extraction
- Converted the cleaned text into numerical vectors using **TF-IDF (Term Frequency–Inverse Document Frequency)**, which weighs words by importance across the corpus rather than raw frequency alone

### 4. Model Training
- Split data into **80% training / 20% testing**, stratified by label to preserve class balance
- Trained a **Logistic Regression** classifier — a strong, interpretable baseline for high-dimensional sparse text data like TF-IDF vectors

### 5. Evaluation
- Measured performance using **accuracy score** on both training and test sets to check for overfitting

### 6. Predictive System
- Built a simple inference pipeline that takes a new article's vectorized content and outputs "Real" or "Fake"

---

## 📊 Results

| Metric | Score |
|---|---|
| Training Accuracy | **98.66%** |
| Test Accuracy | **97.91%** |

The small gap between training and test accuracy indicates the model generalizes well without significant overfitting.

## 🧰 Tech Stack

| Category | Tools |
|---|---|
| Language | Python |
| Data Handling | Pandas, NumPy |
| NLP | NLTK (stopwords, Porter Stemmer), Regex |
| Feature Engineering | Scikit-learn (TF-IDF Vectorizer) |
| Modeling | Scikit-learn (Logistic Regression) |
| Evaluation | Scikit-learn (Accuracy Score) |

## 🚀 How to Run

```bash
# Clone the repo
git clone https://github.com/mohsinswengpy/fake-news-prediction.git
cd fake-news-prediction

# Install dependencies
pip install numpy pandas nltk scikit-learn

# Download NLTK stopwords (one-time)
python -c "import nltk; nltk.download('stopwords')"

# Run the notebook
jupyter notebook Fake_News_Prediction.ipynb
```

> Place the dataset (`train.csv`) in the project directory before running.

---

## 🔮 Future Improvements

- Experiment with the full article `text` column, not just `author + title`
- Try additional models (Naive Bayes, SVM, Random Forest) for comparison
- Use word embeddings (Word2Vec, GloVe, or BERT) instead of TF-IDF for richer context
- Add precision, recall, F1-score, and a confusion matrix for a fuller evaluation
- Deploy as a simple web app (Streamlit/Flask) for live predictions

---

## 👤 Author

**Mohsin Khan**
Software Engineer | Data Analysis with Python, SQL & Power BI

[LinkedIn](https://www.linkedin.com/in/mohsin-khan-2002ba3a8) • [Email](mailto:mohsin161955@gmail.com)
