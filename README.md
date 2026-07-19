# Twitter Sentiment Analysis

A Machine Learning based web application that predicts the sentiment of Twitter posts. Users can enter any tweet, and the application classifies it into one of four sentiment categories:

- 😊 Positive
- 😠 Negative
- 😐 Neutral
- 🤔 Irrelevant

The project uses Natural Language Processing (NLP) techniques along with Machine Learning models to analyze tweet sentiment.

---

## Features

- Clean and responsive Flask web interface
- Text preprocessing using NLP
- TF-IDF feature extraction
- Multiple Machine Learning models comparison
- Real-time sentiment prediction
- Four-class sentiment classification
- Easy to deploy on Render

---

## Technologies Used

- Python
- Flask
- Scikit-learn
- Pandas
- NumPy
- NLTK
- HTML
- CSS
- Joblib

---

## Machine Learning Workflow

1. Data Collection
2. Data Cleaning
3. Exploratory Data Analysis (EDA)
4. Text Preprocessing
5. TF-IDF Vectorization
6. Model Training
7. Model Evaluation
8. Sentiment Prediction
9. Flask Web Application

---

## Text Preprocessing

The following preprocessing techniques are applied:

- Convert text to lowercase
- Remove URLs
- Remove Twitter mentions (@username)
- Remove hashtags (#)
- Remove numbers
- Remove punctuation
- Remove extra spaces
- Remove stopwords
- Lemmatization

---

## Models Trained

- Logistic Regression
- Multinomial Naive Bayes
- Linear SVM
- Random Forest

The models were compared using accuracy, and the best-performing model was selected for deployment.

---

## Project Structure

```
twitter-sentiment-analysis/
│
├── app.py
├── sentiment_model.pkl
├── tfidf_vectorizer.pkl
├── label_encoder.pkl
├── requirements.txt
├── README.md
│
├── templates/
│   └── index.html
│
├── static/
│   └── style.css
│
├── notebook.ipynb
│
└── Dataset/
```

---

## Installation

Clone the repository

```bash
git clone https://github.com/your-username/twitter-sentiment-analysis.git
```

Go to the project folder

```bash
cd twitter-sentiment-analysis
```

Install dependencies

```bash
pip install -r requirements.txt
```

Run the application

```bash
python app.py
```

Open your browser

```
http://127.0.0.1:5000
```

---

## Example

**Input Tweet**

```
I really love this game!
```

**Prediction**

```
😊 Positive
```

---

## Future Improvements

- Deep Learning (LSTM/Bi-LSTM)
- BERT based sentiment analysis
- Confidence score
- Prediction history
- REST API
- Docker deployment

---


## License

This project is developed for educational and learning purposes.
