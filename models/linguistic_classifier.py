import pandas as pd
import pickle
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import PassiveAggressiveClassifier
from sklearn.metrics import accuracy_score

def train_text_model(csv_path):
    # Load dataset
    df = pd.read_csv(csv_path)
    labels = df.label

    # Split dataset
    x_train, x_test, y_train, y_test = train_test_split(df['text'], labels, test_size=0.2, random_state=7)

    # Initialize Vectorizer
    tfidf_vectorizer = TfidfVectorizer(stop_words='english', max_df=0.7)
    tfidf_train = tfidf_vectorizer.fit_transform(x_train) 
    tfidf_test = tfidf_vectorizer.transform(x_test)

    # Initialize and fit PassiveAggressiveClassifier
    pac = PassiveAggressiveClassifier(max_iter=50)
    pac.fit(tfidf_train, y_train)

    # Evaluate
    y_pred = pac.predict(tfidf_test)
    score = accuracy_score(y_test, y_pred)
    print(f'Linguistic Tier Accuracy: {round(score*100,2)}%')

    # Save the model and vectorizer for the pipeline
    with open('models/text_pac_model.pkl', 'wb') as f:
        pickle.dump((pac, tfidf_vectorizer), f)
    print("Model saved to models/text_pac_model.pkl")

if __name__ == "__main__":
    # Ensure news.csv is in your root directory or adjust path
    train_text_model('news.csv')