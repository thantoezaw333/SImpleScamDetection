import pandas as pd
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from pathlib import Path
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report
import re

STOP_WORDS = set(stopwords.words('english'))
fpath=Path(__file__).parent/'spam.csv'

def read_csv(path):
    df = pd.read_csv(path,encoding='latin-1')
    df=df.drop(df.columns[2:5], axis=1)
    df.columns = ['label', 'text']
    return df

def clean_text(text: str) -> list[str]:
    text=text.lower()
    text=re.sub(r'[^a-zA-Z\s]',' ',text)
    tokens = word_tokenize(text)
    tokens = [t for t in tokens if t not in STOP_WORDS]
    return tokens


def main():
    df = read_csv(fpath)
    df['tokens'] = df['text'].apply(clean_text)
    df['processed_text'] = df['tokens'].apply(lambda x: ' '.join(x))

    x=df['processed_text']
    y=df['label']
    X_train, X_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, random_state=42
    )

    pipeline = Pipeline([
        ('vect', CountVectorizer()),
        ('tfidf', TfidfTransformer()),
        ('clf', MultinomialNB()),
    ])

    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)

    print(classification_report(y_test, y_pred))


if __name__ == "__main__":
    main()