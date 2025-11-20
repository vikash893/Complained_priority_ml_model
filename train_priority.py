import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer  
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, confusion_matrix
import joblib
import re

# ---------- PREPROCESS FUNCTION ----------
def preprocess(text):
    text = text.lower().strip()
    text = re.sub(r'https?://\S+',' <URL> ', text)
    text = re.sub(r'\b\d{6,}\b', ' <ID> ', text)
    text = re.sub(r'\s+', ' ', text)
    return text

# ---------- LOAD THE CSV YOU DOWNLOADED ----------
df = pd.read_csv("complaints_data.csv")     # make sure this file is in same folder
df['text'] = df['complaint_text'].fillna('').map(preprocess)

X = df['text']
y = df['priority']

# ---------- SPLIT ----------
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

# ---------- MODEL PIPELINE ----------
pipe = Pipeline([
    ("tfidf", TfidfVectorizer(ngram_range=(1,2), min_df=1)),
    ("clf", LogisticRegression(max_iter=1000, class_weight='balanced'))
])

# ---------- TRAIN ----------
pipe.fit(X_train, y_train)

# ---------- EVALUATE ----------
y_pred = pipe.predict(X_test)
print(classification_report(y_test, y_pred))
print(confusion_matrix(y_test, y_pred))

# ---------- SAVE MODEL ----------
joblib.dump(pipe, "priority_model.pkl")

print("\nMODEL TRAINED & SAVED SUCCESSFULLY ✅")
