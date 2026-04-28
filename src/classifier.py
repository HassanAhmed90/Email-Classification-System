import pandas as pd
import joblib
import os
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
from src.preprocessor import Preprocessor

class EmailClassifier:
    def __init__(self, model_dir="models"):
        self.model_dir = model_dir
        self.vectorizer_path = os.path.join(model_dir, "vectorizer.joblib")
        self.model_path = os.path.join(model_dir, "classifier.joblib")
        self.vectorizer = None
        self.model = None
        self.preprocessor = Preprocessor()
        
        # Label mapping to Inquiry, Complaint, Feedback
        self.label_map = {
            'question': 'Inquiry',
            'complaint': 'Complaint',
            'technical_issue': 'Complaint',
            'praise': 'Feedback',
            'feature_request': 'Feedback'
        }

    def train(self, data_path):
        if not os.path.exists(self.model_dir):
            os.makedirs(self.model_dir)

        # Load data
        df = pd.read_csv(data_path)
        
        # Map labels
        df['target'] = df['label'].map(self.label_map)
        # Drop rows with unmapped labels if any
        df = df.dropna(subset=['target'])
        
        # Preprocess text
        print("Preprocessing text...")
        df['clean_text'] = df['text'].apply(self.preprocessor.clean_text)
        
        # Feature extraction - added n-grams
        print("Vectorizing...")
        self.vectorizer = TfidfVectorizer(
            max_features=5000, 
            stop_words='english',
            ngram_range=(1, 2), # Using bi-grams
            sublinear_tf=True
        )
        X = self.vectorizer.fit_transform(df['clean_text'])
        y = df['target']
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
        
        # Train model - tuned parameters
        print("Training model...")
        self.model = LogisticRegression(max_iter=2000, C=10, solver='liblinear')
        self.model.fit(X_train, y_train)
        
        # Evaluate
        y_pred = self.model.predict(X_test)
        report = classification_report(y_test, y_pred)
        print("Model trained. Classification Report:\n", report)
        
        # Save models
        joblib.dump(self.vectorizer, self.vectorizer_path)
        joblib.dump(self.model, self.model_path)
        print(f"Models saved to {self.model_dir}")
        
        return report

    def load_models(self):
        if os.path.exists(self.vectorizer_path) and os.path.exists(self.model_path):
            self.vectorizer = joblib.load(self.vectorizer_path)
            self.model = joblib.load(self.model_path)
            return True
        return False

    def predict(self, text):
        if self.vectorizer is None or self.model is None:
            if not self.load_models():
                return None, None
        
        clean_text = self.preprocessor.clean_text(text)
        features = self.vectorizer.transform([clean_text])
        prediction = self.model.predict(features)[0]
        
        # Get probabilities
        probabilities = self.model.predict_proba(features)[0]
        confidence_map = dict(zip(self.model.classes_, probabilities))
        
        return prediction, confidence_map
