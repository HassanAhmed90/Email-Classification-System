import re
import string
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

class Preprocessor:
    def __init__(self):
        try:
            self.stop_words = set(stopwords.words('english'))
        except:
            # Fallback if nltk data not downloaded yet
            self.stop_words = set()
        self.lemmatizer = WordNetLemmatizer()

    def clean_text(self, text):
        """
        Enhanced text preprocessing:
        1. Convert to lowercase
        2. Remove punctuation and numbers
        3. Tokenize
        4. Remove stop words
        5. Lemmatize
        """
        if not isinstance(text, str):
            return ""
        
        # Lowercase
        text = text.lower()
        
        # Remove punctuation
        text = text.translate(str.maketrans('', '', string.punctuation))
        
        # Remove numbers
        text = re.sub(r'\d+', '', text)
        
        # Tokenize
        tokens = word_tokenize(text)
        
        # Remove stop words and lemmatize
        cleaned_tokens = [
            self.lemmatizer.lemmatize(token) 
            for token in tokens 
            if token not in self.stop_words
        ]
        
        return " ".join(cleaned_tokens)

    def preprocess_list(self, texts):
        return [self.clean_text(t) for t in texts]
