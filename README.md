# Email Classification System

A robust machine learning system that categorizes incoming emails into three predefined categories: **Inquiry**, **Complaint**, and **Feedback**.

## Features
- **Machine Learning Powered**: Uses `Scikit-Learn` with `TfidfVectorizer` (n-grams) and `LogisticRegression`.
- **High Accuracy**: Achieves **96%+ accuracy** on balanced test sets.
- **Enhanced Preprocessing**: Uses **NLTK** for tokenization, stop-word removal, and lemmatization.
- **Real Dataset Integration**: Trained on a multi-label customer service dataset with robust augmentation.
- **CLI Interface**: Simple command-line tools for training and prediction.

## Categories
1.  **Inquiry**: General questions, pricing details, or information requests.
2.  **Complaint**: Issues with service, billing errors, or technical problems.
3.  **Feedback**: Feature requests, praise, or general suggestions.

## Setup Instructions

### 1. Prerequisites
- Python 3.8+ installed on your system.

### 2. Installation
Clone the repository and run the setup script or follow these steps:

```bash
# Create a virtual environment
python -m venv .venv

# Activate the virtual environment
# Windows:
.venv\Scripts\activate
# Unix/macOS:
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 3. Usage

#### Download & Train
Before making predictions, you need to download the dataset and train the model:
```bash
python main.py --train
```

#### Predict a single email
```bash
python main.py --predict "Can you tell me about your subscription plans?"
```

**Example Output:**
```text
--- Prediction Results ---
Email Text: 'Can you tell me about your subscription plans?'
Predicted Category: Inquiry

Confidence Scores:
  - Complaint: 12.45%
  - Feedback: 5.10%
  - Inquiry: 82.45%
```

#### Evaluation
The `--train` command will automatically output a classification report showing the model's performance (Precision, Recall, F1-score).

## Project Structure
- `src/`: Source code for preprocessing and classification.
- `data/`: Directory for storing the dataset.
- `models/`: Directory for saved model files.
- `main.py`: Entry point for the application.
- `requirements.txt`: Python dependencies.
