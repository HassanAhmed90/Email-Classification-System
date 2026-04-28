import argparse
import sys
from src.data_downloader import download_data
from src.classifier import EmailClassifier

def main():
    parser = argparse.ArgumentParser(description="Email Classification System")
    parser.add_argument("--train", action="store_true", help="Train the model using the dataset")
    parser.add_argument("--predict", type=str, help="Predict the category of an email text")
    parser.add_argument("--download", action="store_true", help="Download the dataset")

    args = parser.parse_args()
    classifier = EmailClassifier()

    if args.download:
        download_data()
    
    if args.train:
        data_path = "data/feedback_aug.csv"
        import os
        if not os.path.exists(data_path):
            print(f"Dataset not found at {data_path}. Training on original data...")
            data_path = "data/feedback.csv"
            if not os.path.exists(data_path):
                print("Downloading original dataset...")
                download_data()
        classifier.train(data_path)

    if args.predict:
        prediction, confidence = classifier.predict(args.predict)
        if prediction:
            print(f"\n--- Prediction Results ---")
            print(f"Email Text: '{args.predict}'")
            print(f"Predicted Category: {prediction}")
            print(f"\nConfidence Scores:")
            for category, score in confidence.items():
                print(f"  - {category}: {score:.2%}")
        else:
            print("Error: Models not trained. Please run with --train first.")

    if not any(vars(args).values()):
        parser.print_help()

if __name__ == "__main__":
    main()
