import argparse
import pickle
import os
from utils.transcriber import transcribe_video

def main():
    parser = argparse.ArgumentParser(description="Multimodal Forensic Tool")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--video_path", type=str, help="Path to the video file for transcription")
    group.add_argument("--text", type=str, help="Direct text input for credibility check")
    args = parser.parse_args()

    print("Initializing Multimodal Forensic Tool...")

    # Define model path
    model_path = "models/text_pac_model.pkl"

    if not os.path.exists(model_path):
        print(f"Error: Model file not found at {model_path}. Please ensure the model is trained and saved.")
        return

    # Load the model and vectorizer
    try:
        with open(model_path, 'rb') as f:
            pac_model, tfidf_vectorizer = pickle.load(f)
        print(f"Successfully loaded model and vectorizer from {model_path}")
    except Exception as e:
        print(f"Error loading model from {model_path}: {e}")
        return

    text_to_check = ""

    # Process based on input type
    if args.video_path:
        # Transcribe the video
        try:
            print(f"Starting video transcription for: {args.video_path}")
            text_to_check = transcribe_video(args.video_path)
            print("Transcription complete.")
        except FileNotFoundError as e:
            print(f"Error: {e}. Please ensure the video path is correct and FFmpeg is installed and in PATH.")
            return
        except Exception as e:
            print(f"Error during video transcription: {e}")
            return
    else:
        text_to_check = args.text

    # Predict veracity score
    if text_to_check:
        try:
            # Transform the text using the loaded vectorizer
            text_tfidf = tfidf_vectorizer.transform([text_to_check])
            
            # Predict veracity score
            veracity_score = pac_model.predict(text_tfidf)
            print(f"Veracity Score: {veracity_score[0]}")
        except Exception as e:
            print(f"Error predicting veracity score: {e}")
    else:
        print("No text available to check.")

if __name__ == "__main__":
    main()
