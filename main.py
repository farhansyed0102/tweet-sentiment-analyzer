from pathlib import Path

from sentiment.app import run_app


if __name__ == "__main__":
    model_path = Path(__file__).resolve().parent / "model" / "sentiment_model.joblib"
    run_app(model_path)
