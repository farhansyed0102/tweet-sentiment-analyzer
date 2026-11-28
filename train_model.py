import argparse
from pathlib import Path

from sentiment.model import train_and_save


BASE_DIR = Path(__file__).resolve().parent


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the tweet sentiment classifier.")
    parser.add_argument(
        "--data",
        type=Path,
        default=BASE_DIR / "data" / "tweets.csv",
        help="CSV file containing text and sentiment columns",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=BASE_DIR / "model" / "sentiment_model.joblib",
        help="Destination for the trained model",
    )
    args = parser.parse_args()

    try:
        result = train_and_save(args.data, args.model)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Training failed: {error}\n")

    print(f"Training complete: {result.train_size} training rows, {result.test_size} test rows")
    print(f"Test accuracy: {result.accuracy:.1%}\n")
    print("Classification report (labels: negative, neutral, positive):")
    print(result.report)
    print("Confusion matrix (rows: actual, columns: predicted):")
    for label, row in zip(("negative", "neutral", "positive"), result.confusion_matrix):
        print(f"{label:>8}: {row}")
    print(f"\nModel saved to {args.model}")


if __name__ == "__main__":
    main()
