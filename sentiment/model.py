import csv
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple, Union

import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer


LABELS = ("negative", "neutral", "positive")


@dataclass(frozen=True)
class TrainingResult:
    accuracy: float
    train_size: int
    test_size: int
    report: str
    confusion_matrix: List[List[int]]


@dataclass(frozen=True)
class Prediction:
    label: str
    confidence: float
    probabilities: Dict[str, float]


def load_dataset(dataset_path: Union[str, Path]) -> Tuple[List[str], List[str]]:
    texts = []
    labels = []
    with Path(dataset_path).open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames is None or not {"text", "sentiment"}.issubset(reader.fieldnames):
            raise ValueError("The CSV must contain 'text' and 'sentiment' columns.")
        for row in reader:
            text = (row.get("text") or "").strip()
            label = (row.get("sentiment") or "").strip().lower()
            if not text or label not in LABELS:
                raise ValueError("Every row needs text and a positive, negative, or neutral label.")
            texts.append(text)
            labels.append(label)

    counts = Counter(labels)
    if any(counts[label] < 2 for label in LABELS):
        raise ValueError("The dataset needs at least two examples for each sentiment.")
    return texts, labels


def build_pipeline() -> Pipeline:
    return Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    lowercase=True,
                    strip_accents="unicode",
                    ngram_range=(1, 2),
                    sublinear_tf=True,
                ),
            ),
            (
                "classifier",
                LogisticRegression(max_iter=1000, random_state=42),
            ),
        ]
    )


def train_and_save(
    dataset_path: Union[str, Path], model_path: Union[str, Path]
) -> TrainingResult:
    texts, labels = load_dataset(dataset_path)
    train_texts, test_texts, train_labels, test_labels = train_test_split(
        texts,
        labels,
        test_size=0.25,
        random_state=42,
        stratify=labels,
    )

    pipeline = build_pipeline()
    pipeline.fit(train_texts, train_labels)
    predictions = pipeline.predict(test_texts)
    accuracy = accuracy_score(test_labels, predictions)
    report = classification_report(test_labels, predictions, labels=LABELS, zero_division=0)
    matrix = confusion_matrix(test_labels, predictions, labels=LABELS).tolist()

    model_path = Path(model_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, model_path)
    return TrainingResult(
        accuracy=accuracy,
        train_size=len(train_texts),
        test_size=len(test_texts),
        report=report,
        confusion_matrix=matrix,
    )


class SentimentAnalyzer:
    def __init__(self, model_path: Union[str, Path]) -> None:
        model_path = Path(model_path)
        if not model_path.is_file():
            raise FileNotFoundError(
                f"Model not found at {model_path}. Run 'python train_model.py' first."
            )
        self.model = joblib.load(model_path)

    def predict(self, text: str) -> Prediction:
        text = text.strip()
        if not text:
            raise ValueError("Enter some text to analyze.")

        probabilities = self.model.predict_proba([text])[0]
        classes = self.model.classes_
        best_index = max(range(len(probabilities)), key=lambda index: probabilities[index])
        scores = {
            str(label): float(probability)
            for label, probability in zip(classes, probabilities)
        }
        return Prediction(
            label=str(classes[best_index]),
            confidence=float(probabilities[best_index]),
            probabilities=scores,
        )
