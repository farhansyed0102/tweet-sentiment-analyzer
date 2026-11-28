# Tweet Sentiment Analyzer

A machine-learning desktop application that classifies short text as **positive**, **negative**, or **neutral**. It uses TF-IDF text features and logistic regression, with a Tkinter interface for interactive predictions.

This is an educational demonstration trained on 75 hand-written examples. It does not connect to Twitter/X and is not intended for production sentiment analysis.

## Features

- Three-class sentiment classification
- TF-IDF features using individual words and two-word phrases
- Logistic-regression classifier with probability scores
- Stratified training and held-out test split
- Accuracy, classification report, and confusion matrix after training
- Saved model that can be reused without retraining
- Interactive desktop interface with examples and confidence scores
- Custom CSV dataset support

## Technologies

- Python 3.8+
- scikit-learn
- joblib
- Tkinter

## Setup

Create and activate a virtual environment, then install the dependencies:

```bash
python -m venv .venv
python -m pip install -r requirements.txt
```

On Windows, activate the environment with `.venv\Scripts\activate`. On macOS or Linux, use `source .venv/bin/activate`.

## Train the model

Run:

```bash
python train_model.py
```

The command loads `data/tweets.csv`, reserves 25% of the rows for testing, trains the classifier, prints evaluation metrics, and saves `model/sentiment_model.joblib`.

The test set is selected with a fixed random seed so results are reproducible. With the included dataset, the baseline uses 56 training rows and 19 test rows and achieves **52.6% test accuracy**. Accuracy on this small sample does not demonstrate how well the model would perform on real social-media data.

## Run the application

After training, run:

```bash
python main.py
```

Enter a tweet or short sentence and select **Analyze Sentiment**. You can also load a positive, negative, or neutral example. The application displays the predicted class, its confidence, and probabilities for all three classes.

## Use your own dataset

Provide a UTF-8 CSV file with `text` and `sentiment` columns:

```csv
text,sentiment
"I love this product",positive
"This is terrible",negative
"The meeting starts at noon",neutral
```

Labels must be `positive`, `negative`, or `neutral`, with at least two examples of each class. Train with your file using:

```bash
python train_model.py --data path/to/your_tweets.csv
```

A larger, representative, carefully labeled dataset is recommended for meaningful experiments.

## Project structure

```text
tweet-sentiment-analyzer/
├── data/
│   └── tweets.csv         # Hand-written educational training examples
├── model/
│   └── sentiment_model.joblib  # Created by train_model.py
├── sentiment/
│   ├── __init__.py
│   ├── app.py             # Tkinter interface
│   └── model.py           # Training, evaluation, and prediction
├── main.py                # Application entry point
├── train_model.py         # Training command
├── requirements.txt
└── README.md
```

## How the model works

1. `TfidfVectorizer` converts text into numerical features based on word and phrase importance.
2. `LogisticRegression` learns relationships between those features and sentiment labels.
3. The test split evaluates predictions on examples excluded from training.
4. `joblib` saves the complete preprocessing and classification pipeline.
5. `predict_proba` provides a probability-like confidence score for each class.

## Limitations and possible improvements

- The included dataset is small and cannot represent real-world language, sarcasm, slang, or every topic.
- Confidence scores are model outputs, not guarantees that predictions are correct.
- Replace the sample with a larger, ethically sourced dataset and evaluate with cross-validation.
- Add text cleaning experiments, bias analysis, and separate validation data.
- Add automated tests and application screenshots before publishing a polished portfolio release.
