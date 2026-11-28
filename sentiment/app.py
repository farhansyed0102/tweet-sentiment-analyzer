import tkinter as tk
from pathlib import Path
from tkinter import messagebox, ttk
from typing import Union

from .model import LABELS, Prediction, SentimentAnalyzer


EXAMPLES = {
    "positive": "I absolutely love this new phone. It works beautifully!",
    "negative": "This app keeps crashing and I am very frustrated.",
    "neutral": "The meeting starts at 10 AM in the main office.",
}


class SentimentApp:
    def __init__(self, root: tk.Tk, analyzer: SentimentAnalyzer) -> None:
        self.root = root
        self.analyzer = analyzer

        self.result_var = tk.StringVar(value="Enter text to analyze its sentiment.")
        self.confidence_var = tk.StringVar(value="")
        self.probabilities_var = tk.StringVar(value="")
        self.status_var = tk.StringVar(value="Ready")

        self._configure_window()
        self._build_layout()

    def _configure_window(self) -> None:
        self.root.title("Tweet Sentiment Analyzer")
        self.root.geometry("760x680")
        self.root.minsize(640, 600)

        style = ttk.Style()
        if "clam" in style.theme_names():
            style.theme_use("clam")
        style.configure("Title.TLabel", font=("Segoe UI", 23, "bold"))
        style.configure("TButton", padding=7)

    def _build_layout(self) -> None:
        container = ttk.Frame(self.root, padding=22)
        container.grid(sticky="nsew")
        self.root.rowconfigure(0, weight=1)
        self.root.columnconfigure(0, weight=1)
        container.columnconfigure(0, weight=1)

        ttk.Label(container, text="Tweet Sentiment Analyzer", style="Title.TLabel").grid(
            row=0, column=0, pady=(0, 8)
        )
        ttk.Label(
            container,
            text="Classify a tweet or short sentence as positive, negative, or neutral.",
            wraplength=680,
            justify="center",
        ).grid(row=1, column=0, pady=(0, 16))

        input_frame = ttk.LabelFrame(container, text="Text to analyze", padding=10)
        input_frame.grid(row=2, column=0, sticky="ew")
        input_frame.columnconfigure(0, weight=1)
        self.input_text = tk.Text(
            input_frame,
            height=7,
            wrap="word",
            font=("Segoe UI", 12),
            padx=10,
            pady=10,
            undo=True,
        )
        self.input_text.grid(row=0, column=0, sticky="ew")

        controls = ttk.Frame(container)
        controls.grid(row=3, column=0, pady=12)
        ttk.Button(controls, text="Analyze Sentiment", command=self.analyze_sentiment).grid(
            row=0, column=0, padx=4
        )
        ttk.Button(controls, text="Clear", command=self.clear).grid(row=0, column=1, padx=4)

        examples = ttk.LabelFrame(container, text="Load an example", padding=8)
        examples.grid(row=4, column=0, pady=(0, 14))
        for column, label in enumerate(LABELS):
            ttk.Button(
                examples,
                text=label.capitalize(),
                command=lambda sentiment=label: self.load_example(sentiment),
            ).grid(row=0, column=column, padx=5)

        result_frame = ttk.LabelFrame(container, text="Prediction", padding=18)
        result_frame.grid(row=5, column=0, sticky="ew")
        result_frame.columnconfigure(0, weight=1)
        self.result_label = tk.Label(
            result_frame,
            textvariable=self.result_var,
            font=("Segoe UI", 24, "bold"),
            wraplength=630,
        )
        self.result_label.grid(row=0, column=0, pady=(0, 10))
        ttk.Label(result_frame, textvariable=self.confidence_var, font=("Segoe UI", 11)).grid(
            row=1, column=0, pady=4
        )
        self.confidence_bar = ttk.Progressbar(result_frame, maximum=100, mode="determinate")
        self.confidence_bar.grid(row=2, column=0, sticky="ew", pady=8)
        ttk.Label(
            result_frame,
            textvariable=self.probabilities_var,
            wraplength=630,
            justify="center",
        ).grid(row=3, column=0, pady=4)

        ttk.Label(container, textvariable=self.status_var, wraplength=680, justify="center").grid(
            row=6, column=0, pady=(14, 4)
        )
        ttk.Label(
            container,
            text="Educational demo trained on a small sample dataset. Predictions may be incorrect.",
            wraplength=680,
            justify="center",
        ).grid(row=7, column=0, pady=(4, 0))
        self.input_text.focus_set()

    def _text(self) -> str:
        return self.input_text.get("1.0", "end-1c").strip()

    def load_example(self, sentiment: str) -> None:
        self.input_text.delete("1.0", "end")
        self.input_text.insert("1.0", EXAMPLES[sentiment])
        self.status_var.set(f"Loaded {sentiment} example")

    def analyze_sentiment(self) -> None:
        try:
            prediction = self.analyzer.predict(self._text())
        except ValueError as error:
            self.status_var.set(str(error))
            self.input_text.focus_set()
            return
        self._show_prediction(prediction)
        self.status_var.set("Analysis complete")

    def _show_prediction(self, prediction: Prediction) -> None:
        colors = {"positive": "#147d3f", "negative": "#b3261e", "neutral": "#4b5563"}
        self.result_var.set(prediction.label.upper())
        self.result_label.configure(foreground=colors[prediction.label])
        self.confidence_var.set(f"Confidence: {prediction.confidence:.1%}")
        self.confidence_bar.configure(value=prediction.confidence * 100)
        self.probabilities_var.set(
            "   |   ".join(
                f"{label.capitalize()}: {prediction.probabilities[label]:.1%}"
                for label in LABELS
            )
        )

    def clear(self) -> None:
        self.input_text.delete("1.0", "end")
        self.result_var.set("Enter text to analyze its sentiment.")
        self.result_label.configure(foreground="#202124")
        self.confidence_var.set("")
        self.probabilities_var.set("")
        self.confidence_bar.configure(value=0)
        self.status_var.set("Ready")
        self.input_text.focus_set()


def run_app(model_path: Union[str, Path]) -> None:
    root = tk.Tk()
    try:
        analyzer = SentimentAnalyzer(model_path)
    except FileNotFoundError as error:
        root.withdraw()
        messagebox.showerror("Model not found", str(error), parent=root)
        root.destroy()
        return
    SentimentApp(root, analyzer)
    root.mainloop()
