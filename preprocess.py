import re
import string
import numpy as np
from typing import Any, Dict
import nltk

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# Download required NLTK resources silently
nltk.download("stopwords", quiet=True)
nltk.download("wordnet", quiet=True)
nltk.download("omw-1.4", quiet=True)

# Cache stopwords and lemmatizer for performance
stop_words = set(stopwords.words("english"))
lemmatizer = WordNetLemmatizer()


def clean_text(text: Any) -> str:
    """
    Cleans review text before training or prediction by applying the preprocessing pipeline.

    Steps:
    - Lowercase conversion
    - HTML tag removal
    - URL removal
    - Email address removal
    - Number removal
    - Punctuation removal
    - Extra whitespace removal
    - Tokenization
    - Stopword removal
    - Word Lemmatization

    Args:
        text (Any): The raw review text (expected to be string-like).

    Returns:
        str: The preprocessed and cleaned text.
    }
    """
    if not isinstance(text, str):
        return ""

    # Convert to lowercase
    text = text.lower()

    # Remove HTML tags (e.g. <br />)
    text = re.sub(r"<.*?>", " ", text)

    # Remove URLs (http, https, www)
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)

    # Remove email addresses
    text = re.sub(r"\S+@\S+", " ", text)

    # Remove numbers
    text = re.sub(r"\d+", " ", text)

    # Remove punctuation
    text = text.translate(str.maketrans("", "", string.punctuation))

    # Remove extra spaces and newlines
    text = re.sub(r"\s+", " ", text).strip()

    # Tokenize
    words = text.split()

    # Filter out stopwords and lemmatize remaining tokens
    cleaned_words = [
        lemmatizer.lemmatize(word)
        for word in words
        if word not in stop_words
    ]

    return " ".join(cleaned_words)


# Order matters — must match the column order used when building the numeric
# feature matrix in train_model.py and predictor.py.
STYLE_FEATURE_NAMES = [
    "review_length",
    "word_count",
    "sentence_count",
    "exclamation_count",
    "capital_word_count",
    "question_mark_count",
    "avg_word_length",
]


def extract_style_features(raw_text: Any) -> Dict[str, float]:
    """
    Computes stylistic/behavioral signal features from the RAW (uncleaned)
    review text. These are complementary to the TF-IDF lexical features and
    capture cues (exclamation spam, ALL CAPS emphasis, sentence structure)
    that get stripped out by clean_text()'s punctuation/case removal.

    Must be computed identically at both training time and inference time.
    """
    if not isinstance(raw_text, str) or not raw_text.strip():
        return {name: 0.0 for name in STYLE_FEATURE_NAMES}

    text = raw_text.strip()
    words = text.split()
    word_count = len(words)

    sentence_splits = re.split(r"[.!?]+", text)
    sentence_count = len(sentence_splits) - 1 if len(sentence_splits) > 1 else 1

    avg_word_length = (
        float(np.mean([len(w) for w in words])) if words else 0.0
    )

    return {
        "review_length": float(len(text)),
        "word_count": float(word_count),
        "sentence_count": float(sentence_count),
        "exclamation_count": float(text.count("!")),
        "capital_word_count": float(
            sum(1 for w in words if w.isupper() and len(w) > 1)
        ),
        "question_mark_count": float(text.count("?")),
        "avg_word_length": round(avg_word_length, 2),
    }