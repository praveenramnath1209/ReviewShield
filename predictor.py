import os
import joblib
import numpy as np
import pandas as pd
from typing import Dict, Any
from scipy.sparse import hstack, csr_matrix

from preprocess import clean_text, extract_style_features, STYLE_FEATURE_NAMES

# Paths to the serialized artifacts
MODEL_PATH = "model/fake_review_model.pkl"
VECTORIZER_PATH = "model/tfidf_vectorizer.pkl"
SCALER_PATH = "model/style_scaler.pkl"

# Global cache for the model, vectorizer, and scaler
_model = None
_vectorizer = None
_scaler = None


def _load_model_assets() -> None:
    """
    Loads the trained model, vectorizer, and style-feature scaler from the
    filesystem if not already cached.
    """
    global _model, _vectorizer, _scaler
    if _model is None or _vectorizer is None or _scaler is None:
        missing = [
            p for p in (MODEL_PATH, VECTORIZER_PATH, SCALER_PATH)
            if not os.path.exists(p)
        ]
        if missing:
            raise FileNotFoundError(
                f"Model files not found: {missing}. "
                "Please run model training first using 'python train_model.py'."
            )
        _model = joblib.load(MODEL_PATH)
        _vectorizer = joblib.load(VECTORIZER_PATH)
        _scaler = joblib.load(SCALER_PATH)


def predict_review(review: str) -> Dict[str, Any]:
    """
    Predicts whether a product review is Fake or Genuine.
    Uses TF-IDF lexical features combined with scaled stylistic features
    (exclamation density, ALL CAPS usage, length, etc.), fed into a
    CalibratedClassifierCV to get true probabilities.

    Args:
        review (str): The raw review text.

    Returns:
        Dict[str, Any]: A dictionary containing:
            - "review": The original review text
            - "prediction": The predicted class label ("Fake" or "Genuine")
            - "confidence": The probability of the predicted class (as percentage)
            - "prob_fake": The probability of the review being Fake (as percentage)
            - "prob_genuine": The probability of the review being Genuine (as percentage)
            - "error": An error message string, or None if successful
    """
    # 1. Null/Empty validation
    if not isinstance(review, str) or not review.strip():
        return {
            "review": review if isinstance(review, str) else "",
            "prediction": "Unknown",
            "confidence": 0.0,
            "prob_fake": 0.0,
            "prob_genuine": 0.0,
            "error": "Input is empty or invalid. Please enter some text."
        }

    # 2. Length validation
    trimmed_review = review.strip()
    if len(trimmed_review) < 5:
        return {
            "review": review,
            "prediction": "Unknown",
            "confidence": 0.0,
            "prob_fake": 0.0,
            "prob_genuine": 0.0,
            "error": "The review is too short to analyze. Minimum length is 5 characters."
        }

    # 3. Safe loading of model assets
    try:
        _load_model_assets()
    except FileNotFoundError as fnf_err:
        return {
            "review": review,
            "prediction": "Unknown",
            "confidence": 0.0,
            "prob_fake": 0.0,
            "prob_genuine": 0.0,
            "error": str(fnf_err)
        }
    except Exception as err:
        return {
            "review": review,
            "prediction": "Unknown",
            "confidence": 0.0,
            "prob_fake": 0.0,
            "prob_genuine": 0.0,
            "error": f"Failed to load model: {str(err)}"
        }

    # 4. Text cleaning
    cleaned = clean_text(trimmed_review)
    if not cleaned.strip():
        return {
            "review": review,
            "prediction": "Unknown",
            "confidence": 0.0,
            "prob_fake": 0.0,
            "prob_genuine": 0.0,
            "error": "Input contains no meaningful words after preprocessing (e.g. only stopwords/punctuation)."
        }

    try:
        # 5. Build TF-IDF features from cleaned text
        tfidf_vector = _vectorizer.transform([cleaned])

        # 5b. Build scaled stylistic features from RAW text (same as training)
        style_raw = extract_style_features(trimmed_review)
        style_array = np.array([[style_raw[name] for name in STYLE_FEATURE_NAMES]])
        style_scaled = _scaler.transform(style_array)

        # 5c. Combine into the same feature space the model was trained on
        combined_vector = hstack([tfidf_vector, csr_matrix(style_scaled)]).tocsr()

        # 6. Predict the class
        prediction = _model.predict(combined_vector)[0]

        # 7. Compute probability distributions
        classes = list(_model.classes_)
        probabilities = _model.predict_proba(combined_vector)[0]
        prob_dict = dict(zip(classes, probabilities))

        prob_fake = prob_dict.get("Fake", 0.0)
        prob_genuine = prob_dict.get("Genuine", 0.0)
        confidence = prob_dict.get(prediction, 0.0)

        return {
            "review": review,
            "prediction": prediction,
            "confidence": round(float(confidence) * 100, 2),
            "prob_fake": round(float(prob_fake) * 100, 2),
            "prob_genuine": round(float(prob_genuine) * 100, 2),
            "error": None
        }

    except Exception as exec_err:
        return {
            "review": review,
            "prediction": "Unknown",
            "confidence": 0.0,
            "prob_fake": 0.0,
            "prob_genuine": 0.0,
            "error": f"Error during prediction pipeline: {str(exec_err)}"
        }


if __name__ == "__main__":
    print("==================================================")
    print("🛡  ReviewShield AI: Predictor Command Line Test")
    print("==================================================")

    test_review = input("Enter a product review to analyze:\n")
    result = predict_review(test_review)

    print("\nAnalysis Result:")
    if result["error"]:
        print(f"❌ Error: {result['error']}")
    else:
        print(f"👉 Prediction: {result['prediction']}")
        print(f"👉 Confidence: {result['confidence']}%")
        print(f"👉 Probability Fake: {result['prob_fake']}%")
        print(f"👉 Probability Genuine: {result['prob_genuine']}%")
