import os
import json
import joblib
import numpy as np
import pandas as pd
from typing import Dict, Any, List, Tuple
from scipy.sparse import hstack, csr_matrix

from preprocess import clean_text, extract_style_features, STYLE_FEATURE_NAMES

from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold, cross_val_score
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

# Set path configurations
DATASET_PATH = "dataset/master_fake_review_dataset_100k.csv"
MODEL_DIR = "model"
MODEL_PATH = os.path.join(MODEL_DIR, "fake_review_model.pkl")
VECTORIZER_PATH = os.path.join(MODEL_DIR, "tfidf_vectorizer.pkl")
SCALER_PATH = os.path.join(MODEL_DIR, "style_scaler.pkl")
METRICS_PATH = os.path.join(MODEL_DIR, "metrics.json")

# A small, hand-written, non-templated holdout set used ONLY for honest
# generalization evaluation. None of this text (or anything close to it) is
# in the generator's template pools, so accuracy here reflects real-world
# behavior far better than a random split of templated/synthetic data does.
EXTERNAL_HOLDOUT: List[Tuple[str, str]] = [
    ("Received this product for free from the brand in exchange for my honest opinion.", "Fake"),
    ("I was contacted by the seller and offered a refund if I posted a five star review.", "Fake"),
    ("As an Amazon Vine reviewer I received this at no cost.", "Fake"),
    ("My cousin who works for the company gave me this to try and asked me to leave feedback.", "Fake"),
    ("Incredible value, incredible quality, incredible service, just incredible all around honestly.", "Fake"),
    ("This is honestly the greatest thing I have purchased in my entire life, no cap.", "Fake"),
    ("Five stars is not enough, this deserves ten stars, everyone needs to buy this immediately.", "Fake"),
    ("Perfect. Just perfect. Could not ask for anything more from a product like this.", "Fake"),
    ("This exceeded my expectations in every possible way, I could not be happier with my purchase.", "Fake"),
    ("Bought this on a whim and honestly it changed the way I think about kitchen gadgets forever.", "Fake"),
    ("The packaging was pristine, delivery was on time, and the product performs exactly as described.", "Genuine"),
    ("It works fine I guess, does what it says, nothing special but nothing terrible either.", "Genuine"),
    ("The zipper broke on day two and customer support never responded to my emails.", "Genuine"),
    ("I have used this every single day for the past three months and it still works like new.", "Genuine"),
    ("Decent for the price but I probably would not buy it again given the sizing issues.", "Genuine"),
    ("Took a star off because the manual was confusing, otherwise does the job.", "Genuine"),
    ("Arrived a day late but everything else about the purchase was fine.", "Genuine"),
    ("Not bad, not great, does what I need it to for now.", "Genuine"),
    ("My kid uses this for homework every evening, holding up fine so far.", "Genuine"),
    ("A bit noisy when running but otherwise gets the job done.", "Genuine"),
    ("This literally cured my back pain in one day, I've already ordered five more for my whole family.", "Fake"),
    ("I run a small review page and was paid by the seller to post this, but honestly it's decent.", "Fake"),
    ("Fit was a little tight around the shoulders, had to size up. Material feels nice otherwise.", "Genuine"),
]


def build_style_matrix(reviews: pd.Series) -> np.ndarray:
    """Builds the numeric stylistic feature matrix from RAW review text,
    using the same extraction logic as inference time (predictor.py)."""
    rows = [extract_style_features(r) for r in reviews]
    return np.array([[row[name] for name in STYLE_FEATURE_NAMES] for row in rows])


def train_and_evaluate() -> None:
    print("==================================================")
    print("ReviewShield AI: Model Training Pipeline")
    print("==================================================")

    # 1. Load Dataset
    if not os.path.exists(DATASET_PATH):
        raise FileNotFoundError(f"Dataset not found at {DATASET_PATH}")

    print(f"Loading dataset from: {DATASET_PATH} ...")
    df = pd.read_csv(DATASET_PATH)
    print(f"Total rows loaded: {len(df)}")

    df = df[["review", "label", "source"]]
    df = df.dropna()

    # Leakage guard: drop exact-duplicate review text so the same string
    # can never appear in both train and test splits.
    before = len(df)
    df = df.drop_duplicates(subset=["review"])
    print(f"Rows after dropping duplicate review text: {len(df)} (removed {before - len(df)})")
    print(f"Class distribution:\n{df['label'].value_counts()}")

    # 2. Text Cleaning (for TF-IDF)
    print("\nCleaning reviews (HTML tags, URLs, numbers, stop words, lemmatization)...")
    df["clean_review"] = df["review"].apply(clean_text)
    df = df[df["clean_review"].str.strip() != ""]
    print(f"Rows after filtering empty cleaned reviews: {len(df)}")

    y = df["label"]

    # 3. TF-IDF Vectorization (lexical features)
    print("\nVectorizing text with TF-IDF...")
    vectorizer = TfidfVectorizer(
        max_features=30000,
        ngram_range=(1, 2),
        min_df=3,
        max_df=0.9,
        sublinear_tf=True
    )
    X_tfidf = vectorizer.fit_transform(df["clean_review"])
    print(f"TF-IDF Matrix Shape: {X_tfidf.shape}")

    # 3b. Stylistic feature matrix (exclamation/caps/length signals stripped
    # out of clean_review by preprocessing) + scaling, combined with TF-IDF.
    print("Extracting stylistic features (exclamations, caps, length, etc.)...")
    style_raw = build_style_matrix(df["review"])
    scaler = StandardScaler()
    style_scaled = scaler.fit_transform(style_raw)

    X_combined = hstack([X_tfidf, csr_matrix(style_scaled)]).tocsr()
    print(f"Combined Feature Matrix Shape: {X_combined.shape}")

    # 4. Train/Test Split
    # Stratify on label + source jointly so both classes AND both data
    # sources (real vs synthetic) are represented proportionally in test.
    strat_key = df["label"] + "_" + df["source"]
    X_train, X_test, y_train, y_test = train_test_split(
        X_combined,
        y,
        test_size=0.2,
        random_state=42,
        stratify=strat_key
    )
    print(f"Train Set Size: {X_train.shape[0]} reviews")
    print(f"Test Set Size: {X_test.shape[0]} reviews")

    # 5. Hyperparameter Tuning using GridSearchCV
    print("\nTuning LinearSVC hyperparameters using GridSearchCV...")
    base_svc = LinearSVC(
        random_state=42,
        class_weight="balanced",
        max_iter=3000
    )
    param_grid = {'C': [0.01, 0.1, 0.5, 1.0, 5.0, 10.0]}
    cv_strat = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    grid_search = GridSearchCV(
        estimator=base_svc,
        param_grid=param_grid,
        scoring='f1_macro',
        cv=cv_strat,
        n_jobs=-1,
        verbose=1
    )
    grid_search.fit(X_train, y_train)
    best_c = grid_search.best_params_['C']
    best_svc = grid_search.best_estimator_
    print(f"Best C Parameter: {best_c}")
    print(f"Best Training Cross-Validation F1-Macro Score: {grid_search.best_score_:.4f}")

    # 6. Model Calibration via CalibratedClassifierCV
    print("\nWrapping best estimator with CalibratedClassifierCV (Platt Scaling)...")
    calibrated_model = CalibratedClassifierCV(
        estimator=best_svc,
        method='sigmoid',
        cv=5
    )
    calibrated_model.fit(X_train, y_train)

    # 7. Evaluate on (deduped, non-leaking) Test Set
    print("\nEvaluating calibrated model on Test Set...")
    y_pred = calibrated_model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)
    precision_gen = precision_score(y_test, y_pred, pos_label="Genuine")
    recall_gen = recall_score(y_test, y_pred, pos_label="Genuine")
    f1_gen = f1_score(y_test, y_pred, pos_label="Genuine")

    precision_fake = precision_score(y_test, y_pred, pos_label="Fake")
    recall_fake = recall_score(y_test, y_pred, pos_label="Fake")
    f1_fake = f1_score(y_test, y_pred, pos_label="Fake")

    macro_f1 = f1_score(y_test, y_pred, average="macro")
    conf_mat = confusion_matrix(y_test, y_pred)
    class_report = classification_report(y_test, y_pred)

    print("\n---------------- MODEL METRICS (internal test split) ----------------")
    print(f"Accuracy:        {accuracy * 100:.2f}%")
    print(f"Genuine F1-Score:{f1_gen * 100:.2f}%")
    print(f"Fake F1-Score:   {f1_fake * 100:.2f}%")
    print(f"Macro F1-Score:  {macro_f1 * 100:.2f}%")
    print("\nClassification Report:")
    print(class_report)
    print("Confusion Matrix:")
    print(conf_mat)
    print("-----------------------------------------------------------------------")

    # 7b. Evaluate on the EXTERNAL, hand-written, non-templated holdout set.
    # This is the number that actually reflects real-world generalization.
    print("\nEvaluating on external non-templated holdout set...")
    ext_texts = [t for t, _ in EXTERNAL_HOLDOUT]
    ext_labels = [l for _, l in EXTERNAL_HOLDOUT]
    ext_clean = [clean_text(t) for t in ext_texts]
    ext_tfidf = vectorizer.transform(ext_clean)
    ext_style = scaler.transform(build_style_matrix(pd.Series(ext_texts)))
    ext_combined = hstack([ext_tfidf, csr_matrix(ext_style)]).tocsr()
    ext_pred = calibrated_model.predict(ext_combined)
    ext_accuracy = accuracy_score(ext_labels, ext_pred)
    print(f"External Holdout Accuracy: {ext_accuracy * 100:.2f}%")
    for text, true_label, pred_label in zip(ext_texts, ext_labels, ext_pred):
        marker = "OK" if true_label == pred_label else "MISS"
        print(f"  [{marker}] true={true_label:8s} pred={pred_label:8s} | {text[:70]}")

    # 8. 5-Fold Cross-Validation on Full (train) Dataset
    print("\nComputing 5-Fold Cross-Validation on the training pool...")
    cv_scores = cross_val_score(
        calibrated_model,
        X_train,
        y_train,
        cv=cv_strat,
        scoring='accuracy',
        n_jobs=-1
    )
    mean_cv_accuracy = float(np.mean(cv_scores))
    std_cv_accuracy = float(np.std(cv_scores))
    print(f"Cross-Validation Accuracy Scores: {[round(float(s), 4) for s in cv_scores]}")
    print(f"Mean CV Accuracy: {mean_cv_accuracy * 100:.2f}% (+/- {std_cv_accuracy * 200:.2f}%)")

    # 9. Save Model, Vectorizer, Scaler, and Metrics
    os.makedirs(MODEL_DIR, exist_ok=True)

    print(f"\nSaving model to: {MODEL_PATH}")
    joblib.dump(calibrated_model, MODEL_PATH)

    print(f"Saving vectorizer to: {VECTORIZER_PATH}")
    joblib.dump(vectorizer, VECTORIZER_PATH)

    print(f"Saving style scaler to: {SCALER_PATH}")
    joblib.dump(scaler, SCALER_PATH)

    confusion_matrix_list = conf_mat.tolist()

    metrics_data = {
        "accuracy": round(float(accuracy), 4),
        "precision_genuine": round(float(precision_gen), 4),
        "recall_genuine": round(float(recall_gen), 4),
        "f1_genuine": round(float(f1_gen), 4),
        "precision_fake": round(float(precision_fake), 4),
        "recall_fake": round(float(recall_fake), 4),
        "f1_fake": round(float(f1_fake), 4),
        "macro_f1": round(float(macro_f1), 4),
        "cv_scores": [round(float(s), 4) for s in cv_scores],
        "mean_cv_accuracy": round(mean_cv_accuracy, 4),
        "std_cv_accuracy": round(std_cv_accuracy, 4),
        "confusion_matrix": confusion_matrix_list,
        "best_C": best_c,
        "external_holdout_accuracy": round(float(ext_accuracy), 4),
        "external_holdout_size": len(EXTERNAL_HOLDOUT),
        "note": "internal test-split accuracy reflects a deduplicated, source-stratified "
                "split; external_holdout_accuracy is measured on hand-written text not "
                "produced by the synthetic generator and is the better real-world signal."
    }

    print(f"Saving metrics to: {METRICS_PATH}")
    with open(METRICS_PATH, "w") as f:
        json.dump(metrics_data, f, indent=4)

    print("\nModel Training and Serialization Complete!")


if __name__ == "__main__":
    train_and_evaluate()
