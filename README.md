# ReviewShield AI

A machine learning model that classifies product reviews as **Fake** or **Genuine**.

## How it works

- Text is cleaned (lowercased, stopwords removed, lemmatized) and converted to TF-IDF features.
- Stylistic features are extracted separately from the raw text: exclamation count, capital word count, review length, word count, sentence count, question mark count, average word length.
- Both feature sets are combined and fed into a calibrated LinearSVC classifier.
- Training data is a mix of a real labeled review dataset and a synthetically generated set covering common fake-review patterns (hype language, incentivized/paid disclosures, miracle-cure claims, bot-style repetition, keyword stuffing, marketing buzzwords).

## Project structure

```
generate_dataset.py   # builds the training dataset (real + synthetic)
train_model.py         # trains and evaluates the model
preprocess.py           # text cleaning + stylistic feature extraction
predictor.py             # loads the trained model and predicts on new text
app.py                     # Streamlit UI
dataset/                 # source and generated CSVs
model/                     # trained model, vectorizer, scaler, metrics
```

## Setup

```bash
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt
python -c "import nltk; nltk.download('stopwords'); nltk.download('wordnet'); nltk.download('omw-1.4')"
```

## Usage

Run the app:
```bash
streamlit run app.py
```

Or test the predictor directly:
```bash
python predictor.py
```

## Retraining

The trained model is already included in `model/`. To rebuild from scratch:

```bash
python generate_dataset.py
python train_model.py
```

## Evaluation notes

- `model/metrics.json` reports both an internal test-split accuracy and an external holdout accuracy measured on hand-written text not produced by the dataset generator. The external number is a more honest estimate of real-world performance, since it isn't affected by any overlap between training and test data coming from the same generator.
- The model can still be uncertain or wrong on review styles not represented in the training data. It is not a guaranteed fake-review detector.
