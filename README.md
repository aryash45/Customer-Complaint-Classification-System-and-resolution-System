# Customer Complaint Classification and Resolution System

A traditional, non-transformer NLP system that classifies consumer complaints and suggests a first-step resolution. It uses TF-IDF features with three classical machine-learning models, then selects the best-performing model for inference.

## Features

- Cleans and lemmatizes complaint text with NLTK.
- Converts text into unigram and bigram TF-IDF features.
- Compares Multinomial Naive Bayes, Logistic Regression, and Linear SVM.
- Uses Linear SVM as the final classifier.
- Provides category-specific resolution recommendations.
- Includes a portable inference pipeline and basic tests.

## Complaint categories

- Credit card
- Credit reporting
- Debt collection
- Mortgages and loans
- Retail banking

## Project structure

```text
.
├── data/complaints_processed.csv
├── nontransformer.ipynb
├── app.py
├── model_pipeline.py
├── complaint_pipeline.joblib
└── requirements.txt
```

## Setup

Python 3.13 is recommended.

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS/Linux
# source .venv/bin/activate

pip install -r requirements.txt
```

The notebook downloads the required NLTK resources in its setup cell. If you use the standalone pipeline, make sure the NLTK resources `punkt`, `punkt_tab`, `stopwords`, `wordnet`, and `omw-1.4` are available.

## Run inference

The combined pipeline is included, so the app can start immediately. The notebook can still be run to retrain the model.

```bash
python model_pipeline.py
```

Or use the pipeline in Python:

```python
import joblib

pipeline = joblib.load("complaint_pipeline.joblib")
category = pipeline.predict([
    "I do not recognize a charge on my credit card."
])[0]
print(category)
```

## Run the frontend

Run the notebook once to generate the model artifacts, then start the app:

```bash
streamlit run app.py
```

Open the local URL shown by Streamlit, enter a complaint, and select **Classify complaint**.

## Run the notebook

Open `nontransformer.ipynb` in Jupyter and run the cells in order. The notebook loads the dataset, removes missing and duplicate records, trains and evaluates the models, saves the artifacts, and runs example complaints through the resolution system.

## Results

On the included holdout split, the Linear SVM achieved approximately:

- Accuracy: **85.8%**
- Macro F1: **84.3%**
- Weighted F1: **85.9%**

These are notebook results from a random 80/20 split and should be treated as a baseline rather than a production guarantee.

## Notes

This project is intended for demonstration and research. Recommendations are informational and should be reviewed by an appropriate support or compliance team before operational use.
