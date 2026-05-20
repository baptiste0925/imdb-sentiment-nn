# IMDB Sentiment Classification
This project implements sentiment analysis on IMDB movie reviews using **TF‑IDF feature extraction + Feed‑Forward Neural Network**.
The model achieves around **90% accuracy** on the balanced 10‑k IMDB dataset.


## Environment & Dependencies
Install required packages before running:
```bash
pip install torch pandas numpy scikit‑learn nltk joblib
NLTK resources (punkt, stopwords, wordnet) are downloaded automatically during the first run.
No manual local NLTK file setup is required.
Model Architecture
Text preprocessing: lowercasing, punctuation removal, tokenization, stop‑word filtering, lemmatization
Feature engineering: TF‑IDF vectorization with unigram + bigram features
Neural network: 3‑layer feed‑forward network with ReLU activation and dropout regularization
Loss function: Binary Cross‑Entropy
Optimizer: Adam
Training logs will print epoch‑wise loss and test accuracy.After training, artifacts are saved automatically:
model.pt: trained neural network weights
vectorizer.pkl: TF‑IDF vectorizer
config.json: model hyperparameters
metrics.json: final accuracy and F1‑score
Performance
Dataset: IMDB balanced 10‑k reviews
Test Accuracy: ~88%
Test F1‑Score: ~88%
