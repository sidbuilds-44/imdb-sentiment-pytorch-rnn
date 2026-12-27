# IMDb Movie Review Sentiment Classification (PyTorch RNN)

A natural language processing notebook that preprocesses IMDb movie reviews with **NLTK**, converts them into 5,000-dimensional **TF-IDF** features, and trains a **PyTorch RNN** for binary sentiment classification, reaching **85.67% test accuracy**.

## Dataset
- **File:** `IMDB Dataset.csv` (50,000 raw rows, 2 columns: `review`, `sentiment`; 0 missing values)
- **Deduplication:** Dropped exact duplicates to **49,582 rows** (`positive`: 24,884; `negative`: 24,698)
- **Target Encoding:** `LabelEncoder` on `sentiment` (`0` / `1`)

## Text Preprocessing & Feature Engineering
- Lowercasing, URL stripping (`http\S+`), punctuation removal (`[^A-Za-z0-9\s]`), and HTML tag regex cleanup (`<.*?>`)
- Tokenization and English stopword removal via `nltk` (`word_tokenize`, `stopwords`)
- Stemming with `PorterStemmer`
- Vectorization with `TfidfVectorizer(max_features=5000)` producing a `(49582, 5000)` sparse matrix

## Train/Test Split & DataLoaders
- **Split:** `80/20` (`test_size=0.2, random_state=42`) → **39,665** train, **9,917** test samples
- **DataLoaders:** Dense float tensors in `TensorDataset` and `DataLoader` (`batch_size=64`, `shuffle=True`)

## Model & Training
- **Architecture:** Single-layer `nn.RNN(input_size=5000, hidden_size=128, batch_first=True)` with `nn.Linear(128, 1)`
- **Loss & Optimizer:** `BCELoss` (after `torch.sigmoid`) with `Adam`
- **Training:** 10 epochs with `unsqueeze(1)` sequence input; logged batch losses varied across epochs (e.g., `0.3962` at epoch 1, `0.1363` at epoch 9, `0.3015` at epoch 10)

## Evaluation
- **Test Accuracy:** `85.67%` (`85.67106988000404%` at threshold `0.5` under `model.eval()` and `torch.no_grad()`)

## Project Structure
```text
├── notebooks/
│   └── imdb_sentiment_rnn.ipynb
├── data/
│   └── IMDB Dataset.csv
├── requirements.txt
└── README.md
```

## Setup & Usage
```bash
pip install -r requirements.txt
jupyter notebook notebooks/imdb_sentiment_rnn.ipynb
```

