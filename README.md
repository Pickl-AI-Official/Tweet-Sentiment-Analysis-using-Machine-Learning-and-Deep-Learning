# Tweet-Sentiment-Analysis-using-Machine-Learning-and-Deep-Learning

This project is an end-to-end NLP disaster detection pipeline that turns raw, noisy social media posts into reliable crisis signals you can actually use. Feed it any tweet — for example, *"13,000 people receive #wildfires evacuation orders in California"* — and the system tokenizes the text, processes it through trained neural representations, and classifies whether the post reports a real emergency (`1`) or everyday chatter (`0`). Rather than relying on a single algorithm, the workflow systematically benchmarks eight distinct architectures—spanning classical TF-IDF Naive Bayes, custom dense embedding networks, sequential RNNs (LSTM, GRU, Bidirectional), 1D CNNs, and Google's Universal Sentence Encoder—on over 7,600 labeled tweets. Every model is evaluated against a standardized validation split using accuracy, precision, recall, and F1-score to identify the strongest performer. Under the hood, Keras `TextVectorization` and 128-dimensional embedding layers handle text preprocessing, while TensorFlow Hub powers transfer learning. To make the pipeline production-ready, the top custom model is reconstructed to accept clean numeric token arrays, with its trained weights and vocabulary exported into standalone `.keras` and `.json` artifacts alongside exact library version logs. The result is a benchmarked, reproducible, and deployment-ready text classification system built for real-time disaster monitoring.

## Key Highlights
* **Data Preprocessing:** Cleans and splits 7,613 labeled tweets using Keras `TextVectorization` and 128D embeddings.
* **Classical & Dense Models:** Benchmarks TF-IDF Naive Bayes (77.82%) against custom dense neural networks (up to 78.74%).
* **Sequential & Hybrid Nets:** Tests LSTM, GRU, Bidirectional RNN, and Conv1D architectures to evaluate sequence modeling.
* **Transfer Learning:** Achieves a peak 79.00% accuracy using Google's Universal Sentence Encoder (USE v4).
* **Production Export:** Saves a numeric-input `.keras` model, JSON vocabulary, and exact environment logs for deployment.

## Dataset
The notebook uses the **Kaggle "NLP Getting Started"** dataset (`nlp_getting_started.zip`), specifically `train.csv`:
* **Total Samples:** 7,613 tweets
* **Columns:** `id`, `keyword`, `location`, `text`, `target`
* **Class Balance:** ~42.97% Disaster (`1` — 3,271 rows) vs. ~57.03% Non-Disaster (`0` — 4,342 rows)
* **Train / Validation Split:** 90% Training (6,851 samples) / 10% Validation (762 samples)

## Model Benchmark Results

| Model | Architecture / Approach | Accuracy (%) | Precision | Recall | F1-Score |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Model 0** | TF-IDF + Multinomial Naive Bayes (Baseline) | 77.82% | 0.7930 | 0.7782 | 0.7704 |
| **Model 1** | Simple Dense + `GlobalAveragePooling1D` | 78.74% | 0.7882 | 0.7874 | 0.7853 |
| **Model 1b** | Simple Dense + `GlobalMaxPooling1D` | 78.48% | 0.7855 | 0.7848 | 0.7827 |
| **Model 2** | LSTM (64 units) | 75.85% | 0.7577 | 0.7585 | 0.7576 |
| **Model 3** | Stacked GRU + LSTM (64 units each) | 76.77% | 0.7676 | 0.7677 | 0.7658 |
| **Model 4** | Bidirectional LSTM (64 units) | 72.97% | 0.7291 | 0.7297 | 0.7293 |
| **Model 5** | Hybrid LSTM + Conv1D | 73.10% | 0.7305 | 0.7310 | 0.7307 |
| **Model 6** | **Universal Sentence Encoder (USE v4)** | **79.00%** | **0.7901** | **0.7900** | **0.7885** |

## Repository & Exported Artifacts
* `NPL_Tweets_Prediction (1).ipynb` — Main Google Colab / Jupyter notebook containing EDA, preprocessing, model training, evaluation, and export logic.
* `nlp_disaster_model.keras` — Saved end-to-end string-input Keras model (`model_1`).
* `nlp_disaster_model_numeric.keras` — Standalone numeric-input Keras model with transferred weights for clean production inference.
* `vectorizer_vocab.json` — Exported 10,000-token vocabulary from the `TextVectorization` layer.
* `nlp_disaster_prediction.pkl` / `text_vectorizer.pkl` — Pickled model and vectorizer objects.

## Environment & Versions
* **Python 3** (Google Colab)
* **TensorFlow:** `2.19.0`
* **Keras:** `3.10.0`
* **Scikit-Learn:** `1.6.1`
* **Pandas:** `2.2.2`
* **NumPy:** `2.0.2`
* **Joblib:** `1.5.2`

## How to Run
1. Upload `nlp_getting_started.zip` into your Google Colab environment under `/content/`.
2. Open `NPL_Tweets_Prediction (1).ipynb` in Google Colab or Jupyter Notebook.
3. Run all cells sequentially to unzip the dataset, train and compare all 8 models, and export the deployment artifacts.
```[cite: 1]
