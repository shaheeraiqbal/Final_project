Flipkart review sentiment analyser
-------------------------------------------------------

# Flipkart Product Reviews Sentiment Analysis Pipeline

An end-to-end Machine Learning pipeline for classifying consumer sentiment from Flipkart product reviews. This project implements a robust NLP workflow, automated hyperparameter tuning, and experiment tracking to compare multiple classification algorithms.

## 🚀 Overview
This repository contains a complete sentiment analysis system that transforms raw product reviews into actionable insights. It categorizes reviews into **Positive** and **Negative** sentiments based on user ratings, utilizing state-of-the-art NLP preprocessing and machine learning optimization techniques.

### Key Features
- **Advanced Text Preprocessing**: Automated cleaning including URL removal, lemmatization, stop-word filtering, and N-gram vectorization (TF-IDF).
- **Multi-Model Comparison**: Evaluates and logs performance for:
    - Support Vector Machine (SVM)
    - Logistic Regression
    - Multinomial Naive Bayes
    - XGBoost Classifier
- **Automated Hyperparameter Tuning**: Uses **Optuna** to find optimal model parameters via Bayesian optimization.
- **Experiment Tracking**: Integrated with **MLflow** to track metrics (accuracy, F1-score), parameters, training time, and model artifacts.
- **Production Ready**: Includes a `Pipeline` architecture for seamless feature extraction and inference.

## 🛠️ Tech Stack
- **Language**: Python 3.x
- **NLP**: NLTK, Scikit-learn (TF-IDF, CountVectorizer)
- **ML Frameworks**: Scikit-learn, XGBoost
- **Optimization**: Optuna
- **Tracking & Logging**: MLflow
- **Data Manipulation**: Pandas, NumPy

## 📋 Pipeline Workflow
1.  **Data Loading**: Imports product reviews (supports CSV format).
2.  **Label Engineering**: Converts 5-star ratings into binary classes (Positive: 4-5, Negative: 1-2, Neutral: Removed).
3.  **NLP Preprocessing**:
    *   Regex-based cleaning (URLs, emails, special characters).
    *   Tokenization and Lemmatization.
    *   TF-IDF Vectorization with Bi-grams.
4.  **Hyperparameter Optimization**: Optuna executes trials to maximize CV accuracy for each algorithm.
5.  **MLflow Logging**: Each run logs:
    *   Primary Metrics: Train/Test Accuracy, Fit Time.
    *   System Metrics: Model size (bytes).
    *   Artifacts: Saved `.pkl` model files.

## 📈 Model Performance & Tracking
The project is designed to help you select the best model based on a trade-off between **Accuracy**, **Inference Speed**, and **Model Size**. 

To view the experiment dashboard:
```bash
mlflow ui
```

## 💻 Getting Started

### Prerequisites
```bash
pip install pandas numpy scikit-learn nltk xgboost mlflow optuna joblib
```

### Usage
1. Place your dataset as `data.csv` in the root directory.
2. Run the analysis script:
```python
python sentiment_analysis.py
```

## 📊 Summary of Results
The pipeline outputs a summary table comparing:
- **CV Accuracy**: Mean cross-validation score during tuning.
- **Test Accuracy**: Performance on unseen data.
- **Fit Time**: Computational efficiency.
- **Model Size**: Storage footprint of the serialized model.

---

### Project Structure
- `sentiment_analysis.py`: Main class-based implementation of the pipeline.
- `mlruns/`: Directory containing MLflow experiment data.
- `README.md`: Project documentation.

### License
This project is open-source and available under the MIT License.
