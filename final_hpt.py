#Flipkart Product Reviews Sentiment Analysis
#Complete pipeline for sentiment classification


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import re
import warnings
warnings.filterwarnings('ignore')
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import f1_score, classification_report
from sklearn.metrics import make_scorer
from xgboost import XGBClassifier



# NLP Libraries
import nltk

nltk.download('punkt', quiet=True)
nltk.download('punkt_tab', quiet=True)

from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer

import mlflow
import mlflow.sklearn
import optuna
# pip install optuna-integration[mlflow]
from optuna.integration.mlflow import MLflowCallback

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
import joblib
import time

import os
os.environ["LOKY_MAX_CPU_COUNT"] = "4"  # or 1

import warnings
warnings.filterwarnings("ignore")

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')
    
try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')
    
try:
    nltk.data.find('corpora/wordnet')
except LookupError:
    nltk.download('wordnet')

class SentimentAnalyzer:
    """Complete sentiment analysis pipeline"""
    
    def __init__(self):
        self.lemmatizer = WordNetLemmatizer()
        self.stop_words = set(stopwords.words('english'))
        self.vectorizer = None
        self.model = None
        
    def load_data(self, filepath):
        """Load and perform initial analysis"""
        print("Loading data...")
        df = pd.read_csv(filepath, encoding='latin-1')
        print(f"Dataset shape: {df.shape}")
        print(f"\nColumns: {df.columns.tolist()}")
        print(f"\nFirst few rows:")
        print(df.head())
        print(f"\nData Info:")
        print(df.info())
        print(f"\nMissing values:")
        print(df.isnull().sum())
        return df
    
    def clean_text(self, text):
        """Clean and preprocess text"""
        if pd.isna(text):
            return ""
        
        # Convert to lowercase
        text = str(text).lower()
        
        # Remove URLs
        text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
        
        # Remove email addresses
        text = re.sub(r'\S+@\S+', '', text)
        
        # Remove special characters and numbers
        text = re.sub(r'[^a-zA-Z\s]', '', text)
        
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text).strip()
        
        # Tokenize
        tokens = word_tokenize(text)
        
        # Remove stopwords and lemmatize
        tokens = [self.lemmatizer.lemmatize(word) for word in tokens 
                  if word not in self.stop_words and len(word) > 2]
        
        return ' '.join(tokens)
    
    def create_sentiment_labels(self, df, rating_column='Ratings'):
        """Create binary sentiment labels from ratings"""
        # Ratings 1-2: Negative (0), Ratings 4-5: Positive (1), Rating 3: Neutral (remove)
        df['sentiment'] = df[rating_column].apply(
            lambda x: 1 if x >= 4 else (0 if x <= 2 else -1)
        )
        # Remove neutral reviews
        df = df[df['sentiment'] != -1].copy()
        return df
    
    def perform_eda(self, df):
        """Perform exploratory data analysis"""
        print("\n" + "="*50)
        print("EXPLORATORY DATA ANALYSIS")
        print("="*50)
        
        # Rating distribution
        print("\nRating Distribution:")
        print(df['Ratings'].value_counts().sort_index())
        
        # Sentiment distribution
        print("\nSentiment Distribution:")
        print(df['sentiment'].value_counts())
        print(f"Positive: {(df['sentiment'] == 1).sum()} ({(df['sentiment'] == 1).sum() / len(df) * 100:.2f}%)")
        print(f"Negative: {(df['sentiment'] == 0).sum()} ({(df['sentiment'] == 0).sum() / len(df) * 100:.2f}%)")
        
        # Review length statistics
        df['review_length'] = df['cleaned_review'].apply(lambda x: len(str(x).split()))
        print("\nReview Length Statistics:")
        print(df['review_length'].describe())
        
        return df
    
    def prepare_features(self, df, method='tfidf', max_features=5000):
        """Prepare features using different embedding techniques"""
        print(f"\nPreparing features using {method.upper()}...")
        
        if method == 'tfidf':
            self.vectorizer = TfidfVectorizer(
                max_features=max_features,
                ngram_range=(1, 2),
                min_df=2,
                max_df=0.95
            )
        elif method == 'bow':
            self.vectorizer = CountVectorizer(
                max_features=max_features,
                ngram_range=(1, 2),
                min_df=2,
                max_df=0.95
            )
        
        X = self.vectorizer.fit_transform(df['cleaned_review'])
        y = df['sentiment']
        
        return X, y
    
            
        
    
    
    
    
    
    
def main():
    """Main execution pipeline"""
    
    # Initialize analyzer
    analyzer = SentimentAnalyzer()
    
    # Load data (using badminton reviews as per the problem statement)
    df = analyzer.load_data('data.csv')
    
    # Data preprocessing
    print("\n" + "="*50)
    print("DATA PREPROCESSING")
    print("="*50)
    
    # Clean review text
    print("\nCleaning review text...")
    df['cleaned_review'] = df['Review text'].apply(analyzer.clean_text)
    
    # Create sentiment labels
    print("Creating sentiment labels...")
    df = analyzer.create_sentiment_labels(df)
    
    # Remove rows with empty cleaned reviews
    df = df[df['cleaned_review'].str.strip() != ''].copy()
    
    print(f"\nFinal dataset shape: {df.shape}")
    
    # Perform EDA
    df = analyzer.perform_eda(df)
    
    # Prepare features
    X, y = analyzer.prepare_features(df, method='tfidf', max_features=5000)
    
    # Split data
    print("\nSplitting data into train and test sets...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"Training set size: {X_train.shape[0]}")
    print(f"Test set size: {X_test.shape[0]}")
    
    # Define Pipeline
    pipeline = Pipeline([
        ('Model',SVC())
        ])

   
 # SVM Objective
    def objective_svm(trial):
    # Kernel first (controls valid params)
        kernel = trial.suggest_categorical(
            'kernel', ['linear', 'rbf', 'poly', 'sigmoid']
        )

    # Base hyperparameters
        params = {
            'C': trial.suggest_float('C', 1e-3, 1e2, log=True),
            'kernel': kernel
        }

    # Kernel-specific hyperparameters
        if kernel in ['rbf', 'poly', 'sigmoid']:
            params['gamma'] = trial.suggest_float('gamma', 1e-4, 1e-1, log=True)

        if kernel == 'poly':
            params['degree'] = trial.suggest_int('degree', 2, 5)

    # Set model
        pipeline.set_params(
            Model=SVC(**params)
        )
        skf = StratifiedKFold(n_splits=2, shuffle=True)
        score = cross_val_score(
            pipeline,
            X_train,
            y_train,
            scoring='accuracy',
            cv=skf
        ).mean()
        return score


# Logistic regression objective
    def objective_logreg(trial):

        solver = trial.suggest_categorical("solver", ["liblinear", "saga"])
        penalty = trial.suggest_categorical("penalty", ["l1", "l2"])
        C = trial.suggest_float("C", 1e-4, 1e2, log=True)
        class_weight = trial.suggest_categorical("class_weight", [None, "balanced"])

    # Solver–penalty compatibility
        if solver == "liblinear" and penalty not in ["l1", "l2"]:
            raise optuna.TrialPruned()

        params = {
            "C": C,
            "solver": solver,
            "penalty": penalty,
            "class_weight": class_weight,
            "max_iter": 2000,
            "n_jobs": -1
        }

        pipeline.set_params(
            Model=LogisticRegression(**params)
        )

        skf = StratifiedKFold(n_splits=2, shuffle=True, random_state=42)

        score = cross_val_score(
            pipeline,
            X_train,
            y_train,
            scoring="accuracy",
            cv=skf
        ).mean()
        return score


# Naive Bayes Objective
    def objective_nb(trial):

    # Base hyperparameters
        params = {
            "alpha": trial.suggest_float("alpha", 1e-3, 10.0, log=True),
            "fit_prior": trial.suggest_categorical("fit_prior", [True, False])
        }

    # Set model
        pipeline.set_params(
            Model=MultinomialNB(**params)
        )

        skf = StratifiedKFold(n_splits=2, shuffle=True)

        score = cross_val_score(
            pipeline,
            X_train,
            y_train,
            scoring="accuracy",
            cv=skf
        ).mean()

        return score

        
# XGBoost objectice
    def objective_xgb(trial):
        pipeline.set_params(
            Model=XGBClassifier(
                n_estimators=trial.suggest_int("n_estimators", 100, 400),
                max_depth=trial.suggest_int("max_depth", 3, 10),
                learning_rate=trial.suggest_float("learning_rate", 0.01, 0.3),
                subsample=trial.suggest_float("subsample", 0.6, 1.0),
                colsample_bytree=trial.suggest_float("colsample_bytree", 0.6, 1.0),
                gamma=trial.suggest_float("gamma", 0, 5),
                reg_alpha=trial.suggest_float("reg_alpha", 0, 5),
                reg_lambda=trial.suggest_float("reg_lambda", 0, 5),
                random_state=42,
                n_jobs=-1,
                eval_metric="logloss"
            )
        )

    
        skf = StratifiedKFold(5, shuffle=True, random_state=42)
        scorer = make_scorer(f1_score, average="weighted")

        score = cross_val_score(
            pipeline,
            X_train,
            y_train,
            cv=skf,
            scoring=scorer,
            n_jobs=-1
        ).mean()

        return score
    

# Map model names to objective functions
    objectives = {
        "SVM": objective_svm,
        "NaiveBayes": objective_nb,
        "LogisticRegression":objective_logreg,
        "XGBoost":objective_xgb
    }
# Set experiment
    mlflow.set_experiment("SENTIMENT_PL_RUNS")

    results = {}
    model_dict = {}
    scaler_dict = {}

# Loop through each algorithm
    for model_name, obj_fn in objectives.items():
        print(f"\n--- Optimizing {model_name} ---")

    # # Disable autologging once
        mlflow.sklearn.autolog(disable = True)

        mlflow_cb = MLflowCallback(
            tracking_uri=None,              # Auto-detect (str/None)
            metric_name="cv_accuracy",      # Primary metric (str)
            mlflow_kwargs={                 # **MLflow start_run() kwargs**
                "nested": True              # Child runs under parent
            }
        )

    # Create Optuna study
        study = optuna.create_study(direction="maximize")

    # Train the final model
        start_fit = time.time()
        study.optimize(obj_fn, n_trials=20, callbacks=[mlflow_cb])
        fit_time = time.time() - start_fit

        print(f"Best CV accuracy for {model_name}: {study.best_value:.4f}")
        best_params = study.best_params
        results[model_name] = {"best_params": best_params, "best_cv_accuracy": study.best_value}

   
   
    # 1. Set best model
        if model_name == "SVM":
            params = {
            "C": best_params["C"],
            "kernel": best_params["kernel"]
            }

            if best_params["kernel"] in ["rbf", "poly", "sigmoid"]:
                params["gamma"] = best_params["gamma"]

            if best_params["kernel"] == "poly":
                params["degree"] = best_params["degree"]

            pipeline.set_params(Model=SVC(**params))


        elif model_name == "LogisticRegression":
            params = {
                "C": best_params["C"],
                "penalty": best_params["penalty"],
                "solver": best_params["solver"],
                "max_iter": 1000
            }
            pipeline.set_params(Model=LogisticRegression(**params))


        elif model_name == "NaiveBayes":        
            params = {
                "alpha": best_params["alpha"]
            }

            pipeline.set_params(Model=MultinomialNB(**params))


        elif model_name == "XGBoost":
            params = {
                "n_estimators": best_params["n_estimators"],
                "max_depth": best_params["max_depth"],
                "learning_rate": best_params["learning_rate"],
                "subsample": best_params["subsample"],
                "colsample_bytree": best_params["colsample_bytree"],
                "eval_metric": "logloss",
                "random_state": 42
            }

            pipeline.set_params(Model=XGBClassifier(**params))

    #  Enable autologging once
        mlflow.sklearn.autolog()
# 2. Train FINAL model (runs for ALL models)
        start_fit = time.time()
        pipeline.fit(X_train, y_train)
        fit_time = time.time() - start_fit
    

    # Evaluate on test data
        
        start_test = time.time()
        y_pred = pipeline.predict(X_test)
        test_time = time.time() - start_test


        train_acc = pipeline.score(X_train, y_train)
        test_acc = accuracy_score(y_test, y_pred)

        print(f"{model_name} Training Accuracy: {train_acc:.4f}, Testing Accuracy: {test_acc:.4f}")
        print(f"{model_name} Fit Time: {fit_time:.2f}s, Test Time: {test_time:.2f}s")

    # Save model manually to track model size
        model_path = f"{model_name}_final_model.pkl"
        joblib.dump(pipeline, model_path)
        model_size = os.path.getsize(model_path)
        for i, model in enumerate(objectives.keys()):
            model_dict[model] = i

        for i, scaler_type in enumerate(['standard', 'minmax']):
            scaler_dict[scaler_type] = i

        mlflow.log_metric(f"model_id", model_dict[model_name])
        mlflow.log_metric(f"Scalar_id", scaler_dict[scaler_type])
        mlflow.log_metric(f"train_accuracy", train_acc)
        mlflow.log_metric(f"test_accuracy", test_acc)
        mlflow.log_metric(f"train_time", fit_time)
        mlflow.log_metric(f"test_time", test_time)
        
        mlflow.log_metric(f"model_size", model_size)
        mlflow.sklearn.log_model(pipeline, name=f"{model_name}sentiment_model") #, registered_model_name = f"Sentiment_{model_name}_Best")
        os.remove(model_path)

        results[model_name].update({
            "train_accuracy": train_acc,
            "test_accuracy": test_acc,
            "fit_time": fit_time,
            "test_time": test_time,
            "model_size_bytes": model_size
        })
        mlflow.end_run()

# Summary
    print("\n--- Summary ---")
    for model_name, res in results.items():
        print(
            f"{model_name}: "
            f"CV Acc={res.get('best_cv_accuracy', float('nan')):.4f}, "
            f"Train Acc={res.get('train_accuracy', float('nan')):.4f}, "
            f"Test Acc={res.get('test_accuracy', float('nan')):.4f}, "
            f"Fit Time={res.get('fit_time', float('nan')):.2f}s, "
            f"Model Size={res.get('model_size_bytes', 0)} bytes"
        )
    return df,results
if __name__ == "__main__":
    df, results= main()
























    