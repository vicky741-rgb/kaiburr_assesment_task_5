# Task 5: Consumer Complaint Text Classification
# Complete implementation with all required steps

import pandas as pd
import numpy as np
try:
    import matplotlib.pyplot as plt
    import seaborn as sns
    PLOTTING_AVAILABLE = True
except Exception:
    plt = None
    sns = None
    PLOTTING_AVAILABLE = False
import re
import joblib
from pathlib import Path

# Text processing
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer

# Scikit-learn
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (classification_report, confusion_matrix, 
                            accuracy_score, f1_score, precision_score, recall_score)

# Download required NLTK data
try:
    nltk.download('stopwords', quiet=True)
    nltk.download('punkt', quiet=True)
    nltk.download('wordnet', quiet=True)
    nltk.download('averaged_perceptron_tagger', quiet=True)
except:
    pass

# =============================================================================
# STEP 1: DATA LOADING AND EXPLORATION
# =============================================================================

def load_and_explore_data(filepath='data/consumer_complaints.csv'):
    """
    Load the consumer complaints dataset and perform initial exploration
    """
    print("=" * 80)
    print("STEP 1: EXPLORATORY DATA ANALYSIS")
    print("=" * 80)
    
    # Load data
    print(f"\nLoading data from {filepath}...")
    df = pd.read_csv(filepath, low_memory=False)
    
    print(f"Dataset shape: {df.shape}")
    print(f"\nColumns available: {list(df.columns)}")
    
    # Show first few rows
    print("\nFirst 3 rows:")
    print(df.head(3))
    
    # Check for null values
    print("\nNull values per column:")
    print(df.isnull().sum())
    
    # Product distribution
    print("\nProduct distribution:")
    print(df['Product'].value_counts())
    
    return df


def filter_and_label_data(df):
    """
    Filter data to include only the 4 target categories and create labels
    """
    print("\n" + "=" * 80)
    print("FEATURE ENGINEERING: Filtering and Labeling")
    print("=" * 80)
    
    # Define category mapping (adjust these based on actual column values)
    category_mapping = {
        'Credit reporting, credit repair services, or other personal consumer reports': 0,
        'Credit reporting, repair, or other': 0,  # Alternative name
        'Debt collection': 1,
        'Consumer Loan': 2,
        'Mortgage': 3
    }
    
    # Filter to relevant products
    df_filtered = df[df['Product'].isin(category_mapping.keys())].copy()
    
    # Create label column
    df_filtered['label'] = df_filtered['Product'].map(category_mapping)
    
    # Keep only rows with complaint narratives
    df_filtered = df_filtered.dropna(subset=['Consumer complaint narrative'])
    
    print(f"\nFiltered dataset size: {len(df_filtered)} rows")
    print(f"\nClass distribution:")
    print(df_filtered['label'].value_counts().sort_index())
    
    # Visualize class distribution
    if df_filtered.empty:
        print("No rows matched the target categories after filtering. Aborting pipeline.")
        return df_filtered

    if PLOTTING_AVAILABLE:
        plt.figure(figsize=(10, 6))
        df_filtered['label'].value_counts().sort_index().plot(kind='bar', color='steelblue')
        plt.title('Class Distribution', fontsize=14, fontweight='bold')
        plt.xlabel('Category Label')
        plt.ylabel('Count')
        plt.xticks(rotation=0)
        labels = ['Credit Reporting (0)', 'Debt Collection (1)', 
                  'Consumer Loan (2)', 'Mortgage (3)']
        plt.gca().set_xticklabels(labels)
        plt.tight_layout()
        plt.savefig('screenshots/class_distribution.png', dpi=150, bbox_inches='tight')
        print("\n✓ Saved class distribution plot to screenshots/class_distribution.png")
    else:
        print("\nNote: matplotlib/seaborn not available — skipping class distribution plot.")
    
    return df_filtered


# =============================================================================
# STEP 2: TEXT PRE-PROCESSING
# =============================================================================

def clean_text(text):
    """
    Clean and preprocess text data
    """
    if pd.isna(text):
        return ""
    
    # Convert to lowercase
    text = str(text).lower()
    
    # Remove special characters and digits
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    
    # Remove extra whitespace
    text = re.sub(r'\s+', ' ', text).strip()
    
    # Remove stopwords
    stop_words = set(stopwords.words('english'))
    words = text.split()
    words = [word for word in words if word not in stop_words and len(word) > 2]
    
    # Lemmatization
    lemmatizer = WordNetLemmatizer()
    words = [lemmatizer.lemmatize(word) for word in words]
    
    return ' '.join(words)


def preprocess_text_data(df):
    """
    Apply text preprocessing to the dataset
    """
    print("\n" + "=" * 80)
    print("STEP 2: TEXT PRE-PROCESSING")
    print("=" * 80)
    
    print("\nCleaning text data...")
    df['cleaned_text'] = df['Consumer complaint narrative'].apply(clean_text)
    
    # Remove empty texts after cleaning
    df = df[df['cleaned_text'].str.len() > 10].copy()
    
    print(f"Dataset size after cleaning: {len(df)} rows")
    
    # Show example
    print("\nExample of text preprocessing:")
    idx = df.index[0]
    print(f"\nOriginal: {df.loc[idx, 'Consumer complaint narrative'][:200]}...")
    print(f"\nCleaned: {df.loc[idx, 'cleaned_text'][:200]}...")
    
    return df


# =============================================================================
# STEP 3: MODEL SELECTION AND TRAINING
# =============================================================================

def train_multiple_models(X_train, X_test, y_train, y_test):
    """
    Train multiple classification models and compare performance
    """
    print("\n" + "=" * 80)
    print("STEP 3: MODEL TRAINING AND SELECTION")
    print("=" * 80)
    
    models = {
        'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
        'Multinomial Naive Bayes': MultinomialNB(),
        'Linear SVM': LinearSVC(max_iter=1000, random_state=42),
        'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    }
    
    results = []
    
    for name, model in models.items():
        print(f"\nTraining {name}...")
        
        # Train model
        model.fit(X_train, y_train)
        
        # Predictions
        y_pred = model.predict(X_test)
        
        # Calculate metrics
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred, average='weighted')
        recall = recall_score(y_test, y_pred, average='weighted')
        f1 = f1_score(y_test, y_pred, average='weighted')
        
        results.append({
            'Model': name,
            'Accuracy': accuracy,
            'Precision': precision,
            'Recall': recall,
            'F1-Score': f1
        })
        
        print(f"  Accuracy: {accuracy:.4f}")
        print(f"  F1-Score: {f1:.4f}")
    
    return results, models


# =============================================================================
# STEP 4: MODEL EVALUATION
# =============================================================================

def evaluate_best_model(model, X_test, y_test, model_name='Best Model'):
    """
    Detailed evaluation of the best performing model
    """
    print("\n" + "=" * 80)
    print("STEP 4: MODEL EVALUATION")
    print("=" * 80)
    
    y_pred = model.predict(X_test)

    # Classification report
    print(f"\nClassification Report for {model_name}:")
    # Determine which labels are present in the test set
    present_labels = sorted(list(set(y_test.tolist())))
    label_name_map = {
        0: 'Credit Reporting',
        1: 'Debt Collection',
        2: 'Consumer Loan',
        3: 'Mortgage'
    }
    target_names = [label_name_map[l] for l in present_labels]
    print(classification_report(y_test, y_pred, labels=present_labels, target_names=target_names, zero_division=0))

    # Confusion matrix (only for present labels)
    cm = confusion_matrix(y_test, y_pred, labels=present_labels)

    if PLOTTING_AVAILABLE:
        plt.figure(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=target_names, yticklabels=target_names)
        plt.title(f'Confusion Matrix - {model_name}', fontsize=14, fontweight='bold')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.tight_layout()
        plt.savefig('screenshots/confusion_matrix.png', dpi=150, bbox_inches='tight')
        print("\n✓ Saved confusion matrix to screenshots/confusion_matrix.png")
    else:
        print("\nNote: matplotlib/seaborn not available — skipping confusion matrix plot.")

    return y_pred


def plot_model_comparison(results_df):
    """
    Visualize comparison of different models
    """
    print("\n" + "=" * 80)
    print("MODEL PERFORMANCE COMPARISON")
    print("=" * 80)
    
    print("\nModel Performance Summary:")
    print(results_df.to_string(index=False))
    
    # Plot comparison
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
    
    for idx, metric in enumerate(metrics):
        ax = axes[idx // 2, idx % 2]
        if PLOTTING_AVAILABLE:
            results_df.plot(x='Model', y=metric, kind='bar', ax=ax, color='steelblue', legend=False)
            ax.set_title(f'{metric} Comparison', fontsize=12, fontweight='bold')
            ax.set_xlabel('')
            ax.set_ylabel(metric)
            ax.set_xticklabels(results_df['Model'], rotation=45, ha='right')
            ax.set_ylim([0, 1])
            ax.grid(axis='y', alpha=0.3)
        else:
            ax.text(0.5, 0.5, 'Plotting disabled', horizontalalignment='center', verticalalignment='center')
            ax.set_title(f'{metric} Comparison (disabled)')
            ax.set_xticks([])
    
    plt.tight_layout()
    plt.savefig('screenshots/model_comparison.png', dpi=150, bbox_inches='tight')
    print("\n✓ Saved model comparison to screenshots/model_comparison.png")


# =============================================================================
# STEP 5: PREDICTION
# =============================================================================

def predict_new_complaint(text, vectorizer, model):
    """
    Predict category for a new complaint
    """
    # Clean text
    cleaned = clean_text(text)
    
    # Vectorize
    text_vec = vectorizer.transform([cleaned])
    
    # Predict
    prediction = model.predict(text_vec)[0]
    proba = model.predict_proba(text_vec)[0] if hasattr(model, 'predict_proba') else None
    
    categories = {
        0: 'Credit Reporting, Repair, or Other',
        1: 'Debt Collection',
        2: 'Consumer Loan',
        3: 'Mortgage'
    }
    
    return categories[prediction], prediction, proba


def demonstration_predictions(vectorizer, model):
    """
    Demonstrate predictions on sample complaints
    """
    print("\n" + "=" * 80)
    print("STEP 5: PREDICTION DEMONSTRATION")
    print("=" * 80)
    
    sample_complaints = [
        "I have been trying to dispute errors on my credit report for months but the credit bureau refuses to investigate properly.",
        "A debt collector keeps calling me at work even though I told them not to contact me there.",
        "I applied for a personal loan but was denied without proper explanation of why.",
        "My mortgage servicer is charging me excessive fees and won't provide documentation."
    ]
    
    print("\nPredicting categories for sample complaints:\n")
    
    for i, complaint in enumerate(sample_complaints, 1):
        category, label, proba = predict_new_complaint(complaint, vectorizer, model)
        print(f"Sample {i}:")
        print(f"  Complaint: {complaint[:80]}...")
        print(f"  Predicted Category: {category} (Label: {label})")
        if proba is not None:
            print(f"  Confidence: {proba[label]:.2%}")
        print()


# =============================================================================
# MAIN EXECUTION PIPELINE
# =============================================================================

def main(csv_path: str = 'data/consumer_complaints.csv'):
    """
    Execute the complete text classification pipeline
    """
    # Create necessary directories
    Path("data").mkdir(exist_ok=True)
    Path("screenshots").mkdir(exist_ok=True)
    Path("saved_models").mkdir(exist_ok=True)
    
    print("\n" + "=" * 80)
    print("CONSUMER COMPLAINT TEXT CLASSIFICATION")
    print("Kaiburr Assessment 2025 - Task 5")
    print("=" * 80)
    
    # Step 1: Load and explore data
    if not Path(csv_path).exists():
        print(f"Error: CSV file not found at '{csv_path}'.\nPlease download the dataset and place it at this path or update the script to point to the correct file.")
        return
    df = load_and_explore_data(csv_path)
    df_filtered = filter_and_label_data(df)
    
    # Step 2: Text preprocessing
    df_processed = preprocess_text_data(df_filtered)
    
    # Prepare features and labels
    X = df_processed['cleaned_text']
    y = df_processed['label']
    
    # Split data
    # If any class has fewer than 2 samples, stratify is not possible; fall back to a regular split
    class_counts = y.value_counts()
    if (class_counts < 2).any():
        print("Warning: some classes have fewer than 2 samples; using non-stratified split for demonstration.")
        strat = None
    else:
        strat = y

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=strat
    )
    
    print(f"\nTraining set size: {len(X_train)}")
    print(f"Test set size: {len(X_test)}")
    
    # Vectorization using TF-IDF
    print("\nVectorizing text using TF-IDF...")
    vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)
    
    print(f"Feature matrix shape: {X_train_vec.shape}")
    
    # Step 3: Train multiple models
    results, models = train_multiple_models(X_train_vec, X_test_vec, y_train, y_test)
    
    # Create results dataframe
    results_df = pd.DataFrame(results)
    plot_model_comparison(results_df)
    
    # Select best model
    best_model_name = results_df.loc[results_df['F1-Score'].idxmax(), 'Model']
    best_model = models[best_model_name]
    print(f"\n✓ Best performing model: {best_model_name}")
    
    # Step 4: Detailed evaluation of best model
    evaluate_best_model(best_model, X_test_vec, y_test, best_model_name)
    
    # Save best model and vectorizer
    joblib.dump(best_model, 'saved_models/text_classifier.pkl')
    joblib.dump(vectorizer, 'saved_models/tfidf_vectorizer.pkl')
    print("\n✓ Saved model to saved_models/text_classifier.pkl")
    print("✓ Saved vectorizer to saved_models/tfidf_vectorizer.pkl")
    
    # Step 5: Prediction demonstration
    demonstration_predictions(vectorizer, best_model)
    
    # Save processed data
    df_processed[['Consumer complaint narrative', 'cleaned_text', 'label']].to_csv(
        'data/processed_data.csv', index=False
    )
    print("\n✓ Saved processed data to data/processed_data.csv")
    
    print("\n" + "=" * 80)
    print("PIPELINE COMPLETED SUCCESSFULLY!")
    print("=" * 80)
    print("\nGenerated files:")
    print("  - screenshots/class_distribution.png")
    print("  - screenshots/model_comparison.png")
    print("  - screenshots/confusion_matrix.png")
    print("  - saved_models/text_classifier.pkl")
    print("  - saved_models/tfidf_vectorizer.pkl")
    print("  - data/processed_data.csv")


if __name__ == "__main__":
    main()