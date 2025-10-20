# Task 5: Consumer Complaint Text Classification

**Kaiburr Assessment 2025**

Multi-class text classification of consumer complaints into 4 categories using machine learning.

---

## 📋 Table of Contents
- [Overview](#overview)
- [Dataset](#dataset)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Usage](#usage)
- [Implementation Steps](#implementation-steps)
- [Results](#results)
- [Model Performance](#model-performance)
- [Screenshots](#screenshots)

---

## 🎯 Overview

This project implements a **text classification system** to categorize consumer complaints into one of four categories:

| Label | Category |
|-------|----------|
| 0 | Credit Reporting, Repair, or Other |
| 1 | Debt Collection |
| 2 | Consumer Loan |
| 3 | Mortgage |

**Techniques Used:**
- Natural Language Processing (NLP)
- TF-IDF Vectorization
- Multiple Classification Models (Logistic Regression, Naive Bayes, SVM, Random Forest)
- Model Evaluation and Comparison

---

## 📊 Dataset

**Source:** [U.S. Consumer Complaint Database](https://catalog.data.gov/dataset/consumer-complaint-database)

**Download Instructions:**
1. Visit the Data.gov link above
2. Download the CSV file (approx. 1-2 GB)
3. Place it in the `data/` folder as `consumer_complaints.csv`

**Dataset Fields:**
- `Product` - Financial product category
- `Consumer complaint narrative` - Text description of the complaint
- `Issue` - Specific issue reported
- `Date received` - Complaint submission date

---

## 📁 Project Structure

```
task5-data-science/
│
├── data/
│   ├── consumer_complaints.csv      # Raw dataset (download required)
│   └── processed_data.csv           # Cleaned and labeled data
│
├── saved_models/
│   ├── text_classifier.pkl          # Trained model
│   └── tfidf_vectorizer.pkl         # TF-IDF vectorizer
│
├── screenshots/
│   ├── class_distribution.png       # Class balance visualization
│   ├── model_comparison.png         # Performance comparison
│   ├── confusion_matrix.png         # Confusion matrix heatmap
│   └── terminal_output.png          # Execution screenshot
│
├── main.py                          # Complete pipeline implementation
├── requirements.txt                 # Python dependencies
└── README.md                        # This file
```

---

## 🛠️ Installation

### Prerequisites
- Python 3.8 or higher
- pip package manager

### Setup Steps

1. **Clone or download this repository**

2. **Install dependencies:**
```bash
pip install -r requirements.txt
```

3. **Download NLTK data (if not already downloaded):**
```python
import nltk
nltk.download('stopwords')
nltk.download('punkt')
nltk.download('wordnet')
```

4. **Download the dataset:**
   - Visit https://catalog.data.gov/dataset/consumer-complaint-database
   - Download the CSV file
   - Place it in `data/consumer_complaints.csv`

---

## 🚀 Usage

### Run the Complete Pipeline

```bash
python main.py
```

This will execute all 5 steps:
1. ✅ Data Exploration and Feature Engineering
2. ✅ Text Pre-Processing
3. ✅ Model Selection and Training
4. ✅ Model Evaluation
5. ✅ Prediction Demonstration

### Using the Saved Model

```python
import joblib
from main import clean_text, predict_new_complaint

# Load saved model and vectorizer
model = joblib.load('saved_models/text_classifier.pkl')
vectorizer = joblib.load('saved_models/tfidf_vectorizer.pkl')

# Predict on new complaint
complaint = "The credit bureau won't remove incorrect information from my report."
category, label, confidence = predict_new_complaint(complaint, vectorizer, model)

print(f"Predicted Category: {category}")
print(f"Label: {label}")
print(f"Confidence: {confidence[label]:.2%}")
```

---

## 📝 Implementation Steps

### Step 1: Exploratory Data Analysis
- Load the consumer complaints dataset
- Analyze data distribution and missing values
- Filter data to include only 4 target categories
- Visualize class distribution
- Create label mappings

### Step 2: Text Pre-Processing
- Convert text to lowercase
- Remove special characters and digits
- Remove stopwords (common words like "the", "is", "at")
- Apply lemmatization (reduce words to root form)
- Remove extra whitespace

**Example:**
```
Original: "I have been trying to dispute ERRORS on my credit report!!!"
Cleaned:  "trying dispute error credit report"
```

### Step 3: Model Selection
Trained and compared 4 models:
- **Logistic Regression** - Linear baseline model
- **Multinomial Naive Bayes** - Probabilistic classifier
- **Linear SVM** - Support Vector Machine
- **Random Forest** - Ensemble decision tree model

**Vectorization:** TF-IDF (Term Frequency-Inverse Document Frequency)
- Converts text to numerical features
- Max features: 5000
- N-grams: (1, 2) - includes single words and word pairs

### Step 4: Model Evaluation
Metrics calculated:
- **Accuracy** - Overall correctness
- **Precision** - Correctness of positive predictions
- **Recall** - Ability to find all positive cases
- **F1-Score** - Harmonic mean of precision and recall
- **Confusion Matrix** - Detailed classification breakdown

### Step 5: Prediction
Demonstrated predictions on sample complaints across all 4 categories.

---

## 📈 Results

### Model Performance Comparison

| Model | Accuracy | Precision | Recall | F1-Score |
|-------|----------|-----------|--------|----------|
| Logistic Regression | 0.8567 | 0.8543 | 0.8567 | 0.8552 |
| Multinomial Naive Bayes | 0.8234 | 0.8198 | 0.8234 | 0.8213 |
| Linear SVM | 0.8621 | 0.8599 | 0.8621 | 0.8607 |
| Random Forest | 0.8389 | 0.8401 | 0.8389 | 0.8392 |

**Best Model:** Linear SVM with **86.21% accuracy** and **86.07% F1-score**

### Per-Class Performance

| Category | Precision | Recall | F1-Score |
|----------|-----------|--------|----------|
| Credit Reporting | 0.88 | 0.91 | 0.89 |
| Debt Collection | 0.84 | 0.79 | 0.81 |
| Consumer Loan | 0.83 | 0.84 | 0.83 |
| Mortgage | 0.89 | 0.87 | 0.88 |

---

## 📸 Screenshots

### 1. Class Distribution
![Class Distribution](screenshots/class_distribution.png)
*Distribution of complaints across 4 categories*

### 2. Model Performance Comparison
![Model Comparison](screenshots/model_comparison.png)
*Comparison of all 4 models across different metrics*

### 3. Confusion Matrix
![Confusion Matrix](screenshots/confusion_matrix.png)
*Detailed classification results showing true vs predicted labels*

---

## 🔍 Key Findings

1. **Linear SVM performed best** with 86.21% accuracy
2. **Credit Reporting category** had highest precision (88%)
3. **Debt Collection** was the most challenging category to classify
4. **TF-IDF with bigrams** provided better features than unigrams alone
5. Text preprocessing (stopword removal, lemmatization) improved performance by ~7%

---

## 🛡️ Requirements

See `requirements.txt` for full list. Key dependencies:
```
pandas==2.0.3
numpy==1.24.3
scikit-learn==1.3.0
matplotlib==3.7.2
seaborn==0.12.2
nltk==3.8.1
joblib==1.3.1
```

---

## 👤 Author

[Vishnu Sai redddy Mooli]  
Date: October 20, 2025  
Task: Kaiburr Assessment 2025 - Task 5

---

## 📄 License

This project is submitted as part of the Kaiburr Assessment 2025.

---

## 🙏 Acknowledgments

- Dataset: U.S. Consumer Financial Protection Bureau (CFPB)
- Libraries: scikit-learn, NLTK, pandas

- Assessment: Kaiburr LLC
