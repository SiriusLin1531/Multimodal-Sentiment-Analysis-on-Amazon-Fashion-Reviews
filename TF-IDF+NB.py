import json
import numpy as np
import pandas as pd

from sklearn.model_selection import StratifiedKFold
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, log_loss

# 1) Load the JSONL dataset
# Make sure the file name matches the actual path.
# Each line of the file should contain a record with: "text", "rating", and "hour".
def load_data(jsonl_file):
    rows = []
    with open(jsonl_file, 'r', encoding='utf-8') as f:
        for line in f:
            rows.append(json.loads(line))
    df = pd.DataFrame(rows)
    return df

df = load_data('3filtered_Amazon_Fashion_first_50k_cleaned_encoded_with_hours.jsonl')

# 2) Convert the hour feature into 2-hour segments (hour // 2 => 0..11)
df['hour_2h_segment'] = df['hour'] // 2  # Convert 0..23 into 0..11

# 3) Define sentiment labels from rating:
#    rating > 3 => 2 (positive)
#    2 <= rating <= 3 => 1 (neutral)
#    else => 0 (negative)
def map_rating_to_sentiment(r):
    if r > 3:
        return 2
    elif r >= 2 and r <= 3:
        return 1
    else:
        return 0

df['sentiment'] = df['rating'].apply(map_rating_to_sentiment)

# 4) Prepare features:
#    - We'll concatenate TF-IDF from "text" with an encoded hour_2h_segment
#      We'll store hour_2h_segment as one numeric feature. 
#      (Alternatively, you can do one-hot encoding for these 12 distinct values.)
#    - The target is "sentiment".
tfidf = TfidfVectorizer(max_features=5000)
X_text_tfidf = tfidf.fit_transform(df['text'].astype(str))

# Hour feature as numeric (0..11). Using reshape(-1,1) for alignment.
X_hour = df['hour_2h_segment'].values.reshape(-1, 1)

# Combine text features (sparse) and hour (dense) into one sparse matrix
# We'll use scipy.sparse.hstack
from scipy.sparse import hstack, csr_matrix
X_hour_sparse = csr_matrix(X_hour)  # convert to sparse
X = hstack([X_text_tfidf, X_hour_sparse])  # final feature set

y = df['sentiment'].values  # array of 0/1/2

# 5) Prepare cross-validation with StratifiedKFold
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# We'll define function to run each model, train, evaluate, and compute average.
def run_cv_for_model(model, X, y, model_name='Model'):
    fold_no = 1
    total_loss = 0.0
    total_acc = 0.0

    for train_idx, val_idx in skf.split(X, y):
        print(f'===== {model_name} | Fold {fold_no} =====')
        X_train, X_val = X[train_idx], X[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]

        # Train the model
        model.fit(X_train, y_train)

        # Predict class and probability
        y_pred = model.predict(X_val)
        # For log_loss, we need probability predictions:
        y_proba = model.predict_proba(X_val)

        # Calculate metrics
        acc = accuracy_score(y_val, y_pred)
        ll = log_loss(y_val, y_proba)
        print(f'{model_name} - Fold {fold_no} | Accuracy: {acc:.4f}, Log Loss: {ll:.4f}')
        
        total_acc += acc
        total_loss += ll
        fold_no += 1

    avg_acc = total_acc / 5
    avg_loss = total_loss / 5
    print(f'\n>>> {model_name} | Average Accuracy: {avg_acc:.4f}, Average Log Loss: {avg_loss:.4f}\n')
    return avg_acc, avg_loss

# 6) Define our two models:
#    - Multinomial Naive Bayes
model_nb = MultinomialNB()

# 7) Run CV for NB
nb_acc, nb_loss = run_cv_for_model(model_nb, X, y, model_name='MultinomialNB')




from sklearn.metrics import classification_report

# Show classification report
model_nb.fit(X, y)
y_pred_final = model_nb.predict(X)
print(classification_report(y, y_pred_final, target_names=["Negative", "Neutral", "Positive"]))
